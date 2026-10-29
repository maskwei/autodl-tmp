"""Exact eager BERT 4.45 encoder DAG, using the existing frozen modules.

SAE coordinates are intervention variables: z=E(h), e=h-D(E(h)) uses a
separate encoder expression so do(z) does not change e. Both depend on h;
their reconstruction has identity total derivative. There is no h->recon bypass.
"""
from dataclasses import dataclass
from contextlib import ExitStack
import math
import torch


@dataclass
class Operation:
    name: str
    parents: tuple
    function: object
    kind: str
    layer: object
    layout: str = 'position'
    module_name: str = ''


class ModuleGraph:
    def __init__(self, model, saes, batch, first, boundary, target, decompose=True):
        assert first in (9,10)
        assert model.config._attn_implementation=='eager'
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        assert model.config.position_embedding_type=='absolute' and not model.config.is_decoder
        assert model.config.chunk_size_feed_forward==0
        self.model,self.saes,self.batch,self.first,self.boundary=model,saes,batch,first,boundary
        self.target,self.decompose=target,decompose
        self.operations=[];self.by_name={}
        self.mask=model.get_extended_attention_mask(batch['attention_mask'],batch['input_ids'].shape)
        self._build()

    def add(self,name,parents,fn,kind,layer,layout='position',module=''):
        op=Operation(name,tuple(parents),fn,kind,layer,layout,module)
        self.operations.append(op);self.by_name[name]=op
        return name

    def _build(self):
        x=self.add('boundary',[],lambda:self.boundary.clone().requires_grad_(True),'boundary',self.first)
        for l in range(self.first,12):
            b=self.model.bert.encoder.layer[l];a=b.attention.self
            assert not b.attention.pruned_heads
            prefix=f'L{l}';mod=f'bert.encoder.layer.{l}'
            def add(s,parents,fn,kind,layout='position',module=''):
                return self.add(prefix+'.'+s,parents,fn,kind,l,layout,mod+module)
            x=add('input',[x],lambda x:x.clone(),'hidden_input')
            skip=add('attn_skip',[x],lambda x:x.clone(),'residual_skip',module='.attention.output residual skip')
            q=add('q',[x],lambda x,a=a:a.transpose_for_scores(a.query(x)),'attention_query','head', '.attention.self.query')
            k=add('k',[x],lambda x,a=a:a.transpose_for_scores(a.key(x)),'attention_key','head','.attention.self.key')
            v=add('v',[x],lambda x,a=a:a.transpose_for_scores(a.value(x)),'attention_value','head','.attention.self.value')
            scores=add('scores',[q,k],lambda q,k,d=a.attention_head_size: q@k.transpose(-1,-2)/math.sqrt(d),
                       'attention_scores','head','.attention.self QK/sqrt(d)')
            masked=add('masked_scores',[scores],lambda x:x+self.mask,'attention_mask','head','.attention.self mask add')
            probs=add('probabilities',[masked],lambda x,a=a:a.dropout(torch.softmax(x,dim=-1)),
                      'attention_probability','head','.attention.self softmax/dropout')
            context=add('head_context',[probs,v],lambda p,v:p@v,'attention_head','head','.attention.self context')
            merged=add('attention_output',[context],lambda x:x.permute(0,2,1,3).contiguous().view(x.shape[0],x.shape[2],-1),
                       'attention_output',module='.attention.self merged context')
            projected=add('attention_projection',[merged],lambda x,b=b:b.attention.output.dropout(b.attention.output.dense(x)),
                          'attention_projection',module='.attention.output.dense/dropout')
            residual=add('attention_add',[projected,skip],lambda a,b:a+b,'residual_add',module='.attention.output residual add')
            h=add('attention_ln',[residual],b.attention.output.LayerNorm,'layernorm',module='.attention.output.LayerNorm')
            if self.decompose:
                sae=self.saes[l]
                z=add('features',[h],sae.encode,'feature','feature','.attention.output.LayerNorm SAE encoder')
                e=add('error',[h],lambda h,s=sae:h-s.decode(s.encode(h)),
                      'error',module='.attention.output.LayerNorm SAE residual')
                h=add('reconstruction',[z,e],lambda z,e,s=sae:s.decode(z)+e,
                      'reconstruction',module='.attention.output.LayerNorm SAE decoder+error')
            skip=add('mlp_skip',[h],lambda x:x.clone(),'residual_skip',module='.output residual skip')
            dense=add('mlp_dense',[h],b.intermediate.dense,'mlp_dense',module='.intermediate.dense')
            gelu=add('mlp_gelu',[dense],b.intermediate.intermediate_act_fn,'mlp_gelu',module='.intermediate.GELU')
            mlp=add('mlp_output',[gelu],lambda x,b=b:b.output.dropout(b.output.dense(x)),
                    'mlp_output',module='.output.dense/dropout')
            residual=add('mlp_add',[mlp,skip],lambda a,b:a+b,'residual_add',module='.output residual add')
            h=add('mlp_ln',[residual],b.output.LayerNorm,'layernorm',module='.output.LayerNorm')
            x=add('output',[h],lambda x:x.clone(),'hidden_output',module=' final output')
        x=self.add('CLS',[x],lambda x:x[:,0],'cls',11,'global','bert.pooler CLS selection')
        x=self.add('pooler_dense',[x],self.model.bert.pooler.dense,'pooler',11,'global','bert.pooler.dense')
        x=self.add('pooler_tanh',[x],self.model.bert.pooler.activation,'pooler',11,'global','bert.pooler.activation')
        x=self.add('classifier_input',[x],self.model.dropout,'classifier_input',11,'global','dropout')
        x=self.add('logits',[x],self.model.classifier,'classifier',11,'global','classifier')
        self.add('margin',[x],lambda x:x[:,self.target]-x[:,1-self.target],'output',None,'global','original predicted class margin')

    def run(self, overrides=None, grad=True):
        values={};overrides=overrides or {}
        with torch.set_grad_enabled(grad):
            for op in self.operations:
                x=op.function(*[values[p] for p in op.parents])
                if op.name in overrides:x=overrides[op.name](x)
                values[op.name]=x
        return values

    def gradients(self,values):
        names=list(values)
        grads=torch.autograd.grad(values['margin'].sum(),[values[n] for n in names],retain_graph=True,allow_unused=True)
        return {n:torch.zeros_like(values[n]) if g is None else g.detach() for n,g in zip(names,grads)}


def capture_original(model,batch,first):
    """Hooks observe real module outputs and pre-LN residual sums, without edits."""
    records={};handles=[]
    def output(name,transform=lambda x:x):
        return lambda mod,inp,out:records.__setitem__(name,transform(out).detach().clone())
    def before(name):
        return lambda mod,inp:records.__setitem__(name,inp[0].detach().clone())
    with torch.no_grad():clean=model(**batch).logits.detach()
    try:
        for l in range(first,12):
            b=model.bert.encoder.layer[l];a=b.attention.self;p=f'L{l}.'
            handles.append(b.register_forward_pre_hook(before(p+'input')))
            for n,m in [('q',a.query),('k',a.key),('v',a.value)]:
                handles.append(m.register_forward_hook(output(p+n,a.transpose_for_scores)))
            handles.append(a.register_forward_hook(output(p+'attention_output',lambda x:x[0])))
            handles.append(a.register_forward_hook(output(p+'probabilities',lambda x:x[1])))
            for n,m in [('attention_projection',b.attention.output.dropout),('attention_ln',b.attention.output.LayerNorm),
                        ('mlp_dense',b.intermediate.dense),('mlp_gelu',b.intermediate),('mlp_output',b.output.dropout),
                        ('mlp_ln',b.output.LayerNorm)]:
                handles.append(m.register_forward_hook(output(p+n)))
            handles.append(b.attention.output.LayerNorm.register_forward_pre_hook(before(p+'attention_add')))
            handles.append(b.output.LayerNorm.register_forward_pre_hook(before(p+'mlp_add')))
            handles.append(b.register_forward_hook(output(p+'output',lambda x:x[0])))
        with torch.no_grad():hooked=model(**batch,output_attentions=True).logits.detach()
    finally:
        for h in handles:h.remove()
    records['logits']=hooked
    return clean,records


def tensor_comparison(a,b):
    diff=(a-b).abs()
    return {'shape':list(a.shape),'max_absolute_error':float(diff.max()),
            'max_relative_error':float((diff/(a.abs().clamp_min(1e-7))).max()),
            'passed':bool(torch.isfinite(b).all() and torch.allclose(a,b,atol=3e-6,rtol=3e-5))}


def forward_gate(model,saes,batch,first):
    from sfc_alti.feature_ablation import validate_noop
    clean,original=capture_original(model,batch,first)
    target=int(clean.argmax(-1));boundary=original[f'L{first}.input']
    plain=ModuleGraph(model,saes,batch,first,boundary,target,False)
    decomposed=ModuleGraph(model,saes,batch,first,boundary,target,True)
    v0=plain.run();v1=decomposed.run()
    comparisons={'hook_logits':tensor_comparison(clean,original['logits'])}
    for name,ref in original.items():
        comparisons['plain:'+name]=tensor_comparison(ref,v0[name])
        comparisons['sae:'+name]=tensor_comparison(ref,v1[name])
    g0=plain.gradients(v0);g1=decomposed.gradients(v1)
    comparisons['boundary_gradient']=tensor_comparison(g0['boundary'],g1['boundary'])
    for l in range(first,12):
        comparisons[f'L{l}:reconstruction']=tensor_comparison(v1[f'L{l}.attention_ln'],v1[f'L{l}.reconstruction'])
        assert v1[f'L{l}.error'].shape[-1]==model.config.hidden_size
    result={'passed':all(c['passed'] for c in comparisons.values()),'comparisons':comparisons,
        'original_logits':clean.tolist(),'target':target,
        'noop':[validate_noop(model,batch,saes[l],l) for l in range(first,12)],
        'sae_semantics':'z=E(h), error=h-D(E(h)) independently evaluated; reconstruction=D(z)+error; no direct h bypass'}
    return decomposed,v1,g1,result
