"""SFC-style node and edge attribution on explicit heterogeneous local dependencies.

Reference.  Every node u has a reference state r_u of identical shape (by
default the mean explicit-graph state of same-length reference inputs, see
``bert_module_graph.reference_states``).  The intervention direction is
Delta_u = r_u - u_clean (SFC patch-minus-clean sign convention).

Node IE (first order, SFC ``attrib``):   <grad_u M, r_u - u_clean>.

Edge u -> d (u an immediate parent of the operator producing d):

    first order  <J_{d,u}^T grad_d M, r_u - u_clean>
    exact local  <grad_d M, f_d(u <- r_u, co-parents clean) - f_d(clean)>

``edge_ie_signed`` stores the exact local value.  For operators affine in the
patched parent the two coincide; for softmax, LayerNorm, GELU, the SAE ReLU
encoder/error and tanh the exact local patch keeps the true nonlinear response
(this removes the zero-reference LayerNorm radial degeneracy).  The downstream
metric gradient is the clean one, so this is SFC's edge formula with the local
Jacobian-vector product replaced by the exact local finite response.  Other
parents of the operator are detached clean leaves: direct-path isolation, not
a total effect between nonadjacent modules.  Full attention softmax and
LayerNorm are evaluated without frozen statistics.
"""
from collections import defaultdict
import math
import torch
from .bert_module_graph import MODULE_TYPE, NODE_ROLE


def select(tensor,node):
    if node['layout']=='global':return tensor[0]
    p=node['position']
    if node['layout']=='head':return tensor[0,node['head_id'],p]
    if node['node_type']=='feature':return tensor[0,p,node['feature_id']]
    if node['node_type']=='feature_group':
        mask=torch.ones(tensor.shape[-1],dtype=torch.bool,device=tensor.device)
        mask[node['excluded_feature_ids']]=False
        return tensor[0,p,mask]
    return tensor[0,p]


def assign(tensor,node,value):
    if node['layout']=='global':tensor[0]=value;return
    p=node['position']
    if node['layout']=='head':tensor[0,node['head_id'],p]=value
    elif node['node_type']=='feature':tensor[0,p,node['feature_id']]=value
    elif node['node_type']=='feature_group':
        mask=torch.ones(tensor.shape[-1],dtype=torch.bool,device=tensor.device)
        mask[node['excluded_feature_ids']]=False
        tensor[0,p,mask]=value
    else:tensor[0,p]=value


def direction(tensor,node,reference=None):
    """Full-tensor intervention direction that is nonzero only on ``node``."""
    out=torch.zeros_like(tensor)
    target=torch.zeros_like(select(tensor,node)) if reference is None else select(reference,node)
    assign(out,node,target-select(tensor,node));return out


def patched(tensor,node,reference):
    y=tensor.detach().clone();assign(y,node,select(reference,node));return y


def depends(op,parent_site,source,target):
    """Structural dependency of target slice on source slice through ``op``.

    Cross-position flow exists only through K (into scores) and V (into head
    context); heads must match between head-layout tensors; the global CLS
    selection reads position 0 only.  Everything else is position-wise.
    """
    if source['layout']=='global':return True
    if target['layout']=='global':return source['position']==0
    if source['layout']=='head' and target['layout']=='head' and source['head_id']!=target['head_id']:return False
    if (op.kind,parent_site.split('.')[-1]) in [('attention_scores','k'),('attention_head','v')]:return True
    return source['position']==target['position']


def edge_category(node):
    if node['node_type'] in ('feature','feature_group'):return 'feature'
    if node['node_type']=='error':return 'error'
    if node['module_type']=='output':return 'output'
    return 'module'


def choose_features(graph,values,grads,reference,seeds=(),per_layer=24,per_position=1,upstream=12,targets_per_layer=16,force=()):
    """Gradient-candidate discovery plus top-down expansion from upper features.

    1. per layer: global top ``per_layer`` (position, feature) by |(r-z) g| and
       the per-position top ``per_position``;  2. last layer CLS: the original
       causal-selection seeds that are active or have nonzero reference;
    3. top-down: for each layer below, the ``upstream`` coordinates with the
       largest |(r-z) * d z_t / d z_l| * |grad_t M| over chosen upper targets t
       (full-graph VJP through MLP, residual, LayerNorm and attention).
    4. ``force``: (layer, position, feature) coordinates that are ALWAYS made
       explicit nodes (e.g. the original Layer-11 causal Top-K at CLS), whether
       or not they are active.  Only the node is forced: its attribution and all
       its edges are still computed from the real model, and forced upper-layer
       coordinates also serve as targets of the top-down expansion.
    Never builds a dense 49152 x 49152 matrix.
    """
    chosen={l:{} for l in graph.layers}
    def put(l,p,f,reason,score):
        rec=chosen[l].setdefault((p,f),{'position':p,'feature_id':f,'reasons':[],'score':0.})
        if reason not in rec['reasons']:rec['reasons'].append(reason)
        rec['score']=max(rec['score'],float(score))
    for l in graph.layers:
        s=f'L{l}.features';z=values[s].detach()[0];g=grads[s][0];r=reference[s][0]
        score=((r-z)*g).abs()
        flat=score.flatten()
        k=min(per_layer,int((flat>0).sum()))
        for i in torch.topk(flat,k).indices.tolist():put(l,i//z.shape[1],i%z.shape[1],'global_metric_ie',flat[i])
        for p in range(z.shape[0]):
            row=score[p];k=min(per_position,int((row>0).sum()))
            for f in torch.topk(row,k).indices.tolist():put(l,p,f,'per_position_metric_ie',row[f])
    top=graph.last;z=values[f'L{top}.features'].detach()[0];r=reference[f'L{top}.features'][0]
    for f in seeds:
        if z[0,f]>0 or r[0,f]>0:put(top,0,int(f),'causal_selection_seed',0.)
    forced={}
    for l,p,f in force:
        if l not in chosen:raise ValueError(f'forced layer {l} outside graph layers {graph.layers}')
        if not 0<=p<values[f'L{l}.features'].shape[1]:raise ValueError(f'forced position {p} outside sequence')
        put(l,p,int(f),'forced_target',0.);forced.setdefault(l,[]).append((p,int(f)))
    for l in reversed(graph.layers[:-1]):
        upper=sorted(chosen[l+1].values(),key=lambda x:-x['score'])[:targets_per_layer]
        upper+=[chosen[l+1][k] for k in forced.get(l+1,[]) if chosen[l+1][k] not in upper]
        src=f'L{l}.features';z=values[src].detach()[0];r=reference[src][0]
        best=torch.zeros_like(z)
        for t in upper:
            scalar=values[f'L{l+1}.features'][0,t['position'],t['feature_id']]
            if not scalar.requires_grad:continue
            vjp=torch.autograd.grad(scalar,values[src],retain_graph=True,allow_unused=True)[0]
            if vjp is None:continue
            wt=abs(float(grads[f'L{l+1}.features'][0,t['position'],t['feature_id']]))
            best=torch.maximum(best,(vjp[0]*(r-z)).abs()*wt)
        flat=best.flatten();k=min(upstream,int((flat>0).sum()))
        for i in torch.topk(flat,k).indices.tolist():put(l,i//z.shape[1],i%z.shape[1],'top_down_from_upper_features',flat[i])
    return {l:sorted(v.values(),key=lambda x:(x['position'],x['feature_id'])) for l,v in chosen.items()}


def make_nodes(graph,values,grads,reference,sample,chosen,reference_label):
    nodes=[];by_site=defaultdict(list)
    for op in graph.operations:
        value=values[op.name];grad=grads[op.name];ref=reference[op.name]
        positions=[None] if op.layout=='global' else range(value.shape[2] if op.layout=='head' else value.shape[1])
        heads=range(value.shape[1]) if op.layout=='head' else [None]
        for h in heads:
            for p in positions:
                specs=[(op.kind,None,[],[])]
                if op.kind=='feature':
                    here=[c for c in chosen[op.layer] if c['position']==p]
                    ids=[c['feature_id'] for c in here]
                    specs=[('feature',c['feature_id'],[],c['reasons']) for c in here]+[('feature_group',None,ids,['remaining dictionary coordinates'])]
                for kind,f,excluded,reasons in specs:
                    branch='skip' if op.kind=='residual_skip' else 'main' if op.kind in ('attention_projection','mlp_output') else None
                    node={'node_id':f'{sample}|{op.name}|p{p}|h{h}|{kind}|f{f}',
                        'sample_id':sample,'site':op.name,'layer':op.layer,'position':p,
                        'node_type':kind,'module_type':MODULE_TYPE[kind],'node_role':NODE_ROLE.get(kind,'activation'),
                        'module_name':op.module_name,'operator_linear_in_each_parent':op.linear,
                        'head_id':h,'feature_id':f,'branch_id':branch,
                        'layout':op.layout,'excluded_feature_ids':excluded,'selection_reasons':reasons,
                        'activation_reference':reference_label,
                        'tensor_evidence':f'tensors::{op.name}','gradient_evidence':f'gradients::{op.name}',
                        'attribution_method':'first-order SFC attrib: <clean grad_u M, r_u - u_clean>'}
                    x=select(value,node).detach();g=select(grad,node);r=select(ref,node)
                    node.update(tensor_shape=list(x.shape),attribution_value=float(((r-x)*g).sum()),
                        activation_norm=float(x.norm()),reference_norm=float(r.norm()),direction_norm=float((r-x).norm()),
                        gradient_norm=float(g.norm()),calculation_status='computed')
                    node['attribution_score']=node['attribution_value']
                    assert torch.isfinite(x).all() and torch.isfinite(g).all() and torch.isfinite(r).all()
                    nodes.append(node);by_site[op.name].append(node)
    return nodes,by_site


def direct_edges(graph,values,grads,reference,by_site,reference_label,progress=None,cache_dir=None,identity=None,keep_evidence=True):
    """All structural direct-parent edges between explicit nodes, signed."""
    from pathlib import Path
    edges=[];evidence={};counts={}
    for oi,op in enumerate(graph.operations):
        if not op.parents:continue
        cache=Path(cache_dir)/f'op_{oi:03d}.pt' if cache_dir else None
        if cache and cache.exists():
            saved=torch.load(cache,map_location='cpu',weights_only=True)
            assert saved['identity']==identity and saved['site']==op.name
            assert not saved['edges'] or saved['edges'][0]['edge_id']==f'e{len(edges):06d}','edge cache order changed'
            edges.extend(saved['edges'])
            if keep_evidence:evidence.update({e['edge_id']:v for e,v in zip(saved['edges'],saved['evidence'])})
            counts[op.name]=saved['counts'];continue
        start=len(edges);ev=[]
        clean_args=[values[p].detach() for p in op.parents]
        leaves=[a.clone().requires_grad_(True) for a in clean_args]
        out=op.function(*leaves)
        c={'structural':0,'metric_insensitive_target':0,'nonzero':0}
        for target in by_site[op.name]:
            weight=select(grads[op.name],target)
            insensitive=not bool(torch.any(weight!=0))
            local=[None]*len(leaves)
            if not insensitive:
                scalar=(select(out,target)*weight).sum()
                local=torch.autograd.grad(scalar,leaves,retain_graph=True,allow_unused=True)
            clean_t=select(out,target).detach()
            for pi,(parent,vjp) in enumerate(zip(op.parents,local)):
                for source in by_site[parent]:
                    if not depends(op,parent,source,target):continue
                    c['structural']+=1
                    x=select(clean_args[pi],source);r=select(reference[parent],source);delta=r-x
                    if insensitive:
                        first=exact=0.;c['metric_insensitive_target']+=1;v=None
                    else:
                        v=torch.zeros_like(x) if vjp is None else select(vjp,source).detach()
                        first=float((v*delta).sum())
                        if op.linear:exact=first
                        else:
                            args=list(clean_args);args[pi]=patched(clean_args[pi],source,reference[parent])
                            with torch.no_grad():exact=float(((select(op.function(*args),target)-clean_t)*weight).sum())
                    assert math.isfinite(first) and math.isfinite(exact),f'non-finite edge {parent}->{op.name}'
                    c['nonzero']+=exact!=0
                    edge={'edge_id':f'e{len(edges):06d}','sample_id':source['sample_id'],
                        'source_node_id':source['node_id'],'target_node_id':target['node_id'],
                        'source_site':parent,'target_site':op.name,
                        'source_layer':source['layer'],'target_layer':target['layer'],
                        'source_position':source['position'],'target_position':target['position'],
                        'source_head':source['head_id'],'target_head':target['head_id'],
                        'source_type':source['node_type'],'target_type':target['node_type'],
                        'source_node_type':source['module_type'],'target_node_type':target['module_type'],
                        'edge_kind':f"{edge_category(source)}_to_{edge_category(target)}",
                        'source_branch':source['branch_id'],
                        'edge_ie_signed':exact,'edge_ie_abs':abs(exact),'edge_ie_first_order':first,
                        'linearization_gap':exact-first,'operator_linear_in_parent':op.linear,
                        'metric_sensitive_target':not insensitive,
                        'attribution_method':'exact local patch of source slice, co-parents clean, projected on clean grad_d M' if not op.linear
                            else 'local VJP dot (exact: operator affine in this parent)',
                        'reference_strategy':reference_label,
                        'path_isolation':'direct_dependency; other parent inputs detached clean leaves',
                        'path_semantics':'direct_dependency','is_direct_dependency':True,
                        'local_gradient_evidence':'edge_derivatives::'+f'e{len(edges):06d}' if keep_evidence else None}
                    edges.append(edge)
                    ev.append({'weighted_local_vjp':None if v is None else v.cpu(),
                               'downstream_metric_gradient':weight.detach().cpu(),'direction':delta.detach().cpu()} if keep_evidence else None)
        counts[op.name]=c
        if keep_evidence:evidence.update({e['edge_id']:x for e,x in zip(edges[start:],ev)})
        if cache:
            cache.parent.mkdir(parents=True,exist_ok=True)
            tmp=cache.with_suffix('.tmp')
            torch.save({'identity':identity,'site':op.name,'edges':edges[start:],'evidence':ev,'counts':c},tmp)
            tmp.replace(cache)
        if progress and oi%10==0:progress(f'direct edges: {oi}/{len(graph.operations)} operators, {len(edges)} structural edges')
    return edges,evidence,counts


def total_feature_edges(graph,values,grads,reference,by_site,source_layer,target_layer,target_limit=4):
    """Nonadjacent Feature/Error -> Feature total effects: diagnostics, NEVER adjacency.

    value = <d (target slice . grad_target) / d source, r_source - source_clean>,
    i.e. the first-order effect on M mediated by the target node through every
    intermediate module (MLP, residual, LayerNorm, attention, all positions).
    """
    ts=f'L{target_layer}.features'
    targets=sorted([n for n in by_site[ts] if n['node_type']=='feature'],key=lambda n:-abs(n['attribution_score']))[:target_limit]
    targets+=sorted(by_site[f'L{target_layer}.error'],key=lambda n:-abs(n['attribution_score']))[:1]
    parents=[f'L{source_layer}.features',f'L{source_layer}.error']
    result=[]
    for t in targets:
        scalar=(select(values[t['site']],t)*select(grads[t['site']],t)).sum()
        if not scalar.requires_grad:continue
        vjps=torch.autograd.grad(scalar,[values[p] for p in parents],retain_graph=True,allow_unused=True)
        for p,vjp in zip(parents,vjps):
            if vjp is None:continue
            for s in by_site[p]:
                value=float((select(vjp,s)*(select(reference[p],s)-select(values[p],s).detach())).sum())
                result.append({'source_node_id':s['node_id'],'target_node_id':t['node_id'],
                    'edge_ie_signed':value,'edge_ie_abs':abs(value),'source_position':s['position'],
                    'target_position':t['position'],'source_type':s['node_type'],'target_type':t['node_type'],
                    'source_layer':source_layer,'target_layer':target_layer,
                    'edge_kind':f"{edge_category(s)}_to_{edge_category(t)}_total",
                    'path_semantics':'total_through_all_intermediate_modules; excluded_from_direct_adjacency',
                    'is_direct_dependency':False})
    return result
