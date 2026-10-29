import torch
from .sae_hooks import attention_module,output_hook,capture,margin,assert_frozen

@torch.no_grad()
def ablate_nodes(model,batch,sae,layer,nodes,batch_size=16,reference='zero',mean_reference=None):
    """Each replica changes one (token-position, feature) coordinate, retaining the clean SAE error.

    y' = y + decoder_direction_f * (reference_f - clean_feature_f)
       = decode(f') + (y-decode(f)). No reconstruction-only substitution is used.
    """
    assert_frozen(model)
    if batch['input_ids'].shape[0]!=1:raise ValueError('Expected one clean example')
    clean_logits,activation=capture(model,batch,layer)
    clean_features=sae.encode(activation)
    target=clean_logits.argmax(-1)
    original=float(margin(clean_logits,target).item())
    rows=[]
    clean_batch_cache={}
    for start in range(0,len(nodes),batch_size):
        chunk=nodes[start:start+batch_size]
        expanded={k:v.expand(len(chunk),*v.shape[1:]).clone() for k,v in batch.items()}
        if len(chunk) not in clean_batch_cache:
            same_batch_logits=model(**expanded).logits.detach()
            if not torch.equal(same_batch_logits.argmax(-1),target.expand(len(chunk))):
                raise AssertionError('Clean target class changed with batch size')
            clean_batch_cache[len(chunk)]=same_batch_logits
        same_batch_logits=clean_batch_cache[len(chunk)]
        same_batch_margins=margin(same_batch_logits,target.expand(len(chunk)))
        clean_batch_error=float((same_batch_logits-clean_logits.expand_as(same_batch_logits)).abs().max())
        recorded={}
        def hook(output):
            clean=sae.encode(output)
            edited=clean.clone()
            for index,(position,feature) in enumerate(chunk):
                if reference=='zero':value=0.
                elif reference=='mean':
                    if mean_reference is None:raise ValueError('Mean reference must come from discovery data')
                    value=float(mean_reference[feature])
                elif reference=='noop':value=float(clean[index,position,feature])
                else:raise ValueError('Unknown ablation reference')
                edited[index,position,feature]=value
            delta=sae.decoder(edited-clean)
            recorded['clean']=clean.detach();recorded['edited']=edited.detach()
            return output+delta
        with output_hook(attention_module(model,layer),hook):
            changed=model(**expanded).logits.detach()
        effects=same_batch_margins-margin(changed,target.expand(len(chunk)))
        for i,(position,feature) in enumerate(chunk):
            before=float(recorded['clean'][i,position,feature]);after=float(recorded['edited'][i,position,feature])
            rows.append({'layer':layer,'token_position':position,'feature_id':feature,
                'feature_activation':before,'reference_activation':after,'reference_strategy':reference,
                'delta_margin':float(effects[i]),'original_margin':float(same_batch_margins[i]),
                'singleton_original_margin':original,'clean_batch_vs_single_max_logit_error':clean_batch_error,
                'intervened_margin':float(same_batch_margins[i]-effects[i]),'target_class':int(target.item()),
                'error_policy':'preserve clean SAE reconstruction error',
                'support_direction':'supporting' if effects[i]>0 else 'suppressing' if effects[i]<0 else 'zero'})
    return rows

@torch.no_grad()
def validate_noop(model,batch,sae,layer):
    clean,x=capture(model,batch,layer)
    f=sae.encode(x)
    flat=int(f.abs().reshape(-1).argmax())
    position=(flat//f.shape[-1])%f.shape[1];feature=flat%f.shape[-1]
    result=ablate_nodes(model,batch,sae,layer,[(position,feature)],reference='noop')[0]
    repeated=ablate_nodes(model,batch,sae,layer,[(position,feature)],reference='noop')[0]
    if abs(result['delta_margin'])>2e-6 or result['delta_margin']!=repeated['delta_margin']:
        raise AssertionError(f'No-op/repeatability failed: {result}')
    batched=ablate_nodes(model,batch,sae,layer,[(position,feature)]*8,batch_size=8,reference='noop')
    batched_error=max(abs(n['delta_margin']) for n in batched)
    if batched_error>2e-6:raise AssertionError(f'Batched no-op failed: {batched_error}')
    edited=f.clone();edited[0,position,feature]=0
    residual=x-sae.decode(f)
    direct=x+sae.decoder(edited-f)
    explicit=sae.decode(edited)+residual
    if not torch.allclose(direct,explicit,atol=2e-6,rtol=2e-5):raise AssertionError('Error-preserving algebra failed')
    mask=torch.ones_like(f,dtype=torch.bool);mask[0,position,feature]=False
    if not torch.equal(edited[mask],f[mask]):raise AssertionError('Non-target latent coordinate changed')
    return {'passed':True,'layer':layer,'noop_delta_margin':result['delta_margin'],
            'repeatable':True,'batched_noop_max_delta_margin':batched_error,'other_latent_coordinates_preserved':True,
            'residual_preserved':True,'latent_semantics':'coordinates used by decoder; re-encoding edited y need not preserve coordinates'}
