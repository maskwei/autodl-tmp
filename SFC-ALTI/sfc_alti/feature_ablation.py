import os
import torch
from .sae_hooks import attention_module,output_hook,capture,margin,assert_frozen

@torch.no_grad()
def ablate_nodes(model,batch,sae,layer,nodes,batch_size=16,reference='zero',mean_reference=None,implementation=None):
    """Each replica changes one (token-position, feature) coordinate, retaining the clean SAE error.

    y' = y + decoder_direction_f * (reference_f - clean_feature_f)
       = decode(f') + (y-decode(f)). No reconstruction-only substitution is used.
    """
    implementation=implementation or os.environ.get('SFC_ALTI_ABLATION_BACKEND','legacy')
    if implementation not in ('legacy','cached_sparse'):
        raise ValueError('Unknown ablation backend: '+implementation)
    if implementation=='cached_sparse' and (not isinstance(sae.decoder,torch.nn.Linear) or sae.decoder.bias is not None):
        raise ValueError('Sparse single-coordinate editing requires a bias-free linear decoder')
    assert_frozen(model)
    if batch['input_ids'].shape[0]!=1:raise ValueError('Expected one clean example')
    clean_logits,activation=capture(model,batch,layer)
    clean_features=sae.encode(activation)
    target=clean_logits.argmax(-1)
    original=float(margin(clean_logits,target).item())
    rows=[]
    clean_batch_cache={}
    feature_cache={}
    hook_cache={}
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
            if implementation=='cached_sparse':
                size=len(chunk)
                if size not in feature_cache:
                    hook_cache[size]=output.detach().clone()
                    feature_cache[size]=sae.encode(output).detach()
                elif not torch.equal(output,hook_cache[size]):
                    raise AssertionError('Clean pre-intervention activation changed; refusing cached SAE features')
                indices=torch.arange(size,device=output.device)
                positions=torch.tensor([p for p,f in chunk],device=output.device)
                features=torch.tensor([f for p,f in chunk],device=output.device)
                before=feature_cache[size][indices,positions,features]
                if reference=='zero':after=torch.zeros_like(before)
                elif reference=='mean':
                    if mean_reference is None:raise ValueError('Mean reference must come from discovery data')
                    after=torch.as_tensor(mean_reference,device=output.device,dtype=before.dtype)[features]
                elif reference=='noop':after=before.clone()
                else:raise ValueError('Unknown ablation reference')
                # The latent difference has exactly one nonzero coordinate per
                # replica. Apply its decoder column, retaining the clean error.
                delta=sae.decoder.weight[:,features].T*(after-before)[:,None]
                edited_output=output.clone()
                edited_output[indices,positions]=output[indices,positions]+delta
                recorded['before']=before.detach();recorded['after']=after.detach()
                return edited_output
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
        if implementation=='cached_sparse':
            cached_before=recorded['before'].cpu().tolist()
            cached_after=recorded['after'].cpu().tolist()
            cached_effects=effects.cpu().tolist()
            cached_margins=same_batch_margins.cpu().tolist()
            cached_target=int(target.item())
        for i,(position,feature) in enumerate(chunk):
            before=cached_before[i] if implementation=='cached_sparse' else float(recorded['clean'][i,position,feature])
            after=cached_after[i] if implementation=='cached_sparse' else float(recorded['edited'][i,position,feature])
            node_effect=cached_effects[i] if implementation=='cached_sparse' else float(effects[i])
            node_margin=cached_margins[i] if implementation=='cached_sparse' else float(same_batch_margins[i])
            rows.append({'layer':layer,'token_position':position,'feature_id':feature,
                'feature_activation':before,'reference_activation':after,'reference_strategy':reference,
                'delta_margin':node_effect,'original_margin':node_margin,
                'singleton_original_margin':original,'clean_batch_vs_single_max_logit_error':clean_batch_error,
                'intervened_margin':float(same_batch_margins[i]-effects[i]),'target_class':cached_target if implementation=='cached_sparse' else int(target.item()),
                'error_policy':'preserve clean SAE reconstruction error',
                'support_direction':'supporting' if node_effect>0 else 'suppressing' if node_effect<0 else 'zero'})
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
