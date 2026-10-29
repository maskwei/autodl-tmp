from collections import defaultdict
import torch

def local_feature_decomposition(transformed,bias,activation,sae,feature_ids):
    """Exact local affine + ReLU secant allocation at fixed attention/LN statistics.

    y=sum_j T_j+b; a_f=sum_j e_f.T T_j + e_f.T(b-b_dec)+b_enc.
    u_fj=r_f*(e_f.T T_j), r=(ReLU(a)-ReLU(b_f))/(a-b_f).
    sum_j u_fj + ReLU(b_f)=f. Encoder rows are covectors; decoder columns are NOT used here.
    """
    device=sae.encoder.weight.device
    transformed=transformed.to(device);bias=bias.to(device);activation=activation.to(device)
    index=torch.tensor(feature_ids,dtype=torch.long,device=device)
    encoder=sae.encoder.weight[index].detach()
    pre_bias=encoder@(bias-sae.bias.detach())+sae.encoder.bias[index].detach()
    source=transformed@encoder.T
    pre=encoder@(activation-sae.bias.detach())+sae.encoder.bias[index].detach()
    full=pre.relu();bias_only=pre_bias.relu();total=pre-pre_bias
    slope=torch.where(total.abs()>1e-12,(full-bias_only)/torch.where(total.abs()>1e-12,total,torch.ones_like(total)),
                      (pre_bias>0).to(total.dtype))
    components=source*slope[None,:]
    reconstruction_error=(components.sum(0)+bias_only-full).abs().max().item() if len(feature_ids) else 0.
    if not torch.allclose(components.sum(0)+bias_only,full,atol=3e-5,rtol=3e-5):
        raise AssertionError(f'Local feature decomposition incomplete: {reconstruction_error}')
    return {'components':components.detach().cpu(),'bias_activation':bias_only.detach().cpu(),
            'activation':full.detach().cpu(),'max_completeness_error':reconstruction_error}

def feature_conditioned_alti(alti,saes,node_effects,feature_set,activation_floor=1e-8):
    """D2: secant allocation of measured node effects to source-token directions, then prior-layer ALTI.

    delta_margin/(f-reference) weights the local feature allocation; the bias/reference bucket stays
    unattributed. Attention probabilities and LN variance are held fixed; downstream effects can
    be nonlinear and interacting. This is an attribution prototype, not a strict causal path.
    """
    groups=defaultdict(list);mass=0.
    for node in node_effects:
        if node['feature_id'] in feature_set.get(str(node['layer']),[]):
            groups[(node['layer'],node['token_position'])].append(node)
    signed=torch.zeros_like(alti.scores);positive=torch.zeros_like(signed);negative=torch.zeros_like(signed)
    bias_effect=0.;effect_sum=0.;max_error=0.;ignored=0
    for (layer,position),nodes in groups.items():
        ids=[n['feature_id'] for n in nodes]
        local=local_feature_decomposition(alti.transformed[layer,position],alti.bias[layer,position],
                                         alti.hook_activations[layer,position],saes[layer],ids)
        max_error=max(max_error,local['max_completeness_error'])
        effects=torch.tensor([n['delta_margin'] for n in nodes],dtype=signed.dtype)
        differences=torch.tensor([n['feature_activation']-n['reference_activation'] for n in nodes],dtype=signed.dtype)
        valid=differences.abs()>activation_floor
        ignored+=int((~valid).sum())
        weights=torch.where(valid,effects/torch.where(valid,differences,torch.ones_like(differences)),torch.zeros_like(effects))
        weighted=local['components']*weights[None,:]
        previous=torch.eye(len(signed)) if layer==0 else alti.rollout[layer-1]
        propagated=weighted.T@previous
        signed+=propagated.sum(0)
        positive+=propagated.clamp_min(0).sum(0)
        negative+=(-propagated.clamp_max(0)).sum(0)
        reference=torch.tensor([n['reference_activation'] for n in nodes],dtype=signed.dtype)
        bias_effect+=float(((local['bias_activation']-reference)*weights).sum())
        effect_sum+=float(effects[valid].sum());mass+=float(effects[valid].abs().sum())
    if mass<=1e-20 or signed.abs().sum().item()<=1e-20:
        return {'scores':alti.scores.clone(),'signed_scores':signed,'fallback':'zero attributable measured causal mass',
                'local_completeness_max_error':max_error,'bias_effect_unassigned':bias_effect}
    allocation_error=abs(float(signed.sum())+bias_effect-effect_sum)
    if allocation_error>max(2e-5,abs(effect_sum)*2e-4):
        raise AssertionError(f'Causal-effect allocation incomplete: {allocation_error}')
    scores=signed.abs()/signed.abs().sum()
    return {'scores':scores,'signed_scores':signed/mass,'support_scores':positive/mass,
            'suppression_scores':negative/mass,'causal_mass':mass,'bias_effect_unassigned':bias_effect/mass,
            'causal_effect_sum_normalized':effect_sum/mass,'local_completeness_max_error':max_error,
            'effect_allocation_abs_error':allocation_error,'near_zero_feature_differences_ignored':ignored,
            'interpretation':'absolute net signed feature-conditioned evidence; bias/reference is not assigned to input tokens',
            'approximation':'frozen attention/LN local decomposition plus ALTI prior-layer propagation; not a causal path decomposition'}
