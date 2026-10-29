import torch

def gated_alti(alti,node_effects,feature_set,mix=.5):
    """D1: mix baseline readout with effect-weighted ALTI rows at causal node positions.

    G_i = sum_(l,p) [sum_f |delta_(l,p,f)| / sum_all |delta|] * R_l[p,i].
    score=(1-mix)*original_ALTI + mix*G. This is a readout gate, not a causal path claim.
    """
    support=torch.zeros_like(alti.scores);suppress=torch.zeros_like(alti.scores);mass=0.
    for node in node_effects:
        layer=node['layer'];feature=node['feature_id']
        if feature not in feature_set.get(str(layer),[]):continue
        effect=node['delta_margin'];mass+=abs(effect)
        vector=alti.rollout[layer,node['token_position']]
        if effect>=0:support+=effect*vector
        else:suppress+=(-effect)*vector
    if mass<=1e-20:
        return {'scores':alti.scores.clone(),'signed_scores':torch.zeros_like(alti.scores),
                'support_scores':support,'suppression_scores':suppress,'fallback':'zero measured causal mass'}
    support/=mass;suppress/=mass
    scores=(1-mix)*alti.scores+mix*(support+suppress)
    scores=scores/scores.sum().clamp_min(1e-30)
    return {'scores':scores,'signed_scores':support-suppress,'support_scores':support,'suppression_scores':suppress,
            'causal_mass':mass,'mix':mix,'gate_semantics':'causal-position ALTI rollout readout, normalized across layers and positions'}
