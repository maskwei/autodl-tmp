"""Gates for official SFC edges on the actual BERT classifier (no training)."""
import torch


@torch.no_grad()
def reconstruction_gate(model, batch, saes, layers):
    from contextlib import ExitStack
    from sfc_alti.sae_hooks import attention_module, output_hook
    from sfc_alti.feature_ablation import validate_noop
    clean = model(**batch).logits
    rows = []
    def reconstruct(layer, x):
        z = saes[layer].encode(x)
        error = x-saes[layer].decode(z)
        y = saes[layer].decode(z)+error
        assert torch.isfinite(y).all() and torch.isfinite(z).all()
        assert torch.allclose(x, y, atol=2e-6, rtol=2e-5)
        rows.append({'layer':layer, 'shape':list(x.shape), 'max_hidden_error':float((x-y).abs().max())})
        return y
    with ExitStack() as stack:
        for l in layers:
            stack.enter_context(output_hook(attention_module(model,l), lambda x,l=l:reconstruct(l,x)))
        reconstructed = model(**batch).logits
    assert torch.allclose(clean, reconstructed, atol=2e-6, rtol=2e-5)
    return {'passed':True,'layers':rows,'original_logits':clean.tolist(),
        'reconstructed_logits':reconstructed.tolist(), 'max_logit_error':float((clean-reconstructed).abs().max()),
        'noop':[validate_noop(model,batch,saes[l],l) for l in layers]}


def validate_edges(adapter, batch, source, target, edges, grad, stop=()):
    """Compare official edge JVP against small residual-preserving edits.

    The edge is a weighted directional derivative, NOT a finite ablation effect.
    For feature targets also check the unweighted feature derivative to avoid
    a tiny output gradient making a numerical check vacuous.
    """
    from sfc_alti.feature_ablation import ablate_nodes
    from sfc_alti.sae_hooks import margin
    ordered = sorted(edges, key=lambda e:-e['edge_ie_abs'])
    features = [e for e in ordered if e['source_type']=='feature' and e['target_type']=='feature']
    cross = [e for e in features if e['source_position']!=e['target_position']]
    error_source = [e for e in ordered if e['source_type']=='error']
    error_target = [e for e in ordered if e['target_type']=='error']
    error_both = [e for e in ordered if e['source_type']=='error' and e['target_type']=='error']
    chosen = (features[:1] + features[-1:] + cross[:1] + error_source[:1] + error_target[:1] + error_both[:1])
    unique = {(e['source_node_id'], e['target_node_id']):e for e in chosen}
    assert features and cross and error_source and error_target, 'Missing required validation edge types'
    rows = []
    for e in unique.values():
        p, f = e['source_position'], e['source_feature_id']
        q, g = e['target_position'], e['target_feature_id']
        weight = grad.res[0,q] if g is None else grad.act[0,q,g]
        def scalar(state):
            return float((state['error'][0,q]*weight).sum()) if g is None else float(state['features'][0,q,g])
        # For features, divide out the downstream output weight.
        predicted = e['edge_ie_signed'] if g is None else e['edge_ie_signed']/float(weight)
        checks=[]
        for epsilon in [.003, .01]:
            plus=adapter.intervene(batch,source,p,f,epsilon,target,stop)
            minus=adapter.intervene(batch,source,p,f,-epsilon,target,stop)
            finite=(scalar(plus)-scalar(minus))/(2*epsilon)
            tolerance=1e-3+.03*abs(predicted)
            checks.append({'epsilon':epsilon,'finite_difference':finite,'jvp_prediction':predicted,
                'absolute_error':abs(finite-predicted),'tolerance':tolerance,
                'passed':abs(finite-predicted)<=tolerance})
        clean=adapter.intervene(batch,source,p,f,0.,target,stop)
        changed=adapter.intervene(batch,source,p,f,1.,target,stop)
        response=scalar(changed)-scalar(clean)
        target_class=clean['logits'].argmax(-1)
        measured_drop=float((margin(clean['logits'],target_class)-margin(changed['logits'],target_class)).item())
        existing=None
        if f is not None and not stop:
            existing=ablate_nodes(adapter.model,batch,adapter.saes[source],source,[(p,f)],batch_size=1)[0]
            assert abs(existing['delta_margin']-measured_drop)<2e-5
        repeated=adapter.intervene(batch,source,p,f,1.,target,stop)
        assert torch.equal(changed['features'],repeated['features'])
        assert torch.isfinite(changed['error']).all()
        rows.append({'edge':e,'local_derivative_checks':checks,'passed':all(c['passed'] for c in checks),
            'intervention_patch_minus_clean':response, 'clean_minus_patch_downstream':-response,
            'intervention_margin_drop':measured_drop,'existing_ablation':existing,
            'linear_vs_full_ablation_difference':response-predicted,
            'sign_agreement':response*predicted>=0,'repeatable':True,
            'target_scalar':'error dot fixed IG gradient' if g is None else 'raw feature activation'})
    return {'passed':all(r['passed'] for r in rows),'source_layer':source,'target_layer':target,
        'stop_layers':list(stop),'checks':rows,
        'claim':'Local numerical correctness; finite ablations are diagnostics, not edge circuit faithfulness.'}
