"""QK-path token attribution on the frozen SAE feature-path graph.

The frozen graphs (attribution_graph.FrozenBert, integrated_feature_path.frozen_root) fix every attention
pattern P_m at its clean value, so a token reaches the root only by moving value vectors (the OV path):
M6 graph_feature_paths, M5 graph_total and IFP are all OV-only.  In BERT a token also changes the patterns
themselves, P_m = softmax(Q(x_m) K(x_m)^T / sqrt(d_k)) with x_m the attention input of layer m (the QK path):

    dR/dx0 = dR/dx0 |_{all P frozen}                                    OV path   (the existing methods)
           + sum_m sum_k < dR/dP_{m,k} , dP_{m,k}/dx0 >  (+ compositions)  QK path

Implementation (stop-gradient trick).  In the chain of integrated_feature_path.frozen_root (same gates, same
splices, same roots) the pattern of a "live" layer m is

    P_m = P_m,frozen + (S_m - S_m.detach()),   S_m = softmax(Q(x_m) K(x_m)^T / sqrt(d_k)),

where x_m is the chain's own attention input (so with gamma = 0 the queries and keys read the feature-path
state, errors constant, exactly as the values do).  S - S.detach() is exactly 0, so the FORWARD VALUE IS THE
FROZEN GRAPH bit for bit; only the gradient gains the QK term.  With every layer live the gradient also
contains compositions (OV after QK, QK after QK).  Decomposition used everywhere:

    ov    = gradient x (x - b) with every pattern frozen          (= M6 / M5 / IFP exactly)
    total = gradient x (x - b) with every pattern live            (method "+QK")
    qk    = total - ov                                            (every term with at least one QK hop)

Variants (diagnostics): one layer live (single-layer QK marginal; sum over layers != qk by the interaction
term), one head live, query side only (keys detached) / key side only (queries detached).  For one live layer
query + key = both and sum over heads = layer exactly (first-order chain rule); with all layers live they are not.

What is still frozen: LayerNorm denominators, GELU gate, pooler tanh, TopK active set, SAE errors (as in M5 / M6 /
IFP).  The +QK chain is therefore NOT the real model; real-model token-removal effects with attention live vs
pinned to the clean patterns (real_removal_effects) measure the real QK effect for the mechanism check.

Nothing in the existing modules is modified; the private helpers of integrated_feature_path are reused so the
arithmetic is identical (tests: live=None reproduces frozen_root, M6, M5 and ifp_scores).
"""
import math
import torch
from . import integrated_feature_path as IFP

SIDES = ('both', 'query', 'key')
ROOTS = IFP.ROOTS


# ====================================================================================
# live patterns
# ====================================================================================
def _live_spec(live, L):
    """None -> {} (no QK, the frozen graph); 'all' -> every layer; iterable of layers; or {layer: head mask [H] | None}."""
    if live is None:
        return {}
    if isinstance(live, str):
        if live != 'all':
            raise ValueError(f"live must be None, 'all', a list of layers or a dict: {live!r}")
        return {l: None for l in range(L)}
    if isinstance(live, dict):
        return {int(l): m for l, m in live.items()}
    return {int(l): None for l in live}


def softmax_pattern(layer, x, side='both'):
    """S = softmax(Q K^T / sqrt(d_k)) of a BERT layer from attention inputs x [n, T, d] -> [n, H, T, T].
    side 'query': keys detached (only the query side carries gradient); 'key': queries detached."""
    if side not in SIDES:
        raise ValueError(f'side must be one of {SIDES}: {side!r}')
    a = layer.attention.self
    q, k = IFP._split(a, a.query(x)), IFP._split(a, a.key(x))
    if side == 'key':
        q = q.detach()
    elif side == 'query':
        k = k.detach()
    return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size), dim=-1)


def qk_pattern(layer, x, P_frozen, side='both', heads=None, value='frozen'):
    """Pattern of a live layer.  value 'frozen': P_frozen + (S - S.detach()) (value = P_frozen exactly, gradient of S);
    value 'live': S itself (value AND gradient of the softmax; finite-difference checks only).
    heads: optional mask [H] (bool / 0-1): only those heads are live, the others stay P_frozen."""
    if value not in ('frozen', 'live'):
        raise ValueError(value)
    S = softmax_pattern(layer, x, side)
    m = None if heads is None else heads.to(device=S.device, dtype=S.dtype).view(1, -1, 1, 1)
    if value == 'live':
        return S if m is None else m * S + (1 - m) * P_frozen
    d = S - S.detach()
    return P_frozen + (d if m is None else d * m)


# ====================================================================================
# the chain (integrated_feature_path.frozen_root with live patterns and an optional start layer)
# ====================================================================================
def chain_root(fb, G, state, start=0, gamma=0., root='concept', live=None, side='both', value='frozen', concepts=None,
               check_tol=None):
    """Root of the frozen chain with the gates of G (IFP.PointGates, one set per point), differentiable in `state`.

    start = 0: state = X [n, T, d] in x0 space (embedding-layer output), exactly IFP.frozen_root for live=None.
    start = m >= 1: state = h_{m-1} [n, T, d] on the SAE-output side of layer m-1 (h = D z + c + e); the chain starts
    with the MLP of layer m-1 (used for feature-level QK scores).
    gamma: weight of the error paths (0 feature paths as M6 / IFP, 1 all paths as M5).
    live / side / value: see _live_spec / qk_pattern."""
    if root not in ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    L = fb.L
    if not 0 <= start < L:
        raise ValueError(f'start must be in [0, {L - 1}]: {start}')
    lv = _live_spec(live, L)
    if start == 0:
        x = state
    else:
        prev = fb.model.bert.encoder.layer[start - 1]
        x = IFP._ln(state + prev.output.dense(prev.intermediate.dense(state) * G.gate[start - 1]), G.s2[start - 1], prev.output.LayerNorm)
    h = None
    for l in range(start, L):
        layer = fb.model.bert.encoder.layer[l]
        P = G.P[l] if l not in lv else qk_pattern(layer, x, G.P[l], side, lv[l], value)
        h = IFP._ln(x + IFP._attn_out(layer, x, P), G.s1[l], layer.attention.output.LayerNorm)
        if l == L - 1 and root == 'concept':
            break
        h = IFP._splice(fb, G, l, h, gamma, check_tol)
        if l == L - 1:
            break
        x = IFP._ln(h + layer.output.dense(layer.intermediate.dense(h) * G.gate[l]), G.s2[l], layer.output.LayerNorm)
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    layer = fb.model.bert.encoder.layer[L - 1]
    out = IFP._ln(h + layer.output.dense(layer.intermediate.dense(h) * G.gate[L - 1]), G.s2[L - 1], layer.output.LayerNorm)
    return IFP._margin(fb, fb.model.classifier(fb.model.bert.pooler.dense(out[:, 0]) * G.tgate))


# ====================================================================================
# token scores
# ====================================================================================
def layer_variants(L, side='both'):
    """QK live at one layer only (single-layer marginals)."""
    return {f'layer{l}': dict(live=[l], side=side) for l in range(L)}


def side_variants():
    """Every layer live, query side only / key side only."""
    return {'query': dict(live='all', side='query'), 'key': dict(live='all', side='key')}


def head_variants(L, H, device, layers=None):
    """QK live at one head only: {'L{l}H{k}': ...} for the given layers (default all)."""
    out = {}
    for l in (range(L) if layers is None else layers):
        for k in range(H):
            m = torch.zeros(H, device=device)
            m[k] = 1.
            out[f'L{l}H{k}'] = dict(live={l: m}, side='both')
    return out


def path_scores(fb, base, m=1, gamma=0., rule='midpoint', root='concept', variants=None, chunk=32, check_tol=1e-3):
    """Token scores along x(alpha) = b + alpha (x0 - b): for every alpha a clean pass of the real model re-freezes the
    gates (IFP.PointGates), the gradient of the root is taken through the frozen chain, averaged over alpha and
    multiplied by (x0 - b).  m = 1 is alpha = 1 (the clean point): with base = 0 the 'ov' scores are M6 (gamma 0) /
    M5 (gamma 1) at every position, [CLS] / [SEP] included; m = 16 with IFP.baseline_x0(..., 'zero') is IFP-16.

    Always computed: 'ov' (every pattern frozen) and 'total' (every pattern live, both sides); 'qk' = total - ov.
    variants {name: dict(live=..., side=...)} add further scores (their 'qk_<name>' = <name> - ov is returned too).
    Returns dict(scores={name: [T] float64 CPU}, info)."""
    if root == 'concept' and not fb.concepts:
        raise ValueError('no active concept at CLS')
    al = IFP.alphas(m, rule)
    delta = (fb.x0 - base).detach()
    runs = {'ov': dict(live=None, side='both'), 'total': dict(live='all', side='both')}
    for k, v in (variants or {}).items():
        if k in runs or k.startswith('qk'):
            raise ValueError(f'reserved variant name: {k}')
        runs[k] = dict(live=v.get('live'), side=v.get('side', 'both'))
    gsum = {k: torch.zeros_like(fb.x0) for k in runs}
    info = dict(m=len(al), gamma=float(gamma), rule=rule, root=root, max_value_error=0., max_live_value_diff=0.)
    for part in IFP._chunks(al, chunk):
        X = IFP.path_points(fb.x0, base, part)
        G = IFP.PointGates(fb, X)
        ref = G.root(root)
        R_ov = None
        for name, spec in runs.items():
            Xg = X.clone().requires_grad_(True)
            with torch.enable_grad():
                R = chain_root(fb, G, Xg, 0, gamma, root, spec['live'], spec['side'], check_tol=check_tol if name == 'ov' else None)
                g = torch.autograd.grad(R.sum(), Xg)[0]
            if name == 'ov':
                R_ov = R.detach()
                err = float((R_ov - ref).abs().max())
                if check_tol is not None:
                    assert err <= check_tol * max(1., float(ref.abs().max())), \
                        f'frozen root differs from the real model at its own freezing point: {err:.3e}'
                info['max_value_error'] = max(info['max_value_error'], err)
            else:                      # the stop-gradient trick must not change the forward value
                info['max_live_value_diff'] = max(info['max_live_value_diff'], float((R.detach() - R_ov).abs().max()))
            gsum[name] += g.sum(0)
            del Xg, g, R
        del G, X
    scores = {k: (v / len(al) * delta).sum(-1).detach().double().cpu() for k, v in gsum.items()}
    for k in list(scores):
        if k != 'ov':
            scores['qk' if k == 'total' else f'qk_{k}'] = scores[k] - scores['ov']
    return dict(scores=scores, info=info)


# ====================================================================================
# independent route for the single-layer QK term (checks)
# ====================================================================================
def qk_layer_via_pattern_gradient(fb, layer, root, GP=None):
    """gamma = 1, m = 1, QK live at `layer` only, by a different route: G_P = dR/dP_layer of the all-path FrozenBert
    chain (attribution_graph.pattern_gradients), then  s_q = < d <G_P, S(x_layer(x0))> / d x0[q], x0[q] >.
    Must equal path_scores(..., gamma=1, variants=layer_variants)['qk_layer<l>'] (first-order chain rule).
    GP: optional precomputed attribution_graph.pattern_gradients(fb) (all layers, both keys)."""
    from . import attribution_graph as A
    GP = (A.pattern_gradients(fb) if GP is None else GP)['concept' if root == 'concept' else 'margin'][layer]
    x = fb.x0.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        if layer == 0:
            inp = x
        else:
            h = fb.attn_block(0, x)
            for l in range(layer - 1):
                h = fb.next_h(l, h)
            inp = fb.mlp_block(layer - 1, h)
        S = fb._probs(fb.model.bert.encoder.layer[layer], inp)
        g = torch.autograd.grad((GP * S).sum(), x)[0]
    return (g * fb.x0).sum(-1).detach().double().cpu()


# ====================================================================================
# feature-level QK attribution (which SAE nodes of layer m-1 move the patterns of layer m)
# ====================================================================================
def qk_feature_scores(fb, layer, root='concept', gamma=0., side='both', top=10, tokens=None):
    """QK contribution of the nodes of layer m-1 = `layer` - 1 through the patterns of layer m only (all other patterns
    frozen), at the clean point.  g = dR(P_m live)/dh_{m-1} - dR(frozen)/dh_{m-1};  node scores (h = D z + c + e):
        feature (p, f): a_f <g[p], d_f>,   error p: <g[p], e[p]>,   decoder bias p: <g[p], c>,
    which sum to <g, h_{m-1}> (conservation, returned as a check)."""
    if not 1 <= layer < fb.L:
        raise ValueError('layer must be in [1, L-1] (layer 0 is fed by the tokens: use layer_variants)')
    G = IFP.PointGates(fb, fb.x0[None])
    h = fb.h[layer - 1][None].detach()
    grads = {}
    for name, live in (('ov', None), ('live', [layer])):
        hg = h.clone().requires_grad_(True)
        with torch.enable_grad():
            R = chain_root(fb, G, hg, layer, gamma, root, live, side)
            grads[name] = torch.autograd.grad(R.sum(), hg)[0][0]
    g = grads['live'] - grads['ov']
    p = fb.parts[layer - 1]
    pos, feat, act = fb.feats[layer - 1]
    with torch.no_grad():
        fv = act * (g[pos] * p['D'][:, feat].T).sum(-1)
        ev = (g * fb.e[layer - 1]).sum(-1)
        cv = (g * p['c']).sum(-1)
        total = float((g * h[0]).sum())
    rows = [dict(kind='feature', position=int(q), token=None if tokens is None else tokens[int(q)], feature_id=int(f),
                 activation=float(a), qk_contribution=float(v)) for q, f, a, v in zip(pos.tolist(), feat.tolist(), act.tolist(), fv.tolist())]
    rows += [dict(kind='error', position=q, token=None if tokens is None else tokens[q], qk_contribution=float(ev[q])) for q in range(fb.T)]
    mass = sum(abs(r['qk_contribution']) for r in rows) + float(cv.abs().sum())
    err_mass = float(ev.abs().sum())
    rows.sort(key=lambda r: -abs(r['qk_contribution']))
    return dict(layer=layer, source_layer=layer - 1, root=root, gamma=float(gamma), side=side, top=rows[:top],
                feature_sum=float(fv.sum()), error_sum=float(ev.sum()), decoder_bias_sum=float(cv.sum()), total=total,
                conservation_abs_error=abs(float(fv.sum() + ev.sum() + cv.sum()) - total),
                error_share=err_mass / mass if mass > 0 else None, n_features=int(len(fv)))


# ====================================================================================
# real model: token removal with attention live vs pinned (mechanism check)
# ====================================================================================
def real_forward(fb, X, live='all', return_tv=False):
    """REAL BERT (no SAE in the chain; LayerNorm, GELU, softmax and pooler tanh live) from x0-space points X [n, T, d].
    live: 'all' (the real model), None (every pattern pinned to the clean pattern fb.P of the input) or a list of
    layers that stay live (the others pinned).  Returns dict(margin [n], concept [n] (fb.concepts, SAE pre-activation
    readout at CLS of layer L-1, as the frozen root), tv [n, L, H] (return_tv: mean over query rows of the total-variation
    distance 0.5 * sum_j |P_live - P_clean| of every head; only meaningful with live='all'))."""
    L = fb.L
    lv = set(_live_spec(live, L))
    out, tv = {}, []
    x = X
    with torch.no_grad():
        for l in range(L):
            layer = fb.model.bert.encoder.layer[l]
            if l in lv or return_tv:
                S = IFP._probs(layer, x)
                if return_tv:
                    tv.append(.5 * (S - fb.P[l][None]).abs().sum(-1).mean(-1))
            P = S if l in lv else fb.P[l][None].expand(x.shape[0], -1, -1, -1)
            h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, P))
            if l == L - 1 and fb.concepts:
                out['concept'] = IFP._concept_root(fb, h[:, 0], fb.concepts)
            x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))
        out['margin'] = IFP._margin(fb, fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0]))))
    if return_tv:
        out['tv'] = torch.stack(tv, 1)
    return out


def real_removal_effects(fb, per_layer=True, chunk=64):
    """Real-model effect of removing one content token in x0 space (row q set to 0, the scoring baseline of M5 / M6 /
    IFP): eff[q] = R(x0) - R(x0 with row q = 0), for both roots (concept only with active concepts).
        live      every pattern live (the real model)
        pinned    every pattern pinned to the clean patterns (no QK path; LN / GELU / tanh still live)
        qk        live - pinned (the real QK effect of the token)
        layer     [L, T]: only layer l live, minus pinned (single-layer real QK effect)
        tv        [T, L, H]: attention change (mean total variation per head) caused by the removal, live model
    [CLS] / [SEP] entries are 0 (never removed).  Scores predict eff (score_q ~ R(x) - R(x without q))."""
    T, L = fb.T, fb.L
    qs = list(range(1, T - 1))
    roots = ['concept', 'margin'] if fb.concepts else ['margin']
    ref_live, ref_pin = real_forward(fb, fb.x0[None]), real_forward(fb, fb.x0[None], live=None)
    eff = {r: dict(live=torch.zeros(T, dtype=torch.float64), pinned=torch.zeros(T, dtype=torch.float64),
                   layer=torch.zeros(L, T, dtype=torch.float64)) for r in roots}
    tv = torch.zeros(T, L, fb.H, dtype=torch.float64)
    ref_one = [real_forward(fb, fb.x0[None], [l]) for l in range(L)] if per_layer else None
    for i in range(0, len(qs), chunk):
        part = qs[i:i + chunk]
        X = fb.x0[None].repeat(len(part), 1, 1)
        X[torch.arange(len(part)), torch.tensor(part)] = 0.
        live = real_forward(fb, X, 'all', return_tv=True)
        pin = real_forward(fb, X, None)
        tv[part] = live['tv'].double().cpu()
        for r in roots:
            eff[r]['live'][part] = (ref_live[r][0] - live[r]).double().cpu()
            eff[r]['pinned'][part] = (ref_pin[r][0] - pin[r]).double().cpu()
        if per_layer:
            for l in range(L):
                one = real_forward(fb, X, [l])
                for r in roots:
                    eff[r]['layer'][l, part] = (ref_one[l][r][0] - one[r]).double().cpu()
    for r in roots:
        eff[r]['qk'] = eff[r]['live'] - eff[r]['pinned']
        eff[r]['layer'] = eff[r]['layer'] - eff[r]['pinned'][None]
        eff[r]['layer'][:, 0] = 0.; eff[r]['layer'][:, -1] = 0.
    check = {r: abs(float(ref_live[r][0] - ref_pin[r][0])) for r in roots}        # pinning at x0 changes nothing
    return dict(effects=eff, tv=tv, pin_consistency=check, root_values={r: float(ref_live[r][0]) for r in roots})
