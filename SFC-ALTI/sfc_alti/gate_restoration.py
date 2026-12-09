"""Frozen feature-path chain with individually restorable gates, real-model OV / OV+QK gradients and
finite-perturbation effects (QK diagnostic, Notebook 27).

Chain (same gates, splices and roots as integrated_feature_path.frozen_root).  Every frozen nonlinearity can be
RESTORED on its own with the stop-gradient trick: the forward value stays the frozen graph bit for bit, the backward
pass gets the real derivative of that component:

    softmax  P   = P_f + (S(x) - S(x).detach()),        S = softmax(Q K^T / sqrt(d))
    LN       sig = sig_f + (sig(r) - sig(r).detach())   (the LN mean is already live: full LN Jacobian)
    GELU     Phi = Phi_f + (Phi(u) - Phi(u).detach())   (d(u Phi)/du = Phi + u Phi' = GELU')
    tanh     t   = t_f + (g(v) - g(v).detach()),  g(v) = tanh(v) / v   (pooler; margin root only)
    SAE      gamma in [0, 1]: (1 - gamma) (D a(h) + c + e_const) + gamma h   (unchanged IFP._splice)

restore = subset of FACTORS.  At a freezing point every frozen value equals the live value, so with gamma = 1 and every
factor restored the gradient IS the real-model gradient (checked: restore-all vs real_root).  Not restorable: the TopK
active set and the linear pre-activation of the SAE codes (gamma < 1) - an inherent limitation of feature paths.

value = 'live' replaces every restored factor by its live value (no stop-gradient anywhere): a smooth surrogate whose
gradient at the freezing point equals the stop-gradient gradient.  Finite differences are taken on the surrogate,
never on the stop-gradient function itself.

Real model (no SAE in the chain, every nonlinearity live): real_root(detach_attention=True) is Real-OV (attention
probabilities detached, everything else differentiable), real_root() is Real-OV+QK.  Concept root = the SAE
pre-activation readout at CLS of layer L-1 (IFP._concept_root, identical to the existing experiments); margin = logit
margin of the predicted class.

Perturbation effects of one content token i, x_i(alpha) = x_i + alpha (b_i - x_i) (length, positions, mask fixed):
    E_live = R(x) - R(x_i(alpha))                      real model
    E_pin  = R(x) - R_{P = P(x)}(x_i(alpha))           every pattern pinned to the clean pattern
    E_pat  = R(x) - R_{P = P(x_i(alpha))}(x)           clean input, patterns of the perturbed input ("pattern only")
    QK effect, pinned definition  E_live - E_pin;  pattern definition  E_pat;  their difference = interaction.
Both are intervention-specific definitions (not a unique causal QK contribution).  As alpha -> 0,
E_live / alpha -> Real-OV+QK score, E_pin / alpha -> Real-OV score, (E_live - E_pin) / alpha and E_pat / alpha ->
Real-QK score (scores = gradient x (x - b)).
"""
import numpy as np
import torch
from . import integrated_feature_path as IFP
from . import qk_path_attribution as Q

FACTORS = ('qk', 'ln', 'gelu', 'tanh')


def restore_set(restore):
    s = set(restore or ())
    bad = s - set(FACTORS)
    if bad:
        raise ValueError(f'unknown factors {sorted(bad)}; allowed {FACTORS}')
    return s


def _mix(frozen, live, value):
    if value == 'live':
        return live
    if value != 'frozen':
        raise ValueError(value)
    return frozen + (live - live.detach())


def tanh_ratio(v):
    big = v.abs() > 1e-6
    return torch.where(big, torch.tanh(v) / torch.where(big, v, torch.ones_like(v)), torch.ones_like(v))


def mlp_block(layer, h, gate_f, s2_f, rs, value='frozen'):
    """LN2(h + W_out (u * Phi)), u = W_in h, with GELU gate / LN2 denominator frozen or restored."""
    u = layer.intermediate.dense(h)
    g = gate_f if 'gelu' not in rs else _mix(gate_f, IFP._phi(u), value)
    r2 = h + layer.output.dense(u * g)
    ln2 = layer.output.LayerNorm
    s2 = s2_f if 'ln' not in rs else _mix(s2_f, IFP._sigma(r2, ln2), value)
    return IFP._ln(r2, s2, ln2)


def attention_block(layer, x_v, x_qk, P_f, s1_f, rs, value='frozen'):
    """LN1(x_v + O(P(x_qk), V(x_v))): values and residual read x_v, queries / keys read x_qk."""
    P = P_f if 'qk' not in rs else Q.qk_pattern(layer, x_qk, P_f, 'both', None, value)
    r1 = x_v + IFP._attn_out(layer, x_v, P)
    ln1 = layer.attention.output.LayerNorm
    s1 = s1_f if 'ln' not in rs else _mix(s1_f, IFP._sigma(r1, ln1), value)
    return IFP._ln(r1, s1, ln1)


def margin_head(fb, G, h, rs, value='frozen'):
    L = fb.L
    out = mlp_block(fb.model.bert.encoder.layer[L - 1], h, G.gate[L - 1], G.s2[L - 1], rs, value)
    v = fb.model.bert.pooler.dense(out[:, 0])
    t = G.tgate if 'tanh' not in rs else _mix(G.tgate, tanh_ratio(v), value)
    return IFP._margin(fb, fb.model.classifier(v * t))


def chain_root(fb, G, X, gamma=0., root='concept', restore=(), value='frozen', concepts=None, check_tol=None, taps=None):
    """Root of the frozen chain (gates of G = IFP.PointGates) from x0-space points X [n, T, d], differentiable.
    restore = () reproduces IFP.frozen_root exactly; restore = ('qk',) reproduces qk_path_attribution.chain_root(live='all').
    taps: optional list; the splice output of every layer that has one is appended (for gradient norms)."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    rs = restore_set(restore)
    L = fb.L
    x, h = X, None
    for l in range(L):
        layer = fb.model.bert.encoder.layer[l]
        h = attention_block(layer, x, x, G.P[l], G.s1[l], rs, value)
        if l == L - 1 and root == 'concept':
            break
        h = IFP._splice(fb, G, l, h, gamma, check_tol)
        if taps is not None:
            taps.append(h)
        if l == L - 1:
            break
        x = mlp_block(layer, h, G.gate[l], G.s2[l], rs, value)
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return margin_head(fb, G, h, rs, value)


# ====================================================================================
# real model
# ====================================================================================
def real_root(fb, X, root='concept', detach_attention=False, concepts=None):
    """REAL BERT from x0-space points X [n, T, d] (differentiable).  detach_attention: attention probabilities detached
    (Real-OV); forward value unchanged."""
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    x = X
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        S = IFP._probs(layer, x)
        h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, S.detach() if detach_attention else S))
        if l == fb.L - 1 and root == 'concept':
            return IFP._concept_root(fb, h[:, 0], concepts)
        x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))
    return IFP._margin(fb, fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0]))))


def real_values(fb, X, patterns=None, record=False):
    """No-grad real forward from X [n, T, d]: both roots (concept only with active concepts) and optionally the patterns.
    patterns: list (per layer) of [n or 1, H, T, T] replacing the softmax (pinning / pattern transplant)."""
    out, rec = {}, []
    x = X
    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            if patterns is None:
                P = IFP._probs(layer, x)
                if record:
                    rec.append(P)
            else:
                P = patterns[l].expand(x.shape[0], -1, -1, -1)
            h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, P))
            if l == fb.L - 1 and fb.concepts:
                out['concept'] = IFP._concept_root(fb, h[:, 0], fb.concepts)
            x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))
        out['margin'] = IFP._margin(fb, fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0]))))
    if record:
        out['patterns'] = rec
    return out


# ====================================================================================
# scores (gradient x (x - b), integrated or at one point)
# ====================================================================================
def quadrature(m, rule='midpoint'):
    """(alphas, weights).  midpoint / left_riemann / right_riemann: IFP.alphas with weights 1/m (m = 1 -> alpha 1);
    gauss_legendre: m nodes on [0, 1]."""
    if rule == 'gauss_legendre':
        nodes, w = np.polynomial.legendre.leggauss(int(m))
        return [float(a) for a in (nodes + 1) / 2], [float(v) for v in w / 2]
    al = IFP.alphas(m, rule)
    return al, [1. / len(al)] * len(al)


def chain_spec(gamma, restore=()):
    return dict(kind='chain', gamma=float(gamma), restore=tuple(sorted(restore_set(restore))))


def real_spec(detach_attention=False):
    return dict(kind='real', detach_attention=bool(detach_attention))


def _evaluate(fb, G, X, spec, root, check_tol, taps):
    if spec['kind'] == 'chain':
        return chain_root(fb, G, X, spec['gamma'], root, spec['restore'], check_tol=check_tol, taps=taps)
    if spec['kind'] == 'real':
        return real_root(fb, X, root, spec['detach_attention'])
    if spec['kind'] == 'fn':
        return spec['fn'](fb, G, X, root, check_tol)
    raise ValueError(spec['kind'])


def _sae_norms(fb, G, taps, grads, pts):
    """Per point and spliced layer: sum_f |a_f <g[p], d_f>| (feature part) and sum_p |<g[p], e[p]>| (error part)."""
    out = torch.zeros(pts, len(taps), 2, dtype=torch.float64)
    for l, (h, g) in enumerate(zip(taps, grads)):
        p = fb.parts[l]
        pt, pos, feat = G.active[l]
        with torch.no_grad():
            a = ((h[pt, pos] - p['c']) * p['W_enc'][feat]).sum(-1) + p['b_enc'][feat]
            fv = (a * (g[pt, pos] * p['D'][:, feat].T).sum(-1)).abs()
            out[:, l, 0] = torch.zeros(pts, device=fv.device, dtype=fv.dtype).index_add(0, pt, fv).double().cpu()
            out[:, l, 1] = (g * G.e[l]).sum(-1).abs().sum(-1).double().cpu()
    return out


def path_scores(fb, base, specs, m=1, rule='midpoint', root='concept', chunk=32, check_tol=1e-3, per_alpha=False,
                sae_norms=(), gate_stats=False, grad_checks=()):
    """Token scores sum_j w_j g_j(x(alpha_j)) * (x0 - b) for every spec {name: spec}; x(alpha) = b + alpha (x0 - b).
    Chain specs use the gates re-frozen at every point (IFP.PointGates), so m = 1 (alpha 1) is the clean point.
    per_alpha: integrand sum g(alpha) . (x0 - b) and |g(alpha)| per point and spec.  sae_norms: spec names (chain specs)
    whose SAE feature / error gradient norms are recorded per point and layer.  gate_stats: LN denominators per point
    (content min / content mean / special mean).  grad_checks: (name_a, name_b) pairs: max over points of
    |g_a - g_b| / |g_b| (per point, Frobenius).  Returns dict(scores, info)."""
    if root == 'concept' and not fb.concepts:
        raise ValueError('no active concept at CLS')
    al, wt = quadrature(m, rule)
    delta = (fb.x0 - base).detach()
    need_gates = any(s['kind'] != 'real' for s in specs.values()) or gate_stats
    acc = {k: torch.zeros_like(fb.x0) for k in specs}
    info = dict(m=len(al), rule=rule, root=root, alphas=al, weights=wt, max_value_error=0.,
                integrand={k: [] for k in specs} if per_alpha else None, grad_norm={k: [] for k in specs} if per_alpha else None,
                sae_norms={k: [] for k in sae_norms}, gates=[], grad_checks={f'{a}|{b}': [] for a, b in grad_checks})
    i0 = 0
    for part in IFP._chunks(list(range(len(al))), chunk):
        pa = [al[i] for i in part]
        w = torch.tensor([wt[i] for i in part], device=fb.x0.device, dtype=fb.x0.dtype).view(-1, 1, 1)
        X = IFP.path_points(fb.x0, base, pa)
        G = IFP.PointGates(fb, X) if need_gates else None
        ref = G.root(root) if G is not None else None
        g_keep = {}
        for name, spec in specs.items():
            taps = [] if name in sae_norms else None
            Xg = X.clone().requires_grad_(True)
            with torch.enable_grad():
                R = _evaluate(fb, G, Xg, spec, root, check_tol, taps)
                gr = torch.autograd.grad(R.sum(), [Xg] + (taps or []))
            g = gr[0]
            if ref is not None:
                info['max_value_error'] = max(info['max_value_error'], float((R.detach() - ref).abs().max()))
            acc[name] += (w * g).sum(0)
            if per_alpha:
                info['integrand'][name] += (g * delta).sum((-1, -2)).double().cpu().tolist()
                info['grad_norm'][name] += g.flatten(1).norm(dim=1).double().cpu().tolist()
            if taps:
                info['sae_norms'][name] += _sae_norms(fb, G, taps, gr[1:], len(pa)).tolist()
            if any(name in pair for pair in grad_checks):
                g_keep[name] = g.detach()
            del Xg, R, gr, g
        for a, b in grad_checks:
            ga, gb = g_keep[a], g_keep[b]
            info['grad_checks'][f'{a}|{b}'] += ((ga - gb).flatten(1).norm(dim=1) / gb.flatten(1).norm(dim=1).clamp_min(1e-30)).double().cpu().tolist()
        if gate_stats:
            for j in range(len(pa)):
                info['gates'].append([[float(s[j, 1:-1].min()), float(s[j, 1:-1].mean()), float(s[j, [0, -1]].mean())]
                                      for l in range(fb.L) for s in (G.s1[l], G.s2[l])])
        i0 += len(part)
        del G, X
    scores = {k: (v * delta).sum(-1).detach().double().cpu() for k, v in acc.items()}
    for k in info['grad_checks']:
        v = info['grad_checks'][k]
        info['grad_checks'][k] = dict(max=max(v) if v else None, per_point=v)
    return dict(scores=scores, info=info)


# ====================================================================================
# finite perturbations
# ====================================================================================
def perturbation_effects(fb, alphas, base=None, chunk=32):
    """E_live, E_pin, E_pat [n_alpha, T] (float64, CPU) per root for every content token (row-only perturbation
    x_i + alpha (b_i - x_i); [CLS] / [SEP] entries 0).  base default: zero rows (the scoring baseline of M5 / M6)."""
    T = fb.T
    b = torch.zeros_like(fb.x0) if base is None else base
    ref = real_values(fb, fb.x0[None])
    roots = [r for r in ('concept', 'margin') if r in ref]
    out = {r: {k: torch.zeros(len(alphas), T, dtype=torch.float64) for k in ('live', 'pin', 'pat')} for r in roots}
    clean = [p[None] for p in fb.P]
    qs = list(range(1, T - 1))
    for ia, a in enumerate(alphas):
        for i in range(0, len(qs), chunk):
            part = qs[i:i + chunk]
            n = len(part)
            X = fb.x0[None].repeat(n, 1, 1)
            idx = torch.arange(n, device=X.device)
            pos = torch.tensor(part, device=X.device)
            X[idx, pos] = fb.x0[pos] + float(a) * (b[pos] - fb.x0[pos])
            live = real_values(fb, X, record=True)
            pin = real_values(fb, X, patterns=clean)
            pat = real_values(fb, fb.x0[None].repeat(n, 1, 1), patterns=live['patterns'])
            for r in roots:
                for k, v in (('live', live), ('pin', pin), ('pat', pat)):
                    out[r][k][ia, part] = (ref[r][0] - v[r]).double().cpu()
            del live, pin, pat, X
    return dict(effects=out, root_values={r: float(ref[r][0]) for r in roots}, alphas=list(alphas))


def deletion_effects(fb, chunk=32):
    """Real effect of DELETING content token i (shorter sequence, positions shift: the official evaluator's
    perturbation): R(x) - R(ids without i), attention live (pinning is undefined across lengths).  Both roots."""
    ids = fb.batch['input_ids'][0]
    T = fb.T
    ref = real_values(fb, fb.x0[None])
    roots = [r for r in ('concept', 'margin') if r in ref]
    out = {r: torch.zeros(T, dtype=torch.float64) for r in roots}
    qs = list(range(1, T - 1))
    for i in range(0, len(qs), chunk):
        part = qs[i:i + chunk]
        seqs = torch.stack([torch.cat([ids[:q], ids[q + 1:]]) for q in part])
        with torch.no_grad():
            X = fb.model.bert.embeddings(input_ids=seqs)
        v = real_values(fb, X)
        for r in roots:
            out[r][part] = (ref[r][0] - v[r]).double().cpu()
    return out


# ====================================================================================
# agreement metrics (guarded denominators)
# ====================================================================================
def agreement(pred, eff, floor):
    """Token-level agreement over content tokens.  floor: absolute noise floor of sum |eff| (below it every ratio is
    None and the row counts as excluded for those ratios).  Returns spearman, pearson, sign agreement (tokens with
    |eff| > 1e-3 max |eff|), |eff|-weighted sign agreement, normalised absolute error sum|p - e| / sum|e|, magnitude
    ratio sum|p| / sum|e|."""
    from scipy.stats import spearmanr
    p, e = np.asarray(pred, float)[1:-1], np.asarray(eff, float)[1:-1]
    res = dict(spearman=None, pearson=None, sign=None, wsign=None, nae=None, mag=None, sum_abs_eff=float(np.abs(e).sum()),
               sum_abs_pred=float(np.abs(p).sum()))
    if len(p) >= 3 and np.ptp(p) > 0 and np.ptp(e) > 0:
        res['spearman'] = float(spearmanr(p, e).statistic)
        res['pearson'] = float(np.corrcoef(p, e)[0, 1])
    den = np.abs(e).sum()
    if den > floor:
        keep = np.abs(e) > 1e-3 * np.abs(e).max()
        if keep.any():
            res['sign'] = float(np.mean(np.sign(p[keep]) == np.sign(e[keep])))
        res['wsign'] = float((np.abs(e) * (np.sign(p) == np.sign(e))).sum() / den)
        res['nae'] = float(np.abs(p - e).sum() / den)
        res['mag'] = float(np.abs(p).sum() / den)
    return res
