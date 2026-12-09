"""Attention-edge token scores (Step 3a of the bilinear-QK plan).

Deleting token t removes key t from every softmax: in pattern space it sets column t of every layer's pattern to 0
(cut) and, when the other scores do not move, renormalises the rows (renorm).  The deletion split (deletion_split.py)
showed that the first-order readout of that pattern change ranks single-token deletion effects better than M5 / M6.
As token scores, from ONE backward pass at the clean point:

    AttnCut      s_t = sum_l sum_{h,q} G_l[h,q,t] P_l[h,q,t]                       (= deletion_split cut_lin)
    AttnCutRen   s_t + ren_t,  ren_t = <G, C_t - Rn_t> in closed form:
                 ren_t = sum_l sum_{h,q} (1 - 1 / S[h,q,t]) * sum_{j != t} G[h,q,j] P[h,q,j],
                 S[h,q,t] = sum_{j != t} P[h,q,j]                                      (= deletion_split ren_lin)

with G = dR/dP_l, every layer's pattern an input, from one of two chains:

    real      the real model (LN, GELU, tanh live; no SAE in the chain)             deletion_split.pattern_grads
    feature   the frozen feature-path chain of M6 (gamma = 0: SAE splices with stop-gradient errors, LN denominators /
              GELU gate / pooler tanh frozen at the clean point): gate_restoration.chain_root with G.P as leaves
    (frozen   the same chain with gamma = 1, error paths kept (M5's chain): exploratory, separates the effect of
              freezing from the feature-path restriction)

Check: the frozen chain with gamma = 1 and LN / GELU / tanh restored has exactly the real model's pattern gradient.

Baseline (novelty control): Self-Attention Attribution (Hao et al., 2021) aggregated to keys.  For every layer l,
integrated gradients over the scaling alpha * A_l of that layer's clean pattern with every other layer live:
    AttAttr  s_t = sum_l sum_{h,q} A_l[h,q,t] * mean_alpha dR/d(alpha A_l)[h,q,t]   (m-point midpoint rule)
Completeness per layer (sum over all entries = R(A) - R(A_l = 0), up to quadrature) is reported, not gated.
"""
import torch
from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import deletion_split as DS

CHAINS = {'real': None, 'feat': (0., ()), 'frozen': (1., ())}       # chain name -> (gamma, restore) of the frozen chain


def column_scores(G, P):
    """s_t = sum_l sum_{h,q} G_l[., h, q, t] P_l[., h, q, t] for lists of [1, H, T, T] (or [H, T, T]) -> [T] float64 CPU."""
    T = P[0].shape[-1]
    return sum((g * p).reshape(-1, T, T).sum((0, 1)) for g, p in zip(G, P)).double().cpu()


def _excl(x):
    """sum_{j != t} x[..., j] for every t without cancellation (deterministic on CPU and CUDA)."""
    T = x.shape[-1]
    mask = 1. - torch.eye(T, dtype=x.dtype, device=x.device)
    return x @ mask


def renorm_scores(G, P, eps=1e-12):
    """Closed form of <G, C_t - Rn_t> summed over layers, for every key t at once -> [T] float64 CPU.
    On row q, Rn_t = C_t / S with S = sum_{j != t} P[q, j] (renormalised to sum exactly 1, as deletion_split does), so
    C_t - Rn_t = (1 - 1/S) C_t and the row contributes (1 - 1/S[q,t]) * sum_{j != t} (G P)[q, j].
    Not -p / S: float32 softmax rows sum to 1 only up to ~1e-7, and with S ~ 1e-6 that difference is amplified.
    Computed in float64 with S and the G P remainder from exclusive prefix / suffix sums: '1 - p' and 'a - G P' cancel
    catastrophically in float32 when one key takes almost all of a row (p ~ 1), which real BERT heads do."""
    T = P[0].shape[-1]
    out = torch.zeros(T, dtype=torch.float64, device=P[0].device)
    for g, p in zip(G, P):
        g, p = g.reshape(-1, T, T).double(), p.reshape(-1, T, T).double()
        rest = _excl(p)                       # S[q, t]  (positive terms only: no cancellation)
        gp_rest = _excl(g * p)                # sum_{j != t} G P
        out = out + ((1. - 1. / rest.clamp_min(eps)) * gp_rest).sum((0, 1))
    return out.cpu()


def renorm_scores_explicit(G, P, eps=1e-12):
    """Reference (checks / tests): <G, C_t - Rn_t> built explicitly for every key t, as deletion_split does, in float64."""
    T = P[0].shape[-1]
    out = torch.zeros(T, dtype=torch.float64)
    for t in range(T):
        keys = torch.tensor([t], device=P[0].device)
        for g, p in zip(G, P):
            g, p = g.reshape(1, -1, T, T).double(), p.reshape(1, -1, T, T).double()
            C = DS.cut_pattern(p, keys)
            Rn = C / C.sum(-1, keepdim=True).clamp_min(eps)
            out[t] += float((g * (C - Rn)).sum())
    return out


def concentration(P, T):
    """Largest attention weight on any content key and smallest remainder S = 1 - p over content keys (float64)."""
    pm, sm = 0., 1.
    if T > 2:
        for p in P:
            p = p.reshape(-1, T, T).double()
            pm = max(pm, float(p[..., 1:T - 1].max()))
            sm = min(sm, float(_excl(p)[..., 1:T - 1].min()))
    return dict(max_p_content=pm, min_remainder_content=sm)


def edge_scores(G, P):
    cut = column_scores(G, P)
    return dict(cut=cut, cutren=cut + renorm_scores(G, P))


# ====================================================================================
# pattern gradients
# ====================================================================================
def real_grads(fb):
    """{root: [L x [1, H, T, T]]}, clean patterns [L x [1, H, T, T]] (real model, both roots of fb)."""
    clean = [p[None] for p in fb.P]
    return DS.pattern_grads(fb, fb.x0[None], clean), clean


def chain_grads(fb, gamma, root, restore=(), check_tol=None):
    """dR/dP_l of the frozen chain at the clean point (gates of IFP.PointGates at x0; every layer's pattern a leaf).
    Returns (grads [L x [1, H, T, T]], patterns [L x [1, H, T, T]], root value)."""
    G = IFP.PointGates(fb, fb.x0[None])
    P = [p.detach() for p in G.P]
    leaves = [p.clone().requires_grad_(True) for p in P]
    G.P = leaves
    with torch.enable_grad():
        R = GR.chain_root(fb, G, fb.x0[None], gamma, root, restore, check_tol=check_tol)
        g = torch.autograd.grad(R.sum(), leaves)
    return [t.detach() for t in g], P, float(R.detach()[0])


# ====================================================================================
# baseline: Self-Attention Attribution aggregated to keys
# ====================================================================================
def attattr_scores(fb, m=20):
    """{root: [T]} and per-layer completeness {root: [dict(layer, sum, delta)]} (real model, both roots of fb)."""
    L, T, dev, dt = fb.L, fb.T, fb.x0.device, fb.x0.dtype
    al = torch.tensor([(k + .5) / m for k in range(m)], device=dev, dtype=dt).view(m, 1, 1, 1)
    X = fb.x0[None].expand(m, -1, -1)
    with torch.no_grad():
        full = DS.run(fb, fb.x0[None], [DS.LIVE] * L)
    rs = DS.roots_of(full)
    out = {r: torch.zeros(T, dtype=torch.float64) for r in rs}
    comp = {r: [] for r in rs}
    for l in range(L):
        A = fb.P[l][None]
        leaf = (al * A).detach().requires_grad_(True)
        modes = [DS.LIVE] * L
        modes[l] = leaf
        with torch.enable_grad():
            o = DS.run(fb, X, modes)
            grads = {r: torch.autograd.grad(o[r].sum(), leaf, retain_graph=i < len(rs) - 1)[0] for i, r in enumerate(rs)}
        zmodes = [DS.LIVE] * L
        zmodes[l] = torch.zeros_like(A)
        with torch.no_grad():
            z = DS.run(fb, fb.x0[None], zmodes)
        for r in rs:
            gbar = grads[r].mean(0, keepdim=True)
            out[r] += column_scores([gbar], [A])
            comp[r].append(dict(layer=l, sum=float((gbar * A).sum()), delta=float(full[r][0] - z[r][0])))
        del o, grads, leaf
    return out, comp


# ====================================================================================
# all scores of one row
# ====================================================================================
def row_scores(fb, fb_m, attattr_m=20, check_tol=None):
    """Token scores {method__root: [T]} of one row and checks.  fb: concept graph (real-model quantities give both
    roots), fb_m: margin graph (frozen chain, margin root)."""
    scores, checks = {}, {}
    Greal, clean = real_grads(fb)
    T = fb.T
    rel_explicit = 0.
    for r, G in Greal.items():
        for k, v in edge_scores(G, clean).items():
            scores[f'{"AttnCut" if k == "cut" else "AttnCutRen"}_real__{r}'] = v
        ren, ref = renorm_scores(G, clean), renorm_scores_explicit(G, clean)
        rel_explicit = max(rel_explicit, float((ren - ref)[1:T - 1].abs().max()) / max(1e-12, float(ref[1:T - 1].abs().max())))
    checks['renorm_closed_vs_explicit_f64'] = rel_explicit if T > 2 else 0.
    checks.update(concentration(clean, T))
    for name in ('feat', 'frozen'):
        gamma, restore = CHAINS[name]
        for r, f in (('concept', fb), ('margin', fb_m)):
            if r == 'concept' and not f.concepts:
                continue
            G, P, _ = chain_grads(f, gamma, r, restore, check_tol)
            for k, v in edge_scores(G, P).items():
                scores[f'{"AttnCut" if k == "cut" else "AttnCutRen"}_{name}__{r}'] = v
    # gamma = 1 with LN / GELU / tanh restored must give the real pattern gradient
    rel = 0.
    for r, f in (('concept', fb), ('margin', fb_m)):
        if r not in Greal:
            continue
        G, _, _ = chain_grads(f, 1., r, ('ln', 'gelu', 'tanh'), check_tol)
        num = max(float((a - b).abs().max()) for a, b in zip(G, Greal[r]))
        den = max(float(b.abs().max()) for b in Greal[r])
        rel = max(rel, num / max(1e-12, den))
    checks['restored_chain_vs_real_grad'] = rel
    aa, comp = attattr_scores(fb, attattr_m)
    for r, v in aa.items():
        scores[f'AttAttr__{r}'] = v
    checks['attattr_completeness'] = comp
    checks['finite'] = all(bool(torch.isfinite(v).all()) for v in scores.values())
    return scores, checks
