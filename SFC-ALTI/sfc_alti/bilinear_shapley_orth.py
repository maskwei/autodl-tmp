"""Baseline-Anchored Bilinear Shapley Attribution with Orthogonal-Projection SAE (P_A).

Replaces AttnLRP's zero-anchored uniform bilinear split (half_rule: 0.5 z + 0.5 sg(z))
with exact baseline-anchored bilinear Shapley decomposition on QK^T / sqrt(d_h) and P V:

    z_shap(a, b; a0, b0) = op(a, 0.5*(b + b0).detach())
                         + op(0.5*(a + a0).detach(), b)
                         + (op(a, b) - op(a, 0.5*(b + b0)) - op(0.5*(a + a0), b)).detach()

Exact properties:
1. Forward preservation: z_shap == op(a, b) bit-for-bit.
2. Local bilinear Shapley conservation:
       <a - a0, d z_shap / d a> + <b - b0, d z_shap / d b> == op(a, b) - op(a0, b0).
3. Strict generalization of AttnLRP half_rule:
       when (a0, b0) = (0, 0), z_shap reduces identically to 0.5*op(a, b) + 0.5*op(a, b).detach().

Provides a strict 2x2 ablation matrix plus full baseline-secant alignment (V3p_FullAligned)
that aligns GELU and pooler tanh gates to the same [MASK] baseline (DeepLIFT rescale secant),
together with per-layer baseline health diagnostics, conservation error, and rank divergence
against the AttnLRP_orth control.
"""
import math
import numpy as np
import torch

from . import gate_restoration as GR
from . import integrated_feature_path as IFP
from . import literature_qk as LQ
from . import orth_sae_attribution as OS


VARIANTS = (
    # (name, qk_mode, pv_mode, act_secant)
    ('Control_AttnLRP_orth', 'half', 'half', 'zero'),
    ('V1_PV_shap', 'half', 'shapley', 'zero'),
    ('V1u_PV_unif', 'half', 'shapley_uniform_p', 'zero'),
    ('V2_QK_shap', 'shapley', 'half', 'zero'),
    ('V3_QKPV_shap', 'shapley', 'shapley', 'zero'),
    ('V3p_FullAligned', 'shapley', 'shapley', 'baseline'),
)


def bilinear_shapley_op(a, b, a0, b0, op):
    """Forward-exact baseline-anchored bilinear Shapley operator.

    Forward value equals op(a, b). Backward derivatives are:
        d out / d a = d op(a, 0.5 * (b + b0)) / d a
        d out / d b = d op(0.5 * (a + a0), b) / d b
    When a0 = 0 and b0 = 0, this reduces identically to LQ.half_rule(op(a, b)).
    """
    ab = op(a, b)
    b_mid = (0.5 * (b + b0)).detach()
    a_mid = (0.5 * (a + a0)).detach()
    a_term = op(a, b_mid)
    b_term = op(a_mid, b)
    return a_term + b_term + (ab - a_term - b_term).detach()


def _gelu_deriv(u):
    """Exact derivative of BERT GELU (matches PyTorch exact erf-based GELU)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(u * inv_sqrt2))
    pdf = torch.exp(-0.5 * u * u) * inv_sqrt2pi
    return cdf + u * pdf


def _tanh_deriv(v):
    t = torch.tanh(v)
    return 1.0 - t * t


def secant_gate_apply(x, fx, x0, fx0, deriv_fn, eps=None):
    """Forward-exact elementwise nonlinearity with baseline-anchored secant slope in backward.

    Slope s = (f(x) - f(x0)) / (x - x0) for |x - x0| > eps, else f'(x).
    Uses eps=1e-4 for float32/half (to avoid catastrophic cancellation) and 1e-6 for float64.
    Forward equals fx bit-for-bit; backward gradient equals s.detach().
    When x0 = 0 and f(x0) = 0, reduces to the Identity-rule f(x) / x.
    """
    if eps is None:
        eps = 1e-6 if x.dtype == torch.float64 else 1e-4
    dx = x - x0
    big = dx.abs() > eps
    safe_dx = torch.where(big, dx, torch.ones_like(dx))
    slope = torch.where(big, (fx - fx0) / safe_dx, deriv_fn(x)).detach()
    lin = x * slope
    return lin + (fx - lin).detach()


def collect_baseline_activations(fb, base_x0):
    """Run one no-grad real BERT pass on base_x0 [1, T, d] and cache per-layer baseline states."""
    if base_x0.ndim == 2:
        x = base_x0.unsqueeze(0).detach()
    else:
        x = base_x0.detach()
    n, T, _ = x.shape
    Q0, K0, V0, P0, u0, gelu0 = [], [], [], [], [], []
    root_base = {}
    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q = IFP._split(a, a.query(x))
            k = IFP._split(a, a.key(x))
            v = IFP._split(a, a.value(x))
            S = (q @ k.transpose(-1, -2)) / math.sqrt(a.attention_head_size)
            P = torch.softmax(S, dim=-1)
            Q0.append(q.detach())
            K0.append(k.detach())
            V0.append(v.detach())
            P0.append(P.detach())

            ctx = (P @ v).permute(0, 2, 1, 3).reshape(n, T, -1)
            h = layer.attention.output.LayerNorm(x + layer.attention.output.dense(ctx))
            if l == fb.L - 1 and fb.concepts:
                root_base['concept'] = float(IFP._concept_root(fb, h[:, 0], fb.concepts)[0])

            u = layer.intermediate.dense(h)
            gu = IFP._gelu(u)
            u0.append(u.detach())
            gelu0.append(gu.detach())
            x = layer.output.LayerNorm(h + layer.output.dense(gu))

        v_pool = fb.model.bert.pooler.dense(x[:, 0])
        t_pool = torch.tanh(v_pool)
        root_base['margin'] = float(IFP._margin(fb, fb.model.classifier(t_pool))[0])

    return dict(
        Q0=Q0,
        K0=K0,
        V0=V0,
        P0=P0,
        u0=u0,
        gelu0=gelu0,
        v0=v_pool.detach(),
        tanh0=t_pool.detach(),
        root_base=root_base,
    )


def zero_baseline_cache(fb, x_ref):
    """Construct an all-zero baseline cache matching collect_baseline_activations shapes."""
    ref = collect_baseline_activations(fb, x_ref)
    return dict(
        Q0=[torch.zeros_like(t) for t in ref['Q0']],
        K0=[torch.zeros_like(t) for t in ref['K0']],
        V0=[torch.zeros_like(t) for t in ref['V0']],
        P0=[torch.zeros_like(t) for t in ref['P0']],
        u0=[torch.zeros_like(t) for t in ref['u0']],
        gelu0=[torch.zeros_like(t) for t in ref['gelu0']],
        v0=torch.zeros_like(ref['v0']),
        tanh0=torch.zeros_like(ref['tanh0']),
        root_base={k: 0.0 for k in ref['root_base']},
    )


def _mlp_block_aligned(layer, h, gate_f, s2_f, u0, gelu0, act_secant='zero'):
    """MLP block with either zero-anchored GELU Identity-rule or baseline-anchored secant."""
    if act_secant == 'zero':
        return GR.mlp_block(layer, h, gate_f, s2_f, set(), value='frozen')
    if act_secant != 'baseline':
        raise ValueError(f'unknown act_secant: {act_secant!r}')
    u = layer.intermediate.dense(h)
    gu_real = IFP._gelu(u)
    gu = secant_gate_apply(u, gu_real, u0, gelu0, _gelu_deriv)
    r2 = h + layer.output.dense(gu)
    return IFP._ln(r2, s2_f, layer.output.LayerNorm)


def _margin_head_aligned(fb, G, h, base_cache, act_secant='zero'):
    L = fb.L
    layer = fb.model.bert.encoder.layer[L - 1]
    out = _mlp_block_aligned(
        layer, h, G.gate[L - 1], G.s2[L - 1], base_cache['u0'][L - 1], base_cache['gelu0'][L - 1], act_secant
    )
    v = fb.model.bert.pooler.dense(out[:, 0])
    if act_secant == 'zero':
        pooled = v * G.tgate
    elif act_secant == 'baseline':
        pooled = secant_gate_apply(v, torch.tanh(v), base_cache['v0'], base_cache['tanh0'], _tanh_deriv)
    else:
        raise ValueError(f'unknown act_secant: {act_secant!r}')
    return IFP._margin(fb, fb.model.classifier(pooled))


def bilinear_shapley_orth_chain_root(
    fb,
    G,
    X,
    base_cache,
    qk_mode='shapley',
    pv_mode='shapley',
    act_secant='zero',
    root='concept',
    lam=1e-6,
    concepts=None,
    use_gpu_cholesky=False,
):
    """Orthogonal-projection SAE chain with configurable QK/PV bilinear rules and activation secants.

    Args:
      qk_mode: 'half' | 'shapley'
      pv_mode: 'half' | 'shapley' | 'shapley_uniform_p'
      act_secant: 'zero' (AttnLRP Identity-rule) | 'baseline' (DeepLIFT secant anchored at base_cache)
    """
    if root not in IFP.ROOTS:
        raise ValueError(root)
    if qk_mode not in ('half', 'shapley'):
        raise ValueError(f'unknown qk_mode: {qk_mode!r}')
    if pv_mode not in ('half', 'shapley', 'shapley_uniform_p'):
        raise ValueError(f'unknown pv_mode: {pv_mode!r}')
    if act_secant not in ('zero', 'baseline'):
        raise ValueError(f'unknown act_secant: {act_secant!r}')
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')

    n, T, d = X.shape
    x, h = X, None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self
        scale = 1.0 / math.sqrt(a.attention_head_size)
        q = IFP._split(a, a.query(x))
        k = IFP._split(a, a.key(x))

        qk_op = lambda qq, kk, sc=scale: (qq @ kk.transpose(-1, -2)) * sc
        if qk_mode == 'half':
            S = LQ.half_rule(qk_op(q, k))
        else:
            S = bilinear_shapley_op(q, k, base_cache['Q0'][l], base_cache['K0'][l], qk_op)

        P = torch.softmax(S, dim=-1)
        v = IFP._split(a, a.value(x))

        pv_op = lambda pp, vv: pp @ vv
        if pv_mode == 'half':
            ctx = LQ.half_rule(pv_op(P, v))
        elif pv_mode == 'shapley':
            ctx = bilinear_shapley_op(P, v, base_cache['P0'][l], base_cache['V0'][l], pv_op)
        else:
            attn_mask = fb.batch.get('attention_mask') if hasattr(fb, 'batch') and isinstance(fb.batch, dict) else None
            if attn_mask is not None:
                m = attn_mask[0, :T].to(device=P.device, dtype=P.dtype).view(1, 1, 1, T)
                p0_unif = (m / m.sum(dim=-1, keepdim=True).clamp_min(1.0)).expand_as(P)
            else:
                p0_unif = torch.full_like(P, 1.0 / float(T))
            ctx = bilinear_shapley_op(P, v, p0_unif, base_cache['V0'][l], pv_op)

        r1 = x + layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))
        h = IFP._ln(r1, G.s1[l], layer.attention.output.LayerNorm)
        if l == fb.L - 1 and root == 'concept':
            break
        h = OS.orth_splice(fb, l, h, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
        if l == fb.L - 1:
            break
        x = _mlp_block_aligned(
            layer, h, G.gate[l], G.s2[l], base_cache['u0'][l], base_cache['gelu0'][l], act_secant=act_secant
        )

    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return _margin_head_aligned(fb, G, h, base_cache, act_secant=act_secant)


def baseline_health_diagnostics(fb, base_cache):
    """Measure per-layer cosine alignment and norm ratios between clean and baseline Q/K/V/P."""
    x = fb.x0.unsqueeze(0).detach()
    T = x.shape[1]
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)
    layers = []
    eps = 1e-12
    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q = IFP._split(a, a.query(x))
            k = IFP._split(a, a.key(x))
            v = IFP._split(a, a.value(x))
            S = (q @ k.transpose(-1, -2)) / math.sqrt(a.attention_head_size)
            P = torch.softmax(S, dim=-1)

            def _stats(cur, ref):
                cur_c = cur[:, :, c_sl, :].double()
                ref_c = ref[:, :, c_sl, :].double()
                dot = (cur_c * ref_c).sum(-1)
                nc = cur_c.norm(dim=-1)
                nr = ref_c.norm(dim=-1)
                cos = dot / (nc * nr + eps)
                ratio = nr / (nc + eps)
                return float(cos.mean()), float((cos < 0).double().mean()), float(ratio.mean())

            cq, neg_q, rq = _stats(q, base_cache['Q0'][l])
            ck, neg_k, rk = _stats(k, base_cache['K0'][l])
            cv, neg_v, rv = _stats(v, base_cache['V0'][l])
            tv_p = float((0.5 * (P - base_cache['P0'][l]).abs().sum(-1)).mean())

            layers.append(dict(
                layer=l,
                cos_q=cq,
                neg_cos_q_frac=neg_q,
                norm_ratio_q=rq,
                cos_k=ck,
                neg_cos_k_frac=neg_k,
                norm_ratio_k=rk,
                cos_v=cv,
                neg_cos_v_frac=neg_v,
                norm_ratio_v=rv,
                p_tv_dist=tv_p,
            ))

            ctx = (P @ v).permute(0, 2, 1, 3).reshape(1, T, -1)
            h = layer.attention.output.LayerNorm(x + layer.attention.output.dense(ctx))
            x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))
    return layers


def _spearman_content(a, b):
    """Spearman rank correlation on content positions [1:-1] (pure numpy, tie-aware average ranks)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size > 2:
        a, b = a[1:-1], b[1:-1]
    if a.size < 2:
        return 0.0

    def _rank(v):
        order = np.argsort(v, kind='mergesort')
        ranks = np.empty_like(v, dtype=np.float64)
        sv = v[order]
        i = 0
        n = len(sv)
        while i < n:
            j = i + 1
            while j < n and sv[j] == sv[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks

    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return 0.0 if den < 1e-12 else float(np.dot(ra, rb) / den)


def _topk_jaccard_content(a, b, frac=0.2):
    """Top-K Jaccard overlap on content positions [1:-1] by descending score."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size > 2:
        a, b = a[1:-1], b[1:-1]
    n = a.size
    if n == 0:
        return 1.0
    k = max(1, int(math.ceil(n * frac)))
    sa = set(np.argsort(-a, kind='mergesort')[:k].tolist())
    sb = set(np.argsort(-b, kind='mergesort')[:k].tolist())
    return float(len(sa & sb) / max(1, len(sa | sb)))


def _grad_x(chain_fn, fb, G, pts, root):
    X = pts.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        R = chain_fn(fb, G, X, root=root)
        g = torch.autograd.grad(R.sum(), X)[0]
    return R.detach(), g.detach()


def row_scores(fb, fb_m, tokenizer, lam=1e-6, check_tol=None, use_gpu_cholesky=False):
    """Compute 2x2 ablation + V3p_FullAligned scores, conservation errors, health & rank diagnostics."""
    del check_tol
    scores = {}
    grad_l2 = {}
    conservation_rel_err = {}
    rank_vs_control = {}
    max_fwd_err = 0.0

    with torch.no_grad():
        real_out = GR.real_values(fb, fb.x0[None])

    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    base_cache_c = collect_baseline_activations(fb, base_mask)
    base_cache_m = collect_baseline_activations(fb_m, base_mask)
    zero_cache_c = zero_baseline_cache(fb, base_mask)

    G_c = IFP.PointGates(fb, fb.x0[None])
    G_m = IFP.PointGates(fb_m, fb_m.x0[None])

    T = fb.T
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)

    # Zero-baseline reduction sanity check against OS.attnlrp_orth_chain_root on margin root
    _, g_ref_zero = _grad_x(
        lambda ff, GG, XX, root: OS.attnlrp_orth_chain_root(
            ff, GG, XX, root=root, lam=lam, use_gpu_cholesky=use_gpu_cholesky
        ),
        fb_m,
        G_m,
        fb_m.x0[None],
        'margin',
    )
    _, g_shap_zero = _grad_x(
        lambda ff, GG, XX, root: bilinear_shapley_orth_chain_root(
            ff,
            GG,
            XX,
            zero_cache_c,
            qk_mode='shapley',
            pv_mode='shapley',
            act_secant='zero',
            root=root,
            lam=lam,
            use_gpu_cholesky=use_gpu_cholesky,
        ),
        fb_m,
        G_m,
        fb_m.x0[None],
        'margin',
    )
    zero_reduction_err = float((g_ref_zero - g_shap_zero).abs().max())

    for r, f, G1, bcache in (
        ('concept', fb, G_c, base_cache_c),
        ('margin', fb_m, G_m, base_cache_m),
    ):
        if r == 'concept' and not f.concepts:
            continue
        ref_val = float(real_out[r][0]) if r in real_out else float(GR.real_values(f, f.x0[None])[r][0])
        base_val = float(bcache['root_base'][r])
        true_delta = ref_val - base_val

        ctrl_scores = None
        for vname, qk_m, pv_m, act_s in VARIANTS:
            R1, g1 = _grad_x(
                lambda ff, GG, XX, root, qm=qk_m, pm=pv_m, ac=act_s, bc=bcache: bilinear_shapley_orth_chain_root(
                    ff,
                    GG,
                    XX,
                    bc,
                    qk_mode=qm,
                    pv_mode=pm,
                    act_secant=ac,
                    root=root,
                    lam=lam,
                    use_gpu_cholesky=use_gpu_cholesky,
                ),
                f,
                G1,
                f.x0[None],
                r,
            )
            max_fwd_err = max(max_fwd_err, abs(float(R1[0]) - ref_val))
            key = f'{vname}__{r}'
            grad_l2[key] = float(g1[0, c_sl].norm(dim=-1).mean())
            sc = LQ._zero_special((dx_mask * g1[0]).sum(-1))
            scores[key] = sc

            pred_sum = float(sc.sum())
            conservation_rel_err[key] = float(abs(pred_sum - true_delta) / (abs(true_delta) + 1e-6))

            if vname == 'Control_AttnLRP_orth':
                ctrl_scores = sc.numpy()
            elif ctrl_scores is not None:
                arr = sc.numpy()
                rank_vs_control[key] = dict(
                    spearman=_spearman_content(arr, ctrl_scores),
                    top20_jaccard=_topk_jaccard_content(arr, ctrl_scores, frac=0.2),
                )

    health = baseline_health_diagnostics(fb, base_cache_c)
    checks = dict(
        max_fwd_err=max_fwd_err,
        zero_reduction_err=zero_reduction_err,
        orth_idempotence_err=OS.orth_projection_idempotence_err(fb, l=0, pos=0, lam=lam),
        finite=all(bool(torch.isfinite(v).all()) for v in scores.values()),
    )
    diag = dict(
        grad_l2=grad_l2,
        conservation_rel_err=conservation_rel_err,
        rank_vs_control=rank_vs_control,
        baseline_health=health,
    )
    return scores, diag, checks
