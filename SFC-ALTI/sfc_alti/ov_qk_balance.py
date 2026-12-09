"""OV/QK dual-stream energy balance diagnostics and leak-free calibration for OP-SAE (OV+QK).

Separates the OV feature stream and QK routing stream in a SINGLE backward pass using two
numerically identical, gradient-independent leaf tensors (X_feat, X_route) at the input
embedding layer x0:

  - OP-SAE (OV+QK):
      * OV stream (x_feat) passes through layerwise orthogonal projection alpha * P_A
        strictly inside the active rank-k SAE decoder subspace col(D_A), with zero dense
        residual and bit-for-bit clean forward value.
      * QK stream (x_route) computes attention probabilities P via AttnLRP half_rule without
        upstream SAE truncation.
  - AttnLRP (No-SAE):
      * Exact same dual-leaf separation without any intermediate SAE splice, providing a
        healthy reference for OV/QK energy balance while leaving original forward/backward
        semantics unchanged.

By the multivariable chain rule on f(X) = F(X, X), the split gradients satisfy:
    g_ov + g_qk == g_total_orig   and   s_ov + s_qk == s_total_orig
up to float32 rounding (< 1e-5).
"""
import math
import numpy as np
import torch

from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import literature_qk as LQ
from . import orth_sae_attribution as OS


DEFAULT_ALPHAS = (1.00, 1.08, 1.12, 1.16, 1.20)
DEFAULT_BETAS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
DEL_OV_QK_RATIO = 0.478 / 0.400  # 1.195 from physical deletion split (dev-128)


def orth_splice_scaled(fb, l, h, lam=1e-6, alpha=1.0):
    """Forward = h bit-for-bit; backward Jacobian = alpha * P_A strictly inside col(D_A).

    No dense residual is added: every backward gradient component lies 100% in span(D_A).
    When alpha == 1.0, this reduces identically to orth_sae_attribution.orth_splice.
    """
    alpha_f = float(alpha)
    if alpha_f <= 0.0:
        raise ValueError(f'alpha must be > 0, got {alpha}')
    D_a, _ = OS._active_da_wa(fb, l, h)
    K_mat = OS.orth_solve_projection_matrix(D_a, lam=lam)
    proj = (D_a @ (K_mat @ h.unsqueeze(-1))).squeeze(-1)
    scaled_proj = alpha_f * proj if alpha_f != 1.0 else proj
    return scaled_proj + (h - scaled_proj).detach()


def dual_stream_chain_root(
    fb,
    G,
    X_feat,
    X_route,
    mode='op_sae',
    root='concept',
    lam=1e-6,
    alpha=1.0,
    concepts=None,
):
    """Dual-leaf forward graph separating OV (X_feat) and QK (X_route) gradient paths.

    Args:
      fb: FrozenBert instance
      G: PointGates evaluated at X
      X_feat: [n, T, d] leaf tensor seeding the OV value/residual stream
      X_route: [n, T, d] leaf tensor seeding the QK routing stream (numerically == X_feat)
      mode: 'op_sae' (applies alpha * P_A on OV stream) or 'attnlrp' (no intermediate SAE)
      root: 'concept' or 'margin'
      lam: ridge regularization for P_A
      alpha: linear gain multiplier on P_A (strictly inside col(D_A)); ignored for 'attnlrp'
      concepts: optional override for fb.concepts

    Returns:
      root scalar tensor [n]
    """
    if mode not in ('op_sae', 'attnlrp'):
        raise ValueError(f'unknown mode: {mode!r}')
    if root not in IFP.ROOTS:
        raise ValueError(f'unknown root: {root!r}')
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')

    n, T, d = X_feat.shape
    x_feat = X_feat
    x_route = X_route
    h_feat = None

    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self

        # QK routing stream produces attention probabilities P via AttnLRP half_rule
        q = IFP._split(a, a.query(x_route))
        k = IFP._split(a, a.key(x_route))
        S = LQ.half_rule(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
        P = torch.softmax(S, dim=-1)

        # OV feature stream uses P and x_feat
        v_feat = IFP._split(a, a.value(x_feat))
        ctx_feat = LQ.half_rule(P @ v_feat)
        r1_feat = x_feat + layer.attention.output.dense(ctx_feat.permute(0, 2, 1, 3).reshape(n, T, d))
        h_feat = IFP._ln(r1_feat, G.s1[l], layer.attention.output.LayerNorm)

        if l == fb.L - 1 and root == 'concept':
            break

        if mode == 'op_sae':
            h_feat_s = orth_splice_scaled(fb, l, h_feat, lam=lam, alpha=alpha)
        else:
            h_feat_s = h_feat

        if l == fb.L - 1:
            h_feat = h_feat_s
            break

        x_feat = GR.mlp_block(layer, h_feat_s, G.gate[l], G.s2[l], set(), value='frozen')

        # Advance QK routing stream without SAE truncation
        v_route = IFP._split(a, a.value(x_route))
        ctx_route = LQ.half_rule(P @ v_route)
        r1_route = x_route + layer.attention.output.dense(ctx_route.permute(0, 2, 1, 3).reshape(n, T, d))
        h_route = IFP._ln(r1_route, G.s1[l], layer.attention.output.LayerNorm)
        x_route = GR.mlp_block(layer, h_route, G.gate[l], G.s2[l], set(), value='frozen')

    if root == 'concept':
        return IFP._concept_root(fb, h_feat[:, 0], concepts)
    return GR.margin_head(fb, G, h_feat, set(), value='frozen')


def _content_slice(T):
    return slice(1, T - 1) if T > 2 else slice(0, T)


def _vector_alignment(a, b, c_sl):
    """Cosine similarity and Spearman rho between two 1D token vectors on content positions."""
    va = np.asarray(a, dtype=np.float64)[c_sl]
    vb = np.asarray(b, dtype=np.float64)[c_sl]
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na > 1e-30 and nb > 1e-30:
        cos = float(np.dot(va, vb) / (na * nb))
    else:
        cos = None
    rho = None
    if len(va) >= 3 and np.ptp(va) > 0 and np.ptp(vb) > 0:
        from scipy.stats import spearmanr
        val = float(spearmanr(va, vb).statistic)
        rho = val if np.isfinite(val) else None
    return dict(cosine=cos, spearman=rho)


def dual_stream_split_scores(
    fb,
    tokenizer,
    mode='op_sae',
    root='concept',
    lam=1e-6,
    alpha=1.0,
    G=None,
    dx_mask=None,
):
    """Single-backward dual-leaf separation returning (s_ov, s_qk, s_total), energy stats, and root value."""
    if G is None:
        G = IFP.PointGates(fb, fb.x0[None])
    if dx_mask is None:
        base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
        dx_mask = (fb.x0 - base_mask).detach()

    X_feat = fb.x0[None].detach().clone().requires_grad_(True)
    X_route = fb.x0[None].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        R = dual_stream_chain_root(
            fb, G, X_feat, X_route, mode=mode, root=root, lam=lam, alpha=alpha
        )
        g_ov, g_qk = torch.autograd.grad(R.sum(), (X_feat, X_route))

    g_ov = g_ov.detach()
    g_qk = g_qk.detach()
    s_ov = LQ._zero_special((dx_mask * g_ov[0]).sum(-1))
    s_qk = LQ._zero_special((dx_mask * g_qk[0]).sum(-1))
    s_total = s_ov + s_qk

    c_sl = _content_slice(fb.T)
    grad_ov_l2 = float(g_ov[0, c_sl].norm(dim=-1).mean())
    grad_qk_l2 = float(g_qk[0, c_sl].norm(dim=-1).mean())
    grad_ov_share = grad_ov_l2 / max(1e-30, grad_ov_l2 + grad_qk_l2)

    l1_ov = float(s_ov[c_sl].abs().sum())
    l1_qk = float(s_qk[c_sl].abs().sum())
    l1_total = float(s_total[c_sl].abs().sum())
    attr_ov_share = l1_ov / max(1e-30, l1_ov + l1_qk)

    stats = dict(
        grad_ov_l2=grad_ov_l2,
        grad_qk_l2=grad_qk_l2,
        grad_ov_share=grad_ov_share,
        l1_ov=l1_ov,
        l1_qk=l1_qk,
        l1_total=l1_total,
        attr_ov_share=attr_ov_share,
        root_val=float(R.detach()[0]),
    )
    finite = bool(
        torch.isfinite(g_ov).all()
        and torch.isfinite(g_qk).all()
        and torch.isfinite(s_ov).all()
        and torch.isfinite(s_qk).all()
        and torch.isfinite(R).all()
    )
    return dict(s_ov=s_ov, s_qk=s_qk, s_total=s_total, stats=stats, finite=finite)


def beta_key(beta):
    """Canonical string key for a float beta value (e.g., 1.5 -> 'beta_1p50')."""
    return f'beta_{float(beta):.2f}'.replace('.', 'p')


def alpha_key(alpha):
    """Canonical string key for a float alpha value (e.g., 1.16 -> 'alpha_1p16')."""
    return f'alpha_{float(alpha):.2f}'.replace('.', 'p')


def fuse_scores(s_ov, s_qk, beta, scale=1.0):
    """Compute scale * (beta * s_ov + s_qk) as a float64 numpy array."""
    return float(scale) * (float(beta) * np.asarray(s_ov, dtype=np.float64) + np.asarray(s_qk, dtype=np.float64))


def compute_principled_betas(rows_stats):
    """Compute dataset-level principled beta anchors from Phase 1 per-row energy stats.

    rows_stats: list of dicts with keys 'op_l1_ov', 'op_l1_qk', 'ref_l1_ov', 'ref_l1_qk'.
    Returns dict with:
      op_mean_l1_ov, op_mean_l1_qk, op_ratio,
      ref_mean_l1_ov, ref_mean_l1_qk, ref_ratio,
      beta_match_attnlrp, beta_match_del.
    """
    op_ov = float(np.mean([r['op_l1_ov'] for r in rows_stats]))
    op_qk = float(np.mean([r['op_l1_qk'] for r in rows_stats]))
    ref_ov = float(np.mean([r['ref_l1_ov'] for r in rows_stats]))
    ref_qk = float(np.mean([r['ref_l1_qk'] for r in rows_stats]))

    op_ratio = op_ov / max(1e-30, op_qk)
    ref_ratio = ref_ov / max(1e-30, ref_qk)
    beta_match_attnlrp = ref_ratio / max(1e-30, op_ratio)
    beta_match_del = DEL_OV_QK_RATIO / max(1e-30, op_ratio)

    return dict(
        op_mean_l1_ov=op_ov,
        op_mean_l1_qk=op_qk,
        op_ratio=op_ratio,
        ref_mean_l1_ov=ref_ov,
        ref_mean_l1_qk=ref_qk,
        ref_ratio=ref_ratio,
        del_target_ratio=DEL_OV_QK_RATIO,
        beta_match_attnlrp=float(beta_match_attnlrp),
        beta_match_del=float(beta_match_del),
    )


def compute_scale_factor(s_ov_list, s_qk_list, beta):
    """Compute dataset-level c(beta) so mean ||c(beta)*(beta*s_ov + s_qk)||_1 == mean ||s_ov + s_qk||_1."""
    base_l1 = []
    raw_l1 = []
    for sov, sqk in zip(s_ov_list, s_qk_list):
        a = np.asarray(sov, dtype=np.float64)
        b = np.asarray(sqk, dtype=np.float64)
        c_sl = _content_slice(len(a))
        base_l1.append(float(np.abs(a[c_sl] + b[c_sl]).sum()))
        raw_l1.append(float(np.abs(float(beta) * a[c_sl] + b[c_sl]).sum()))
    return float(np.mean(base_l1) / max(1e-30, float(np.mean(raw_l1))))


def row_balance_data(
    fb,
    tokenizer,
    alphas=DEFAULT_ALPHAS,
    betas=DEFAULT_BETAS,
    lam=1e-6,
    check_orig=False,
    check_tol=None,
):
    """Compute Phase 1 dual-leaf split (OP-SAE + AttnLRP) and Phase 2B alpha sweep for one dev row.

    Strictly concept root only.
    Returns (scores_for_eval, phase1_diag, phase2b_diag, checks).
    """
    if not fb.concepts:
        raise ValueError('row_balance_data requires at least one active concept at [CLS]')

    with torch.no_grad():
        ref_val = float(GR.real_values(fb, fb.x0[None])['concept'][0])

    G = IFP.PointGates(fb, fb.x0[None])
    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    c_sl = _content_slice(fb.T)

    # 1. AttnLRP (No-SAE) dual-leaf reference
    ref_res = dual_stream_split_scores(
        fb, tokenizer, mode='attnlrp', root='concept', lam=lam, alpha=1.0, G=G, dx_mask=dx_mask
    )

    # 2. OP-SAE (OV+QK) across alphas (alpha=1.00 is the Phase 1 baseline)
    alphas_tuple = tuple(float(a) for a in alphas)
    if not any(abs(a - 1.0) < 1e-12 for a in alphas_tuple):
        alphas_tuple = (1.0,) + alphas_tuple

    alpha_results = {}
    for a in alphas_tuple:
        ak = alpha_key(a)
        alpha_results[ak] = dual_stream_split_scores(
            fb, tokenizer, mode='op_sae', root='concept', lam=lam, alpha=a, G=G, dx_mask=dx_mask
        )

    base_op = alpha_results[alpha_key(1.0)]

    # 3. Optional exactness check vs original single-leaf implementations
    op_split_err = None
    attnlrp_split_err = None
    if check_orig:
        _, g_op_orig = OS._grad_x(
            lambda ff, GG, XX, root: OS.asym_orth_stream_chain_root(ff, GG, XX, root=root, lam=lam),
            fb, G, fb.x0[None], 'concept',
        )
        s_op_orig = LQ._zero_special((dx_mask * g_op_orig[0]).sum(-1))
        op_split_err = float((base_op['s_total'] - s_op_orig).abs().max())

        _, g_lrp_orig = OS._grad_x(
            lambda ff, GG, XX, root: LQ.attnlrp_chain_root(ff, GG, XX, gamma=1.0, root=root, check_tol=check_tol),
            fb, G, fb.x0[None], 'concept',
        )
        s_lrp_orig = LQ._zero_special((dx_mask * g_lrp_orig[0]).sum(-1))
        attnlrp_split_err = float((ref_res['s_total'] - s_lrp_orig).abs().max())

    # 4. Stream alignment between OP-SAE (alpha=1.00) and AttnLRP (No-SAE)
    align = dict(
        ov=_vector_alignment(base_op['s_ov'], ref_res['s_ov'], c_sl),
        qk=_vector_alignment(base_op['s_qk'], ref_res['s_qk'], c_sl),
        total=_vector_alignment(base_op['s_total'], ref_res['s_total'], c_sl),
    )

    # 5. Collect score vectors to be evaluated by the official ALTI evaluator
    scores_for_eval = {
        'op_sae_ov__concept': base_op['s_ov'].tolist(),
        'op_sae_qk__concept': base_op['s_qk'].tolist(),
        'op_sae_total__concept': base_op['s_total'].tolist(),
        'attnlrp_ov__concept': ref_res['s_ov'].tolist(),
        'attnlrp_qk__concept': ref_res['s_qk'].tolist(),
        'attnlrp_total__concept': ref_res['s_total'].tolist(),
    }

    # Phase 2A fixed-grid betas (beta=1.0 aliases op_sae_total__concept to avoid redundant ALTI evals)
    s_ov_np = base_op['s_ov'].numpy()
    s_qk_np = base_op['s_qk'].numpy()
    for b in betas:
        if abs(float(b) - 1.0) < 1e-12:
            continue
        bk = beta_key(b)
        scores_for_eval[f'op_sae_{bk}__concept'] = fuse_scores(s_ov_np, s_qk_np, b, scale=1.0).tolist()

    # Phase 2B alpha sweep totals (alpha=1.00 aliases op_sae_total__concept)
    phase2b_diag = {}
    for a in alphas_tuple:
        ak = alpha_key(a)
        ares = alpha_results[ak]
        phase2b_diag[ak] = dict(alpha=a, **ares['stats'])
        if abs(a - 1.0) < 1e-12:
            continue
        scores_for_eval[f'op_sae_{ak}__concept'] = ares['s_total'].tolist()

    # Forward error & finiteness checks
    max_fwd_err = max(
        abs(ref_res['stats']['root_val'] - ref_val),
        *(abs(ares['stats']['root_val'] - ref_val) for ares in alpha_results.values()),
    )
    all_finite = bool(
        ref_res['finite']
        and all(ares['finite'] for ares in alpha_results.values())
        and all(np.isfinite(np.asarray(v, dtype=np.float64)).all() for v in scores_for_eval.values())
    )

    phase1_diag = dict(
        op_sae=base_op['stats'],
        attnlrp=ref_res['stats'],
        alignment=align,
    )
    checks = dict(
        max_fwd_err=float(max_fwd_err),
        op_sae_split_err=op_split_err,
        attnlrp_split_err=attnlrp_split_err,
        finite=all_finite,
    )
    return scores_for_eval, phase1_diag, phase2b_diag, checks
