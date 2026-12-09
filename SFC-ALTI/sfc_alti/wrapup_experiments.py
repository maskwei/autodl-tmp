"""Core algorithms for the 5 wrap-up experiments (Exp 2 composite spectrum & Exp 3 P_A ablations).

Keeps sfc_alti/orth_sae_attribution.py and sfc_alti/qk_feature_interactions.py 100% backward compatible.

Provides:
  - Exp 2:
      * composite_spectral_norm_power_iter: exact JVP/VJP power iteration for sigma_max(J_{L-1 -> 0})
        on frozen-attention chains ('Real_Frozen', 'M6', 'M6_orth'), both full-sequence and [CLS]-output.
      * layerwise_grad_propagation: single-backward layerwise (l = L-1 .. 0) gradient L2 norms
        ([CLS] and content-token mean) and cosine similarity vs same-protocol Real_Frozen.
  - Exp 3:
      * specnorm_splice / m6_specnorm_chain_root: spectral-normalized SAE Jacobian J_l / sigma_max(J_l).
      * fit_layer_pca_bases / pca_splice / m6_pca_chain_root: fixed rank-k (k=64) PCA orthogonal projection
        P_{PCA,k} = U_k U_k^T on each layer's h_l activations.
"""
import math
import torch

from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import literature_qk as LQ
from . import orth_sae_attribution as OS


# ====================================================================================
# Exp 3: Spectral-Normalized Jacobian (M6_specnorm) & Fixed Rank-k PCA (M6_pca64)
# ====================================================================================
def _sae_jacobian_smax(D_a, W_a):
    """Exact spectral norm sigma_max(D_a @ W_a) per token via reduced QR on CPU float64.

    D_a: [..., d, k], W_a: [..., k, d] -> smax: [...] on D_a.device/dtype.
    """
    with torch.no_grad():
        D64 = D_a.detach().double().cpu()
        W64 = W_a.detach().double().cpu()
        _, R_d = torch.linalg.qr(D64, mode='reduced')
        _, R_w = torch.linalg.qr(W64.transpose(-1, -2), mode='reduced')
        sv = torch.linalg.svdvals(R_d @ R_w.transpose(-1, -2))
        smax = sv[..., 0]
    return smax.to(device=D_a.device, dtype=D_a.dtype)


def specnorm_splice(fb, l, h, eps=1e-12):
    """Forward = h bit-for-bit; backward Jacobian = J_l / sigma_max(J_l) where J_l = D_A W_{e,A}."""
    D_a, W_a = OS._active_da_wa(fb, l, h)
    smax = _sae_jacobian_smax(D_a, W_a).clamp_min(eps)
    jh = (D_a @ (W_a @ h.unsqueeze(-1))).squeeze(-1)
    scaled = jh / smax.unsqueeze(-1)
    return scaled + (h - scaled).detach()


def m6_specnorm_chain_root(fb, G, X, root='concept', concepts=None):
    """M6 frozen-attention chain with spectral-normalized SAE backward Jacobian J_l / sigma_max(J_l)."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    x, h = X, None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        h = GR.attention_block(layer, x, x, G.P[l], G.s1[l], set(), value='frozen')
        if l == fb.L - 1 and root == 'concept':
            break
        h = specnorm_splice(fb, l, h)
        if l == fb.L - 1:
            break
        x = GR.mlp_block(layer, h, G.gate[l], G.s2[l], set(), value='frozen')
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def fit_layer_pca_bases(layer_acts, rank=64):
    """Fit orthonormal top-`rank` PCA bases U_l [d, rank] per layer from collected h_l activations.

    layer_acts: dict[int, list[Tensor]] where each tensor has shape [T_i, d] (CPU or GPU).
    Returns:
      bases: dict[int, Tensor[d, rank]] (CPU float32, orthonormal columns)
      stats: dict[int, dict(n_tokens, explained_var_ratio, ortho_err, rank)]
    """
    bases = {}
    stats = {}
    for l, mats in sorted(layer_acts.items()):
        X = torch.cat([m.detach().double().cpu() for m in mats], dim=0)
        n_tok, d = X.shape
        r = min(int(rank), n_tok, d)
        Xc = X - X.mean(dim=0, keepdim=True)
        # SVD of centered activations: Xc = U S Vh -> top-r right singular vectors are Vh[:r].T
        _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        U_r = Vh[:r].T.contiguous()  # [d, r]
        var_all = float((S ** 2).sum())
        var_r = float((S[:r] ** 2).sum())
        evr = var_r / var_all if var_all > 1e-12 else 0.0
        eye = torch.eye(r, dtype=torch.float64)
        ortho_err = float((U_r.T @ U_r - eye).norm())
        bases[l] = U_r.float()
        stats[l] = dict(
            layer=int(l),
            n_tokens=int(n_tok),
            rank=int(r),
            explained_var_ratio=evr,
            ortho_err=ortho_err,
        )
    return bases, stats


def pca_splice(U_l, h):
    """Forward = h bit-for-bit; backward Jacobian = P_{PCA,k} = U_l U_l^T."""
    U = U_l.to(device=h.device, dtype=h.dtype)
    proj = (h @ U) @ U.T
    return proj + (h - proj).detach()


def m6_pca_chain_root(fb, G, X, pca_bases, root='concept', concepts=None):
    """M6 frozen-attention chain with fixed rank-k PCA orthogonal projection P_{PCA,k} = U_l U_l^T."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    x, h = X, None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        h = GR.attention_block(layer, x, x, G.P[l], G.s1[l], set(), value='frozen')
        if l == fb.L - 1 and root == 'concept':
            break
        h = pca_splice(pca_bases[l], h)
        if l == fb.L - 1:
            break
        x = GR.mlp_block(layer, h, G.gate[l], G.s2[l], set(), value='frozen')
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def pa_ablation_row_scores(fb, pca_bases, lam=1e-6, check_tol=None):
    """Compute concept-root frozen-attention token scores for M6, M6_specnorm, M6_pca64, M6_orth."""
    if not fb.concepts:
        raise ValueError('concept root with at least one active concept required')
    G = IFP.PointGates(fb, fb.x0[None])
    with torch.no_grad():
        ref_val = float(GR.real_values(fb, fb.x0[None])['concept'][0])

    T = fb.T
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)
    chains = [
        ('M6', lambda ff, GG, XX: IFP.frozen_root(ff, GG, XX, gamma=0., root='concept', check_tol=check_tol)),
        ('M6_specnorm', lambda ff, GG, XX: m6_specnorm_chain_root(ff, GG, XX, root='concept')),
        ('M6_pca64', lambda ff, GG, XX: m6_pca_chain_root(ff, GG, XX, pca_bases, root='concept')),
        ('M6_orth', lambda ff, GG, XX: OS.m6_orth_chain_root(ff, GG, XX, root='concept', lam=lam)),
    ]
    scores = {}
    grad_l2 = {}
    max_fwd_err = 0.0
    for name, fn in chains:
        X = fb.x0[None].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            R = fn(fb, G, X)
            g = torch.autograd.grad(R.sum(), X)[0]
        max_fwd_err = max(max_fwd_err, abs(float(R.detach()[0]) - ref_val))
        g0 = g[0].detach()
        grad_l2[name] = float(g0[c_sl].norm(dim=-1).mean())
        scores[f'{name}__concept'] = LQ._zero_special((fb.x0 * g0).sum(-1))

    checks = dict(
        max_fwd_err=max_fwd_err,
        finite=all(bool(torch.isfinite(v).all()) for v in scores.values()),
    )
    return scores, dict(grad_l2=grad_l2), checks


# ====================================================================================
# Exp 2: Real Composite Spectral Norm (Power Iteration) & Layerwise Grad Propagation
# ====================================================================================
def _forward_frozen_layers(fb, G, X, mode, lam=1e-6, check_tol=None, orth_cache=None):
    """Run frozen-attention chain and return list of pre-splice h_l tensors for l = 0 .. L-1.

    mode in {'Real_Frozen', 'M6', 'M6_orth'}.
    When orth_cache is provided (dict[int, (D_a, K_mat, h_res)]), reuses the frozen clean-point P_A
    projection matrices so X -> h_{L-1}(X) is strictly affine in X for exact JVP.
    """
    if mode not in ('Real_Frozen', 'M6', 'M6_orth'):
        raise ValueError(f'Unknown mode: {mode}')
    x = X
    hs = []
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        h = GR.attention_block(layer, x, x, G.P[l], G.s1[l], set(), value='frozen')
        hs.append(h)
        if l == fb.L - 1:
            break
        if mode == 'Real_Frozen':
            h_s = h
        elif mode == 'M6':
            h_s = IFP._splice(fb, G, l, h, 0., check_tol=check_tol)
        else:
            if orth_cache is not None and l in orth_cache:
                D_a, K_mat, h_res = orth_cache[l]
                proj = (D_a @ (K_mat @ h.unsqueeze(-1))).squeeze(-1)
                h_s = proj + h_res
            else:
                h_s = OS.orth_splice(fb, l, h, lam=lam)
        x = GR.mlp_block(layer, h_s, G.gate[l], G.s2[l], set(), value='frozen')
    return hs


def _build_orth_cache(fb, lam=1e-6):
    """Precompute clean-point (D_a, K_mat, h_res) per layer l < L-1 so P_A is strictly frozen and affine."""
    cache = {}
    with torch.no_grad():
        for l in range(fb.L - 1):
            h_clean = fb.h[l][None]
            D_a, _ = OS._active_da_wa(fb, l, h_clean)
            K_mat = OS.orth_solve_projection_matrix(D_a, lam=lam)
            proj = (D_a @ (K_mat @ h_clean.unsqueeze(-1))).squeeze(-1)
            cache[l] = (D_a.detach(), K_mat.detach(), (h_clean - proj).detach())
    return cache


def composite_spectral_norm_power_iter(
    fb,
    G,
    mode,
    n_iters=25,
    cls_only=False,
    lam=1e-6,
    seed=42,
    check_tol=None,
):
    """Compute sigma_max(J_{L-1 -> 0}) of the frozen-attention chain via exact JVP/VJP power iteration.

    Because the frozen-attention chain h_{L-1}(X) is strictly affine in X (all gates, SAE active sets,
    and precomputed clean-point P_A matrices are detached constants):
      VJP: v = J^T u = grad(<y(X), u>, X)            (first-order autograd only)
      JVP: w = J v   = (y(X0 + s * v) - y(X0)) / s   (exact affine difference under no_grad, zero double-backward)
    """
    orth_cache = _build_orth_cache(fb, lam=lam) if mode == 'M6_orth' else None
    X0 = fb.x0[None].detach()
    X = X0.clone().requires_grad_(True)
    with torch.enable_grad():
        hs = _forward_frozen_layers(fb, G, X, mode=mode, lam=lam, check_tol=check_tol, orth_cache=orth_cache)
        y = hs[-1][:, 0:1, :] if cls_only else hs[-1]
        y0 = y.detach()

        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        u = torch.randn(y.shape, generator=gen, dtype=torch.float64).to(device=y.device, dtype=y.dtype)
        u = u / u.norm().clamp_min(1e-12)

        scale = max(1.0, float(X0.norm()))
        sigma_prev = 0.0
        sigma = 0.0
        rel_change = 1.0
        for it in range(int(n_iters)):
            # VJP: v = J^T u (first-order only)
            keep = (it < int(n_iters) - 1)
            v = torch.autograd.grad(y, X, grad_outputs=u, retain_graph=keep)[0].detach()
            v_norm = float(v.norm())
            if v_norm < 1e-12:
                sigma = 0.0
                rel_change = 0.0
                break
            v = v / v_norm

            # Exact JVP via affine forward difference (no double-backward, 100% CUDA deterministic)
            with torch.no_grad():
                hs_p = _forward_frozen_layers(fb, G, X0 + scale * v, mode=mode, lam=lam, check_tol=None, orth_cache=orth_cache)
                y_p = hs_p[-1][:, 0:1, :] if cls_only else hs_p[-1]
                w = (y_p - y0) / scale
            sigma = float(w.norm())
            if sigma < 1e-12:
                rel_change = 0.0
                break
            u = w / sigma
            if it > 0 and sigma_prev > 1e-12:
                rel_change = abs(sigma - sigma_prev) / max(1e-12, sigma)
            sigma_prev = sigma

    return dict(sigma_max=float(sigma), rel_change=float(rel_change), n_iters=int(n_iters))


def _cos_sim(a, b, eps=1e-12):
    """Cosine similarity along last dim; returns tensor of shape a.shape[:-1]."""
    num = (a * b).sum(dim=-1)
    den = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(eps)
    return num / den


def layerwise_grad_propagation(fb, G, root='concept', lam=1e-6, check_tol=None):
    """Compute layerwise (l = 0 .. L-1) gradient L2 norms and cosine similarities vs Real_Frozen.

    Uses retain_grad() + single backward() per mode to capture exact total gradients dR / dh_l
    at every layer l = 0 .. L-1 (plus input x0).
    """
    if root == 'concept' and not fb.concepts:
        raise ValueError('concept root with at least one active concept required')

    T = fb.T
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)
    modes = ('Real_Frozen', 'M6', 'M6_orth')
    grads_by_mode = {}
    fwd_vals = {}

    for mode in modes:
        X = fb.x0[None].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            hs = _forward_frozen_layers(fb, G, X, mode=mode, lam=lam, check_tol=check_tol)
            for h in hs:
                h.retain_grad()
            if root == 'concept':
                R = IFP._concept_root(fb, hs[-1][:, 0], fb.concepts)
            else:
                h_last = hs[-1]
                if mode == 'M6':
                    h_last = IFP._splice(fb, G, fb.L - 1, h_last, 0., check_tol=check_tol)
                elif mode == 'M6_orth':
                    h_last = OS.orth_splice(fb, fb.L - 1, h_last, lam=lam)
                R = GR.margin_head(fb, G, h_last, set(), value='frozen')
            R.sum().backward()
        fwd_vals[mode] = float(R.detach()[0])
        grads_by_mode[mode] = dict(
            x0=X.grad[0].detach().double().cpu(),
            h=[h.grad[0].detach().double().cpu() for h in hs],
        )

    ref_h = grads_by_mode['Real_Frozen']['h']
    ref_x0 = grads_by_mode['Real_Frozen']['x0']

    layers = []
    for l in range(fb.L):
        row = dict(layer=l)
        for mode in modes:
            g = grads_by_mode[mode]['h'][l]
            row[f'{mode}_cls_l2'] = float(g[0].norm())
            row[f'{mode}_content_l2'] = float(g[c_sl].norm(dim=-1).mean())
            row[f'{mode}_cos_cls'] = float(_cos_sim(g[0], ref_h[l][0]))
            row[f'{mode}_cos_content'] = float(_cos_sim(g[c_sl], ref_h[l][c_sl]).mean())
            row[f'{mode}_cos_all'] = float(_cos_sim(g.reshape(-1), ref_h[l].reshape(-1)))
        layers.append(row)

    x0_stats = {}
    for mode in modes:
        g = grads_by_mode[mode]['x0']
        x0_stats[f'{mode}_cls_l2'] = float(g[0].norm())
        x0_stats[f'{mode}_content_l2'] = float(g[c_sl].norm(dim=-1).mean())
        x0_stats[f'{mode}_cos_cls'] = float(_cos_sim(g[0], ref_x0[0]))
        x0_stats[f'{mode}_cos_content'] = float(_cos_sim(g[c_sl], ref_x0[c_sl]).mean())
        x0_stats[f'{mode}_cos_all'] = float(_cos_sim(g.reshape(-1), ref_x0.reshape(-1)))

    with torch.no_grad():
        real_val = float(GR.real_values(fb, fb.x0[None])[root][0])
    max_fwd_err = max(abs(v - real_val) for v in fwd_vals.values())

    return dict(layers=layers, x0=x0_stats, max_fwd_err=max_fwd_err)
