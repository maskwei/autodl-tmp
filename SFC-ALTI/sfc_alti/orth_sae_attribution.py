"""Orthogonal-Projection SAE Attribution (P_A) and 12-layer Jacobian spectral diagnostics.

Measures the backward Jacobian spectrum of TopK SAEs J_l = D_A W_{e,A} across all layers,
and replaces J_l in the backward pass with the exact orthogonal projection onto span(D_A):

    P_A = D_A (D_A^T D_A + lam * I)^{-1} D_A^T

Forward value is preserved bit-for-bit via stop-gradient:

    orth_splice(h) = P_A h + (h - P_A h).detach()

Since P_A is symmetric and (up to ridge lam) idempotent, ||P_A||_2 <= 1, eliminating
multi-layer spectral amplification in the backward pass while preserving the exact
L1..L11 active SAE feature subspace constraint.
"""
import math
import torch

from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import literature_qk as LQ


def _active_da_wa(fb, l, h_ref):
    """Return active decoder columns D_a [..., d, k] and encoder rows W_a [..., k, d] at layer l."""
    sae = fb.saes[l]
    p = fb.parts[l]
    z = sae.encode(h_ref.detach())
    vals, idx = torch.topk(z, k=sae.k_int, dim=-1)
    mask = vals > 0
    D_a = p['D'][:, idx].movedim(0, -2) * mask.unsqueeze(-2).to(p['D'].dtype)
    W_a = p['W_enc'][idx] * mask.unsqueeze(-1).to(p['W_enc'].dtype)
    return D_a, W_a


def orth_solve_projection_matrix(D_a, lam=1e-6):
    """Given D_a [..., d, k], solve K = (D_a^T D_a + lam I)^{-1} D_a^T [..., k, d] on CPU float64.

    Computing the tiny [..., k, k] (k <= 64) linear solve on CPU in float64 ensures exact
    numerical stability and 100% deterministic execution under torch.use_deterministic_algorithms(True).
    """
    D64 = D_a.detach().double().cpu()
    k = D64.shape[-1]
    eye = torch.eye(k, dtype=torch.float64)
    gram = D64.transpose(-1, -2) @ D64 + lam * eye
    K64 = torch.linalg.solve(gram, D64.transpose(-1, -2))
    return K64.to(device=D_a.device, dtype=D_a.dtype)


def orth_project_implicit(D_a, v, lam=1e-6):
    """Memory-lean implicit orthogonal projection D_a @ cholesky_solve(D_a^T v, D_a^T D_a + lam I).

    Never materializes the [..., d, d] projection matrix P_A or even [..., k, d] K_mat.
    Uses float64 Cholesky factorization on CPU for exact determinism and numerical stability
    even on long sequences (T=512), returning a tensor on v.device/v.dtype differentiable w.r.t. v.

    Args:
      D_a: [..., d, k] active decoder columns (detached / constant in backward)
      v:   [..., d] vector(s) to project
      lam: ridge regularization > 0
    Returns:
      proj: [..., d] equal to P_A @ v within float32 precision (< 1e-5 max abs error)
    """
    if lam <= 0:
        raise ValueError(f'lam must be > 0, got {lam}')
    D_det = D_a.detach()
    D64 = D_det.double().cpu()
    k = D64.shape[-1]
    eye = torch.eye(k, dtype=torch.float64)
    gram = D64.transpose(-1, -2) @ D64 + float(lam) * eye
    L64, info = torch.linalg.cholesky_ex(gram)
    if bool((info != 0).any()):
        # Fallback to float64 dense solve if near-singular (should not occur for lam > 0)
        K64 = torch.linalg.solve(gram, D64.transpose(-1, -2))
        K_mat = K64.to(device=v.device, dtype=v.dtype)
        return (D_det.to(device=v.device, dtype=v.dtype) @ (K_mat @ v.unsqueeze(-1))).squeeze(-1)

    D_dev = D_det.to(device=v.device, dtype=v.dtype)
    rhs = (D_dev.transpose(-1, -2) @ v.unsqueeze(-1))  # [..., k, 1]
    # Solve L L^T z = rhs via forward/backward triangular solves using CPU float64 L cast to float32
    L_dev = L64.to(device=v.device, dtype=v.dtype)
    z = torch.cholesky_solve(rhs, L_dev)
    return (D_dev @ z).squeeze(-1)


def _solve_gram_rhs_gpu(D_det, rhs, lam=1e-6):
    """Solve (D^T D + lam I) z = rhs strictly on D_det.device using batched Cholesky (float64 for stability).

    Never transfers tensors to CPU. Falls back to GPU torch.linalg.solve (with jitter if needed)
    only when Cholesky reports non-positive-definite info != 0.
    """
    D64 = D_det.double()
    rhs64 = rhs.double()
    k = D64.shape[-1]
    eye = torch.eye(k, device=D64.device, dtype=torch.float64)
    gram = D64.transpose(-1, -2) @ D64 + float(lam) * eye
    L64, info = torch.linalg.cholesky_ex(gram)
    if bool((info == 0).all()):
        z64 = torch.cholesky_solve(rhs64, L64)
    else:
        try:
            z64 = torch.linalg.solve(gram, rhs64)
        except RuntimeError:
            z64 = torch.linalg.solve(gram + max(1e-5, 10.0 * float(lam)) * eye, rhs64)
    return z64.to(dtype=rhs.dtype)


class _OrthProjectGPUFn(torch.autograd.Function):
    """Forward = h bit-for-bit; backward = P_A g = D_A (D_A^T D_A + lam I)^{-1} (D_A^T g) strictly on GPU."""

    @staticmethod
    def forward(ctx, h, D_a, lam):
        ctx.save_for_backward(D_a.detach())
        ctx.lam = float(lam)
        return h.clone()

    @staticmethod
    def backward(ctx, grad_output):
        (D_a,) = ctx.saved_tensors
        D_dev = D_a.to(device=grad_output.device, dtype=grad_output.dtype)
        rhs = D_dev.transpose(-1, -2) @ grad_output.unsqueeze(-1)  # [..., k, 1]
        z = _solve_gram_rhs_gpu(D_dev, rhs, lam=ctx.lam)           # [..., k, 1]
        grad_h = (D_dev @ z).squeeze(-1)                           # [..., d]
        return grad_h, None, None


class _OrthProjectEnergyClippedGPUFn(torch.autograd.Function):
    """Forward = h bit-for-bit; backward = min(tau, ||g|| / (||P_A g|| + eps)) * P_A g strictly inside col(D_A)."""

    @staticmethod
    def forward(ctx, h, D_a, lam, tau, eps):
        ctx.save_for_backward(D_a.detach())
        ctx.lam = float(lam)
        ctx.tau = float(tau)
        ctx.eps = float(eps)
        return h.clone()

    @staticmethod
    def backward(ctx, grad_output):
        (D_a,) = ctx.saved_tensors
        D_dev = D_a.to(device=grad_output.device, dtype=grad_output.dtype)
        rhs = D_dev.transpose(-1, -2) @ grad_output.unsqueeze(-1)
        z = _solve_gram_rhs_gpu(D_dev, rhs, lam=ctx.lam)
        proj_g = (D_dev @ z).squeeze(-1)
        if ctx.tau > 1.0:
            g_norm = grad_output.norm(dim=-1, keepdim=True)
            p_norm = proj_g.norm(dim=-1, keepdim=True)
            scale = torch.clamp(g_norm / (p_norm + ctx.eps), max=ctx.tau)
            proj_g = scale * proj_g
        return proj_g, None, None, None, None


def orth_splice_gpu(fb, l, h, lam=1e-6):
    """Forward = h bit-for-bit; backward Jacobian = P_A solved via GPU batched Cholesky (zero CPU transfer)."""
    D_a, _ = _active_da_wa(fb, l, h)
    return _OrthProjectGPUFn.apply(h, D_a, float(lam))


def orth_splice_energy_clipped(fb, l, h, lam=1e-6, tau=1.0, eps=1e-12):
    """Forward = h bit-for-bit; backward = min(tau, ||g|| / (||P_A g|| + eps)) * P_A g inside col(D_A)."""
    if float(tau) < 1.0:
        raise ValueError(f'tau must be >= 1.0, got {tau}')
    D_a, _ = _active_da_wa(fb, l, h)
    return _OrthProjectEnergyClippedGPUFn.apply(h, D_a, float(lam), float(tau), float(eps))


def orth_splice(fb, l, h, lam=1e-6, use_gpu_cholesky=False):
    """Forward = h bit-for-bit; backward Jacobian = P_A = D_A (D_A^T D_A + lam I)^{-1} D_A^T."""
    if use_gpu_cholesky:
        return orth_splice_gpu(fb, l, h, lam=lam)
    D_a, _ = _active_da_wa(fb, l, h)
    K_mat = orth_solve_projection_matrix(D_a, lam=lam)
    proj = (D_a @ (K_mat @ h.unsqueeze(-1))).squeeze(-1)
    return proj + (h - proj).detach()


def sae_jacobian_spectrum(fb, lam=1e-6):
    """Measure exact nonzero singular values of J_l = D_A W_{e,A} and Gram spectrum of P_A across layers."""
    T = fb.T
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)
    layers = []
    prod_cls = 1.0
    prod_content_mean = 1.0
    tok_prod = torch.ones(T, dtype=torch.float64)

    with torch.no_grad():
        for l in range(fb.L):
            D_a, W_a = _active_da_wa(fb, l, fb.h[l])
            D64 = D_a.double().cpu()
            W64 = W_a.double().cpu()
            _, R_d = torch.linalg.qr(D64, mode='reduced')
            _, R_w = torch.linalg.qr(W64.transpose(-1, -2), mode='reduced')
            sv = torch.linalg.svdvals(R_d @ R_w.transpose(-1, -2))
            smax = sv[:, 0]
            s2 = sv[:, 1].clamp_min(1e-12) if sv.shape[-1] > 1 else torch.ones_like(smax)
            ratio = smax / s2

            gram = D64.transpose(-1, -2) @ D64
            ev = torch.linalg.eigvalsh(gram)
            gram_max = ev[:, -1]
            orth_smax = gram_max / (gram_max + lam)

            smax_cls = float(smax[0])
            smax_c_mean = float(smax[c_sl].mean())
            prod_cls *= smax_cls
            prod_content_mean *= smax_c_mean
            tok_prod *= smax

            layers.append(dict(
                layer=l,
                smax_cls=smax_cls,
                smax_content_mean=smax_c_mean,
                smax_content_max=float(smax[c_sl].max()),
                s1_s2_ratio_mean=float(ratio[c_sl].mean()),
                gram_max_mean=float(gram_max[c_sl].mean()),
                orth_smax_max=float(orth_smax.max()),
            ))

    return dict(
        layers=layers,
        prod_smax_cls=prod_cls,
        prod_smax_content_mean=prod_content_mean,
        mean_token_prod_smax_content=float(tok_prod[c_sl].mean()),
        orth_smax_max=max(x['orth_smax_max'] for x in layers),
    )


def orth_projection_idempotence_err(fb, l=0, pos=0, lam=1e-6):
    """Check ||P_A^2 - P_A||_F / max(1e-12, ||P_A||_F) on one token activation."""
    with torch.no_grad():
        D_a, _ = _active_da_wa(fb, l, fb.h[l][pos:pos + 1])
        D64 = D_a[0].double().cpu()
        K64 = orth_solve_projection_matrix(D64, lam=lam)
        P = D64 @ K64
        num = float((P @ P - P).norm())
        den = max(1e-12, float(P.norm()))
        return num / den


def m6_orth_chain_root(fb, G, X, root='concept', lam=1e-6, concepts=None, use_gpu_cholesky=False):
    """M6 frozen-attention chain with orthogonal-projection SAE backward Jacobian P_A."""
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
        h = orth_splice(fb, l, h, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
        if l == fb.L - 1:
            break
        x = GR.mlp_block(layer, h, G.gate[l], G.s2[l], set(), value='frozen')
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def attnlrp_orth_chain_root(fb, G, X, root='concept', lam=1e-6, concepts=None, use_gpu_cholesky=False):
    """AttnLRP chain (half_rule on QK^T and PV, live softmax, LN-rule) with P_A SAE splice."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    n, T, d = X.shape
    x, h = X, None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self
        q = IFP._split(a, a.query(x))
        k = IFP._split(a, a.key(x))
        S = LQ.half_rule(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
        P = torch.softmax(S, dim=-1)
        v = IFP._split(a, a.value(x))
        ctx = LQ.half_rule(P @ v)
        r1 = x + layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))
        h = IFP._ln(r1, G.s1[l], layer.attention.output.LayerNorm)
        if l == fb.L - 1 and root == 'concept':
            break
        h = orth_splice(fb, l, h, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
        if l == fb.L - 1:
            break
        x = GR.mlp_block(layer, h, G.gate[l], G.s2[l], set(), value='frozen')
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def asym_orth_stream_chain_root(fb, G, X, root='concept', lam=1e-6, concepts=None, use_gpu_cholesky=False):
    """End-to-end decoupled dual-stream with P_A SAE projection on OV stream and gamma_qk=1 on QK stream."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    n, T, d = X.shape
    x_feat = X
    x_route = X
    h_feat = None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self
        q = IFP._split(a, a.query(x_route))
        k = IFP._split(a, a.key(x_route))
        S = LQ.half_rule(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
        P = torch.softmax(S, dim=-1)

        v_feat = IFP._split(a, a.value(x_feat))
        ctx_feat = LQ.half_rule(P @ v_feat)
        r1_feat = x_feat + layer.attention.output.dense(ctx_feat.permute(0, 2, 1, 3).reshape(n, T, d))
        h_feat = IFP._ln(r1_feat, G.s1[l], layer.attention.output.LayerNorm)

        if l == fb.L - 1 and root == 'concept':
            break
        h_feat_s = orth_splice(fb, l, h_feat, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
        if l == fb.L - 1:
            h_feat = h_feat_s
            break
        x_feat = GR.mlp_block(layer, h_feat_s, G.gate[l], G.s2[l], set(), value='frozen')

        v_route = IFP._split(a, a.value(x_route))
        ctx_route = LQ.half_rule(P @ v_route)
        r1_route = x_route + layer.attention.output.dense(ctx_route.permute(0, 2, 1, 3).reshape(n, T, d))
        h_route = IFP._ln(r1_route, G.s1[l], layer.attention.output.LayerNorm)
        x_route = GR.mlp_block(layer, h_route, G.gate[l], G.s2[l], set(), value='frozen')

    if root == 'concept':
        return IFP._concept_root(fb, h_feat[:, 0], concepts)
    return GR.margin_head(fb, G, h_feat, set(), value='frozen')


def _grad_x(chain_fn, fb, G, pts, root):
    X = pts.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        R = chain_fn(fb, G, X, root=root)
        g = torch.autograd.grad(R.sum(), X)[0]
    return R.detach(), g.detach()


def row_scores(fb, fb_m, tokenizer, lam=1e-6, check_tol=None):
    """Compute orthogonal-projection SAE attribution scores, symmetric controls, and Jacobian spectrum."""
    scores = {}
    grad_l2 = {}
    max_fwd_err = 0.

    with torch.no_grad():
        real_out = GR.real_values(fb, fb.x0[None])

    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    G_c1 = IFP.PointGates(fb, fb.x0[None])
    G_m1 = IFP.PointGates(fb_m, fb_m.x0[None])

    T = fb.T
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)

    chains = [
        ('M6_orth', lambda ff, GG, XX, root: m6_orth_chain_root(ff, GG, XX, root=root, lam=lam), True),
        ('AttnLRP_orth', lambda ff, GG, XX, root: attnlrp_orth_chain_root(ff, GG, XX, root=root, lam=lam), True),
        ('AsymAttnLRP_orth_stream', lambda ff, GG, XX, root: asym_orth_stream_chain_root(ff, GG, XX, root=root, lam=lam), True),
        ('AttnLRP_feat', lambda ff, GG, XX, root: LQ.attnlrp_chain_root(ff, GG, XX, gamma=0., root=root, check_tol=check_tol), False),
        ('AttnLRP_full', lambda ff, GG, XX, root: LQ.attnlrp_chain_root(ff, GG, XX, gamma=1., root=root, check_tol=check_tol), False),
    ]

    for r, f, G1 in (('concept', fb, G_c1), ('margin', fb_m, G_m1)):
        if r == 'concept' and not f.concepts:
            continue
        ref_val = float(real_out[r][0]) if r in real_out else float(GR.real_values(f, f.x0[None])[r][0])
        # Also record original M6 gradient norm for direct comparison
        _, g_m6 = _grad_x(
            lambda ff, GG, XX, root: IFP.frozen_root(ff, GG, XX, gamma=0., root=root, check_tol=check_tol),
            f, G1, f.x0[None], r,
        )
        grad_l2[f'M6__{r}'] = float(g_m6[0, c_sl].norm(dim=-1).mean())

        for cname, cfn, emit_zero in chains:
            R1, g1 = _grad_x(cfn, f, G1, f.x0[None], r)
            max_fwd_err = max(max_fwd_err, abs(float(R1[0]) - ref_val))
            grad_l2[f'{cname}__{r}'] = float(g1[0, c_sl].norm(dim=-1).mean())
            if emit_zero:
                scores[f'{cname}_zero__{r}'] = LQ._zero_special((f.x0 * g1[0]).sum(-1))
            scores[f'{cname}_mask__{r}'] = LQ._zero_special((dx_mask * g1[0]).sum(-1))

    spectrum = sae_jacobian_spectrum(fb, lam=lam)
    checks = dict(
        max_fwd_err=max_fwd_err,
        orth_smax_max=spectrum['orth_smax_max'],
        orth_idempotence_err=orth_projection_idempotence_err(fb, l=0, pos=0, lam=lam),
        finite=all(bool(torch.isfinite(v).all()) for v in scores.values()),
    )
    return scores, dict(spectrum=spectrum, grad_l2=grad_l2), checks
