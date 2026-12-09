"""Asymmetric OV/QK Conservative Concept Attribution (AsymAttnLRP): original local vs improved dual-stream.

Both variants preserve the causally weighted L11 concept root and AttnLRP (ICML 2024) conservative rules:
  - half_rule (0.5 z + 0.5 stop_grad(z)) on BOTH bilinear products Q K^T / sqrt(d_h) and P V
  - live softmax
  - LN-rule (detached clean std sigma, live mean)
  - Identity-rule (detached Phi(u) = GELU(u)/u and detached tanh(v)/v)

Two architectural variants compared side-by-side against symmetric controls (AttnLRP_feat, AttnLRP_full):
1. Original Plan 1 (asym_local_chain_root, 'AsymAttnLRP_local'):
   Per-splice dual copy (h_ov with gamma_ov=0, h_qk with gamma_qk=1) feeding V/residual vs Q/K at the next layer.
2. Improved Plan 1 (asym_stream_chain_root, 'AsymAttnLRP_stream'):
   End-to-end decoupled parallel streams (x_feat with gamma_ov=0, x_route with gamma_qk=1) with identical clean
   forward values; x_route computes all Q/K projections and softmax patterns without touching SAE truncation across
   any upstream layer, while x_feat routes OV values/residuals through the 12-layer TopK SAE feature path.

Reduction property (checked in sanity & unit tests):
When gamma_ov == gamma_qk == g in {0, 1}, BOTH chains match literature_qk.attnlrp_chain_root(..., gamma=g)
in both forward values and input gradients.
"""
import math
import torch

from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import literature_qk as LQ


def asym_local_chain_root(fb, G, X, gamma_ov=0., gamma_qk=1., root='concept', concepts=None, check_tol=None,
                          share_equal=True):
    """Original Plan 1: per-splice dual copy (gamma_ov for V/residual, gamma_qk for Q/K) with AttnLRP rules."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    n, T, d = X.shape
    x_ov = x_qk = X
    h = None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self
        q = IFP._split(a, a.query(x_qk))
        k = IFP._split(a, a.key(x_qk))
        S = LQ.half_rule(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
        P = torch.softmax(S, dim=-1)
        v = IFP._split(a, a.value(x_ov))
        ctx = LQ.half_rule(P @ v)
        r1 = x_ov + layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))
        h = IFP._ln(r1, G.s1[l], layer.attention.output.LayerNorm)
        if l == fb.L - 1 and root == 'concept':
            break
        h_ov = IFP._splice(fb, G, l, h, gamma_ov, check_tol)
        if l == fb.L - 1:
            h = h_ov
            break
        x_ov = GR.mlp_block(layer, h_ov, G.gate[l], G.s2[l], set(), value='frozen')
        if share_equal and gamma_qk == gamma_ov:
            x_qk = x_ov
        else:
            h_qk = IFP._splice(fb, G, l, h, gamma_qk, check_tol)
            x_qk = GR.mlp_block(layer, h_qk, G.gate[l], G.s2[l], set(), value='frozen')
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def asym_stream_chain_root(fb, G, X, gamma_ov=0., gamma_qk=1., root='concept', concepts=None, check_tol=None,
                           share_equal=True):
    """Improved Plan 1: end-to-end decoupled parallel OV (gamma_ov) and QK-routing (gamma_qk) streams."""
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
        h_feat_s = IFP._splice(fb, G, l, h_feat, gamma_ov, check_tol)
        if l == fb.L - 1:
            h_feat = h_feat_s
            break

        x_feat = GR.mlp_block(layer, h_feat_s, G.gate[l], G.s2[l], set(), value='frozen')
        if share_equal and gamma_qk == gamma_ov:
            x_route = x_feat
        else:
            v_route = IFP._split(a, a.value(x_route))
            ctx_route = LQ.half_rule(P @ v_route)
            r1_route = x_route + layer.attention.output.dense(ctx_route.permute(0, 2, 1, 3).reshape(n, T, d))
            h_route = IFP._ln(r1_route, G.s1[l], layer.attention.output.LayerNorm)
            h_route_s = IFP._splice(fb, G, l, h_route, gamma_qk, check_tol)
            x_route = GR.mlp_block(layer, h_route_s, G.gate[l], G.s2[l], set(), value='frozen')

    if root == 'concept':
        return IFP._concept_root(fb, h_feat[:, 0], concepts)
    return GR.margin_head(fb, G, h_feat, set(), value='frozen')


def _grad_x(chain_fn, fb, G, pts, gamma_ov, gamma_qk, root, check_tol=None, share_equal=True):
    X = pts.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        R = chain_fn(fb, G, X, gamma_ov=gamma_ov, gamma_qk=gamma_qk, root=root, check_tol=check_tol,
                     share_equal=share_equal)
        g = torch.autograd.grad(R.sum(), X)[0]
    return R.detach(), g.detach()


def _rel_grad_diff(a, b):
    return float((a - b).abs().max()) / max(1e-12, float(b.abs().max()))


def row_scores(fb, fb_m, tokenizer, ig_m=4, check_tol=None, check_reduction=True):
    """Compute symmetric controls + original AsymAttnLRP_local + improved AsymAttnLRP_stream across baselines.

    Baselines:
      - zero: x0 * grad(x0)
      - mask: (x0 - b_mask) * grad(x0)
      - ig{m}: (x0 - b_mask) * mean_{alpha in midpoint(m)} grad(x(alpha))
    """
    scores = {}
    max_fwd_err = 0.
    local_red_err = 0. if check_reduction else None
    stream_red_err = 0. if check_reduction else None

    with torch.no_grad():
        real_out = GR.real_values(fb, fb.x0[None])

    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    pts_ig = IFP.path_points(fb.x0, base_mask, IFP.alphas(ig_m, 'midpoint'))

    G_c1 = IFP.PointGates(fb, fb.x0[None])
    G_m1 = IFP.PointGates(fb_m, fb_m.x0[None])
    G_cig = IFP.PointGates(fb, pts_ig)
    G_mig = IFP.PointGates(fb_m, pts_ig)

    for r, f, G1, Gig in (('concept', fb, G_c1, G_cig), ('margin', fb_m, G_m1, G_mig)):
        if r == 'concept' and not f.concepts:
            continue
        ref_val = float(real_out[r][0]) if r in real_out else float(GR.real_values(f, f.x0[None])[r][0])

        # Symmetric controls (1-step at x0) + reduction exactness checks (share_equal=False exercises dual branches)
        for name, gamma in (('feat', 0.), ('full', 1.)):
            R_ref, g_ref = _grad_x(
                lambda ff, GG, XX, gamma_ov, gamma_qk, root, check_tol=None, share_equal=True: LQ.attnlrp_chain_root(
                    ff, GG, XX, gamma=gamma_ov, root=root, check_tol=check_tol
                ),
                f, G1, f.x0[None], gamma, gamma, r, check_tol,
            )
            max_fwd_err = max(max_fwd_err, abs(float(R_ref[0]) - ref_val))
            scores[f'AttnLRP_{name}_zero__{r}'] = LQ._zero_special((f.x0 * g_ref[0]).sum(-1))
            scores[f'AttnLRP_{name}_mask__{r}'] = LQ._zero_special((dx_mask * g_ref[0]).sum(-1))

            if check_reduction:
                R_loc_eq, g_loc_eq = _grad_x(
                    asym_local_chain_root, f, G1, f.x0[None], gamma, gamma, r, check_tol, share_equal=False
                )
                R_str_eq, g_str_eq = _grad_x(
                    asym_stream_chain_root, f, G1, f.x0[None], gamma, gamma, r, check_tol, share_equal=False
                )
                max_fwd_err = max(max_fwd_err, abs(float(R_loc_eq[0]) - ref_val), abs(float(R_str_eq[0]) - ref_val))
                local_red_err = max(local_red_err, _rel_grad_diff(g_loc_eq, g_ref))
                stream_red_err = max(stream_red_err, _rel_grad_diff(g_str_eq, g_ref))

        # Original Plan 1 (local) and Improved Plan 1 (stream): 1-step (zero / mask) + m-step midpoint (ig4)
        for vname, cfn in (('local', asym_local_chain_root), ('stream', asym_stream_chain_root)):
            R1, g1 = _grad_x(cfn, f, G1, f.x0[None], 0., 1., r, check_tol)
            max_fwd_err = max(max_fwd_err, abs(float(R1[0]) - ref_val))
            scores[f'AsymAttnLRP_{vname}_zero__{r}'] = LQ._zero_special((f.x0 * g1[0]).sum(-1))
            scores[f'AsymAttnLRP_{vname}_mask__{r}'] = LQ._zero_special((dx_mask * g1[0]).sum(-1))

            _, gig = _grad_x(cfn, f, Gig, pts_ig, 0., 1., r, check_tol)
            scores[f'AsymAttnLRP_{vname}_ig{ig_m}__{r}'] = LQ._zero_special((dx_mask * gig.mean(0)).sum(-1))

    checks = dict(
        max_fwd_err=max_fwd_err,
        local_reduces_to_attnlrp=local_red_err,
        stream_reduces_to_attnlrp=stream_red_err,
        finite=all(bool(torch.isfinite(v).all()) for v in scores.values()),
    )
    return scores, checks
