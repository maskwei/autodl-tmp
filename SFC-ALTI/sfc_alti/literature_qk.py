"""Literature-grounded QK attribution methods (2023-2026) for BERT + TopK SAEs.

Implements three distinct literature families in pure, deterministic PyTorch (no cumsum, no edits to existing modules):

1. AttnLRP (Achtibat et al., ICML 2024):
   Single backward pass Input x Gradient with stop-gradient LRP rules:
   - half_rule (0.5 z + 0.5 stop_grad(z)) on BOTH bilinear matmuls (Q K^T / sqrt(d_h) and P V)
   - standard softmax (Prop. 3.1)
   - LN-rule (detached clean std sigma, live mean) on LN1 and LN2
   - Identity-rule (detached Phi(u) = GELU(u)/u, detached tanh(v)/v)
   - gamma = 1 (AttnLRP_full) and gamma = 0 M6 SAE feature path (AttnLRP_feat)

2. EAP-IG + AttnLRP (Hanna et al., COLM 2024 + Achtibat et al., ICML 2024):
   m = 8 midpoint steps from [MASK] baseline to x0 with fresh PointGates at each point and AttnLRP backward pass
   (AttnLRP_IG8_full, AttnLRP_IG8_feat).

3. 3-Step DecompX + Exact 2nd-Order Bilinear dS + AtP* Real Masked Softmax + RelP/M6
   (Modarressi et al., ACL 2023; Elhage et al. 2021 / Anthropic 2025 / REAP 2026; Kramar et al., AtP* 2024;
    Jafari et al., RelP 2025):
   - Step 1: Track additive DecompX token subvectors Z [T_c, T, d] and bias B [T, d] (full or TopK SAE feature-filtered),
     recompute REAL LN2 before layer l >= 1 Q/K projections (avoiding frozen-LN denominator collapse), and compute
     exact 2nd-order bilinear logit change dS_l = (dQ K^T + Q dK^T + dQ dK^T) / sqrt(d_h). Also includes a 1-hop
     exact-attention counterfactual variant (hop1).
   - Step 2: Recompute REAL masked softmax P_hat^{(-t)} = softmax_{k != t}(S_clean + dS_l^{(t)}).
   - Step 3: Propagate pattern changes P_clean - P_hat^{(-t)} to concept/margin roots via pattern gradients G_real,
     G_frozen (RelP gamma=1), and G_feat (M6 gamma=0), plus combined M6 + AtP* QK variants and offline score diagnostics.
"""
import math
import torch
import torch.nn.functional as Fn

from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import attention_edge as AE


def half_rule(z):
    """AttnLRP uniform bilinear split: forward value z unchanged, backward gradient scaled by 0.5."""
    return 0.5 * z + 0.5 * z.detach()


def _split1(a, y):
    """[T, H*dk] -> [H, T, dk]."""
    T = y.shape[0]
    return y.view(T, a.num_attention_heads, a.attention_head_size).permute(1, 0, 2)


def _split_b(a, y):
    """[..., T, H*dk] -> [..., H, T, dk]."""
    *lead, T, _ = y.shape
    return y.view(*lead, T, a.num_attention_heads, a.attention_head_size).permute(*range(len(lead)), -2, -3, -1)


def _merge_b(ctx):
    """[..., H, T, dk] -> [..., T, H*dk]."""
    *lead, H, T, dk = ctx.shape
    return ctx.permute(*range(len(lead)), -2, -3, -1).reshape(*lead, T, H * dk)


def _zero_special(scores):
    """Zero [CLS] (0) and [SEP] (T-1) entries and return float64 CPU tensor [T]."""
    out = scores.detach().double().cpu().clone()
    out[0] = 0.
    if out.numel() > 1:
        out[-1] = 0.
    return out


# ====================================================================================
# Family 1 & 2: AttnLRP and EAP-IG + AttnLRP
# ====================================================================================
def attnlrp_chain_root(fb, G, X, gamma=0., root='concept', concepts=None, check_tol=None):
    """Forward graph with AttnLRP backward rules (half_rule on QK^T and PV; LN-rule; Identity-rule; live softmax)."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    n, T, d = X.shape
    x = X
    h = None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self
        q = IFP._split(a, a.query(x))
        k = IFP._split(a, a.key(x))
        S = half_rule(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
        P = torch.softmax(S, dim=-1)
        v = IFP._split(a, a.value(x))
        ctx = half_rule(P @ v)
        attn_out = layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))
        r1 = x + attn_out
        h = IFP._ln(r1, G.s1[l], layer.attention.output.LayerNorm)
        if l == fb.L - 1 and root == 'concept':
            break
        h = IFP._splice(fb, G, l, h, gamma, check_tol)
        if l == fb.L - 1:
            break
        u = layer.intermediate.dense(h)
        r2 = h + layer.output.dense(u * G.gate[l])
        x = IFP._ln(r2, G.s2[l], layer.output.LayerNorm)
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def attnlrp_scores(fb, fb_m, check_tol=None):
    """Single-point AttnLRP Input x Gradient token scores for gamma in {1 (full), 0 (feat)} and both roots."""
    scores = {}
    max_fwd_err = 0.
    with torch.no_grad():
        real_out = GR.real_values(fb, fb.x0[None])
    G_c = IFP.PointGates(fb, fb.x0[None])
    G_m = IFP.PointGates(fb_m, fb_m.x0[None])
    for name, gamma in (('full', 1.), ('feat', 0.)):
        for r, f, G in (('concept', fb, G_c), ('margin', fb_m, G_m)):
            if r == 'concept' and not f.concepts:
                continue
            X = f.x0[None].detach().clone().requires_grad_(True)
            with torch.enable_grad():
                R = attnlrp_chain_root(f, G, X, gamma=gamma, root=r, check_tol=check_tol)
                g = torch.autograd.grad(R.sum(), X)[0]
            ref = float(real_out[r][0]) if r in real_out else float(GR.real_values(f, f.x0[None])[r][0])
            max_fwd_err = max(max_fwd_err, abs(float(R.detach()[0]) - ref))
            scores[f'AttnLRP_{name}__{r}'] = _zero_special((X[0] * g[0]).sum(-1))
    return scores, dict(attnlrp_fwd_err=max_fwd_err)


def attnlrp_ig_scores(fb, fb_m, tokenizer, m=8, check_tol=None):
    """EAP-IG + AttnLRP: m midpoint steps along [MASK] -> x0, fresh PointGates, AttnLRP backward pass."""
    al = IFP.alphas(m, 'midpoint')
    base = IFP.baseline_x0(fb, tokenizer, 'mask')
    pts = IFP.path_points(fb.x0, base, al)            # [m, T, d]
    G_c = IFP.PointGates(fb, pts)
    G_m = IFP.PointGates(fb_m, pts)
    dx = (fb.x0 - base).detach()
    scores = {}
    for name, gamma in (('full', 1.), ('feat', 0.)):
        for r, f, G in (('concept', fb, G_c), ('margin', fb_m, G_m)):
            if r == 'concept' and not f.concepts:
                continue
            X = pts.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                R = attnlrp_chain_root(f, G, X, gamma=gamma, root=r, check_tol=check_tol)
                g = torch.autograd.grad(R.sum(), X)[0]
            scores[f'AttnLRP_IG{m}_{name}__{r}'] = _zero_special((dx * g.mean(0)).sum(-1))
    return scores


# ====================================================================================
# Family 3: DecompX + Exact Bilinear dS + AtP* Real Masked Softmax
# ====================================================================================
def _project_subvectors_sae(sae, part, h_clean, H_Z):
    """Project DecompX subvectors H_Z [T_c, T, d] through active TopK SAE linear operator D_A W_enc_A."""
    z_c = sae.encode(h_clean)                         # [T, F]
    vals, f_idx = torch.topk(z_c, k=sae.k_int, dim=-1)
    mask = (vals > 0).to(H_Z.dtype)                   # [T, k]
    W_a = part['W_enc'][f_idx] * mask.unsqueeze(-1)   # [T, k, d]
    D_a = part['D'][:, f_idx].permute(1, 2, 0)        # [T, k, d]
    a_Z = torch.einsum('ctd,tkd->ctk', H_Z, W_a)
    H_Z_feat = torch.einsum('ctk,tkd->ctd', a_Z, D_a)
    H_B_feat = h_clean - H_Z_feat.sum(0)
    return H_Z_feat, H_B_feat


def _bilinear_ds(a, q_c, k_c, x_clean, x_cf):
    """Exact 2nd-order bilinear logit change dS [T_c, H, T, T] and identity error vs (Q_cf K_cf^T - Q_c K_c^T)/sqrt(dk)."""
    dk = a.attention_head_size
    scale = 1. / math.sqrt(dk)
    dx = x_cf - x_clean.unsqueeze(0)
    dQ = _split_b(a, Fn.linear(dx, a.query.weight))
    dK = _split_b(a, Fn.linear(dx, a.key.weight))
    dS = (
        torch.einsum('chqd,hkd->chqk', dQ, k_c)
        + torch.einsum('hqd,chkd->chqk', q_c, dK)
        + torch.einsum('chqd,chkd->chqk', dQ, dK)
    ) * scale
    q_cf = _split_b(a, a.query(x_cf))
    k_cf = _split_b(a, a.key(x_cf))
    S_clean = (q_c @ k_c.transpose(-1, -2)) * scale
    S_cf = (q_cf @ k_cf.transpose(-1, -2)) * scale
    dS_ref = S_cf - S_clean.unsqueeze(0)
    id_err = float((dS - dS_ref).abs().max()) / max(1e-12, float(dS_ref.abs().max()))
    return dS, id_err


def _masked_softmax_probs(S_clean, dS, col_mask):
    """Return P_clean [H,T,T], C [T_c,H,T,T], Rn [T_c,H,T,T], P_hat [T_c,H,T,T] plus softmax sanity stats."""
    P_clean = torch.softmax(S_clean, dim=-1)
    C = P_clean.unsqueeze(0).masked_fill(col_mask, 0.)
    S_masked_clean = S_clean.unsqueeze(0).masked_fill(col_mask, float('-inf'))
    Rn = torch.softmax(S_masked_clean, dim=-1)
    P_hat = torch.softmax((S_clean.unsqueeze(0) + dS).masked_fill(col_mask, float('-inf')), dim=-1)
    P_hat_zero = torch.softmax(S_masked_clean, dim=-1)
    rowsum_err = float((P_hat.sum(-1) - 1.).abs().max())
    masked_col_max = float(P_hat.masked_select(col_mask).abs().max())
    zero_ds_err = float((P_hat_zero - Rn).abs().max())
    return P_clean, C, Rn, P_hat, rowsum_err, masked_col_max, zero_ds_err


def _accum_pattern_dots(accum, key_prefix, G_dict, delta_P):
    """Accumulate sum_l <G_l, delta_P> in float64 into accum[f'{key_prefix}__{r}'] (content tokens 1..T-2)."""
    dP = delta_P.double()
    for r, G in G_dict.items():
        val = (G[0].unsqueeze(0).double() * dP).sum(dim=(1, 2, 3)).cpu()
        accum[f'{key_prefix}__{r}'] += val


def decompx_bilinear_atpstar(fb, Greal, Gfrozen, Gfeat, subvec_mode='full', return_details=False):
    """3-step DecompX + real LN2 + exact 2nd-order bilinear dS + AtP* real masked softmax -> root scores.

    Accumulates layer-by-layer dot products so peak tensor memory stays O(T_c * H * T^2) for one layer at a time.
    """
    if subvec_mode not in ('full', 'feat'):
        raise ValueError(f'unknown subvec_mode: {subvec_mode}')
    T, d = fb.T, fb.d
    dev, dt = fb.x0.device, fb.x0.dtype
    T_c = max(0, T - 2)
    roots_avail = list(Greal.keys())

    zero_vec = lambda: torch.zeros(T, dtype=torch.float64)
    total_real = {r: zero_vec() for r in roots_avail}
    total_frozen = {r: zero_vec() for r in roots_avail}
    total_feat = {r: zero_vec() for r in roots_avail}
    score_only_real = {r: zero_vec() for r in roots_avail}
    renscore_frozen = {r: zero_vec() for r in roots_avail}
    score_only_frozen = {r: zero_vec() for r in roots_avail}

    checks = dict(
        add_err=0., bilinear_id_err=0., layer0_ds_max=0.,
        softmax_rowsum_err=0., softmax_masked_col_max=0., zero_ds_renorm_err=0.,
    )
    if T_c == 0:
        return dict(
            total_real=total_real, total_frozen=total_frozen, total_feat=total_feat,
            score_only_real=score_only_real, renscore_frozen=renscore_frozen, score_only_frozen=score_only_frozen,
            checks=checks,
        )

    c_idx = torch.arange(1, T - 1, device=dev)
    col_mask = torch.zeros(T_c, 1, 1, T, dtype=torch.bool, device=dev)
    col_mask[torch.arange(T_c, device=dev), 0, 0, c_idx] = True

    with torch.no_grad():
        x_clean = fb.x0.clone()
        Z = torch.zeros(T_c, T, d, device=dev, dtype=dt)
        Z[torch.arange(T_c, device=dev), c_idx, :] = x_clean[c_idx, :]
        B = torch.zeros(T, d, device=dev, dtype=dt)
        B[0] = x_clean[0]
        B[T - 1] = x_clean[T - 1]

        r2_clean = None
        R2_Z = None
        prev_ln2 = None
        dS_layers = [] if return_details else None

        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q_c = _split1(a, a.query(x_clean))
            k_c = _split1(a, a.key(x_clean))
            S_clean = (q_c @ k_c.transpose(-1, -2)) / math.sqrt(a.attention_head_size)

            if l == 0:
                dS = torch.zeros(T_c, fb.H, T, T, device=dev, dtype=dt)
                checks['layer0_ds_max'] = float(dS.abs().max())
            else:
                r2_cf = r2_clean.unsqueeze(0) - R2_Z
                x_cf = prev_ln2(r2_cf)
                dS, id_err = _bilinear_ds(a, q_c, k_c, x_clean, x_cf)
                checks['bilinear_id_err'] = max(checks['bilinear_id_err'], id_err)
            if return_details:
                dS_layers.append(dS.cpu())

            P_clean, C, Rn, P_hat, rs_err, mc_err, zd_err = _masked_softmax_probs(S_clean, dS, col_mask)
            checks['softmax_rowsum_err'] = max(checks['softmax_rowsum_err'], rs_err)
            checks['softmax_masked_col_max'] = max(checks['softmax_masked_col_max'], mc_err)
            checks['zero_ds_renorm_err'] = max(checks['zero_ds_renorm_err'], zd_err)

            dP_tot = (P_clean.unsqueeze(0) - P_hat).double()
            dP_score = (Rn - P_hat).double()
            dP_renscore = (C - P_hat).double()
            for r in roots_avail:
                g_r = Greal[r][l][0].unsqueeze(0).double()
                g_fz = Gfrozen[r][l][0].unsqueeze(0).double()
                g_ft = Gfeat[r][l][0].unsqueeze(0).double()
                total_real[r][1:-1] += (g_r * dP_tot).sum(dim=(1, 2, 3)).cpu()
                total_frozen[r][1:-1] += (g_fz * dP_tot).sum(dim=(1, 2, 3)).cpu()
                total_feat[r][1:-1] += (g_ft * dP_tot).sum(dim=(1, 2, 3)).cpu()
                score_only_real[r][1:-1] += (g_r * dP_score).sum(dim=(1, 2, 3)).cpu()
                renscore_frozen[r][1:-1] += (g_fz * dP_renscore).sum(dim=(1, 2, 3)).cpu()
                score_only_frozen[r][1:-1] += (g_fz * dP_score).sum(dim=(1, 2, 3)).cpu()

            # Propagate DecompX subvectors through layer l Attention -> LN1 -> (optional SAE) -> FFN -> LN2
            V_Z = _split_b(a, Fn.linear(Z, a.value.weight))
            V_B = _split1(a, a.value(B))
            ctx_Z = _merge_b(P_clean.unsqueeze(0) @ V_Z)
            ctx_B = _merge_b(P_clean @ V_B)
            attn_Z = Fn.linear(ctx_Z, layer.attention.output.dense.weight)
            attn_B = layer.attention.output.dense(ctx_B)
            R1_Z = Z + attn_Z
            R1_B = B + attn_B
            r1_clean = x_clean + IFP._attn_out(layer, x_clean[None], P_clean[None])[0]
            checks['add_err'] = max(
                checks['add_err'],
                float((R1_Z.sum(0) + R1_B - r1_clean).abs().max()) / max(1e-12, float(r1_clean.abs().max())),
            )

            ln1 = layer.attention.output.LayerNorm
            s1 = IFP._sigma(r1_clean, ln1)
            H_Z = ln1.weight * (R1_Z - R1_Z.mean(-1, keepdim=True)) / s1
            H_B = ln1.weight * (R1_B - R1_B.mean(-1, keepdim=True)) / s1 + ln1.bias
            h_clean = ln1(r1_clean)
            checks['add_err'] = max(
                checks['add_err'],
                float((H_Z.sum(0) + H_B - h_clean).abs().max()) / max(1e-12, float(h_clean.abs().max())),
            )

            if l == fb.L - 1:
                break

            if subvec_mode == 'feat':
                H_Z, H_B = _project_subvectors_sae(fb.saes[l], fb.parts[l], h_clean, H_Z)
                checks['add_err'] = max(
                    checks['add_err'],
                    float((H_Z.sum(0) + H_B - h_clean).abs().max()) / max(1e-12, float(h_clean.abs().max())),
                )

            u_clean = layer.intermediate.dense(h_clean)
            phi = IFP._phi(u_clean)
            U_Z = Fn.linear(H_Z, layer.intermediate.dense.weight)
            U_B = layer.intermediate.dense(H_B)
            R2_Z = H_Z + Fn.linear(U_Z * phi.unsqueeze(0), layer.output.dense.weight)
            R2_B = H_B + layer.output.dense(U_B * phi)
            r2_clean = h_clean + layer.output.dense(u_clean * phi)
            checks['add_err'] = max(
                checks['add_err'],
                float((R2_Z.sum(0) + R2_B - r2_clean).abs().max()) / max(1e-12, float(r2_clean.abs().max())),
            )

            ln2 = layer.output.LayerNorm
            s2 = IFP._sigma(r2_clean, ln2)
            Z = ln2.weight * (R2_Z - R2_Z.mean(-1, keepdim=True)) / s2
            B = ln2.weight * (R2_B - R2_B.mean(-1, keepdim=True)) / s2 + ln2.bias
            x_clean = ln2(r2_clean)
            prev_ln2 = ln2
            checks['add_err'] = max(
                checks['add_err'],
                float((Z.sum(0) + B - x_clean).abs().max()) / max(1e-12, float(x_clean.abs().max())),
            )

    out = dict(
        total_real=total_real, total_frozen=total_frozen, total_feat=total_feat,
        score_only_real=score_only_real, renscore_frozen=renscore_frozen, score_only_frozen=score_only_frozen,
        checks=checks,
    )
    if return_details:
        out['dS_layers'] = dS_layers
    return out


def hop1_bilinear_atpstar(fb, Greal, Gfrozen):
    """1-hop counterfactual: layer l-1 exact Rn -> real LN1 -> real FFN -> real LN2 -> layer l bilinear dS -> AtP*."""
    T, d = fb.T, fb.d
    dev, dt = fb.x0.device, fb.x0.dtype
    T_c = max(0, T - 2)
    roots_avail = list(Greal.keys())
    total_frozen = {r: torch.zeros(T, dtype=torch.float64) for r in roots_avail}
    score_only_real = {r: torch.zeros(T, dtype=torch.float64) for r in roots_avail}
    if T_c == 0:
        return dict(total_frozen=total_frozen, score_only_real=score_only_real)

    c_idx = torch.arange(1, T - 1, device=dev)
    col_mask = torch.zeros(T_c, 1, 1, T, dtype=torch.bool, device=dev)
    col_mask[torch.arange(T_c, device=dev), 0, 0, c_idx] = True

    with torch.no_grad():
        x_clean = fb.x0.clone()
        x_cf = None
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q_c = _split1(a, a.query(x_clean))
            k_c = _split1(a, a.key(x_clean))
            S_clean = (q_c @ k_c.transpose(-1, -2)) / math.sqrt(a.attention_head_size)

            if l == 0:
                dS = torch.zeros(T_c, fb.H, T, T, device=dev, dtype=dt)
            else:
                dS, _ = _bilinear_ds(a, q_c, k_c, x_clean, x_cf)

            P_clean, _, Rn, P_hat, _, _, _ = _masked_softmax_probs(S_clean, dS, col_mask)
            dP_tot = (P_clean.unsqueeze(0) - P_hat).double()
            dP_score = (Rn - P_hat).double()
            for r in roots_avail:
                g_r = Greal[r][l][0].unsqueeze(0).double()
                g_fz = Gfrozen[r][l][0].unsqueeze(0).double()
                total_frozen[r][1:-1] += (g_fz * dP_tot).sum(dim=(1, 2, 3)).cpu()
                score_only_real[r][1:-1] += (g_r * dP_score).sum(dim=(1, 2, 3)).cpu()

            if l == fb.L - 1:
                break

            # 1-hop counterfactual output at layer l from clean x_clean and Rn_l
            v_c = _split1(a, a.value(x_clean))
            ctx_cf = _merge_b(Rn @ v_c.unsqueeze(0))
            attn_cf = layer.attention.output.dense(ctx_cf)
            h_cf = layer.attention.output.LayerNorm(x_clean.unsqueeze(0) + attn_cf)
            r2_cf = h_cf + layer.output.dense(IFP._gelu(layer.intermediate.dense(h_cf)))
            x_cf = layer.output.LayerNorm(r2_cf)

            h_clean = layer.attention.output.LayerNorm(x_clean + IFP._attn_out(layer, x_clean[None], P_clean[None])[0])
            x_clean = layer.output.LayerNorm(h_clean + layer.output.dense(IFP._gelu(layer.intermediate.dense(h_clean))))

    return dict(total_frozen=total_frozen, score_only_real=score_only_real)


# ====================================================================================
# Combined per-row scorer
# ====================================================================================
def row_scores(fb, fb_m, tokenizer, m6_scores, ig_m=8, check_tol=None):
    """Compute all literature-grounded token scores, offline score predictions, and sanity checks for one row.

    m6_scores: dict {root: Tensor/list [T]} cached M6 scores from qk_diag_v1.
    Returns (scores {method__root: float64[T]}, score_preds {root: {pred_name: float64[T]}}, checks).
    """
    scores = {}
    checks = {}

    lrp_scores, lrp_chk = attnlrp_scores(fb, fb_m, check_tol=check_tol)
    scores.update(lrp_scores)
    checks.update(lrp_chk)

    ig_scores = attnlrp_ig_scores(fb, fb_m, tokenizer, m=ig_m, check_tol=check_tol)
    scores.update(ig_scores)

    Greal, clean_P = AE.real_grads(fb)
    Gfrozen, Gfeat = {}, {}
    for r, f in (('concept', fb), ('margin', fb_m)):
        if r == 'concept' and not f.concepts:
            continue
        Gfrozen[r], _, _ = AE.chain_grads(f, 1., r, (), check_tol=check_tol)
        Gfeat[r], _, _ = AE.chain_grads(f, 0., r, (), check_tol=check_tol)

    # Inline reference AttnCut_frozen
    for r in Gfrozen:
        scores[f'AttnCut_frozen__{r}'] = _zero_special(AE.column_scores(Gfrozen[r], clean_P))

    dx_full = decompx_bilinear_atpstar(fb, Greal, Gfrozen, Gfeat, subvec_mode='full')
    dx_feat = decompx_bilinear_atpstar(fb, Greal, Gfrozen, Gfeat, subvec_mode='feat')
    hop1 = hop1_bilinear_atpstar(fb, Greal, Gfrozen)

    checks['decompx_add_err_full'] = dx_full['checks']['add_err']
    checks['decompx_add_err_feat'] = dx_feat['checks']['add_err']
    checks['bilinear_id_err'] = max(dx_full['checks']['bilinear_id_err'], dx_feat['checks']['bilinear_id_err'])
    checks['layer0_ds_max'] = max(dx_full['checks']['layer0_ds_max'], dx_feat['checks']['layer0_ds_max'])
    checks['softmax_rowsum_err'] = max(dx_full['checks']['softmax_rowsum_err'], dx_feat['checks']['softmax_rowsum_err'])
    checks['softmax_masked_col_max'] = max(
        dx_full['checks']['softmax_masked_col_max'], dx_feat['checks']['softmax_masked_col_max']
    )
    checks['zero_ds_renorm_err'] = max(
        dx_full['checks']['zero_ds_renorm_err'], dx_feat['checks']['zero_ds_renorm_err']
    )

    score_preds = {}
    for r in Gfrozen:
        m6 = torch.as_tensor(m6_scores[r], dtype=torch.float64)
        scores[f'AtPStar_Bilinear_frozen__{r}'] = _zero_special(dx_full['total_frozen'][r])
        scores[f'AtPStar_Bilinear_feat__{r}'] = _zero_special(dx_feat['total_feat'][r])
        scores[f'AtPStar_Bilinear_real__{r}'] = _zero_special(dx_full['total_real'][r])
        scores[f'AtPStar_Hop1_frozen__{r}'] = _zero_special(hop1['total_frozen'][r])
        scores[f'M6_Plus_AtPStarQK_frozen__{r}'] = _zero_special(m6 + dx_full['score_only_frozen'][r])
        scores[f'M6_Plus_AtPStarQK_renscore__{r}'] = _zero_special(m6 + dx_full['renscore_frozen'][r])

        score_preds[r] = dict(
            score_decompx_full=_zero_special(dx_full['score_only_real'][r]),
            score_decompx_feat=_zero_special(dx_feat['score_only_real'][r]),
            score_hop1=_zero_special(hop1['score_only_real'][r]),
        )

    checks['finite'] = all(bool(torch.isfinite(v).all()) for v in scores.values()) and all(
        bool(torch.isfinite(v).all()) for d in score_preds.values() for v in d.values()
    )
    return scores, score_preds, checks
