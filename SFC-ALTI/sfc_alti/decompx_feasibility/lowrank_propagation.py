"""Experiment 2: True factored low-rank FFN propagation (NO pseudo-acceleration).

Strict anti-pseudo-acceleration rules (Section 5.4):
  - NEVER compute full dense FFN decomposition O(T^2 d m) and then project down.
  - Scheme A (Input-side low-rank FFN):
      Given input basis U_in [T, d, k] and compressed contributions z_in [T, T_src, k],
      compute the factored operator ONCE per position:
          F_U[i] = W_2 @ diag(g_i) @ (W_1 @ U_in[i])   in R^{d x k}   [O(T d k m)]
      then propagate all T_src token components directly in rank-k:
          C_ffn[i, t] = F_U[i] @ z_in[i, t]            in R^d         [O(T^2 d k)]
      avoiding O(T^2 d m) completely.
  - Scheme B (True hook-to-hook low-rank propagation between attention.output.LayerNorm[l]
    and attention.output.LayerNorm[l+1]):
      Provided with rigorous mathematical & complexity analysis (`analyze_hook_to_hook_complexity`)
      showing that cross-position attention mixing P^(l+1) couples different dynamic bases
      U_j^(l) across positions j, which requires O(T^2 d k) or O(T^2 k^2) cross-basis transforms.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .decompx_core import OFFICIAL_BIAS_TYPES, _gelu_zo_gate, _ln_linear_part, _ln_sigma, allocate_bias_vectors
from .sae_subspace import SubspaceOperator, build_subspace_operator


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def dense_ffn_decomp_step(
    layer,
    C_h: torch.Tensor,
    b_h: torch.Tensor,
    h_clean: torch.Tensor,
    bias_decomp_type: str = "none",
    include_biases: bool = True,
    eps: float = 1e-12,
    source_chunk: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Reference dense DecompX FFN + Residual + LN2 block: O(T^2 d m)."""
    device = C_h.device
    T, _, d = C_h.shape
    ffn_in = layer.intermediate.dense
    ffn_out = layer.output.dense
    ln2 = layer.output.LayerNorm

    _sync_if_cuda(device)
    t0 = time.perf_counter()

    u_clean = ffn_in(h_clean)
    act = layer.intermediate.intermediate_act_fn(u_clean)
    gate = act / (u_clean + eps) if bias_decomp_type in OFFICIAL_BIAS_TYPES else _gelu_zo_gate(u_clean)
    r2_clean = h_clean + ffn_out(act)
    sigma2 = _ln_sigma(r2_clean, ln2)
    x_next_clean = ln2(r2_clean)

    if source_chunk is not None:
        if source_chunk < 1 or bias_decomp_type not in ("none", "uniform", "absdot"):
            raise ValueError("The source-chunked dense path supports none, uniform or absdot")
        # Allocation over all source tokens before tiling the two dense FFN multiplies.
        gate_bias = F.linear(gate * ffn_in.bias, ffn_out.weight)
        weights = None
        if include_biases and bias_decomp_type == "absdot":
            dots = (C_h @ (ffn_in.weight.T @ ffn_in.bias)).abs()
            weights = dots / (dots.sum(dim=1, keepdim=True) + eps)
        propagated = torch.empty_like(C_h)
        for i in range(0, C_h.shape[1], source_chunk):
            dest = slice(i, i + source_chunk)
            projected = F.linear(C_h[:, dest], ffn_in.weight)
            propagated[:, dest] = F.linear(projected * gate[:, None], ffn_out.weight)
            if weights is not None:
                propagated[:, dest] += weights[:, dest, None] * gate_bias[:, None]
        C_ffn = propagated
        b_ffn = F.linear(F.linear(b_h, ffn_in.weight) * gate, ffn_out.weight)
        if include_biases and bias_decomp_type == "none":
            b_ffn = b_ffn + gate_bias
        if include_biases and bias_decomp_type == "uniform":
            C_ffn = C_ffn + gate_bias[:, None] / C_h.shape[1]
    else:
        C_ffn, b_ffn = _dense_ffn_vectors(C_h, b_h, gate, ffn_in, ffn_out, bias_decomp_type, include_biases, eps)

    if include_biases:
        b2 = ffn_out.bias.unsqueeze(0).expand(T, d)
        C_ffn, b_ffn = allocate_bias_vectors(C_ffn, b2, b_ffn, bias_decomp_type, eps=eps)
    C_r2 = C_h + C_ffn
    b_r2 = b_h + b_ffn
    C_out = _ln_linear_part(C_r2, sigma2.unsqueeze(1), ln2)
    b_out = _ln_linear_part(b_r2, sigma2, ln2)
    if include_biases:
        ln2_bias = ln2.bias.unsqueeze(0).expand(T, d)
        C_out, b_out = allocate_bias_vectors(C_out, ln2_bias, b_out, bias_decomp_type, eps=eps)

    _sync_if_cuda(device)
    return C_out, b_out, x_next_clean, {"dense_ffn_block_sec": time.perf_counter() - t0}


def _dense_ffn_vectors(C_h, b_h, gate, ffn_in, ffn_out, bias_decomp_type, include_biases, eps):
    T = C_h.shape[0]
    C_u = F.linear(C_h, ffn_in.weight)
    b_u = F.linear(b_h, ffn_in.weight)
    if include_biases:
        b1 = ffn_in.bias.unsqueeze(0).expand(T, -1)
        C_u, b_u = allocate_bias_vectors(C_u, b1, b_u, bias_decomp_type, eps=eps)

    C_g = C_u * gate.unsqueeze(1)
    b_g = b_u * gate

    C_ffn = F.linear(C_g, ffn_out.weight)
    b_ffn = F.linear(b_g, ffn_out.weight)

    return C_ffn, b_ffn


@torch.no_grad()
def lowrank_input_ffn_decomp_step(
    layer,
    C_h: torch.Tensor,
    b_h: torch.Tensor,
    h_clean: torch.Tensor,
    op: SubspaceOperator,
    bias_decomp_type: str = "none",
    include_biases: bool = True,
    keep_residual_orthogonal_component: bool = False,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Scheme A: True input-side low-rank FFN decomposition WITHOUT dense O(T^2 d m).

    Exact factored computation for each position i:
      1. Project C_h -> z_in = right[i] @ C_h[i]                        [O(T^2 d k)]
      2. Precompute factored FFN operator on basis left[i] (U_in):
             W1_U[i] = W_1 @ left[i]                                    [O(T d k m)]
             F_U[i]  = W_2 @ (gate[i, :, None] * W1_U[i])               [O(T d k m)]
      3. Propagate all T source components through F_U[i]:
             C_ffn[i, t] = F_U[i] @ z_in[i, t]                          [O(T^2 d k)]

    Bias handling note:
     - Under 'none' or 'uniform', FFN b1 (in R^m) passes directly through W_2 @ (gate * b1)
        into R^d without ever materializing an [T, T, m] tensor!
      - Under 'absdot' or 'norm' on b1 in R^m, exact intermediate dot products <W_1 c_t, b1>
        can still be computed in O(T^2 k + T k m) via (W_1 U_in)^T b1 in R^k (for absdot),
        preserving zero O(T^2 d m) cost.
    """
    if op.left is None or op.right is None:
        return dense_ffn_decomp_step(
            layer, C_h, b_h, h_clean, bias_decomp_type=bias_decomp_type,
            include_biases=include_biases, eps=eps,
        )

    device = C_h.device
    T, T_src, d = C_h.shape
    ffn_in = layer.intermediate.dense
    ffn_out = layer.output.dense
    ln2 = layer.output.LayerNorm

    _sync_if_cuda(device)
    t_op0 = time.perf_counter()

    # Clean forward scalars for exact GeLU_ZO gate and LN2 sigma
    u_clean = ffn_in(h_clean)                                   # [T, m]
    act = layer.intermediate.intermediate_act_fn(u_clean)
    gate = act / (u_clean + eps) if bias_decomp_type in OFFICIAL_BIAS_TYPES else _gelu_zo_gate(u_clean)
    r2_clean = h_clean + ffn_out(act)                # [T, d]
    sigma2 = _ln_sigma(r2_clean, ln2)                           # [T, 1]
    x_next_clean = ln2(r2_clean)                                # [T, d]

    # Step 1: Build factored low-rank FFN operator F_U = W_2 diag(g_i) W_1 U_in  [T, d, k]
    # left: [T, d, k], W1: [m, d] -> W1_U: [T, m, k]
    W1_U = torch.einsum("md,tdk->tmk", ffn_in.weight, op.left)
    G_W1_U = W1_U * gate.unsqueeze(-1)                          # [T, m, k]
    F_U = torch.einsum("dm,tmk->tdk", ffn_out.weight, G_W1_U)   # [T, d, k]

    # Optional precomputed FFN b1 contribution in R^d: W_2 (gate * b1)
    b1_out = None
    if include_biases and ffn_in.bias is not None:
        b1_gated = ffn_in.bias.unsqueeze(0) * gate              # [T, m]
        b1_out = F.linear(b1_gated, ffn_out.weight)             # [T, d]

    _sync_if_cuda(device)
    t_op_build = time.perf_counter() - t_op0

    # Step 2: True low-rank propagation (never touches m-dimensional [T, T, m] tensor)
    _sync_if_cuda(device)
    t_prop0 = time.perf_counter()

    # Compress input contributions into R^k: z_in [T, T_src, k]
    z_in = torch.einsum("tkd,tsd->tsk", op.right, C_h)
    # Propagate through F_U: C_ffn [T, T_src, d]
    C_ffn = torch.einsum("tdk,tsk->tsd", F_U, z_in)

    # Residual input branch: either projected C_h_hat or full C_h
    projected = torch.einsum("tdk,tsk->tsd", op.left, z_in)
    discarded_sum = C_h.sum(dim=1) - projected.sum(dim=1)
    C_res_in = C_h if keep_residual_orthogonal_component else projected
    b_res = b_h if keep_residual_orthogonal_component else b_h + discarded_sum

    # Propagate unallocated running bias b_h exactly through FFN (only T vectors, O(T d m))
    b_u = F.linear(b_h + discarded_sum, ffn_in.weight)
    b_ffn = F.linear(b_u * gate, ffn_out.weight)

    # Handle FFN intermediate bias b1 without materializing [T, T, m]
    if include_biases and b1_out is not None:
        if bias_decomp_type == "none":
            b_ffn = b_ffn + b1_out
        elif bias_decomp_type == "uniform":
            C_ffn = C_ffn + (b1_out.unsqueeze(1) / float(T_src))
        elif bias_decomp_type == "absdot":
            # Exact <W_1 c_hat_t, b1> = <z_in[i,t], W1_U[i]^T b1> in O(T m k + T^2 k)!
            proj_b1 = torch.einsum("tmk,m->tk", W1_U, ffn_in.bias)          # [T, k]
            dots = torch.einsum("tsk,tk->ts", z_in, proj_b1).abs()          # [T, T_src]
            denom = dots.sum(dim=-1, keepdim=True)
            weights = dots / (denom + eps)
            C_ffn = C_ffn + weights.unsqueeze(-1) * b1_out.unsqueeze(1)
        elif bias_decomp_type in ("norm", "equal"):
            # Norm in R^m via ||W1_U[i] z_in[i, t]||_2 using k x k Gram matrix (W1_U^T W1_U)
            G_w1 = torch.einsum("tmk,tmr->tkr", W1_U, W1_U)                 # [T, k, k]
            sq_norms = torch.einsum("tsk,tkr,tsr->ts", z_in, G_w1, z_in).clamp_min(0.0)
            norms = sq_norms.sqrt()
            weights = norms if bias_decomp_type == "norm" else (norms != 0).to(norms.dtype)
            weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
            C_ffn = C_ffn + weights.unsqueeze(-1) * b1_out.unsqueeze(1)

    # Residual 2 + b2
    if include_biases and ffn_out.bias is not None:
        b2 = ffn_out.bias.unsqueeze(0).expand(T, d)
        C_ffn, b_ffn = allocate_bias_vectors(C_ffn, b2, b_ffn, bias_decomp_type, eps=eps)
    C_r2 = C_res_in + C_ffn
    b_r2 = b_res + b_ffn

    # LayerNorm 2
    C_out = _ln_linear_part(C_r2, sigma2.unsqueeze(1), ln2)
    b_out = _ln_linear_part(b_r2, sigma2, ln2)
    if include_biases:
        ln2_bias = ln2.bias.unsqueeze(0).expand(T, d)
        C_out, b_out = allocate_bias_vectors(C_out, ln2_bias, b_out, bias_decomp_type, eps=eps)

    _sync_if_cuda(device)
    t_prop = time.perf_counter() - t_prop0
    return C_out, b_out, x_next_clean, {
        "operator_build_sec": t_op_build,
        "lowrank_prop_sec": t_prop,
        "total_ffn_block_sec": t_op_build + t_prop,
    }


def verify_lowrank_ffn_equivalence(
    layer,
    C_h: torch.Tensor,
    b_h: torch.Tensor,
    h_clean: torch.Tensor,
    op: SubspaceOperator,
    bias_decomp_type: str = "none",
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Verify that factored Scheme A produces the EXACT same output as dense FFN on projected C_hat.

    Note: This is ONLY a mathematical correctness unit check (never used for timing!).
    """
    # Project C_h explicitly for the mathematical reference
    Z = torch.einsum("tkd,tsd->tsk", op.right, C_h)
    C_proj = torch.einsum("tdk,tsk->tsd", op.left, Z)

    b_proj = b_h + C_h.sum(1) - C_proj.sum(1)
    C_ref, b_ref, h_ref, _ = dense_ffn_decomp_step(
        layer, C_proj, b_proj, h_clean, bias_decomp_type=bias_decomp_type
    )
    C_fast, b_fast, _, _ = lowrank_input_ffn_decomp_step(
        layer, C_h, b_h, h_clean, op, bias_decomp_type=bias_decomp_type,
        keep_residual_orthogonal_component=False,
    )
    max_c_diff = float((C_ref - C_fast).abs().max().item())
    max_b_diff = float((b_ref - b_fast).abs().max().item())
    closure = float((C_fast.sum(1) + b_fast - h_ref).abs().max().item())
    return {
        "bias_decomp_type": bias_decomp_type,
        "max_C_abs_diff": max_c_diff,
        "max_b_abs_diff": max_b_diff,
        "max_reconstruction_error": closure,
        "passed": max(max_c_diff, max_b_diff, closure) <= atol,
    }


def analyze_hook_to_hook_complexity(
    T: int,
    d: int = 768,
    m: int = 3072,
    k: int = 64,
    H: int = 12,
    M_sae: int = 12288,
) -> Dict[str, Any]:
    """Mathematical and FLOPs analysis of Scheme B: true hook[l] -> hook[l+1] low-rank propagation.

    Between `layer[l].attention.output.LayerNorm` (hook l) and
    `layer[l+1].attention.output.LayerNorm` (hook l+1), the exact operator is:
        h_i^(l+1) = LN1_{l+1}( x_i^(l+1) + sum_{j=1}^T M_{i,j}^(l+1) x_j^(l+1) )
    where x_j^(l+1) = LN2_l( h_j^(l) + FFN_l(h_j^(l)) ), and M_{i,j}^(l+1) = sum_h P_{h,i,j}^(l+1) W_O^h W_V^h.

    Key mathematical obstacle for Scheme B:
      - Because each position j has its OWN dynamic active basis U_j^(l) (from TopK SAE at pos j)
        and each destination position i has its OWN dynamic basis U_i^(l+1),
        forming explicit pairwise low-rank transition matrices B_{i,j} = U_i^(l+1)^T F_{i<-j} U_j^(l)
        across all (i, j) pairs costs O(T^2 * d * k) just to project, PLUS O(T^3 * k^2) to apply
        B_{i,j} @ z_{j<-t} over all (i, j, t)!
      - In contrast, keeping the intermediate x_j^(l+1) in R^d via Scheme A (O(T d k m + T^2 d k))
        and using standard factored attention OV propagation O(T^2 d^2 + H T^3 d_k) avoids forming
        T^2 separate k x k transition matrices.
      - Therefore, Scheme B is ONLY faster than Scheme A on the attention mixing term if T * k^2 < d^2
        AND cross-basis projections are factored as:
            (1) lift z_j^(l) -> x_j^(l+1) in R^d via Scheme A [O(T d k m + T^2 d k)],
            (2) mix in attention [O(T^2 d^2 + H T^3 d_k)],
            (3) compress back at hook l+1 via U_i^(l+1)^T [O(T^2 d k)].
        Notice that this factored form IS Scheme A + standard Attention + re-compression at hook l+1!
    """
    # Direct pairwise B_{i,j} construction + application
    # Example dense cross-basis contraction after each source has been lifted to d dimensions.
    # Actual headwise transforms and destination normalization can add more work.
    direct_B_build_flops = 4 * T * d * k * m + 2 * (T ** 2) * d * (k ** 2)
    direct_B_apply_flops = 2 * (T ** 3) * (k ** 2)
    direct_total = direct_B_build_flops + direct_B_apply_flops

    # Factored Scheme A + Attention + re-projection at hook l+1
    sae_encode_flops = 2 * T * d * M_sae
    orth_qr_flops = 2 * T * d * (k ** 2)
    scheme_a_ffn_flops = 4 * T * d * k * m + 4 * (T ** 2) * d * k
    attn_ov_flops = 4 * (T ** 2) * (d ** 2) + 2 * H * (T ** 3) * (d // H)
    reproj_next_flops = 2 * (T ** 2) * d * k
    factored_total = sae_encode_flops + orth_qr_flops + scheme_a_ffn_flops + attn_ov_flops + reproj_next_flops

    # Dense DecompX (1 full layer: FFN + Attention)
    dense_ffn_flops = 4 * (T ** 2) * d * m
    dense_total = dense_ffn_flops + attn_ov_flops

    return {
        "T": T,
        "d": d,
        "m": m,
        "k": k,
        "H": H,
        "M_sae": M_sae,
        "direct_pairwise_B_flops": int(direct_total),
        "factored_scheme_a_plus_attn_flops": int(factored_total),
        "dense_full_layer_flops": int(dense_total),
        "direct_B_cheaper_than_factored": direct_total < factored_total,
        "factored_speedup_over_dense_full_layer": float(dense_total / max(1, factored_total)),
        "conclusion": (
            "Explicit pairwise hook-to-hook B_{i,j} in R^{k x k} scales as O(T^3 k^2) due to "
            "position-specific dynamic SAE bases. The optimal hook-to-hook realization factors "
            "through Scheme A (input-side low-rank FFN) -> standard Attention OV -> re-projection "
            "at hook l+1; full-layer speedup is bounded by Amdahl's law via Attention O(T^2 d^2 + T^3 d)."
        ),
    }
