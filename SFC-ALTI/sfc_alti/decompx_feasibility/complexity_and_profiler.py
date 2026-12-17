"""Analytic FFN cost estimates and scoped runtime measurements."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from .lowrank_propagation import (
    analyze_hook_to_hook_complexity,
    dense_ffn_decomp_step,
    lowrank_input_ffn_decomp_step,
)
from .sae_subspace import apply_subspace_to_contributions, build_subspace_operator


def compute_theoretical_complexity(
    T: int,
    d: int = 768,
    m: int = 3072,
    k: int = 64,
    M_sae: int = 12288,
    H: int = 12,
    L: int = 12,
    dtype_bytes: int = 4,
    include_residual_proj: bool = True,
) -> Dict[str, Any]:
    """Estimate leading FLOPs and selected live tensor sizes for BERT DecompX variants.

    Conventions: 1 multiply-add = 2 FLOPs.
    """
    # 1. Dense-DecompX per layer
    # FFN: W1 on [T, T, d] -> [T, T, m] (2 T^2 d m) + GELU gate (T^2 m) + W2 on [T, T, m] -> [T, T, d] (2 T^2 d m)
    dense_ffn_flops = 4 * (T ** 2) * d * m + (T ** 2) * m
    # Attention OV: W_V on [T, T, d] (2 T^2 d^2) + P @ V_h (2 H T^3 (d/H) = 2 T^3 d) + W_O (2 T^2 d^2)
    attn_ov_flops = 4 * (T ** 2) * (d ** 2) + 2 * (T ** 3) * d
    # LayerNorm (LN1 + LN2) + residuals + bias allocation (~ 12 T^2 d)
    ln_res_bias_flops = 12 * (T ** 2) * d
    dense_layer_flops = dense_ffn_flops + attn_ov_flops + ln_res_bias_flops

    # Width-M TopK in the existing encoder and a second selection of active indices.
    sae_encode_flops = 2 * T * d * M_sae + int(2 * T * M_sae * np.log2(max(2, k)))

    # 3. Basis construction per layer:
    #    - Leading arithmetic of the Gram matrix, general linear solve and reduced SVD.
    #    - Device copies, library workspaces and non-matmul kernels are covered by measurement.
    op_sae_basis_flops = 4 * T * d * (k ** 2) + (2 * T * (k ** 3)) // 3
    sae_orth_svd_flops = 6 * T * d * (k ** 2)

    # 4. Scheme A: Input-side low-rank FFN propagation
    #    - Operator build F_U = W_2 diag(g) (W_1 U_in): 2 T d k m + T m k + 2 T d k m = 4 T d k m + T m k
    scheme_a_op_build_flops = 4 * T * d * k * m + T * m * k
    #    - Low-rank propagation: z_in = right @ C_h (2 T^2 d k) + C_ffn = F_U @ z_in (2 T^2 d k)
    #      + optional C_res_in = left @ z_in (2 T^2 d k)
    scheme_a_prop_flops = (6 if include_residual_proj else 4) * (T ** 2) * d * k
    scheme_a_ffn_prebuilt_basis = scheme_a_op_build_flops + scheme_a_prop_flops
    scheme_a_ffn_with_op_sae = sae_encode_flops + op_sae_basis_flops + scheme_a_ffn_prebuilt_basis
    scheme_a_ffn_with_svd = sae_encode_flops + sae_orth_svd_flops + scheme_a_ffn_prebuilt_basis

    scheme_a_full_layer_op_sae = scheme_a_ffn_with_op_sae + attn_ov_flops + ln_res_bias_flops
    scheme_a_full_layer_svd = scheme_a_ffn_with_svd + attn_ov_flops + ln_res_bias_flops

    # 5. Size of selected intermediates. Peak allocated memory comes from the profiler.
    #    Dense FFN materializes C_u [T, T, m] + C_g [T, T, m] + C_h [T, T, d]
    dense_ffn_peak_bytes = (2 * (T ** 2) * m + 2 * (T ** 2) * d) * dtype_bytes
    #    Scheme A materializes W1_U [T, m, k] + F_U [T, d, k] + z_in [T, T, k] + C_h/C_ffn [T, T, d]
    scheme_a_ffn_peak_bytes = (
        T * m * k + T * d * k + (T ** 2) * k + 2 * (T ** 2) * d
    ) * dtype_bytes

    scheme_b = analyze_hook_to_hook_complexity(T=T, d=d, m=m, k=k, H=H, M_sae=M_sae)

    return {
        "params": {"T": T, "d": d, "m": m, "k": k, "M_sae": M_sae, "H": H, "L": L},
        "per_layer_flops": {
            "dense_ffn": int(dense_ffn_flops),
            "attn_ov": int(attn_ov_flops),
            "ln_res_bias": int(ln_res_bias_flops),
            "dense_full_layer": int(dense_layer_flops),
            "sae_encode_topk": int(sae_encode_flops),
            "op_sae_basis_solve": int(op_sae_basis_flops),
            "sae_orth_svd_estimate": int(sae_orth_svd_flops),
            "scheme_a_op_build": int(scheme_a_op_build_flops),
            "scheme_a_prop": int(scheme_a_prop_flops),
            "scheme_a_ffn_total_op_sae": int(scheme_a_ffn_with_op_sae),
            "scheme_a_ffn_total_svd": int(scheme_a_ffn_with_svd),
            "scheme_a_full_layer_op_sae": int(scheme_a_full_layer_op_sae),
            "scheme_a_full_layer_svd": int(scheme_a_full_layer_svd),
        },
        "total_L_layers_flops": {
            "dense_full_model": int(L * dense_layer_flops),
            "scheme_a_full_model_op_sae": int(L * scheme_a_full_layer_op_sae),
            "scheme_a_full_model_svd": int(L * scheme_a_full_layer_svd),
        },
        "theoretical_speedups": {
            "ffn_only_op_sae_full_overhead": float(dense_ffn_flops / max(1, scheme_a_ffn_with_op_sae)),
            "ffn_only_svd_full_overhead": float(dense_ffn_flops / max(1, scheme_a_ffn_with_svd)),
            "ffn_only_prebuilt_basis": float(dense_ffn_flops / max(1, scheme_a_ffn_prebuilt_basis)),
            "full_layer_op_sae_amdahl": float(dense_layer_flops / max(1, scheme_a_full_layer_op_sae)),
            "full_layer_svd_amdahl": float(dense_layer_flops / max(1, scheme_a_full_layer_svd)),
        },
        "selected_ffn_tensor_bytes_in_mib": {
            "dense_ffn_mb": float(dense_ffn_peak_bytes / (1024 ** 2)),
            "scheme_a_ffn_mb": float(scheme_a_ffn_peak_bytes / (1024 ** 2)),
            "memory_reduction_ratio": float(1.0 - scheme_a_ffn_peak_bytes / max(1, dense_ffn_peak_bytes)),
        },
        "scheme_b_analysis": scheme_b,
    }


def estimate_breakeven_length(
    d: int = 768,
    m: int = 3072,
    k: int = 64,
    M_sae: int = 12288,
    H: int = 12,
    basis_mode: str = "op_sae",
    max_T: int = 2048,
) -> Dict[str, Optional[int]]:
    """Find smallest integer T in [1, max_T] where Scheme A FLOPs < Dense FLOPs."""
    if basis_mode not in ("op_sae", "svd"):
        raise ValueError(f"Unknown basis mode {basis_mode}")
    key_ffn = f"ffn_only_{basis_mode}_full_overhead"
    key_full = f"full_layer_{basis_mode}_amdahl"
    t_ffn = None
    t_full = None
    for T in range(1, max_T + 1):
        res = compute_theoretical_complexity(T=T, d=d, m=m, k=k, M_sae=M_sae, H=H)
        sp = res["theoretical_speedups"]
        if t_ffn is None and sp[key_ffn] > 1.0:
            t_ffn = T
        if t_full is None and sp[key_full] > 1.0:
            t_full = T
        if t_ffn is not None and t_full is not None:
            break
    return {
        "basis_mode": basis_mode,
        "breakeven_T_ffn_only": t_ffn,
        "breakeven_T_full_layer": t_full,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)



def measure_computation(fn, device, warmup, repeats, timings=None):
    """Wall time with synchronized boundaries, one result alive per call."""
    if warmup < 0 or repeats < 1:
        raise ValueError("Expected nonnegative warmup and positive repeats")

    def once():
        _sync(device)
        start = time.perf_counter()
        result = fn()
        _sync(device)
        elapsed = time.perf_counter() - start
        details = timings(result) if timings is not None else {}
        return elapsed, details

    try:
        first, _ = once()
        for _ in range(warmup):
            once()
        device_baseline = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            device_baseline = torch.cuda.memory_allocated(device)
        runs = [once() for _ in range(repeats)]
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    except torch.cuda.OutOfMemoryError:
        return {"status": "oom"}
    times = np.array([run[0] for run in runs]) * 1e3
    q1, median, q3 = np.quantile(times, [0.25, 0.5, 0.75])
    parts = {f"{name}_median_ms": float(np.median([run[1][name] for run in runs])) * 1e3
             for name in runs[0][1]}
    return {
        "status": "ok", "first_call_ms": first * 1e3, "median_ms": float(median),
        "iqr_ms": float(q3 - q1), "peak_gpu_bytes": peak,
        "incremental_peak_gpu_bytes": None if peak is None else peak - device_baseline,
        **parts,
    }


@torch.no_grad()
def benchmark_lowrank_efficiency(
    layer, sae, seq_lengths=(16, 32, 64, 128, 256, 512), method="OP-SAE",
    rank=None, lam=1e-6, bias_decomp_type="none", warmup=10, repeats=30,
    seed=42, pca_basis=None, source_chunk=16,
):
    """One FFN block on identical synthetic inputs; contribution construction is out of scope."""
    device = next(layer.parameters()).device
    dtype = next(layer.parameters()).dtype
    d = layer.intermediate.dense.in_features
    k = int(rank if rank is not None else sae.k_int)
    records = []
    for T in seq_lengths:
        row = {"scope": "synthetic_single_ffn", "T": T, "method": method, "rank": k,
               "bias_decomp_type": bias_decomp_type, "dtype": str(dtype), "batch_size": 1}
        try:
            gen = torch.Generator(device="cpu").manual_seed(seed + T)
            h_clean = torch.randn(T, d, generator=gen, dtype=dtype).to(device)
            C_h = torch.randn(T, T, d, generator=gen, dtype=dtype).to(device) / T
            b_h = h_clean - C_h.sum(1)

            def build():
                return build_subspace_operator(method, h_clean, k, sae, lam,
                                               pca_basis=pca_basis, seed=seed, record_diagnostics=False)

            def dense():
                return dense_ffn_decomp_step(layer, C_h, b_h, h_clean, bias_decomp_type,
                                             source_chunk=source_chunk)

            def projected_dense():
                C_proj, _ = apply_subspace_to_contributions(build(), C_h)
                b_proj = b_h + (C_h - C_proj).sum(1)
                return dense_ffn_decomp_step(layer, C_proj, b_proj, h_clean, bias_decomp_type,
                                             source_chunk=source_chunk)

            def lowrank(op):
                return lowrank_input_ffn_decomp_step(layer, C_h, b_h, h_clean, op, bias_decomp_type)

            def full():
                _sync(device)
                start = time.perf_counter()
                op = build()
                _sync(device)
                basis_sec = time.perf_counter() - start
                output = lowrank(op)
                output[3]["subspace_build_sec"] = basis_sec
                return output

            row["optimized_dense"] = measure_computation(dense, device, warmup, repeats)
            row["projected_optimized_dense"] = measure_computation(projected_dense, device, warmup, repeats)
            row["lowrank_full_block"] = measure_computation(full, device, warmup, repeats, lambda r: r[3])
            prebuilt = build()
            row["lowrank_prebuilt_subspace"] = measure_computation(
                lambda: lowrank(prebuilt), device, warmup, repeats, lambda r: r[3],
            )
        except torch.cuda.OutOfMemoryError:
            row["status"] = "oom_during_setup"
        records.append(row)
    return records

