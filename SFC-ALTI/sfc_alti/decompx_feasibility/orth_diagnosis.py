"""Experiment 3: Multi-layer geometric & spectral stability diagnosis for SAE vs OP-SAE DecompX.

Compares 8 propagation operators across depths L in {1, 3, 6, 9, 12}:
  - Dense-DecompX
  - SAE-DecompX           (J_A = D_A W_{e,A})
  - SAE-SpecNorm-DecompX  (J_A / sigma_max(J_A))
  - PCA-DecompX           (fixed rank-k PCA orthogonal projection)
  - RandomOrth-DecompX    (random rank-k orthogonal projection)
  - TopK-Neuron-DecompX   (dynamic top-k native coordinate mask)
  - SAE-Orth-DecompX      (exact orthogonal projection P_A = U_A U_A^T)
  - OP-SAE-DecompX        (regularized projection P_A^lam = D_A (D_A^T D_A + lam I)^{-1} D_A^T)

Includes matrix-free power iteration via autograd JVP/VJP for the composite propagation
operator spectral norm sigma_max(F_{L-1} ... F_0) without materializing full [Td, Td] Jacobians.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .decompx_core import (
    DecompXConfig,
    _gelu_zo_gate,
    _ln_linear_part,
    _ln_sigma,
    _split_heads,
    decompx_forward,
    input_activations,
    validate_single_input,
)
from .sae_subspace import (
    SubspaceOperator,
    active_decoder_ranks,
    extract_active_sae_subspace,
    apply_subspace_to_contributions,
    build_subspace_operator,
)


ORTH_DIAG_METHODS = (
    "Dense-DecompX",
    "SAE-DecompX",
    "SAE-SpecNorm-DecompX",
    "PCA-DecompX",
    "RandomOrth-DecompX",
    "TopK-Neuron-DecompX",
    "SAE-Orth-DecompX",
    "OP-SAE-DecompX",
)

_METHOD_TO_SUBSPACE = {
    "Dense-DecompX": "Dense",
    "SAE-DecompX": "SAE-Vanilla",
    "SAE-SpecNorm-DecompX": "SAE-SpecNorm",
    "PCA-DecompX": "PCA",
    "RandomOrth-DecompX": "RandomOrth",
    "TopK-Neuron-DecompX": "TopK-Neuron",
    "SAE-Orth-DecompX": "SAE-Orth",
    "OP-SAE-DecompX": "OP-SAE",
}


def _collect_frozen_clean_gates(model, x0: torch.Tensor, max_layers: int) -> Dict[str, List[torch.Tensor]]:
    """Collect frozen clean attention P, LN sigmas, GeLU_ZO gates, and hook hiddens up to max_layers."""
    T, d = x0.shape
    Ps, s1s, s2s, gates, hs = [], [], [], [], []
    with torch.no_grad():
        xc = x0
        for l in range(max_layers):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            q, k = _split_heads(a, a.query(xc)), _split_heads(a, a.key(xc))
            P = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(a.attention_head_size), dim=-1)
            v = _split_heads(a, a.value(xc))
            r1 = xc + layer.attention.output.dense((P @ v).permute(1, 0, 2).reshape(T, d))
            ln1 = layer.attention.output.LayerNorm
            s1 = _ln_sigma(r1, ln1)
            h = ln1(r1)
            u = layer.intermediate.dense(h)
            gate = _gelu_zo_gate(u)
            r2 = h + layer.output.dense(u * gate)
            ln2 = layer.output.LayerNorm
            s2 = _ln_sigma(r2, ln2)
            xc = ln2(r2)
            Ps.append(P)
            s1s.append(s1)
            s2s.append(s2)
            gates.append(gate)
            hs.append(h)
    return {"P": Ps, "s1": s1s, "s2": s2s, "gate": gates, "h": hs}


def _apply_linear_stack(
    model,
    v_in: torch.Tensor,
    clean: Dict[str, List[torch.Tensor]],
    ops: Dict[int, SubspaceOperator],
    depth: int,
) -> torch.Tensor:
    """Apply the pure linear part of DecompX propagation F_{depth-1} ... F_0 to vector v_in [T, d]."""
    T, d = v_in.shape
    x = v_in
    for l in range(depth):
        layer = model.bert.encoder.layer[l]
        a = layer.attention.self
        P = clean["P"][l]
        v = _split_heads(a, F.linear(x, a.value.weight))
        ctx = (P @ v).permute(1, 0, 2).reshape(T, d)
        r1 = x + F.linear(ctx, layer.attention.output.dense.weight)
        h = _ln_linear_part(r1, clean["s1"][l], layer.attention.output.LayerNorm)

        op = ops[l]
        if op.left is not None and op.right is not None:
            z = torch.einsum("tkd,td->tk", op.right, h)
            h = torch.einsum("tdk,tk->td", op.left, z)

        u = F.linear(h, layer.intermediate.dense.weight)
        ffn = F.linear(u * clean["gate"][l], layer.output.dense.weight)
        r2 = h + ffn
        x = _ln_linear_part(r2, clean["s2"][l], layer.output.LayerNorm)
    return x


def composite_spectral_norm_power_iter(
    model,
    batch: Dict[str, torch.Tensor],
    ops: Dict[int, SubspaceOperator],
    depth: int,
    n_iters: int = 20,
    seed: int = 42,
) -> Dict[str, float]:
    """Matrix-free power iteration for sigma_max(F_{depth-1} ... F_0) using linear forward & autograd VJP.

    Never materializes the [T*d, T*d] composite Jacobian.
    Computes u_{k+1} = F v_k / ||F v_k||, v_{k+1} = F^T u_{k+1} / ||F^T u_{k+1}||.
    """
    validate_single_input(model, batch)
    if n_iters < 2:
        raise ValueError("At least two spectral iterations are required")
    if depth < 1 or depth > model.config.num_hidden_layers:
        raise ValueError(f"depth must be in [1, {model.config.num_hidden_layers}], got {depth}")

    with torch.no_grad():
        x0 = input_activations(model, batch)[0]
    clean = _collect_frozen_clean_gates(model, x0, max_layers=depth)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 31 * int(depth))
    v = torch.randn(x0.shape, generator=gen, dtype=x0.dtype).to(x0.device)
    v = v / v.norm().clamp_min(1e-12)

    sigma = 0.0
    prev_sigma = 0.0
    for _ in range(n_iters):
        v_var = v.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            Fv = _apply_linear_stack(model, v_var, clean, ops, depth=depth)
            u_norm = Fv.norm().clamp_min(1e-12)
            u = (Fv / u_norm).detach()
            # Adjoint action F^T u via single VJP
            (FT_u,) = torch.autograd.grad((Fv * u).sum(), v_var)
        prev_sigma = sigma
        sigma = float(FT_u.norm().item())
        v = (FT_u / FT_u.norm().clamp_min(1e-12)).detach()

    rel_change = abs(sigma - prev_sigma) / max(1e-12, abs(sigma))
    return {
        "depth": int(depth),
        "sigma_max": float(sigma),
        "rel_convergence": float(rel_change),
        "n_iters": int(n_iters),
    }


def diagnose_multilayer_propagation(
    model,
    batch: Dict[str, torch.Tensor],
    saes: Dict[int, Any],
    rank: int = 64,
    lam: float = 1e-6,
    depths: Sequence[int] = (1, 3, 6, 9, 12),
    methods: Sequence[str] = ORTH_DIAG_METHODS,
    pca_bases: Optional[Dict[int, torch.Tensor]] = None,
    bias_decomp_type: str = "none",
    power_iters: int = 15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Experiment 3 geometric & spectral diagnosis across methods and propagation depths.

    At every layer l, replaces hook contribution C_h with op_l(C_h) and tracks:
      - Unattributed residual mass (||h_clean - sum_t C_h - b_h|| / ||h_clean||)
      - Per-layer contribution vector norm, direction cosine vs Dense-DecompX, relative L2 error
      - Composite spectral norm sigma_max(F_{L-1} ... F_0) at requested depths
      - Final margin & logit attribution error vs Dense-DecompX
    """
    if bias_decomp_type != "none":
        raise ValueError("A fixed composite spectrum for the propagated token vectors requires 'none'")
    L = model.config.num_hidden_layers
    valid_depths = sorted({int(dp) for dp in depths if 1 <= int(dp) <= L})

    # 1. Dense reference run
    dense_cfg = DecompXConfig(
        bias_decomp_type=bias_decomp_type,
        record_layers=tuple(range(L)),
        record_hook_contributions=True,
    )
    ref = decompx_forward(model, batch, config=dense_cfg)
    ranks = {l: active_decoder_ranks(extract_active_sae_subspace(saes[l], ref.hook_hiddens[l])["D_a"])
             for l in range(L)}

    results: Dict[str, Any] = {
        "target_class": ref.target_class,
        "seq_len": int(batch["input_ids"].shape[1]),
        "depths": valid_depths,
        "bias_decomp_type": bias_decomp_type,
        "spectral_operator": "frozen linear source-token contribution stack",
        "effective_active_decoder_ranks": {l: ranks[l].tolist() for l in ranks},
        "methods": {},
    }

    for method in methods:
        sub_name = _METHOD_TO_SUBSPACE[method]
        if sub_name == "PCA" and pca_bases is None:
            raise ValueError("PCA requires frozen training bases")

        # Build per-layer operators once from clean hook activations
        ops: Dict[int, SubspaceOperator] = {}
        for l in range(L):
            ops[l] = build_subspace_operator(
                method=sub_name,
                h_clean=ref.hook_hiddens[l],
                rank=rank,
                sae=saes.get(l),
                lam=lam,
                pca_basis=None if pca_bases is None else pca_bases.get(l),
                seed=int(seed) + 1009 * l,
                rank_by_position=ranks[l],
            )

        # Track unattributed residual ratio introduced by projecting C_h at each layer
        unattributed_ratios: Dict[int, float] = {}

        def _hook_fn(l: int, C_h: torch.Tensor, b_h: torch.Tensor, h_clean: torch.Tensor):
            op = ops[l]
            if op.left is None:
                unattributed_ratios[l] = float(
                    (h_clean - (C_h.sum(dim=1) + b_h)).norm().item() / (h_clean.norm().item() + 1e-12)
                )
                return C_h, b_h
            C_proj, _ = apply_subspace_to_contributions(op, C_h)
            # Residual outside subspace cannot be attributed to tokens; move to unallocated bias b_h
            residual_vec = (C_h - C_proj).sum(dim=1)
            unattributed_ratios[l] = float(
                residual_vec.norm().item() / (h_clean.norm().item() + 1e-12)
            )
            return C_proj, b_h + residual_vec

        out = decompx_forward(model, batch, config=dense_cfg, layer_hook_fn=_hook_fn)

        # Layerwise metrics vs Dense reference
        layer_metrics = []
        for l in range(L):
            C_ref = ref.layer_contributions[l].double()
            C_cur = out.layer_contributions[l].double()
            diff = C_cur - C_ref
            rel_err = float(diff.norm().item() / (C_ref.norm().item() + 1e-12))
            cos = float(
                (C_ref * C_cur).sum().item()
                / ((C_ref.norm().item() * C_cur.norm().item()) + 1e-12)
            )
            layer_metrics.append({
                "layer": l,
                "contrib_fro_norm": float(C_cur.norm().item()),
                "ref_fro_norm": float(C_ref.norm().item()),
                "norm_ratio_vs_dense": float(C_cur.norm().item() / (C_ref.norm().item() + 1e-12)),
                "cosine_vs_dense": cos,
                "rel_error_vs_dense": rel_err,
                "unattributed_residual_ratio": unattributed_ratios.get(l, 0.0),
            })

        # Composite spectral norm across requested depths
        spectral_by_depth = {}
        for dp in valid_depths:
            spectral_by_depth[dp] = composite_spectral_norm_power_iter(
                model, batch, ops=ops, depth=dp, n_iters=power_iters, seed=seed
            )

        # Final scalar attribution error vs Dense-DecompX
        margin_err = float(
            (out.margin_scores - ref.margin_scores).norm().item()
            / (ref.margin_scores.norm().item() + 1e-12)
        )
        logit_err = float(
            (out.logit_scores - ref.logit_scores).norm().item()
            / (ref.logit_scores.norm().item() + 1e-12)
        )

        results["methods"][method] = {
            "layer_metrics": layer_metrics,
            "spectral_by_depth": spectral_by_depth,
            "final_margin_rel_error": margin_err,
            "final_logit_rel_error": logit_err,
            "margin_scores": out.margin_scores.detach().cpu().tolist(),
            "logit_scores": out.logit_scores.detach().cpu().tolist(),
            "final_logit_recon_error": out.final_logit_recon_error,
            "unallocated_bias_logits": out.bias_logits.detach().cpu().tolist(),
            "max_layer_reconstruction_error": max(out.layer_recon_errors.values()),
        }

    return results
