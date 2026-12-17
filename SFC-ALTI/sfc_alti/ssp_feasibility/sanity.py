"""Stage S0 mathematical and real-BERT equivalence verification suite (18 mandatory checks).

Artificial mathematical checks run in IEEE-754 FP64 with `atol=1e-8, rtol=1e-8`.
Real BERT + TopK SAE equivalence checks run in FP32 with `atol=1e-4, rtol=1e-4`.
Tolerances are never auto-relaxed; any check failure blocks progression to Stage S1.
"""
from __future__ import annotations

import itertools
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..topk_sae import TopKSAE
from .assets import (
    LoadedSSPAssets,
    build_mask_reference_batch,
    encode_single_row,
    identify_sequence_positions,
)
from .interventions import (
    compute_true_position_intervention_effects,
    evaluate_common_position_interventions,
    sample_content_position_subsets,
)
from .local_forward import (
    capture_dual_layer_activations,
    capture_multi_layer_hooks,
    compute_fixed_class_margin,
    compute_upstream_margin_gradient,
    forward_b1_from_hook,
    forward_from_hook_to_logits,
    forward_hook_to_hook,
    forward_tail_from_last_hook_cls,
    forward_tail_from_last_hook_full,
    get_bert_extended_attention_mask,
)
from .representations import (
    PLAYER_TYPE_ERROR,
    PLAYER_TYPE_FEATURE,
    PLAYER_TYPE_REMAINDER,
    S1_METHODS,
    PlayerSet,
    build_player_set,
    reconstruct_hidden_from_coalition,
)
from .shapley import (
    deterministic_prefix_sum,
    exact_shapley,
    generate_nested_permutations,
    permutation_shapley,
)


class EndpointVerificationError(AssertionError):
    """Raised when coalition endpoints or Shapley sum diverge from actual original-model margins."""


def verify_sample_endpoints_and_conservation(
    v_empty: float,
    v_full: float,
    shapley_sum: Optional[float],
    reference_margin: float,
    original_margin: float,
    atol: float = 1e-4,
    require_complete_sum: bool = False,
) -> Dict[str, float]:
    """Enforce exact match between coalition endpoints and original BERT margins on every sample.

    Prevents self-telescoping `v_full - prev_val` from masking a corrupted reference, wrong SAE
    `input_scale`, omitted completion player, or flipped target-class margin direction.
    """
    if not (np.isfinite(v_empty) and np.isfinite(v_full) and np.isfinite(reference_margin) and np.isfinite(original_margin)):
        raise EndpointVerificationError("Non-finite margin encountered during endpoint verification")
    empty_err = abs(float(v_empty) - float(reference_margin))
    full_err = abs(float(v_full) - float(original_margin))
    true_delta = float(original_margin) - float(reference_margin)

    if empty_err > float(atol):
        raise EndpointVerificationError(
            f"Empty-coalition endpoint mismatch: v(empty)={v_empty:.6f} vs reference_margin={reference_margin:.6f} "
            f"(abs_err={empty_err:.3e} > atol={atol:.1e})"
        )
    if full_err > float(atol):
        raise EndpointVerificationError(
            f"Full-coalition endpoint mismatch: v(full)={v_full:.6f} vs original_margin={original_margin:.6f} "
            f"(abs_err={full_err:.3e} > atol={atol:.1e})"
        )

    sum_err = 0.0
    if shapley_sum is not None:
        if not np.isfinite(shapley_sum):
            raise EndpointVerificationError("Non-finite shapley_sum encountered")
        sum_err = abs(float(shapley_sum) - true_delta)
        # Allow 2x endpoint tolerance because delta combines two FP32 forward evaluations
        if sum_err > 2.0 * float(atol):
            raise EndpointVerificationError(
                f"Global margin conservation mismatch: sum(phi)={shapley_sum:.6f} vs "
                f"(m_orig - m_ref)={true_delta:.6f} (abs_err={sum_err:.3e} > {2.0 * float(atol):.1e})"
            )
    elif require_complete_sum:
        raise EndpointVerificationError("Expected non-null shapley_sum for completed estimate")

    return {
        "empty_endpoint_abs_error": empty_err,
        "full_endpoint_abs_error": full_err,
        "true_delta_conservation_abs_error": sum_err,
    }


def _close_metrics(a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> Dict[str, Any]:
    a64 = a.detach().to(torch.float64).cpu()
    b64 = b.detach().to(torch.float64).cpu()
    diff = (a64 - b64).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = b64.abs().clamp_min(1e-12)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    passed = bool(torch.allclose(a64, b64, atol=float(atol), rtol=float(rtol)))
    return {
        "passed": passed,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "atol": float(atol),
        "rtol": float(rtol),
    }


def _make_synthetic_player_set_fp64(
    h_orig: torch.Tensor,
    h_ref: torch.Tensor,
    increments: Sequence[torch.Tensor],
    positions: Sequence[int],
    feature_ids: Optional[Sequence[int]] = None,
) -> PlayerSet:
    n = len(increments)
    d = h_orig.shape[-1]
    fids = list(range(n)) if feature_ids is None else [int(x) for x in feature_ids]
    inc_mat = (
        torch.stack([u.to(torch.float64) for u in increments], dim=0)
        if n > 0
        else torch.zeros((0, d), dtype=torch.float64)
    )
    norms = inc_mat.norm(dim=-1) if n > 0 else torch.zeros(0, dtype=torch.float64)
    return PlayerSet(
        method="SAE_Full",
        layer=0,
        cls_only=False,
        h_orig=h_orig.to(torch.float64),
        h_ref=h_ref.to(torch.float64),
        target_positions=sorted(set(int(p) for p in range(h_orig.shape[0]))),
        positions=torch.tensor(list(positions), dtype=torch.long),
        feature_ids=torch.tensor(fids, dtype=torch.long),
        type_codes=torch.zeros(n, dtype=torch.long),
        activation_diffs=norms,
        ranking_scores=None,
        storage_mode="dense_vectors",
        dense_increments=inc_mat,
    )


def run_synthetic_math_s0_checks(atol: float = 1e-8, rtol: float = 1e-8) -> Dict[str, Dict[str, Any]]:
    """Run FP64 mathematical correctness checks (Checks 1..13, 17, 18-synthetic)."""
    results: Dict[str, Dict[str, Any]] = {}
    gen = torch.Generator(device="cpu").manual_seed(20261213)

    # 1. Linear function exact Shapley: v(S) = c0 + <W, h(S)> => phi_i = <W[pos_i], u_i>
    h0_lin = torch.randn((2, 6), generator=gen, dtype=torch.float64)
    h1_lin = torch.randn((2, 6), generator=gen, dtype=torch.float64)
    W_lin = torch.randn((2, 6), generator=gen, dtype=torch.float64)
    c0_lin = -0.375
    ps_lin = build_player_set("Dense_Full", layer=0, h_orig=h1_lin, h_ref=h0_lin, target_positions=(0, 1))
    ex_lin = exact_shapley(
        ps_lin,
        lambda bh: c0_lin + (bh * W_lin.unsqueeze(0)).sum(dim=(-1, -2)),
        max_players=14,
    )
    expected_lin = torch.tensor(
        [
            float(W_lin[p.token_position, p.feature_id].item()) * p.activation_difference
            for p in ps_lin.iter_players()
        ],
        dtype=torch.float64,
    )
    results["01_linear_exact_shapley"] = {
        **_close_metrics(ex_lin.phi, expected_lin, atol=atol, rtol=rtol),
        "conservation_error": ex_lin.conservation_error,
    }

    # 2. Bilinear interaction Shapley: f(x_0, x_1) = x_0^T M x_1 => exact half-midpoint rule
    a0 = torch.randn(5, generator=gen, dtype=torch.float64)
    b0 = torch.randn(5, generator=gen, dtype=torch.float64)
    da = torch.randn(5, generator=gen, dtype=torch.float64)
    db = torch.randn(5, generator=gen, dtype=torch.float64)
    M_bi = torch.randn((5, 5), generator=gen, dtype=torch.float64)
    h0_bi = torch.stack([a0, b0], dim=0)
    h1_bi = torch.stack([a0 + da, b0 + db], dim=0)
    ps_bi = _make_synthetic_player_set_fp64(h1_bi, h0_bi, [da, db], positions=[0, 1])
    ex_bi = exact_shapley(
        ps_bi,
        lambda bh: torch.einsum("bi,ij,bj->b", bh[:, 0, :], M_bi, bh[:, 1, :]),
    )
    a_mid = a0 + 0.5 * da
    b_mid = b0 + 0.5 * db
    expected_bi = torch.tensor(
        [float(da @ M_bi @ b_mid), float(a_mid @ M_bi @ db)],
        dtype=torch.float64,
    )
    results["02_bilinear_interaction_shapley"] = _close_metrics(ex_bi.phi, expected_bi, atol=atol, rtol=rtol)

    # 3. Dummy Player zero contribution & active-game invariance: phi_i(v_N) == phi_i(v_A)
    u_a = torch.randn(6, generator=gen, dtype=torch.float64)
    u_b = torch.randn(6, generator=gen, dtype=torch.float64)
    u_zero = torch.zeros(6, dtype=torch.float64)
    u_c = torch.randn(6, generator=gen, dtype=torch.float64)
    h0_dm = torch.randn((2, 6), generator=gen, dtype=torch.float64)
    h1_dm = h0_dm.clone()
    h1_dm[0] += u_a + u_b
    h1_dm[1] += u_c
    W_nl = torch.randn((2, 6), generator=gen, dtype=torch.float64)

    def _nl_val(bh: torch.Tensor) -> torch.Tensor:
        z = (bh * W_nl.unsqueeze(0)).sum(dim=-1)
        return torch.tanh(z[:, 0]) * torch.sin(z[:, 1]) + 0.25 * (z[:, 0] ** 2)

    ps_with_dummy = _make_synthetic_player_set_fp64(
        h1_dm, h0_dm, [u_a, u_zero, u_b, u_zero, u_c], positions=[0, 0, 0, 1, 1]
    )
    ps_active_only = _make_synthetic_player_set_fp64(
        h1_dm, h0_dm, [u_a, u_b, u_c], positions=[0, 0, 1]
    )
    ex_with = exact_shapley(ps_with_dummy, _nl_val)
    ex_act = exact_shapley(ps_active_only, _nl_val)
    dummy_vals = ex_with.phi[torch.tensor([1, 3])]
    active_from_with = ex_with.phi[torch.tensor([0, 2, 4])]
    c3_dummy = _close_metrics(dummy_vals, torch.zeros_like(dummy_vals), atol=atol, rtol=rtol)
    c3_inv = _close_metrics(active_from_with, ex_act.phi, atol=atol, rtol=rtol)
    results["03_dummy_player_zero_and_invariance"] = {
        "passed": bool(c3_dummy["passed"] and c3_inv["passed"]),
        "dummy_max_abs": c3_dummy["max_abs_error"],
        "active_invariance_max_abs": c3_inv["max_abs_error"],
        "atol": float(atol),
    }

    # Synthetic SAE in FP64 with non-unit input_scale and nonzero b_dec for Checks 4..9
    sae64 = TopKSAE(activation_dim=16, dict_size=64, k=6).to(torch.float64).eval().requires_grad_(False)
    with torch.no_grad():
        torch.manual_seed(919)
        w = torch.randn(16, 64, dtype=torch.float64)
        w /= w.norm(dim=0, keepdim=True)
        sae64.decoder.weight.copy_(w)
        sae64.encoder.weight.copy_(w.t() * 1.1)
        sae64.encoder.bias.copy_(torch.randn(64, dtype=torch.float64) * 0.05)
        sae64.b_dec.copy_(torch.randn(16, dtype=torch.float64) * 0.2)
        sae64.input_scale.fill_(2.75)

    h0_s = torch.randn((4, 16), generator=gen, dtype=torch.float64)
    h1_s = torch.randn((4, 16), generator=gen, dtype=torch.float64)
    g_s = torch.randn((4, 16), generator=gen, dtype=torch.float64)
    t_pos_s = (0, 1, 2, 3)

    ps_map = {
        m: build_player_set(
            m, layer=0, h_orig=h1_s, h_ref=h0_s, target_positions=t_pos_s,
            sae=sae64, grad_h=g_s, default_top_m=8,
        )
        for m in ("Dense_Full", "SAE_Full", "Dense_Top8", "SAE_Top8")
    }

    # 4. Empty coalition recovers reference state
    empty_errs = [
        _close_metrics(reconstruct_hidden_from_coalition(ps, []), h0_s, atol=atol, rtol=rtol)
        for ps in ps_map.values()
    ]
    results["04_empty_coalition_recovers_reference_fp64"] = {
        "passed": all(x["passed"] for x in empty_errs),
        "max_abs_error": max(x["max_abs_error"] for x in empty_errs),
        "atol": float(atol),
    }

    # 5. Full coalition recovers original state
    full_errs = [
        _close_metrics(
            reconstruct_hidden_from_coalition(ps, list(range(ps.num_players))),
            h1_s, atol=atol, rtol=rtol,
        )
        for ps in ps_map.values()
    ]
    results["05_full_coalition_recovers_original_fp64"] = {
        "passed": all(x["passed"] for x in full_errs),
        "max_abs_error": max(x["max_abs_error"] for x in full_errs),
        "atol": float(atol),
    }

    # 6. Dense Full increment reconstruction
    ps_df = ps_map["Dense_Full"]
    rec_df = reconstruct_hidden_from_coalition(ps_df, list(range(ps_df.num_players)))
    c6 = _close_metrics(rec_df - h0_s, h1_s - h0_s, atol=atol, rtol=rtol)
    results["06_dense_full_increment_reconstruction"] = {
        **c6,
        "passed": bool(c6["passed"] and ps_df.num_error_players == 0 and ps_df.num_remainder_players == 0),
        "num_players": ps_df.num_players,
    }

    # 7. SAE Full increment reconstruction
    ps_sf = ps_map["SAE_Full"]
    rec_sf = reconstruct_hidden_from_coalition(ps_sf, list(range(ps_sf.num_players)))
    c7 = _close_metrics(rec_sf - h0_s, h1_s - h0_s, atol=atol, rtol=rtol)
    results["07_sae_full_increment_reconstruction"] = {
        **c7,
        "passed": bool(c7["passed"] and ps_sf.num_remainder_players == 0 and ps_sf.num_error_players > 0),
        "num_feature_players": ps_sf.num_feature_players,
        "num_error_players": ps_sf.num_error_players,
    }

    # 8. Top-M with separate error and screening remainder completion
    ps_dt = ps_map["Dense_Top8"]
    ps_st = ps_map["SAE_Top8"]
    c8_d = _close_metrics(
        reconstruct_hidden_from_coalition(ps_dt, list(range(ps_dt.num_players))), h1_s, atol=atol, rtol=rtol
    )
    c8_s = _close_metrics(
        reconstruct_hidden_from_coalition(ps_st, list(range(ps_st.num_players))), h1_s, atol=atol, rtol=rtol
    )
    types_st = {p.player_type for p in ps_st.iter_players()}
    sep_ok = (
        ps_dt.num_feature_players == 8
        and ps_dt.num_error_players == 0
        and ps_dt.num_remainder_players > 0
        and ps_st.num_feature_players == 8
        and PLAYER_TYPE_FEATURE in types_st
        and PLAYER_TYPE_ERROR in types_st
        and PLAYER_TYPE_REMAINDER in types_st
    )
    results["08_top_m_and_completion_reconstruction"] = {
        "passed": bool(c8_d["passed"] and c8_s["passed"] and sep_ok),
        "dense_top_max_abs": c8_d["max_abs_error"],
        "sae_top_max_abs": c8_s["max_abs_error"],
        "separate_error_and_remainder": bool(sep_ok),
    }

    # 9. SAE input_scale and decoder bias cancellation + fold_scale invariance
    a1 = sae64.encode(h1_s)
    a0_enc = sae64.encode(h0_s)
    dec_diff = sae64.decode(a1) - sae64.decode(a0_enc)
    feat_only_indices = [p.player_index for p in ps_sf.iter_players() if p.player_type == PLAYER_TYPE_FEATURE]
    feat_sum = reconstruct_hidden_from_coalition(ps_sf, feat_only_indices) - h0_s
    c9_unfolded = _close_metrics(feat_sum, dec_diff, atol=atol, rtol=rtol)

    import copy
    sae64_folded = copy.deepcopy(sae64)
    sae64_folded.fold_scale()
    ps_sf_folded = build_player_set("SAE_Full", layer=0, h_orig=h1_s, h_ref=h0_s, target_positions=t_pos_s, sae=sae64_folded)
    rec_folded = reconstruct_hidden_from_coalition(ps_sf_folded, feat_only_indices) - h0_s
    c9_folded = _close_metrics(feat_sum, rec_folded, atol=atol, rtol=rtol)
    results["09_sae_input_scale_and_bias_handling"] = {
        "passed": bool(c9_unfolded["passed"] and c9_folded["passed"]),
        "decode_diff_max_abs": c9_unfolded["max_abs_error"],
        "folded_vs_unfolded_max_abs": c9_folded["max_abs_error"],
        "tested_input_scale": 2.75,
    }

    # 10. Exact Shapley vs full-factorial (n! = 720) permutation evaluation on nonlinear game
    u_6 = [torch.randn(6, generator=gen, dtype=torch.float64) for _ in range(6)]
    pos_6 = [0, 0, 0, 1, 1, 1]
    h0_6 = torch.randn((2, 6), generator=gen, dtype=torch.float64)
    h1_6 = h0_6.clone()
    for p_idx, u_v in zip(pos_6, u_6):
        h1_6[p_idx] += u_v
    ps_6 = _make_synthetic_player_set_fp64(h1_6, h0_6, u_6, pos_6)
    ex_6 = exact_shapley(ps_6, _nl_val)
    all_720 = torch.tensor(list(itertools.permutations(range(6))), dtype=torch.long)
    pm_720 = permutation_shapley(
        ps_6, _nl_val, num_permutations=len(all_720), batch_size=17,
        per_sample_timeout_sec=None, telescoping_atol=atol, permutations_override=all_720,
    )
    assert pm_720.phi is not None
    results["10_exact_vs_full_permutation_shapley"] = _close_metrics(pm_720.phi, ex_6.phi, atol=atol, rtol=rtol)

    # 11. Same permutations across different batch sizes (FP64 synthetic)
    perms_sub = generate_nested_permutations(6, 8, seed=42)
    ref_bs = permutation_shapley(
        ps_6, _nl_val, num_permutations=8, batch_size=1,
        per_sample_timeout_sec=None, telescoping_atol=atol, permutations_override=perms_sub,
    )
    assert ref_bs.phi is not None
    bs_diffs = []
    for bs in (2, 5, 16, 64):
        cur_bs = permutation_shapley(
            ps_6, _nl_val, num_permutations=8, batch_size=bs,
            per_sample_timeout_sec=None, telescoping_atol=atol, permutations_override=perms_sub,
        )
        assert cur_bs.phi is not None
        bs_diffs.append(_close_metrics(cur_bs.phi, ref_bs.phi, atol=atol, rtol=rtol))
    results["11_batch_size_invariance_fp64"] = {
        "passed": all(x["passed"] for x in bs_diffs),
        "max_abs_error": max(x["max_abs_error"] for x in bs_diffs),
        "tested_batch_sizes": [1, 2, 5, 16, 64],
    }

    # 12. Weighted scalarization linearity: Shapley(sum_j w_j v_j) == sum_j w_j Shapley(v_j)
    W_vec = torch.randn((4, 2, 6), generator=gen, dtype=torch.float64)
    weights_k = torch.tensor([0.7, -1.25, 0.35, 2.1], dtype=torch.float64)

    def _vec_fn(bh: torch.Tensor) -> torch.Tensor:
        # Returns [B, 4] nonlinear outputs
        proj = torch.einsum("btd,ktd->bk", bh, W_vec)
        return torch.tanh(proj) + 0.15 * (proj**2)

    explicit_mat = torch.stack(
        [exact_shapley(ps_6, lambda bh, j=j: _vec_fn(bh)[:, j]).phi for j in range(4)],
        dim=1,
    )  # [6, 4]
    scalar_ex = exact_shapley(ps_6, lambda bh: (_vec_fn(bh) * weights_k.unsqueeze(0)).sum(dim=-1))
    c12_ex = _close_metrics(scalar_ex.phi, explicit_mat @ weights_k, atol=atol, rtol=rtol)

    explicit_mc = torch.stack(
        [
            permutation_shapley(
                ps_6, lambda bh, j=j: _vec_fn(bh)[:, j], num_permutations=8, seed=42,
                batch_size=16, per_sample_timeout_sec=None, telescoping_atol=atol,
            ).phi
            for j in range(4)
        ],
        dim=1,
    )
    scalar_mc = permutation_shapley(
        ps_6, lambda bh: (_vec_fn(bh) * weights_k.unsqueeze(0)).sum(dim=-1),
        num_permutations=8, seed=42, batch_size=16, per_sample_timeout_sec=None, telescoping_atol=atol,
    )
    assert scalar_mc.phi is not None
    c12_mc = _close_metrics(scalar_mc.phi, explicit_mc @ weights_k, atol=atol, rtol=rtol)
    results["12_weighted_scalarization_linearity"] = {
        "passed": bool(c12_ex["passed"] and c12_mc["passed"]),
        "exact_max_abs": c12_ex["max_abs_error"],
        "mc_same_seed_max_abs": c12_mc["max_abs_error"],
    }

    # 13. Positive/negative cancellation (Delta v == 0, phi != 0) & exact zero-difference (h == h0)
    u_pos = torch.tensor([1.5, -0.8, 0.4, 0.0, 0.0, 0.0], dtype=torch.float64)
    u_neg = -u_pos
    h0_can = torch.zeros((2, 6), dtype=torch.float64)
    ps_can = _make_synthetic_player_set_fp64(h0_can.clone(), h0_can, [u_pos, u_neg], positions=[0, 0])
    ex_can = exact_shapley(ps_can, lambda bh: (bh[:, 0, :] ** 3 + bh[:, 0, :] ** 2).sum(dim=-1))
    ps_zero = build_player_set("Dense_Full", layer=0, h_orig=h0_can, h_ref=h0_can, target_positions=(0, 1))
    pm_zero = permutation_shapley(
        ps_zero, lambda bh: bh.sum(dim=(-1, -2)), num_permutations=4, per_sample_timeout_sec=None
    )
    can_ok = (
        abs(ex_can.v_full - ex_can.v_empty) <= atol
        and abs(float(ex_can.phi.sum().item())) <= atol
        and float(ex_can.phi.abs().max().item()) > 1e-3
        and ps_zero.num_players == 0
        and pm_zero.phi is not None
        and pm_zero.phi.numel() == 0
    )
    results["13_cancellation_and_zero_difference"] = {
        "passed": bool(can_ok),
        "cancellation_sum_err": abs(float(ex_can.phi.sum().item())),
        "cancellation_max_abs_phi": float(ex_can.phi.abs().max().item()),
        "zero_diff_num_players": ps_zero.num_players,
    }

    # 17. Seed reproducibility and nested permutation prefixes
    p_m4_a = generate_nested_permutations(10, 4, seed=42)
    p_m4_b = generate_nested_permutations(10, 4, seed=42)
    p_m8 = generate_nested_permutations(10, 8, seed=42)
    p_s43 = generate_nested_permutations(10, 4, seed=43)
    r_a = permutation_shapley(ps_6, _nl_val, num_permutations=4, seed=42, per_sample_timeout_sec=None)
    r_b = permutation_shapley(ps_6, _nl_val, num_permutations=4, seed=42, per_sample_timeout_sec=None)
    r_c = permutation_shapley(ps_6, _nl_val, num_permutations=4, seed=43, per_sample_timeout_sec=None)
    assert r_a.phi is not None and r_b.phi is not None and r_c.phi is not None
    seed_ok = (
        torch.equal(p_m4_a, p_m4_b)
        and torch.equal(p_m8[:4], p_m4_a)
        and not torch.equal(p_m4_a, p_s43)
        and torch.equal(r_a.phi, r_b.phi)
        and not torch.allclose(r_a.phi, r_c.phi)
    )
    results["17_seed_reproducibility_and_nested_prefixes"] = {
        "passed": bool(seed_ok),
        "same_seed_max_diff": float((r_a.phi - r_b.phi).abs().max().item()),
        "diff_seed_l1_diff": float((r_a.phi - r_c.phi).abs().sum().item()),
    }

    # 18 (FP64 part). Position grouping and common intervention state equivalence
    u_set = [1, 3]
    h_direct_rep = h1_s.clone()
    h_direct_rep[u_set] = h0_s[u_set]
    pos_eq_checks = []
    for ps in ps_map.values():
        keep_idx = [p.player_index for p in ps.iter_players() if p.token_position not in u_set]
        h_coal_rep = reconstruct_hidden_from_coalition(ps, keep_idx)
        pos_eq_checks.append(_close_metrics(h_coal_rep, h_direct_rep, atol=atol, rtol=rtol))
    results["18_position_grouping_and_intervention_equivalence_fp64"] = {
        "passed": all(x["passed"] for x in pos_eq_checks),
        "max_abs_error": max(x["max_abs_error"] for x in pos_eq_checks),
    }

    return results


def run_model_s0_checks(
    assets: LoadedSSPAssets,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    num_sanity_rows: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """Run real BERT + TopK SAE FP32 equivalence checks on internal `sanity` rows."""
    results: Dict[str, Dict[str, Any]] = {}
    model = assets.model
    tokenizer = assets.tokenizer
    device = assets.device
    L = int(model.config.num_hidden_layers)
    layer_a = L - 1
    layer_b1 = L - 2
    if layer_a not in assets.saes or layer_b1 not in assets.saes:
        raise ValueError(f"S0 model checks require loaded SAEs at layers {layer_b1} and {layer_a}")

    rows = assets.sanity_rows[: max(2, min(int(num_sanity_rows), len(assets.sanity_rows)))]

    max_l11_full_err = 0.0
    max_l11_cls_err = 0.0
    max_l10_hook_err = 0.0
    max_l10_logits_err = 0.0
    l11_ok = True
    l10_ok = True

    empty_rec_err = 0.0
    full_rec_err = 0.0
    pos_int_err = 0.0
    rec_ok = True
    pos_int_ok = True

    for row in rows:
        orig_batch = encode_single_row(tokenizer, row, assets.base_cfg, device)
        ref_batch, pos_infos = build_mask_reference_batch(orig_batch, tokenizer)
        pinfo = pos_infos[0]

        logits_clean, hooks_clean = capture_multi_layer_hooks(model, orig_batch, [layer_b1, layer_a])
        h_b1 = hooks_clean[layer_b1]  # [1, T, d]
        h_a = hooks_clean[layer_a]    # [1, T, d]
        ext_mask = get_bert_extended_attention_mask(model, orig_batch["attention_mask"], dtype=h_a.dtype)

        with torch.no_grad():
            # Check 14: L11 full-seq tail & [CLS]-only tail vs model(**batch).logits
            lg_a_full = forward_tail_from_last_hook_full(model, h_a)
            lg_a_cls = forward_tail_from_last_hook_cls(model, h_a[:, 0, :])
            m14_full = _close_metrics(lg_a_full, logits_clean, atol=atol, rtol=rtol)
            m14_cls = _close_metrics(lg_a_cls, logits_clean, atol=atol, rtol=rtol)
            max_l11_full_err = max(max_l11_full_err, m14_full["max_abs_error"])
            max_l11_cls_err = max(max_l11_cls_err, m14_cls["max_abs_error"])
            l11_ok = l11_ok and m14_full["passed"] and m14_cls["passed"]

            # Check 15: L10 -> L11 hook-to-hook & L10 -> logits vs model(**batch).logits
            h_a_from_b1 = forward_hook_to_hook(model, layer_b1, layer_a, h_b1, ext_mask)
            lg_b1 = forward_from_hook_to_logits(model, layer_b1, h_b1, ext_mask, use_cls_tail_fastpath=True)
            m15_hook = _close_metrics(h_a_from_b1, h_a, atol=atol, rtol=rtol)
            m15_lg = _close_metrics(lg_b1, logits_clean, atol=atol, rtol=rtol)
            max_l10_hook_err = max(max_l10_hook_err, m15_hook["max_abs_error"])
            max_l10_logits_err = max(max_l10_logits_err, m15_lg["max_abs_error"])
            l10_ok = l10_ok and m15_hook["passed"] and m15_lg["passed"]

        # Real-model endpoint & position-intervention reconstruction across all 4 S1 methods
        dual = capture_dual_layer_activations(model, orig_batch, ref_batch, [layer_b1, layer_a])
        grad_b1 = compute_upstream_margin_gradient(
            model, layer_b1, dual.h_orig[layer_b1], dual.attention_mask, dual.target_class, cls_only=False
        )
        grad_a = compute_upstream_margin_gradient(
            model, layer_a, dual.h_orig[layer_a], dual.attention_mask, dual.target_class, cls_only=True
        )
        for m_name in S1_METHODS:
            ps_a = build_player_set(
                m_name, layer=layer_a, h_orig=dual.h_orig[layer_a], h_ref=dual.h_ref[layer_a],
                target_positions=(pinfo["cls_position"],), cls_only=True,
                sae=assets.saes[layer_a], grad_h=grad_a, default_top_m=32,
            )
            e_a0 = _close_metrics(
                reconstruct_hidden_from_coalition(ps_a, [])[0], dual.h_ref[layer_a][0], atol=atol, rtol=rtol
            )
            e_a1 = _close_metrics(
                reconstruct_hidden_from_coalition(ps_a, list(range(ps_a.num_players)))[0],
                dual.h_orig[layer_a][0], atol=atol, rtol=rtol,
            )

            ps_b1 = build_player_set(
                m_name, layer=layer_b1, h_orig=dual.h_orig[layer_b1], h_ref=dual.h_ref[layer_b1],
                target_positions=pinfo["valid_positions"], cls_only=False,
                sae=assets.saes[layer_b1], grad_h=grad_b1, default_top_m=32,
                cls_position=pinfo["cls_position"], sep_position=pinfo["sep_position"],
            )
            e_b0 = _close_metrics(
                reconstruct_hidden_from_coalition(ps_b1, []), dual.h_ref[layer_b1], atol=atol, rtol=rtol
            )
            e_b1 = _close_metrics(
                reconstruct_hidden_from_coalition(ps_b1, list(range(ps_b1.num_players))),
                dual.h_orig[layer_b1], atol=atol, rtol=rtol,
            )
            empty_rec_err = max(empty_rec_err, e_a0["max_abs_error"], e_b0["max_abs_error"])
            full_rec_err = max(full_rec_err, e_a1["max_abs_error"], e_b1["max_abs_error"])
            rec_ok = rec_ok and e_a0["passed"] and e_a1["passed"] and e_b0["passed"] and e_b1["passed"]

            # Real-model Check 18: replacing content subset U via vectorized position mask == row replacement
            if pinfo["content_positions"]:
                u_sub = pinfo["content_positions"][: max(1, len(pinfo["content_positions"]) // 2)]
                h_row_rep = dual.h_orig[layer_b1].clone()
                h_row_rep[u_sub] = dual.h_ref[layer_b1][u_sub]
                u_tensor = torch.tensor(u_sub, device=ps_b1.device, dtype=torch.long)
                keep = torch.nonzero(~torch.isin(ps_b1.positions, u_tensor), as_tuple=False).squeeze(-1)
                h_coal = reconstruct_hidden_from_coalition(ps_b1, keep)
                m18 = _close_metrics(h_coal, h_row_rep, atol=atol, rtol=rtol)
                pos_int_err = max(pos_int_err, m18["max_abs_error"])
                pos_int_ok = pos_int_ok and m18["passed"]

    results["14_bert_l11_local_forward_equivalence"] = {
        "passed": bool(l11_ok),
        "max_abs_error_full_seq": max_l11_full_err,
        "max_abs_error_cls_only": max_l11_cls_err,
        "atol": float(atol),
    }
    results["15_bert_l10_local_forward_equivalence"] = {
        "passed": bool(l10_ok),
        "max_abs_error_l11_hook": max_l10_hook_err,
        "max_abs_error_logits": max_l10_logits_err,
        "atol": float(atol),
    }
    results["04_05_real_model_endpoint_reconstruction"] = {
        "passed": bool(rec_ok),
        "empty_coalition_max_abs_error": empty_rec_err,
        "full_coalition_max_abs_error": full_rec_err,
        "atol": float(atol),
    }
    results["18_real_model_position_intervention_state_equivalence"] = {
        "passed": bool(pos_int_ok),
        "max_abs_error": pos_int_err,
        "atol": float(atol),
    }

    # Check 16: Multi-sample variable-length Padding and Attention Mask correctness
    texts = [r["text"] for r in rows]
    # Ensure distinct lengths by appending a short synthetic text if accidental equal length
    tok_lens = [len(tokenizer.encode(t, add_special_tokens=True)) for t in texts]
    if len(set(tok_lens)) < 2:
        texts = [texts[0], "good ."]
    padded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(assets.base_cfg["max_length"]),
        return_token_type_ids=False,
    )
    padded = {k: v.to(device) for k, v in padded.items()}
    assert bool((padded["attention_mask"] == 0).any()), "Padded test batch must contain actual [PAD] positions"

    ref_padded, pad_infos = build_mask_reference_batch(padded, tokenizer)
    mask_ref_ok = True
    for b_i, info in enumerate(pad_infos):
        orig_row_ids = padded["input_ids"][b_i].detach().cpu().tolist()
        ref_row_ids = ref_padded["input_ids"][b_i].detach().cpu().tolist()
        if ref_row_ids[info["cls_position"]] != tokenizer.cls_token_id:
            mask_ref_ok = False
        if ref_row_ids[info["sep_position"]] != tokenizer.sep_token_id:
            mask_ref_ok = False
        for cp in info["content_positions"]:
            if ref_row_ids[cp] != tokenizer.mask_token_id:
                mask_ref_ok = False
        for pp in info["pad_positions"]:
            if ref_row_ids[pp] != orig_row_ids[pp]:
                mask_ref_ok = False

    with torch.no_grad():
        lg_padded, hooks_padded = capture_multi_layer_hooks(model, padded, [layer_b1, layer_a])
        ext_pad = get_bert_extended_attention_mask(model, padded["attention_mask"], dtype=lg_padded.dtype)
        lg_pad_b1 = forward_from_hook_to_logits(model, layer_b1, hooks_padded[layer_b1], ext_pad)
        cls_rows = torch.stack(
            [hooks_padded[layer_a][b_i, pad_infos[b_i]["cls_position"], :] for b_i in range(len(pad_infos))],
            dim=0,
        )
        lg_pad_a = forward_tail_from_last_hook_cls(model, cls_rows)

        unpadded_lgs = []
        for t_str in texts:
            sb = tokenizer(
                t_str,
                return_tensors="pt",
                truncation=True,
                max_length=int(assets.base_cfg["max_length"]),
                return_token_type_ids=False,
            )
            sb = {k: v.to(device) for k, v in sb.items()}
            unpadded_lgs.append(model(**sb).logits[0])
        lg_unpadded = torch.stack(unpadded_lgs, dim=0)

    m16_vs_unpad = _close_metrics(lg_padded, lg_unpadded, atol=atol, rtol=rtol)
    m16_b1 = _close_metrics(lg_pad_b1, lg_unpadded, atol=atol, rtol=rtol)
    m16_a = _close_metrics(lg_pad_a, lg_unpadded, atol=atol, rtol=rtol)
    results["16_padded_batch_and_attention_mask_equivalence"] = {
        "passed": bool(mask_ref_ok and m16_vs_unpad["passed"] and m16_b1["passed"] and m16_a["passed"]),
        "mask_reference_preserves_cls_sep_pad": bool(mask_ref_ok),
        "padded_vs_unpadded_max_abs": m16_vs_unpad["max_abs_error"],
        "padded_b1_local_vs_unpadded_max_abs": m16_b1["max_abs_error"],
        "padded_a_local_vs_unpadded_max_abs": m16_a["max_abs_error"],
        "atol": float(atol),
    }

    # Check 11 (Real BERT FP32 part): SAE_Top32 same-permutation invariance across batch sizes 16 vs 64
    row0 = rows[0]
    ob0 = encode_single_row(tokenizer, row0, assets.base_cfg, device)
    rb0, pi0 = build_mask_reference_batch(ob0, tokenizer)
    d0 = capture_dual_layer_activations(model, ob0, rb0, [layer_b1])
    g0 = compute_upstream_margin_gradient(
        model, layer_b1, d0.h_orig[layer_b1], d0.attention_mask, d0.target_class, cls_only=False
    )
    ps0 = build_player_set(
        "SAE_Top32", layer=layer_b1, h_orig=d0.h_orig[layer_b1], h_ref=d0.h_ref[layer_b1],
        target_positions=pi0[0]["valid_positions"], cls_only=False,
        sae=assets.saes[layer_b1], grad_h=g0, default_top_m=16,
    )
    ext0 = get_bert_extended_attention_mask(model, d0.attention_mask, dtype=d0.h_orig[layer_b1].dtype)
    vfn0 = lambda bh: forward_b1_from_hook(model, bh, ext0, d0.target_class, upstream_layer=layer_b1)
    pm_bs16 = permutation_shapley(ps0, vfn0, num_permutations=2, seed=42, batch_size=16, per_sample_timeout_sec=None)
    pm_bs64 = permutation_shapley(ps0, vfn0, num_permutations=2, seed=42, batch_size=64, per_sample_timeout_sec=None)
    assert pm_bs16.phi is not None and pm_bs64.phi is not None
    m11_real = _close_metrics(pm_bs16.phi, pm_bs64.phi, atol=atol, rtol=rtol)
    results["11_real_bert_batch_size_invariance_fp32"] = {
        **m11_real,
        "max_perm_telescoping_error": max(pm_bs16.max_perm_telescoping_error, pm_bs64.max_perm_telescoping_error),
    }

    # Verify B1 common position intervention pipeline end-to-end on sanity row 0
    subs0 = sample_content_position_subsets(
        pi0[0]["content_positions"], sample_id=row0["sample_id"], seed=1042, max_subsets=8
    )
    true_int0 = compute_true_position_intervention_effects(
        d0.h_orig[layer_b1], d0.h_ref[layer_b1], d0.original_margin, subs0, vfn0, batch_size=16
    )
    eval_int0 = evaluate_common_position_interventions(ps0, pm_bs16.phi, true_int0)
    int_finite = all(
        np.isfinite(s["true_effect"]) and np.isfinite(s["predicted_effect"])
        for s in eval_int0["subsets"]
    )
    results["18_real_bert_intervention_pipeline_sanity"] = {
        "passed": bool(int_finite and len(eval_int0["subsets"]) > 0),
        "num_subsets": len(eval_int0["subsets"]),
        "all_mae": eval_int0["all_metrics"]["mae"],
    }

    return results


def run_systems_and_negative_s0_checks(device: torch.device) -> Dict[str, Dict[str, Any]]:
    """Run in-process systems safety, controllable-clock budget, negative tamper, and GPU deterministic probes.

    Bound directly into `checks.json` during Stage S0 without recursively invoking `unittest`,
    ensuring OOM retry, budget flags, negative endpoint guards, and CUDA deterministic prefix
    scans cannot be bypassed.
    """
    results: Dict[str, Dict[str, Any]] = {}
    gen = torch.Generator(device="cpu").manual_seed(20261214)

    # Check 19: OOM batch-halving retry without double-counting marginal contributions
    h0 = torch.randn((3, 8), generator=gen, dtype=torch.float64)
    h1 = torch.randn((3, 8), generator=gen, dtype=torch.float64)
    W = torch.randn((3, 8), generator=gen, dtype=torch.float64)
    ps = build_player_set("Dense_Full", layer=0, h_orig=h1, h_ref=h0, target_positions=(0, 1, 2))

    def _clean_val(bh: torch.Tensor) -> torch.Tensor:
        z = (bh * W.unsqueeze(0)).sum(dim=-1)
        return torch.tanh(z[:, 0]) + z[:, 1] * z[:, 2]

    clean_res = permutation_shapley(
        ps, _clean_val, num_permutations=4, seed=42, batch_size=16, per_sample_timeout_sec=None
    )
    oom_state = {"count": 0}

    def _oom_val(bh: torch.Tensor) -> torch.Tensor:
        if bh.shape[0] > 4 and oom_state["count"] < 2:
            oom_state["count"] += 1
            raise RuntimeError("CUDA out of memory. Simulated S0 check.")
        return _clean_val(bh)

    oom_res = permutation_shapley(
        ps, _oom_val, num_permutations=4, seed=42, batch_size=16,
        oom_fallback_batch_sizes=(16, 8, 4, 2, 1), per_sample_timeout_sec=None, telescoping_atol=1e-8,
    )
    assert clean_res.phi is not None and oom_res.phi is not None
    oom_diff = float((clean_res.phi - oom_res.phi).abs().max().item())
    results["19_oom_retry_no_double_counting"] = {
        "passed": bool(
            oom_res.oom_status
            and oom_res.oom_retry_count == 2
            and oom_res.effective_batch_size == 4
            and oom_res.is_on_time_complete
            and oom_diff <= 1e-10
        ),
        "max_abs_diff_vs_clean": oom_diff,
        "oom_retry_count": oom_res.oom_retry_count,
    }

    # Check 20: Controllable clock covering 1st perm, middle perm, FINAL perm crossing budget, 0/1 player, & exact unique count
    class _FakeClock:
        def __init__(self, start: float = 0.0) -> None:
            self.t = float(start)

        def __call__(self) -> float:
            return self.t

        def advance(self, dt: float) -> None:
            self.t += float(dt)

    # 20a: Final permutation (4th of M=4) runs from 57s -> 65s (> 60s budget): must be completed_over_budget!
    clk_last = _FakeClock(0.0)

    def _val_last(bh: torch.Tensor) -> torch.Tensor:
        # Endpoints call advances 1s; each single-chunk permutation advances 19s -> 4 perms = 1 + 4*19 = 77s > 60s?
        # Wait: 3 perms = 1 + 3*19 = 58s (< 60s), 4th perm finishes at 77s (> 60s)!
        clk_last.advance(1.0 if bh.shape[0] == 2 else 19.0)
        return _clean_val(bh)

    res_last = permutation_shapley(
        ps, _val_last, num_permutations=4, seed=42, batch_size=64,
        per_sample_timeout_sec=60.0, wall_start_time=0.0, clock_fn=clk_last,
    )

    # 20b: Middle permutation (2nd of M=4) finishes at 62s (> 60s) -> stops before 3rd perm as timeout_partial
    clk_mid = _FakeClock(0.0)

    def _val_mid(bh: torch.Tensor) -> torch.Tensor:
        clk_mid.advance(2.0 if bh.shape[0] == 2 else 30.0)
        return _clean_val(bh)

    res_mid = permutation_shapley(
        ps, _val_mid, num_permutations=4, seed=42, batch_size=64,
        per_sample_timeout_sec=60.0, wall_start_time=0.0, clock_fn=clk_mid,
    )

    # 20c: First permutation crosses budget mid-chunks -> over_budget_zero_perm (0 completed)
    clk_first = _FakeClock(0.0)

    def _val_first(bh: torch.Tensor) -> torch.Tensor:
        clk_first.advance(2.0 if bh.shape[0] == 2 else 35.0)
        return _clean_val(bh)

    res_first = permutation_shapley(
        ps, _val_first, num_permutations=4, seed=42, batch_size=4,
        per_sample_timeout_sec=60.0, wall_start_time=0.0, clock_fn=clk_first,
    )

    # 20d: 0-player and 1-player games exceeding budget during preprocessing
    ps_zero = build_player_set("Dense_Full", layer=0, h_orig=h0, h_ref=h0, target_positions=(0, 1, 2))
    h1_one = h0.clone()
    h1_one[0, 0] += 1.25
    ps_one = build_player_set("Dense_Full", layer=0, h_orig=h1_one, h_ref=h0, target_positions=(0, 1, 2))
    clk_triv = _FakeClock(65.0)
    res_zero_late = permutation_shapley(
        ps_zero, _clean_val, num_permutations=4, per_sample_timeout_sec=60.0, wall_start_time=0.0, clock_fn=clk_triv
    )
    res_one_late = permutation_shapley(
        ps_one, _clean_val, num_permutations=4, per_sample_timeout_sec=60.0, wall_start_time=0.0, clock_fn=clk_triv
    )

    # 20e: 2 players, identical permutation [0, 1] repeated 4 times -> exact_unique == 3 vs upper_bound == 6
    h1_two = h1_one.clone()
    h1_two[0, 1] -= 0.75
    ps_two = build_player_set("Dense_Full", layer=0, h_orig=h1_two, h_ref=h0, target_positions=(0,))
    same_perms = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=torch.long)
    res_uniq = permutation_shapley(
        ps_two, lambda bh: bh.sum(dim=(-1, -2)), num_permutations=4,
        per_sample_timeout_sec=None, permutations_override=same_perms,
    )

    c20_ok = (
        res_last.completed_permutations == 4
        and res_last.completed_permutations_within_budget == 3
        and res_last.is_complete_estimate is True
        and res_last.within_time_budget is False
        and res_last.is_on_time_complete is False
        and res_last.timeout_status is True
        and res_last.completion_status == "completed_over_budget"
        and res_mid.completed_permutations == 2
        and res_mid.is_complete_estimate is False
        and res_mid.within_time_budget is False
        and res_mid.completion_status == "timeout_partial"
        and res_first.completed_permutations == 0
        and res_first.phi is None
        and res_first.completion_status == "over_budget_zero_perm"
        and res_zero_late.completion_status == "completed_over_budget"
        and not res_zero_late.is_on_time_complete
        and res_one_late.completion_status == "completed_over_budget"
        and not res_one_late.is_on_time_complete
        and res_uniq.exact_unique_coalition_count == 3
        and res_uniq.shared_endpoint_coalition_upper_bound == 6
        and res_uniq.evaluated_coalition_count == 6
    )
    results["20_controllable_clock_and_unique_coalition_boundaries"] = {
        "passed": bool(c20_ok),
        "last_perm_status": res_last.completion_status,
        "mid_perm_status": res_mid.completion_status,
        "first_perm_status": res_first.completion_status,
        "two_player_exact_unique": res_uniq.exact_unique_coalition_count,
        "two_player_upper_bound": res_uniq.shared_endpoint_coalition_upper_bound,
    }

    # Check 21: Negative tests — deliberate tampering with reference, scale/full-endpoint, or margin direction MUST fail
    caught_bad_ref = False
    caught_bad_scale = False
    caught_bad_dir = False
    try:
        verify_sample_endpoints_and_conservation(
            v_empty=0.10, v_full=1.50, shapley_sum=1.40, reference_margin=0.25, original_margin=1.50, atol=1e-4
        )
    except EndpointVerificationError:
        caught_bad_ref = True
    try:
        verify_sample_endpoints_and_conservation(
            v_empty=0.10, v_full=1.32, shapley_sum=1.22, reference_margin=0.10, original_margin=1.50, atol=1e-4
        )
    except EndpointVerificationError:
        caught_bad_scale = True
    try:
        verify_sample_endpoints_and_conservation(
            v_empty=-0.10, v_full=-1.50, shapley_sum=-1.40, reference_margin=0.10, original_margin=1.50, atol=1e-4
        )
    except EndpointVerificationError:
        caught_bad_dir = True

    results["21_endpoint_tamper_negative_detection"] = {
        "passed": bool(caught_bad_ref and caught_bad_scale and caught_bad_dir),
        "caught_corrupted_reference": caught_bad_ref,
        "caught_corrupted_scale_or_omitted_player": caught_bad_scale,
        "caught_flipped_margin_direction": caught_bad_dir,
    }

    # Check 22: Strict execution-device deterministic prefix & Dense-scatter probe on Slice-A [B, 1, d] and Slice-B1 [B, T, d]
    det_enabled = bool(torch.are_deterministic_algorithms_enabled())
    warn_only = bool(
        torch.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    cudnn_det = bool(torch.backends.cudnn.deterministic) if hasattr(torch.backends, "cudnn") else True
    cudnn_bench = bool(torch.backends.cudnn.benchmark) if hasattr(torch.backends, "cudnn") else False
    ws_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    cuda_ws_ok = True if device.type != "cuda" else (ws_cfg in (":4096:8", ":16:8"))
    cuda_cudnn_ok = True if device.type != "cuda" else (cudnn_det and not cudnn_bench)
    strict_det_ok = det_enabled and (not warn_only) and cuda_ws_ok and cuda_cudnn_ok

    probe_error: Optional[str] = None
    ma_probe = {"passed": False, "max_abs_error": float("inf")}
    mb_probe = {"passed": False, "max_abs_error": float("inf")}
    scatter_probe = {"passed": False, "max_abs_error": float("inf")}

    if not strict_det_ok:
        probe_error = (
            f"Strict determinism not active on {device}: enabled={det_enabled}, warn_only={warn_only}, "
            f"cublas_workspace_config={ws_cfg!r}, cudnn_deterministic={cudnn_det}, cudnn_benchmark={cudnn_bench}"
        )
    else:
        try:
            x_a_cpu = torch.randn((17, 1, 32), generator=gen, dtype=torch.float64)
            x_b_cpu = torch.randn((17, 6, 32), generator=gen, dtype=torch.float64)
            x_a_dev = x_a_cpu.to(device=device)
            x_b_dev = x_b_cpu.to(device=device)
            pref_a = deterministic_prefix_sum(x_a_dev).cpu()
            pref_b = deterministic_prefix_sum(x_b_dev).cpu()

            seq_a = torch.zeros_like(x_a_cpu)
            seq_b = torch.zeros_like(x_b_cpu)
            acc_a = torch.zeros_like(x_a_cpu[0])
            acc_b = torch.zeros_like(x_b_cpu[0])
            for idx_r in range(17):
                acc_a = acc_a + x_a_cpu[idx_r]
                acc_b = acc_b + x_b_cpu[idx_r]
                seq_a[idx_r] = acc_a
                seq_b[idx_r] = acc_b

            ma_probe = _close_metrics(pref_a, seq_a, atol=1e-11, rtol=1e-11)
            mb_probe = _close_metrics(pref_b, seq_b, atol=1e-11, rtol=1e-11)

            # Also verify Dense_Full (`dense_coord_pure`) scatter + permutation_shapley under strict determinism on device
            h0_sc = torch.randn((4, 8), generator=gen, dtype=torch.float64).to(device=device)
            h1_sc = torch.randn((4, 8), generator=gen, dtype=torch.float64).to(device=device)
            w_sc = torch.randn((4, 8), generator=gen, dtype=torch.float64).to(device=device)
            ps_sc = build_player_set("Dense_Full", layer=0, h_orig=h1_sc, h_ref=h0_sc, target_positions=(0, 1, 2, 3))
            sc_out_1 = permutation_shapley(
                ps_sc,
                lambda bh: (bh * w_sc.unsqueeze(0)).sum(dim=(-1, -2)),
                num_permutations=2,
                seed=7,
                batch_size=5,
                per_sample_timeout_sec=None,
                telescoping_atol=1e-10,
            )
            sc_out_2 = permutation_shapley(
                ps_sc,
                lambda bh: (bh * w_sc.unsqueeze(0)).sum(dim=(-1, -2)),
                num_permutations=2,
                seed=7,
                batch_size=5,
                per_sample_timeout_sec=None,
                telescoping_atol=1e-10,
            )
            assert sc_out_1.phi is not None and sc_out_2.phi is not None
            scatter_probe = _close_metrics(sc_out_1.phi, sc_out_2.phi, atol=1e-12, rtol=1e-12)
        except Exception as exc:
            probe_error = f"{type(exc).__name__}: {exc}"

    results["22_device_deterministic_prefix_probe"] = {
        "passed": bool(strict_det_ok and ma_probe["passed"] and mb_probe["passed"] and scatter_probe["passed"]),
        "device": str(device),
        "deterministic_algorithms_enabled": det_enabled,
        "deterministic_algorithms_warn_only": warn_only,
        "cublas_workspace_config": ws_cfg,
        "cudnn_deterministic": cudnn_det,
        "cudnn_benchmark": cudnn_bench,
        "slice_a_max_abs_error": ma_probe["max_abs_error"],
        "slice_b1_max_abs_error": mb_probe["max_abs_error"],
        "dense_scatter_determinism_max_abs_error": scatter_probe["max_abs_error"],
        "error": probe_error,
    }

    return results


def run_all_s0_checks(assets: LoadedSSPAssets) -> Dict[str, Any]:
    """Execute all 22 mandatory S0 mathematical, real-model, systems, and device-probe checks."""
    tol_cfg = assets.fcfg["s0_tolerances"]
    fp64_atol = float(tol_cfg["synthetic_fp64_atol"])
    fp64_rtol = float(tol_cfg["synthetic_fp64_rtol"])
    fp32_atol = float(tol_cfg["model_fp32_atol"])
    fp32_rtol = float(tol_cfg["model_fp32_rtol"])
    n_rows = int(tol_cfg.get("sanity_check_rows", 3))

    synth_checks = run_synthetic_math_s0_checks(atol=fp64_atol, rtol=fp64_rtol)
    model_checks = run_model_s0_checks(assets, atol=fp32_atol, rtol=fp32_rtol, num_sanity_rows=n_rows)
    sys_checks = run_systems_and_negative_s0_checks(device=assets.device)

    all_checks = {**synth_checks, **model_checks, **sys_checks}
    failed_names = [name for name, res in all_checks.items() if not bool(res.get("passed", False))]
    sys_failed = [name for name, res in sys_checks.items() if not bool(res.get("passed", False))]
    return {
        "s0_passed": len(failed_names) == 0,
        "systems_checks_passed": len(sys_failed) == 0,
        "num_checks_total": len(all_checks),
        "num_checks_passed": len(all_checks) - len(failed_names),
        "failed_checks": failed_names,
        "checks": all_checks,
    }
