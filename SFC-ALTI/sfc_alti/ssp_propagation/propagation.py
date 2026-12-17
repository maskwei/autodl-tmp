"""Core execution orchestrators for A, B1, B2 (SAE-B2, Dense-B2, Identity, Dense->SAE) and explicit edge equivalence."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..ssp_feasibility.profiler import StageTimer, sync_cuda
from ..ssp_feasibility.representations import PlayerSet, reconstruct_hidden_from_coalition
from ..ssp_feasibility.shapley import generate_nested_permutations
from ..topk_sae import TopKSAE
from .config import (
    METHOD_A_DENSE,
    METHOD_A_SAE,
    METHOD_B1_DENSE,
    METHOD_B1_SAE,
    METHOD_B2_DENSE,
    METHOD_B2_DENSE_TO_SAE,
    METHOD_B2_ID_DENSE,
    METHOD_B2_ID_SAE,
    METHOD_B2_SAE,
    METHOD_SPECS,
    validate_method_id,
)
from .intermediate import (
    DenseIntermediateTarget,
    IdentityIntermediateTarget,
    SAEIntermediateTarget,
)
from .local_games import (
    DualActivationCapture,
    ExtendedPlayerBundle,
    StreamingShapleyResult,
    build_ssp2_player_bundle,
    build_top_layer_player_records,
    compute_fixed_class_margin,
    forward_l10_to_l11_cls,
    forward_tail_from_last_hook_cls,
    get_bert_extended_attention_mask,
    run_streaming_permutation_shapley,
)


@dataclass
class MethodRunOutput:
    """Unified single-(sample, method) execution result for A, B1, and B2."""

    method_id: str
    kind: str                              # 'A', 'B1', 'B2', 'B2_Identity'
    upstream_rep: str                      # 'Dense' or 'SAE'
    intermediate_rep: Optional[str]        # None, 'Dense', 'SAE', 'Identity'
    source_layer: int
    intermediate_layer: int
    bundle: ExtendedPlayerBundle
    shapley: StreamingShapleyResult
    player_records: Optional[List[Dict[str, Any]]]  # Populated for A
    endpoint_check: Dict[str, Any]
    timings: Dict[str, float]
    memory: Dict[str, Optional[int]]
    diagnostics: Optional[Dict[str, Any]]
    top_layer_ref: Optional[Dict[str, Any]] = None
    math_valid: bool = True
    math_failure_reasons: Tuple[str, ...] = ()
    cold_completion_status: str = "completed_on_time"
    cached_completion_status: str = "completed_on_time"
    cold_within_budget: bool = True
    cached_within_budget: bool = True
    budget_mode: str = "post_hoc_cold_classification"
    inner_executed: bool = True


def _is_finite_num(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def verify_task_math_validity(
    *,
    kind: str,
    shapley: StreamingShapleyResult,
    endpoint_check: Dict[str, Any],
    expected_margin_diff: float,
    diagnostics: Optional[Dict[str, Any]],
    tol_atol: float = 1e-4,
) -> Tuple[bool, List[str]]:
    """Enforce per-task hard mathematical invariants (R3-03); failure blocks caching and primary metrics.

    Verifies:
      1. Explicit finiteness of all endpoints, margin anchors, Shapley values, and conservation errors.
      2. Reconstructed empty/full hidden & value endpoints (`g(empty) ≈ 0`, `g(full) ≈ sum(R_A) - unassigned`).
      3. Strict top-layer A <-> B2 intermediate player alignment (`alignment_ok`).
      4. Independent three-level conservation:
           - A / B1 / B2_Identity: `sum(phi) ≈ delta_margin`
           - B2 level 2: `sum(phi_B2) + unassigned_signed ≈ sum(R_A)`
           - B2 level 3: `sum(phi_B2) + unassigned_signed ≈ delta_margin` (independent real margin anchor!)
    """
    reasons: List[str] = []
    if not _is_finite_num(expected_margin_diff):
        reasons.append("nonfinite_expected_margin_diff")
    if not _is_finite_num(shapley.v_empty) or not _is_finite_num(shapley.v_full):
        reasons.append("nonfinite_shapley_endpoints")
    if not bool(endpoint_check.get("endpoint_ok")):
        reasons.append(
            f"endpoint_check_failed(h_e={endpoint_check.get('h_empty_max_abs_err')}, "
            f"h_f={endpoint_check.get('h_full_max_abs_err')}, "
            f"v_e={endpoint_check.get('v_empty_abs_err')}, v_f={endpoint_check.get('v_full_abs_err')})"
        )
    for ep_k in ("h_empty_max_abs_err", "h_full_max_abs_err", "v_empty_abs_err", "v_full_abs_err"):
        if ep_k in endpoint_check and not _is_finite_num(endpoint_check.get(ep_k)):
            reasons.append(f"nonfinite_endpoint_metric({ep_k})")

    if int(shapley.nonfinite_value_count) > 0:
        reasons.append(f"nonfinite_shapley_values({shapley.nonfinite_value_count})")
    if shapley.phi is not None and not bool(torch.isfinite(shapley.phi).all().item()):
        reasons.append("nonfinite_phi_entries")

    # Top-layer alignment & intermediate diagnostics checks run regardless of completion
    if kind == "B2" and isinstance(diagnostics, dict):
        align = diagnostics.get("top_layer_alignment")
        if isinstance(align, dict) and not bool(align.get("alignment_ok", True)):
            errs = align.get("alignment_errors") or []
            reasons.append(f"top_layer_alignment_failed({'; '.join(str(e) for e in errs[:5])})")
        sd = diagnostics.get("small_denominator") or {}
        if int(sd.get("nonfinite_count", 0)) > 0:
            reasons.append(f"nonfinite_intermediate_terms({sd.get('nonfinite_count')})")
        if bool(sd.get("zero_delta_dummy_violation", False)):
            reasons.append("zero_delta_dummy_player_violation")
        rp = diagnostics.get("residual_projection")
        if isinstance(rp, dict) and int(rp.get("nonfinite_count", 0)) > 0:
            reasons.append(f"nonfinite_residual_projection({rp.get('nonfinite_count')})")

    if shapley.is_complete_estimate:
        if not _is_finite_num(shapley.conservation_error):
            reasons.append("missing_or_nonfinite_conservation_error")
        elif float(shapley.conservation_error) > float(tol_atol):
            reasons.append(f"conservation_error_exceeded({shapley.conservation_error:.3e} > {tol_atol:.1e})")
        if (
            not _is_finite_num(shapley.max_perm_telescoping_error)
            or float(shapley.max_perm_telescoping_error) < 0.0
            or float(shapley.max_perm_telescoping_error) > float(tol_atol)
        ):
            reasons.append(f"telescoping_error_exceeded({shapley.max_perm_telescoping_error:.3e} > {tol_atol:.1e})")

        if not _is_finite_num(shapley.shapley_sum):
            reasons.append("missing_or_nonfinite_shapley_sum")
        elif kind in ("A", "B1", "B2_Identity"):
            if _is_finite_num(expected_margin_diff):
                margin_gap = abs(float(shapley.shapley_sum) - float(expected_margin_diff))
                if not math.isfinite(margin_gap) or margin_gap > float(tol_atol):
                    reasons.append(f"margin_sum_mismatch({margin_gap:.3e} > {tol_atol:.1e})")
        elif kind == "B2" and isinstance(diagnostics, dict):
            sd = diagnostics.get("small_denominator") or {}
            unassigned_signed = sd.get("unassigned_signed_mass", 0.0)
            top_sum = diagnostics.get("total_top_sum", 0.0)
            exp_prop = diagnostics.get("expected_propagated_sum", None)
            if not (_is_finite_num(unassigned_signed) and _is_finite_num(top_sum)):
                reasons.append("nonfinite_b2_conservation_anchors")
            else:
                u_s = float(unassigned_signed)
                t_s = float(top_sum)
                s_b2 = float(shapley.shapley_sum)
                # Level 1: g(full) == expected_propagated_sum == total_top_sum - unassigned_signed
                if exp_prop is not None and _is_finite_num(exp_prop):
                    prop_anchor_gap = abs((float(exp_prop) + u_s) - t_s)
                    if prop_anchor_gap > float(tol_atol):
                        reasons.append(f"propagated_plus_unassigned_vs_top_mismatch({prop_anchor_gap:.3e} > {tol_atol:.1e})")
                # Level 2: sum(phi_B2) + unassigned_signed ≈ sum(R_A)
                b2_vs_top_gap = abs((s_b2 + u_s) - t_s)
                if not math.isfinite(b2_vs_top_gap) or b2_vs_top_gap > float(tol_atol):
                    reasons.append(f"b2_plus_unassigned_vs_top_mismatch({b2_vs_top_gap:.3e} > {tol_atol:.1e})")
                # Level 3 (independent real margin anchor): sum(phi_B2) + unassigned_signed ≈ delta_margin
                if _is_finite_num(expected_margin_diff):
                    b2_vs_margin_gap = abs((s_b2 + u_s) - float(expected_margin_diff))
                    if not math.isfinite(b2_vs_margin_gap) or b2_vs_margin_gap > float(tol_atol):
                        reasons.append(f"b2_plus_unassigned_vs_margin_mismatch({b2_vs_margin_gap:.3e} > {tol_atol:.1e})")

    return len(reasons) == 0, reasons


def _verify_endpoints(
    bundle: ExtendedPlayerBundle,
    value_fn: Callable[[torch.Tensor], torch.Tensor],
    expected_v_empty: float,
    expected_v_full: float,
    tol_atol: float = 1e-4,
) -> Dict[str, Any]:
    """Verify actual reconstructed empty and full coalition endpoints against reference/original."""
    ps = bundle.player_set
    with torch.inference_mode():
        h_empty_rec = reconstruct_hidden_from_coalition(ps, [])
        h_full_rec = reconstruct_hidden_from_coalition(ps, torch.arange(ps.num_players, device=ps.device))
        pos_t = torch.tensor(list(ps.target_positions), device=ps.device, dtype=torch.long)
        h_empty_err = float((h_empty_rec.index_select(0, pos_t) - ps.h_ref.index_select(0, pos_t)).abs().max().item())
        h_full_err = float((h_full_rec.index_select(0, pos_t) - ps.h_orig.index_select(0, pos_t)).abs().max().item())

        in_empty = h_empty_rec[0:1, :] if ps.cls_only else h_empty_rec
        in_full = h_full_rec[0:1, :] if ps.cls_only else h_full_rec
        ep_vals = value_fn(torch.stack([in_empty, in_full], dim=0)).reshape(-1).to(torch.float64)
        v_e = float(ep_vals[0].cpu().item())
        v_f = float(ep_vals[1].cpu().item())

    ve_err = abs(v_e - float(expected_v_empty)) if math.isfinite(v_e) else float("nan")
    vf_err = abs(v_f - float(expected_v_full)) if math.isfinite(v_f) else float("nan")
    ok = (
        math.isfinite(ve_err)
        and math.isfinite(vf_err)
        and h_empty_err <= tol_atol
        and h_full_err <= tol_atol
        and ve_err <= tol_atol
        and vf_err <= tol_atol
    )
    return {
        "h_empty_max_abs_err": float(h_empty_err),
        "h_full_max_abs_err": float(h_full_err),
        "v_empty_actual": float(v_e) if math.isfinite(v_e) else None,
        "v_full_actual": float(v_f) if math.isfinite(v_f) else None,
        "v_empty_expected": float(expected_v_empty),
        "v_full_expected": float(expected_v_full),
        "v_empty_abs_err": float(ve_err) if math.isfinite(ve_err) else None,
        "v_full_abs_err": float(vf_err) if math.isfinite(vf_err) else None,
        "endpoint_ok": bool(ok),
    }


def run_top_layer_A(
    *,
    method_id: str,
    model,
    capture: DualActivationCapture,
    sae_intermediate: Optional[TopKSAE],
    intermediate_layer: int = 11,
    M_A: int = 64,
    seed_A: int = 1043,
    batch_size: int = 128,
    oom_fallback_batch_sizes: Sequence[int] = (128, 64, 32, 16, 8, 4, 2, 1),
    antithetic: bool = False,
    timeout_sec: Optional[float] = 60.0,
    first_perm_hard_abort_multiplier: float = 3.0,
    zero_delta_approx_threshold: Optional[float] = None,
    reference_forward_time: float = 0.0,
    tol_atol: float = 1e-4,
) -> MethodRunOutput:
    """Execute Slice A (`L11 [CLS] -> Margin`) for `A_Dense_Full` or `A_SAE_Full`."""
    canon = validate_method_id(method_id)
    spec = METHOD_SPECS[canon]
    if spec["kind"] != "A":
        raise ValueError(f"Expected Slice A method, got {canon!r}")
    rep = str(spec["upstream_rep"])
    device = capture.h_orig[intermediate_layer].device

    timer = StageTimer(device)
    timer.begin_total()
    t_pre0 = time.perf_counter()

    h_orig = capture.h_orig[intermediate_layer]
    h_ref = capture.h_ref[intermediate_layer]

    t_p0 = time.perf_counter()
    bundle = build_ssp2_player_bundle(
        representation=rep,
        layer=intermediate_layer,
        cls_only=True,
        h_orig=h_orig,
        h_ref=h_ref,
        target_positions=[0],
        sae=sae_intermediate if rep == "SAE" else None,
        cls_position=0,
        sep_position=None,
        zero_delta_approx_threshold=zero_delta_approx_threshold,
    )
    sync_cuda(device)
    player_construction_time = time.perf_counter() - t_p0

    def _value_fn(h_cls_batch: torch.Tensor) -> torch.Tensor:
        logits = forward_tail_from_last_hook_cls(model, h_cls_batch)
        return compute_fixed_class_margin(logits, capture.target_class)

    elapsed_pre = time.perf_counter() - t_pre0
    shap_res = run_streaming_permutation_shapley(
        player_set=bundle.player_set,
        value_fn=_value_fn,
        num_permutations=M_A,
        seed=seed_A,
        batch_size=batch_size,
        oom_fallback_batch_sizes=oom_fallback_batch_sizes,
        antithetic=antithetic,
        timeout_sec=timeout_sec,
        elapsed_offset_sec=elapsed_pre,
        first_perm_hard_abort_multiplier=first_perm_hard_abort_multiplier,
    )

    rec_time = timer.end_total()
    ep_check = _verify_endpoints(
        bundle,
        _value_fn,
        expected_v_empty=capture.reference_margin,
        expected_v_full=capture.original_margin,
        tol_atol=tol_atol,
    )

    player_records = (
        build_top_layer_player_records(
            bundle=bundle,
            phi_cpu=shap_res.phi,
            marginal_variance_cpu=shap_res.marginal_variance,
            std_error_cpu=shap_res.standard_error,
        )
        if shap_res.phi is not None
        else None
    )

    timings = {
        "reference_forward_time": float(reference_forward_time),
        "player_construction_time": float(player_construction_time),
        "permutation_generation_time": float(shap_res.permutation_generation_time),
        "coalition_construction_time": float(shap_res.coalition_construction_time),
        "local_forward_time": float(shap_res.local_forward_time),
        "intermediate_sae_encoding_time": 0.0,
        "intermediate_sae_decoding_time": 0.0,
        "residual_computation_time": 0.0,
        "scalarization_time": 0.0,
        "aggregation_time": float(shap_res.aggregation_time),
        "diagnostics_time": 0.0,
        "sync_wait_time": float(shap_res.sync_wait_time),
        "A_total_wall_time": float(rec_time.total_wall_clock_time),
        "inner_total_wall_time": 0.0,
        "total_wall_clock_time": float(rec_time.total_wall_clock_time),
    }
    memory = {
        "gpu_baseline_memory_bytes": rec_time.gpu_baseline_memory_bytes,
        "gpu_peak_memory_bytes": rec_time.gpu_peak_memory_bytes,
        "gpu_incremental_peak_bytes": rec_time.gpu_incremental_peak_bytes,
    }

    math_ok, math_reasons = verify_task_math_validity(
        kind="A",
        shapley=shap_res,
        endpoint_check=ep_check,
        expected_margin_diff=capture.delta_margin,
        diagnostics={"support_stats": bundle.support_stats},
        tol_atol=tol_atol,
    )
    eff_status = shap_res.completion_status if (math_ok or not shap_res.is_complete_estimate) else "math_check_failed"

    return MethodRunOutput(
        method_id=canon,
        kind="A",
        upstream_rep=rep,
        intermediate_rep=None,
        source_layer=intermediate_layer,
        intermediate_layer=intermediate_layer,
        bundle=bundle,
        shapley=shap_res,
        player_records=player_records if math_ok else None,
        endpoint_check=ep_check,
        timings=timings,
        memory=memory,
        diagnostics={"support_stats": bundle.support_stats},
        math_valid=math_ok,
        math_failure_reasons=tuple(math_reasons),
        cold_completion_status=eff_status,
        cached_completion_status=eff_status,
        cold_within_budget=shap_res.within_time_budget,
        cached_within_budget=shap_res.within_time_budget,
    )


def run_direct_B1(
    *,
    method_id: str,
    model,
    capture: DualActivationCapture,
    valid_positions: Sequence[int],
    cls_position: int,
    sep_position: Optional[int],
    sae_source: Optional[TopKSAE],
    source_layer: int = 10,
    intermediate_layer: int = 11,
    M_inner: int = 32,
    seed_inner: int = 42,
    batch_size: int = 128,
    oom_fallback_batch_sizes: Sequence[int] = (128, 64, 32, 16, 8, 4, 2, 1),
    antithetic: bool = False,
    timeout_sec: Optional[float] = 60.0,
    first_perm_hard_abort_multiplier: float = 3.0,
    use_cls_query_opt: bool = False,
    zero_delta_approx_threshold: Optional[float] = None,
    reference_forward_time: float = 0.0,
    tol_atol: float = 1e-4,
    precomputed_bundle: Optional[ExtendedPlayerBundle] = None,
    precomputed_bundle_build_time: float = 0.0,
) -> MethodRunOutput:
    """Execute direct internal Shapley game B1 (`L10 -> Margin`) for `B1_Dense_Full` or `B1_SAE_Full`."""
    canon = validate_method_id(method_id)
    spec = METHOD_SPECS[canon]
    if spec["kind"] != "B1":
        raise ValueError(f"Expected Slice B1 method, got {canon!r}")
    rep = str(spec["upstream_rep"])
    device = capture.h_orig[source_layer].device
    dtype = capture.h_orig[source_layer].dtype

    timer = StageTimer(device)
    timer.begin_total()
    t_pre0 = time.perf_counter()

    ext_mask = get_bert_extended_attention_mask(model, capture.attention_mask, dtype=dtype)
    t_p0 = time.perf_counter()
    if precomputed_bundle is not None:
        bundle = precomputed_bundle
        player_construction_time = float(precomputed_bundle_build_time)
    else:
        bundle = build_ssp2_player_bundle(
            representation=rep,
            layer=source_layer,
            cls_only=False,
            h_orig=capture.h_orig[source_layer],
            h_ref=capture.h_ref[source_layer],
            target_positions=valid_positions,
            sae=sae_source if rep == "SAE" else None,
            cls_position=cls_position,
            sep_position=sep_position,
            zero_delta_approx_threshold=zero_delta_approx_threshold,
        )
        sync_cuda(device)
        player_construction_time = time.perf_counter() - t_p0

    def _value_fn(h_l10_batch: torch.Tensor) -> torch.Tensor:
        z_cls = forward_l10_to_l11_cls(
            model=model,
            h_src=h_l10_batch,
            extended_attention_mask=ext_mask,
            source_layer=source_layer,
            intermediate_layer=intermediate_layer,
            use_cls_query_opt=use_cls_query_opt,
        )
        logits = forward_tail_from_last_hook_cls(model, z_cls)
        return compute_fixed_class_margin(logits, capture.target_class)

    elapsed_pre = time.perf_counter() - t_pre0
    shap_res = run_streaming_permutation_shapley(
        player_set=bundle.player_set,
        value_fn=_value_fn,
        num_permutations=M_inner,
        seed=seed_inner,
        batch_size=batch_size,
        oom_fallback_batch_sizes=oom_fallback_batch_sizes,
        antithetic=antithetic,
        timeout_sec=timeout_sec,
        elapsed_offset_sec=elapsed_pre,
        first_perm_hard_abort_multiplier=first_perm_hard_abort_multiplier,
    )

    rec_time = timer.end_total()
    ep_check = _verify_endpoints(
        bundle,
        _value_fn,
        expected_v_empty=capture.reference_margin,
        expected_v_full=capture.original_margin,
        tol_atol=tol_atol,
    )

    standalone_inner_wall = float(rec_time.total_wall_clock_time) + (
        float(precomputed_bundle_build_time) if precomputed_bundle is not None else 0.0
    )
    timings = {
        "reference_forward_time": float(reference_forward_time),
        "player_construction_time": float(player_construction_time),
        "permutation_generation_time": float(shap_res.permutation_generation_time),
        "coalition_construction_time": float(shap_res.coalition_construction_time),
        "local_forward_time": float(shap_res.local_forward_time),
        "intermediate_sae_encoding_time": 0.0,
        "intermediate_sae_decoding_time": 0.0,
        "residual_computation_time": 0.0,
        "scalarization_time": 0.0,
        "aggregation_time": float(shap_res.aggregation_time),
        "diagnostics_time": 0.0,
        "sync_wait_time": float(shap_res.sync_wait_time),
        "A_total_wall_time": 0.0,
        "inner_total_wall_time": standalone_inner_wall,
        "total_wall_clock_time": standalone_inner_wall,
    }
    memory = {
        "gpu_baseline_memory_bytes": rec_time.gpu_baseline_memory_bytes,
        "gpu_peak_memory_bytes": rec_time.gpu_peak_memory_bytes,
        "gpu_incremental_peak_bytes": rec_time.gpu_incremental_peak_bytes,
    }

    math_ok, math_reasons = verify_task_math_validity(
        kind="B1",
        shapley=shap_res,
        endpoint_check=ep_check,
        expected_margin_diff=capture.delta_margin,
        diagnostics={"support_stats": bundle.support_stats},
        tol_atol=tol_atol,
    )
    within_standalone = (timeout_sec is None) or (standalone_inner_wall <= float(timeout_sec))
    if not math_ok and shap_res.is_complete_estimate:
        eff_status = "math_check_failed"
    elif shap_res.oom_status and not shap_res.is_complete_estimate:
        eff_status = "oom_failed"
    elif shap_res.is_complete_estimate and within_standalone:
        eff_status = "completed_on_time"
    elif shap_res.is_complete_estimate and not within_standalone:
        eff_status = "completed_over_budget"
    else:
        eff_status = shap_res.completion_status

    return MethodRunOutput(
        method_id=canon,
        kind="B1",
        upstream_rep=rep,
        intermediate_rep=None,
        source_layer=source_layer,
        intermediate_layer=intermediate_layer,
        bundle=bundle,
        shapley=shap_res,
        player_records=None,
        endpoint_check=ep_check,
        timings=timings,
        memory=memory,
        diagnostics={"support_stats": bundle.support_stats},
        math_valid=math_ok,
        math_failure_reasons=tuple(math_reasons),
        cold_completion_status=eff_status,
        cached_completion_status=eff_status,
        cold_within_budget=within_standalone,
        cached_within_budget=within_standalone,
    )


def run_propagated_B2(
    *,
    method_id: str,
    model,
    capture: DualActivationCapture,
    valid_positions: Sequence[int],
    cls_position: int,
    sep_position: Optional[int],
    sae_source: Optional[TopKSAE],
    sae_intermediate: Optional[TopKSAE],
    top_layer_records: Optional[Sequence[Dict[str, Any]]] = None,
    top_layer_wall_time: float = 0.0,
    top_layer_cache_hit: bool = False,
    top_layer_meta: Optional[Dict[str, Any]] = None,
    source_layer: int = 10,
    intermediate_layer: int = 11,
    M_inner: int = 32,
    seed_inner: int = 42,
    batch_size: int = 128,
    oom_fallback_batch_sizes: Sequence[int] = (128, 64, 32, 16, 8, 4, 2, 1),
    antithetic: bool = False,
    timeout_sec: Optional[float] = 60.0,
    first_perm_hard_abort_multiplier: float = 3.0,
    use_cls_query_opt: bool = False,
    collect_full_diagnostics: bool = True,
    near_zero_threshold: float = 1e-5,
    dummy_player_tol: float = 1e-6,
    zero_delta_approx_threshold: Optional[float] = None,
    error_mode: str = "vector_projection",
    reference_forward_time: float = 0.0,
    tol_atol: float = 1e-4,
    precomputed_bundle: Optional[ExtendedPlayerBundle] = None,
    precomputed_bundle_build_time: float = 0.0,
    budget_mode: str = "post_hoc_cold_classification",  # or "hard_cold_budget"
    clock_fn: Optional[Callable[[], float]] = None,
) -> MethodRunOutput:
    """Execute two-layer scalarized Shapley propagation B2 (`L10 -> L11 -> Output`) or Identity B2."""
    canon = validate_method_id(method_id)
    spec = METHOD_SPECS[canon]
    if spec["kind"] not in ("B2", "B2_Identity"):
        raise ValueError(f"Expected B2 or B2_Identity method, got {canon!r}")
    if budget_mode not in ("post_hoc_cold_classification", "hard_cold_budget"):
        raise ValueError(f"Unsupported budget_mode: {budget_mode!r}")

    up_rep = str(spec["upstream_rep"])
    inter_rep = str(spec["intermediate_rep"])
    device = capture.h_orig[source_layer].device
    dtype = capture.h_orig[source_layer].dtype
    now_fn = clock_fn if clock_fn is not None else time.perf_counter

    timer = StageTimer(device)
    timer.begin_total()
    t_pre0 = now_fn()

    ext_mask = get_bert_extended_attention_mask(model, capture.attention_mask, dtype=dtype)
    t_p0 = time.perf_counter()
    if precomputed_bundle is not None:
        bundle = precomputed_bundle
        player_construction_time = float(precomputed_bundle_build_time)
    else:
        bundle = build_ssp2_player_bundle(
            representation=up_rep,
            layer=source_layer,
            cls_only=False,
            h_orig=capture.h_orig[source_layer],
            h_ref=capture.h_ref[source_layer],
            target_positions=valid_positions,
            sae=sae_source if up_rep == "SAE" else None,
            cls_position=cls_position,
            sep_position=sep_position,
            zero_delta_approx_threshold=zero_delta_approx_threshold,
        )
        sync_cuda(device)
        player_construction_time = time.perf_counter() - t_p0

    # Compute exact intermediate endpoints z(0) = F(h10^0) and z(N) = F(h10)
    with torch.inference_mode():
        z_ep = forward_l10_to_l11_cls(
            model=model,
            h_src=torch.stack([capture.h_ref[source_layer], capture.h_orig[source_layer]], dim=0),
            extended_attention_mask=ext_mask,
            source_layer=source_layer,
            intermediate_layer=intermediate_layer,
            use_cls_query_opt=use_cls_query_opt,
        )
        z_ref_cls = z_ep[0].detach()
        z_orig_cls = z_ep[1].detach()

    # Build intermediate scalarized target g(S) with strict A-B2 player alignment
    expected_de_vec = (
        top_layer_meta.get("delta_e_vector")
        if isinstance(top_layer_meta, dict)
        else None
    )
    if inter_rep == "SAE":
        if sae_intermediate is None:
            raise ValueError(f"{canon} requires intermediate layer SAE")
        if top_layer_records is None:
            raise ValueError(f"{canon} requires top-layer A_SAE_Full player records")
        target = SAEIntermediateTarget(
            sae_11=sae_intermediate,
            z_orig=z_orig_cls,
            z_ref=z_ref_cls,
            top_layer_records=top_layer_records,
            near_zero_threshold=near_zero_threshold,
            dummy_player_tol=dummy_player_tol,
            collect_full_diagnostics=collect_full_diagnostics,
            error_mode=error_mode,
            alignment_tol=tol_atol,
            require_full_metadata=True,
            expected_delta_e=expected_de_vec,
        )
    elif inter_rep == "Dense":
        if top_layer_records is None:
            raise ValueError(f"{canon} requires top-layer A_Dense_Full player records")
        target = DenseIntermediateTarget(
            z_orig=z_orig_cls,
            z_ref=z_ref_cls,
            top_layer_records=top_layer_records,
            near_zero_threshold=near_zero_threshold,
            dummy_player_tol=dummy_player_tol,
            collect_full_diagnostics=collect_full_diagnostics,
            alignment_tol=tol_atol,
            require_full_metadata=True,
        )
    elif inter_rep == "Identity":
        def _tail_margin(z_b: torch.Tensor) -> torch.Tensor:
            logits = forward_tail_from_last_hook_cls(model, z_b)
            return compute_fixed_class_margin(logits, capture.target_class)

        target = IdentityIntermediateTarget(
            tail_margin_fn=_tail_margin,
            z_ref=z_ref_cls,
            z_orig=z_orig_cls,
        )
    else:
        raise ValueError(f"Unsupported intermediate_rep: {inter_rep!r}")

    def _g_value_fn(h_l10_batch: torch.Tensor) -> torch.Tensor:
        z_cls = forward_l10_to_l11_cls(
            model=model,
            h_src=h_l10_batch,
            extended_attention_mask=ext_mask,
            source_layer=source_layer,
            intermediate_layer=intermediate_layer,
            use_cls_query_opt=use_cls_query_opt,
        )
        return target.evaluate_from_z(z_cls)

    elapsed_pre = now_fn() - t_pre0
    t_A = float(top_layer_wall_time)
    remaining_cold_budget: Optional[float] = None
    inner_timeout: Optional[float] = timeout_sec
    inner_executed = True

    if budget_mode == "hard_cold_budget" and timeout_sec is not None:
        remaining_cold_budget = float(timeout_sec) - t_A - (
            float(precomputed_bundle_build_time) if precomputed_bundle is not None else 0.0
        )
        inner_timeout = remaining_cold_budget

    if budget_mode == "hard_cold_budget" and remaining_cold_budget is not None and remaining_cold_budget <= 0.0:
        inner_executed = False
        n_pl = bundle.player_set.num_players
        shap_res = StreamingShapleyResult(
            phi=None,
            marginal_variance=None,
            standard_error=None,
            v_empty=0.0,
            v_full=float(target.expected_propagated_sum),
            num_players=n_pl,
            requested_permutations=int(M_inner),
            completed_permutations=0,
            completed_permutations_within_budget=0,
            aborted_perm_prefix_length=0,
            is_complete_estimate=False,
            within_time_budget=False,
            is_on_time_complete=False,
            completion_status="over_budget_zero_perm",
            timeout_status=True,
            oom_status=False,
            oom_retry_count=0,
            failed_oom_forward_states=0,
            failed_oom_batches=0,
            initial_batch_size=int(batch_size),
            effective_batch_size=int(batch_size),
            theoretical_coalition_space_size=(1 << n_pl) if n_pl <= 60 else None,
            theoretical_coalition_space_log2=float(n_pl),
            coalition_state_count=0,
            shared_endpoint_coalition_upper_bound=0,
            unique_coalition_count=0,
            unique_coalition_is_exact=True,
            physical_forward_states=0,
            actual_forward_batches=0,
            shapley_sum=None,
            conservation_error=None,
            max_perm_telescoping_error=0.0,
            per_permutation_sums=[],
            permutation_prefix_sha256="",
            permutation_generation_time=0.0,
            coalition_construction_time=0.0,
            local_forward_time=0.0,
            gpu_aggregation_time=0.0,
            host_reduction_time=0.0,
            aggregation_time=0.0,
            sync_wait_time=0.0,
            nonfinite_value_count=0,
            antithetic=bool(antithetic),
            antithetic_pairing_rule="consecutive_pairs_even_M" if antithetic else "none",
            se_unit_count=0,
        )
    else:
        shap_res = run_streaming_permutation_shapley(
            player_set=bundle.player_set,
            value_fn=_g_value_fn,
            num_permutations=M_inner,
            seed=seed_inner,
            batch_size=batch_size,
            oom_fallback_batch_sizes=oom_fallback_batch_sizes,
            antithetic=antithetic,
            timeout_sec=inner_timeout,
            elapsed_offset_sec=elapsed_pre,
            first_perm_hard_abort_multiplier=first_perm_hard_abort_multiplier,
            clock_fn=clock_fn,
        )

    rec_time = timer.end_total()
    t_inner_clock = (now_fn() - t_pre0) if clock_fn is not None else float(rec_time.total_wall_clock_time)

    # Check g(empty) == 0 and g(full) == sum_j R_j^11 (propagated mass) without polluting online diagnostics
    prev_diag_flag = getattr(target, "collect_full_diagnostics", False)
    if hasattr(target, "collect_full_diagnostics"):
        target.collect_full_diagnostics = False
    ep_check = _verify_endpoints(
        bundle,
        _g_value_fn,
        expected_v_empty=0.0,
        expected_v_full=float(target.expected_propagated_sum),
        tol_atol=tol_atol,
    )
    if hasattr(target, "collect_full_diagnostics"):
        target.collect_full_diagnostics = prev_diag_flag

    # Populate residual propagated contribution summary if SAE-B2
    diag_dict = target.get_diagnostics()
    diag_dict["support_stats"] = bundle.support_stats
    if shap_res.phi is not None:
        phi_np = shap_res.phi.numpy()
        code_np = bundle.player_set.type_codes.detach().cpu().numpy()
        total_abs = float(np.abs(phi_np).sum())
        err_mask = code_np == 1
        up_err_signed = float(phi_np[err_mask].sum()) if bool(err_mask.any()) else 0.0
        up_err_abs = float(np.abs(phi_np[err_mask]).sum()) if bool(err_mask.any()) else 0.0
        diag_dict["upstream_error_signed_contrib"] = up_err_signed
        diag_dict["upstream_error_abs_share"] = (up_err_abs / total_abs) if total_abs > 0.0 else 0.0
        if diag_dict.get("residual_projection") is not None:
            diag_dict["residual_projection"]["error_propagated_contrib"] = float(target.error_R) if getattr(target, "has_error_propagated", False) else 0.0
            diag_dict["residual_projection"]["error_propagated_abs_share"] = (
                abs(float(target.error_R)) / total_abs
                if (getattr(target, "has_error_propagated", False) and total_abs > 0.0)
                else 0.0
            )

    t_inner_raw = float(t_inner_clock)
    t_inner = t_inner_raw + (float(precomputed_bundle_build_time) if precomputed_bundle is not None else 0.0)
    t_cold = t_A + t_inner
    t_cached = t_inner

    t_sub = target.flush_timings() if hasattr(target, "flush_timings") else target.timings
    timings = {
        "reference_forward_time": float(reference_forward_time),
        "player_construction_time": float(player_construction_time),
        "permutation_generation_time": float(shap_res.permutation_generation_time),
        "coalition_construction_time": float(shap_res.coalition_construction_time),
        "local_forward_time": float(shap_res.local_forward_time),
        "transformer_local_forward_time": max(
            0.0,
            float(shap_res.local_forward_time)
            - float(t_sub["intermediate_sae_encoding_time"])
            - float(t_sub["intermediate_sae_decoding_time"])
            - float(t_sub["residual_computation_time"])
            - float(t_sub["scalarization_time"])
            - float(t_sub["diagnostics_time"]),
        ),
        "intermediate_sae_encoding_time": float(t_sub["intermediate_sae_encoding_time"]),
        "intermediate_sae_decoding_time": float(t_sub["intermediate_sae_decoding_time"]),
        "residual_computation_time": float(t_sub["residual_computation_time"]),
        "scalarization_time": float(t_sub["scalarization_time"]),
        "aggregation_time": float(shap_res.aggregation_time),
        "diagnostics_time": float(t_sub["diagnostics_time"]),
        "sync_wait_time": float(shap_res.sync_wait_time) + float(t_sub.get("sync_wait_time", 0.0)),
        "A_total_wall_time": t_A,
        "inner_total_wall_time": t_inner,
        "B2_total_wall_time_cold": t_cold,
        "B2_total_wall_time_cached": t_cached,
        "total_wall_clock_time": t_cold,
        "top_layer_cache_hit": bool(top_layer_cache_hit),
        "budget_mode": str(budget_mode),
        "remaining_cold_budget_before_inner_sec": remaining_cold_budget,
        "first_perm_hard_abort_multiplier": float(first_perm_hard_abort_multiplier),
        "inner_executed": bool(inner_executed),
    }
    top_peak_mem = (
        top_layer_meta.get("top_gpu_peak_memory_bytes")
        if isinstance(top_layer_meta, dict)
        else None
    )
    inner_peak_mem = rec_time.gpu_peak_memory_bytes
    serial_max_peak = (
        max(int(v) for v in (top_peak_mem, inner_peak_mem) if v is not None)
        if (top_peak_mem is not None or inner_peak_mem is not None)
        else None
    )
    memory = {
        "gpu_baseline_memory_bytes": rec_time.gpu_baseline_memory_bytes,
        "gpu_peak_memory_bytes": inner_peak_mem,
        "gpu_incremental_peak_bytes": rec_time.gpu_incremental_peak_bytes,
        "top_layer_gpu_peak_memory_bytes": top_peak_mem,
        "inner_gpu_peak_memory_bytes": inner_peak_mem,
        "serial_stage_max_peak_memory_bytes": serial_max_peak,
        "memory_accounting_note": "Serial A and B2 peak memories are NEVER summed; serial_stage_max_peak_memory_bytes = max(A_peak, inner_peak).",
    }

    math_ok, math_reasons = verify_task_math_validity(
        kind=str(spec["kind"]),
        shapley=shap_res,
        endpoint_check=ep_check,
        expected_margin_diff=capture.delta_margin,
        diagnostics=diag_dict,
        tol_atol=tol_atol,
    )

    cached_within_budget = (timeout_sec is None) or (t_cached <= float(timeout_sec))
    cold_within_budget = (timeout_sec is None) or (t_cold <= float(timeout_sec))

    def _classify(within_b: bool) -> str:
        if not math_ok and shap_res.is_complete_estimate:
            return "math_check_failed"
        if shap_res.oom_status and not shap_res.is_complete_estimate:
            return "oom_failed"
        if shap_res.is_complete_estimate and within_b:
            return "completed_on_time"
        if shap_res.is_complete_estimate and not within_b:
            return "completed_over_budget"
        return shap_res.completion_status

    cold_status = _classify(cold_within_budget)
    cached_status = _classify(cached_within_budget)

    return MethodRunOutput(
        method_id=canon,
        kind=str(spec["kind"]),
        upstream_rep=up_rep,
        intermediate_rep=inter_rep,
        source_layer=source_layer,
        intermediate_layer=intermediate_layer,
        bundle=bundle,
        shapley=shap_res,
        player_records=None,
        endpoint_check=ep_check,
        timings=timings,
        memory=memory,
        diagnostics=diag_dict,
        top_layer_ref=top_layer_meta,
        math_valid=math_ok,
        math_failure_reasons=tuple(math_reasons),
        cold_completion_status=cold_status,
        cached_completion_status=cached_status,
        cold_within_budget=cold_within_budget,
        cached_within_budget=cached_within_budget,
        budget_mode=str(budget_mode),
        inner_executed=bool(inner_executed),
    )


def compute_explicit_edge_matrix_propagation(
    player_set: Any,
    forward_to_z_fn: Callable[[torch.Tensor], torch.Tensor],
    intermediate_target: SAEIntermediateTarget | DenseIntermediateTarget,
    *,
    mode: str = "mc",  # "exact" or "mc"
    num_permutations: int = 8,
    seed: int = 42,
    antithetic: bool = False,
    batch_size: int = 64,
    max_exact_players: int = 12,
) -> Dict[str, Any]:
    """Verify Section 8.2: explicit edge matrix `R_i^explicit = sum_j Phi_ij * multiplier_j` == `Shapley_i(g)`.

    Supports both `PlayerSet` and `GroupedSmallGame` (exact full-endpoint multi-position small games).
    """
    from .exact import _extract_full_increments_seg64, exact_shapley_scalar, exact_shapley_vector

    n = player_set.num_players
    dtype = player_set.dtype
    base_ref64, base_orig64, inc64 = _extract_full_increments_seg64(player_set)
    base_ref = base_ref64.to(dtype=dtype)
    base_orig = base_orig64.to(dtype=dtype)

    def _vec_fn(h_batch: torch.Tensor) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        z_b = forward_to_z_fn(h_batch)
        return intermediate_target.evaluate_vector_components_from_z(z_b)

    def _scalar_fn(h_batch: torch.Tensor) -> torch.Tensor:
        z_b = forward_to_z_fn(h_batch)
        return intermediate_target.evaluate_from_z(z_b)

    if mode == "exact":
        ex_vec = exact_shapley_vector(
            player_set=player_set,
            vector_value_fn=lambda h_b: _vec_fn(h_b)[0],
            max_players=max_exact_players,
            batch_size=batch_size,
        )
        _, comp_meta = _vec_fn(base_ref.unsqueeze(0))
        mult = np.array([m["multiplier"] for m in comp_meta], dtype=np.float64)
        phi_matrix = ex_vec["phi_matrix"]
        r_explicit = phi_matrix @ mult if mult.size > 0 else np.zeros(n, dtype=np.float64)

        ex_sc = exact_shapley_scalar(
            player_set=player_set,
            value_fn=_scalar_fn,
            max_players=max_exact_players,
            batch_size=batch_size,
        )
        r_scalarized = ex_sc["phi"].numpy()
    elif mode == "mc":
        perms_cpu = generate_nested_permutations(n, num_permutations, seed=seed, antithetic=antithetic)
        if isinstance(player_set, PlayerSet):
            sc_res = run_streaming_permutation_shapley(
                player_set=player_set,
                value_fn=_scalar_fn,
                num_permutations=num_permutations,
                seed=seed,
                batch_size=batch_size,
                antithetic=antithetic,
                timeout_sec=None,
                precomputed_perms=perms_cpu,
            )
            assert sc_res.phi is not None
            r_scalarized = sc_res.phi.numpy()
        else:
            from .exact import _mc_permutation_shapley_small_game

            r_scalarized, _ = _mc_permutation_shapley_small_game(
                player_set,
                _scalar_fn,
                num_permutations=num_permutations,
                seed=seed,
                batch_size=batch_size,
                antithetic=antithetic,
                precomputed_perms=perms_cpu,
            )

        with torch.inference_mode():
            ep_comp, comp_meta = _vec_fn(torch.stack([base_ref, base_orig], dim=0))
            k_nodes = int(ep_comp.shape[1])
            phi_mat = np.zeros((n, k_nodes), dtype=np.float64)
            v_ep_empty = ep_comp[0].detach().cpu().numpy()
            v_ep_full = ep_comp[1].detach().cpu().numpy()

            for p_idx in range(num_permutations):
                perm = perms_cpu[p_idx].tolist()
                states = []
                cur = base_ref64.clone()
                for pid in perm[:-1]:
                    cur = cur + inc64[pid]
                    states.append(cur.to(dtype=dtype).clone())
                if states:
                    comp_chunks = []
                    for s0 in range(0, len(states), batch_size):
                        batch_h = torch.stack(states[s0 : s0 + batch_size], dim=0)
                        c_b, _ = _vec_fn(batch_h)
                        comp_chunks.append(c_b.detach().cpu().numpy())
                    interior = np.concatenate(comp_chunks, axis=0)
                    traj = np.vstack([v_ep_empty[None, :], interior, v_ep_full[None, :]])
                else:
                    traj = np.vstack([v_ep_empty[None, :], v_ep_full[None, :]])
                diffs = traj[1:] - traj[:-1]
                for step_i, pid in enumerate(perm):
                    phi_mat[pid] += diffs[step_i]
            phi_mat /= float(num_permutations)
            mult = np.array([m["multiplier"] for m in comp_meta], dtype=np.float64)
            r_explicit = phi_mat @ mult if mult.size > 0 else np.zeros(n, dtype=np.float64)
            phi_matrix = phi_mat
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'exact' or 'mc')")

    abs_diff = np.abs(r_explicit - r_scalarized)
    max_abs_err = float(abs_diff.max()) if abs_diff.size > 0 else 0.0
    denom = float(np.abs(r_explicit).sum() + np.abs(r_scalarized).sum())
    rel_l1 = float(2.0 * abs_diff.sum() / (denom + 1e-12)) if abs_diff.size > 0 else 0.0

    return {
        "mode": mode,
        "num_players": int(n),
        "num_intermediate_nodes": int(phi_matrix.shape[1]),
        "r_explicit": r_explicit,
        "r_scalarized": r_scalarized,
        "phi_matrix": phi_matrix,
        "max_abs_error": max_abs_err,
        "relative_l1": rel_l1,
    }


__all__ = [
    "MethodRunOutput",
    "compute_explicit_edge_matrix_propagation",
    "run_direct_B1",
    "run_propagated_B2",
    "run_top_layer_A",
]
