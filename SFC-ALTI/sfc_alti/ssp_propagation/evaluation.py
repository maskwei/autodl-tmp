"""Common hidden-position intervention evaluation, B2-vs-B1 alignment metrics, and H1/H4 decision gates (Sections 16 & 18)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..ssp_feasibility.interventions import (
    compute_true_position_intervention_effects,
    evaluate_common_position_interventions,
    sample_content_position_subsets,
)
from ..ssp_feasibility.representations import PlayerSet
from .stability import (
    safe_cosine,
    safe_spearman,
    safe_topk_overlap,
    symmetric_relative_l1,
)


def evaluate_b1_or_b2_interventions(
    player_set: PlayerSet,
    phi_cpu: torch.Tensor,
    true_interventions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate total position contributions (feature + error + remainder) against shared L10 interventions."""
    return evaluate_common_position_interventions(
        player_set=player_set,
        phi_cpu=phi_cpu,
        true_interventions=true_interventions,
    )


def compare_b2_vs_b1_same_space(
    *,
    b1_eval: Dict[str, Any],
    b2_eval: Dict[str, Any],
    b1_phi: np.ndarray,
    b2_phi: np.ndarray,
    b1_representation: str,
    b2_representation: str,
    b1_player_manifest_hash: str,
    b2_player_manifest_hash: str,
    eps: float = 1e-8,
    topk: int = 10,
) -> Dict[str, Any]:
    """Compute Section 16 B2-vs-B1 position and same-space feature comparison metrics.

    Strictly forbids comparing feature vectors across different L10 representations or mismatched player manifests.
    """
    if str(b1_representation) != str(b2_representation):
        raise ValueError(
            f"Refusing feature-level B2-vs-B1 comparison across different representations: "
            f"{b1_representation!r} vs {b2_representation!r}"
        )
    if str(b1_player_manifest_hash) != str(b2_player_manifest_hash):
        raise ValueError(
            f"Refusing feature-level B2-vs-B1 comparison with mismatched L10 player_manifest_hash: "
            f"{b1_player_manifest_hash} != {b2_player_manifest_hash}"
        )

    b1_jmae = b1_eval["joint_metrics"]["mae"]
    b2_jmae = b2_eval["joint_metrics"]["mae"]
    b1_smae = b1_eval["single_metrics"]["mae"]
    b2_smae = b2_eval["single_metrics"]["mae"]

    pos_b1 = np.asarray(b1_eval["per_position_contributions"]["total"], dtype=np.float64)
    pos_b2 = np.asarray(b2_eval["per_position_contributions"]["total"], dtype=np.float64)

    phi1 = np.asarray(b1_phi, dtype=np.float64).reshape(-1)
    phi2 = np.asarray(b2_phi, dtype=np.float64).reshape(-1)
    if phi1.shape != phi2.shape:
        raise ValueError(f"Mismatched phi shapes despite matching manifest hash: {phi1.shape} vs {phi2.shape}")

    return {
        "representation": str(b1_representation),
        "player_manifest_hash": str(b1_player_manifest_hash),
        "B2_minus_B1_joint_mae": (
            float(b2_jmae - b1_jmae) if (b1_jmae is not None and b2_jmae is not None) else None
        ),
        "B2_minus_B1_single_mae": (
            float(b2_smae - b1_smae) if (b1_smae is not None and b2_smae is not None) else None
        ),
        "B2_vs_B1_position_relative_l1": symmetric_relative_l1(pos_b1, pos_b2, eps=eps),
        "B2_vs_B1_position_cosine": safe_cosine(pos_b1, pos_b2),
        "B2_vs_B1_position_spearman": safe_spearman(pos_b1, pos_b2),
        "B2_vs_B1_feature_relative_l1": symmetric_relative_l1(phi1, phi2, eps=eps),
        "B2_vs_B1_feature_topk_overlap": safe_topk_overlap(phi1, phi2, k=topk),
    }


def evaluate_phase2_decision_criteria(
    *,
    mean_abs_true_joint_effect_by_sample: Dict[str, float],
    h1_speedup_summary: Optional[Dict[str, Any]],
    h1_mae_diff_bootstrap: Optional[Dict[str, Any]],
    dense_stability_rel_l1: Optional[float],
    sae_stability_rel_l1: Optional[float],
    dense_completion_rate: Optional[float],
    sae_completion_rate: Optional[float],
    h4_b2_minus_b1_bootstrap: Optional[Dict[str, Any]],
    h4_unassigned_abs_share_median: Optional[float],
    h4_any_nonfinite: bool,
    h4_conservation_and_identity_passed: bool,
    cfg_decision: Dict[str, Any],
    paired_completion_rate: Optional[float] = None,
    h4_paired_completion_rate: Optional[float] = None,
    run_gates_valid: Optional[bool] = None,
    h4_p0_valid: Optional[bool] = None,
    h4_identity_passed: Optional[bool] = None,
    h4_math_valid: Optional[bool] = None,
    cross_device_detected: bool = False,
) -> Dict[str, Any]:
    """Evaluate Section 18 H1 & H4 engineering progression criteria strictly (PASS / INCONCLUSIVE / FAIL)."""
    s_vals = [float(v) for v in mean_abs_true_joint_effect_by_sample.values() if v is not None and math.isfinite(float(v))]
    s_mean = float(np.mean(s_vals)) if s_vals else None
    delta_ratio = float(cfg_decision.get("delta_effect_ratio", 0.05))
    delta = (delta_ratio * s_mean) if s_mean is not None else None

    min_speedup = float(cfg_decision.get("h1_min_speedup", 2.0))
    max_stab_gap = float(cfg_decision.get("h1_max_stability_gap", 0.05))
    max_unassigned = float(cfg_decision.get("h4_max_unassigned_abs_share_median", 0.01))

    if len(s_vals) < 2:
        scope_classification = "DIAGNOSTIC_ONLY"
    elif len(s_vals) <= 16:
        scope_classification = "PILOT"
    else:
        scope_classification = "FULL"

    # --- H1: SAE vs Dense efficiency & quality (symmetric missingness + run validity guard, R4-04) ---
    h1_reasons: List[str] = []
    h1_status = "INCONCLUSIVE"
    completion_advantage_only = False

    dense_incomplete = dense_completion_rate is not None and float(dense_completion_rate) < 1.0
    sae_incomplete = sae_completion_rate is not None and float(sae_completion_rate) < 1.0
    paired_incomplete = paired_completion_rate is not None and float(paired_completion_rate) < 1.0
    h1_gates_blocked = (run_gates_valid is False) or (run_gates_valid is None and h4_p0_valid is False)

    if cross_device_detected:
        h1_reasons.append("Cross-device runs detected; cannot mix speedup or compute H1 across different GPUs/devices.")
        h1_status = "INCONCLUSIVE"
    elif h1_gates_blocked:
        h1_reasons.append(
            "Preflight/P0 gate missing, failed, stale, or unverified (or unresolved attempts present); cannot emit H1 PASS."
        )
        h1_status = "INCONCLUSIVE"
    elif dense_incomplete or sae_incomplete or paired_incomplete:
        if dense_completion_rate is not None and sae_completion_rate is not None:
            completion_advantage_only = bool(float(sae_completion_rate) > float(dense_completion_rate))
        h1_reasons.append(
            f"Selective missingness blocks unconditional H1 PASS "
            f"(dense_completion_rate={dense_completion_rate}, sae_completion_rate={sae_completion_rate}, "
            f"paired_completion_rate={paired_completion_rate}); report completion advantage separately."
        )
        h1_status = "INCONCLUSIVE"
    elif h1_speedup_summary is None or h1_mae_diff_bootstrap is None or delta is None:
        h1_reasons.append("Insufficient paired data for H1 evaluation.")
        h1_status = "INCONCLUSIVE"
    elif int(h1_mae_diff_bootstrap.get("valid_pair_count", 0)) < 2:
        h1_reasons.append("Single-sample diagnostic only (valid_pair_count < 2); cannot emit H1 PASS.")
        h1_status = "INCONCLUSIVE"
    else:
        sp = h1_speedup_summary.get("paired_speedup")
        ci = h1_mae_diff_bootstrap.get("confidence_interval", [None, None])
        ci_low, ci_high = ci[0], ci[1]
        stab_ok = (
            dense_stability_rel_l1 is not None
            and sae_stability_rel_l1 is not None
            and (sae_stability_rel_l1 <= dense_stability_rel_l1 + max_stab_gap)
        )
        speed_ok = sp is not None and sp >= min_speedup
        mae_ok = ci_high is not None and ci_high <= delta

        if sp is not None and sp < min_speedup:
            h1_reasons.append(f"Paired speedup {sp:.3f}x < {min_speedup:.2f}x threshold.")
        if dense_stability_rel_l1 is None or sae_stability_rel_l1 is None:
            h1_reasons.append("Missing cross-seed stability metric for Dense or SAE.")
        elif not stab_ok:
            h1_reasons.append(
                f"SAE stability {sae_stability_rel_l1:.4f} exceeds Dense {dense_stability_rel_l1:.4f} + {max_stab_gap:.2f}."
            )
        if ci_high is None:
            h1_reasons.append("Undefined MAE difference bootstrap confidence interval.")
        elif ci_high > delta:
            h1_reasons.append(f"MAE diff 95% CI upper bound {ci_high:.5f} > delta={delta:.5f}.")

        if speed_ok and stab_ok and mae_ok:
            h1_status = "PASS"
        elif (sp is not None and sp < 1.0) or (ci_low is not None and ci_low > delta):
            h1_status = "FAIL"
        else:
            h1_status = "INCONCLUSIVE"

    # --- H4: B2 vs B1 two-layer propagation fidelity (distinct math/identity/P0/paired gates, R4-03 & R4-04) ---
    h4_reasons: List[str] = []
    strict_gate_mode = (
        (run_gates_valid is not None)
        or (h4_p0_valid is not None)
        or (h4_identity_passed is not None)
        or (h4_math_valid is not None)
        or (h4_paired_completion_rate is not None)
    )
    confirmed_math_fail = bool(
        h4_any_nonfinite
        or (h4_math_valid is False)
        or (h4_identity_passed is False)
        or (not strict_gate_mode and not h4_conservation_and_identity_passed)
    )
    p0_gate_not_verified = (
        (run_gates_valid is False)
        or (h4_p0_valid is False)
        or (strict_gate_mode and h4_p0_valid is not True)
    )

    if confirmed_math_fail:
        h4_status = "FAIL"
        if h4_any_nonfinite:
            h4_reasons.append("Non-finite values (NaN/Inf) detected during B2 propagation.")
        if h4_math_valid is False:
            h4_reasons.append("Per-task mathematical validity/conservation/alignment check failed.")
        if h4_identity_passed is False:
            h4_reasons.append("Identity intermediate layer equivalence check explicitly failed.")
        if not h4_reasons:
            h4_reasons.append("Formal task math/conservation or identity intermediate check failed.")
    elif p0_gate_not_verified:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append("Missing, stale, or unverified preflight/P0 gate evidence; cannot emit H4 PASS.")
    elif strict_gate_mode and h4_identity_passed is not True:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append(
            "Missing required P0 identity_intermediate evidence (both SAE and Dense required); cannot emit H4 PASS."
        )
    elif strict_gate_mode and h4_math_valid is not True:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append("Missing per-task mathematical validity verification; cannot emit H4 PASS.")
    elif h4_paired_completion_rate is None:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append("Missing B2-vs-B1 paired completion rate (or missing SAE-B1 control); cannot emit H4 PASS.")
    elif float(h4_paired_completion_rate) < 1.0:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append(
            f"Incomplete B2-vs-B1 paired coverage (h4_paired_completion_rate={float(h4_paired_completion_rate):.3f} < 1.0); "
            "cannot emit unconditional H4 PASS."
        )
    elif h4_unassigned_abs_share_median is None:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append("Missing unassigned absolute contribution share diagnostic; cannot pass H4.")
    elif h4_unassigned_abs_share_median > max_unassigned:
        h4_status = "FAIL"
        h4_reasons.append(
            f"Unassigned absolute contribution share median {h4_unassigned_abs_share_median:.4f} > {max_unassigned:.4f}."
        )
    elif h4_b2_minus_b1_bootstrap is None or delta is None:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append("Insufficient paired B2-vs-B1 data for H4 evaluation.")
    elif int(h4_b2_minus_b1_bootstrap.get("valid_pair_count", 0)) < 2:
        h4_status = "INCONCLUSIVE"
        h4_reasons.append("Single-sample diagnostic only (valid_pair_count < 2); cannot emit H4 PASS.")
    else:
        ci = h4_b2_minus_b1_bootstrap.get("confidence_interval", [None, None])
        ci_low, ci_high = ci[0], ci[1]
        if ci_high is None:
            h4_status = "INCONCLUSIVE"
            h4_reasons.append("Undefined B2-vs-B1 bootstrap confidence interval.")
        elif ci_high <= delta:
            h4_status = "PASS"
        elif ci_low is not None and ci_low > delta:
            h4_status = "FAIL"
            h4_reasons.append(f"B2-B1 joint MAE CI lower bound {ci_low:.5f} > delta={delta:.5f}.")
        else:
            h4_status = "INCONCLUSIVE"
            h4_reasons.append(f"B2-B1 joint MAE CI [{ci_low:.5f}, {ci_high:.5f}] spans delta={delta:.5f}.")

    return {
        "scope_classification": scope_classification,
        "s_mean_abs_true_joint_effect": s_mean,
        "delta_threshold": delta,
        "n_samples_in_s": len(s_vals),
        "h4_paired_completion_rate": float(h4_paired_completion_rate) if h4_paired_completion_rate is not None else None,
        "H1": {
            "status": h1_status,
            "completion_advantage_only": completion_advantage_only,
            "reasons": h1_reasons,
        },
        "H4": {
            "status": h4_status,
            "reasons": h4_reasons,
        },
        "pilot_scope_note": (
            "PILOT exploratory engineering gate only (<=16 sentences); formal research confirmation "
            "requires larger independent validation."
        ),
    }


__all__ = [
    "compare_b2_vs_b1_same_space",
    "compute_true_position_intervention_effects",
    "evaluate_b1_or_b2_interventions",
    "evaluate_phase2_decision_criteria",
    "sample_content_position_subsets",
]
