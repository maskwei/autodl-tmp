"""Read-only summary reconstruction, CSV/JSONL/Markdown reporting, and multi-run stability + H1/H4 analysis.

R3 fixes:
  - R3-02: Plan-first completion denominators (`task_completion_rate`, `complete_seed_sample_rate`,
    `paired_completion_rate`) with full status breakdown; failed methods are never dropped.
  - R3-04: Strict P1 single-sample diagnostic (`DIAGNOSTIC_OK` / `DIAGNOSTIC_INCOMPLETE` / `DIAGNOSTIC_FAILED`)
    checking ALL planned methods and B1-vs-Identity equivalence; multi-run H1/H4 decisions verify
    actual preflight/P0/identity/math gates rather than `not any_nonfinite`.
  - R3-06: Common-seed paired comparisons, explicit Mode A/B/C separation (never pooling Mode A+B into Mode C),
    cross-run compatibility checks, player_space-keyed manifest checks, and CLI `--seeds`/`--seed-pairs`/
    `--stability-mode`/`--experiment-plan` support.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .config import (
    METHOD_B1_DENSE,
    METHOD_B1_SAE,
    METHOD_B2_DENSE,
    METHOD_B2_ID_DENSE,
    METHOD_B2_ID_SAE,
    METHOD_B2_SAE,
    P1_SMOKE_METHODS,
    SSP2_EXPERIMENT_FAMILY,
    SSP2_SCHEMA_VERSION,
    resolve_player_space_info,
)
from .evaluation import compare_b2_vs_b1_same_space, evaluate_phase2_decision_criteria
from .persistence import (
    SSP2RunStore,
    read_json_strict,
    utc_now_iso,
    write_json_atomic_strict,
    write_jsonl_atomic_strict,
)
from .stability import (
    compute_cross_seed_stability,
    paired_sentence_bootstrap,
    paired_speedup_summary,
)

DEPENDENCY_FAILURE_STATUSES = frozenset(
    {"dependency_failed", "dependency_timeout", "dependency_oom", "dependency_math_failed"}
)
TIMEOUT_STATUSES = frozenset({"completed_over_budget", "timeout_partial", "over_budget_zero_perm"})
REQUIRED_IDENTITY_CHECK_KEYS: Tuple[str, ...] = (
    "identity_intermediate_SAE",
    "identity_intermediate_Dense",
)
# Cross-run required compatibility keys (R4-05).
# Allowed to vary across runs: run_id, seed_A, seed_inner, M_A, M_inner, planned_methods, execution_spec_sha256.
REQUIRED_EXEC_SPEC_COMPAT_KEYS: Tuple[str, ...] = (
    "algorithm_version",
    "code_sha256",
    "test_sha256",
    "model_fingerprint",
    "sae_checkpoint_hashes",
    "tolerances",
)
REQUIRED_EFFECTIVE_PARAM_COMPAT_KEYS: Tuple[str, ...] = (
    "sae_set",
    "sae_hook",
    "source_layer",
    "intermediate_layer",
    "compute_dtype",
    "use_cls_query_opt",
    "reference_strategy",
    "antithetic",
    "near_zero_denominator_threshold",
    "dummy_player_tol",
    "zero_delta_approx_threshold",
    "batch_size",
    "oom_fallback_batch_sizes",
    "timeout_per_method_sample_sec",
    "budget_mode",
    "first_perm_hard_abort_multiplier",
    "collect_full_diagnostics",
    "interventions_config",
)


def _median_or_none(vals: Sequence[Any]) -> Optional[float]:
    fin = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.median(fin)) if fin else None


def _mean_or_none(vals: Sequence[Any]) -> Optional[float]:
    fin = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(fin)) if fin else None


def _p90_or_none(vals: Sequence[Any]) -> Optional[float]:
    fin = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.percentile(fin, 90)) if fin else None


def _finite_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_valid_on_time_task(rec: Dict[str, Any]) -> bool:
    return rec.get("status") == "completed_on_time" and rec.get("math_valid") is True


def _classify_task_bucket(
    rec: Optional[Dict[str, Any]],
    *,
    run_missing: bool = False,
    run_budget_exhausted: bool = False,
) -> str:
    if run_missing:
        return "missing_run"
    if rec is None:
        return "budget_exhausted_unexecuted" if run_budget_exhausted else "pending"
    st = str(rec.get("status", ""))
    math_val = rec.get("math_valid")
    if st == "completed_on_time" and math_val is True:
        return "on_time_valid"
    if st in DEPENDENCY_FAILURE_STATUSES:
        return "dependency_failed"
    if st == "oom_failed":
        return "oom"
    if st in TIMEOUT_STATUSES:
        return "timeout"
    if st == "exception":
        return "exception"
    if st == "math_check_failed" or math_val is False:
        return "math_failed"
    if math_val is not True:
        return "math_unverified"
    return "exception"


def _audit_run_gates(
    run_dir: Path,
    manifest: Dict[str, Any],
    unresolved_attempts: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    preflight_path = run_dir / "preflight.json"
    checks_path = run_dir / "checks.json"
    preflight = read_json_strict(preflight_path) if preflight_path.is_file() else None
    checks = read_json_strict(checks_path) if checks_path.is_file() else None

    preflight_status = preflight.get("status") if isinstance(preflight, dict) else "missing"
    p0_status = checks.get("status") if isinstance(checks, dict) else "missing"
    warnings: List[str] = []

    if preflight_status != "passed":
        warnings.append(f"preflight_status={preflight_status!r} (not passed)")
    if p0_status != "passed":
        warnings.append(f"p0_status={p0_status!r} (not passed)")

    pf_p0_bound = False
    if isinstance(preflight, dict) and isinstance(checks, dict):
        if checks.get("preflight_id") != preflight.get("preflight_id"):
            warnings.append("checks.json preflight_id does not match latest preflight.json (stale P0)")
        else:
            pf_p0_bound = True
        if manifest.get("preflight_id") and manifest.get("preflight_id") != preflight.get("preflight_id"):
            warnings.append("manifest.json preflight_id disagrees with latest preflight.json")
        exec_spec = manifest.get("execution_spec") or {}
        if exec_spec.get("code_sha256") and checks.get("code_sha256") and exec_spec["code_sha256"] != checks["code_sha256"]:
            warnings.append("manifest code_sha256 disagrees with P0 checks.json")
        if exec_spec.get("test_sha256") and checks.get("test_sha256") and exec_spec["test_sha256"] != checks["test_sha256"]:
            warnings.append("manifest test_sha256 disagrees with P0 checks.json")
        if exec_spec.get("model_fingerprint") and checks.get("model_fingerprint") and exec_spec["model_fingerprint"] != checks["model_fingerprint"]:
            warnings.append("manifest model_fingerprint disagrees with P0 checks.json")

    if unresolved_attempts:
        warnings.append(f"{len(unresolved_attempts)} unresolved (unclosed) attempt(s) detected in attempt_history/")

    # Explicit 3-state Identity intermediate check from P0 checks.json (R4-04.2):
    #   True  => BOTH required keys exist and have `passed is True`
    #   False => ANY required key has `passed is False`
    #   None  => ANY required key missing or non-boolean, with no explicit False
    p0_identity_passed: Optional[bool] = None
    missing_id_keys: List[str] = []
    failed_id_keys: List[str] = []
    if isinstance(checks, dict) and isinstance(checks.get("checks"), dict):
        cdict = checks["checks"]
        for k in REQUIRED_IDENTITY_CHECK_KEYS:
            entry = cdict.get(k)
            if not isinstance(entry, dict) or not isinstance(entry.get("passed"), bool):
                missing_id_keys.append(k)
            elif entry["passed"] is False:
                failed_id_keys.append(k)
        if failed_id_keys:
            p0_identity_passed = False
            warnings.append(f"P0 identity_intermediate check explicitly failed: {failed_id_keys}")
        elif missing_id_keys:
            p0_identity_passed = None
            warnings.append(f"Missing required P0 identity_intermediate evidence: {missing_id_keys}")
        else:
            p0_identity_passed = True
    else:
        missing_id_keys = list(REQUIRED_IDENTITY_CHECK_KEYS)
        p0_identity_passed = None
        if isinstance(checks, dict):
            warnings.append(f"Missing required P0 identity_intermediate evidence: {missing_id_keys}")

    gates_ok = (
        preflight_status == "passed"
        and p0_status == "passed"
        and pf_p0_bound
        and p0_identity_passed is True
        and len(warnings) == 0
    )

    return {
        "preflight_status": preflight_status,
        "p0_status": p0_status,
        "preflight_p0_bound": pf_p0_bound,
        "p0_identity_passed": p0_identity_passed,
        "missing_identity_keys": missing_id_keys,
        "failed_identity_keys": failed_id_keys,
        "unresolved_attempt_count": len(unresolved_attempts),
        "gate_warnings": warnings,
        "gates_ok": gates_ok,
        "preflight": preflight,
        "checks": checks,
    }


def build_single_run_snapshot(
    run_dir: Path,
    *,
    cfg_decision: Optional[Dict[str, Any]] = None,
    bootstrap_repetitions: int = 20000,
    bootstrap_seed: int = 42,
) -> Dict[str, Any]:
    """Strictly read-only summary snapshot verifying execution_spec_sha256, gates, and per-task math validity."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist (read-only view will not create it): {run_dir}")

    store = SSP2RunStore(run_dir, read_only=True)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {run_dir}")
    manifest = read_json_strict(manifest_path)
    run_id = str(manifest["run_id"])
    exec_sha = manifest.get("execution_spec_sha256")
    stage = str(manifest.get("stage", "unknown"))

    samples_path = run_dir / "sample_ids.json"
    sample_manifest = read_json_strict(samples_path) if samples_path.is_file() else None
    planned_samples: List[str] = (
        [str(r["sample_id"]) for r in sample_manifest.get("samples", [])]
        if isinstance(sample_manifest, dict)
        else []
    )

    ledger = store.load_and_verify_ledger(
        expected_run_id=run_id,
        expected_execution_spec_sha256=exec_sha,
        allowed_sample_ids=planned_samples if planned_samples else None,
    )
    tasks = ledger["tasks"]
    unresolved = ledger["unresolved_attempts"]
    budget = ledger["budget_accounting"]

    gate_audit = _audit_run_gates(run_dir, manifest, unresolved)
    preflight_status = gate_audit["preflight_status"]
    p0_status = gate_audit["p0_status"]
    gate_warnings = list(gate_audit["gate_warnings"])

    planned_methods = [str(m) for m in (manifest.get("planned_methods") or [])]
    by_method: Dict[str, List[Dict[str, Any]]] = {mid: [] for mid in planned_methods}
    for rec in tasks.values():
        mid = str(rec["method_id"])
        by_method.setdefault(mid, []).append(rec)

    method_aggregates: Dict[str, Dict[str, Any]] = {}
    for mid, recs in sorted(by_method.items()):
        on_time = [r for r in recs if _is_valid_on_time_task(r)]
        cached_on_time = [
            r for r in recs if r.get("cached_completion_status") == "completed_on_time" and r.get("math_valid") is True
        ]
        math_failed = [
            r for r in recs if r.get("math_valid") is False or str(r.get("status", "")) == "math_check_failed"
        ]
        math_unverified = [
            r
            for r in recs
            if r.get("status") in ("completed_on_time", "completed_over_budget") and r.get("math_valid") is not True
            and r.get("math_valid") is not False
        ]
        math_done = [
            r for r in recs if r.get("status") in ("completed_on_time", "completed_over_budget") and r.get("math_valid") is True
        ]
        failed = [r for r in recs if not _is_valid_on_time_task(r)]
        dep_failed = [r for r in recs if str(r.get("status", "")) in DEPENDENCY_FAILURE_STATUSES]

        cold_walls = [r["timing"]["total_wall_clock_time"] for r in on_time if r.get("timing")]
        cached_walls = [
            r["timing"].get("B2_total_wall_time_cached", r["timing"]["inner_total_wall_time"])
            for r in cached_on_time
            if r.get("timing")
        ]
        jmaes = [
            r["intervention_eval"]["joint_metrics"]["mae"]
            for r in on_time
            if isinstance(r.get("intervention_eval"), dict) and r["intervention_eval"]["joint_metrics"]["mae"] is not None
        ]
        smaes = [
            r["intervention_eval"]["single_metrics"]["mae"]
            for r in on_time
            if isinstance(r.get("intervention_eval"), dict) and r["intervention_eval"]["single_metrics"]["mae"] is not None
        ]
        players = [int(r["player_count"]) for r in recs if r.get("player_count") is not None]
        cons_errs = [
            float(r["conservation"]["conservation_error"])
            for r in math_done
            if isinstance(r.get("conservation"), dict) and r["conservation"].get("conservation_error") is not None
        ]
        peak_mbs = [
            float(
                r["memory"].get("serial_stage_max_peak_memory_bytes")
                or r["memory"].get("gpu_peak_memory_bytes")
            )
            / (1024.0**2)
            for r in recs
            if isinstance(r.get("memory"), dict)
            and (
                r["memory"].get("serial_stage_max_peak_memory_bytes") is not None
                or r["memory"].get("gpu_peak_memory_bytes") is not None
            )
        ]
        unassigned_shares = []
        any_nonfinite = False
        for r in recs:
            diag = r.get("diagnostics") or {}
            sd = diag.get("small_denominator") if isinstance(diag, dict) else None
            if isinstance(sd, dict):
                if sd.get("unassigned_abs_share") is not None:
                    unassigned_shares.append(float(sd["unassigned_abs_share"]))
                if int(sd.get("nonfinite_count", 0)) > 0:
                    any_nonfinite = True
            rp = diag.get("residual_projection") if isinstance(diag, dict) else None
            if isinstance(rp, dict) and int(rp.get("nonfinite_count", 0)) > 0:
                any_nonfinite = True
            if int((r.get("conservation") or {}).get("nonfinite_value_count", 0)) > 0:
                any_nonfinite = True

        n_plan = len(planned_samples) if planned_samples else len(recs)
        method_aggregates[mid] = {
            "planned_samples": int(n_plan),
            "attempted_samples": len(recs),
            "unexecuted_samples": max(0, int(n_plan) - len(recs)),
            "on_time_completed_samples": len(on_time),
            "cached_on_time_completed_samples": len(cached_on_time),
            "math_completed_samples": len(math_done),
            "math_failed_samples": len(math_failed),
            "math_unverified_samples": len(math_unverified),
            "dependency_failed_samples": len(dep_failed),
            "failed_samples": len(failed),
            "on_time_completion_rate": float(len(on_time) / n_plan) if n_plan > 0 else 0.0,
            "cached_on_time_completion_rate": float(len(cached_on_time) / n_plan) if n_plan > 0 else 0.0,
            "all_attempted_math_valid": bool(len(recs) > 0 and len(math_failed) == 0 and len(math_unverified) == 0),
            "median_players": _median_or_none(players),
            "min_players": int(min(players)) if players else None,
            "max_players": int(max(players)) if players else None,
            "median_wall_cold_sec": _median_or_none(cold_walls),
            "p90_wall_cold_sec": _p90_or_none(cold_walls),
            "median_wall_cached_sec": _median_or_none(cached_walls),
            "mean_joint_mae": _mean_or_none(jmaes),
            "mean_single_mae": _mean_or_none(smaes),
            "max_conservation_error": float(max(cons_errs)) if cons_errs else None,
            "max_peak_gpu_mb": float(max(peak_mbs)) if peak_mbs else None,
            "median_unassigned_abs_share": _median_or_none(unassigned_shares),
            "any_nonfinite": bool(any_nonfinite),
        }

    def _extract_valid_by_sample(mid: str, *, cached_mode: bool = False) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for r in by_method.get(mid, []):
            ok = (
                (r.get("cached_completion_status") == "completed_on_time" and r.get("math_valid") is True)
                if cached_mode
                else _is_valid_on_time_task(r)
            )
            if ok:
                sid = str(r["sample_id"])
                if sid in out:
                    raise RuntimeError(f"Duplicate valid task for ({mid}, {sid}) in {run_dir}")
                out[sid] = r
        return out

    b1_d = _extract_valid_by_sample(METHOD_B1_DENSE)
    b1_s = _extract_valid_by_sample(METHOD_B1_SAE)
    b2_d = _extract_valid_by_sample(METHOD_B2_DENSE)
    b2_s = _extract_valid_by_sample(METHOD_B2_SAE)
    b2_d_cached = _extract_valid_by_sample(METHOD_B2_DENSE, cached_mode=True)
    b2_s_cached = _extract_valid_by_sample(METHOD_B2_SAE, cached_mode=True)
    id_d = _extract_valid_by_sample(METHOD_B2_ID_DENSE)
    id_s = _extract_valid_by_sample(METHOD_B2_ID_SAE)

    # Verify B1 vs B2_Identity equivalence ONLY when Identity is required (P1),
    # explicitly planned in this run, or actually executed in this run.
    # For default 4-method P2/P3 runs (CORE_B1_B2_METHODS), Identity is NOT planned;
    # those runs rely on the validated P0 Identity evidence rather than marking missing Identity as FAIL.
    identity_verification: Dict[str, Any] = {}
    planned_methods_set = set(planned_methods)
    for rep_label, id_mid, b1_map, id_map in (
        ("Dense", METHOD_B2_ID_DENSE, b1_d, id_d),
        ("SAE", METHOD_B2_ID_SAE, b1_s, id_s),
    ):
        id_planned = id_mid in planned_methods_set
        id_required_here = (stage == "P1") or id_planned or bool(id_map)
        if not id_required_here:
            continue
        if not b1_map and not id_map and not id_planned:
            continue
        target_sids = (
            sorted(set(planned_samples) | set(b1_map.keys()) | set(id_map.keys()))
            if (stage == "P1" or id_planned)
            else sorted(set(b1_map.keys()) | set(id_map.keys()))
        )
        per_s: Dict[str, Any] = {}
        for sid in target_sids:
            r1 = b1_map.get(sid)
            r2 = id_map.get(sid)
            if r1 is None or r2 is None:
                per_s[sid] = {
                    "passed": None,
                    "status": "missing",
                    "reason": "missing_b1_or_identity_task",
                }
                continue
            pm_match = str(r1.get("player_manifest_hash")) == str(r2.get("player_manifest_hash"))
            perm_match = str(r1.get("permutation_prefix_sha256")) == str(r2.get("permutation_prefix_sha256"))
            max_diff = None
            diff_ok = False
            if r1.get("player_contributions_ref") and r2.get("player_contributions_ref"):
                try:
                    p1 = np.asarray(store.load_player_contributions_npz(r1["player_contributions_ref"])["phi"], dtype=np.float64)
                    p2 = np.asarray(store.load_player_contributions_npz(r2["player_contributions_ref"])["phi"], dtype=np.float64)
                    if p1.shape == p2.shape and bool(np.all(np.isfinite(p1))) and bool(np.all(np.isfinite(p2))):
                        max_diff = float(np.max(np.abs(p1 - p2))) if p1.size > 0 else 0.0
                        diff_ok = max_diff <= 1e-4
                except Exception as exc:
                    per_s[sid] = {"passed": False, "status": "failed", "reason": f"npz_load_error:{exc}"}
                    continue
            passed_flag = bool(pm_match and perm_match and diff_ok)
            per_s[sid] = {
                "passed": passed_flag,
                "status": "passed" if passed_flag else "failed",
                "player_manifest_hash_match": pm_match,
                "permutation_prefix_match": perm_match,
                "max_abs_phi_diff": max_diff,
            }
        explicit_failed = any(v.get("passed") is False for v in per_s.values())
        has_missing = any(v.get("passed") is None for v in per_s.values())
        if explicit_failed:
            rep_all_passed: Optional[bool] = False
        elif per_s and (not has_missing) and all(v.get("passed") is True for v in per_s.values()):
            rep_all_passed = True
        else:
            rep_all_passed = None
        identity_verification[rep_label] = {
            "planned": bool(id_planned),
            "all_passed": rep_all_passed,
            "per_sample": per_s,
        }

    paired: Dict[str, Any] = {}
    for label, lhs_map, rhs_map, use_cached in (
        ("B1_SAE_vs_B1_Dense", b1_s, b1_d, False),
        ("B2_SAE_vs_B2_Dense_cold", b2_s, b2_d, False),
        ("B2_SAE_vs_B2_Dense_cached", b2_s_cached, b2_d_cached, True),
        ("B2_SAE_vs_B1_SAE", b2_s, b1_s, False),
        ("B2_Dense_vs_B1_Dense", b2_d, b1_d, False),
    ):
        lhs_wall = {
            sid: (
                r["timing"].get("B2_total_wall_time_cached", r["timing"]["inner_total_wall_time"])
                if use_cached
                else r["timing"]["total_wall_clock_time"]
            )
            for sid, r in lhs_map.items()
            if r.get("timing")
        }
        rhs_wall = {
            sid: (
                r["timing"].get("B2_total_wall_time_cached", r["timing"]["inner_total_wall_time"])
                if use_cached
                else r["timing"]["total_wall_clock_time"]
            )
            for sid, r in rhs_map.items()
            if r.get("timing")
        }
        lhs_mae = {}
        for sid, r in lhs_map.items():
            if isinstance(r.get("intervention_eval"), dict):
                mv = _finite_float_or_none((r["intervention_eval"].get("joint_metrics") or {}).get("mae"))
                if mv is not None:
                    lhs_mae[sid] = mv
        rhs_mae = {}
        for sid, r in rhs_map.items():
            if isinstance(r.get("intervention_eval"), dict):
                mv = _finite_float_or_none((r["intervention_eval"].get("joint_metrics") or {}).get("mae"))
                if mv is not None:
                    rhs_mae[sid] = mv
        paired[label] = {
            "speedup": paired_speedup_summary(lhs_wall, rhs_wall),
            "joint_mae_diff_lhs_minus_rhs": paired_sentence_bootstrap(
                lhs_mae, rhs_mae, repetitions=bootstrap_repetitions, seed=bootstrap_seed, lower_is_better=True
            ),
        }

    b2_vs_b1_alignment: Dict[str, Dict[str, Any]] = {}
    for rep_label, b1_map, b2_map in (("SAE", b1_s, b2_s), ("Dense", b1_d, b2_d)):
        per_samp: Dict[str, Any] = {}
        for sid in sorted(set(b1_map.keys()) & set(b2_map.keys())):
            r1, r2 = b1_map[sid], b2_map[sid]
            p1_rel = r1.get("player_contributions_ref")
            p2_rel = r2.get("player_contributions_ref")
            if p1_rel and p2_rel and isinstance(r1.get("intervention_eval"), dict) and isinstance(r2.get("intervention_eval"), dict):
                try:
                    d1 = store.load_player_contributions_npz(p1_rel)
                    d2 = store.load_player_contributions_npz(p2_rel)
                    per_samp[sid] = compare_b2_vs_b1_same_space(
                        b1_eval=r1["intervention_eval"],
                        b2_eval=r2["intervention_eval"],
                        b1_phi=d1["phi"],
                        b2_phi=d2["phi"],
                        b1_representation=str(r1["representation"]),
                        b2_representation=str(r2["representation"]),
                        b1_player_manifest_hash=str(r1["player_manifest_hash"]),
                        b2_player_manifest_hash=str(r2["player_manifest_hash"]),
                    )
                except Exception as exc:
                    per_samp[sid] = {"error": str(exc)}
        valid_rows = [v for v in per_samp.values() if isinstance(v, dict) and "error" not in v]
        b2_vs_b1_alignment[rep_label] = {
            "valid_samples": len(valid_rows),
            "median_position_relative_l1": _median_or_none([v["B2_vs_B1_position_relative_l1"] for v in valid_rows]),
            "median_position_cosine": _median_or_none([v["B2_vs_B1_position_cosine"] for v in valid_rows]),
            "median_position_spearman": _median_or_none([v["B2_vs_B1_position_spearman"] for v in valid_rows]),
            "median_feature_relative_l1": _median_or_none([v["B2_vs_B1_feature_relative_l1"] for v in valid_rows]),
            "median_feature_topk_overlap": _median_or_none([v["B2_vs_B1_feature_topk_overlap"] for v in valid_rows]),
            "mean_joint_mae_diff": _mean_or_none([v["B2_minus_B1_joint_mae"] for v in valid_rows]),
            "per_sample": per_samp,
        }

    s_by_sample: Dict[str, float] = {}
    for m_map in (b2_s, b1_s, b2_d, b1_d):
        for sid, r in m_map.items():
            if sid not in s_by_sample and isinstance(r.get("intervention_eval"), dict):
                v = r["intervention_eval"]["joint_metrics"].get("mean_abs_true_effect")
                if v is not None:
                    s_by_sample[sid] = float(v)

    b2_s_agg = method_aggregates.get(METHOD_B2_SAE, {})
    b2_d_agg = method_aggregates.get(METHOD_B2_DENSE, {})

    if stage == "P1":
        # R4-02: Strict P1 single-sample diagnostic requiring ALL 8 P1_SMOKE_METHODS (NEVER emits formal H1/H4 PASS!)
        p1_reasons: List[str] = []
        p1_incomplete = False
        p1_failed = False

        required_methods = set(P1_SMOKE_METHODS)
        planned_set = set(planned_methods)
        observed_with_tasks = {m for m, recs in by_method.items() if len(recs) > 0}
        missing_planned = sorted(required_methods - planned_set)
        missing_observed = sorted(required_methods - observed_with_tasks)

        if not gate_audit["gates_ok"]:
            p1_reasons.extend(gate_warnings)
            explicit_gate_fail = (
                preflight_status in ("failed", "error")
                or p0_status in ("failed", "error", "invalidated_by_new_preflight")
                or gate_audit["p0_identity_passed"] is False
                or (
                    isinstance(gate_audit.get("preflight"), dict)
                    and isinstance(gate_audit.get("checks"), dict)
                    and not gate_audit["preflight_p0_bound"]
                )
            )
            if explicit_gate_fail:
                p1_failed = True
            else:
                p1_incomplete = True

        if not planned_samples:
            p1_incomplete = True
            p1_reasons.append("No planned samples found for P1.")
        if missing_planned:
            p1_incomplete = True
            p1_reasons.append(f"P1 plan missing required P1_SMOKE_METHODS: {missing_planned}.")
        if missing_observed:
            p1_incomplete = True
            p1_reasons.append(f"P1 missing observed task records for required methods: {missing_observed}.")

        for mid in sorted(required_methods):
            agg = method_aggregates.get(mid)
            if agg is None or agg["attempted_samples"] < agg["planned_samples"] or agg["planned_samples"] == 0:
                p1_incomplete = True
                p1_reasons.append(
                    f"Method {mid} unexecuted or partially executed "
                    f"({agg['attempted_samples'] if agg else 0}/{len(planned_samples)})."
                )
                continue
            if agg["math_failed_samples"] > 0 or agg["any_nonfinite"]:
                p1_failed = True
                p1_reasons.append(f"Method {mid} failed math validity or produced nonfinite values.")
            elif agg["on_time_completed_samples"] < agg["planned_samples"]:
                p1_incomplete = True
                p1_reasons.append(
                    f"Method {mid} did not complete all planned samples on time "
                    f"({agg['on_time_completed_samples']}/{agg['planned_samples']})."
                )

        # Required diagnostics check on actually completed on-time B2 tasks (missing tasks stay DIAGNOSTIC_INCOMPLETE)
        for b2_mid in (METHOD_B2_SAE, METHOD_B2_DENSE):
            for rec in by_method.get(b2_mid, []):
                if not _is_valid_on_time_task(rec):
                    continue
                diag = rec.get("diagnostics") or {}
                if not isinstance(diag, dict) or diag.get("small_denominator") is None:
                    p1_failed = True
                    p1_reasons.append(f"{b2_mid} completed task missing required small_denominator diagnostics.")
                if b2_mid == METHOD_B2_SAE and (
                    diag.get("residual_projection") is None or diag.get("transient_activations") is None
                ):
                    p1_failed = True
                    p1_reasons.append(
                        "B2_SAE_Full completed task missing required residual_projection or transient_activations diagnostics."
                    )

        # B1 vs Identity-B2 equivalence check for BOTH Dense and SAE (explicit non-equivalence -> FAILED, missing -> INCOMPLETE)
        for rep_label, b1_map, id_map in (("Dense", b1_d, id_d), ("SAE", b1_s, id_s)):
            iv_res = identity_verification.get(rep_label)
            if not iv_res:
                p1_incomplete = True
                p1_reasons.append(f"P1 B1 vs B2_Identity tasks missing for {rep_label}.")
                continue
            per_s = iv_res.get("per_sample") or {}
            for sid in planned_samples:
                entry = per_s.get(sid)
                if entry is None or entry.get("passed") is None or entry.get("reason") == "missing_b1_or_identity_task":
                    p1_incomplete = True
                    p1_reasons.append(f"P1 B1 or B2_Identity missing for {rep_label} sample {sid}.")
                elif entry.get("passed") is not True:
                    p1_failed = True
                    p1_reasons.append(
                        f"P1 B1 vs B2_Identity equivalence explicitly failed for {rep_label} sample {sid}: {entry}."
                    )

        if p1_failed:
            p1_h4_status = "DIAGNOSTIC_FAILED"
        elif p1_incomplete:
            p1_h4_status = "DIAGNOSTIC_INCOMPLETE"
        else:
            p1_h4_status = "DIAGNOSTIC_OK"

        decision = {
            "scope": "P1_single_sample_diagnostic_only",
            "scope_classification": "DIAGNOSTIC_ONLY",
            "required_methods": list(P1_SMOKE_METHODS),
            "missing_planned_methods": missing_planned,
            "missing_observed_methods": missing_observed,
            "H1": {"status": "DIAGNOSTIC_ONLY", "reasons": ["P1 single-sample smoke run does not emit H1 PASS/FAIL."]},
            "H4": {
                "status": p1_h4_status,
                "reasons": p1_reasons,
            },
        }
    else:
        if b2_s_agg.get("math_failed_samples", 0) > 0:
            b2_s_math_ok: Optional[bool] = False
        elif bool(b2_s_agg.get("all_attempted_math_valid", False)) and b2_s_agg.get("on_time_completed_samples", 0) > 0:
            b2_s_math_ok = True
        else:
            b2_s_math_ok = None

        # Strict 3-state identity status (True / False / None):
        # - If Identity was NOT planned/executed in this run (e.g. default 4-method P2/P3), use P0 evidence.
        # - If Identity WAS planned/executed and explicitly failed -> False (H4 FAIL).
        # - If Identity WAS planned and incomplete/missing -> None (H4 INCONCLUSIVE, unless P0 already False).
        p0_id_ok: Optional[bool] = gate_audit["p0_identity_passed"]
        if identity_verification:
            if any(v.get("all_passed") is False for v in identity_verification.values()):
                p0_id_ok = False
            elif any(v.get("all_passed") is None for v in identity_verification.values()):
                if p0_id_ok is not False:
                    p0_id_ok = None

        # Independent B2_SAE vs B1_SAE paired completion rate from original planned_samples:
        # requires BOTH valid tasks AND valid finite joint_metrics.mae on the exact same sample_id.
        planned_sample_set = set(planned_samples)
        if (
            METHOD_B2_SAE in planned_methods
            and METHOD_B1_SAE in planned_methods
            and len(planned_sample_set) > 0
        ):
            h4_task_paired_sids = set(b2_s.keys()) & set(b1_s.keys()) & planned_sample_set
            h4_mae_paired_sids = {
                sid
                for sid in h4_task_paired_sids
                if _finite_float_or_none(
                    ((b2_s[sid].get("intervention_eval") or {}).get("joint_metrics") or {}).get("mae")
                ) is not None
                and _finite_float_or_none(
                    ((b1_s[sid].get("intervention_eval") or {}).get("joint_metrics") or {}).get("mae")
                ) is not None
            }
            h4_task_paired_rate: Optional[float] = float(len(h4_task_paired_sids) / len(planned_sample_set))
            h4_paired_rate: Optional[float] = float(len(h4_mae_paired_sids) / len(planned_sample_set))
        else:
            h4_task_paired_rate = None
            h4_paired_rate = None
        paired["B2_SAE_vs_B1_SAE"]["task_paired_completion_rate"] = h4_task_paired_rate
        paired["B2_SAE_vs_B1_SAE"]["paired_mae_completion_rate"] = h4_paired_rate
        paired["B2_SAE_vs_B1_SAE"]["paired_completion_rate"] = h4_paired_rate

        decision = evaluate_phase2_decision_criteria(
            mean_abs_true_joint_effect_by_sample=s_by_sample,
            h1_speedup_summary=paired["B2_SAE_vs_B2_Dense_cold"]["speedup"],
            h1_mae_diff_bootstrap=paired["B2_SAE_vs_B2_Dense_cold"]["joint_mae_diff_lhs_minus_rhs"],
            dense_stability_rel_l1=None,
            sae_stability_rel_l1=None,
            dense_completion_rate=b2_d_agg.get("on_time_completion_rate"),
            sae_completion_rate=b2_s_agg.get("on_time_completion_rate"),
            h4_paired_completion_rate=h4_paired_rate,
            run_gates_valid=bool(gate_audit["gates_ok"]),
            h4_b2_minus_b1_bootstrap=paired["B2_SAE_vs_B1_SAE"]["joint_mae_diff_lhs_minus_rhs"],
            h4_unassigned_abs_share_median=b2_s_agg.get("median_unassigned_abs_share"),
            h4_any_nonfinite=bool(b2_s_agg.get("any_nonfinite", False)),
            h4_conservation_and_identity_passed=bool(gate_audit["gates_ok"] and (b2_s_math_ok is True) and (p0_id_ok is True)),
            h4_p0_valid=bool(gate_audit["gates_ok"]),
            h4_identity_passed=p0_id_ok,
            h4_math_valid=b2_s_math_ok,
            cfg_decision=cfg_decision or {},
        )

    return {
        "experiment_family": SSP2_EXPERIMENT_FAMILY,
        "schema_version": SSP2_SCHEMA_VERSION,
        "run_id": run_id,
        "stage": stage,
        "snapshot_utc": utc_now_iso(),
        "execution_spec_sha256": exec_sha,
        "preflight_status": preflight_status,
        "p0_status": p0_status,
        "gate_warnings": gate_warnings,
        "budget_accounting": budget,
        "planned_sample_count": len(planned_samples),
        "committed_task_count": len(tasks),
        "method_aggregates": method_aggregates,
        "identity_verification": identity_verification,
        "paired_comparisons": paired,
        "b2_vs_b1_alignment": b2_vs_b1_alignment,
        "decision": decision,
    }


def materialize_run_reports(
    run_dir: Path,
    *,
    cfg_decision: Optional[Dict[str, Any]] = None,
    bootstrap_repetitions: int = 20000,
    bootstrap_seed: int = 42,
) -> Dict[str, Any]:
    """Rebuild and atomically persist derived JSONL, CSV (with full telemetry), `summary.json`, and `decision.md`."""
    store = SSP2RunStore(run_dir, read_only=False)
    snapshot = build_single_run_snapshot(
        run_dir,
        cfg_decision=cfg_decision,
        bootstrap_repetitions=bootstrap_repetitions,
        bootstrap_seed=bootstrap_seed,
    )
    manifest = read_json_strict(run_dir / "manifest.json")
    ledger = store.load_and_verify_ledger(
        expected_run_id=str(manifest["run_id"]),
        expected_execution_spec_sha256=manifest.get("execution_spec_sha256"),
    )
    tasks = ledger["tasks"]
    attempts = ledger["attempts"]

    metrics_rows: List[Dict[str, Any]] = []
    iv_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, Any]] = []

    for tkey in sorted(tasks.keys()):
        r = tasks[tkey]
        metrics_rows.append({k: v for k, v in r.items() if k not in ("intervention_eval", "diagnostics")})
        if isinstance(r.get("intervention_eval"), dict):
            iv_rows.append(r["intervention_eval"])
        if isinstance(r.get("diagnostics"), dict):
            diag_rows.append(
                {
                    "task_key": tkey,
                    "sample_id": r["sample_id"],
                    "method_id": r["method_id"],
                    "attempt_id": r["attempt_id"],
                    "status": r["status"],
                    "math_valid": r.get("math_valid"),
                    "diagnostics": r["diagnostics"],
                }
            )
        t = r.get("timing") or {}
        m = r.get("memory") or {}
        c = r.get("conservation") or {}
        tel = r.get("telemetry") or {}
        peak_bytes = m.get("serial_stage_max_peak_memory_bytes") or m.get("gpu_peak_memory_bytes")
        timing_rows.append(
            {
                "task_key": tkey,
                "sample_id": r["sample_id"],
                "method_id": r["method_id"],
                "representation": r["representation"],
                "player_layer": r.get("player_layer"),
                "player_space": r.get("player_space"),
                "M_A": r["M_A"],
                "seed_A": r["seed_A"],
                "M_inner": r["M_inner"],
                "seed_inner": r["seed_inner"],
                "completed_permutations": r["actual_completed_permutations"],
                "player_count": r["player_count"],
                "status": r["status"],
                "cold_completion_status": r.get("cold_completion_status"),
                "cached_completion_status": r.get("cached_completion_status"),
                "math_valid": r.get("math_valid"),
                "coalition_state_count": tel.get("coalition_state_count"),
                "unique_coalition_count": tel.get("unique_coalition_count"),
                "physical_forward_states": tel.get("physical_forward_states"),
                "actual_forward_batches": tel.get("actual_forward_batches"),
                "cold_total_forward_states": tel.get("cold_total_forward_states"),
                "cold_total_forward_batches": tel.get("cold_total_forward_batches"),
                "cached_inner_forward_states": tel.get("cached_inner_forward_states"),
                "cached_inner_forward_batches": tel.get("cached_inner_forward_batches"),
                "oom_status": tel.get("oom_status"),
                "oom_retry_count": tel.get("oom_retry_count"),
                "failed_oom_forward_states": tel.get("failed_oom_forward_states"),
                "effective_batch_size": tel.get("effective_batch_size"),
                "timeout_status": tel.get("timeout_status"),
                "budget_mode": tel.get("budget_mode"),
                "total_wall_cold_sec": t.get("total_wall_clock_time"),
                "A_total_wall_sec": t.get("A_total_wall_time"),
                "inner_total_wall_sec": t.get("inner_total_wall_time"),
                "B2_cached_wall_sec": t.get("B2_total_wall_time_cached"),
                "local_forward_sec": t.get("local_forward_time"),
                "sae_encode_sec": t.get("intermediate_sae_encoding_time"),
                "sae_decode_sec": t.get("intermediate_sae_decoding_time"),
                "scalarization_sec": t.get("scalarization_time"),
                "diagnostics_sec": t.get("diagnostics_time"),
                "peak_gpu_mb": float(peak_bytes) / (1024.0**2) if peak_bytes is not None else None,
                "conservation_error": c.get("conservation_error"),
            }
        )

    failure_rows = [a for a in attempts if a.get("completion_status") != "completed_on_time"]

    write_jsonl_atomic_strict(run_dir / "metrics.jsonl", metrics_rows)
    write_jsonl_atomic_strict(run_dir / "interventions.jsonl", iv_rows)
    write_jsonl_atomic_strict(run_dir / "propagation_diagnostics.jsonl", diag_rows)
    write_jsonl_atomic_strict(run_dir / "failures.jsonl", failure_rows)

    timing_csv = run_dir / "timing.csv"
    if timing_rows:
        tmp_csv = timing_csv.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys()))
            w.writeheader()
            w.writerows(timing_rows)
        tmp_csv.replace(timing_csv)

    paired_csv = run_dir / "paired_comparisons.csv"
    p_rows = []
    for label, pdata in snapshot["paired_comparisons"].items():
        sp = pdata["speedup"]
        mb = pdata["joint_mae_diff_lhs_minus_rhs"]
        ci = mb.get("confidence_interval", [None, None])
        p_rows.append(
            {
                "comparison": label,
                "valid_speedup_pairs": sp.get("valid_pair_count"),
                "median_speedup": sp.get("paired_speedup"),
                "valid_mae_pairs": mb.get("valid_pair_count"),
                "mean_joint_mae_diff": mb.get("paired_difference"),
                "ci_low": ci[0],
                "ci_high": ci[1],
                "win_count": mb.get("win_count"),
            }
        )
    if p_rows:
        tmp_p = paired_csv.with_suffix(".csv.tmp")
        with tmp_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(p_rows[0].keys()))
            w.writeheader()
            w.writerows(p_rows)
        tmp_p.replace(paired_csv)

    write_json_atomic_strict(run_dir / "summary.json", snapshot)

    dec = snapshot["decision"]
    lines = [
        f"# SSP Phase 2 Summary — `{snapshot['run_id']}` (`{snapshot['stage']}`)",
        "",
        f"- **Preflight**: `{snapshot['preflight_status']}` | **P0 Checks**: `{snapshot['p0_status']}`",
        f"- **Committed Tasks**: `{snapshot['committed_task_count']}` | **Total Budget Used**: `{snapshot['budget_accounting']['total_budget_elapsed_sec']:.2f}s`",
        f"- **H1**: `{dec['H1']['status']}` | **H4**: `{dec['H4']['status']}`",
        "",
        "## Method Aggregates",
        "| Method | Cold On-Time | Cached On-Time | Math Failed | Dep Failed | Median Players | Median Cold Wall (s) | Joint MAE | Max Cons Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, agg in sorted(snapshot["method_aggregates"].items()):
        lines.append(
            f"| {mid} | {agg['on_time_completed_samples']}/{agg['planned_samples']} "
            f"| {agg['cached_on_time_completed_samples']}/{agg['planned_samples']} "
            f"| {agg['math_failed_samples']} | {agg['dependency_failed_samples']} | {agg['median_players']} "
            f"| {agg['median_wall_cold_sec']} | {agg['mean_joint_mae']} | {agg['max_conservation_error']} |"
        )
    (run_dir / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return snapshot


def _select_independent_mode_c_pairs(
    observed_pairs: Sequence[Tuple[int, int]],
    explicit_seed_pairs: Optional[Sequence[Tuple[int, int]]],
) -> List[Tuple[int, int]]:
    """Select genuinely independent (seed_A, seed_inner) pairs for Mode C (R3-06.2).

    Never blindly pools Mode A (shared seed_A) and Mode B (shared seed_inner) into Mode C.
    If `explicit_seed_pairs` is supplied, validates that all `seed_A` and `seed_inner` are distinct
    (1-to-1 independent pairing); otherwise only returns `observed_pairs` when `len(distinct_sA) == len(distinct_sIn) == len(observed_pairs) >= 2`.
    """
    candidates = list(explicit_seed_pairs) if explicit_seed_pairs is not None else list(observed_pairs)
    if len(candidates) < 2:
        return []
    sA_set = {p[0] for p in candidates}
    sIn_set = {p[1] for p in candidates}
    if len(sA_set) == len(candidates) and len(sIn_set) == len(candidates):
        return sorted(candidates)
    return []


def summarize_multi_run_stability(
    run_dirs: Sequence[Path],
    *,
    seeds: Optional[Sequence[int]] = None,
    seed_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    stability_mode: Optional[str] = None,
    experiment_plan: Optional[Dict[str, Any] | Path] = None,
    eps: float = 1e-8,
    topk: int = 10,
    bootstrap_repetitions: int = 20000,
    bootstrap_seed: int = 42,
    cfg_decision: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Read-only cross-run aggregator with plan-first denominators (R3-02), strict H1/H4 gates (R3-04),
    common-seed pairing & Mode A/B/C separation (R3-06), and cross-run compatibility checks."""
    if stability_mode is not None and stability_mode not in ("A", "B", "C", "all"):
        raise ValueError(f"Unsupported stability_mode: {stability_mode!r} (expected 'A', 'B', 'C', 'all', or None)")

    filter_seeds: Optional[Set[int]] = {int(s) for s in seeds} if seeds is not None else None
    filter_seed_pairs: Optional[List[Tuple[int, int]]] = (
        [(int(a), int(b)) for a, b in seed_pairs] if seed_pairs is not None else None
    )
    filter_seed_pair_set: Optional[Set[Tuple[int, int]]] = (
        set(filter_seed_pairs) if filter_seed_pairs is not None else None
    )

    # Load optional explicit cross-run experiment plan
    plan_obj: Optional[Dict[str, Any]] = None
    if experiment_plan is not None:
        plan_obj = read_json_strict(Path(experiment_plan)) if isinstance(experiment_plan, (str, Path)) else dict(experiment_plan)

    # Cross-run compatibility reference anchors (R4-05)
    ref_compat: Dict[str, Any] = {}
    ref_compat_run_id: Optional[str] = None
    ref_samples_meta: Dict[str, Dict[str, Any]] = {}
    ref_iv_hashes: Dict[str, str] = {}
    ref_env_fp: Optional[str] = None
    cross_device_detected = False
    compat_warnings: List[str] = []

    manifest_hash_by_space_sample: Dict[Tuple[str, str], str] = {}
    perm_prefix_by_key: Dict[Tuple[str, str, int, int], str] = {}

    observed_run_ids: Set[str] = set()
    run_gate_audits: Dict[str, Dict[str, Any]] = {}
    run_budget_exhausted: Dict[str, bool] = {}

    # Planned tasks keyed by (method_id, M_A, M_inner) -> set of (sample_id, seed_A, seed_inner)
    planned_grid_by_cfg: Dict[Tuple[str, int, int], Set[Tuple[str, int, int]]] = {}
    planned_run_for_task: Dict[Tuple[str, int, int, str, int, int], str] = {}
    observed_records: Dict[Tuple[str, int, int, str, int, int], Dict[str, Any]] = {}
    observed_valid_data: Dict[Tuple[str, int, int], Dict[str, Dict[Tuple[int, int], Dict[str, Any]]]] = {}
    s_by_sample: Dict[str, float] = {}

    # 1. Populate explicit plan BEFORE inspecting observed runs (R3-02.1)
    plan_coverage_scope = "observed_runs_only_unverified_grid"
    planned_run_ids: Set[str] = set()
    if isinstance(plan_obj, dict) and isinstance(plan_obj.get("planned_tasks"), list):
        plan_coverage_scope = "explicit_plan"
        for pt in plan_obj["planned_tasks"]:
            mid = str(pt["method_id"])
            m_a = int(pt["M_A"])
            m_in = int(pt["M_inner"])
            sid = str(pt["sample_id"])
            s_a = int(pt["seed_A"])
            s_in = int(pt["seed_inner"])
            if filter_seeds is not None and s_in not in filter_seeds:
                continue
            if filter_seed_pair_set is not None and (s_a, s_in) not in filter_seed_pair_set:
                continue
            cfg_key = (mid, m_a, m_in)
            planned_grid_by_cfg.setdefault(cfg_key, set()).add((sid, s_a, s_in))
            if pt.get("run_id"):
                rid = str(pt["run_id"])
                planned_run_ids.add(rid)
                planned_run_for_task[(mid, m_a, m_in, sid, s_a, s_in)] = rid

    # 2. Load and verify every observed run directory (strictly read-only)
    for rd in run_dirs:
        rd_path = Path(rd)
        if not rd_path.is_dir():
            raise FileNotFoundError(f"Run directory not found: {rd_path}")
        store = SSP2RunStore(rd_path, read_only=True)
        manifest = read_json_strict(rd_path / "manifest.json")
        rid = str(manifest["run_id"])
        observed_run_ids.add(rid)
        exec_spec = manifest.get("execution_spec") or {}
        eff_p = exec_spec.get("effective_params") or {}

        # Strict cross-run configuration compatibility checks (R4-05)
        # Missing required config fields are NEVER silently ignored; legal varying vars are (run_id, seed_A, seed_inner, M_A, M_inner).
        if not isinstance(exec_spec, dict) or not isinstance(eff_p, dict):
            raise RuntimeError(
                f"Run {rid!r} ({rd_path}) missing required execution_spec or execution_spec.effective_params "
                "for cross-run compatibility verification."
            )
        compat_fields: Dict[str, Any] = {}
        for k in REQUIRED_EXEC_SPEC_COMPAT_KEYS:
            if k not in exec_spec or exec_spec[k] is None:
                raise RuntimeError(
                    f"Run {rid!r} ({rd_path}) missing required execution_spec compatibility field {k!r}."
                )
            compat_fields[k] = exec_spec[k]
        for k in REQUIRED_EFFECTIVE_PARAM_COMPAT_KEYS:
            if k not in eff_p:
                raise RuntimeError(
                    f"Run {rid!r} ({rd_path}) missing required effective_params compatibility field {k!r}."
                )
            if k != "zero_delta_approx_threshold" and eff_p[k] is None:
                raise RuntimeError(
                    f"Run {rid!r} ({rd_path}) has null required effective_params compatibility field {k!r}."
                )
            compat_fields[f"effective_params.{k}"] = eff_p[k]

        if ref_compat_run_id is None:
            ref_compat_run_id = rid
            ref_compat.update(compat_fields)
        else:
            for k, v in compat_fields.items():
                if ref_compat[k] != v:
                    raise RuntimeError(
                        f"Cross-run compatibility mismatch on {k!r} between run {ref_compat_run_id!r} "
                        f"({ref_compat[k]!r}) and run {rid!r} ({v!r}) in {rd_path}."
                    )

        env_fp = exec_spec.get("environment_fingerprint_sha256")
        if env_fp is not None:
            if ref_env_fp is None:
                ref_env_fp = str(env_fp)
            elif str(env_fp) != ref_env_fp:
                cross_device_detected = True
                compat_warnings.append(f"Run {rid} has different environment_fingerprint_sha256 (cross-device).")

        # Verify sample_ids.json consistency across runs
        samples_path = rd_path / "sample_ids.json"
        run_sample_ids: List[str] = []
        if samples_path.is_file():
            s_man = read_json_strict(samples_path)
            for ds_k in ("dataset", "split"):
                if s_man.get(ds_k) is not None:
                    if ds_k not in ref_compat:
                        ref_compat[ds_k] = s_man[ds_k]
                    elif ref_compat[ds_k] != s_man[ds_k]:
                        raise RuntimeError(f"Cross-run {ds_k} mismatch in {rd_path}: {s_man[ds_k]!r} != {ref_compat[ds_k]!r}")
            for srow in s_man.get("samples", []):
                sid = str(srow["sample_id"])
                run_sample_ids.append(sid)
                sig = {
                    "label": srow.get("label"),
                    "text_sha256": srow.get("text_sha256"),
                    "valid_token_length": srow.get("valid_token_length"),
                }
                if sid in ref_samples_meta and ref_samples_meta[sid] != sig:
                    raise RuntimeError(f"Sample {sid!r} metadata mismatch across runs in {rd_path}")
                ref_samples_meta[sid] = sig

        # Verify shared interventions consistency across runs when present
        if store.shared_interventions_dir.is_dir():
            for iv_p in sorted(store.shared_interventions_dir.glob("*.json")):
                iv_rec = read_json_strict(iv_p)
                sid = str(iv_rec.get("sample_id", ""))
                c_sha = str(iv_rec.get("content_sha256", ""))
                if sid and c_sha:
                    if sid in ref_iv_hashes and ref_iv_hashes[sid] != c_sha:
                        raise RuntimeError(
                            f"Shared true intervention mismatch for sample {sid!r} across runs in {rd_path}"
                        )
                    ref_iv_hashes[sid] = c_sha

        ledger = store.load_and_verify_ledger(
            expected_run_id=rid,
            expected_execution_spec_sha256=manifest.get("execution_spec_sha256"),
        )
        gate_audit = _audit_run_gates(rd_path, manifest, ledger["unresolved_attempts"])
        run_gate_audits[rid] = {k: v for k, v in gate_audit.items() if k not in ("preflight", "checks")}

        summ_path = rd_path / "summary.json"
        if summ_path.is_file():
            try:
                s_old = read_json_strict(summ_path)
                run_budget_exhausted[rid] = bool((s_old.get("session_meta") or {}).get("budget_exhausted", False))
            except Exception:
                run_budget_exhausted[rid] = False
        else:
            run_budget_exhausted[rid] = False

        # Build run-level planned tasks BEFORE filtering failed tasks (R3-02.1)
        run_plan = store.load_experiment_plan()
        if isinstance(run_plan, dict) and isinstance(run_plan.get("planned_tasks"), list):
            for pt in run_plan["planned_tasks"]:
                mid = str(pt["method_id"])
                m_a = int(pt["M_A"])
                m_in = int(pt["M_inner"])
                sid = str(pt["sample_id"])
                s_a = int(pt["seed_A"])
                s_in = int(pt["seed_inner"])
                if filter_seeds is not None and s_in not in filter_seeds:
                    continue
                if filter_seed_pair_set is not None and (s_a, s_in) not in filter_seed_pair_set:
                    continue
                planned_grid_by_cfg.setdefault((mid, m_a, m_in), set()).add((sid, s_a, s_in))
                planned_run_for_task.setdefault((mid, m_a, m_in, sid, s_a, s_in), rid)
        elif manifest.get("planned_methods") and run_sample_ids and eff_p:
            m_a = int(eff_p["M_A"])
            m_in = int(eff_p["M_inner"])
            s_a = int(eff_p["seed_A"])
            s_in = int(eff_p["seed_inner"])
            if (filter_seeds is None or s_in in filter_seeds) and (
                filter_seed_pair_set is None or (s_a, s_in) in filter_seed_pair_set
            ):
                for mid in manifest["planned_methods"]:
                    for sid in run_sample_ids:
                        planned_grid_by_cfg.setdefault((str(mid), m_a, m_in), set()).add((sid, s_a, s_in))
                        planned_run_for_task.setdefault((str(mid), m_a, m_in, sid, s_a, s_in), rid)

        # Ingest ALL committed tasks (both valid and failed!)
        for rec in ledger["tasks"].values():
            mid = str(rec["method_id"])
            m_a = int(rec["M_A"])
            m_in = int(rec["M_inner"])
            s_a = int(rec["seed_A"])
            s_in = int(rec["seed_inner"])
            sid = str(rec["sample_id"])
            if filter_seeds is not None and s_in not in filter_seeds:
                continue
            if filter_seed_pair_set is not None and (s_a, s_in) not in filter_seed_pair_set:
                continue

            cfg_key = (mid, m_a, m_in)
            full_key = (mid, m_a, m_in, sid, s_a, s_in)
            if full_key in observed_records:
                raise RuntimeError(
                    f"Duplicate (method={mid}, M_A={m_a}, M_inner={m_in}, sample={sid}, seed_A={s_a}, seed_inner={s_in}) "
                    f"across run directories (refusing silent overwrite)."
                )
            observed_records[full_key] = rec
            planned_grid_by_cfg.setdefault(cfg_key, set()).add((sid, s_a, s_in))
            planned_run_for_task.setdefault(full_key, rid)

            if not _is_valid_on_time_task(rec):
                continue

            # R3-06.4: Verify player_manifest_hash strictly by true player_space (not colliding A with L10!)
            src_l = int(rec.get("source_layer", 10))
            inter_l = int(rec.get("intermediate_layer", 11))
            pspace = str(
                rec.get("player_space")
                or resolve_player_space_info(mid, src_l, inter_l)["player_space"]
            )
            pm_hash = str(rec.get("player_manifest_hash", ""))
            space_key = (pspace, sid)
            if pm_hash:
                if space_key in manifest_hash_by_space_sample and manifest_hash_by_space_sample[space_key] != pm_hash:
                    raise RuntimeError(
                        f"Player manifest hash mismatch across runs for {space_key}: "
                        f"{manifest_hash_by_space_sample[space_key]} != {pm_hash}"
                    )
                manifest_hash_by_space_sample[space_key] = pm_hash

            # Same-M, same-seed permutation prefix digest check across same player_space
            perm_sha = rec.get("permutation_prefix_sha256")
            if perm_sha:
                is_a = resolve_player_space_info(mid, src_l, inter_l)["game_kind"] == "A"
                p_key = (pspace, sid, m_a if is_a else m_in, s_a if is_a else s_in)
                if p_key in perm_prefix_by_key and perm_prefix_by_key[p_key] != str(perm_sha):
                    raise RuntimeError(
                        f"Permutation prefix digest mismatch for {p_key}: {perm_prefix_by_key[p_key]} != {perm_sha}"
                    )
                perm_prefix_by_key[p_key] = str(perm_sha)

            iv = rec.get("intervention_eval")
            pos_tot = np.asarray(iv["per_position_contributions"]["total"], dtype=np.float64) if isinstance(iv, dict) else None
            jmae = iv["joint_metrics"].get("mae") if isinstance(iv, dict) else None
            if isinstance(iv, dict) and sid not in s_by_sample:
                mv = iv["joint_metrics"].get("mean_abs_true_effect")
                if mv is not None and math.isfinite(float(mv)):
                    s_by_sample[sid] = float(mv)

            phi_vec = None
            p_ref = rec.get("player_contributions_ref")
            if p_ref:
                phi_vec = np.asarray(store.load_player_contributions_npz(p_ref)["phi"], dtype=np.float64)

            diag = rec.get("diagnostics") or {}
            sd = diag.get("small_denominator") if isinstance(diag, dict) else None
            rp = diag.get("residual_projection") if isinstance(diag, dict) else None
            observed_valid_data.setdefault(cfg_key, {}).setdefault(sid, {})[(s_a, s_in)] = {
                "pos_total": pos_tot,
                "pos_content": pos_tot[1:-1] if (pos_tot is not None and pos_tot.size > 2) else None,
                "phi": phi_vec,
                "joint_mae": float(jmae) if jmae is not None else None,
                "wall_cold": float(rec["timing"]["total_wall_clock_time"]) if rec.get("timing") else None,
                "wall_cached": (
                    float(rec["timing"].get("B2_total_wall_time_cached", rec["timing"].get("inner_total_wall_time")))
                    if (rec.get("timing") and (rec["timing"].get("B2_total_wall_time_cached") is not None or rec["timing"].get("inner_total_wall_time") is not None))
                    else None
                ),
                "unassigned_abs_share": (
                    float(sd["unassigned_abs_share"])
                    if (isinstance(sd, dict) and sd.get("unassigned_abs_share") is not None)
                    else None
                ),
                "nonfinite": bool(
                    int((sd or {}).get("nonfinite_count", 0)) > 0
                    or int((rp or {}).get("nonfinite_count", 0)) > 0
                    or int((rec.get("conservation") or {}).get("nonfinite_value_count", 0)) > 0
                ),
            }

    # If user explicitly supplied `--seeds` or `--seed-pairs` without an explicit plan, ensure every requested seed/pair
    # is represented in the planned grid for every observed (cfg_key, sample) so missing seeds penalize completion rate!
    if plan_obj is None and (filter_seeds is not None or filter_seed_pair_set is not None):
        for cfg_key, grid_set in list(planned_grid_by_cfg.items()):
            samples_in_cfg = sorted({sid for (sid, _, _) in grid_set})
            sA_in_cfg = sorted({sA for (_, sA, _) in grid_set})
            if filter_seed_pair_set is not None:
                for sid in samples_in_cfg:
                    for sA, sIn in filter_seed_pair_set:
                        grid_set.add((sid, sA, sIn))
            elif filter_seeds is not None and sA_in_cfg:
                for sid in samples_in_cfg:
                    for sA in sA_in_cfg:
                        for sIn in filter_seeds:
                            grid_set.add((sid, sA, sIn))

    missing_run_ids = sorted(planned_run_ids - observed_run_ids)

    # 3. Aggregate per-(method_id, M_A, M_inner) group — NEVER dropping 100%-failed groups (R3-02.3)
    groups: Dict[str, Any] = {}
    for cfg_key in sorted(planned_grid_by_cfg.keys()):
        mid, m_a, m_in = cfg_key
        label = f"{mid}__MA{m_a}__Mi{m_in}"
        planned_cells = sorted(planned_grid_by_cfg[cfg_key])
        sample_map = observed_valid_data.get(cfg_key, {})

        planned_samples_cfg = sorted({sid for (sid, _, _) in planned_cells})
        planned_seed_pairs_by_sample: Dict[str, Set[Tuple[int, int]]] = {}
        for sid, sA, sIn in planned_cells:
            planned_seed_pairs_by_sample.setdefault(sid, set()).add((sA, sIn))

        counts = {
            "on_time_valid": 0,
            "math_failed": 0,
            "math_unverified": 0,
            "timeout": 0,
            "oom": 0,
            "dependency_failed": 0,
            "exception": 0,
            "budget_exhausted_unexecuted": 0,
            "missing_run": 0,
            "pending": 0,
        }
        attempted_count = 0
        any_nf = False
        unassigned_vals: List[float] = []

        for sid, sA, sIn in planned_cells:
            fk = (mid, m_a, m_in, sid, sA, sIn)
            rec = observed_records.get(fk)
            rid = planned_run_for_task.get(fk)
            r_missing = (rid is not None and rid in missing_run_ids)
            r_budget = bool(run_budget_exhausted.get(rid, False)) if rid is not None else False
            if rec is not None:
                attempted_count += 1
                diag = rec.get("diagnostics") or {}
                sd = diag.get("small_denominator") if isinstance(diag, dict) else None
                rp = diag.get("residual_projection") if isinstance(diag, dict) else None
                if (
                    int((sd or {}).get("nonfinite_count", 0)) > 0
                    or int((rp or {}).get("nonfinite_count", 0)) > 0
                    or int((rec.get("conservation") or {}).get("nonfinite_value_count", 0)) > 0
                ):
                    any_nf = True
            bucket = _classify_task_bucket(rec, run_missing=r_missing, run_budget_exhausted=r_budget)
            counts[bucket] += 1

        complete_seed_samples = 0
        partial_seed_samples = 0
        zero_completed_samples = 0
        for sid in planned_samples_cfg:
            req_sps = planned_seed_pairs_by_sample[sid]
            ok_sps = set(sample_map.get(sid, {}).keys()) & req_sps
            if len(ok_sps) == len(req_sps) and len(req_sps) > 0:
                complete_seed_samples += 1
            elif len(ok_sps) > 0:
                partial_seed_samples += 1
            else:
                zero_completed_samples += 1

        planned_task_count = len(planned_cells)
        planned_sample_count = len(planned_samples_cfg)
        task_completion_rate = float(counts["on_time_valid"] / planned_task_count) if planned_task_count > 0 else 0.0
        complete_seed_sample_rate = (
            float(complete_seed_samples / planned_sample_count) if planned_sample_count > 0 else 0.0
        )

        # Collect distinct observed valid seed_A and seed_inner values
        all_seed_pairs = sorted({sp for sm in sample_map.values() for sp in sm.keys()})
        distinct_sA = sorted({sp[0] for sp in all_seed_pairs})
        distinct_sIn = sorted({sp[1] for sp in all_seed_pairs})

        # Mode A: fixed seed_A, varying seed_inner
        mode_A_inner: Dict[str, Any] = {}
        if stability_mode in (None, "all", "A"):
            for sA in distinct_sA:
                pos_m: Dict[str, Dict[int, np.ndarray]] = {}
                cnt_m: Dict[str, Dict[int, np.ndarray]] = {}
                feat_m: Dict[str, Dict[int, np.ndarray]] = {}
                s_in_for_sA = sorted({sp[1] for sm in sample_map.values() for sp in sm.keys() if sp[0] == sA})
                for sid, sm in sample_map.items():
                    for (a_s, i_s), d in sm.items():
                        if a_s != sA:
                            continue
                        if d["pos_total"] is not None:
                            pos_m.setdefault(sid, {})[i_s] = d["pos_total"]
                        if d["pos_content"] is not None:
                            cnt_m.setdefault(sid, {})[i_s] = d["pos_content"]
                        if d["phi"] is not None:
                            feat_m.setdefault(sid, {})[i_s] = d["phi"]
                if len(s_in_for_sA) >= 2:
                    mode_A_inner[f"seed_A_{sA}"] = {
                        "fixed_seed_A": sA,
                        "varying_seed_inner": s_in_for_sA,
                        "all_valid_positions": compute_cross_seed_stability(pos_m, seeds=s_in_for_sA, eps=eps, topk=topk),
                        "content_positions": compute_cross_seed_stability(cnt_m, seeds=s_in_for_sA, eps=eps, topk=topk),
                        "feature_space": compute_cross_seed_stability(feat_m, seeds=s_in_for_sA, eps=eps, topk=topk),
                    }

        # Mode B: fixed seed_inner, varying seed_A
        mode_B_top: Dict[str, Any] = {}
        if stability_mode in (None, "all", "B"):
            for sIn in distinct_sIn:
                pos_m, cnt_m, feat_m = {}, {}, {}
                s_a_for_sIn = sorted({sp[0] for sm in sample_map.values() for sp in sm.keys() if sp[1] == sIn})
                for sid, sm in sample_map.items():
                    for (a_s, i_s), d in sm.items():
                        if i_s != sIn:
                            continue
                        if d["pos_total"] is not None:
                            pos_m.setdefault(sid, {})[a_s] = d["pos_total"]
                        if d["pos_content"] is not None:
                            cnt_m.setdefault(sid, {})[a_s] = d["pos_content"]
                        if d["phi"] is not None:
                            feat_m.setdefault(sid, {})[a_s] = d["phi"]
                if len(s_a_for_sIn) >= 2:
                    mode_B_top[f"seed_inner_{sIn}"] = {
                        "fixed_seed_inner": sIn,
                        "varying_seed_A": s_a_for_sIn,
                        "all_valid_positions": compute_cross_seed_stability(pos_m, seeds=s_a_for_sIn, eps=eps, topk=topk),
                        "content_positions": compute_cross_seed_stability(cnt_m, seeds=s_a_for_sIn, eps=eps, topk=topk),
                        "feature_space": compute_cross_seed_stability(feat_m, seeds=s_a_for_sIn, eps=eps, topk=topk),
                    }

        # Mode C: strictly independent (seed_A, seed_inner) pairs ONLY (never pools Mode A + Mode B!)
        mode_C_indep: Optional[Dict[str, Any]] = None
        if stability_mode in (None, "all", "C"):
            indep_pairs = _select_independent_mode_c_pairs(all_seed_pairs, filter_seed_pairs)
            if len(indep_pairs) >= 2:
                pair_to_idx = {sp: idx for idx, sp in enumerate(indep_pairs)}
                pos_c: Dict[str, Dict[int, np.ndarray]] = {}
                cnt_c: Dict[str, Dict[int, np.ndarray]] = {}
                feat_c: Dict[str, Dict[int, np.ndarray]] = {}
                for sid, sm in sample_map.items():
                    for sp in indep_pairs:
                        if sp not in sm:
                            continue
                        d = sm[sp]
                        if d["pos_total"] is not None:
                            pos_c.setdefault(sid, {})[pair_to_idx[sp]] = d["pos_total"]
                        if d["pos_content"] is not None:
                            cnt_c.setdefault(sid, {})[pair_to_idx[sp]] = d["pos_content"]
                        if d["phi"] is not None:
                            feat_c.setdefault(sid, {})[pair_to_idx[sp]] = d["phi"]
                mode_C_indep = {
                    "seed_pairs": [list(sp) for sp in indep_pairs],
                    "all_valid_positions": compute_cross_seed_stability(pos_c, seeds=list(range(len(indep_pairs))), eps=eps, topk=topk),
                    "content_positions": compute_cross_seed_stability(cnt_c, seeds=list(range(len(indep_pairs))), eps=eps, topk=topk),
                    "feature_space": compute_cross_seed_stability(feat_c, seeds=list(range(len(indep_pairs))), eps=eps, topk=topk),
                }

        sent_mae = {
            sid: float(np.mean([d["joint_mae"] for d in sm.values() if d["joint_mae"] is not None]))
            for sid, sm in sample_map.items()
            if any(d["joint_mae"] is not None for d in sm.values())
        }
        sent_wall = {
            sid: float(np.mean([d["wall_cold"] for d in sm.values() if d["wall_cold"] is not None]))
            for sid, sm in sample_map.items()
            if any(d["wall_cold"] is not None for d in sm.values())
        }
        for sm in sample_map.values():
            for d in sm.values():
                if d["unassigned_abs_share"] is not None:
                    unassigned_vals.append(d["unassigned_abs_share"])
                if d["nonfinite"]:
                    any_nf = True

        # Primary position stability selection respecting requested stability_mode
        if stability_mode == "C":
            primary_pos_stab = mode_C_indep["all_valid_positions"]["median_relative_l1"] if mode_C_indep else None
        elif stability_mode == "B":
            primary_pos_stab = (
                next(iter(mode_B_top.values()))["all_valid_positions"]["median_relative_l1"] if mode_B_top else None
            )
        elif stability_mode == "A":
            primary_pos_stab = (
                next(iter(mode_A_inner.values()))["all_valid_positions"]["median_relative_l1"] if mode_A_inner else None
            )
        else:
            primary_pos_stab = (
                mode_C_indep["all_valid_positions"]["median_relative_l1"]
                if mode_C_indep is not None
                else (
                    next(iter(mode_A_inner.values()))["all_valid_positions"]["median_relative_l1"]
                    if mode_A_inner
                    else (
                        next(iter(mode_B_top.values()))["all_valid_positions"]["median_relative_l1"]
                        if mode_B_top
                        else None
                    )
                )
            )

        groups[label] = {
            "method_id": mid,
            "M_A": m_a,
            "M_inner": m_in,
            "distinct_seed_A": distinct_sA,
            "distinct_seed_inner": distinct_sIn,
            "mode_A_fixed_top_varying_inner": mode_A_inner,
            "mode_B_fixed_inner_varying_top": mode_B_top,
            "mode_C_independent_seed_pairs": mode_C_indep,
            "mode_C_all_seed_pairs": mode_C_indep,  # backward-compatible alias (strictly independent pairs only!)
            "primary_position_stability_rel_l1": primary_pos_stab,
            "sentence_seed_averaged_joint_mae": sent_mae,
            "sentence_seed_averaged_wall_sec": sent_wall,
            "mean_joint_mae_across_sentences": _mean_or_none(list(sent_mae.values())),
            "median_wall_sec_across_sentences": _median_or_none(list(sent_wall.values())),
            "median_unassigned_abs_share": _median_or_none(unassigned_vals),
            "any_nonfinite": bool(any_nf),
            # Plan-first completion rates & full status breakdown (R3-02.2)
            "task_completion_rate": task_completion_rate,
            "complete_seed_sample_rate": complete_seed_sample_rate,
            "completion_rate": task_completion_rate,  # primary rate is task_completion_rate, never inflated sample union!
            "planned_task_count": int(planned_task_count),
            "attempted_task_count": int(attempted_count),
            "on_time_valid_task_count": int(counts["on_time_valid"]),
            "math_failed_task_count": int(counts["math_failed"]),
            "math_unverified_task_count": int(counts["math_unverified"]),
            "timeout_task_count": int(counts["timeout"]),
            "oom_task_count": int(counts["oom"]),
            "dependency_failed_task_count": int(counts["dependency_failed"]),
            "exception_task_count": int(counts["exception"]),
            "budget_exhausted_unexecuted_count": int(counts["budget_exhausted_unexecuted"]),
            "missing_run_task_count": int(counts["missing_run"]),
            "pending_task_count": int(counts["pending"]),
            "planned_sample_count": int(planned_sample_count),
            "complete_seed_sample_count": int(complete_seed_samples),
            "partial_seed_sample_count": int(partial_seed_samples),
            "zero_completed_sample_count": int(zero_completed_samples),
        }

    # Global run gate status for H1 & H4 (strict 3-state identity, R4-04)
    all_runs_gates_ok = bool(run_gate_audits) and all(g["gates_ok"] is True for g in run_gate_audits.values())
    id_vals = [g["p0_identity_passed"] for g in run_gate_audits.values()]
    if any(v is False for v in id_vals):
        all_runs_identity_passed: Optional[bool] = False
    elif bool(id_vals) and all(v is True for v in id_vals):
        all_runs_identity_passed = True
    else:
        all_runs_identity_passed = None

    # Helper for strict common-seed paired comparison between two groups (R3-06.1 & R3-06.5)
    def _common_seed_paired_comparison(lhs_cfg: Tuple[str, int, int], rhs_cfg: Tuple[str, int, int]) -> Dict[str, Any]:
        lhs_planned = planned_grid_by_cfg.get(lhs_cfg, set())
        rhs_planned = planned_grid_by_cfg.get(rhs_cfg, set())
        planned_pair_cells = sorted(lhs_planned | rhs_planned)
        planned_pair_count = len(planned_pair_cells)

        lhs_valid = observed_valid_data.get(lhs_cfg, {})
        rhs_valid = observed_valid_data.get(rhs_cfg, {})

        all_sids = sorted({sid for (sid, _, _) in planned_pair_cells})
        common_cell_lhs_wall: Dict[str, Optional[float]] = {}
        common_cell_rhs_wall: Dict[str, Optional[float]] = {}
        common_sent_lhs_mae: Dict[str, Optional[float]] = {}
        common_sent_rhs_mae: Dict[str, Optional[float]] = {}
        common_sent_lhs_wall: Dict[str, Optional[float]] = {}
        common_sent_rhs_wall: Dict[str, Optional[float]] = {}

        complete_sent_lhs_mae: Dict[str, Optional[float]] = {}
        complete_sent_rhs_mae: Dict[str, Optional[float]] = {}

        common_valid_task_count = 0
        common_valid_mae_pair_count = 0
        lhs_only_pairs: List[Dict[str, Any]] = []
        rhs_only_pairs: List[Dict[str, Any]] = []
        missing_seed_pairs: List[Dict[str, Any]] = []
        exclusion_reasons: Dict[str, str] = {}
        mae_exclusion_reasons: Dict[str, str] = {}

        for sid in all_sids:
            req_sps = sorted({(sA, sIn) for (s, sA, sIn) in planned_pair_cells if s == sid})
            l_sm = lhs_valid.get(sid, {})
            r_sm = rhs_valid.get(sid, {})
            common_sps: List[Tuple[int, int]] = []
            common_mae_pairs: List[Tuple[Tuple[int, int], float, float]] = []
            common_wall_pairs: List[Tuple[Tuple[int, int], float, float]] = []
            for sp in req_sps:
                in_l = sp in l_sm
                in_r = sp in r_sm
                cell_id = f"{sid}__sA{sp[0]}_si{sp[1]}"
                if in_l and in_r:
                    common_sps.append(sp)
                    common_valid_task_count += 1
                    l_wall_val = _finite_float_or_none(l_sm[sp].get("wall_cold"))
                    r_wall_val = _finite_float_or_none(r_sm[sp].get("wall_cold"))
                    if l_wall_val is not None and r_wall_val is not None:
                        common_wall_pairs.append((sp, l_wall_val, r_wall_val))
                        common_cell_lhs_wall[cell_id] = l_wall_val
                        common_cell_rhs_wall[cell_id] = r_wall_val
                    l_mae_val = _finite_float_or_none(l_sm[sp].get("joint_mae"))
                    r_mae_val = _finite_float_or_none(r_sm[sp].get("joint_mae"))
                    if l_mae_val is not None and r_mae_val is not None:
                        common_mae_pairs.append((sp, l_mae_val, r_mae_val))
                        common_valid_mae_pair_count += 1
                    else:
                        if l_mae_val is None and r_mae_val is None:
                            mae_exclusion_reasons[cell_id] = "both_missing_or_nonfinite_joint_mae"
                        elif l_mae_val is None:
                            mae_exclusion_reasons[cell_id] = "lhs_missing_or_nonfinite_joint_mae"
                        else:
                            mae_exclusion_reasons[cell_id] = "rhs_missing_or_nonfinite_joint_mae"
                else:
                    if in_l and not in_r:
                        lhs_only_pairs.append({"sample_id": sid, "seed_A": sp[0], "seed_inner": sp[1]})
                        exclusion_reasons[cell_id] = "rhs_missing_or_failed"
                    elif in_r and not in_l:
                        rhs_only_pairs.append({"sample_id": sid, "seed_A": sp[0], "seed_inner": sp[1]})
                        exclusion_reasons[cell_id] = "lhs_missing_or_failed"
                    else:
                        exclusion_reasons[cell_id] = "both_missing_or_failed"
                    mae_exclusion_reasons[cell_id] = exclusion_reasons[cell_id]
                    missing_seed_pairs.append({"sample_id": sid, "seed_A": sp[0], "seed_inner": sp[1]})

            if common_mae_pairs:
                common_sent_lhs_mae[sid] = float(np.mean([p[1] for p in common_mae_pairs]))
                common_sent_rhs_mae[sid] = float(np.mean([p[2] for p in common_mae_pairs]))
                if len(common_mae_pairs) == len(req_sps):
                    complete_sent_lhs_mae[sid] = common_sent_lhs_mae[sid]
                    complete_sent_rhs_mae[sid] = common_sent_rhs_mae[sid]
            if common_wall_pairs:
                common_sent_lhs_wall[sid] = float(np.mean([p[1] for p in common_wall_pairs]))
                common_sent_rhs_wall[sid] = float(np.mean([p[2] for p in common_wall_pairs]))

        paired_comp_rate = float(common_valid_task_count / planned_pair_count) if planned_pair_count > 0 else 0.0
        paired_mae_comp_rate = float(common_valid_mae_pair_count / planned_pair_count) if planned_pair_count > 0 else 0.0
        per_sample_seed_sp = paired_speedup_summary(common_cell_lhs_wall, common_cell_rhs_wall)
        sent_agg_sp = paired_speedup_summary(common_sent_lhs_wall, common_sent_rhs_wall)
        mae_boot = paired_sentence_bootstrap(
            common_sent_lhs_mae,
            common_sent_rhs_mae,
            repetitions=bootstrap_repetitions,
            seed=bootstrap_seed,
            lower_is_better=True,
        )
        complete_only_mae_boot = paired_sentence_bootstrap(
            complete_sent_lhs_mae,
            complete_sent_rhs_mae,
            repetitions=bootstrap_repetitions,
            seed=bootstrap_seed,
            lower_is_better=True,
        )
        cov_warn = (
            None
            if (common_valid_task_count == planned_pair_count and common_valid_mae_pair_count == planned_pair_count)
            else (
                f"Incomplete paired coverage: tasks={common_valid_task_count}/{planned_pair_count}, "
                f"finite_mae_pairs={common_valid_mae_pair_count}/{planned_pair_count} planned (sample, seed) pairs "
                f"(lhs_only={len(lhs_only_pairs)}, rhs_only={len(rhs_only_pairs)}); partial paired metrics are exploratory."
            )
        )
        return {
            "planned_pair_count": int(planned_pair_count),
            "valid_pair_count": int(common_valid_task_count),
            "valid_mae_pair_count": int(common_valid_mae_pair_count),
            "excluded_pair_count": int(planned_pair_count - common_valid_task_count),
            "paired_completion_rate": paired_comp_rate,
            "paired_mae_completion_rate": paired_mae_comp_rate,
            "lhs_only_completed_seed_pairs": lhs_only_pairs,
            "rhs_only_completed_seed_pairs": rhs_only_pairs,
            "missing_seed_pairs": missing_seed_pairs,
            "exclusion_reasons": exclusion_reasons,
            "mae_exclusion_reasons": mae_exclusion_reasons,
            "coverage_warning": cov_warn,
            "per_sample_seed_speedup": per_sample_seed_sp,
            "sentence_aggregated_speedup": sent_agg_sp,
            "speedup": per_sample_seed_sp,  # Primary Phase-1-consistent per-(sample, seed) median speedup
            "mae_diff_common_seeds": mae_boot,
            "mae_diff_complete_seeds_only": complete_only_mae_boot,
        }

    # 4. Multi-seed H1 & H4 paired comparisons (same-budget & cross-budget)
    multi_seed_decisions: Dict[str, Any] = {}
    b2_sae_keys = [k for k, g in groups.items() if g["method_id"] == METHOD_B2_SAE]
    b2_den_keys = [k for k, g in groups.items() if g["method_id"] == METHOD_B2_DENSE]
    for sk in b2_sae_keys:
        gs = groups[sk]
        s_cfg = (gs["method_id"], gs["M_A"], gs["M_inner"])
        for dk in b2_den_keys:
            gd = groups[dk]
            if gs["M_A"] != gd["M_A"]:
                continue
            d_cfg = (gd["method_id"], gd["M_A"], gd["M_inner"])
            pair_name = f"SAE_Mi{gs['M_inner']}_vs_Dense_Mi{gd['M_inner']}_MA{gs['M_A']}"
            h1_pair = _common_seed_paired_comparison(s_cfg, d_cfg)

            b1_key = f"{METHOD_B1_SAE}__MA{gs['M_A']}__Mi{gs['M_inner']}"
            b1_pair = (
                _common_seed_paired_comparison(s_cfg, (METHOD_B1_SAE, gs["M_A"], gs["M_inner"]))
                if b1_key in groups
                else None
            )
            b2_vs_b1_mb = b1_pair["mae_diff_common_seeds"] if b1_pair is not None else None

            if gs["math_failed_task_count"] > 0 or gs["any_nonfinite"]:
                h4_math_ok: Optional[bool] = False
            elif gs["on_time_valid_task_count"] > 0 and gs["math_unverified_task_count"] == 0:
                h4_math_ok = True
            else:
                h4_math_ok = None

            b2_vs_b1_mae_paired_rate = (
                b1_pair["paired_mae_completion_rate"] if b1_pair is not None else None
            )
            multi_seed_decisions[pair_name] = {
                "paired_completion_rate": h1_pair["paired_completion_rate"],
                "paired_mae_completion_rate": h1_pair["paired_mae_completion_rate"],
                "planned_pair_count": h1_pair["planned_pair_count"],
                "valid_pair_count": h1_pair["valid_pair_count"],
                "valid_mae_pair_count": h1_pair["valid_mae_pair_count"],
                "excluded_pair_count": h1_pair["excluded_pair_count"],
                "missing_seed_pairs": h1_pair["missing_seed_pairs"],
                "exclusion_reasons": h1_pair["exclusion_reasons"],
                "mae_exclusion_reasons": h1_pair["mae_exclusion_reasons"],
                "coverage_warning": h1_pair["coverage_warning"],
                "sae_only_completed_seed_pairs": h1_pair["lhs_only_completed_seed_pairs"],
                "dense_only_completed_seed_pairs": h1_pair["rhs_only_completed_seed_pairs"],
                "speedup": h1_pair["per_sample_seed_speedup"],
                "sentence_aggregated_speedup": h1_pair["sentence_aggregated_speedup"],
                "mae_diff_sae_minus_dense": h1_pair["mae_diff_common_seeds"],
                "mae_diff_complete_seeds_only": h1_pair["mae_diff_complete_seeds_only"],
                "mae_diff_b2_minus_b1": b2_vs_b1_mb,
                "b2_vs_b1_task_paired_completion_rate": b1_pair["paired_completion_rate"] if b1_pair is not None else None,
                "b2_vs_b1_paired_completion_rate": b2_vs_b1_mae_paired_rate,
                "decision": evaluate_phase2_decision_criteria(
                    mean_abs_true_joint_effect_by_sample=s_by_sample,
                    h1_speedup_summary=h1_pair["per_sample_seed_speedup"],
                    h1_mae_diff_bootstrap=h1_pair["mae_diff_common_seeds"],
                    dense_stability_rel_l1=gd["primary_position_stability_rel_l1"],
                    sae_stability_rel_l1=gs["primary_position_stability_rel_l1"],
                    dense_completion_rate=gd["task_completion_rate"],
                    sae_completion_rate=gs["task_completion_rate"],
                    paired_completion_rate=h1_pair["paired_completion_rate"],
                    h4_paired_completion_rate=b2_vs_b1_mae_paired_rate,
                    run_gates_valid=all_runs_gates_ok,
                    h4_b2_minus_b1_bootstrap=b2_vs_b1_mb,
                    h4_unassigned_abs_share_median=gs["median_unassigned_abs_share"],
                    h4_any_nonfinite=gs["any_nonfinite"],
                    h4_conservation_and_identity_passed=bool(
                        all_runs_gates_ok and (h4_math_ok is True) and (all_runs_identity_passed is True)
                    ),
                    h4_p0_valid=all_runs_gates_ok,
                    h4_identity_passed=all_runs_identity_passed,
                    h4_math_valid=h4_math_ok,
                    cross_device_detected=cross_device_detected,
                    cfg_decision=cfg_decision or {},
                ),
            }

    return {
        "schema_version": SSP2_SCHEMA_VERSION,
        "run_dirs": [str(p) for p in run_dirs],
        "plan_coverage_scope": plan_coverage_scope,
        "missing_run_ids": missing_run_ids,
        "seeds": [int(s) for s in seeds] if seeds is not None else None,
        "seed_pairs": [list(p) for p in filter_seed_pairs] if filter_seed_pairs is not None else None,
        "stability_mode": stability_mode or "all",
        "cross_device_detected": cross_device_detected,
        "compatibility_warnings": compat_warnings,
        "run_gate_audits": run_gate_audits,
        "groups": groups,
        "multi_seed_decisions": multi_seed_decisions,
    }


__all__ = [
    "build_single_run_snapshot",
    "materialize_run_reports",
    "summarize_multi_run_stability",
]
