"""End-to-end SSP Phase 2 runner: real preflight, P0 mathematical gate, P1 smoke, P2 pilot, P3 grid, P4 boundary."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
import re
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from ..data_loader import text_hash
from ..io_utils import ROOT, canonical_hash
from ..ssp_feasibility.assets import (
    LoadedSSPAssets,
    build_mask_reference_batch,
    configure_strict_determinism,
    encode_single_row,
    load_ssp_assets,
    select_stratified_dev_samples,
)
from ..ssp_feasibility.profiler import run_gpu_warmup, sync_cuda
from .config import (
    CORE_B1_B2_METHODS,
    METHOD_A_DENSE,
    METHOD_A_SAE,
    METHOD_B1_DENSE,
    METHOD_B1_SAE,
    METHOD_B2_ID_DENSE,
    METHOD_B2_ID_SAE,
    METHOD_SPECS,
    P1_SMOKE_METHODS,
    SSP2_EXPERIMENT_FAMILY,
    SSP2_SCHEMA_VERSION,
    build_phase1_compatible_fcfg,
    build_ssp2_execution_spec,
    collect_ssp2_environment,
    compare_ssp2_environments,
    resolve_player_space_info,
    resolve_ssp2_execution_params,
    ssp2_code_fingerprint,
    ssp2_test_fingerprint,
    validate_method_id,
)
from .evaluation import (
    compute_true_position_intervention_effects,
    evaluate_b1_or_b2_interventions,
    sample_content_position_subsets,
)
from .exact import (
    build_real_small_game_players,
    run_small_game_mc_calibration,
    run_synthetic_exact_calibration_suite,
)
from .intermediate import DenseIntermediateTarget, SAEIntermediateTarget
from .local_games import (
    build_ssp2_player_bundle,
    capture_dual_layer_activations,
    compute_fixed_class_margin,
    forward_b1_from_hook,
    forward_l10_to_l11_cls,
    forward_tail_from_last_hook_cls,
    get_bert_extended_attention_mask,
)
from .persistence import (
    SSP2RunStore,
    build_single_run_experiment_plan,
    new_attempt_id,
    read_json_strict,
    run_directory_lock,
    safe_task_key,
    utc_now_iso,
    write_json_atomic_strict,
    write_jsonl_atomic_strict,
)
from .propagation import (
    compute_explicit_edge_matrix_propagation,
    run_direct_B1,
    run_propagated_B2,
    run_top_layer_A,
)
from .reporting import materialize_run_reports


class TopLayerDependencyError(RuntimeError):
    """Local recoverable failure of a top-layer A dependency for one (sample_id, top_method_id)."""

    def __init__(
        self,
        message: str,
        *,
        dependency_status: str,
        dependency_method_id: str,
        dependency_attempt_id: str,
        dependency_elapsed_sec: float,
    ) -> None:
        super().__init__(message)
        self.dependency_status = str(dependency_status)
        self.dependency_method_id = str(dependency_method_id)
        self.dependency_attempt_id = str(dependency_attempt_id)
        self.dependency_elapsed_sec = float(dependency_elapsed_sec)


def _is_unrecoverable_global_error(exc: BaseException) -> bool:
    """Distinguish fatal global/environment/ledger errors from local single-task computation errors (R3-05.1)."""
    msg = str(exc).lower()
    if isinstance(exc, (OSError, MemoryError, KeyboardInterrupt, SystemExit)):
        return True
    fatal_markers = (
        "fingerprint mismatch",
        "content hash mismatch",
        "top-layer cache",
        "shared intervention cache",
        "already-closed immutable attempt",
        "device-side assert",
        "cuda error: an illegal memory access",
        "cuda error: device-side",
        "execution_spec_sha256",
        "locked by another active writer",
    )
    return any(m in msg for m in fatal_markers)


def _build_top_summary_meta(out: Any, top_rep: str) -> Dict[str, Any]:
    """Build full top-layer A summary_meta (telemetry + compact SAE delta_e endpoint) for cache & B2 cold totals."""
    delta_e_vec: Optional[List[float]] = None
    if top_rep == "SAE" and out.bundle.sae_e_orig is not None and out.bundle.sae_e_ref is not None:
        de = (out.bundle.sae_e_orig[0].detach().to(torch.float64) - out.bundle.sae_e_ref[0].detach().to(torch.float64)).cpu().tolist()
        delta_e_vec = [float(x) for x in de]
    return {
        "completion_status": str(out.cold_completion_status),
        "math_valid": bool(out.math_valid),
        "requested_permutations": int(out.shapley.requested_permutations),
        "completed_permutations": int(out.shapley.completed_permutations),
        "conservation_error": out.shapley.conservation_error,
        "num_players": int(out.bundle.player_set.num_players),
        "coalition_state_count": int(out.shapley.coalition_state_count),
        "physical_forward_states": int(out.shapley.physical_forward_states),
        "actual_forward_batches": int(out.shapley.actual_forward_batches),
        "oom_status": bool(out.shapley.oom_status),
        "oom_retry_count": int(out.shapley.oom_retry_count),
        "failed_oom_forward_states": int(out.shapley.failed_oom_forward_states),
        "failed_oom_batches": int(out.shapley.failed_oom_batches),
        "effective_batch_size": int(out.shapley.effective_batch_size),
        "timeout_status": bool(out.shapley.timeout_status),
        "gpu_peak_memory_bytes": out.memory.get("gpu_peak_memory_bytes"),
        "gpu_incremental_peak_bytes": out.memory.get("gpu_incremental_peak_bytes"),
        "delta_e_vector": delta_e_vec,
    }


def _single_mask_reference(
    orig_batch: Dict[str, torch.Tensor],
    tokenizer,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Build `[MASK]` reference for a single-sample batch (`B == 1`) and unpack `pos_infos[0]` safely."""
    ref_batch, pos_infos = build_mask_reference_batch(orig_batch, tokenizer)
    if not isinstance(pos_infos, list) or len(pos_infos) != 1:
        raise ValueError(f"Expected single-sample pos_infos list of length 1, got {len(pos_infos) if isinstance(pos_infos, list) else type(pos_infos)}")
    return ref_batch, pos_infos[0]


def resolve_ssp2_run_dir(
    cfg: Dict[str, Any],
    run_id: str,
    *,
    category: str = "research",
    create: bool = False,
) -> Path:
    """Resolve `results/ssp_propagation_v2/<category>/<run_id>` without creating it when `create=False`."""
    root = Path(cfg["runtime"].get("results_root", "results/ssp_propagation_v2"))
    if not root.is_absolute():
        root = ROOT / root
    d = root / str(category) / str(run_id)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def load_ssp2_assets(
    cfg: Dict[str, Any],
    *,
    device: Optional[str] = None,
    backend_override: Optional[str] = None,
) -> LoadedSSPAssets:
    """Load frozen BERT, tokenizer, L10 & L11 TopK SAEs, and SST-2 validation rows via Phase 1 `load_ssp_assets`.

    `backend_override='fixture'` is permitted ONLY for isolated automated unit tests, never for formal HF runs.
    """
    fcfg = build_phase1_compatible_fcfg(cfg)
    layers = sorted({int(cfg["model"]["source_layer"]), int(cfg["model"]["intermediate_layer"])})
    dev = str(cfg["runtime"].get("device", "auto") if device is None else device)
    return load_ssp_assets(
        fcfg=fcfg,
        device=dev,
        sae_set=str(cfg["model"]["sae_set"]),
        layers=layers,
        backend_override=backend_override,
    )


def _pack_sample_rows(rows: Sequence[Dict[str, Any]], tokenizer) -> List[Dict[str, Any]]:
    packed: List[Dict[str, Any]] = []
    for r in rows:
        tok_ids = tokenizer.encode(r["text"], add_special_tokens=True)
        packed.append(
            {
                "sample_id": str(r["sample_id"]),
                "role": str(r.get("role", "validation")),
                "label": int(r["label"]),
                "valid_token_length": int(len(tok_ids)),
                "text_sha256": text_hash(r["text"]),
            }
        )
    return packed


def select_ssp2_samples(
    cfg: Dict[str, Any],
    assets: LoadedSSPAssets,
    *,
    stage: str,
    custom_sample_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select frozen samples per stage, strictly verifying against Phase 1 `s1_timing_8` manifest for P2/P3 HF runs."""
    backend = str(assets.base_cfg.get("backend", "hf"))
    seed = int(cfg["data"]["seed"])

    if stage == "P1":
        n = int(cfg["data"].get("smoke_sample_count", 1))
        rows = list(assets.sanity_rows[:n])
    elif stage in ("P2", "P3"):
        if backend == "hf":
            p1_rel = cfg["data"].get("phase1_frozen_manifest")
            if not p1_rel:
                raise RuntimeError("P2/P3 HF runs require `data.phase1_frozen_manifest` in config.")
            p1_path = Path(p1_rel)
            if not p1_path.is_absolute():
                p1_path = ROOT / p1_path
            if not p1_path.is_file():
                raise FileNotFoundError(
                    f"Frozen Phase 1 sample manifest not found: {p1_path}. Cannot guarantee exact 8-sample reuse."
                )
            p1_man = read_json_strict(p1_path)
            frozen_entries = p1_man.get("s1_timing_8")
            if not isinstance(frozen_entries, list) or len(frozen_entries) != int(cfg["data"]["pilot_sample_count"]):
                raise RuntimeError(
                    f"Frozen Phase 1 manifest {p1_path} missing valid `s1_timing_8` list of length {cfg['data']['pilot_sample_count']}."
                )
            pool_by_id = {str(r["sample_id"]): r for r in [*assets.sanity_rows, *assets.dev_rows]}
            rows = []
            for entry in frozen_entries:
                sid = str(entry["sample_id"])
                if sid not in pool_by_id:
                    raise RuntimeError(f"Frozen sample {sid!r} from Phase 1 manifest not found in validation pool.")
                row = pool_by_id[sid]
                if text_hash(row["text"]) != str(entry["text_sha256"]):
                    raise RuntimeError(f"Frozen sample {sid!r} text_sha256 mismatch vs Phase 1 manifest.")
                if int(row["label"]) != int(entry["label"]):
                    raise RuntimeError(f"Frozen sample {sid!r} label mismatch vs Phase 1 manifest.")
                if str(row.get("role", "validation")) != str(entry.get("role", "validation")):
                    raise RuntimeError(f"Frozen sample {sid!r} role mismatch vs Phase 1 manifest.")
                tok_len = len(assets.tokenizer.encode(row["text"], add_special_tokens=True))
                if tok_len != int(entry["valid_token_length"]):
                    raise RuntimeError(
                        f"Frozen sample {sid!r} valid_token_length {tok_len} != manifest {entry['valid_token_length']}."
                    )
                rows.append(row)

            # Cross-verify against deterministic Phase 1 stratified selection on dev_rows
            strat = select_stratified_dev_samples(
                assets.dev_rows, assets.tokenizer, assets.base_cfg, seed=seed
            )
            strat_ids = [str(r["sample_id"]) for r in strat["s1_timing_rows"]]
            frozen_ids = [str(r["sample_id"]) for r in rows]
            if strat_ids != frozen_ids:
                raise RuntimeError(
                    f"Stratified selection {strat_ids} disagrees with frozen Phase 1 s1_timing_8 {frozen_ids}!"
                )
        else:
            # Isolated fixture backend (unit tests only)
            strat = select_stratified_dev_samples(
                assets.dev_rows,
                assets.tokenizer,
                assets.base_cfg,
                seed=seed,
                num_quartiles=min(4, max(1, len(assets.dev_rows))),
                pool_per_quartile=max(1, len(assets.dev_rows) // 4),
                s1_per_quartile=max(1, int(cfg["data"]["pilot_sample_count"]) // 4),
            )
            rows = list(strat["s1_timing_rows"][: int(cfg["data"]["pilot_sample_count"])])
    elif stage == "P4":
        if not custom_sample_ids:
            raise ValueError("Stage P4 requires explicit real validation `custom_sample_ids`")
        pool = {str(r["sample_id"]): r for r in [*assets.sanity_rows, *assets.dev_rows]}
        missing = [sid for sid in custom_sample_ids if str(sid) not in pool]
        if missing:
            raise ValueError(f"Requested P4 sample_ids not found in eligible SST-2 validation pool: {missing}")
        rows = [pool[str(sid)] for sid in custom_sample_ids]
    else:
        raise ValueError(f"Unknown stage for sample selection: {stage!r}")

    packed_samples = _pack_sample_rows(rows, assets.tokenizer)
    manifest_payload = {
        "schema_version": SSP2_SCHEMA_VERSION,
        "dataset": str(cfg["data"]["dataset"]),
        "split": str(cfg["data"]["split"]),
        "stage": str(stage),
        "seed": seed,
        "samples": packed_samples,
        "sample_manifest_sha256": canonical_hash(packed_samples),
    }
    return rows, manifest_payload


def _refresh_derived_reports_on_gate_change(
    run_dir: Path,
    cfg: Dict[str, Any],
    *,
    reason: str,
) -> None:
    """Synchronize derived `summary.json` and `decision.md` whenever preflight/P0 is invalidated, running, failed, or errored (R4-06).

    Preserves all raw ledgers (`tasks/`, `attempt_history/`, `shared_interventions/`, `player_contributions/`),
    preserves `session_meta`, avoids nested historical blobs, and guarantees `summary.json`, `decision.md`,
    CLI `view`, and Notebook read-only snapshots agree.
    """
    summary_path = run_dir / "summary.json"
    decision_md_path = run_dir / "decision.md"
    if not summary_path.is_file() and not decision_md_path.is_file():
        return

    old_session_meta = None
    prior_dec_flat: Optional[Dict[str, Any]] = None
    old_sum: Optional[Dict[str, Any]] = None
    if summary_path.is_file():
        try:
            old_sum = read_json_strict(summary_path)
            old_session_meta = old_sum.get("session_meta")
            if isinstance(old_sum.get("gate_invalidation"), dict) and isinstance(
                old_sum["gate_invalidation"].get("prior_decision_status"), dict
            ):
                prior_dec_flat = dict(old_sum["gate_invalidation"]["prior_decision_status"])
            elif isinstance(old_sum.get("decision"), dict):
                dec0 = old_sum["decision"]
                prior_dec_flat = {
                    "H1": (dec0.get("H1") or {}).get("status"),
                    "H4": (dec0.get("H4") or {}).get("status"),
                }
        except Exception:
            old_sum = None

    inv_meta = {
        "reason": str(reason),
        "invalidated_utc": utc_now_iso(),
        "prior_decision_status": prior_dec_flat,
    }

    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            stats_cfg = cfg.get("statistics") or {}
            snap = materialize_run_reports(
                run_dir,
                cfg_decision=cfg.get("decision"),
                bootstrap_repetitions=int(stats_cfg.get("bootstrap_repetitions", 20000)),
                bootstrap_seed=int(stats_cfg.get("bootstrap_seed", 42)),
            )
            if old_session_meta is not None:
                snap["session_meta"] = old_session_meta
            snap["gate_invalidation"] = inv_meta
            write_json_atomic_strict(summary_path, snap)
            return
        except Exception:
            pass

    # Fallback when manifest/ledger cannot be rebuilt: never leave stale PASS or DIAGNOSTIC_OK in summary.json or decision.md
    if isinstance(old_sum, dict):
        stage = str(old_sum.get("stage", "unknown"))
        dec = old_sum.setdefault("decision", {})
        if stage == "P1":
            dec["H1"] = {"status": "DIAGNOSTIC_ONLY", "reasons": [f"Gate invalidated: {reason}"]}
            dec["H4"] = {"status": "DIAGNOSTIC_FAILED", "reasons": [f"Gate invalidated: {reason}"]}
        else:
            dec["H1"] = {"status": "INCONCLUSIVE", "reasons": [f"Gate invalidated: {reason}"]}
            dec["H4"] = {"status": "INCONCLUSIVE", "reasons": [f"Gate invalidated: {reason}"]}
        old_sum.setdefault("gate_warnings", [])
        if reason not in old_sum["gate_warnings"]:
            old_sum["gate_warnings"].append(str(reason))
        old_sum["gate_invalidation"] = inv_meta
        write_json_atomic_strict(summary_path, old_sum, allow_none_for_nonfinite=True)
        if decision_md_path.is_file():
            decision_md_path.write_text(
                f"# SSP Phase 2 Summary — `{old_sum.get('run_id', run_dir.name)}` (`{stage}`)\n\n"
                f"- **Gate Invalidated**: `{reason}` (`{inv_meta['invalidated_utc']}`)\n"
                f"- **H1**: `{dec['H1']['status']}` | **H4**: `{dec['H4']['status']}`\n",
                encoding="utf-8",
            )


def _count_test_methods_in_file(test_file: Path) -> int:
    text = test_file.read_text(encoding="utf-8")
    return len(re.findall(r"^\s+def\s+(test_[A-Za-z0-9_]+)\s*\(", text, flags=re.MULTILINE))


def run_preflight_p0(
    cfg: Dict[str, Any],
    run_id: str,
    *,
    device: Optional[str] = None,
    backend: str = "hf",
    category: str = "research",
) -> Dict[str, Any]:
    """Execute REAL Phase 2 unit test suite in subprocess under exclusive run lock (NO mock callback allowed)."""
    run_dir = resolve_ssp2_run_dir(cfg, run_id, category=category, create=True)
    dev_str = str(cfg["runtime"].get("device", "auto") if device is None else device)
    resolved_dev = torch.device(
        "cuda" if (dev_str == "auto" and torch.cuda.is_available()) else ("cpu" if dev_str == "auto" else dev_str)
    )
    configure_strict_determinism(seed=int(cfg["data"]["seed"]), device=resolved_dev)
    env_info = collect_ssp2_environment(resolved_dev, backend=backend, compute_dtype=str(cfg["model"].get("dtype", "float32")))

    test_file = ROOT / "tests" / "test_ssp_propagation.py"
    if not test_file.is_file():
        raise FileNotFoundError(f"Phase 2 test suite not found: {test_file}")
    expected_test_count = _count_test_methods_in_file(test_file)

    with run_directory_lock(run_dir):
        SSP2RunStore(run_dir, read_only=False)
        preflight_id = f"pf_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

        checks_path = run_dir / "checks.json"
        if checks_path.is_file():
            old_chk = read_json_strict(checks_path)
            old_chk["status"] = "invalidated_by_new_preflight"
            old_chk["invalidated_utc"] = utc_now_iso()
            write_json_atomic_strict(checks_path, old_chk, allow_none_for_nonfinite=True)
            _refresh_derived_reports_on_gate_change(run_dir, cfg, reason="checks_invalidated_by_new_preflight")

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_ssp_propagation.py", "-v"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            err_record = {
                "schema_version": SSP2_SCHEMA_VERSION,
                "experiment_family": SSP2_EXPERIMENT_FAMILY,
                "run_id": str(run_id),
                "preflight_id": preflight_id,
                "timestamp_utc": utc_now_iso(),
                "status": "error",
                "returncode": -1,
                "expected_test_count": int(expected_test_count),
                "tests_run": 0,
                "skipped": 0,
                "failures": 0,
                "errors": 1,
                "elapsed_sec": float(elapsed),
                "code_sha256": ssp2_code_fingerprint(),
                "test_sha256": ssp2_test_fingerprint(),
                "environment": env_info,
                "exception": f"{type(exc).__name__}: {exc}",
            }
            write_json_atomic_strict(run_dir / "preflight.json", err_record)
            write_json_atomic_strict(run_dir / "environment.json", env_info)
            _refresh_derived_reports_on_gate_change(run_dir, cfg, reason=f"preflight_exception:{type(exc).__name__}")
            raise
        elapsed = time.perf_counter() - t0
        combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")

        ran_match = re.search(r"Ran\s+(\d+)\s+tests?\s+in", combined_out)
        tests_run = int(ran_match.group(1)) if ran_match else 0
        skipped_match = re.search(r"skipped=(\d+)", combined_out)
        skipped = int(skipped_match.group(1)) if skipped_match else 0
        fail_match = re.search(r"failures=(\d+)", combined_out)
        failures = int(fail_match.group(1)) if fail_match else 0
        err_match = re.search(r"errors=(\d+)", combined_out)
        errors = int(err_match.group(1)) if err_match else 0

        passed = (
            proc.returncode == 0
            and tests_run >= expected_test_count
            and tests_run > 0
            and skipped == 0
            and failures == 0
            and errors == 0
        )

        record = {
            "schema_version": SSP2_SCHEMA_VERSION,
            "experiment_family": SSP2_EXPERIMENT_FAMILY,
            "run_id": str(run_id),
            "preflight_id": preflight_id,
            "timestamp_utc": utc_now_iso(),
            "status": "passed" if passed else "failed",
            "returncode": int(proc.returncode),
            "expected_test_count": int(expected_test_count),
            "tests_run": int(tests_run),
            "skipped": int(skipped),
            "failures": int(failures),
            "errors": int(errors),
            "elapsed_sec": float(elapsed),
            "code_sha256": ssp2_code_fingerprint(),
            "test_sha256": ssp2_test_fingerprint(),
            "environment": env_info,
            "output_tail": combined_out[-4000:],
        }
        write_json_atomic_strict(run_dir / "preflight.json", record)
        write_json_atomic_strict(run_dir / "environment.json", env_info)
        # Synchronize derived summary.json & decision.md whenever preflight fails or invalidates prior P0 (R4-06)
        if not passed:
            _refresh_derived_reports_on_gate_change(run_dir, cfg, reason="preflight_failed")
        return record


def _p0_config_binding(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source_layer": int(cfg["model"]["source_layer"]),
        "intermediate_layer": int(cfg["model"]["intermediate_layer"]),
        "sae_set": str(cfg["model"]["sae_set"]),
        "sae_hook": str(cfg["model"]["sae_hook"]),
        "compute_dtype": str(cfg["model"].get("dtype", "float32")),
        "use_cls_query_opt": bool(cfg["model"].get("use_cls_query_opt", False)),
        "tolerances": dict(cfg["tolerances"]),
    }


def run_p0_checks(
    cfg: Dict[str, Any],
    assets: LoadedSSPAssets,
    run_id: str,
    *,
    category: str = "research",
) -> Dict[str, Any]:
    """Run complete P0 mathematical, endpoint, hook, identity-intermediate, explicit-edge, and A/B1/B2 exact calibration gate."""
    run_dir = resolve_ssp2_run_dir(cfg, run_id, category=category, create=True)
    backend = str(assets.base_cfg.get("backend", "hf"))
    dtype_str = str(cfg["model"].get("dtype", "float32"))
    configure_strict_determinism(seed=int(cfg["data"]["seed"]), device=assets.device)
    env_info = collect_ssp2_environment(assets.device, backend=backend, compute_dtype=dtype_str)

    tol_syn_a = float(cfg["tolerances"]["synthetic_fp64_atol"])
    tol_syn_r = float(cfg["tolerances"]["synthetic_fp64_rtol"])
    tol_real_a = float(cfg["tolerances"]["real_fp32_atol"])
    src_l = int(cfg["model"]["source_layer"])
    inter_l = int(cfg["model"]["intermediate_layer"])
    p0_cfg_bind = _p0_config_binding(cfg)

    with run_directory_lock(run_dir):
        SSP2RunStore(run_dir, read_only=False)
        pf_path = run_dir / "preflight.json"
        if not pf_path.is_file():
            raise RuntimeError(f"P0 blocked: missing preflight.json in {run_dir}. Run preflight first.")
        pf = read_json_strict(pf_path)
        if pf.get("status") != "passed":
            raise RuntimeError(f"P0 blocked: preflight status is {pf.get('status')!r}, expected 'passed'.")
        cur_code = ssp2_code_fingerprint()
        cur_test = ssp2_test_fingerprint()
        if pf.get("code_sha256") != cur_code or pf.get("test_sha256") != cur_test:
            raise RuntimeError("P0 blocked: code or test fingerprint changed since preflight. Re-run preflight.")
        env_ok, env_reasons = compare_ssp2_environments(pf.get("environment"), env_info)
        if not env_ok:
            raise RuntimeError(f"P0 blocked: environment mismatch vs preflight: {env_reasons}")

        checks_path = run_dir / "checks.json"
        write_json_atomic_strict(
            checks_path,
            {
                "schema_version": SSP2_SCHEMA_VERSION,
                "run_id": str(run_id),
                "preflight_id": str(pf["preflight_id"]),
                "status": "running",
                "timestamp_utc": utc_now_iso(),
            },
        )
        _refresh_derived_reports_on_gate_change(run_dir, cfg, reason="p0_running_prior_p0_invalidated")

        t0 = time.perf_counter()
        results: Dict[str, Dict[str, Any]] = {}
        exact_calib_records: List[Dict[str, Any]] = []

        try:
            # 1. Synthetic 10-case exact calibration suite (FP64)
            syn = run_synthetic_exact_calibration_suite(atol=tol_syn_a, rtol=tol_syn_r)
            results["synthetic_exact_10_cases"] = {
                "passed": bool(syn["all_passed"]),
                "passed_cases": syn["passed_cases"],
                "num_cases": syn["num_cases"],
                "cases": syn["cases"],
            }

            # 2. Hook alignment check
            results["sae_hook_alignment"] = {
                "passed": bool(assets.hook_verification.get("verified", True)),
                "detail": assets.hook_verification,
            }

            # 3. Real sanity sample capture
            row = assets.sanity_rows[0]
            orig_batch = encode_single_row(assets.tokenizer, row, assets.base_cfg, assets.device)
            ref_batch, pos_info = _single_mask_reference(orig_batch, assets.tokenizer)
            capture = capture_dual_layer_activations(
                model=assets.model,
                orig_batch=orig_batch,
                ref_batch=ref_batch,
                layers=[src_l, inter_l],
            )
            ext_mask = get_bert_extended_attention_mask(
                assets.model, capture.attention_mask, dtype=capture.h_orig[src_l].dtype
            )

            # 4. Real local forward equivalence
            with torch.inference_mode():
                l11_logits = forward_tail_from_last_hook_cls(assets.model, capture.h_orig[inter_l][0:1, :])
                l11_err = float((l11_logits[0] - capture.original_logits).abs().max().item())

                z_default = forward_l10_to_l11_cls(
                    assets.model,
                    capture.h_orig[src_l].unsqueeze(0),
                    ext_mask,
                    source_layer=src_l,
                    intermediate_layer=inter_l,
                    use_cls_query_opt=False,
                )[0]
                l10_default_err = float((z_default - capture.h_orig[inter_l][0]).abs().max().item())

                z_opt = forward_l10_to_l11_cls(
                    assets.model,
                    capture.h_orig[src_l].unsqueeze(0),
                    ext_mask,
                    source_layer=src_l,
                    intermediate_layer=inter_l,
                    use_cls_query_opt=True,
                )[0]
                l10_opt_err = float((z_opt - capture.h_orig[inter_l][0]).abs().max().item())

                m_p1 = float(
                    forward_b1_from_hook(
                        assets.model,
                        capture.h_orig[src_l].unsqueeze(0),
                        ext_mask,
                        target_class=capture.target_class,
                        upstream_layer=src_l,
                    )[0].item()
                )
                b1_margin_err = abs(m_p1 - capture.original_margin)

            results["real_l11_tail_equivalence"] = {
                "passed": bool(math.isfinite(l11_err) and l11_err <= tol_real_a),
                "max_abs_err": l11_err if math.isfinite(l11_err) else None,
            }
            results["real_l10_to_l11_default_equivalence"] = {
                "passed": bool(math.isfinite(l10_default_err) and l10_default_err <= tol_real_a),
                "max_abs_err": l10_default_err if math.isfinite(l10_default_err) else None,
            }
            results["real_l10_to_l11_cls_query_opt_equivalence"] = {
                "passed": bool(math.isfinite(l10_opt_err) and l10_opt_err <= tol_real_a),
                "max_abs_err": l10_opt_err if math.isfinite(l10_opt_err) else None,
            }
            results["real_b1_margin_equivalence"] = {
                "passed": bool(math.isfinite(b1_margin_err) and b1_margin_err <= tol_real_a),
                "max_abs_err": b1_margin_err if math.isfinite(b1_margin_err) else None,
            }

            # 5. Identity intermediate layer check (B2_Identity == B1)
            for rep, m_b1, m_id in (
                ("SAE", METHOD_B1_SAE, METHOD_B2_ID_SAE),
                ("Dense", METHOD_B1_DENSE, METHOD_B2_ID_DENSE),
            ):
                b1_out = run_direct_B1(
                    method_id=m_b1,
                    model=assets.model,
                    capture=capture,
                    valid_positions=pos_info["valid_positions"],
                    cls_position=pos_info["cls_position"],
                    sep_position=pos_info["sep_position"],
                    sae_source=assets.saes[src_l] if rep == "SAE" else None,
                    source_layer=src_l,
                    intermediate_layer=inter_l,
                    M_inner=2,
                    seed_inner=42,
                    batch_size=64,
                    timeout_sec=None,
                    tol_atol=tol_real_a,
                )
                id_out = run_propagated_B2(
                    method_id=m_id,
                    model=assets.model,
                    capture=capture,
                    valid_positions=pos_info["valid_positions"],
                    cls_position=pos_info["cls_position"],
                    sep_position=pos_info["sep_position"],
                    sae_source=assets.saes[src_l] if rep == "SAE" else None,
                    sae_intermediate=None,
                    source_layer=src_l,
                    intermediate_layer=inter_l,
                    M_inner=2,
                    seed_inner=42,
                    batch_size=64,
                    timeout_sec=None,
                    tol_atol=tol_real_a,
                    precomputed_bundle=b1_out.bundle,
                )
                assert b1_out.shapley.phi is not None and id_out.shapley.phi is not None
                diff = float((b1_out.shapley.phi - id_out.shapley.phi).abs().max().item())
                results[f"identity_intermediate_{rep}"] = {
                    "passed": bool(
                        math.isfinite(diff)
                        and diff <= tol_real_a
                        and b1_out.math_valid
                        and id_out.math_valid
                    ),
                    "max_abs_err": diff if math.isfinite(diff) else None,
                    "b1_math_valid": b1_out.math_valid,
                    "id_math_valid": id_out.math_valid,
                }

            # 6. Full-endpoint small-game Exact calibration for A, B1, and B2 + Explicit Edge Matrix equivalence
            small_n = min(int(cfg["shapley"].get("exact_small_game_n", 10)), int(cfg["shapley"].get("exact_max_players", 12)))
            cal_m_grid = cfg["shapley"].get("exact_calibration_M_grid", [4, 8, 16, 32, 64])
            cal_seeds = cfg["shapley"].get("exact_calibration_seeds", [42, 43, 44])
            max_ex_n = int(cfg["shapley"].get("exact_max_players", 12))

            for rep, m_a in (("SAE", METHOD_A_SAE), ("Dense", METHOD_A_DENSE)):
                a_out = run_top_layer_A(
                    method_id=m_a,
                    model=assets.model,
                    capture=capture,
                    sae_intermediate=assets.saes[inter_l] if rep == "SAE" else None,
                    intermediate_layer=inter_l,
                    M_A=4,
                    seed_A=1043,
                    batch_size=64,
                    timeout_sec=None,
                    tol_atol=tol_real_a,
                )
                if not a_out.math_valid or a_out.player_records is None:
                    raise RuntimeError(f"P0 top-layer {m_a} failed math validation: {a_out.math_failure_reasons}")

                # 6a. Real small-game A calibration (with hard endpoint & exact conservation checks, R3-10)
                small_a = build_real_small_game_players(a_out.bundle, target_n=small_n)
                results[f"small_game_A_full_endpoint_{rep}"] = {
                    "passed": bool(
                        math.isfinite(small_a["endpoint_empty_err"])
                        and math.isfinite(small_a["endpoint_full_err"])
                        and small_a["endpoint_empty_err"] <= tol_real_a
                        and small_a["endpoint_full_err"] <= tol_real_a
                    ),
                    "reconstructed_empty_error": small_a["endpoint_empty_err"],
                    "reconstructed_full_error": small_a["endpoint_full_err"],
                    "total_players": small_a["total_players"],
                }
                cal_a = run_small_game_mc_calibration(
                    small_ps=small_a["player_set"],
                    value_fn=lambda h_b: compute_fixed_class_margin(
                        forward_tail_from_last_hook_cls(assets.model, h_b), capture.target_class
                    ),
                    M_grid=cal_m_grid,
                    seeds=cal_seeds,
                    max_players=max_ex_n,
                    batch_size=64,
                    expected_v_empty=capture.reference_margin,
                    expected_v_full=capture.original_margin,
                    tol_atol=tol_real_a,
                )
                results[f"small_game_A_calibration_{rep}"] = {
                    "passed": bool(cal_a["hard_checks_passed"]),
                    "reconstructed_empty_error": cal_a["reconstructed_empty_error"],
                    "reconstructed_full_error": cal_a["reconstructed_full_error"],
                    "exact_v_empty": cal_a["exact_v_empty"],
                    "exact_v_full": cal_a["exact_v_full"],
                    "exact_conservation_error": cal_a["exact_conservation_error"],
                    "finite_check": cal_a["finite_check"],
                    "player_count": cal_a["player_count"],
                }

                # 6b. Real small-game L10 (strictly preserving full original endpoint h_orig!)
                l10_bundle = build_ssp2_player_bundle(
                    representation=rep,
                    layer=src_l,
                    cls_only=False,
                    h_orig=capture.h_orig[src_l],
                    h_ref=capture.h_ref[src_l],
                    target_positions=pos_info["valid_positions"],
                    sae=assets.saes[src_l] if rep == "SAE" else None,
                    cls_position=pos_info["cls_position"],
                    sep_position=pos_info["sep_position"],
                )
                small_l10 = build_real_small_game_players(l10_bundle, target_n=small_n)
                small_ps = small_l10["player_set"]
                results[f"small_game_full_endpoint_{rep}"] = {
                    "passed": bool(
                        math.isfinite(small_l10["endpoint_empty_err"])
                        and math.isfinite(small_l10["endpoint_full_err"])
                        and small_l10["endpoint_empty_err"] <= tol_real_a
                        and small_l10["endpoint_full_err"] <= tol_real_a
                    ),
                    "reconstructed_empty_error": small_l10["endpoint_empty_err"],
                    "endpoint_full_err": small_l10["endpoint_full_err"],
                    "reconstructed_full_error": small_l10["endpoint_full_err"],
                    "total_players": small_l10["total_players"],
                }

                def _fwd_z(h_b: torch.Tensor) -> torch.Tensor:
                    return forward_l10_to_l11_cls(
                        assets.model, h_b, ext_mask, source_layer=src_l, intermediate_layer=inter_l, use_cls_query_opt=False
                    )

                # Real small-game B1 calibration (anchored to real reference/original margin)
                cal_b1 = run_small_game_mc_calibration(
                    small_ps=small_ps,
                    value_fn=lambda h_b: compute_fixed_class_margin(
                        forward_tail_from_last_hook_cls(assets.model, _fwd_z(h_b)), capture.target_class
                    ),
                    M_grid=cal_m_grid,
                    seeds=cal_seeds,
                    max_players=max_ex_n,
                    batch_size=64,
                    expected_v_empty=capture.reference_margin,
                    expected_v_full=capture.original_margin,
                    tol_atol=tol_real_a,
                )
                results[f"small_game_B1_calibration_{rep}"] = {
                    "passed": bool(cal_b1["hard_checks_passed"]),
                    "reconstructed_empty_error": cal_b1["reconstructed_empty_error"],
                    "reconstructed_full_error": cal_b1["reconstructed_full_error"],
                    "exact_v_empty": cal_b1["exact_v_empty"],
                    "exact_v_full": cal_b1["exact_v_full"],
                    "exact_conservation_error": cal_b1["exact_conservation_error"],
                    "finite_check": cal_b1["finite_check"],
                    "player_count": cal_b1["player_count"],
                }

                # Real small-game B2 explicit edge vs scalarized + MC calibration (same full endpoint!)
                with torch.inference_mode():
                    z_ep = _fwd_z(torch.stack([capture.h_ref[src_l], capture.h_orig[src_l]], dim=0))
                    z_r, z_o = z_ep[0], z_ep[1]

                if rep == "SAE":
                    target = SAEIntermediateTarget(
                        sae_11=assets.saes[inter_l],
                        z_orig=z_o,
                        z_ref=z_r,
                        top_layer_records=a_out.player_records,
                        collect_full_diagnostics=False,
                        alignment_tol=tol_real_a,
                        require_full_metadata=True,
                    )
                else:
                    target = DenseIntermediateTarget(
                        z_orig=z_o,
                        z_ref=z_r,
                        top_layer_records=a_out.player_records,
                        collect_full_diagnostics=False,
                        alignment_tol=tol_real_a,
                        require_full_metadata=True,
                    )

                eq_res = compute_explicit_edge_matrix_propagation(
                    player_set=small_ps,
                    forward_to_z_fn=_fwd_z,
                    intermediate_target=target,
                    mode="exact",
                    batch_size=64,
                    max_exact_players=max_ex_n,
                )
                results[f"explicit_edge_vs_scalarized_exact_{rep}"] = {
                    "passed": bool(
                        math.isfinite(eq_res["max_abs_error"])
                        and eq_res["max_abs_error"] <= tol_real_a
                        and target.alignment_report["alignment_ok"]
                    ),
                    "max_abs_error": eq_res["max_abs_error"] if math.isfinite(eq_res["max_abs_error"]) else None,
                    "relative_l1": eq_res["relative_l1"] if math.isfinite(eq_res["relative_l1"]) else None,
                    "num_players": eq_res["num_players"],
                    "num_intermediate_nodes": eq_res["num_intermediate_nodes"],
                    "top_layer_alignment_ok": bool(target.alignment_report["alignment_ok"]),
                }

                cal_b2 = run_small_game_mc_calibration(
                    small_ps=small_ps,
                    value_fn=lambda h_b, _t=target: _t.evaluate_from_z(_fwd_z(h_b)),
                    M_grid=cal_m_grid,
                    seeds=cal_seeds,
                    max_players=max_ex_n,
                    batch_size=64,
                    expected_v_empty=0.0,
                    expected_v_full=float(target.expected_propagated_sum),
                    tol_atol=tol_real_a,
                )
                results[f"small_game_B2_calibration_{rep}"] = {
                    "passed": bool(cal_b2["hard_checks_passed"]),
                    "reconstructed_empty_error": cal_b2["reconstructed_empty_error"],
                    "reconstructed_full_error": cal_b2["reconstructed_full_error"],
                    "exact_v_empty": cal_b2["exact_v_empty"],
                    "exact_v_full": cal_b2["exact_v_full"],
                    "exact_conservation_error": cal_b2["exact_conservation_error"],
                    "finite_check": cal_b2["finite_check"],
                    "player_count": cal_b2["player_count"],
                    "explicit_edge_vs_scalarized_error": eq_res["max_abs_error"] if math.isfinite(eq_res["max_abs_error"]) else None,
                }
                exact_calib_records.append(
                    {
                        "sample_id": str(row["sample_id"]),
                        "representation": rep,
                        "small_game_A_info": {k: v for k, v in small_a.items() if k != "player_set"},
                        "small_game_L10_info": {k: v for k, v in small_l10.items() if k != "player_set"},
                        "exact_edge_vs_scalarized": {
                            "max_abs_error": eq_res["max_abs_error"],
                            "relative_l1": eq_res["relative_l1"],
                        },
                        "calibration_A": cal_a,
                        "calibration_B1": cal_b1,
                        "calibration_B2": cal_b2,
                    }
                )

            all_passed = all(bool(v.get("passed")) for v in results.values())
            failed_keys = [k for k, v in results.items() if not v.get("passed")]
            final_checks = {
                "schema_version": SSP2_SCHEMA_VERSION,
                "experiment_family": SSP2_EXPERIMENT_FAMILY,
                "run_id": str(run_id),
                "preflight_id": str(pf["preflight_id"]),
                "timestamp_utc": utc_now_iso(),
                "elapsed_sec": float(time.perf_counter() - t0),
                "status": "passed" if all_passed else "failed",
                "passed_count": sum(1 for v in results.values() if v.get("passed")),
                "total_count": len(results),
                "failed_checks": failed_keys,
                "code_sha256": cur_code,
                "test_sha256": cur_test,
                "p0_config_binding": p0_cfg_bind,
                "p0_config_sha256": canonical_hash(p0_cfg_bind),
                "model_fingerprint": str(assets.model_metadata["model_fingerprint"]),
                "sae_checkpoint_hashes": {str(int(k)): str(v) for k, v in sorted(assets.sae_checkpoint_hashes.items())},
                "environment": env_info,
                "checks": results,
            }
            write_json_atomic_strict(checks_path, final_checks, allow_none_for_nonfinite=True)
            write_jsonl_atomic_strict(run_dir / "exact_calibration.jsonl", exact_calib_records)
            if not all_passed:
                _refresh_derived_reports_on_gate_change(run_dir, cfg, reason="p0_checks_failed")
            return final_checks

        except Exception as exc:
            err_checks = {
                "schema_version": SSP2_SCHEMA_VERSION,
                "experiment_family": SSP2_EXPERIMENT_FAMILY,
                "run_id": str(run_id),
                "preflight_id": str(pf["preflight_id"]),
                "timestamp_utc": utc_now_iso(),
                "elapsed_sec": float(time.perf_counter() - t0),
                "status": "error",
                "exception": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "checks": results,
            }
            write_json_atomic_strict(checks_path, err_checks, allow_none_for_nonfinite=True)
            _refresh_derived_reports_on_gate_change(run_dir, cfg, reason=f"p0_checks_exception:{type(exc).__name__}")
            raise


def _verify_p0_gate_locked(
    run_dir: Path,
    cfg: Dict[str, Any],
    assets: LoadedSSPAssets,
    env_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Strict gate verified INSIDE the run directory lock before any formal stage (P1/P2/P3/P4)."""
    pf_path = run_dir / "preflight.json"
    chk_path = run_dir / "checks.json"
    if not pf_path.is_file() or not chk_path.is_file():
        raise RuntimeError(f"Formal stage blocked: missing preflight.json or checks.json in {run_dir}. Run P0 first.")
    pf = read_json_strict(pf_path)
    chk = read_json_strict(chk_path)
    if pf.get("status") != "passed":
        raise RuntimeError(f"Formal stage blocked: preflight status={pf.get('status')!r} != 'passed'.")
    if chk.get("status") != "passed":
        raise RuntimeError(f"Formal stage blocked: P0 checks status={chk.get('status')!r} != 'passed'.")
    if chk.get("preflight_id") != pf.get("preflight_id"):
        raise RuntimeError("Formal stage blocked: checks.json preflight_id does not match latest preflight.json.")
    cur_code = ssp2_code_fingerprint()
    cur_test = ssp2_test_fingerprint()
    if pf.get("code_sha256") != cur_code or chk.get("code_sha256") != cur_code:
        raise RuntimeError("Formal stage blocked: source code changed since P0. Re-run preflight and P0.")
    if pf.get("test_sha256") != cur_test or chk.get("test_sha256") != cur_test:
        raise RuntimeError("Formal stage blocked: test suite changed since P0. Re-run preflight and P0.")
    if chk.get("p0_config_sha256") != canonical_hash(_p0_config_binding(cfg)):
        raise RuntimeError("Formal stage blocked: P0 config binding (layers/SAE/dtype/tolerances) changed since P0.")
    if chk.get("model_fingerprint") != str(assets.model_metadata["model_fingerprint"]):
        raise RuntimeError("Formal stage blocked: model fingerprint mismatch vs P0 checks.")
    expected_saes = {str(int(k)): str(v) for k, v in sorted(assets.sae_checkpoint_hashes.items())}
    if chk.get("sae_checkpoint_hashes") != expected_saes:
        raise RuntimeError("Formal stage blocked: SAE checkpoint hashes mismatch vs P0 checks.")
    ok_env, reasons = compare_ssp2_environments(chk.get("environment"), env_info)
    if not ok_env:
        raise RuntimeError(f"Formal stage blocked: execution environment mismatch vs P0: {reasons}")
    return pf, chk


def run_ssp2_stage(
    cfg: Dict[str, Any],
    assets: LoadedSSPAssets,
    *,
    run_id: str,
    stage: str,  # "P1", "P2", "P3", "P4"
    methods: Optional[Sequence[str]] = None,
    effective_overrides: Optional[Dict[str, Any]] = None,
    custom_sample_ids: Optional[Sequence[str]] = None,
    category: str = "research",
    retry_failed: bool = False,
) -> Dict[str, Any]:
    """Execute a formal SSP Phase 2 stage under exclusive directory lock with strict spec binding & non-overlapping billing."""
    if stage not in ("P1", "P2", "P3", "P4"):
        raise ValueError(f"Unsupported formal stage: {stage!r}")

    eff_kwargs = dict(effective_overrides or {})
    if stage == "P1":
        eff_kwargs.setdefault("M_A", int(cfg["shapley"].get("smoke_M_A", 16)))
        eff_kwargs.setdefault("M_inner", int(cfg["shapley"].get("smoke_M_inner", 4)))
    eff = resolve_ssp2_execution_params(cfg, **eff_kwargs)

    req_methods = [
        validate_method_id(m)
        for m in (methods if methods is not None else (P1_SMOKE_METHODS if stage == "P1" else CORE_B1_B2_METHODS))
    ]

    run_dir = resolve_ssp2_run_dir(cfg, run_id, category=category, create=True)
    backend = str(assets.base_cfg.get("backend", "hf"))
    configure_strict_determinism(seed=int(eff["data_seed"]), device=assets.device)
    env_info = collect_ssp2_environment(assets.device, backend=backend, compute_dtype=str(eff["compute_dtype"]))

    rows, sample_manifest = select_ssp2_samples(cfg, assets, stage=stage, custom_sample_ids=custom_sample_ids)
    exec_spec_bundle = build_ssp2_execution_spec(
        cfg=cfg,
        effective_params=eff,
        environment=env_info,
        model_fingerprint=str(assets.model_metadata["model_fingerprint"]),
        sae_checkpoint_hashes=assets.sae_checkpoint_hashes,
        sample_manifest_sha256=str(sample_manifest["sample_manifest_sha256"]),
    )
    exec_sha = str(exec_spec_bundle["execution_spec_sha256"])

    src_l = int(eff["source_layer"])
    inter_l = int(eff["intermediate_layer"])
    tol_real_a = float(cfg["tolerances"]["real_fp32_atol"])
    total_budget_sec = float(eff["global_budget_gpu_hours"]) * 3600.0
    session_id = f"sess_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

    with run_directory_lock(run_dir):
        store = SSP2RunStore(run_dir, read_only=False)
        pf, chk = _verify_p0_gate_locked(run_dir, cfg, assets, env_info)

        manifest_path = run_dir / "manifest.json"
        if manifest_path.is_file():
            existing_man = read_json_strict(manifest_path)
            if existing_man.get("run_id") != str(run_id):
                raise RuntimeError(f"Manifest run_id mismatch in {run_dir}")
            if existing_man.get("stage") != str(stage):
                raise RuntimeError(
                    f"Cannot resume run_id={run_id!r} with stage={stage!r}; existing stage={existing_man.get('stage')!r}."
                )
            if existing_man.get("execution_spec_sha256") != exec_sha:
                raise RuntimeError(
                    f"Cannot resume run_id={run_id!r}: execution_spec_sha256 changed "
                    f"({existing_man.get('execution_spec_sha256')} != {exec_sha}). Use a new run_id."
                )
            if existing_man.get("sample_manifest_sha256") != sample_manifest["sample_manifest_sha256"]:
                raise RuntimeError("Sample manifest mismatch when resuming existing run_id; use a new run_id.")
            # R3-09.2: Resume allows executing a subset of originally planned_methods,
            # but refuses silently mixing unplanned methods into an existing run_id.
            existing_planned = [str(m) for m in (existing_man.get("planned_methods") or [])]
            if existing_planned:
                unplanned = [m for m in req_methods if m not in existing_planned]
                if unplanned:
                    raise RuntimeError(
                        f"Cannot resume run_id={run_id!r} with unplanned methods {unplanned}; "
                        f"original planned_methods={existing_planned}. Start a new run_id for a different experiment plan."
                    )
        else:
            exp_plan = build_single_run_experiment_plan(
                run_id=str(run_id),
                stage=str(stage),
                planned_methods=req_methods,
                planned_sample_ids=[str(r["sample_id"]) for r in rows],
                source_layer=src_l,
                intermediate_layer=inter_l,
                M_A=int(eff["M_A"]),
                M_inner=int(eff["M_inner"]),
                seed_A=int(eff["seed_A"]),
                seed_inner=int(eff["seed_inner"]),
                execution_spec_sha256=exec_sha,
            )
            store.save_experiment_plan(exp_plan)
            write_json_atomic_strict(
                manifest_path,
                {
                    "schema_version": SSP2_SCHEMA_VERSION,
                    "experiment_family": SSP2_EXPERIMENT_FAMILY,
                    "run_id": str(run_id),
                    "stage": str(stage),
                    "planned_methods": list(req_methods),
                    "plan_sha256": exp_plan["plan_sha256"],
                    "created_utc": utc_now_iso(),
                    "preflight_id": str(pf["preflight_id"]),
                    "execution_spec_sha256": exec_sha,
                    "execution_spec": exec_spec_bundle["spec"],
                    "sample_manifest_sha256": sample_manifest["sample_manifest_sha256"],
                },
            )
            write_json_atomic_strict(run_dir / "sample_ids.json", sample_manifest)
            (run_dir / "config_resolved.yaml").write_text(
                yaml.safe_dump({"config": cfg, "effective_params": eff}, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

        ledger = store.load_and_verify_ledger(
            expected_run_id=str(run_id),
            expected_execution_spec_sha256=exec_sha,
            allowed_sample_ids=[str(r["sample_id"]) for r in rows],
        )
        if ledger["unresolved_attempts"]:
            raise RuntimeError(
                f"Cannot resume {run_dir}: {len(ledger['unresolved_attempts'])} unclosed attempt(s) found in "
                "attempt_history/ (possible prior crash). Inspect or start a fresh run_id."
            )

        warmup_info = run_gpu_warmup(
            assets.model,
            assets.device,
            warmup_batches=int(eff["warmup_batches"]),
            batch_size=min(64, int(eff["batch_size"])),
            seq_len=24,
        )

        budget_used = float(ledger["budget_accounting"]["total_budget_elapsed_sec"])
        budget_exhausted = budget_used >= total_budget_sec
        attempt_by_id = dict(ledger["attempt_by_id"])
        committed_tasks = dict(ledger["tasks"])

        newly_executed = 0
        skipped_existing = 0

        for s_idx, row in enumerate(rows):
            if budget_exhausted:
                break
            sid = str(row["sample_id"])
            orig_batch = encode_single_row(assets.tokenizer, row, assets.base_cfg, assets.device)
            ref_batch, pos_info = _single_mask_reference(orig_batch, assets.tokenizer)
            in_sha = hashlib.sha256(orig_batch["input_ids"].detach().cpu().numpy().tobytes()).hexdigest()
            ref_sha = hashlib.sha256(ref_batch["input_ids"].detach().cpu().numpy().tobytes()).hexdigest()

            t_ref0 = time.perf_counter()
            capture = capture_dual_layer_activations(
                model=assets.model,
                orig_batch=orig_batch,
                ref_batch=ref_batch,
                layers=[src_l, inter_l],
            )
            sync_cuda(assets.device)
            ref_fwd_time = time.perf_counter() - t_ref0
            ext_mask = get_bert_extended_attention_mask(
                assets.model, capture.attention_mask, dtype=capture.h_orig[src_l].dtype
            )

            def _top_binding_for(req_top_method: str) -> Dict[str, Any]:
                top_rep = str(METHOD_SPECS[req_top_method]["upstream_rep"])
                return {
                    "sample_id": sid,
                    "method_id": req_top_method,
                    "input_ids_sha256": in_sha,
                    "ref_ids_sha256": ref_sha,
                    "model_fingerprint": str(assets.model_metadata["model_fingerprint"]),
                    "sae_fingerprint": str(assets.sae_checkpoint_hashes[inter_l]) if top_rep == "SAE" else "none_dense",
                    "hook": str(eff["sae_hook"]),
                    "representation": top_rep,
                    "intermediate_layer": inter_l,
                    "seed_A": int(eff["seed_A"]),
                    "M_A": int(eff["M_A"]),
                    "target_class": int(capture.target_class),
                    "reference_strategy": str(eff["reference_strategy"]),
                    "dtype": str(eff["compute_dtype"]),
                    "algorithm_version": str(eff["algorithm_version"]),
                    "execution_spec_sha256": exec_sha,
                }

            # Shared L10 true position interventions (billed ONCE)
            iv_cfg = eff["interventions_config"]
            shared_iv_rec = store.load_shared_interventions_strict(
                run_id=str(run_id),
                sample_id=sid,
                input_ids_sha256=in_sha,
                ref_ids_sha256=ref_sha,
                target_class=capture.target_class,
                source_layer=src_l,
                model_fingerprint=str(assets.model_metadata["model_fingerprint"]),
                execution_spec_sha256=exec_sha,
                interventions_config=iv_cfg,
                attempt_by_id=attempt_by_id,
            )
            if shared_iv_rec is None and any(METHOD_SPECS[m]["kind"] in ("B1", "B2", "B2_Identity") for m in req_methods):
                if budget_used >= total_budget_sec:
                    budget_exhausted = True
                    break
                iv_att_id = new_attempt_id(session_id, len(attempt_by_id) + 1)
                store.open_attempt(
                    run_id=str(run_id),
                    session_id=session_id,
                    task_key=f"shared_iv__{sid}",
                    attempt_id=iv_att_id,
                    attempt_number=1,
                    execution_spec_sha256=exec_sha,
                    stage=stage,
                    sample_id=sid,
                    method_id="shared_b1_interventions",
                    is_shared_intervention=True,
                )
                t_iv0 = time.perf_counter()
                iv_attempt_sealed = False
                try:
                    subsets = sample_content_position_subsets(
                        content_positions=pos_info["content_positions"],
                        sample_id=sid,
                        seed=int(iv_cfg["seed"]),
                        max_subsets=int(iv_cfg["max_subsets_per_sample"]),
                        max_singletons=int(iv_cfg["max_singletons"]),
                        joint_ratios=iv_cfg["joint_target_ratios"],
                    )
                    true_ivs = compute_true_position_intervention_effects(
                        h_orig=capture.h_orig[src_l],
                        h_ref=capture.h_ref[src_l],
                        original_margin=capture.original_margin,
                        subsets=subsets,
                        batch_margin_fn=lambda h_b: forward_b1_from_hook(
                            assets.model, h_b, ext_mask, target_class=capture.target_class, upstream_layer=src_l
                        ),
                        batch_size=min(64, int(eff["batch_size"])),
                    )
                    sync_cuda(assets.device)
                    iv_elapsed = time.perf_counter() - t_iv0
                    att_closed = store.close_attempt(iv_att_id, elapsed_sec=iv_elapsed, completion_status="completed_on_time")
                    iv_attempt_sealed = True
                    attempt_by_id[iv_att_id] = att_closed
                    budget_used += iv_elapsed
                    store.save_shared_interventions(
                        run_id=str(run_id),
                        sample_id=sid,
                        attempt_id=iv_att_id,
                        input_ids_sha256=in_sha,
                        ref_ids_sha256=ref_sha,
                        target_class=capture.target_class,
                        original_margin=capture.original_margin,
                        source_layer=src_l,
                        model_fingerprint=str(assets.model_metadata["model_fingerprint"]),
                        execution_spec_sha256=exec_sha,
                        interventions_config=iv_cfg,
                        true_interventions=true_ivs,
                        elapsed_sec=iv_elapsed,
                    )
                    shared_iv_rec = {"true_interventions": true_ivs, "attempt_id": iv_att_id}
                except Exception as exc:
                    # R3-05.3: Never double-close an already-sealed shared intervention attempt; preserve original error!
                    if not iv_attempt_sealed:
                        iv_elapsed = time.perf_counter() - t_iv0
                        att_closed = store.close_attempt(
                            iv_att_id, elapsed_sec=iv_elapsed, completion_status="exception", exception=f"{type(exc).__name__}: {exc}"
                        )
                        attempt_by_id[iv_att_id] = att_closed
                        budget_used += iv_elapsed
                    raise

            # Helper: resolve strictly bound top-layer A cache BEFORE opening B2 attempt (zero double-billing!)
            # R3-05.1/05.2: Local A failures raise TopLayerDependencyError so independent methods (e.g. SAE-B2) continue!
            def _get_or_compute_top_layer(req_top_method: str) -> Tuple[Dict[str, Any], bool]:
                nonlocal budget_used, budget_exhausted
                top_rep = str(METHOD_SPECS[req_top_method]["upstream_rep"])
                binding = _top_binding_for(req_top_method)
                cached = store.load_top_layer_cache_strict(
                    expected_binding=binding,
                    attempt_by_id=attempt_by_id,
                    expected_run_id=str(run_id),
                )
                if cached is not None:
                    return cached, True

                top_att_id = new_attempt_id(session_id, len(attempt_by_id) + 1)
                store.open_attempt(
                    run_id=str(run_id),
                    session_id=session_id,
                    task_key=f"top_cache__{sid}__{req_top_method}",
                    attempt_id=top_att_id,
                    attempt_number=1,
                    execution_spec_sha256=exec_sha,
                    stage=stage,
                    sample_id=sid,
                    method_id=req_top_method,
                    is_top_layer_cache_build=True,
                )
                t_a0 = time.perf_counter()
                top_attempt_sealed = False
                try:
                    a_out = run_top_layer_A(
                        method_id=req_top_method,
                        model=assets.model,
                        capture=capture,
                        sae_intermediate=assets.saes[inter_l] if top_rep == "SAE" else None,
                        intermediate_layer=inter_l,
                        M_A=int(eff["M_A"]),
                        seed_A=int(eff["seed_A"]),
                        batch_size=int(eff["batch_size"]),
                        oom_fallback_batch_sizes=eff["oom_fallback_batch_sizes"],
                        antithetic=bool(eff["antithetic"]),
                        timeout_sec=float(eff["timeout_per_method_sample_sec"]),
                        first_perm_hard_abort_multiplier=float(eff["first_perm_hard_abort_multiplier"]),
                        zero_delta_approx_threshold=eff["zero_delta_approx_threshold"],
                        reference_forward_time=ref_fwd_time,
                        tol_atol=tol_real_a,
                    )
                    a_elapsed = time.perf_counter() - t_a0
                    att_c = store.close_attempt(
                        top_att_id,
                        elapsed_sec=a_elapsed,
                        completion_status=a_out.cold_completion_status,
                        timeout_status=a_out.shapley.timeout_status,
                        oom_status=a_out.shapley.oom_status,
                    )
                    top_attempt_sealed = True
                    attempt_by_id[top_att_id] = att_c
                    budget_used += a_elapsed
                    if not a_out.math_valid or a_out.player_records is None or not a_out.shapley.is_complete_estimate:
                        if a_out.shapley.oom_status and not a_out.shapley.is_complete_estimate:
                            dep_st = "dependency_oom"
                        elif a_out.shapley.timeout_status and not a_out.shapley.is_complete_estimate:
                            dep_st = "dependency_timeout"
                        elif not a_out.math_valid:
                            dep_st = "dependency_math_failed"
                        else:
                            dep_st = "dependency_failed"
                        raise TopLayerDependencyError(
                            f"Top-layer {req_top_method} invalid or incomplete "
                            f"(status={a_out.cold_completion_status}, math_valid={a_out.math_valid}, "
                            f"reasons={a_out.math_failure_reasons}); refusing to cache or feed B2.",
                            dependency_status=dep_st,
                            dependency_method_id=req_top_method,
                            dependency_attempt_id=top_att_id,
                            dependency_elapsed_sec=a_elapsed,
                        )
                    store.save_top_layer_cache(
                        binding=binding,
                        attempt_id=top_att_id,
                        wall_time_sec=float(a_out.timings["A_total_wall_time"]),
                        player_manifest_hash=a_out.bundle.player_manifest_hash,
                        player_records=a_out.player_records,
                        summary_meta=_build_top_summary_meta(a_out, top_rep),
                    )
                    loaded = store.load_top_layer_cache_strict(
                        expected_binding=binding,
                        attempt_by_id=attempt_by_id,
                        expected_run_id=str(run_id),
                    )
                    assert loaded is not None
                    return loaded, False
                except TopLayerDependencyError:
                    raise
                except Exception as exc:
                    a_elapsed = time.perf_counter() - t_a0
                    if not top_attempt_sealed and top_att_id not in attempt_by_id:
                        att_c = store.close_attempt(
                            top_att_id,
                            elapsed_sec=a_elapsed,
                            completion_status="exception",
                            exception=f"{type(exc).__name__}: {exc}",
                        )
                        attempt_by_id[top_att_id] = att_c
                        budget_used += a_elapsed
                    if _is_unrecoverable_global_error(exc):
                        raise
                    raise TopLayerDependencyError(
                        f"Top-layer {req_top_method} raised local exception: {type(exc).__name__}: {exc}",
                        dependency_status="dependency_failed",
                        dependency_method_id=req_top_method,
                        dependency_attempt_id=top_att_id,
                        dependency_elapsed_sec=a_elapsed,
                    ) from exc

            ordered_methods = list(req_methods)
            if bool(eff["balance_method_order"]) and (s_idx % 2 == 1):
                ordered_methods = list(reversed(ordered_methods))

            # Share L10 bundle + record its standalone build time so method order never biases wall time
            l10_bundle_cache: Dict[str, Tuple[Any, float]] = {}

            for mid in ordered_methods:
                if budget_used >= total_budget_sec:
                    budget_exhausted = True
                    break

                tkey = safe_task_key(
                    sid, mid, int(eff["seed_A"]), int(eff["seed_inner"]), int(eff["M_A"]), int(eff["M_inner"])
                )
                prev_task = committed_tasks.get(tkey)
                if prev_task is not None:
                    if prev_task.get("status") == "completed_on_time" or not retry_failed:
                        skipped_existing += 1
                        continue

                spec = METHOD_SPECS[mid]
                kind = str(spec["kind"])
                up_rep = str(spec["upstream_rep"])
                pspace_info = resolve_player_space_info(mid, src_l, inter_l)

                # Resolve top-layer A BEFORE opening B2 inner attempt (zero double-billing!)
                # R3-05: Local top-layer A failure records dependency_failed for THIS B2 task and continues independent methods!
                top_records = None
                top_wall = 0.0
                top_hit = False
                top_meta = None
                top_summary_meta: Dict[str, Any] = {}
                if kind == "B2" and spec["requires_top_layer"] is not None:
                    try:
                        top_cache_rec, top_hit = _get_or_compute_top_layer(str(spec["requires_top_layer"]))
                    except TopLayerDependencyError as dep_exc:
                        prior_attempts = [a for a in attempt_by_id.values() if a.get("task_key") == tkey]
                        dep_b2_att_id = new_attempt_id(session_id, len(prior_attempts) + 1)
                        store.open_attempt(
                            run_id=str(run_id),
                            session_id=session_id,
                            task_key=tkey,
                            attempt_id=dep_b2_att_id,
                            attempt_number=len(prior_attempts) + 1,
                            execution_spec_sha256=exec_sha,
                            stage=stage,
                            sample_id=sid,
                            method_id=mid,
                        )
                        # Zero-second inner attempt so A's already-billed cost is NEVER double-billed!
                        att_dep_closed = store.close_attempt(
                            dep_b2_att_id,
                            elapsed_sec=0.0,
                            completion_status=dep_exc.dependency_status,
                            timeout_status=(dep_exc.dependency_status == "dependency_timeout"),
                            oom_status=(dep_exc.dependency_status == "dependency_oom"),
                            exception=str(dep_exc),
                            extra={
                                "dependency_method_id": dep_exc.dependency_method_id,
                                "dependency_attempt_id": dep_exc.dependency_attempt_id,
                                "dependency_elapsed_sec": dep_exc.dependency_elapsed_sec,
                                "inner_executed": False,
                            },
                        )
                        attempt_by_id[dep_b2_att_id] = att_dep_closed
                        dep_rec = {
                            "schema_version": SSP2_SCHEMA_VERSION,
                            "run_id": str(run_id),
                            "execution_spec_sha256": exec_sha,
                            "task_key": tkey,
                            "stage": str(stage),
                            "sample_id": sid,
                            "sequence_length": int(pos_info["valid_length"]),
                            "method_id": mid,
                            "attempt_id": dep_b2_att_id,
                            "source_layer": src_l,
                            "intermediate_layer": inter_l,
                            "player_layer": pspace_info["player_layer"],
                            "player_space": pspace_info["player_space"],
                            "game_kind": pspace_info["game_kind"],
                            "representation": up_rep,
                            "intermediate_representation": spec["intermediate_rep"],
                            "seed_A": int(eff["seed_A"]),
                            "seed_inner": int(eff["seed_inner"]),
                            "M_A": int(eff["M_A"]),
                            "M_inner": int(eff["M_inner"]),
                            "actual_completed_permutations": 0,
                            "player_count": None,
                            "player_manifest_hash": None,
                            "math_valid": False,
                            "math_failure_reasons": [dep_exc.dependency_status],
                            "endpoint": None,
                            "conservation": None,
                            "telemetry": {"inner_executed": False},
                            "timing": {
                                "A_total_wall_time": float(dep_exc.dependency_elapsed_sec),
                                "inner_total_wall_time": 0.0,
                                "total_wall_clock_time": float(dep_exc.dependency_elapsed_sec),
                                "inner_executed": False,
                            },
                            "memory": None,
                            "status": dep_exc.dependency_status,
                            "cold_completion_status": dep_exc.dependency_status,
                            "cached_completion_status": dep_exc.dependency_status,
                            "failure_reason": str(dep_exc),
                            "dependency_method_id": dep_exc.dependency_method_id,
                            "dependency_attempt_id": dep_exc.dependency_attempt_id,
                            "dependency_failure_reason": str(dep_exc),
                            "dependency_elapsed_sec": float(dep_exc.dependency_elapsed_sec),
                            "inner_executed": False,
                            "inner_elapsed_sec": 0.0,
                            "player_contributions_ref": None,
                            "intervention_eval": None,
                            "diagnostics": None,
                        }
                        store.commit_task_record(tkey, dep_rec)
                        committed_tasks[tkey] = dep_rec
                        newly_executed += 1
                        continue

                    top_records = top_cache_rec["player_records"]
                    top_wall = float(top_cache_rec["wall_time_sec"])
                    top_summary_meta = dict(top_cache_rec.get("summary_meta") or {})
                    top_meta = {
                        "top_method_id": str(spec["requires_top_layer"]),
                        "top_attempt_id": str(top_cache_rec["attempt_id"]),
                        "top_cache_hit": bool(top_hit),
                        "top_wall_time_sec": top_wall,
                        "top_player_manifest_hash": str(top_cache_rec["player_manifest_hash"]),
                        "top_gpu_peak_memory_bytes": top_summary_meta.get("gpu_peak_memory_bytes"),
                        "delta_e_vector": top_summary_meta.get("delta_e_vector"),
                        "top_summary_meta": {k: v for k, v in top_summary_meta.items() if k != "delta_e_vector"},
                    }
                    if budget_used >= total_budget_sec:
                        budget_exhausted = True
                        break

                prior_attempts = [a for a in attempt_by_id.values() if a.get("task_key") == tkey]
                att_num = len(prior_attempts) + 1
                att_id = new_attempt_id(session_id, att_num)

                store.open_attempt(
                    run_id=str(run_id),
                    session_id=session_id,
                    task_key=tkey,
                    attempt_id=att_id,
                    attempt_number=att_num,
                    execution_spec_sha256=exec_sha,
                    stage=stage,
                    sample_id=sid,
                    method_id=mid,
                )

                t_task0 = time.perf_counter()
                attempt_sealed = False
                try:
                    if kind == "A":
                        out = run_top_layer_A(
                            method_id=mid,
                            model=assets.model,
                            capture=capture,
                            sae_intermediate=assets.saes[inter_l] if up_rep == "SAE" else None,
                            intermediate_layer=inter_l,
                            M_A=int(eff["M_A"]),
                            seed_A=int(eff["seed_A"]),
                            batch_size=int(eff["batch_size"]),
                            oom_fallback_batch_sizes=eff["oom_fallback_batch_sizes"],
                            antithetic=bool(eff["antithetic"]),
                            timeout_sec=float(eff["timeout_per_method_sample_sec"]),
                            first_perm_hard_abort_multiplier=float(eff["first_perm_hard_abort_multiplier"]),
                            zero_delta_approx_threshold=eff["zero_delta_approx_threshold"],
                            reference_forward_time=ref_fwd_time,
                            tol_atol=tol_real_a,
                        )
                    elif kind == "B1":
                        pre_pair = l10_bundle_cache.get(up_rep)
                        out = run_direct_B1(
                            method_id=mid,
                            model=assets.model,
                            capture=capture,
                            valid_positions=pos_info["valid_positions"],
                            cls_position=pos_info["cls_position"],
                            sep_position=pos_info["sep_position"],
                            sae_source=assets.saes[src_l] if up_rep == "SAE" else None,
                            source_layer=src_l,
                            intermediate_layer=inter_l,
                            M_inner=int(eff["M_inner"]),
                            seed_inner=int(eff["seed_inner"]),
                            batch_size=int(eff["batch_size"]),
                            oom_fallback_batch_sizes=eff["oom_fallback_batch_sizes"],
                            antithetic=bool(eff["antithetic"]),
                            timeout_sec=float(eff["timeout_per_method_sample_sec"]),
                            first_perm_hard_abort_multiplier=float(eff["first_perm_hard_abort_multiplier"]),
                            use_cls_query_opt=bool(eff["use_cls_query_opt"]),
                            zero_delta_approx_threshold=eff["zero_delta_approx_threshold"],
                            reference_forward_time=ref_fwd_time,
                            tol_atol=tol_real_a,
                            precomputed_bundle=pre_pair[0] if pre_pair else None,
                            precomputed_bundle_build_time=pre_pair[1] if pre_pair else 0.0,
                        )
                        if pre_pair is None:
                            l10_bundle_cache[up_rep] = (out.bundle, float(out.timings["player_construction_time"]))
                    else:
                        pre_pair = l10_bundle_cache.get(up_rep)
                        out = run_propagated_B2(
                            method_id=mid,
                            model=assets.model,
                            capture=capture,
                            valid_positions=pos_info["valid_positions"],
                            cls_position=pos_info["cls_position"],
                            sep_position=pos_info["sep_position"],
                            sae_source=assets.saes[src_l] if up_rep == "SAE" else None,
                            sae_intermediate=assets.saes[inter_l] if spec["intermediate_rep"] == "SAE" else None,
                            top_layer_records=top_records,
                            top_layer_wall_time=top_wall,
                            top_layer_cache_hit=top_hit,
                            top_layer_meta=top_meta,
                            source_layer=src_l,
                            intermediate_layer=inter_l,
                            M_inner=int(eff["M_inner"]),
                            seed_inner=int(eff["seed_inner"]),
                            batch_size=int(eff["batch_size"]),
                            oom_fallback_batch_sizes=eff["oom_fallback_batch_sizes"],
                            antithetic=bool(eff["antithetic"]),
                            timeout_sec=float(eff["timeout_per_method_sample_sec"]),
                            first_perm_hard_abort_multiplier=float(eff["first_perm_hard_abort_multiplier"]),
                            use_cls_query_opt=bool(eff["use_cls_query_opt"]),
                            collect_full_diagnostics=bool(eff["collect_full_diagnostics"]),
                            near_zero_threshold=float(eff["near_zero_denominator_threshold"]),
                            dummy_player_tol=float(eff["dummy_player_tol"]),
                            zero_delta_approx_threshold=eff["zero_delta_approx_threshold"],
                            reference_forward_time=ref_fwd_time,
                            tol_atol=tol_real_a,
                            precomputed_bundle=pre_pair[0] if pre_pair else None,
                            precomputed_bundle_build_time=pre_pair[1] if pre_pair else 0.0,
                            budget_mode=str(eff.get("budget_mode", "post_hoc_cold_classification")),
                        )
                        if pre_pair is None:
                            l10_bundle_cache[up_rep] = (out.bundle, float(out.timings["player_construction_time"]))

                    task_elapsed = time.perf_counter() - t_task0

                    npz_ref: Optional[str] = None
                    if out.shapley.phi is not None:
                        ps = out.bundle.player_set
                        npz_ref = store.save_player_contributions_npz(
                            tkey,
                            att_id,
                            positions=ps.positions.detach().cpu().numpy(),
                            feature_ids=ps.feature_ids.detach().cpu().numpy(),
                            type_codes=ps.type_codes.detach().cpu().numpy(),
                            phi=out.shapley.phi.numpy(),
                            marginal_variance=out.shapley.marginal_variance.numpy() if out.shapley.marginal_variance is not None else np.zeros(ps.num_players),
                            standard_error=out.shapley.standard_error.numpy() if out.shapley.standard_error is not None else np.zeros(ps.num_players),
                            endpoint_delta=out.bundle.endpoint_deltas,
                            orig_act=out.bundle.orig_activations,
                            ref_act=out.bundle.ref_activations,
                            decoded_increment_norm=out.bundle.decoded_increment_norms,
                        )

                    iv_eval: Optional[Dict[str, Any]] = None
                    if kind in ("B1", "B2", "B2_Identity") and shared_iv_rec is not None and out.shapley.phi is not None:
                        ev = evaluate_b1_or_b2_interventions(
                            out.bundle.player_set, out.shapley.phi, shared_iv_rec["true_interventions"]
                        )
                        iv_eval = {
                            "sample_id": sid,
                            "method_id": mid,
                            "attempt_id": att_id,
                            "shared_intervention_attempt_id": str(shared_iv_rec["attempt_id"]),
                            **ev,
                        }

                    # Seal immutable attempt history FIRST (status uses cold_completion_status!)
                    att_closed = store.close_attempt(
                        att_id,
                        elapsed_sec=task_elapsed,
                        completion_status=out.cold_completion_status,
                        timeout_status=not out.cold_within_budget or out.shapley.timeout_status,
                        oom_status=out.shapley.oom_status,
                        result_ref=npz_ref,
                    )
                    attempt_sealed = True
                    attempt_by_id[att_id] = att_closed
                    budget_used += task_elapsed

                    # Explicit A task that passes math checks also populates top_layer_cache (avoids duplicate compute in P1!)
                    if kind == "A" and out.math_valid and out.player_records is not None and out.shapley.is_complete_estimate:
                        a_bind = _top_binding_for(mid)
                        if (
                            store.load_top_layer_cache_strict(
                                expected_binding=a_bind,
                                attempt_by_id=attempt_by_id,
                                expected_run_id=str(run_id),
                            )
                            is None
                        ):
                            store.save_top_layer_cache(
                                binding=a_bind,
                                attempt_id=att_id,
                                wall_time_sec=float(out.timings["A_total_wall_time"]),
                                player_manifest_hash=out.bundle.player_manifest_hash,
                                player_records=out.player_records,
                                summary_meta=_build_top_summary_meta(out, up_rep),
                            )

                except Exception as exc:
                    if attempt_sealed:
                        # Attempt was already sealed as valid; never overwrite or point an exception pointer at it!
                        raise
                    task_elapsed = time.perf_counter() - t_task0
                    att_closed = store.close_attempt(
                        att_id,
                        elapsed_sec=task_elapsed,
                        completion_status="exception",
                        exception=f"{type(exc).__name__}: {exc}",
                    )
                    attempt_by_id[att_id] = att_closed
                    budget_used += task_elapsed
                    if _is_unrecoverable_global_error(exc):
                        raise
                    fail_rec = {
                        "schema_version": SSP2_SCHEMA_VERSION,
                        "run_id": str(run_id),
                        "execution_spec_sha256": exec_sha,
                        "task_key": tkey,
                        "stage": str(stage),
                        "sample_id": sid,
                        "sequence_length": int(pos_info["valid_length"]),
                        "method_id": mid,
                        "attempt_id": att_id,
                        "source_layer": inter_l if kind == "A" else src_l,
                        "intermediate_layer": inter_l,
                        "player_layer": pspace_info["player_layer"],
                        "player_space": pspace_info["player_space"],
                        "game_kind": pspace_info["game_kind"],
                        "representation": up_rep,
                        "intermediate_representation": spec["intermediate_rep"],
                        "seed_A": int(eff["seed_A"]),
                        "seed_inner": int(eff["seed_inner"]),
                        "M_A": int(eff["M_A"]),
                        "M_inner": int(eff["M_inner"]),
                        "actual_completed_permutations": 0,
                        "player_count": None,
                        "player_manifest_hash": None,
                        "math_valid": False,
                        "math_failure_reasons": [f"exception:{type(exc).__name__}"],
                        "endpoint": None,
                        "conservation": None,
                        "telemetry": None,
                        "timing": {"total_wall_clock_time": float(task_elapsed)},
                        "memory": None,
                        "status": "exception",
                        "cold_completion_status": "exception",
                        "cached_completion_status": "exception",
                        "failure_reason": f"{type(exc).__name__}: {exc}",
                        "player_contributions_ref": None,
                        "intervention_eval": None,
                        "diagnostics": None,
                    }
                    store.commit_task_record(tkey, fail_rec)
                    committed_tasks[tkey] = fail_rec
                    continue

                # Compute full cold vs cached telemetry totals for B2 (R3-07.2)
                top_fwd_states = int(top_summary_meta.get("physical_forward_states", 0)) if kind == "B2" else 0
                top_fwd_batches = int(top_summary_meta.get("actual_forward_batches", 0)) if kind == "B2" else 0
                inner_fwd_states = int(out.shapley.physical_forward_states)
                inner_fwd_batches = int(out.shapley.actual_forward_batches)
                clean_top_ref = (
                    {k: v for k, v in out.top_layer_ref.items() if k != "delta_e_vector"}
                    if isinstance(out.top_layer_ref, dict)
                    else None
                )

                # Commit task pointer OUTSIDE the execution except block so pointer I/O error never corrupts sealed history!
                task_record = {
                    "schema_version": SSP2_SCHEMA_VERSION,
                    "run_id": str(run_id),
                    "execution_spec_sha256": exec_sha,
                    "task_key": tkey,
                    "stage": str(stage),
                    "sample_id": sid,
                    "sequence_length": int(pos_info["valid_length"]),
                    "method_id": mid,
                    "attempt_id": att_id,
                    "source_layer": int(out.source_layer),
                    "intermediate_layer": int(out.intermediate_layer),
                    "player_layer": pspace_info["player_layer"],
                    "player_space": pspace_info["player_space"],
                    "game_kind": pspace_info["game_kind"],
                    "representation": up_rep,
                    "intermediate_representation": out.intermediate_rep,
                    "seed_A": int(eff["seed_A"]),
                    "seed_inner": int(eff["seed_inner"]),
                    "M_A": int(eff["M_A"]),
                    "M_inner": int(eff["M_inner"]),
                    "actual_completed_permutations": int(out.shapley.completed_permutations),
                    "player_count": int(out.bundle.player_set.num_players),
                    "player_manifest_hash": str(out.bundle.player_manifest_hash),
                    "permutation_prefix_sha256": str(out.shapley.permutation_prefix_sha256),
                    "math_valid": bool(out.math_valid),
                    "math_failure_reasons": list(out.math_failure_reasons),
                    "endpoint": out.endpoint_check,
                    "conservation": {
                        "v_empty": out.shapley.v_empty,
                        "v_full": out.shapley.v_full,
                        "shapley_sum": out.shapley.shapley_sum,
                        "conservation_error": out.shapley.conservation_error,
                        "max_perm_telescoping_error": out.shapley.max_perm_telescoping_error,
                        "nonfinite_value_count": out.shapley.nonfinite_value_count,
                    },
                    "telemetry": {
                        "requested_permutations": int(out.shapley.requested_permutations),
                        "completed_permutations": int(out.shapley.completed_permutations),
                        "coalition_state_count": int(out.shapley.coalition_state_count),
                        "unique_coalition_count": int(out.shapley.unique_coalition_count),
                        "unique_coalition_is_exact": bool(out.shapley.unique_coalition_is_exact),
                        "physical_forward_states": inner_fwd_states,
                        "actual_forward_batches": inner_fwd_batches,
                        "cold_total_forward_states": int(top_fwd_states + inner_fwd_states),
                        "cold_total_forward_batches": int(top_fwd_batches + inner_fwd_batches),
                        "cold_total_wall_time": float(out.timings.get("total_wall_clock_time", 0.0)),
                        "cached_inner_forward_states": inner_fwd_states,
                        "cached_inner_forward_batches": inner_fwd_batches,
                        "cached_inner_wall_time": float(
                            out.timings.get("B2_total_wall_time_cached", out.timings.get("inner_total_wall_time", 0.0))
                        ),
                        "top_layer_telemetry": (
                            {k: v for k, v in top_summary_meta.items() if k != "delta_e_vector"}
                            if kind == "B2"
                            else None
                        ),
                        "oom_status": bool(out.shapley.oom_status),
                        "oom_retry_count": int(out.shapley.oom_retry_count),
                        "failed_oom_forward_states": int(out.shapley.failed_oom_forward_states),
                        "failed_oom_batches": int(out.shapley.failed_oom_batches),
                        "initial_batch_size": int(out.shapley.initial_batch_size),
                        "effective_batch_size": int(out.shapley.effective_batch_size),
                        "timeout_status": bool(not out.cold_within_budget or out.shapley.timeout_status),
                        "cold_within_budget": bool(out.cold_within_budget),
                        "cached_within_budget": bool(out.cached_within_budget),
                        "budget_mode": str(out.budget_mode),
                        "inner_executed": bool(out.inner_executed),
                    },
                    "timing": out.timings,
                    "memory": out.memory,
                    "status": str(out.cold_completion_status),
                    "cold_completion_status": str(out.cold_completion_status),
                    "cached_completion_status": str(out.cached_completion_status),
                    "failure_reason": (
                        None if out.cold_completion_status == "completed_on_time" else str(out.cold_completion_status)
                    ),
                    "top_layer_ref": clean_top_ref,
                    "player_contributions_ref": npz_ref,
                    "intervention_eval": iv_eval,
                    "diagnostics": out.diagnostics,
                }
                store.commit_task_record(tkey, task_record)
                committed_tasks[tkey] = task_record
                newly_executed += 1

        snapshot = materialize_run_reports(
            run_dir,
            cfg_decision=cfg.get("decision"),
            bootstrap_repetitions=int(cfg["statistics"].get("bootstrap_repetitions", 20000)),
            bootstrap_seed=int(cfg["statistics"].get("bootstrap_seed", 42)),
        )
        snapshot["session_meta"] = {
            "session_id": session_id,
            "stage": stage,
            "warmup": warmup_info,
            "newly_executed": newly_executed,
            "skipped_existing": skipped_existing,
            "budget_exhausted": budget_exhausted,
        }
        write_json_atomic_strict(run_dir / "summary.json", snapshot)
        return snapshot


__all__ = [
    "load_ssp2_assets",
    "resolve_ssp2_run_dir",
    "run_p0_checks",
    "run_preflight_p0",
    "run_ssp2_stage",
    "select_ssp2_samples",
]
