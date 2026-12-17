"""Stage S0 & S1 orchestrator, preflight & S0->S1 environment gating, immutable attempt history, and reporting.

Output directory structure per run (schema_version 2.0):
    results/ssp_feasibility_v1/<research|fixture>/<run_id>/
        manifest.json
        config_resolved.yaml
        sample_ids.json
        preflight.json
        checks.json
        run_state.json
        sessions/<session_id>.json
        attempt_history/<kind>__<slice>__<sample_id>__<method>__<attempt_id>.json
        shared_interventions/B1__<sample_id>.json
        tasks/<slice>__<sample_id>__<method>.json
        tasks_archive/<slice>__<sample_id>__<method>__attempt<k>.json
        metrics.jsonl
        timing.csv
        failures.jsonl
        interventions.jsonl
        summary.json
        decision.md
"""
from __future__ import annotations

import contextlib
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np
import torch
import yaml

from ..io_utils import ROOT, canonical_hash, write_json
from .assets import (
    SSP_SCHEMA_VERSION,
    LoadedSSPAssets,
    build_mask_reference_batch,
    collect_execution_environment,
    compare_execution_environments,
    config_core_fingerprint,
    config_resolved_fingerprint,
    encode_single_row,
    resolve_effective_execution_params,
    sample_manifest_fingerprint,
    select_stratified_dev_samples,
    ssp_code_fingerprint,
    ssp_test_fingerprint,
)
from .interventions import (
    compute_true_position_intervention_effects,
    evaluate_common_position_interventions,
    sample_content_position_subsets,
)
from .local_forward import (
    capture_dual_layer_activations,
    compute_fixed_class_margin,
    compute_upstream_margin_gradient,
    forward_b1_from_hook,
    forward_tail_from_last_hook_cls,
    get_bert_extended_attention_mask,
)
from .profiler import (
    StageTimer,
    estimate_segment_forward_flops,
    run_gpu_warmup,
)
from .representations import (
    S1_METHODS,
    build_player_set,
    canonical_method_name,
    compute_sae_decomposition_stats,
    parse_method_spec,
)
from .sanity import (
    run_all_s0_checks,
    verify_sample_endpoints_and_conservation,
)
from .shapley import ClockFn, permutation_shapley

VALID_SLICES = ("A", "B1")
ATTEMPTED_STATUSES = (
    "completed_on_time",
    "completed_over_budget",
    "timeout_partial",
    "over_budget_zero_perm",
    "oom_failed",
    "exception",
    "interrupted_unresolved",
)
CLOSED_TASK_STATUSES = (
    "completed_on_time",
    "completed_over_budget",
    "timeout_partial",
    "over_budget_zero_perm",
    "oom_failed",
    "exception",
    "interrupted",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_cuda_sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass


@contextlib.contextmanager
def run_dir_write_lock(run_dir: Path) -> Iterator[None]:
    """Non-blocking exclusive writer lock preventing concurrent mutations of the same `run_dir`."""
    lock_path = run_dir / ".run.lock"
    run_dir.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError as exc:
                raise RuntimeError(
                    f"Another writer process already holds lock on run_dir={run_dir} ({lock_path}). "
                    "Concurrent writes to the same run directory are forbidden."
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"Another writer process already holds lock on run_dir={run_dir} ({lock_path}). "
                    "Concurrent writes to the same run directory are forbidden."
                ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "acquired_utc": _utc_now_iso()}) + "\n")
        handle.flush()
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        handle.close()


def collect_environment_metadata(
    device: torch.device,
    backend: str = "hf",
    compute_dtype: str = "float32",
) -> Dict[str, Any]:
    """Wrapper returning unified execution environment (`binding`, `audit`, `environment_fingerprint_sha256`)."""
    env = collect_execution_environment(device=device, backend=backend, compute_dtype=compute_dtype)
    env["timestamp_utc"] = _utc_now_iso()
    return env


def resolve_ssp_run_dir(
    fcfg: Dict[str, Any],
    run_id: Optional[str] = None,
    fixture: bool = False,
    allow_existing: bool = False,
) -> Path:
    """Resolve and validate isolated run directory under `results/ssp_feasibility_v1/`."""
    rid = run_id or uuid4().hex[:16]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", rid):
        raise ValueError(f"Invalid run_id {rid!r}: only letters, digits, hyphens, and underscores allowed")
    base = (ROOT / str(fcfg["output_root"])).resolve()
    results_root = (ROOT / "results").resolve()
    if not base.is_relative_to(results_root):
        raise ValueError(f"output_root must stay inside {results_root}, got {base}")
    out_dir = (base / ("fixture" if fixture else "research") / rid).resolve()
    if not out_dir.is_relative_to(base):
        raise ValueError(f"Resolved run directory escaped output_root: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=bool(allow_existing))
    return out_dir


def write_jsonl_atomic(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    """Atomically write a complete list of strict JSONL records (`allow_nan=False`) via `os.replace`."""
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"Refusing to write outside project root: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid4().hex[:6]}")
    with temp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False, default=str) + "\n")
    os.replace(temp, path)


def write_text_atomic(path: Path, content: str) -> None:
    """Atomically write UTF-8 text file via `os.replace`."""
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"Refusing to write outside project root: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid4().hex[:6]}")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)


def read_jsonl_lines(path: Path) -> List[Dict[str, Any]]:
    """Read newline-delimited JSON records (returns empty list if file does not exist)."""
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def write_timing_csv(path: Path, metrics_rows: Sequence[Dict[str, Any]]) -> None:
    """Export flat timing & resource table `timing.csv` atomically from `metrics_rows`."""
    columns = [
        "experiment_slice",
        "layer",
        "sample_id",
        "length_quartile",
        "sequence_length",
        "method",
        "attempt_id",
        "attempt_number",
        "seed",
        "requested_permutations",
        "number_of_permutations",
        "completed_permutations_within_budget",
        "aborted_perm_prefix_length",
        "is_complete_estimate",
        "within_time_budget",
        "is_on_time_complete",
        "number_of_players",
        "number_of_feature_players",
        "number_of_error_players",
        "number_of_remainder_players",
        "theoretical_coalition_space_log2",
        "coalition_state_count",
        "shared_endpoint_coalition_upper_bound",
        "completed_perms_unique_coalition_count",
        "exact_unique_coalition_count",
        "unique_coalition_count",
        "unique_coalition_is_exact",
        "unique_coalition_scope",
        "physical_forward_states",
        "evaluated_coalition_count",
        "actual_forward_batches",
        "effective_batch_size",
        "total_wall_clock_time",
        "reference_forward_time",
        "sae_encoding_time",
        "ranking_time",
        "player_construction_time",
        "coalition_construction_time",
        "local_forward_time",
        "gpu_aggregation_time",
        "host_reduction_time",
        "aggregation_time",
        "sync_wait_time",
        "ms_per_1000_states_local_forward",
        "ms_per_1000_states_total_wall",
        "gpu_peak_memory_bytes",
        "gpu_incremental_peak_bytes",
        "theoretical_total_flops",
        "oom_status",
        "oom_retry_count",
        "timeout_status",
        "completion_status",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid4().hex[:6]}")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in metrics_rows:
            writer.writerow({col: row.get(col) for col in columns})
    os.replace(temp, path)


def _safe_id(val: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(val))


def _task_filename(slice_name: str, sample_id: Any, method_canon: str) -> str:
    return f"{slice_name}__{_safe_id(sample_id)}__{method_canon}.json"


def _shared_intervention_filename(sample_id: Any) -> str:
    return f"B1__{_safe_id(sample_id)}.json"


def _attempt_filename(
    kind: str,
    slice_name: str,
    sample_id: Any,
    method_or_tag: str,
    attempt_id: str,
) -> str:
    return f"{kind}__{slice_name}__{_safe_id(sample_id)}__{_safe_id(method_or_tag)}__{_safe_id(attempt_id)}.json"


def _parse_unittest_output(output: str, returncode: int) -> Dict[str, Any]:
    """Parse standard `python -m unittest -v` stderr/stdout counts without hardcoding test count."""
    m_run = re.search(r"Ran\s+(\d+)\s+test", output)
    tests_run = int(m_run.group(1)) if m_run else 0
    m_fail = re.search(r"failures=(\d+)", output)
    m_err = re.search(r"errors=(\d+)", output)
    m_skip = re.search(r"skipped=(\d+)", output)
    failed = int(m_fail.group(1)) if m_fail else 0
    errors = int(m_err.group(1)) if m_err else 0
    skipped = int(m_skip.group(1)) if m_skip else 0
    if returncode != 0 and failed == 0 and errors == 0:
        errors = 1
    passed_count = max(0, tests_run - failed - errors - skipped)
    test_names = re.findall(r"^(test_[A-Za-z0-9_]+)\s+\(", output, flags=re.MULTILINE)
    return {
        "tests_run": tests_run,
        "passed_count": passed_count,
        "failed_count": failed,
        "error_count": errors,
        "skipped_count": skipped,
        "test_names": sorted(set(test_names)),
    }


def run_preflight_unit_tests(
    run_dir: Path,
    fcfg: Dict[str, Any],
    device: torch.device,
    backend: str = "hf",
    test_runner_fn: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run formal preflight unit-test gate and persist environment- and code-bound `preflight.json`.

    Invalidates any prior passed preflight record immediately before running.
    Requires `tests_run >= 1`, `failed_count == 0`, `error_count == 0`, and `skipped_count == 0`.
    """
    compute_dtype = str(fcfg["model"].get("dtype", "float32"))
    env = collect_environment_metadata(device=device, backend=backend, compute_dtype=compute_dtype)
    code_sha = ssp_code_fingerprint()
    test_sha = ssp_test_fingerprint()
    preflight_path = run_dir / "preflight.json"

    header = {
        "stage": "preflight",
        "schema_version": SSP_SCHEMA_VERSION,
        "status": "running",
        "passed": False,
        "timestamp_utc": _utc_now_iso(),
        "run_id": run_dir.name,
        "run_dir_resolved": str(run_dir.resolve()),
        "backend": backend,
        "code_sha256": code_sha,
        "test_sha256": test_sha,
        "environment": env,
    }
    with run_dir_write_lock(run_dir):
        write_json(preflight_path, header)

    t0 = time.perf_counter()
    try:
        if test_runner_fn is not None:
            raw = test_runner_fn()
            counts = {
                "tests_run": int(raw["tests_run"]),
                "passed_count": int(raw.get("passed_count", raw["tests_run"])),
                "failed_count": int(raw.get("failed_count", 0)),
                "error_count": int(raw.get("error_count", 0)),
                "skipped_count": int(raw.get("skipped_count", 0)),
                "test_names": list(raw.get("test_names", [])),
            }
            rc = int(raw.get("returncode", 0 if counts["failed_count"] == 0 and counts["error_count"] == 0 else 1))
        else:
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_ssp_feasibility.py", "-v"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            counts = _parse_unittest_output(combined_out, proc.returncode)
            rc = int(proc.returncode)
    except BaseException as exc:
        err_payload = {
            **header,
            "status": "error",
            "passed": False,
            "timestamp_utc": _utc_now_iso(),
            "wall_sec": float(time.perf_counter() - t0),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        with run_dir_write_lock(run_dir):
            write_json(preflight_path, err_payload)
        raise

    wall_sec = float(time.perf_counter() - t0)
    ok = (
        rc == 0
        and counts["tests_run"] >= 1
        and counts["failed_count"] == 0
        and counts["error_count"] == 0
        and counts["skipped_count"] == 0
        and counts["passed_count"] == counts["tests_run"]
    )
    payload = {
        **header,
        "status": "passed" if ok else "failed",
        "passed": bool(ok),
        "timestamp_utc": _utc_now_iso(),
        "wall_sec": wall_sec,
        "returncode": rc,
        **counts,
    }
    with run_dir_write_lock(run_dir):
        write_json(preflight_path, payload)
    return payload


def require_preflight_gate(
    run_dir: Path,
    device: torch.device,
    backend: str = "hf",
    compute_dtype: str = "float32",
) -> Dict[str, Any]:
    """Enforce that formal unit-test preflight passed for this exact run_dir, code, tests, and environment."""
    preflight_path = run_dir / "preflight.json"
    if not preflight_path.is_file():
        raise RuntimeError(
            f"Preflight unit-test gate missing: {preflight_path} does not exist. "
            "Run formal preflight (`--stage preflight` or Notebook Cell 4) first."
        )
    try:
        pf = json.loads(preflight_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Corrupted preflight gate file {preflight_path}: {exc}") from exc

    if str(pf.get("schema_version")) != SSP_SCHEMA_VERSION:
        raise RuntimeError(
            f"Incompatible preflight schema_version={pf.get('schema_version')!r} (expected {SSP_SCHEMA_VERSION!r})."
        )
    if pf.get("status") != "passed" or not bool(pf.get("passed", False)):
        raise RuntimeError(
            f"Preflight unit-test gate NOT PASSED (status={pf.get('status')!r}, "
            f"failed={pf.get('failed_count')}, errors={pf.get('error_count')}, skipped={pf.get('skipped_count')})."
        )
    if (
        int(pf.get("tests_run", 0)) < 1
        or int(pf.get("failed_count", 1)) != 0
        or int(pf.get("error_count", 1)) != 0
        or int(pf.get("skipped_count", 1)) != 0
    ):
        raise RuntimeError(
            "Preflight unit-test gate rejected: required tests must have zero failures, zero errors, and zero skips."
        )
    if pf.get("run_id") != run_dir.name or pf.get("run_dir_resolved") != str(run_dir.resolve()):
        raise RuntimeError(
            f"Preflight gate directory/run_id mismatch: recorded for {pf.get('run_id')!r}, current is {run_dir.name!r}."
        )
    cur_code_sha = ssp_code_fingerprint()
    if pf.get("code_sha256") != cur_code_sha:
        raise RuntimeError(
            f"Preflight gate code_sha256 mismatch ({pf.get('code_sha256')} != {cur_code_sha}): re-run preflight."
        )
    cur_test_sha = ssp_test_fingerprint()
    if pf.get("test_sha256") != cur_test_sha:
        raise RuntimeError(
            f"Preflight gate test_sha256 mismatch ({pf.get('test_sha256')} != {cur_test_sha}): re-run preflight."
        )
    cur_env = collect_execution_environment(device=device, backend=backend, compute_dtype=compute_dtype)
    env_ok, env_reasons = compare_execution_environments(pf.get("environment"), cur_env)
    if not env_ok:
        raise RuntimeError(
            "Preflight gate execution environment mismatch (use a new run_id and re-run preflight): "
            + "; ".join(env_reasons)
        )
    return pf


def _validate_task_envelope(
    payload: Dict[str, Any],
    *,
    filename: str,
    expected_run_id: str,
    expected_exec_spec_sha: Optional[str],
    expected_env_sha: Optional[str],
    expected_sample_sha: Optional[str],
    allowed_sample_ids: Optional[set[str]],
) -> Tuple[str, str, str]:
    """Strictly verify task provenance, schema, filename binding, and inner/outer identity consistency."""
    if not isinstance(payload, dict):
        raise RuntimeError(f"Task file {filename} must contain a JSON object.")
    if str(payload.get("schema_version")) != SSP_SCHEMA_VERSION:
        raise RuntimeError(
            f"Task file {filename} has incompatible schema_version={payload.get('schema_version')!r} "
            f"(expected {SSP_SCHEMA_VERSION!r})."
        )
    if payload.get("run_id") != expected_run_id:
        raise RuntimeError(
            f"Foreign task file rejected ({filename}): run_id={payload.get('run_id')!r} != expected {expected_run_id!r}."
        )

    sl = str(payload.get("experiment_slice", ""))
    if sl not in VALID_SLICES:
        raise RuntimeError(f"Task file {filename} has invalid experiment_slice={sl!r}.")
    sid_raw = payload.get("sample_id")
    if sid_raw is None or str(sid_raw) == "":
        raise RuntimeError(f"Task file {filename} missing sample_id.")
    sid = str(sid_raw)
    if allowed_sample_ids is not None and sid not in allowed_sample_ids:
        raise RuntimeError(f"Task file {filename} sample_id={sid!r} is not in frozen S1 sample manifest.")

    m_raw = payload.get("method")
    if not m_raw:
        raise RuntimeError(f"Task file {filename} missing method.")
    m_canon = canonical_method_name(str(m_raw))
    if m_canon not in S1_METHODS:
        raise RuntimeError(f"Task file {filename} method={m_canon!r} is outside allowed S1 methods {S1_METHODS}.")

    expected_fname = _task_filename(sl, sid, m_canon)
    if filename != expected_fname:
        raise RuntimeError(
            f"Task filename mismatch: file {filename!r} does not match task key {expected_fname!r}."
        )

    if not payload.get("attempt_id") or int(payload.get("attempt_number", 0)) < 1:
        raise RuntimeError(f"Task file {filename} missing valid attempt_id / attempt_number.")
    status = str(payload.get("completion_status", ""))
    if status not in CLOSED_TASK_STATUSES:
        raise RuntimeError(f"Task file {filename} has invalid completion_status={status!r}.")

    if expected_exec_spec_sha is not None and payload.get("execution_spec_sha256") != expected_exec_spec_sha:
        raise RuntimeError(
            f"Task file {filename} execution_spec_sha256 mismatch: "
            f"{payload.get('execution_spec_sha256')!r} != {expected_exec_spec_sha!r}."
        )
    if expected_env_sha is not None and payload.get("environment_fingerprint_sha256") != expected_env_sha:
        raise RuntimeError(
            f"Task file {filename} environment_fingerprint_sha256 mismatch: "
            f"{payload.get('environment_fingerprint_sha256')!r} != {expected_env_sha!r}."
        )
    if expected_sample_sha is not None and payload.get("sample_manifest_sha256") != expected_sample_sha:
        raise RuntimeError(
            f"Task file {filename} sample_manifest_sha256 mismatch: "
            f"{payload.get('sample_manifest_sha256')!r} != {expected_sample_sha!r}."
        )

    # Inner/outer identity checks for metric, intervention, and failure
    metric = payload.get("metric")
    if metric is not None:
        if not isinstance(metric, dict):
            raise RuntimeError(f"Task file {filename} metric field must be a dict or None.")
        for fld, exp_val in (
            ("experiment_slice", sl),
            ("sample_id", sid),
            ("method", m_canon),
            ("completion_status", status),
        ):
            got = str(metric.get(fld)) if fld != "method" else canonical_method_name(str(metric.get(fld, "")))
            if got != exp_val:
                raise RuntimeError(
                    f"Task file {filename} inner metric.{fld}={metric.get(fld)!r} != outer {exp_val!r}."
                )
        if int(metric.get("attempt_number", -1)) != int(payload["attempt_number"]):
            raise RuntimeError(f"Task file {filename} inner metric.attempt_number != outer attempt_number.")
    elif status not in ("exception", "interrupted"):
        raise RuntimeError(f"Task file {filename} has metric=None for non-exception status={status!r}.")

    failure = payload.get("failure")
    if failure is not None:
        if not isinstance(failure, dict):
            raise RuntimeError(f"Task file {filename} failure field must be a dict or None.")
        for fld, exp_val in (
            ("experiment_slice", sl),
            ("sample_id", sid),
            ("method", m_canon),
            ("completion_status", status),
        ):
            got = str(failure.get(fld)) if fld != "method" else canonical_method_name(str(failure.get(fld, "")))
            if got != exp_val:
                raise RuntimeError(
                    f"Task file {filename} inner failure.{fld}={failure.get(fld)!r} != outer {exp_val!r}."
                )

    return (sl, sid, m_canon)


def _load_attempt_history(
    run_dir: Path,
    *,
    expected_run_id: str,
    expected_exec_spec_sha: Optional[str] = None,
    expected_env_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Load and validate immutable attempt history, separating closed attempts from unresolved crashes."""
    hist_dir = run_dir / "attempt_history"
    if not hist_dir.is_dir():
        return {
            "attempts": [],
            "unresolved_attempts": [],
            "task_attempts_elapsed_sec": 0.0,
            "shared_intervention_elapsed_sec": 0.0,
            "total_budget_elapsed_sec": 0.0,
            "latest_closed_task_envelopes": {},
            "attempt_counts_by_key": {},
        }

    attempts: List[Dict[str, Any]] = []
    unresolved: List[Dict[str, Any]] = []
    seen_attempt_ids: set[str] = set()
    task_sec = 0.0
    shared_sec = 0.0
    latest_closed_envelopes: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    counts_by_key: Dict[Tuple[str, str, str], int] = {}

    for fp in sorted(hist_dir.glob("*.json")):
        if ".tmp-" in fp.name:
            continue
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Corrupted attempt_history JSON {fp}: {exc}") from exc
        if str(rec.get("schema_version")) != SSP_SCHEMA_VERSION:
            raise RuntimeError(f"Incompatible attempt_history schema_version in {fp}: {rec.get('schema_version')!r}")
        if rec.get("run_id") != expected_run_id:
            raise RuntimeError(f"Foreign attempt_history record {fp}: run_id={rec.get('run_id')!r} != {expected_run_id!r}")
        if expected_exec_spec_sha is not None and rec.get("execution_spec_sha256") != expected_exec_spec_sha:
            raise RuntimeError(f"Attempt history {fp} execution_spec_sha256 mismatch.")
        if expected_env_sha is not None and rec.get("environment_fingerprint_sha256") != expected_env_sha:
            raise RuntimeError(f"Attempt history {fp} environment_fingerprint_sha256 mismatch.")

        aid = str(rec.get("attempt_id", ""))
        if not aid:
            raise RuntimeError(f"Attempt history {fp} missing attempt_id.")
        if aid in seen_attempt_ids:
            raise RuntimeError(f"Duplicate attempt_id={aid!r} detected in {hist_dir}.")
        seen_attempt_ids.add(aid)

        attempts.append(rec)
        status = str(rec.get("status", ""))
        is_shared = bool(rec.get("is_shared_intervention", False))

        if not is_shared:
            t_key = (
                str(rec["experiment_slice"]),
                str(rec["sample_id"]),
                canonical_method_name(str(rec["method"])),
            )
            counts_by_key[t_key] = max(counts_by_key.get(t_key, 0), int(rec.get("attempt_number", 1)))

        if status == "in_progress":
            unresolved.append(rec)
            continue

        el = rec.get("elapsed_sec")
        if el is None or not np.isfinite(float(el)) or float(el) < 0.0:
            raise RuntimeError(f"Closed attempt {fp} has invalid elapsed_sec={el!r}.")
        el_f = float(el)
        if is_shared:
            shared_sec += el_f
        else:
            task_sec += el_f
            env_embed = rec.get("task_envelope")
            if isinstance(env_embed, dict):
                t_key = (
                    str(rec["experiment_slice"]),
                    str(rec["sample_id"]),
                    canonical_method_name(str(rec["method"])),
                )
                prev = latest_closed_envelopes.get(t_key)
                if prev is None or int(env_embed.get("attempt_number", 0)) >= int(prev.get("attempt_number", 0)):
                    latest_closed_envelopes[t_key] = env_embed

    return {
        "attempts": attempts,
        "unresolved_attempts": unresolved,
        "task_attempts_elapsed_sec": float(task_sec),
        "shared_intervention_elapsed_sec": float(shared_sec),
        "total_budget_elapsed_sec": float(task_sec + shared_sec),
        "latest_closed_task_envelopes": latest_closed_envelopes,
        "attempt_counts_by_key": counts_by_key,
    }


def _load_committed_tasks(
    run_dir: Path,
    *,
    expected_run_id: Optional[str] = None,
    expected_exec_spec_sha: Optional[str] = None,
    expected_env_sha: Optional[str] = None,
    expected_sample_sha: Optional[str] = None,
    allowed_sample_ids: Optional[set[str]] = None,
    recover_from_history: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None,
) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Load and strictly verify all committed task envelopes from `run_dir / 'tasks'`."""
    rid = expected_run_id or run_dir.name
    tasks_dir = run_dir / "tasks"
    committed: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    if tasks_dir.is_dir():
        for fp in sorted(tasks_dir.glob("*.json")):
            if ".tmp-" in fp.name:
                continue
            try:
                payload = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Corrupted or truncated task JSON file {fp}: {exc}") from exc
            k = _validate_task_envelope(
                payload,
                filename=fp.name,
                expected_run_id=rid,
                expected_exec_spec_sha=expected_exec_spec_sha,
                expected_env_sha=expected_env_sha,
                expected_sample_sha=expected_sample_sha,
                allowed_sample_ids=allowed_sample_ids,
            )
            if k in committed:
                raise RuntimeError(f"Duplicate committed task key detected for {k} in {tasks_dir}.")
            committed[k] = payload

    # Crash recovery: if attempt_history closed a newer attempt whose pointer update didn't finish,
    # promote its validated envelope in-memory (and callers with write lock can sync pointer to disk).
    if recover_from_history:
        for k, env in recover_from_history.items():
            expected_fname = _task_filename(k[0], k[1], k[2])
            _validate_task_envelope(
                env,
                filename=expected_fname,
                expected_run_id=rid,
                expected_exec_spec_sha=expected_exec_spec_sha,
                expected_env_sha=expected_env_sha,
                expected_sample_sha=expected_sample_sha,
                allowed_sample_ids=allowed_sample_ids,
            )
            cur = committed.get(k)
            if cur is None or int(env.get("attempt_number", 0)) > int(cur.get("attempt_number", 0)):
                committed[k] = env

    return committed


def _extract_run_validation_context(run_dir: Path) -> Dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    sample_path = run_dir / "sample_ids.json"
    sample_ids_data = json.loads(sample_path.read_text(encoding="utf-8")) if sample_path.is_file() else {}

    exec_spec = manifest.get("s1_execution_spec")
    exec_spec_sha = canonical_hash(exec_spec) if isinstance(exec_spec, dict) else None
    env = manifest.get("environment")
    env_sha = env.get("environment_fingerprint_sha256") if isinstance(env, dict) else None
    sample_sha = manifest.get("sample_manifest_sha256") or sample_ids_data.get("sample_manifest_sha256")
    s1_list = sample_ids_data.get("s1_timing_8", [])
    allowed_sids = {str(r["sample_id"]) for r in s1_list} if s1_list else None
    return {
        "manifest": manifest,
        "sample_ids_data": sample_ids_data,
        "exec_spec_sha": exec_spec_sha,
        "env_sha": env_sha,
        "sample_sha": sample_sha,
        "allowed_sample_ids": allowed_sids,
    }


def materialize_run_tables_from_tasks(
    run_dir: Path,
    extra_failures: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically materialize `metrics.jsonl`, `interventions.jsonl`, `failures.jsonl`, and `timing.csv`."""
    ctx = _extract_run_validation_context(run_dir)
    hist = _load_attempt_history(
        run_dir,
        expected_run_id=run_dir.name,
        expected_exec_spec_sha=ctx["exec_spec_sha"],
        expected_env_sha=ctx["env_sha"],
    )
    committed = _load_committed_tasks(
        run_dir,
        expected_run_id=run_dir.name,
        expected_exec_spec_sha=ctx["exec_spec_sha"],
        expected_env_sha=ctx["env_sha"],
        expected_sample_sha=ctx["sample_sha"],
        allowed_sample_ids=ctx["allowed_sample_ids"],
        recover_from_history=hist["latest_closed_task_envelopes"],
    )
    # Persist any crash-recovered task pointer so disk tasks/ matches attempt_history/
    for k, env in committed.items():
        tf = run_dir / "tasks" / _task_filename(k[0], k[1], k[2])
        if not tf.is_file():
            write_json(tf, env)
        else:
            disk_env = json.loads(tf.read_text(encoding="utf-8"))
            if int(env.get("attempt_number", 0)) > int(disk_env.get("attempt_number", 0)):
                write_json(tf, env)

    slice_order = {"A": 0, "B1": 1}
    method_order = {m: idx for idx, m in enumerate(S1_METHODS)}
    ordered_keys = sorted(
        committed.keys(),
        key=lambda x: (slice_order.get(x[0], 99), x[1], method_order.get(x[2], 99), x[2]),
    )

    metrics_rows: List[Dict[str, Any]] = []
    intervention_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []

    for k in ordered_keys:
        env = committed[k]
        if env.get("metric") is not None:
            metrics_rows.append(env["metric"])
        if env.get("intervention") is not None:
            intervention_rows.append(env["intervention"])
        if env.get("failure") is not None:
            failure_rows.append(env["failure"])

    if extra_failures:
        failure_rows.extend(extra_failures)

    write_jsonl_atomic(run_dir / "metrics.jsonl", metrics_rows)
    write_jsonl_atomic(run_dir / "interventions.jsonl", intervention_rows)
    write_jsonl_atomic(run_dir / "failures.jsonl", failure_rows)
    write_timing_csv(run_dir / "timing.csv", metrics_rows)
    return metrics_rows, intervention_rows, failure_rows


def _build_s1_execution_spec(
    assets: LoadedSSPAssets,
    eff_params: Dict[str, Any],
    sample_sha: str,
    env_meta: Dict[str, Any],
) -> Dict[str, Any]:
    backend = "fixture" if assets.model_metadata["fixture"] else "hf"
    return {
        "schema_version": SSP_SCHEMA_VERSION,
        "backend": backend,
        "environment_binding": env_meta["binding"],
        "environment_fingerprint_sha256": env_meta["environment_fingerprint_sha256"],
        "sae_set": assets.sae_set_name,
        "model_fingerprint": assets.model_metadata["model_fingerprint"],
        "config_core_sha256": config_core_fingerprint(assets.fcfg, assets.sae_set_name, backend),
        "config_resolved_sha256": config_resolved_fingerprint(assets.fcfg, assets.sae_set_name, backend),
        "code_sha256": ssp_code_fingerprint(),
        "test_sha256": ssp_test_fingerprint(),
        "sample_manifest_sha256": sample_sha,
        "num_permutations": int(eff_params["num_permutations"]),
        "seed": int(eff_params["shapley_seed"]),
        "data_seed": int(eff_params["data_seed"]),
        "antithetic": bool(eff_params["antithetic"]),
        "initial_batch_size": int(eff_params["batch_size"]),
        "oom_fallback_batch_sizes": list(eff_params["oom_fallback_batch_sizes"]),
        "per_sample_timeout_sec": float(eff_params["per_sample_timeout_sec"]),
        "first_perm_hard_abort_multiplier": float(eff_params["first_perm_hard_abort_multiplier"]),
        "s1_total_budget_gpu_hours": float(eff_params["s1_total_budget_gpu_hours"]),
        "top_m": int(eff_params["top_m"]),
        "ranking_rule": str(eff_params["ranking_rule"]),
        "tie_break": str(eff_params["tie_break"]),
        "compute_dtype": str(eff_params["compute_dtype"]),
        "interventions_config": dict(eff_params["interventions"]),
    }


def _initialize_or_verify_run_files(
    run_dir: Path,
    assets: LoadedSSPAssets,
    s1_execution_spec: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """Write or verify `manifest.json`, `config_resolved.yaml`, `sample_ids.json`, and `run_state.json`."""
    backend = "fixture" if assets.model_metadata["fixture"] else "hf"
    compute_dtype = str(assets.fcfg["model"].get("dtype", "float32"))
    env_meta = collect_environment_metadata(assets.device, backend=backend, compute_dtype=compute_dtype)
    core_hash = config_core_fingerprint(assets.fcfg, assets.sae_set_name, backend)
    resolved_hash = config_resolved_fingerprint(assets.fcfg, assets.sae_set_name, backend)
    code_sha = ssp_code_fingerprint()

    strat_cfg = assets.fcfg["data"]["stratification"]
    strat = select_stratified_dev_samples(
        dev_rows=assets.dev_rows,
        tokenizer=assets.tokenizer,
        base_cfg=assets.base_cfg,
        seed=int(assets.fcfg["data"]["seed"]),
        num_quartiles=int(strat_cfg["num_quartiles"]),
        pool_per_quartile=int(strat_cfg["dev_pool_per_quartile"]),
        s1_per_quartile=int(strat_cfg["s1_timing_per_quartile"]),
    )
    sample_sha = sample_manifest_fingerprint(
        assets.sanity_rows, strat["s1_timing_rows"], strat["dev_pool_32_rows"]
    )

    manifest_path = run_dir / "manifest.json"
    sample_ids_path = run_dir / "sample_ids.json"
    cfg_resolved_path = run_dir / "config_resolved.yaml"
    state_path = run_dir / "run_state.json"

    sae_hashes_str = {str(k): str(v) for k, v in sorted(assets.sae_checkpoint_hashes.items())}
    sae_scales_str = {str(k): float(v) for k, v in sorted(assets.sae_input_scales.items())}

    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(existing.get("schema_version")) != SSP_SCHEMA_VERSION:
            raise RuntimeError(
                f"Incompatible manifest schema_version={existing.get('schema_version')!r} in {manifest_path} "
                f"(expected {SSP_SCHEMA_VERSION!r}). Use a new --run-id."
            )
        if existing.get("run_id") != run_dir.name or existing.get("run_dir_resolved") != str(run_dir.resolve()):
            raise RuntimeError(
                f"Run directory identity mismatch in {manifest_path}: copied/moved run directories are rejected."
            )
        if existing.get("backend") != backend:
            raise RuntimeError(
                f"Run directory {run_dir} backend mismatch: existing={existing.get('backend')} vs current={backend}"
            )
        env_ok, env_reasons = compare_execution_environments(existing.get("environment"), env_meta)
        if not env_ok:
            raise RuntimeError(
                f"Execution environment mismatch on resume for run_id={run_dir.name!r}: " + "; ".join(env_reasons)
            )
        if existing.get("model_fingerprint") != assets.model_metadata["model_fingerprint"]:
            raise RuntimeError(f"Run directory {run_dir} model_fingerprint mismatch on resume")
        if existing.get("sae_set") != assets.sae_set_name:
            raise RuntimeError(
                f"Run directory {run_dir} sae_set mismatch: {existing.get('sae_set')} vs {assets.sae_set_name}"
            )
        if existing.get("config_core_sha256") != core_hash:
            raise RuntimeError(f"Run directory {run_dir} config_core_sha256 mismatch on resume")
        if existing.get("code_sha256") != code_sha:
            raise RuntimeError(
                f"Source code changed since run_id={run_dir.name!r} was created "
                f"({existing.get('code_sha256')} != {code_sha}). Start a new --run-id."
            )
        if existing.get("sample_manifest_sha256") != sample_sha:
            raise RuntimeError("Frozen sample IDs or text content hashes changed on resume!")
        for lk, hv in sae_hashes_str.items():
            prev_h = existing.get("sae_checkpoint_hashes", {}).get(lk)
            if prev_h is not None and prev_h != hv:
                raise RuntimeError(f"SAE checkpoint hash mismatch at layer {lk} on resume")

        if s1_execution_spec is not None:
            prev_spec = existing.get("s1_execution_spec")
            if prev_spec is not None and prev_spec != s1_execution_spec:
                diff_keys = sorted(
                    k for k in set(prev_spec) | set(s1_execution_spec)
                    if prev_spec.get(k) != s1_execution_spec.get(k)
                )
                raise RuntimeError(
                    f"Single-configuration-per-run policy violation on run_id={run_dir.name!r}: "
                    f"changed execution parameters {diff_keys}. Use a new --run-id instead of mixing runs."
                )
            existing["s1_execution_spec"] = s1_execution_spec

        existing["sae_checkpoint_hashes"] = {**existing.get("sae_checkpoint_hashes", {}), **sae_hashes_str}
        existing["sae_input_scales"] = {**existing.get("sae_input_scales", {}), **sae_scales_str}
        existing["last_resumed_utc"] = _utc_now_iso()
        write_json(manifest_path, existing)
    else:
        manifest_payload = {
            "experiment_family": assets.fcfg["experiment_family"],
            "schema_version": SSP_SCHEMA_VERSION,
            "run_id": run_dir.name,
            "run_dir_resolved": str(run_dir.resolve()),
            "backend": backend,
            "sae_set": assets.sae_set_name,
            "config_core_sha256": core_hash,
            "config_resolved_sha256": resolved_hash,
            "code_sha256": code_sha,
            "test_sha256": ssp_test_fingerprint(),
            "sample_manifest_sha256": sample_sha,
            "model_fingerprint": assets.model_metadata["model_fingerprint"],
            "model_metadata": assets.model_metadata,
            "sae_checkpoint_hashes": sae_hashes_str,
            "sae_input_scales": sae_scales_str,
            "hook_verification": assets.hook_verification,
            "s1_execution_spec": s1_execution_spec,
            "environment": env_meta,
        }
        write_json(manifest_path, manifest_payload)
        write_text_atomic(
            cfg_resolved_path,
            yaml.safe_dump(assets.fcfg, sort_keys=False, allow_unicode=True),
        )

    if not sample_ids_path.is_file():
        from ..data_loader import text_hash

        sample_payload = {
            "schema_version": SSP_SCHEMA_VERSION,
            "dataset": "sst2",
            "seed": int(assets.fcfg["data"]["seed"]),
            "sample_manifest_sha256": sample_sha,
            "sanity_10": [
                {
                    "sample_id": r["sample_id"],
                    "role": r["role"],
                    "label": r["label"],
                    "valid_token_length": len(assets.tokenizer.encode(r["text"], add_special_tokens=True)),
                    "text_sha256": text_hash(r["text"]),
                }
                for r in assets.sanity_rows
            ],
            "s1_timing_8": [
                {
                    "sample_id": r["sample_id"],
                    "role": r["role"],
                    "label": r["label"],
                    "valid_token_length": r["valid_token_length"],
                    "length_quartile": r["length_quartile"],
                    "text_sha256": r["text_sha256"],
                }
                for r in strat["s1_timing_rows"]
            ],
            "dev_pool_32": [
                {
                    "sample_id": r["sample_id"],
                    "role": r["role"],
                    "label": r["label"],
                    "valid_token_length": r["valid_token_length"],
                    "length_quartile": r["length_quartile"],
                    "text_sha256": r["text_sha256"],
                }
                for r in strat["dev_pool_32_rows"]
            ],
            "quartiles": strat["quartiles"],
        }
        write_json(sample_ids_path, sample_payload)
    else:
        saved_samples = json.loads(sample_ids_path.read_text(encoding="utf-8"))
        if saved_samples.get("sample_manifest_sha256") != sample_sha:
            raise RuntimeError(
                f"Sample content hash mismatch in {sample_ids_path}: "
                f"{saved_samples.get('sample_manifest_sha256')} != {sample_sha}"
            )

    if not state_path.is_file():
        write_json(
            state_path,
            {
                "schema_version": SSP_SCHEMA_VERSION,
                "run_id": run_dir.name,
                "budget_exhausted": False,
                "unexecuted_budget_failures": [],
            },
        )

    for sub in ("tasks", "tasks_archive", "attempt_history", "shared_interventions", "sessions"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    for fname in ("metrics.jsonl", "failures.jsonl", "interventions.jsonl"):
        fpath = run_dir / fname
        if not fpath.exists():
            fpath.write_text("", encoding="utf-8")

    return strat, sample_sha, env_meta


def require_s0_gate(run_dir: Path, assets: LoadedSSPAssets) -> Dict[str, Any]:
    """Verify formal preflight + Stage S0 passed for the exact same run_dir, environment, code, samples, model, SAEs, and config."""
    backend = "fixture" if assets.model_metadata["fixture"] else "hf"
    compute_dtype = str(assets.fcfg["model"].get("dtype", "float32"))
    require_preflight_gate(run_dir, device=assets.device, backend=backend, compute_dtype=compute_dtype)

    checks_path = run_dir / "checks.json"
    if not checks_path.is_file():
        raise RuntimeError(
            f"Stage S0 gate missing: {checks_path} does not exist. Run Stage S0 for this run_id first."
        )
    try:
        checks = json.loads(checks_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Corrupted S0 checks file {checks_path}: {exc}") from exc

    if str(checks.get("schema_version")) != SSP_SCHEMA_VERSION:
        raise RuntimeError(
            f"Incompatible S0 checks schema_version={checks.get('schema_version')!r} (expected {SSP_SCHEMA_VERSION!r})."
        )
    if checks.get("status") != "passed" or not bool(checks.get("s0_passed", False)):
        failed = checks.get("failed_checks", [])
        raise RuntimeError(
            f"Stage S0 gate NOT PASSED (status={checks.get('status')!r}, failed={failed}). "
            "Progression to trial / Stage S1 is blocked."
        )
    if not bool(checks.get("systems_checks_passed", False)):
        raise RuntimeError("Stage S0 systems & negative checks record missing or failed.")

    if checks.get("run_id") != run_dir.name or checks.get("run_dir_resolved") != str(run_dir.resolve()):
        raise RuntimeError(
            f"S0 gate directory/run_id mismatch: checks recorded for "
            f"{checks.get('run_id')} ({checks.get('run_dir_resolved')}), current is {run_dir.name} ({run_dir.resolve()})."
        )

    cur_code_sha = ssp_code_fingerprint()
    if checks.get("code_sha256") != cur_code_sha:
        raise RuntimeError(
            f"S0 gate code_sha256 mismatch ({checks.get('code_sha256')} != {cur_code_sha}): "
            "source code was modified after S0 passed. Re-run Stage S0."
        )

    cur_env = collect_execution_environment(device=assets.device, backend=backend, compute_dtype=compute_dtype)
    env_ok, env_reasons = compare_execution_environments(checks.get("environment"), cur_env)
    if not env_ok:
        raise RuntimeError(
            "S0 gate execution environment mismatch (e.g. CPU S0 cannot unlock CUDA S1, or GPU/Torch/determinism changed): "
            + "; ".join(env_reasons)
        )

    core_hash = config_core_fingerprint(assets.fcfg, assets.sae_set_name, backend)
    if checks.get("backend") != backend:
        raise RuntimeError(
            f"S0 gate backend mismatch ({checks.get('backend')} != {backend}): "
            "synthetic fixture S0 records cannot unlock real HuggingFace S1 runs."
        )
    if checks.get("model_fingerprint") != assets.model_metadata["model_fingerprint"]:
        raise RuntimeError("S0 gate model_fingerprint does not match current loaded BERT model.")
    if checks.get("sae_set") != assets.sae_set_name:
        raise RuntimeError(f"S0 gate sae_set ({checks.get('sae_set')}) != current ({assets.sae_set_name}).")
    if checks.get("config_core_sha256") != core_hash:
        raise RuntimeError("S0 gate config_core_sha256 does not match current configuration.")

    strat_cfg = assets.fcfg["data"]["stratification"]
    strat = select_stratified_dev_samples(
        dev_rows=assets.dev_rows,
        tokenizer=assets.tokenizer,
        base_cfg=assets.base_cfg,
        seed=int(assets.fcfg["data"]["seed"]),
        num_quartiles=int(strat_cfg["num_quartiles"]),
        pool_per_quartile=int(strat_cfg["dev_pool_per_quartile"]),
        s1_per_quartile=int(strat_cfg["s1_timing_per_quartile"]),
    )
    cur_sample_sha = sample_manifest_fingerprint(
        assets.sanity_rows, strat["s1_timing_rows"], strat["dev_pool_32_rows"]
    )
    if checks.get("sample_manifest_sha256") != cur_sample_sha:
        raise RuntimeError("S0 gate sample_manifest_sha256 mismatch: sample IDs or text contents changed.")

    s0_sae_hashes = checks.get("sae_checkpoint_hashes", {})
    for l_idx, cur_hash in assets.sae_checkpoint_hashes.items():
        if str(l_idx) not in s0_sae_hashes or s0_sae_hashes[str(l_idx)] != str(cur_hash):
            raise RuntimeError(f"S0 gate SAE checkpoint hash mismatch for layer {l_idx}.")
    return checks


def run_s0_stage(
    assets: LoadedSSPAssets,
    run_dir: Path,
) -> Dict[str, Any]:
    """Execute all 22 mandatory S0 checks after verifying formal preflight, invalidating stale pass state immediately."""
    backend = "fixture" if assets.model_metadata["fixture"] else "hf"
    compute_dtype = str(assets.fcfg["model"].get("dtype", "float32"))
    require_preflight_gate(run_dir, device=assets.device, backend=backend, compute_dtype=compute_dtype)

    with run_dir_write_lock(run_dir):
        _, sample_sha, env_meta = _initialize_or_verify_run_files(run_dir, assets)
        core_hash = config_core_fingerprint(assets.fcfg, assets.sae_set_name, backend)
        code_sha = ssp_code_fingerprint()
        checks_path = run_dir / "checks.json"

        # Immediately invalidate any stale prior `passed` state in checks.json, summary.json, and decision.md
        running_header = {
            "stage": "S0",
            "schema_version": SSP_SCHEMA_VERSION,
            "status": "running",
            "s0_passed": False,
            "systems_checks_passed": False,
            "timestamp_utc": _utc_now_iso(),
            "run_id": run_dir.name,
            "run_dir_resolved": str(run_dir.resolve()),
            "backend": backend,
            "sae_set": assets.sae_set_name,
            "config_core_sha256": core_hash,
            "code_sha256": code_sha,
            "test_sha256": ssp_test_fingerprint(),
            "sample_manifest_sha256": sample_sha,
            "model_fingerprint": assets.model_metadata["model_fingerprint"],
            "sae_checkpoint_hashes": {str(k): str(v) for k, v in sorted(assets.sae_checkpoint_hashes.items())},
            "environment": env_meta,
        }
        write_json(checks_path, running_header)
        summarize_s1_run(run_dir, assets.fcfg, write_artifacts=True, _lock_held=True)

        t0 = time.perf_counter()
        try:
            s0_res = run_all_s0_checks(assets)
        except BaseException as exc:
            err_payload = {
                **running_header,
                "status": "error",
                "s0_passed": False,
                "timestamp_utc": _utc_now_iso(),
                "s0_wall_sec": float(time.perf_counter() - t0),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            write_json(checks_path, err_payload)
            try:
                summarize_s1_run(run_dir, assets.fcfg, write_artifacts=True, _lock_held=True)
            except Exception:
                pass
            raise

        elapsed = time.perf_counter() - t0
        payload = {
            **running_header,
            "status": "passed" if s0_res["s0_passed"] else "failed",
            "timestamp_utc": _utc_now_iso(),
            "s0_wall_sec": float(elapsed),
            **s0_res,
        }
        write_json(checks_path, payload)
        summarize_s1_run(run_dir, assets.fcfg, write_artifacts=True, _lock_held=True)
        return payload


def _resolve_slice_layer(assets: LoadedSSPAssets, slice_name: str) -> Tuple[int, bool]:
    L = int(assets.model.config.num_hidden_layers)
    if slice_name == "A":
        return L - 1, True
    if slice_name == "B1":
        if L < 2:
            raise ValueError("Slice B1 requires at least 2 encoder layers")
        return L - 2, False
    raise ValueError(f"Unsupported S1 slice {slice_name!r}; expected 'A' or 'B1'")


def _run_one_method_on_sample(
    assets: LoadedSSPAssets,
    row: Dict[str, Any],
    slice_name: str,
    method_name: str,
    eff_params: Dict[str, Any],
    attempt_id: str,
    attempt_number: int = 1,
    shared_b1_interventions: Optional[List[Dict[str, Any]]] = None,
    clock_fn: ClockFn = time.perf_counter,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Execute one `(sample, slice, method)` game with endpoint checks and GPU stage profiling."""
    model = assets.model
    tokenizer = assets.tokenizer
    device = assets.device
    fcfg = assets.fcfg

    num_permutations = int(eff_params["num_permutations"])
    seed = int(eff_params["shapley_seed"])
    batch_size = int(eff_params["batch_size"])
    per_sample_timeout_sec = eff_params["per_sample_timeout_sec"]
    top_m = int(eff_params["top_m"])

    layer_idx, cls_only = _resolve_slice_layer(assets, slice_name)
    canon_method = canonical_method_name(method_name)
    family, is_top_m, _ = parse_method_spec(canon_method, default_top_m=top_m)
    sae = assets.saes[layer_idx] if family == "SAE" else None

    orig_batch = encode_single_row(tokenizer, row, assets.base_cfg, device)
    ref_batch, pos_infos = build_mask_reference_batch(orig_batch, tokenizer)
    pinfo = pos_infos[0]
    target_positions = (pinfo["cls_position"],) if cls_only else tuple(pinfo["valid_positions"])

    timer = StageTimer(device)
    timer.begin_total()
    wall_origin = float(clock_fn())

    # 1. Dual reference forward capture
    dual = timer.measure_into(
        "reference_forward_time",
        lambda: capture_dual_layer_activations(model, orig_batch, ref_batch, [layer_idx]),
    )
    h_orig = dual.h_orig[layer_idx]
    h_ref = dual.h_ref[layer_idx]

    # 2. SAE encoding & error decomposition (strictly on target_positions)
    pre_sae = None
    if family == "SAE":
        assert sae is not None
        pre_sae = timer.measure_into(
            "sae_encoding_time",
            lambda: compute_sae_decomposition_stats(
                sae=sae,
                h_orig=h_orig,
                h_ref=h_ref,
                target_positions=target_positions,
                cls_position=pinfo["cls_position"],
                sep_position=pinfo["sep_position"],
            ),
        )

    # 3. Upstream gradient for Top-M ranking (only enabled for Top-M screening)
    grad_h = None
    if is_top_m:
        grad_h = timer.measure_into(
            "ranking_time",
            lambda: compute_upstream_margin_gradient(
                model=model,
                upstream_layer=layer_idx,
                h_orig_2d=h_orig,
                attention_mask_2d=dual.attention_mask,
                target_class=dual.target_class,
                cls_only=cls_only,
            ),
        )

    # 4. Player construction
    player_set = timer.measure_into(
        "player_construction_time",
        lambda: build_player_set(
            method=canon_method,
            layer=layer_idx,
            h_orig=h_orig,
            h_ref=h_ref,
            target_positions=target_positions,
            cls_only=cls_only,
            sae=sae,
            grad_h=grad_h,
            default_top_m=top_m,
            precomputed_sae=pre_sae,
            cls_position=pinfo["cls_position"],
            sep_position=pinfo["sep_position"],
        ),
    )

    # 5. Real BERT local segment value function
    ext_mask = get_bert_extended_attention_mask(model, dual.attention_mask, dtype=h_orig.dtype)
    if cls_only:
        def _val_fn(batch_h_cls: torch.Tensor) -> torch.Tensor:
            lg = forward_tail_from_last_hook_cls(model, batch_h_cls)
            return compute_fixed_class_margin(lg, dual.target_class)
    else:
        def _val_fn(batch_h_seq: torch.Tensor) -> torch.Tensor:
            return forward_b1_from_hook(
                model, batch_h_seq, ext_mask, dual.target_class, upstream_layer=layer_idx
            )

    shap_res = permutation_shapley(
        player_set=player_set,
        value_fn=_val_fn,
        num_permutations=num_permutations,
        seed=seed,
        antithetic=bool(eff_params["antithetic"]),
        batch_size=batch_size,
        oom_fallback_batch_sizes=tuple(int(x) for x in eff_params["oom_fallback_batch_sizes"]),
        per_sample_timeout_sec=per_sample_timeout_sec,
        first_perm_hard_abort_multiplier=float(eff_params["first_perm_hard_abort_multiplier"]),
        telescoping_atol=float(eff_params["telescoping_atol_fp32"]),
        wall_start_time=wall_origin,
        clock_fn=clock_fn,
    )

    timer.record.coalition_construction_time = shap_res.coalition_construction_time
    timer.record.local_forward_time = shap_res.local_forward_time
    timer.record.gpu_aggregation_time = shap_res.gpu_aggregation_time
    timer.record.host_reduction_time = shap_res.host_reduction_time
    timer.record.aggregation_time = shap_res.aggregation_time
    timer.record.sync_wait_time = shap_res.sync_wait_time
    timing = timer.end_total()
    if clock_fn is not time.perf_counter:
        timing.total_wall_clock_time = max(0.0, float(clock_fn() - wall_origin))

    within_budget = shap_res.within_time_budget
    completion_status = shap_res.completion_status
    timeout_flag = shap_res.timeout_status
    if per_sample_timeout_sec is not None and per_sample_timeout_sec > 0:
        if timing.total_wall_clock_time > float(per_sample_timeout_sec):
            within_budget = False
            timeout_flag = True
            if shap_res.is_complete_estimate:
                completion_status = "completed_over_budget"
    is_on_time_complete = bool(
        shap_res.is_complete_estimate and within_budget and completion_status == "completed_on_time"
    )

    # Mandatory per-sample original-model endpoint & global margin delta verification
    ep_checks = verify_sample_endpoints_and_conservation(
        v_empty=shap_res.v_empty,
        v_full=shap_res.v_full,
        shapley_sum=shap_res.shapley_sum,
        reference_margin=dual.reference_margin,
        original_margin=dual.original_margin,
        atol=float(fcfg["s0_tolerances"]["model_fp32_atol"]),
        require_complete_sum=shap_res.is_complete_estimate,
    )

    err_share: Optional[float] = None
    rem_share: Optional[float] = None
    err_signed: Optional[float] = None
    rem_signed: Optional[float] = None
    if shap_res.phi is not None and shap_res.phi.numel() > 0:
        phi_np = shap_res.phi.numpy()
        codes_np = player_set.type_codes.detach().cpu().numpy()
        total_abs = float(np.abs(phi_np).sum()) + 1e-8
        err_mask = codes_np == 1
        rem_mask = codes_np == 2
        err_share = float(np.abs(phi_np[err_mask]).sum() / total_abs) if family == "SAE" else 0.0
        rem_share = float(np.abs(phi_np[rem_mask]).sum() / total_abs) if is_top_m else 0.0
        err_signed = float(phi_np[err_mask].sum()) if family == "SAE" else 0.0
        rem_signed = float(phi_np[rem_mask].sum()) if is_top_m else 0.0
    elif shap_res.phi is not None:
        err_share, rem_share, err_signed, rem_signed = 0.0, 0.0, 0.0, 0.0

    flops = estimate_segment_forward_flops(
        slice_name=slice_name,
        seq_len=pinfo["valid_length"],
        evaluated_coalitions=shap_res.physical_forward_states,
        hidden_size=int(model.config.hidden_size),
        intermediate_size=int(model.config.intermediate_size),
        dict_size=int(fcfg["model"]["dict_size"]),
        include_sae_encode=(family == "SAE"),
    )

    phys_states = int(shap_res.physical_forward_states)
    ms_per_1k_fwd = (
        1000.0 * (timing.local_forward_time * 1e3) / float(phys_states)
        if phys_states > 0
        else None
    )
    ms_per_1k_wall = (
        1000.0 * (timing.total_wall_clock_time * 1e3) / float(phys_states)
        if phys_states > 0
        else None
    )

    intervention_record: Optional[Dict[str, Any]] = None
    joint_mae: Optional[float] = None
    single_mae: Optional[float] = None
    all_mae: Optional[float] = None
    joint_feat_mae: Optional[float] = None
    if (
        slice_name == "B1"
        and shared_b1_interventions is not None
        and shap_res.is_complete_estimate
        and shap_res.phi is not None
    ):
        int_eval = evaluate_common_position_interventions(player_set, shap_res.phi, shared_b1_interventions)
        joint_mae = int_eval["joint_metrics"]["mae"]
        single_mae = int_eval["single_metrics"]["mae"]
        all_mae = int_eval["all_metrics"]["mae"]
        joint_feat_mae = int_eval["joint_feature_only_diagnostic"]["mae"]
        intervention_record = {
            "experiment_slice": slice_name,
            "layer": layer_idx,
            "sample_id": row["sample_id"],
            "sequence_length": pinfo["valid_length"],
            "method": canon_method,
            "attempt_id": attempt_id,
            "attempt_number": int(attempt_number),
            "seed": seed,
            "requested_permutations": num_permutations,
            "completed_permutations": shap_res.completed_permutations,
            "is_complete_estimate": shap_res.is_complete_estimate,
            "within_time_budget": within_budget,
            "is_on_time_complete": is_on_time_complete,
            "completion_status": completion_status,
            **int_eval,
        }

    selected_players_meta = (
        player_set.to_metadata_records() if is_top_m else player_set.to_metadata_records(max_records=64)
    )

    metric_record: Dict[str, Any] = {
        "schema_version": SSP_SCHEMA_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "experiment_slice": slice_name,
        "layer": layer_idx,
        "sample_id": row["sample_id"],
        "length_quartile": row.get("length_quartile"),
        "sequence_length": pinfo["valid_length"],
        "content_token_count": len(pinfo["content_positions"]),
        "method": canon_method,
        "attempt_id": attempt_id,
        "attempt_number": int(attempt_number),
        "seed": seed,
        "per_sample_timeout_sec": float(per_sample_timeout_sec) if per_sample_timeout_sec is not None else None,
        "code_sha256": ssp_code_fingerprint(),
        "target_class": dual.target_class,
        "number_of_players": player_set.num_players,
        "number_of_feature_players": player_set.num_feature_players,
        "number_of_error_players": player_set.num_error_players,
        "number_of_remainder_players": player_set.num_remainder_players,
        "requested_permutations": num_permutations,
        "number_of_permutations": shap_res.completed_permutations,
        "completed_permutations_within_budget": shap_res.completed_permutations_within_budget,
        "aborted_perm_prefix_length": shap_res.aborted_perm_prefix_length,
        "is_complete_estimate": shap_res.is_complete_estimate,
        "within_time_budget": within_budget,
        "is_on_time_complete": is_on_time_complete,
        "theoretical_coalition_space_size": shap_res.theoretical_coalition_space_size,
        "theoretical_coalition_space_log2": shap_res.theoretical_coalition_space_log2,
        "coalition_state_count": shap_res.coalition_state_count,
        "shared_endpoint_coalition_upper_bound": shap_res.shared_endpoint_coalition_upper_bound,
        "completed_perms_unique_coalition_count": shap_res.completed_perms_unique_coalition_count,
        "exact_unique_coalition_count": shap_res.exact_unique_coalition_count,
        "unique_coalition_count": shap_res.unique_coalition_count,
        "unique_coalition_is_exact": shap_res.unique_coalition_is_exact,
        "unique_coalition_scope": shap_res.unique_coalition_scope,
        "physical_forward_states": shap_res.physical_forward_states,
        "evaluated_coalition_count": shap_res.evaluated_coalition_count,
        "actual_forward_batches": shap_res.actual_forward_batches,
        "initial_batch_size": shap_res.initial_batch_size,
        "effective_batch_size": shap_res.effective_batch_size,
        "original_margin": dual.original_margin,
        "reference_margin": dual.reference_margin,
        "delta_margin": dual.delta_margin,
        "v_empty": shap_res.v_empty,
        "v_full": shap_res.v_full,
        "empty_endpoint_abs_error": ep_checks["empty_endpoint_abs_error"],
        "full_endpoint_abs_error": ep_checks["full_endpoint_abs_error"],
        "shapley_sum": shap_res.shapley_sum if is_on_time_complete else None,
        "over_budget_complete_shapley_sum": (
            shap_res.shapley_sum if (shap_res.is_complete_estimate and not within_budget) else None
        ),
        "partial_shapley_sum": shap_res.shapley_sum if not shap_res.is_complete_estimate else None,
        "conservation_error": ep_checks["true_delta_conservation_abs_error"] if shap_res.is_complete_estimate else None,
        "max_perm_telescoping_error": shap_res.max_perm_telescoping_error,
        "reconstruction_error_share": err_share if is_on_time_complete else None,
        "screening_remainder_share": rem_share if is_on_time_complete else None,
        "over_budget_reconstruction_error_share": (
            err_share if (shap_res.is_complete_estimate and not within_budget) else None
        ),
        "over_budget_screening_remainder_share": (
            rem_share if (shap_res.is_complete_estimate and not within_budget) else None
        ),
        "reconstruction_error_signed_sum": err_signed if shap_res.is_complete_estimate else None,
        "screening_remainder_signed_sum": rem_signed if shap_res.is_complete_estimate else None,
        "gpu_peak_memory_bytes": timing.gpu_peak_memory_bytes,
        "gpu_incremental_peak_bytes": timing.gpu_incremental_peak_bytes,
        "gpu_peak_memory_mb": (
            float(timing.gpu_peak_memory_bytes) / (1024.0**2)
            if timing.gpu_peak_memory_bytes is not None
            else None
        ),
        "total_wall_clock_time": timing.total_wall_clock_time,
        "reference_forward_time": timing.reference_forward_time,
        "sae_encoding_time": timing.sae_encoding_time,
        "player_construction_time": timing.player_construction_time,
        "ranking_time": timing.ranking_time,
        "coalition_construction_time": timing.coalition_construction_time,
        "local_forward_time": timing.local_forward_time,
        "gpu_aggregation_time": timing.gpu_aggregation_time,
        "host_reduction_time": timing.host_reduction_time,
        "aggregation_time": timing.aggregation_time,
        "sync_wait_time": timing.sync_wait_time,
        "stage_timings_additive": False,
        "ms_per_1000_states_local_forward": ms_per_1k_fwd,
        "ms_per_1000_states_total_wall": ms_per_1k_wall,
        "theoretical_total_flops": flops["total_estimated_flops"],
        "theoretical_flops_breakdown": flops,
        "oom_status": shap_res.oom_status,
        "oom_retry_count": shap_res.oom_retry_count,
        "timeout_status": timeout_flag,
        "completion_status": completion_status,
        "b1_joint_intervention_mae": joint_mae if is_on_time_complete else None,
        "b1_single_intervention_mae": single_mae if is_on_time_complete else None,
        "b1_all_intervention_mae": all_mae if is_on_time_complete else None,
        "b1_joint_feature_only_mae_diagnostic": joint_feat_mae if is_on_time_complete else None,
        "b1_over_budget_joint_intervention_mae": (
            joint_mae if (shap_res.is_complete_estimate and not within_budget) else None
        ),
        "player_diagnostics": player_set.diagnostics,
        "player_metadata_preview": selected_players_meta,
    }

    failure_record: Optional[Dict[str, Any]] = None
    if not is_on_time_complete:
        failure_record = {
            "schema_version": SSP_SCHEMA_VERSION,
            "timestamp_utc": _utc_now_iso(),
            "experiment_slice": slice_name,
            "layer": layer_idx,
            "sample_id": row["sample_id"],
            "sequence_length": pinfo["valid_length"],
            "method": canon_method,
            "attempt_id": attempt_id,
            "attempt_number": int(attempt_number),
            "seed": seed,
            "requested_permutations": num_permutations,
            "completed_permutations": shap_res.completed_permutations,
            "completed_permutations_within_budget": shap_res.completed_permutations_within_budget,
            "aborted_perm_prefix_length": shap_res.aborted_perm_prefix_length,
            "is_complete_estimate": shap_res.is_complete_estimate,
            "within_time_budget": within_budget,
            "is_on_time_complete": is_on_time_complete,
            "completion_status": completion_status,
            "timeout_status": timeout_flag,
            "oom_status": shap_res.oom_status,
            "total_wall_clock_time": timing.total_wall_clock_time,
        }

    return metric_record, intervention_record, failure_record


def run_single_sample_trial(
    assets: LoadedSSPAssets,
    run_dir: Path,
    slice_name: str = "B1",
    methods: Sequence[str] = S1_METHODS,
    num_permutations: Optional[int] = None,
    seed: Optional[int] = None,
    batch_size: Optional[int] = None,
    per_sample_timeout_sec: Optional[float] = None,
    antithetic: Optional[bool] = None,
    top_m: Optional[int] = None,
    intervention_seed: Optional[int] = None,
    max_subsets_per_sample: Optional[int] = None,
    max_singletons: Optional[int] = None,
    joint_target_ratios: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run an isolated 1-sample trial on `sanity_rows[0]` using the exact same parameter resolver as S1."""
    require_s0_gate(run_dir, assets)
    row = assets.sanity_rows[0]
    eff_params = resolve_effective_execution_params(
        assets.fcfg,
        num_permutations=num_permutations,
        seed=seed,
        batch_size=batch_size,
        per_sample_timeout_sec=per_sample_timeout_sec,
        antithetic=antithetic,
        top_m=top_m,
        intervention_seed=intervention_seed,
        max_subsets_per_sample=max_subsets_per_sample,
        max_singletons=max_singletons,
        joint_target_ratios=joint_target_ratios,
    )

    _ = run_gpu_warmup(
        assets.model,
        assets.device,
        warmup_batches=int(eff_params["warmup_batches"]),
        batch_size=int(eff_params["batch_size"]),
    )

    shared_b1_int = None
    if slice_name == "B1":
        int_cfg = eff_params["interventions"]
        layer_b1, _ = _resolve_slice_layer(assets, "B1")
        ob = encode_single_row(assets.tokenizer, row, assets.base_cfg, assets.device)
        rb, pinfo = build_mask_reference_batch(ob, assets.tokenizer)
        dual = capture_dual_layer_activations(assets.model, ob, rb, [layer_b1])
        ext = get_bert_extended_attention_mask(
            assets.model, dual.attention_mask, dtype=dual.h_orig[layer_b1].dtype
        )
        subs = sample_content_position_subsets(
            pinfo[0]["content_positions"],
            sample_id=row["sample_id"],
            seed=int(int_cfg["seed"]),
            max_subsets=int(int_cfg["max_subsets_per_sample"]),
            max_singletons=int(int_cfg["max_singletons"]),
            joint_ratios=tuple(float(x) for x in int_cfg["joint_target_ratios"]),
        )
        shared_b1_int = compute_true_position_intervention_effects(
            dual.h_orig[layer_b1],
            dual.h_ref[layer_b1],
            dual.original_margin,
            subs,
            lambda bh: forward_b1_from_hook(assets.model, bh, ext, dual.target_class, upstream_layer=layer_b1),
            batch_size=int(eff_params["batch_size"]),
        )

    trial_rows = []
    for m_name in methods:
        rec, _, _ = _run_one_method_on_sample(
            assets=assets,
            row=row,
            slice_name=slice_name,
            method_name=m_name,
            eff_params=eff_params,
            attempt_id=f"trial__{uuid4().hex[:8]}",
            attempt_number=1,
            shared_b1_interventions=shared_b1_int,
        )
        trial_rows.append(rec)

    out = {
        "stage": "single_sample_trial",
        "schema_version": SSP_SCHEMA_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "slice": slice_name,
        "sample_id": row["sample_id"],
        "split": "sanity_0",
        "effective_execution_params": eff_params,
        "results": trial_rows,
    }
    write_json(run_dir / f"trial_single_sample_{slice_name}.json", out)
    return out


def run_s1_stage(
    assets: LoadedSSPAssets,
    run_dir: Path,
    slices: Sequence[str] = ("A", "B1"),
    methods: Sequence[str] = S1_METHODS,
    num_permutations: Optional[int] = None,
    seed: Optional[int] = None,
    batch_size: Optional[int] = None,
    per_sample_timeout_sec: Optional[float] = None,
    antithetic: Optional[bool] = None,
    top_m: Optional[int] = None,
    intervention_seed: Optional[int] = None,
    max_subsets_per_sample: Optional[int] = None,
    max_singletons: Optional[int] = None,
    joint_target_ratios: Optional[Sequence[float]] = None,
    retry_failed: bool = False,
    clock_fn: ClockFn = time.perf_counter,
) -> Dict[str, Any]:
    """Execute Stage S1 cost & preliminary intervention benchmark with immutable attempt history & budget accounting."""
    require_s0_gate(run_dir, assets)
    fcfg = assets.fcfg
    eff_params = resolve_effective_execution_params(
        fcfg,
        num_permutations=num_permutations,
        seed=seed,
        batch_size=batch_size,
        per_sample_timeout_sec=per_sample_timeout_sec,
        antithetic=antithetic,
        top_m=top_m,
        intervention_seed=intervention_seed,
        max_subsets_per_sample=max_subsets_per_sample,
        max_singletons=max_singletons,
        joint_target_ratios=joint_target_ratios,
    )
    total_budget_sec = float(eff_params["s1_total_budget_gpu_hours"]) * 3600.0
    m_perms = int(eff_params["num_permutations"])
    run_seed = int(eff_params["shapley_seed"])
    bs = int(eff_params["batch_size"])

    for sl in slices:
        if sl not in VALID_SLICES:
            raise ValueError(f"Stage S1 only permits slices {VALID_SLICES}, got {sl!r}")
    canon_methods = [canonical_method_name(m) for m in methods]
    for m_c in canon_methods:
        if m_c not in S1_METHODS:
            raise ValueError(f"Unsupported S1 method {m_c!r}; allowed: {S1_METHODS}")

    backend = "fixture" if assets.model_metadata["fixture"] else "hf"
    env_meta = collect_environment_metadata(
        assets.device, backend=backend, compute_dtype=str(eff_params["compute_dtype"])
    )
    env_sha = env_meta["environment_fingerprint_sha256"]

    strat_cfg = fcfg["data"]["stratification"]
    strat_preview = select_stratified_dev_samples(
        dev_rows=assets.dev_rows,
        tokenizer=assets.tokenizer,
        base_cfg=assets.base_cfg,
        seed=int(eff_params["data_seed"]),
        num_quartiles=int(strat_cfg["num_quartiles"]),
        pool_per_quartile=int(strat_cfg["dev_pool_per_quartile"]),
        s1_per_quartile=int(strat_cfg["s1_timing_per_quartile"]),
    )
    sample_sha = sample_manifest_fingerprint(
        assets.sanity_rows, strat_preview["s1_timing_rows"], strat_preview["dev_pool_32_rows"]
    )
    exec_spec = _build_s1_execution_spec(
        assets=assets, eff_params=eff_params, sample_sha=sample_sha, env_meta=env_meta
    )
    exec_spec_sha = canonical_hash(exec_spec)

    session_id = f"sess_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    session_start_utc = _utc_now_iso()
    session_path = run_dir / "sessions" / f"{session_id}.json"

    with run_dir_write_lock(run_dir):
        strat, _, _ = _initialize_or_verify_run_files(run_dir, assets, s1_execution_spec=exec_spec)
        s1_rows = strat["s1_timing_rows"]
        allowed_sids = {str(r["sample_id"]) for r in s1_rows}

        hist = _load_attempt_history(
            run_dir,
            expected_run_id=run_dir.name,
            expected_exec_spec_sha=exec_spec_sha,
            expected_env_sha=env_sha,
        )
        if hist["unresolved_attempts"]:
            bad_ids = [r["attempt_id"] for r in hist["unresolved_attempts"]]
            raise RuntimeError(
                f"Detected {len(bad_ids)} unresolved in_progress attempt(s) in {run_dir / 'attempt_history'} "
                f"(likely caused by kill -9 / power loss): {bad_ids}. "
                "Silent zero-time recovery is forbidden; inspect the interrupted directory or start a new --run-id."
            )

        committed_tasks = _load_committed_tasks(
            run_dir,
            expected_run_id=run_dir.name,
            expected_exec_spec_sha=exec_spec_sha,
            expected_env_sha=env_sha,
            expected_sample_sha=sample_sha,
            allowed_sample_ids=allowed_sids,
            recover_from_history=hist["latest_closed_task_envelopes"],
        )
        # Sync any crash-recovered task pointers before starting new work
        for k, env in committed_tasks.items():
            tf = run_dir / "tasks" / _task_filename(k[0], k[1], k[2])
            if not tf.is_file():
                write_json(tf, env)

        attempt_counts = dict(hist["attempt_counts_by_key"])
        for k, env in committed_tasks.items():
            attempt_counts[k] = max(attempt_counts.get(k, 0), int(env.get("attempt_number", 1)))

        cumulative_gpu_sec = float(hist["total_budget_elapsed_sec"])
        state_path = run_dir / "run_state.json"
        run_state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
        budget_exhausted = bool(run_state.get("budget_exhausted", False) or cumulative_gpu_sec >= total_budget_sec)
        budget_skip_failures: List[Dict[str, Any]] = list(run_state.get("unexecuted_budget_failures", []))
        budget_skip_keys = {
            (str(r["experiment_slice"]), str(r["sample_id"]), canonical_method_name(str(r["method"])))
            for r in budget_skip_failures
        }

        warmup_info = run_gpu_warmup(
            assets.model,
            assets.device,
            warmup_batches=int(eff_params["warmup_batches"]),
            batch_size=bs,
        )

        newly_executed = 0
        skipped_existing = 0
        retried_tasks = 0
        failed_in_session = 0
        session_task_elapsed = 0.0
        session_shared_int_elapsed = 0.0
        session_status = "running"

        def _persist_session(status_val: str) -> Dict[str, Any]:
            sess_payload = {
                "schema_version": SSP_SCHEMA_VERSION,
                "session_id": session_id,
                "run_id": run_dir.name,
                "execution_spec_sha256": exec_spec_sha,
                "environment": env_meta,
                "requested_slices": list(slices),
                "requested_methods": list(canon_methods),
                "retry_failed": bool(retry_failed),
                "start_time_utc": session_start_utc,
                "end_time_utc": None if status_val == "running" else _utc_now_iso(),
                "warmup": warmup_info,
                "newly_executed": int(newly_executed),
                "skipped_existing": int(skipped_existing),
                "retried_tasks": int(retried_tasks),
                "failed_tasks": int(failed_in_session),
                "session_task_elapsed_sec": float(session_task_elapsed),
                "session_shared_intervention_sec": float(session_shared_int_elapsed),
                "session_budget_elapsed_sec": float(session_task_elapsed + session_shared_int_elapsed),
                "cumulative_budget_elapsed_sec": float(cumulative_gpu_sec),
                "total_budget_sec": float(total_budget_sec),
                "budget_exhausted": bool(budget_exhausted),
                "status": status_val,
            }
            write_json(session_path, sess_payload)
            return sess_payload

        def _record_budget_skip(sl_n: str, row_d: Dict[str, Any], m_c: str, att_n: int) -> None:
            key_s = (sl_n, str(row_d["sample_id"]), m_c)
            if key_s not in budget_skip_keys:
                budget_skip_keys.add(key_s)
                budget_skip_failures.append(
                    {
                        "schema_version": SSP_SCHEMA_VERSION,
                        "timestamp_utc": _utc_now_iso(),
                        "session_id": session_id,
                        "experiment_slice": sl_n,
                        "sample_id": row_d["sample_id"],
                        "method": m_c,
                        "attempt_number": att_n,
                        "seed": run_seed,
                        "requested_permutations": m_perms,
                        "completion_status": "unexecuted_budget_exhausted",
                        "cumulative_elapsed_sec": float(cumulative_gpu_sec),
                        "budget_sec": float(total_budget_sec),
                    }
                )

        _persist_session("running")

        try:
            for sl in slices:
                for row in s1_rows:
                    sid_str = str(row["sample_id"])
                    pending_methods: List[Tuple[str, int, bool]] = []

                    for m_c in canon_methods:
                        t_key = (sl, sid_str, m_c)
                        if t_key not in committed_tasks:
                            next_att = attempt_counts.get(t_key, 0) + 1
                            pending_methods.append((m_c, next_att, next_att > 1))
                            continue
                        prev_env = committed_tasks[t_key]
                        prev_status = str(prev_env.get("completion_status", ""))
                        if prev_status == "completed_on_time":
                            skipped_existing += 1
                            continue
                        if prev_status in ("exception", "interrupted") or retry_failed:
                            next_att = max(attempt_counts.get(t_key, 0), int(prev_env.get("attempt_number", 1))) + 1
                            pending_methods.append((m_c, next_att, True))
                        else:
                            skipped_existing += 1

                    if not pending_methods:
                        continue

                    # Check total S1 GPU budget BEFORE running shared B1 interventions for this sentence!
                    if cumulative_gpu_sec >= total_budget_sec:
                        budget_exhausted = True
                        for m_c, att_no, _ in pending_methods:
                            _record_budget_skip(sl, row, m_c, att_no)
                        continue

                    shared_b1_int: Optional[List[Dict[str, Any]]] = None
                    intervention_eval_sec = 0.0
                    if sl == "B1":
                        shared_cache_path = run_dir / "shared_interventions" / _shared_intervention_filename(sid_str)
                        if shared_cache_path.is_file():
                            cached_sh = json.loads(shared_cache_path.read_text(encoding="utf-8"))
                            if (
                                str(cached_sh.get("schema_version")) == SSP_SCHEMA_VERSION
                                and cached_sh.get("run_id") == run_dir.name
                                and cached_sh.get("execution_spec_sha256") == exec_spec_sha
                                and cached_sh.get("sample_manifest_sha256") == sample_sha
                            ):
                                shared_b1_int = cached_sh["interventions"]
                            else:
                                raise RuntimeError(
                                    f"Cached shared B1 intervention {shared_cache_path} failed provenance verification."
                                )
                        else:
                            sh_aid = f"{session_id}__shared__{uuid4().hex[:8]}"
                            sh_hist_path = run_dir / "attempt_history" / _attempt_filename(
                                "shared_intervention", "B1", sid_str, "shared_b1", sh_aid
                            )
                            sh_start_utc = _utc_now_iso()
                            sh_rec = {
                                "schema_version": SSP_SCHEMA_VERSION,
                                "run_id": run_dir.name,
                                "task_key": f"B1::{sid_str}::shared_b1",
                                "experiment_slice": "B1",
                                "sample_id": row["sample_id"],
                                "method": "shared_b1",
                                "attempt_id": sh_aid,
                                "attempt_number": 1,
                                "session_id": session_id,
                                "is_shared_intervention": True,
                                "execution_spec_sha256": exec_spec_sha,
                                "environment_fingerprint_sha256": env_sha,
                                "start_time_utc": sh_start_utc,
                                "end_time_utc": None,
                                "elapsed_sec": None,
                                "status": "in_progress",
                                "exception_type": None,
                                "exception_message": None,
                            }
                            write_json(sh_hist_path, sh_rec)
                            _safe_cuda_sync(assets.device)
                            t_int0 = float(clock_fn())
                            try:
                                int_cfg = eff_params["interventions"]
                                layer_b1, _ = _resolve_slice_layer(assets, "B1")
                                ob = encode_single_row(assets.tokenizer, row, assets.base_cfg, assets.device)
                                rb, pinfo = build_mask_reference_batch(ob, assets.tokenizer)
                                dual = capture_dual_layer_activations(assets.model, ob, rb, [layer_b1])
                                ext = get_bert_extended_attention_mask(
                                    assets.model, dual.attention_mask, dtype=dual.h_orig[layer_b1].dtype
                                )
                                subs = sample_content_position_subsets(
                                    pinfo[0]["content_positions"],
                                    sample_id=row["sample_id"],
                                    seed=int(int_cfg["seed"]),
                                    max_subsets=int(int_cfg["max_subsets_per_sample"]),
                                    max_singletons=int(int_cfg["max_singletons"]),
                                    joint_ratios=tuple(float(x) for x in int_cfg["joint_target_ratios"]),
                                )
                                shared_b1_int = compute_true_position_intervention_effects(
                                    dual.h_orig[layer_b1],
                                    dual.h_ref[layer_b1],
                                    dual.original_margin,
                                    subs,
                                    lambda bh: forward_b1_from_hook(
                                        assets.model, bh, ext, dual.target_class, upstream_layer=layer_b1
                                    ),
                                    batch_size=bs,
                                )
                                _safe_cuda_sync(assets.device)
                                intervention_eval_sec = max(0.0, float(clock_fn() - t_int0))
                                write_json(
                                    shared_cache_path,
                                    {
                                        "schema_version": SSP_SCHEMA_VERSION,
                                        "run_id": run_dir.name,
                                        "execution_spec_sha256": exec_spec_sha,
                                        "sample_manifest_sha256": sample_sha,
                                        "sample_id": row["sample_id"],
                                        "attempt_id": sh_aid,
                                        "elapsed_sec": intervention_eval_sec,
                                        "interventions": shared_b1_int,
                                    },
                                )
                                sh_rec.update(
                                    {
                                        "status": "completed",
                                        "end_time_utc": _utc_now_iso(),
                                        "elapsed_sec": intervention_eval_sec,
                                        "result_ref": shared_cache_path.name,
                                    }
                                )
                                write_json(sh_hist_path, sh_rec)
                                session_shared_int_elapsed += intervention_eval_sec
                                cumulative_gpu_sec += intervention_eval_sec
                            except BaseException as exc:
                                _safe_cuda_sync(assets.device)
                                fail_sec = max(0.0, float(clock_fn() - t_int0))
                                sh_rec.update(
                                    {
                                        "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "exception",
                                        "end_time_utc": _utc_now_iso(),
                                        "elapsed_sec": fail_sec,
                                        "exception_type": type(exc).__name__,
                                        "exception_message": str(exc),
                                    }
                                )
                                write_json(sh_hist_path, sh_rec)
                                session_shared_int_elapsed += fail_sec
                                cumulative_gpu_sec += fail_sec
                                raise

                    for m_canon, att_no, is_retry in pending_methods:
                        if cumulative_gpu_sec >= total_budget_sec:
                            budget_exhausted = True
                            _record_budget_skip(sl, row, m_canon, att_no)
                            continue

                        t_key = (sl, sid_str, m_canon)
                        task_file = run_dir / "tasks" / _task_filename(sl, sid_str, m_canon)
                        if is_retry and t_key in committed_tasks:
                            prev_env = committed_tasks[t_key]
                            prev_att = int(prev_env.get("attempt_number", 1))
                            arch_name = _task_filename(sl, sid_str, m_canon).replace(".json", f"__attempt{prev_att}.json")
                            write_json(run_dir / "tasks_archive" / arch_name, prev_env)
                            retried_tasks += 1

                        att_id = f"{session_id}__att{att_no:03d}__{uuid4().hex[:8]}"
                        hist_path = run_dir / "attempt_history" / _attempt_filename(
                            "task", sl, sid_str, m_canon, att_id
                        )
                        att_rec: Dict[str, Any] = {
                            "schema_version": SSP_SCHEMA_VERSION,
                            "run_id": run_dir.name,
                            "task_key": f"{sl}::{sid_str}::{m_canon}",
                            "experiment_slice": sl,
                            "sample_id": row["sample_id"],
                            "method": m_canon,
                            "attempt_id": att_id,
                            "attempt_number": int(att_no),
                            "session_id": session_id,
                            "is_shared_intervention": False,
                            "execution_spec_sha256": exec_spec_sha,
                            "environment_fingerprint_sha256": env_sha,
                            "sample_manifest_sha256": sample_sha,
                            "start_time_utc": _utc_now_iso(),
                            "end_time_utc": None,
                            "elapsed_sec": None,
                            "status": "in_progress",
                            "timeout_status": None,
                            "oom_status": None,
                            "exception_type": None,
                            "exception_message": None,
                            "result_ref": task_file.name,
                            "task_envelope": None,
                        }
                        write_json(hist_path, att_rec)
                        attempt_counts[t_key] = int(att_no)

                        _safe_cuda_sync(assets.device)
                        outer_t0 = float(clock_fn())
                        try:
                            m_rec, int_rec, fail_rec = _run_one_method_on_sample(
                                assets=assets,
                                row=row,
                                slice_name=sl,
                                method_name=m_canon,
                                eff_params=eff_params,
                                attempt_id=att_id,
                                attempt_number=att_no,
                                shared_b1_interventions=shared_b1_int,
                                clock_fn=clock_fn,
                            )
                            _safe_cuda_sync(assets.device)
                            outer_elapsed = max(0.0, float(clock_fn() - outer_t0))
                            billed_sec = max(float(m_rec["total_wall_clock_time"]), outer_elapsed)
                            m_rec["shared_intervention_eval_sec_uncounted"] = float(intervention_eval_sec)
                            m_rec["outer_attempt_elapsed_sec"] = float(billed_sec)

                            task_envelope = {
                                "schema_version": SSP_SCHEMA_VERSION,
                                "run_id": run_dir.name,
                                "session_id": session_id,
                                "attempt_id": att_id,
                                "attempt_number": int(att_no),
                                "execution_spec_sha256": exec_spec_sha,
                                "environment_fingerprint_sha256": env_sha,
                                "sample_manifest_sha256": sample_sha,
                                "experiment_slice": sl,
                                "sample_id": row["sample_id"],
                                "method": m_canon,
                                "completion_status": m_rec["completion_status"],
                                "elapsed_sec": float(billed_sec),
                                "metric": m_rec,
                                "intervention": int_rec,
                                "failure": fail_rec,
                            }
                            # Commit immutable attempt history FIRST (with embedded envelope for crash recovery),
                            # then update the latest task pointer atomically.
                            att_rec.update(
                                {
                                    "status": m_rec["completion_status"],
                                    "end_time_utc": _utc_now_iso(),
                                    "elapsed_sec": float(billed_sec),
                                    "timeout_status": bool(m_rec["timeout_status"]),
                                    "oom_status": bool(m_rec["oom_status"]),
                                    "task_envelope": task_envelope,
                                }
                            )
                            write_json(hist_path, att_rec)
                            write_json(task_file, task_envelope)
                            committed_tasks[t_key] = task_envelope
                            session_task_elapsed += float(billed_sec)
                            cumulative_gpu_sec += float(billed_sec)
                            newly_executed += 1
                            if not bool(m_rec["is_on_time_complete"]):
                                failed_in_session += 1
                        except BaseException as exc:
                            _safe_cuda_sync(assets.device)
                            fail_elapsed = max(0.0, float(clock_fn() - outer_t0))
                            exc_status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "exception"
                            exc_fail = {
                                "schema_version": SSP_SCHEMA_VERSION,
                                "timestamp_utc": _utc_now_iso(),
                                "session_id": session_id,
                                "attempt_id": att_id,
                                "experiment_slice": sl,
                                "sample_id": row["sample_id"],
                                "method": m_canon,
                                "attempt_number": int(att_no),
                                "seed": run_seed,
                                "requested_permutations": m_perms,
                                "completion_status": exc_status,
                                "elapsed_sec": float(fail_elapsed),
                                "error_type": type(exc).__name__,
                                "error_message": str(exc),
                            }
                            exc_envelope = {
                                "schema_version": SSP_SCHEMA_VERSION,
                                "run_id": run_dir.name,
                                "session_id": session_id,
                                "attempt_id": att_id,
                                "attempt_number": int(att_no),
                                "execution_spec_sha256": exec_spec_sha,
                                "environment_fingerprint_sha256": env_sha,
                                "sample_manifest_sha256": sample_sha,
                                "experiment_slice": sl,
                                "sample_id": row["sample_id"],
                                "method": m_canon,
                                "completion_status": exc_status,
                                "elapsed_sec": float(fail_elapsed),
                                "metric": None,
                                "intervention": None,
                                "failure": exc_fail,
                            }
                            att_rec.update(
                                {
                                    "status": exc_status,
                                    "end_time_utc": _utc_now_iso(),
                                    "elapsed_sec": float(fail_elapsed),
                                    "exception_type": type(exc).__name__,
                                    "exception_message": str(exc),
                                    "task_envelope": exc_envelope,
                                }
                            )
                            try:
                                write_json(hist_path, att_rec)
                                write_json(task_file, exc_envelope)
                                session_task_elapsed += float(fail_elapsed)
                                cumulative_gpu_sec += float(fail_elapsed)
                                failed_in_session += 1
                                write_json(
                                    state_path,
                                    {
                                        "schema_version": SSP_SCHEMA_VERSION,
                                        "run_id": run_dir.name,
                                        "budget_exhausted": bool(budget_exhausted or cumulative_gpu_sec >= total_budget_sec),
                                        "unexecuted_budget_failures": budget_skip_failures,
                                    },
                                )
                                _persist_session("interrupted" if exc_status == "interrupted" else "error")
                                materialize_run_tables_from_tasks(run_dir, extra_failures=budget_skip_failures)
                                summarize_s1_run(run_dir, fcfg, write_artifacts=True, _lock_held=True)
                            except Exception:
                                pass
                            raise

            session_status = "completed"
        finally:
            if session_status == "running":
                # Caught only if an exception occurred outside the inner task handler (e.g. shared intervention)
                try:
                    write_json(
                        state_path,
                        {
                            "schema_version": SSP_SCHEMA_VERSION,
                            "run_id": run_dir.name,
                            "budget_exhausted": bool(budget_exhausted or cumulative_gpu_sec >= total_budget_sec),
                            "unexecuted_budget_failures": budget_skip_failures,
                        },
                    )
                    _persist_session("error")
                    materialize_run_tables_from_tasks(run_dir, extra_failures=budget_skip_failures)
                    summarize_s1_run(run_dir, fcfg, write_artifacts=True, _lock_held=True)
                except Exception:
                    pass

        if cumulative_gpu_sec >= total_budget_sec:
            budget_exhausted = True
        write_json(
            state_path,
            {
                "schema_version": SSP_SCHEMA_VERSION,
                "run_id": run_dir.name,
                "budget_exhausted": bool(budget_exhausted),
                "unexecuted_budget_failures": budget_skip_failures,
            },
        )
        _persist_session("completed")
        materialize_run_tables_from_tasks(run_dir, extra_failures=budget_skip_failures)
        summary = summarize_s1_run(run_dir, fcfg, write_artifacts=True, _lock_held=True)
        return summary


def _load_sessions(run_dir: Path) -> List[Dict[str, Any]]:
    sess_dir = run_dir / "sessions"
    if not sess_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for fp in sorted(sess_dir.glob("*.json")):
        if ".tmp-" in fp.name:
            continue
        out.append(json.loads(fp.read_text(encoding="utf-8")))
    out.sort(key=lambda s: str(s.get("start_time_utc", "")))
    return out


def _aggregate_method_slice_matrix(
    slice_name: str,
    method_name: str,
    planned_sample_ids: Sequence[str],
    committed_tasks: Dict[Tuple[str, str, str], Dict[str, Any]],
    unresolved_keys: set[Tuple[str, str, str]],
    budget_exhausted: bool,
    budget_skip_keys: set[Tuple[str, str, str]],
    was_requested: bool,
    attempt_elapsed_by_key: Dict[Tuple[str, str, str], float],
) -> Dict[str, Any]:
    """Build exact mutually-exclusive status accounting for all planned samples of one `(slice, method)`."""
    planned = max(1, len(planned_sample_ids))
    status_counts: Dict[str, int] = {
        "completed_on_time": 0,
        "completed_over_budget": 0,
        "timeout_partial": 0,
        "over_budget_zero_perm": 0,
        "oom_failed": 0,
        "exception": 0,
        "interrupted_unresolved": 0,
        "unexecuted_budget_exhausted": 0,
        "pending_not_requested": 0,
    }
    metrics_rows: List[Dict[str, Any]] = []
    on_time_rows: List[Dict[str, Any]] = []
    total_attempt_sec = 0.0

    for sid in planned_sample_ids:
        t_key = (slice_name, str(sid), method_name)
        total_attempt_sec += float(attempt_elapsed_by_key.get(t_key, 0.0))

        if t_key in unresolved_keys:
            status_counts["interrupted_unresolved"] += 1
            continue

        env = committed_tasks.get(t_key)
        if env is not None:
            st = str(env.get("completion_status", ""))
            if st == "interrupted":
                status_counts["interrupted_unresolved"] += 1
            elif st in status_counts:
                status_counts[st] += 1
            else:
                status_counts["exception"] += 1

            m_rec = env.get("metric")
            if isinstance(m_rec, dict):
                metrics_rows.append(m_rec)
                if bool(m_rec.get("is_on_time_complete")):
                    on_time_rows.append(m_rec)
            continue

        if budget_exhausted or t_key in budget_skip_keys:
            status_counts["unexecuted_budget_exhausted"] += 1
        elif was_requested:
            status_counts["pending_not_requested"] += 1
        else:
            status_counts["pending_not_requested"] += 1

    attempted = sum(status_counts[k] for k in ATTEMPTED_STATUSES)
    unexecuted = status_counts["unexecuted_budget_exhausted"] + status_counts["pending_not_requested"]
    n_on_time = status_counts["completed_on_time"]
    n_math_complete = status_counts["completed_on_time"] + status_counts["completed_over_budget"]
    n_over_budget_total = (
        status_counts["completed_over_budget"]
        + status_counts["timeout_partial"]
        + status_counts["over_budget_zero_perm"]
    )
    n_failed = (
        status_counts["oom_failed"]
        + status_counts["exception"]
        + status_counts["interrupted_unresolved"]
    )

    all_times = (
        np.array([float(r["total_wall_clock_time"]) for r in metrics_rows], dtype=np.float64)
        if metrics_rows
        else np.array([])
    )
    on_time_times = (
        np.array([float(r["total_wall_clock_time"]) for r in on_time_rows], dtype=np.float64)
        if on_time_rows
        else np.array([])
    )
    ms_1k_fwd = np.array(
        [
            float(r["ms_per_1000_states_local_forward"])
            for r in metrics_rows
            if r.get("ms_per_1000_states_local_forward") is not None
        ],
        dtype=np.float64,
    )
    ms_1k_wall = np.array(
        [
            float(r["ms_per_1000_states_total_wall"])
            for r in metrics_rows
            if r.get("ms_per_1000_states_total_wall") is not None
        ],
        dtype=np.float64,
    )
    players = np.array([int(r["number_of_players"]) for r in metrics_rows], dtype=np.float64) if metrics_rows else np.array([])
    peaks = [float(r["gpu_peak_memory_mb"]) for r in metrics_rows if r.get("gpu_peak_memory_mb") is not None]
    oom_retries_total = sum(int(r.get("oom_retry_count", 0)) for r in metrics_rows)

    joint_maes = [float(r["b1_joint_intervention_mae"]) for r in on_time_rows if r.get("b1_joint_intervention_mae") is not None]
    single_maes = [float(r["b1_single_intervention_mae"]) for r in on_time_rows if r.get("b1_single_intervention_mae") is not None]
    feat_maes = [
        float(r["b1_joint_feature_only_mae_diagnostic"])
        for r in on_time_rows
        if r.get("b1_joint_feature_only_mae_diagnostic") is not None
    ]
    err_shares = [float(r["reconstruction_error_share"]) for r in on_time_rows if r.get("reconstruction_error_share") is not None]
    rem_shares = [float(r["screening_remainder_share"]) for r in on_time_rows if r.get("screening_remainder_share") is not None]
    cons_errs = [float(r["conservation_error"]) for r in metrics_rows if r.get("conservation_error") is not None]

    return {
        "planned_samples": planned,
        "was_requested": bool(was_requested),
        "attempted_samples": int(attempted),
        "unexecuted_samples": int(unexecuted),
        "status_counts": status_counts,
        "on_time_completed_samples": int(n_on_time),
        "math_completed_samples": int(n_math_complete),
        "completed_over_budget_samples": int(status_counts["completed_over_budget"]),
        "partial_or_zero_timeout_samples": int(status_counts["timeout_partial"] + status_counts["over_budget_zero_perm"]),
        "over_budget_total_samples": int(n_over_budget_total),
        "failed_samples": int(n_failed),
        "exception_samples": int(status_counts["exception"]),
        "oom_failed_samples": int(status_counts["oom_failed"]),
        "interrupted_unresolved_samples": int(status_counts["interrupted_unresolved"]),
        "unexecuted_budget_exhausted_samples": int(status_counts["unexecuted_budget_exhausted"]),
        "pending_not_requested_samples": int(status_counts["pending_not_requested"]),
        "on_time_completion_rate": float(n_on_time / planned),
        "math_completion_rate": float(n_math_complete / planned),
        "completed_samples": int(n_on_time),
        "completion_rate": float(n_on_time / planned),
        "timeout_count": sum(1 for r in metrics_rows if r.get("timeout_status")),
        "oom_event_count": sum(1 for r in metrics_rows if r.get("oom_status")),
        "oom_fallback_count_total": int(oom_retries_total),
        "median_players": float(np.median(players)) if players.size else None,
        "min_players": int(players.min()) if players.size else None,
        "max_players": int(players.max()) if players.size else None,
        "median_wall_sec_on_time": float(np.median(on_time_times)) if on_time_times.size else None,
        "p90_wall_sec_on_time": float(np.quantile(on_time_times, 0.90)) if on_time_times.size else None,
        "median_wall_sec_all_attempted": float(np.median(all_times)) if all_times.size else None,
        "median_ms_per_1000_states_local_forward": float(np.median(ms_1k_fwd)) if ms_1k_fwd.size else None,
        "median_ms_per_1000_states_total_wall": float(np.median(ms_1k_wall)) if ms_1k_wall.size else None,
        "total_gpu_sec_all_attempts": float(total_attempt_sec),
        "total_gpu_sec": float(total_attempt_sec),
        "max_peak_gpu_mb": float(max(peaks)) if peaks else None,
        "max_conservation_error": float(max(cons_errs)) if cons_errs else None,
        "median_error_share": float(np.median(err_shares)) if err_shares else None,
        "p90_error_share": float(np.quantile(err_shares, 0.90)) if err_shares else None,
        "median_remainder_share": float(np.median(rem_shares)) if rem_shares else None,
        "b1_mean_joint_mae": float(np.mean(joint_maes)) if joint_maes else None,
        "b1_mean_single_mae": float(np.mean(single_maes)) if single_maes else None,
        "b1_mean_joint_feature_only_mae_diagnostic": float(np.mean(feat_maes)) if feat_maes else None,
    }


def _condition_signature(env: Dict[str, Any]) -> Tuple[Any, ...]:
    """Condition tuple required to match identically before two committed records may be paired."""
    rec = env["metric"]
    return (
        int(rec.get("requested_permutations", -1)),
        int(rec.get("seed", -1)),
        int(rec.get("initial_batch_size", -1)),
        rec.get("per_sample_timeout_sec"),
        rec.get("code_sha256"),
        env.get("execution_spec_sha256"),
        env.get("environment_fingerprint_sha256"),
    )


def _render_decision_markdown(summary: Dict[str, Any]) -> str:
    """Generate factual, strictly evidence-bound `decision.md` without overclaiming."""
    lines: List[str] = [
        "# SSP v1 (S0 & S1) 实验运行状态与初步判断",
        "",
        f"- **Run ID**: `{summary['run_id']}` (schema `{summary.get('schema_version', SSP_SCHEMA_VERSION)}`)",
        f"- **更新时间 (UTC)**: `{summary['timestamp_utc']}`",
        f"- **运行后端**: `{summary.get('backend', 'unknown')}` | **SAE 权重集**: `{summary.get('sae_set', 'unknown')}`",
        f"- **Preflight 单元测试门控**: `{'PASSED' if summary.get('preflight_passed') else 'NOT_PASSED / MISSING'}`",
        f"- **S0 数学与系统门控**: `{'PASSED' if summary.get('s0_passed') else 'NOT_PASSED / BLOCKED'}` (status=`{summary.get('s0_status')}`)",
        f"- **计划冻结 S1 样本数**: `{summary.get('planned_s1_samples', 8)}`（完整计划 `2 切面 x 4 方法 x {summary.get('planned_s1_samples', 8)} 句 = {2 * 4 * int(summary.get('planned_s1_samples', 8))}` 个逻辑任务）",
    ]
    bud = summary.get("budget_accounting", {})
    lines.append(
        f"- **累计预算消耗（含所有尝试与共享干预）**: `{bud.get('total_budget_elapsed_sec', 0.0):.2f}s / {bud.get('total_budget_sec', 7200.0):.1f}s` "
        f"(任务尝试 `{bud.get('task_attempts_elapsed_sec', 0.0):.2f}s` + 共享干预 `{bud.get('shared_intervention_elapsed_sec', 0.0):.2f}s`, "
        f"`budget_exhausted={summary.get('budget_exhausted', False)}`)"
    )
    if summary.get("has_unresolved_attempts"):
        lines.append(
            f"- **[WARNING] 未闭合中断尝试**: 检测到 `{summary.get('unresolved_attempt_count', 0)}` 条未闭合尝试，禁止静默按零耗时续跑。"
        )
    lines.append("")

    if not summary.get("s0_passed"):
        lines.extend(
            [
                "## 当前结论：`PENDING / BLOCKED_AT_S0`",
                "",
                "Preflight 或 S0 数学、局部前向等价与系统确定性检查尚未通过（或正在运行/发生异常），按研究方案硬条件禁止输出 S1 正式结论。",
            ]
        )
        return "\n".join(lines) + "\n"

    by_slice = summary.get("s1_aggregates", {})
    total_attempted = sum(
        agg["attempted_samples"]
        for sl_map in by_slice.values()
        for agg in sl_map.values()
    )
    if total_attempted == 0 and not summary.get("budget_exhausted"):
        lines.extend(
            [
                "## 当前结论：`S0_PASSED_S1_PENDING`",
                "",
                "Preflight 与 S0 全部 22 项检查已通过；S1（冻结 8 句成本与共同干预预试）尚未开始执行。",
            ]
        )
        return "\n".join(lines) + "\n"

    for sl_name in VALID_SLICES:
        sl_data = by_slice.get(sl_name, {})
        lines.append(f"## 实验切面 {sl_name} 实测汇总（固定计划分母 = {summary.get('planned_s1_samples', 8)}）")
        lines.append("")
        lines.append(
            "| 方法 | 按时/计划 (率) | 数学完成/计划 | 尝试/预算未跑/待跑/异常失败 | 中位玩家数 | 按时中位耗时(s) | 千状态前向(ms) | 峰值显存(MiB) | 误差份额 | 遗漏份额 | B1 联合 MAE |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m_name in S1_METHODS:
            agg = sl_data.get(m_name)
            if not agg:
                continue
            comp_str = f"{agg['on_time_completed_samples']}/{agg['planned_samples']} ({100.0 * agg['on_time_completion_rate']:.1f}%)"
            math_str = f"{agg['math_completed_samples']}/{agg['planned_samples']}"
            acct_str = (
                f"{agg['attempted_samples']}/{agg['unexecuted_budget_exhausted_samples']}/"
                f"{agg['pending_not_requested_samples']}/{agg['failed_samples']}"
            )
            mp = f"{agg['median_players']:.1f}" if agg["median_players"] is not None else "NA"
            mt = f"{agg['median_wall_sec_on_time']:.3f}" if agg["median_wall_sec_on_time"] is not None else "NA"
            ms1k = (
                f"{agg['median_ms_per_1000_states_local_forward']:.2f}"
                if agg["median_ms_per_1000_states_local_forward"] is not None
                else "NA"
            )
            mem = f"{agg['max_peak_gpu_mb']:.1f}" if agg["max_peak_gpu_mb"] is not None else "NA"
            es = f"{agg['median_error_share']:.4f}" if agg["median_error_share"] is not None else "NA"
            rs = f"{agg['median_remainder_share']:.4f}" if agg["median_remainder_share"] is not None else "NA"
            jmae = (
                f"{agg['b1_mean_joint_mae']:.4f}"
                if agg["b1_mean_joint_mae"] is not None
                else ("NA (A不适用)" if sl_name == "A" else "NA")
            )
            lines.append(
                f"| `{m_name}` | {comp_str} | {math_str} | {acct_str} | {mp} | {mt} | {ms1k} | {mem} | {es} | {rs} | {jmae} |"
            )
        lines.append("")

    paired = summary.get("b1_paired_comparisons", {})
    if paired:
        lines.append("## B1 同条件按时完成配对统计")
        lines.append("")
        for k, v in paired.items():
            lines.append(f"- **{k}**: `{json.dumps(v, ensure_ascii=False)}`")
            if v.get("selection_bias_warning"):
                lines.append(
                    f"  - **[选择偏差提示]**: 有效配对数 `{v['valid_pairs']}/{v['planned_pairs']}` 少于计划样本数，可能因较长句子超时被排除，禁止仅凭剩余短句宣布总体加速成立。"
                )
        lines.append("")

    lines.extend(
        [
            "## 阶段边界与禁止越界声明",
            "",
            "1. 本报告仅覆盖 **S0 正确性门控** 与 **S1（冻结 8 句，M=4 单种子）初步工程成本可行性预试**。",
            "2. **阶段计时不可直接相加**：`total_wall_clock_time` 是唯一权威端到端耗时；CUDA Event 阶段时间与 `sync_wait_time` 存在并行重叠。",
            "3. 实验 A 仅有单一 `[CLS]` 干预位置，整行替换退化为守恒，**严禁使用 A 的干预误差对不同坐标系排忠实度名次**。",
            "4. M=4 单种子预试仅用于成本摸底，**不证明 12 层完整 SSP 可行、不证明同估计误差下达到相同加速、不证明 SAE 单义性，也不证明最终 Token 归因优于 OP-SAE 或 AttnLRP**。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_s1_summary(
    run_dir: Path,
    fcfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Pure READ-ONLY summary computation from persisted artifacts on disk (writes NOTHING; works offline on CPU)."""
    ctx = _extract_run_validation_context(run_dir)
    manifest = ctx["manifest"]
    sample_ids_data = ctx["sample_ids_data"]
    checks = json.loads((run_dir / "checks.json").read_text(encoding="utf-8")) if (run_dir / "checks.json").is_file() else {}
    preflight = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8")) if (run_dir / "preflight.json").is_file() else {}
    run_state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8")) if (run_dir / "run_state.json").is_file() else {}
    sessions = _load_sessions(run_dir)

    s1_sample_entries = sample_ids_data.get("s1_timing_8", [])
    if s1_sample_entries:
        planned_sample_ids = [str(r["sample_id"]) for r in s1_sample_entries]
    else:
        strat_cfg = fcfg["data"]["stratification"]
        n_plan = int(strat_cfg["num_quartiles"]) * int(strat_cfg["s1_timing_per_quartile"])
        planned_sample_ids = [f"planned_{i}" for i in range(n_plan)]
    planned_s1 = len(planned_sample_ids)

    hist = _load_attempt_history(
        run_dir,
        expected_run_id=run_dir.name,
        expected_exec_spec_sha=ctx["exec_spec_sha"],
        expected_env_sha=ctx["env_sha"],
    )
    committed_tasks = _load_committed_tasks(
        run_dir,
        expected_run_id=run_dir.name,
        expected_exec_spec_sha=ctx["exec_spec_sha"],
        expected_env_sha=ctx["env_sha"],
        expected_sample_sha=ctx["sample_sha"],
        allowed_sample_ids=ctx["allowed_sample_ids"],
        recover_from_history=hist["latest_closed_task_envelopes"],
    )

    unresolved_keys: set[Tuple[str, str, str]] = set()
    attempt_elapsed_by_key: Dict[Tuple[str, str, str], float] = {}
    for rec in hist["attempts"]:
        if bool(rec.get("is_shared_intervention")):
            continue
        k = (str(rec["experiment_slice"]), str(rec["sample_id"]), canonical_method_name(str(rec["method"])))
        if rec.get("status") == "in_progress":
            unresolved_keys.add(k)
        elif rec.get("elapsed_sec") is not None:
            attempt_elapsed_by_key[k] = attempt_elapsed_by_key.get(k, 0.0) + float(rec["elapsed_sec"])

    total_budget_sec = float(
        (manifest.get("s1_execution_spec") or {}).get(
            "s1_total_budget_gpu_hours", fcfg["runtime"]["s1_total_budget_gpu_hours"]
        )
    ) * 3600.0
    cum_budget_sec = float(hist["total_budget_elapsed_sec"])
    budget_exhausted = bool(run_state.get("budget_exhausted", False) or cum_budget_sec >= total_budget_sec)
    budget_skip_failures = list(run_state.get("unexecuted_budget_failures", []))
    budget_skip_keys = {
        (str(r["experiment_slice"]), str(r["sample_id"]), canonical_method_name(str(r["method"])))
        for r in budget_skip_failures
    }

    requested_slice_methods: set[Tuple[str, str]] = set()
    for sess in sessions:
        for sl in sess.get("requested_slices", []):
            for m in sess.get("requested_methods", []):
                requested_slice_methods.add((str(sl), canonical_method_name(str(m))))
    for (sl, _, m) in committed_tasks.keys():
        requested_slice_methods.add((sl, m))

    # Full 2 x 4 x 8 planned matrix
    by_slice: Dict[str, Dict[str, Any]] = {}
    for sl in VALID_SLICES:
        by_method: Dict[str, Any] = {}
        for m in S1_METHODS:
            by_method[m] = _aggregate_method_slice_matrix(
                slice_name=sl,
                method_name=m,
                planned_sample_ids=planned_sample_ids,
                committed_tasks=committed_tasks,
                unresolved_keys=unresolved_keys,
                budget_exhausted=budget_exhausted,
                budget_skip_keys=budget_skip_keys,
                was_requested=((sl, m) in requested_slice_methods),
                attempt_elapsed_by_key=attempt_elapsed_by_key,
            )
        by_slice[sl] = by_method

    # Strict equal-condition, on-time-only B1 paired comparisons
    def _pair_methods(lhs_name: str, rhs_name: str) -> Dict[str, Any]:
        valid_ids: List[str] = []
        excluded: List[Dict[str, Any]] = []
        exclusion_counts: Dict[str, int] = {}

        for sid in planned_sample_ids:
            lhs_env = committed_tasks.get(("B1", sid, lhs_name))
            rhs_env = committed_tasks.get(("B1", sid, rhs_name))
            if lhs_env is None or rhs_env is None:
                reason = "missing_committed_record"
                excluded.append({"sample_id": sid, "reason": reason})
                exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
                continue
            lhs_m = lhs_env.get("metric")
            rhs_m = rhs_env.get("metric")
            if not (isinstance(lhs_m, dict) and bool(lhs_m.get("is_on_time_complete"))):
                reason = f"lhs_not_on_time:{lhs_env.get('completion_status')}"
                excluded.append({"sample_id": sid, "reason": reason})
                exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
                continue
            if not (isinstance(rhs_m, dict) and bool(rhs_m.get("is_on_time_complete"))):
                reason = f"rhs_not_on_time:{rhs_env.get('completion_status')}"
                excluded.append({"sample_id": sid, "reason": reason})
                exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
                continue
            if _condition_signature(lhs_env) != _condition_signature(rhs_env):
                reason = "condition_mismatch"
                excluded.append({"sample_id": sid, "reason": reason})
                exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
                continue
            valid_ids.append(sid)

        rejected_mismatch = exclusion_counts.get("condition_mismatch", 0)
        base_pair = {
            "lhs_method": lhs_name,
            "rhs_method": rhs_name,
            "planned_pairs": planned_s1,
            "planned_samples": planned_s1,
            "valid_pairs": len(valid_ids),
            "pairable_on_time_samples": len(valid_ids),
            "excluded_pairs": len(excluded),
            "rejected_condition_mismatch_samples": rejected_mismatch,
            "exclusion_reason_counts": exclusion_counts,
            "excluded_details": excluded,
            "selection_bias_warning": bool(0 < len(valid_ids) < planned_s1),
            "summary_definition": "median_of_per_sample_paired_wall_ratios (rhs_wall / lhs_wall) on identical on-time samples",
        }
        if not valid_ids:
            return {
                **base_pair,
                "per_sample_paired_speedups": {},
                "median_total_wall_speedup_ratio": None,
                "median_local_forward_speedup_ratio": None,
                "mean_joint_mae_diff_sae_minus_dense": None,
                "mean_feature_only_mae_diff_sae_minus_dense": None,
            }

        per_sample_sp: Dict[str, float] = {}
        speedups: List[float] = []
        fwd_speedups: List[float] = []
        mae_diffs: List[float] = []
        feat_diffs: List[float] = []
        for sid in valid_ids:
            lm = committed_tasks[("B1", sid, lhs_name)]["metric"]
            rm = committed_tasks[("B1", sid, rhs_name)]["metric"]
            sp = float(rm["total_wall_clock_time"]) / max(1e-9, float(lm["total_wall_clock_time"]))
            per_sample_sp[sid] = sp
            speedups.append(sp)
            fwd_speedups.append(float(rm["local_forward_time"]) / max(1e-9, float(lm["local_forward_time"])))
            if lm.get("b1_joint_intervention_mae") is not None and rm.get("b1_joint_intervention_mae") is not None:
                mae_diffs.append(float(lm["b1_joint_intervention_mae"]) - float(rm["b1_joint_intervention_mae"]))
            if (
                lm.get("b1_joint_feature_only_mae_diagnostic") is not None
                and rm.get("b1_joint_feature_only_mae_diagnostic") is not None
            ):
                feat_diffs.append(
                    float(lm["b1_joint_feature_only_mae_diagnostic"])
                    - float(rm["b1_joint_feature_only_mae_diagnostic"])
                )
        return {
            **base_pair,
            "per_sample_paired_speedups": per_sample_sp,
            "median_total_wall_speedup_ratio": float(np.median(speedups)),
            "median_local_forward_speedup_ratio": float(np.median(fwd_speedups)),
            "mean_joint_mae_diff_sae_minus_dense": float(np.mean(mae_diffs)) if mae_diffs else None,
            "mean_feature_only_mae_diff_sae_minus_dense": float(np.mean(feat_diffs)) if feat_diffs else None,
        }

    paired_b1 = {
        "SAE_Full_vs_Dense_Full": _pair_methods("SAE_Full", "Dense_Full"),
        "SAE_Top32_vs_Dense_Top32": _pair_methods("SAE_Top32", "Dense_Top32"),
    }

    latest_session = sessions[-1] if sessions else None
    warmup_info = latest_session.get("warmup") if latest_session else None
    preflight_passed = bool(
        preflight.get("status") == "passed"
        and preflight.get("passed") is True
        and int(preflight.get("skipped_count", 1)) == 0
    )
    s0_passed = bool(
        preflight_passed
        and checks.get("status") == "passed"
        and checks.get("s0_passed") is True
        and checks.get("systems_checks_passed") is True
    )

    metric_count = sum(1 for env in committed_tasks.values() if env.get("metric") is not None)
    failure_count = sum(1 for env in committed_tasks.values() if env.get("failure") is not None) + len(
        budget_skip_failures
    )

    return {
        "experiment_family": fcfg["experiment_family"],
        "schema_version": SSP_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "timestamp_utc": _utc_now_iso(),
        "backend": manifest.get("backend"),
        "sae_set": manifest.get("sae_set"),
        "model_fingerprint": manifest.get("model_fingerprint"),
        "code_sha256": manifest.get("code_sha256"),
        "environment": manifest.get("environment"),
        "s1_execution_spec": manifest.get("s1_execution_spec"),
        "preflight_passed": preflight_passed,
        "preflight_status": preflight.get("status"),
        "s0_passed": s0_passed,
        "s0_status": checks.get("status"),
        "s0_failed_checks": checks.get("failed_checks", []),
        "planned_s1_samples": planned_s1,
        "planned_total_logical_tasks": len(VALID_SLICES) * len(S1_METHODS) * planned_s1,
        "budget_exhausted": budget_exhausted,
        "has_unresolved_attempts": len(hist["unresolved_attempts"]) > 0,
        "unresolved_attempt_count": len(hist["unresolved_attempts"]),
        "budget_accounting": {
            "policy": "all_closed_task_attempts_plus_shared_b1_interventions (warmup and model load reported separately)",
            "task_attempts_elapsed_sec": float(hist["task_attempts_elapsed_sec"]),
            "shared_intervention_elapsed_sec": float(hist["shared_intervention_elapsed_sec"]),
            "total_budget_elapsed_sec": float(cum_budget_sec),
            "total_budget_sec": float(total_budget_sec),
            "total_attempt_records": len(hist["attempts"]),
        },
        "cumulative_shared_intervention_sec": float(hist["shared_intervention_elapsed_sec"]),
        "total_metric_records": int(metric_count),
        "total_failure_records": int(failure_count),
        "warmup": warmup_info,
        "session_count": len(sessions),
        "latest_session": latest_session,
        "session_newly_executed": latest_session.get("newly_executed") if latest_session else 0,
        "session_skipped_existing": latest_session.get("skipped_existing") if latest_session else 0,
        "stage_timings_non_additive_note": (
            "total_wall_clock_time is the sole authoritative synchronized cost metric; "
            "CUDA Event sub-stages (coalition_construction_time, local_forward_time, gpu_aggregation_time) "
            "and sync_wait_time may overlap and must NOT be summed."
        ),
        "s1_aggregates": by_slice,
        "b1_paired_comparisons": paired_b1,
    }


def load_s1_summary_readonly(
    run_dir: Path,
    fcfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    """Pure READ-ONLY viewer for Notebook Cells 10/11/12 & CLI `--stage view`.

    NEVER modifies any file on disk. If `checks.json` is not currently `passed`, refuses to
    display a stale `decision.md` claiming S0 passed and renders a live blocked view in-memory.
    """
    checks_path = run_dir / "checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.is_file() else {}
    live_s0_ok = bool(checks.get("status") == "passed" and checks.get("s0_passed") is True)

    summary_path = run_dir / "summary.json"
    decision_path = run_dir / "decision.md"
    if summary_path.is_file() and decision_path.is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            str(saved.get("schema_version")) == SSP_SCHEMA_VERSION
            and bool(saved.get("s0_passed")) == live_s0_ok
            and saved.get("s0_status") == checks.get("status")
        ):
            return saved, decision_path.read_text(encoding="utf-8")

    # Compute in-memory without writing to disk
    live_summary = build_s1_summary(run_dir, fcfg)
    live_md = _render_decision_markdown(live_summary)
    return live_summary, live_md


def summarize_s1_run(
    run_dir: Path,
    fcfg: Dict[str, Any],
    *,
    write_artifacts: bool = True,
    _lock_held: bool = False,
) -> Dict[str, Any]:
    """Rebuild summary from persisted disk artifacts; only writes when `write_artifacts=True`."""
    if not write_artifacts:
        return build_s1_summary(run_dir, fcfg)

    def _do_write() -> Dict[str, Any]:
        run_state = (
            json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
            if (run_dir / "run_state.json").is_file()
            else {}
        )
        if (run_dir / "tasks").is_dir() or (run_dir / "attempt_history").is_dir():
            materialize_run_tables_from_tasks(
                run_dir, extra_failures=run_state.get("unexecuted_budget_failures", [])
            )
        summary = build_s1_summary(run_dir, fcfg)
        write_json(run_dir / "summary.json", summary)
        write_text_atomic(run_dir / "decision.md", _render_decision_markdown(summary))
        return summary

    if _lock_held:
        return _do_write()
    with run_dir_write_lock(run_dir):
        return _do_write()
