"""Atomic, tamper-checked persistence, directory locking, immutable attempt history, and strict caches for SSP-2 (Sections 19 & 21)."""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..io_utils import ROOT, canonical_hash
from .config import SSP2_SCHEMA_VERSION, sanitize_json_strict


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic_strict(path: Path, payload: Any, *, allow_none_for_nonfinite: bool = False) -> None:
    """Atomically write strict JSON (`allow_nan=False`) via temp file + `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_strict(payload, allow_none_for_nonfinite=allow_none_for_nonfinite)
    text = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_jsonl_atomic_strict(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    """Atomically write strict JSONL (`allow_nan=False`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(sanitize_json_strict(r), ensure_ascii=False, allow_nan=False)
        for r in records
    ]
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def read_json_strict(path: Path) -> Any:
    """Read JSON strictly (rejects NaN/Infinity tokens in JSON)."""
    def _reject_const(c: str):
        raise ValueError(f"Non-finite JSON constant {c!r} found in {path}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_const)


def read_jsonl_strict(path: Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        out.append(json.loads(s, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite {c} in {p}"))))
    return out


@contextlib.contextmanager
def run_directory_lock(run_dir: Path, *, timeout_sec: float = 0.0):
    """Exclusive single-writer directory lock held across full preflight/P0/P1/P2/P3 mutations.

    Uses non-blocking `fcntl.flock` on POSIX (AutoDL Linux) and `msvcrt.locking` on Windows.
    If another writer holds the lock, fails immediately (or after `timeout_sec`) with `RuntimeError`.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".ssp2_write.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    acquired = False
    deadline = time.monotonic() + max(0.0, float(timeout_sec))

    try:
        while True:
            try:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
                break
            except (BlockingIOError, OSError) as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Run directory {run_dir} is locked by another active writer process; concurrent writes are forbidden."
                    ) from exc
                time.sleep(0.05)

        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "acquired_utc": utc_now_iso()}) + "\n")
        fh.flush()
        yield lock_path
    finally:
        if acquired:
            try:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                else:
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        fh.close()


def safe_task_key(sample_id: str, method_id: str, seed_A: int, seed_inner: int, M_A: int, M_inner: int) -> str:
    """Deterministic filesystem-safe task key binding sample, method, seeds, and budgets."""
    sid_clean = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(sample_id))
    return f"{sid_clean}__{method_id}__MA{int(M_A)}_sA{int(seed_A)}__Mi{int(M_inner)}_si{int(seed_inner)}"


def new_attempt_id(session_id: str, attempt_number: int) -> str:
    return f"{session_id}__att{int(attempt_number):03d}__{uuid.uuid4().hex[:8]}"


class SSP2RunStore:
    """Manages one isolated SSP-2 run directory with immutable attempt history and strict verification."""

    def __init__(self, run_dir: Path, *, read_only: bool = False) -> None:
        self.run_dir = Path(run_dir)
        self.read_only = bool(read_only)
        if not self.read_only:
            self.ensure_layout()

    @property
    def tasks_dir(self) -> Path:
        return self.run_dir / "tasks"

    @property
    def attempt_history_dir(self) -> Path:
        return self.run_dir / "attempt_history"

    @property
    def shared_interventions_dir(self) -> Path:
        return self.run_dir / "shared_interventions"

    @property
    def top_layer_cache_dir(self) -> Path:
        return self.run_dir / "top_layer_cache"

    @property
    def player_contributions_dir(self) -> Path:
        return self.run_dir / "player_contributions"

    @property
    def figures_dir(self) -> Path:
        return self.run_dir / "figures"

    def ensure_layout(self) -> None:
        if self.read_only:
            raise RuntimeError("Cannot create directories on a read-only SSP2RunStore")
        for d in (
            self.run_dir,
            self.tasks_dir,
            self.attempt_history_dir,
            self.shared_interventions_dir,
            self.top_layer_cache_dir,
            self.player_contributions_dir,
            self.figures_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    # ---------------- Attempt History (Immutable Once Closed) ----------------

    def open_attempt(
        self,
        *,
        run_id: str,
        session_id: str,
        task_key: str,
        attempt_id: str,
        attempt_number: int,
        execution_spec_sha256: str,
        stage: str,
        sample_id: str,
        method_id: str,
        is_shared_intervention: bool = False,
        is_top_layer_cache_build: bool = False,
    ) -> Path:
        """Create an open attempt record BEFORE executing GPU work so kill-9 crashes are detectable."""
        if self.read_only:
            raise RuntimeError("Cannot open attempt in read-only store")
        path = self.attempt_history_dir / f"{attempt_id}.json"
        if path.exists():
            raise RuntimeError(f"Attempt file already exists (immutable): {path}")
        record = {
            "schema_version": SSP2_SCHEMA_VERSION,
            "run_id": str(run_id),
            "session_id": str(session_id),
            "task_key": str(task_key),
            "attempt_id": str(attempt_id),
            "attempt_number": int(attempt_number),
            "execution_spec_sha256": str(execution_spec_sha256),
            "stage": str(stage),
            "sample_id": str(sample_id),
            "method_id": str(method_id),
            "is_shared_intervention": bool(is_shared_intervention),
            "is_top_layer_cache_build": bool(is_top_layer_cache_build),
            "start_time_utc": utc_now_iso(),
            "end_time_utc": None,
            "elapsed_sec": None,
            "closed": False,
            "completion_status": "running",
            "timeout_status": False,
            "oom_status": False,
            "exception": None,
            "result_ref": None,
        }
        write_json_atomic_strict(path, record)
        return path

    def close_attempt(
        self,
        attempt_id: str,
        *,
        elapsed_sec: float,
        completion_status: str,
        timeout_status: bool = False,
        oom_status: bool = False,
        exception: Optional[str] = None,
        result_ref: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Seal an open attempt record ONCE. Refuses to overwrite an already-closed attempt."""
        if self.read_only:
            raise RuntimeError("Cannot close attempt in read-only store")
        path = self.attempt_history_dir / f"{attempt_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Cannot close missing attempt record: {path}")
        rec = read_json_strict(path)
        if rec.get("closed") is True:
            raise RuntimeError(
                f"Refusing to overwrite already-closed immutable attempt record: {attempt_id}"
            )
        rec["end_time_utc"] = utc_now_iso()
        rec["elapsed_sec"] = float(elapsed_sec)
        rec["closed"] = True
        rec["completion_status"] = str(completion_status)
        rec["timeout_status"] = bool(timeout_status)
        rec["oom_status"] = bool(oom_status)
        rec["exception"] = str(exception) if exception is not None else None
        rec["result_ref"] = result_ref
        if extra:
            rec["extra"] = extra
        write_json_atomic_strict(path, rec)
        return rec

    def load_all_attempts(self, expected_run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Load and validate all attempt_history records without mutating files."""
        if not self.attempt_history_dir.is_dir():
            return []
        records: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for p in sorted(self.attempt_history_dir.glob("*.json")):
            rec = read_json_strict(p)
            aid = str(rec.get("attempt_id", ""))
            if aid != p.stem:
                raise RuntimeError(f"Attempt filename {p.name} does not match attempt_id {aid!r}")
            if aid in seen_ids:
                raise RuntimeError(f"Duplicate attempt_id detected: {aid}")
            if expected_run_id is not None and rec.get("run_id") != expected_run_id:
                raise RuntimeError(
                    f"Foreign attempt record {p.name}: run_id={rec.get('run_id')!r} != {expected_run_id!r}"
                )
            seen_ids.add(aid)
            records.append(rec)
        return records

    # ---------------- Player Contributions (.npz non-pickle) ----------------

    def save_player_contributions_npz(
        self,
        task_key: str,
        attempt_id: str,
        *,
        positions: np.ndarray,
        feature_ids: np.ndarray,
        type_codes: np.ndarray,
        phi: np.ndarray,
        marginal_variance: np.ndarray,
        standard_error: np.ndarray,
        endpoint_delta: np.ndarray,
        orig_act: np.ndarray,
        ref_act: np.ndarray,
        decoded_increment_norm: np.ndarray,
    ) -> str:
        """Save full per-player arrays in compressed non-pickle `.npz` format atomically."""
        if self.read_only:
            raise RuntimeError("Cannot write player contributions in read-only store")
        fname = f"{task_key}__{attempt_id}.npz"
        path = self.player_contributions_dir / fname
        tmp_base = self.player_contributions_dir / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        tmp_npz = Path(str(tmp_base) + ".npz")
        try:
            np.savez_compressed(
                tmp_base,
                positions=np.asarray(positions, dtype=np.int64),
                feature_ids=np.asarray(feature_ids, dtype=np.int64),
                type_codes=np.asarray(type_codes, dtype=np.int64),
                phi=np.asarray(phi, dtype=np.float64),
                marginal_variance=np.asarray(marginal_variance, dtype=np.float64),
                standard_error=np.asarray(standard_error, dtype=np.float64),
                endpoint_delta=np.asarray(endpoint_delta, dtype=np.float64),
                orig_act=np.asarray(orig_act, dtype=np.float64),
                ref_act=np.asarray(ref_act, dtype=np.float64),
                decoded_increment_norm=np.asarray(decoded_increment_norm, dtype=np.float64),
            )
            os.replace(tmp_npz, path)
        finally:
            if tmp_npz.exists():
                try:
                    tmp_npz.unlink()
                except OSError:
                    pass
        return f"player_contributions/{fname}"

    def load_player_contributions_npz(self, rel_path: str) -> Dict[str, np.ndarray]:
        """Load `.npz` strictly with `allow_pickle=False`."""
        full = self.run_dir / rel_path
        if not full.is_file():
            raise FileNotFoundError(f"Missing player contributions file: {full}")
        with np.load(full, allow_pickle=False) as data:
            return {k: np.array(data[k]) for k in data.files}

    # ---------------- Task Pointers (Strictly Cross-Checked Against History) ----------------

    def commit_task_record(self, task_key: str, record: Dict[str, Any]) -> Path:
        """Atomically write `tasks/<task_key>.json` AFTER the attempt is already sealed in history."""
        if self.read_only:
            raise RuntimeError("Cannot commit task in read-only store")
        if record.get("task_key") != task_key:
            raise ValueError(f"task_key mismatch: {record.get('task_key')!r} != {task_key!r}")
        path = self.tasks_dir / f"{task_key}.json"
        write_json_atomic_strict(path, record)
        return path

    def load_and_verify_ledger(
        self,
        *,
        expected_run_id: str,
        expected_execution_spec_sha256: Optional[str] = None,
        allowed_sample_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Load and cross-verify ALL attempt histories and committed task pointers (R3 review item #2)."""
        attempts = self.load_all_attempts(expected_run_id=expected_run_id)
        attempt_by_id = {str(a["attempt_id"]): a for a in attempts}
        unresolved = [a for a in attempts if not bool(a.get("closed"))]

        tasks: Dict[str, Dict[str, Any]] = {}
        allowed_set = set(allowed_sample_ids) if allowed_sample_ids is not None else None

        if self.tasks_dir.is_dir():
            for p in sorted(self.tasks_dir.glob("*.json")):
                rec = read_json_strict(p)
                tkey = str(rec.get("task_key", ""))
                if tkey != p.stem:
                    raise RuntimeError(f"Task filename {p.name} != task_key {tkey!r}")
                if tkey in tasks:
                    raise RuntimeError(f"Duplicate task_key {tkey!r}")
                if rec.get("schema_version") != SSP2_SCHEMA_VERSION:
                    raise RuntimeError(
                        f"Incompatible task schema_version in {p.name}: {rec.get('schema_version')!r}"
                    )
                if rec.get("run_id") != expected_run_id:
                    raise RuntimeError(
                        f"Foreign task {p.name}: run_id={rec.get('run_id')!r} != {expected_run_id!r}"
                    )
                if expected_execution_spec_sha256 is not None and rec.get("execution_spec_sha256") != expected_execution_spec_sha256:
                    raise RuntimeError(
                        f"Task {p.name} execution_spec_sha256 mismatch: "
                        f"{rec.get('execution_spec_sha256')} != {expected_execution_spec_sha256}"
                    )
                if allowed_set is not None and str(rec.get("sample_id")) not in allowed_set:
                    raise RuntimeError(f"Task {p.name} sample_id {rec.get('sample_id')!r} not in frozen sample manifest")

                # Verify 1-to-1 link to immutable attempt_history
                aid = str(rec.get("attempt_id", ""))
                if aid not in attempt_by_id:
                    raise RuntimeError(
                        f"Task pointer {p.name} references missing attempt_history record {aid!r} (budget/ledger integrity violation)"
                    )
                att = attempt_by_id[aid]
                if not bool(att.get("closed")):
                    raise RuntimeError(f"Task pointer {p.name} references unclosed attempt {aid!r}")
                if att.get("task_key") != tkey or att.get("sample_id") != rec.get("sample_id") or att.get("method_id") != rec.get("method_id"):
                    raise RuntimeError(f"Task pointer {p.name} identity disagrees with attempt_history {aid!r}")
                if att.get("completion_status") != rec.get("status"):
                    raise RuntimeError(
                        f"Task pointer {p.name} status {rec.get('status')!r} != attempt_history status {att.get('completion_status')!r}"
                    )
                # Verify intervention record identity if embedded
                iv = rec.get("intervention_eval")
                if isinstance(iv, dict):
                    if iv.get("sample_id") != rec.get("sample_id") or iv.get("attempt_id") != aid:
                        raise RuntimeError(f"Task {p.name} embedded intervention_eval identity mismatch")

                tasks[tkey] = rec

        # Budget strictly summed from ALL closed attempts (tasks + shared interventions + top-layer cache builds)
        closed_attempts = [a for a in attempts if bool(a.get("closed"))]
        task_budget_sec = sum(
            float(a["elapsed_sec"])
            for a in closed_attempts
            if not a.get("is_shared_intervention") and not a.get("is_top_layer_cache_build")
        )
        shared_iv_sec = sum(float(a["elapsed_sec"]) for a in closed_attempts if a.get("is_shared_intervention"))
        top_cache_sec = sum(float(a["elapsed_sec"]) for a in closed_attempts if a.get("is_top_layer_cache_build"))

        return {
            "attempts": attempts,
            "attempt_by_id": attempt_by_id,
            "unresolved_attempts": unresolved,
            "tasks": tasks,
            "budget_accounting": {
                "task_attempts_elapsed_sec": float(task_budget_sec),
                "shared_intervention_elapsed_sec": float(shared_iv_sec),
                "top_layer_cache_elapsed_sec": float(top_cache_sec),
                "total_budget_elapsed_sec": float(task_budget_sec + shared_iv_sec + top_cache_sec),
                "total_closed_attempts": len(closed_attempts),
                "unresolved_attempt_count": len(unresolved),
            },
        }

    # ---------------- Strictly Bound Shared Intervention Cache ----------------

    def _shared_iv_path(self, sample_id: str) -> Path:
        sid_clean = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(sample_id))
        return self.shared_interventions_dir / f"{sid_clean}.json"

    def save_shared_interventions(
        self,
        *,
        run_id: str,
        sample_id: str,
        attempt_id: str,
        input_ids_sha256: str,
        ref_ids_sha256: str,
        target_class: int,
        original_margin: float,
        source_layer: int,
        model_fingerprint: str,
        execution_spec_sha256: str,
        interventions_config: Dict[str, Any],
        true_interventions: List[Dict[str, Any]],
        elapsed_sec: float,
    ) -> Path:
        payload = {
            "schema_version": SSP2_SCHEMA_VERSION,
            "run_id": str(run_id),
            "sample_id": str(sample_id),
            "attempt_id": str(attempt_id),
            "input_ids_sha256": str(input_ids_sha256),
            "ref_ids_sha256": str(ref_ids_sha256),
            "target_class": int(target_class),
            "original_margin": float(original_margin),
            "source_layer": int(source_layer),
            "model_fingerprint": str(model_fingerprint),
            "execution_spec_sha256": str(execution_spec_sha256),
            "interventions_config_sha256": canonical_hash(interventions_config),
            "elapsed_sec": float(elapsed_sec),
            "true_interventions": true_interventions,
            "content_sha256": canonical_hash(true_interventions),
        }
        path = self._shared_iv_path(sample_id)
        write_json_atomic_strict(path, payload)
        return path

    def load_shared_interventions_strict(
        self,
        *,
        run_id: str,
        sample_id: str,
        input_ids_sha256: str,
        ref_ids_sha256: str,
        target_class: int,
        source_layer: int,
        model_fingerprint: str,
        execution_spec_sha256: str,
        interventions_config: Dict[str, Any],
        attempt_by_id: Dict[str, Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Load shared L10 intervention cache only if EVERY identity field and attempt record matches."""
        path = self._shared_iv_path(sample_id)
        if not path.is_file():
            return None
        rec = read_json_strict(path)
        checks = {
            "schema_version": SSP2_SCHEMA_VERSION,
            "run_id": str(run_id),
            "sample_id": str(sample_id),
            "input_ids_sha256": str(input_ids_sha256),
            "ref_ids_sha256": str(ref_ids_sha256),
            "target_class": int(target_class),
            "source_layer": int(source_layer),
            "model_fingerprint": str(model_fingerprint),
            "execution_spec_sha256": str(execution_spec_sha256),
            "interventions_config_sha256": canonical_hash(interventions_config),
        }
        for k, expected in checks.items():
            if rec.get(k) != expected:
                raise RuntimeError(
                    f"Shared intervention cache {path.name} failed binding check on {k!r}: "
                    f"got {rec.get(k)!r}, expected {expected!r}"
                )
        if canonical_hash(rec.get("true_interventions")) != rec.get("content_sha256"):
            raise RuntimeError(f"Shared intervention cache {path.name} failed content_sha256 integrity check")
        aid = str(rec.get("attempt_id", ""))
        att = attempt_by_id.get(aid)
        if att is None or not bool(att.get("closed")) or att.get("completion_status") != "completed_on_time":
            raise RuntimeError(f"Shared intervention cache {path.name} references invalid/unclosed attempt {aid!r}")
        return rec

    # ---------------- Strictly Bound Top-Layer A Cache (Section 6) ----------------

    def _top_cache_path(self, sample_id: str, method_id: str, M_A: int, seed_A: int) -> Path:
        sid_clean = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(sample_id))
        return self.top_layer_cache_dir / f"{sid_clean}__{method_id}__MA{int(M_A)}_sA{int(seed_A)}.json"

    def save_top_layer_cache(
        self,
        *,
        binding: Dict[str, Any],
        attempt_id: str,
        wall_time_sec: float,
        player_manifest_hash: str,
        player_records: List[Dict[str, Any]],
        summary_meta: Dict[str, Any],
    ) -> Path:
        if not math.isfinite(float(wall_time_sec)) or float(wall_time_sec) < 0.0:
            raise ValueError(f"Invalid non-finite or negative wall_time_sec for top-layer cache: {wall_time_sec!r}")
        content_sha = canonical_hash(player_records)
        binding_sha = canonical_hash(binding)
        core_payload = {
            "schema_version": SSP2_SCHEMA_VERSION,
            "binding": binding,
            "binding_sha256": binding_sha,
            "attempt_id": str(attempt_id),
            "wall_time_sec": float(wall_time_sec),
            "player_manifest_hash": str(player_manifest_hash),
            "summary_meta": summary_meta,
            "player_records": player_records,
            "content_sha256": content_sha,
        }
        payload = {
            **core_payload,
            "payload_sha256": canonical_hash(core_payload),
        }
        path = self._top_cache_path(
            binding["sample_id"], binding["method_id"], int(binding["M_A"]), int(binding["seed_A"])
        )
        write_json_atomic_strict(path, payload)
        return path

    def load_top_layer_cache_strict(
        self,
        *,
        expected_binding: Dict[str, Any],
        attempt_by_id: Dict[str, Dict[str, Any]],
        expected_run_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Load cached top-layer A result strictly verifying ALL binding fields, payload integrity, math validity, and attempt ownership (R3-09.1)."""
        path = self._top_cache_path(
            expected_binding["sample_id"],
            expected_binding["method_id"],
            int(expected_binding["M_A"]),
            int(expected_binding["seed_A"]),
        )
        if not path.is_file():
            return None
        rec = read_json_strict(path)
        if rec.get("schema_version") != SSP2_SCHEMA_VERSION:
            raise RuntimeError(f"Top-layer cache {path.name} schema_version mismatch")
        if rec.get("binding") != expected_binding or rec.get("binding_sha256") != canonical_hash(expected_binding):
            raise RuntimeError(f"Top-layer cache {path.name} binding mismatch (refusing cross-sample/config reuse)")
        if canonical_hash(rec.get("player_records")) != rec.get("content_sha256"):
            raise RuntimeError(f"Top-layer cache {path.name} failed content_sha256 integrity check")

        # Full payload integrity check (catches tampering with wall_time_sec, summary_meta, player_manifest_hash, attempt_id)
        expected_payload_sha = rec.get("payload_sha256")
        if not isinstance(expected_payload_sha, str) or not expected_payload_sha:
            raise RuntimeError(f"Top-layer cache {path.name} missing payload_sha256 integrity digest")
        core_payload = {k: v for k, v in rec.items() if k != "payload_sha256"}
        if canonical_hash(core_payload) != expected_payload_sha:
            raise RuntimeError(f"Top-layer cache {path.name} failed payload_sha256 tamper check (metadata/cost/records modified)")

        wt = rec.get("wall_time_sec")
        if wt is None or not math.isfinite(float(wt)) or float(wt) < 0.0:
            raise RuntimeError(f"Top-layer cache {path.name} has invalid wall_time_sec={wt!r}")

        smeta = rec.get("summary_meta")
        if not isinstance(smeta, dict):
            raise RuntimeError(f"Top-layer cache {path.name} missing summary_meta dictionary")
        if smeta.get("math_valid") is not True:
            raise RuntimeError(f"Top-layer cache {path.name} refuses reuse: summary_meta.math_valid is not True")
        if int(smeta.get("completed_permutations", -1)) != int(expected_binding["M_A"]):
            raise RuntimeError(
                f"Top-layer cache {path.name} incomplete permutations: "
                f"{smeta.get('completed_permutations')} != M_A={expected_binding['M_A']}"
            )
        allowed_reuse_statuses = ("completed_on_time", "completed_over_budget")
        if smeta.get("completion_status") not in allowed_reuse_statuses:
            raise RuntimeError(
                f"Top-layer cache {path.name} invalid completion_status={smeta.get('completion_status')!r}"
            )

        aid = str(rec.get("attempt_id", ""))
        att = attempt_by_id.get(aid)
        if att is None or not bool(att.get("closed")):
            raise RuntimeError(f"Top-layer cache {path.name} references missing or unclosed attempt {aid!r}")
        if expected_run_id is not None and att.get("run_id") != str(expected_run_id):
            raise RuntimeError(
                f"Top-layer cache {path.name} references foreign run attempt {aid!r} (run_id={att.get('run_id')!r} != {expected_run_id!r})"
            )
        if att.get("sample_id") != expected_binding.get("sample_id"):
            raise RuntimeError(
                f"Top-layer cache {path.name} attempt {aid!r} sample_id mismatch "
                f"({att.get('sample_id')!r} != {expected_binding.get('sample_id')!r})"
            )
        if att.get("method_id") != expected_binding.get("method_id"):
            raise RuntimeError(
                f"Top-layer cache {path.name} attempt {aid!r} method_id mismatch "
                f"({att.get('method_id')!r} != {expected_binding.get('method_id')!r})"
            )
        if att.get("execution_spec_sha256") != expected_binding.get("execution_spec_sha256"):
            raise RuntimeError(
                f"Top-layer cache {path.name} attempt {aid!r} execution_spec_sha256 mismatch"
            )
        if att.get("completion_status") not in allowed_reuse_statuses:
            raise RuntimeError(
                f"Top-layer cache {path.name} references failed attempt {aid!r} (status={att.get('completion_status')!r})"
            )
        if att.get("completion_status") != smeta.get("completion_status"):
            raise RuntimeError(
                f"Top-layer cache {path.name} summary_meta status {smeta.get('completion_status')!r} "
                f"disagrees with attempt status {att.get('completion_status')!r}"
            )
        return rec

    # ---------------- Explicit Experiment Plan (R3-02 & R3-09.2) ----------------

    def save_experiment_plan(self, plan: Dict[str, Any]) -> Path:
        if self.read_only:
            raise RuntimeError("Cannot write experiment_plan.json in read-only store")
        path = self.run_dir / "experiment_plan.json"
        write_json_atomic_strict(path, plan)
        return path

    def load_experiment_plan(self) -> Optional[Dict[str, Any]]:
        path = self.run_dir / "experiment_plan.json"
        if not path.is_file():
            return None
        return read_json_strict(path)


def build_single_run_experiment_plan(
    *,
    run_id: str,
    stage: str,
    planned_methods: Sequence[str],
    planned_sample_ids: Sequence[str],
    source_layer: int,
    intermediate_layer: int,
    M_A: int,
    M_inner: int,
    seed_A: int,
    seed_inner: int,
    execution_spec_sha256: str,
) -> Dict[str, Any]:
    """Construct canonical pre-execution experiment plan with unique task identities."""
    planned_tasks: List[Dict[str, Any]] = []
    for sid in planned_sample_ids:
        for mid in planned_methods:
            tkey = safe_task_key(str(sid), str(mid), int(seed_A), int(seed_inner), int(M_A), int(M_inner))
            planned_tasks.append(
                {
                    "task_key": tkey,
                    "run_id": str(run_id),
                    "stage": str(stage),
                    "sample_id": str(sid),
                    "method_id": str(mid),
                    "source_layer": int(source_layer),
                    "intermediate_layer": int(intermediate_layer),
                    "M_A": int(M_A),
                    "M_inner": int(M_inner),
                    "seed_A": int(seed_A),
                    "seed_inner": int(seed_inner),
                }
            )
    plan = {
        "schema_version": SSP2_SCHEMA_VERSION,
        "run_id": str(run_id),
        "stage": str(stage),
        "execution_spec_sha256": str(execution_spec_sha256),
        "planned_methods": [str(m) for m in planned_methods],
        "planned_sample_ids": [str(s) for s in planned_sample_ids],
        "source_layer": int(source_layer),
        "intermediate_layer": int(intermediate_layer),
        "M_A": int(M_A),
        "M_inner": int(M_inner),
        "seed_A": int(seed_A),
        "seed_inner": int(seed_inner),
        "planned_task_count": len(planned_tasks),
        "planned_tasks": planned_tasks,
    }
    plan["plan_sha256"] = canonical_hash(planned_tasks)
    return plan


__all__ = [
    "SSP2RunStore",
    "build_single_run_experiment_plan",
    "new_attempt_id",
    "read_json_strict",
    "read_jsonl_strict",
    "run_directory_lock",
    "safe_task_key",
    "utc_now_iso",
    "write_json_atomic_strict",
    "write_jsonl_atomic_strict",
]
