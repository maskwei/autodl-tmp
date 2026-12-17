"""Command-line entrypoint for SSP Phase 2 (SSP-2: L10 -> L11 -> Output).

Stages:
  check-assets    Verify frozen BERT, tokenizer, L10/L11 SAEs, and SST-2 validation partitions.
  preflight       Run real unittest suite (`tests/test_ssp_propagation.py`) under run lock.
  P0              Run mathematical, endpoint, hook, identity-intermediate, explicit-edge & exact calibration gate.
  P1              Single-sample full verification (A, B1, B2_Identity, B2 for Dense & SAE).
  P2              Fixed 8-sample pilot propagation experiment (reusing frozen Phase 1 sample manifest).
  P3              Multi-budget & multi-seed stability/efficiency sweep (independent or shared top-layer A).
  P4              Length & budget boundary test interface on user-specified real validation sample IDs.
  view            Strictly read-only summary view (never creates directories or modifies files).
  rebuild-summary Explicitly rebuild derived CSV/JSONL/summary/decision files from raw persisted records.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure strict deterministic CUBLAS workspace before CUDA context initialization
if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from sfc_alti.ssp_feasibility.assets import verify_ssp_assets
from sfc_alti.ssp_propagation.config import (
    ALL_SSP2_METHODS,
    build_phase1_compatible_fcfg,
    load_ssp2_config,
)
from sfc_alti.ssp_propagation.reporting import build_single_run_snapshot, materialize_run_reports
from sfc_alti.ssp_propagation.runner import (
    load_ssp2_assets,
    resolve_ssp2_run_dir,
    run_p0_checks,
    run_preflight_p0,
    run_ssp2_stage,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SSP Phase 2 (Two-Layer Sparse Shapley Propagation) stages.")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "ssp_propagation_v2.yaml"))
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["check-assets", "preflight", "P0", "P1", "P2", "P3", "P4", "view", "rebuild-summary"],
    )
    p.add_argument("--run-id", type=str, default="ssp_v2_pilot_default")
    p.add_argument("--category", type=str, default="research")
    p.add_argument("--device", type=str, default=None, help="Override device (auto/cuda/cpu)")
    p.add_argument("--methods", nargs="+", default=None, choices=list(ALL_SSP2_METHODS))
    p.add_argument("--M-A", type=int, default=None)
    p.add_argument("--M-inner", type=int, default=None)
    p.add_argument("--seed-A", type=int, default=None)
    p.add_argument("--seed-inner", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--timeout-sec", type=float, default=None)
    p.add_argument(
        "--budget-mode",
        type=str,
        default=None,
        choices=["post_hoc_cold_classification", "hard_cold_budget"],
        help="Cold-start budget enforcement mode for B2.",
    )
    p.add_argument("--global-budget-hours", type=float, default=None)
    p.add_argument("--antithetic", action="store_true", default=None)
    p.add_argument("--use-cls-query-opt", action="store_true", default=None)
    p.add_argument("--no-full-diagnostics", action="store_true", default=False)
    p.add_argument("--retry-failed", action="store_true", default=False)
    p.add_argument("--sample-ids", nargs="+", default=None, help="Explicit validation sample_ids for P4")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_ssp2_config(args.config)

    if args.stage == "check-assets":
        fcfg = build_phase1_compatible_fcfg(cfg)
        layers = sorted({int(cfg["model"]["source_layer"]), int(cfg["model"]["intermediate_layer"])})
        res = verify_ssp_assets(fcfg, sae_set=str(cfg["model"]["sae_set"]), layers=layers)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if args.stage == "view":
        run_dir = resolve_ssp2_run_dir(cfg, args.run_id, category=args.category, create=False)
        snap = build_single_run_snapshot(
            run_dir,
            cfg_decision=cfg.get("decision"),
            bootstrap_repetitions=int(cfg["statistics"].get("bootstrap_repetitions", 20000)),
            bootstrap_seed=int(cfg["statistics"].get("bootstrap_seed", 42)),
        )
        print(json.dumps(snap, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "rebuild-summary":
        run_dir = resolve_ssp2_run_dir(cfg, args.run_id, category=args.category, create=False)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        snap = materialize_run_reports(
            run_dir,
            cfg_decision=cfg.get("decision"),
            bootstrap_repetitions=int(cfg["statistics"].get("bootstrap_repetitions", 20000)),
            bootstrap_seed=int(cfg["statistics"].get("bootstrap_seed", 42)),
        )
        print(json.dumps({"run_id": snap["run_id"], "decision": snap["decision"]}, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "preflight":
        pf = run_preflight_p0(
            cfg,
            run_id=args.run_id,
            device=args.device,
            backend="hf",
            category=args.category,
        )
        print(json.dumps({k: v for k, v in pf.items() if k != "output_tail"}, ensure_ascii=False, indent=2))
        if pf["status"] != "passed":
            print("\n--- Unittest Output Tail ---\n" + pf.get("output_tail", ""))
            return 1
        return 0

    assets = load_ssp2_assets(cfg, device=args.device)

    if args.stage == "P0":
        chk = run_p0_checks(cfg, assets, run_id=args.run_id, category=args.category)
        print(
            json.dumps(
                {
                    "run_id": chk["run_id"],
                    "status": chk["status"],
                    "passed_count": chk.get("passed_count"),
                    "total_count": chk.get("total_count"),
                    "failed_checks": chk.get("failed_checks"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if chk["status"] == "passed" else 1

    overrides: Dict[str, Any] = {}
    if args.M_A is not None:
        overrides["M_A"] = args.M_A
    if args.M_inner is not None:
        overrides["M_inner"] = args.M_inner
    if args.seed_A is not None:
        overrides["seed_A"] = args.seed_A
    if args.seed_inner is not None:
        overrides["seed_inner"] = args.seed_inner
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.timeout_sec is not None:
        overrides["timeout_per_method_sample_sec"] = args.timeout_sec
    if args.budget_mode is not None:
        overrides["budget_mode"] = args.budget_mode
    if args.global_budget_hours is not None:
        overrides["global_budget_gpu_hours"] = args.global_budget_hours
    if args.antithetic is not None:
        overrides["antithetic"] = True
    if args.use_cls_query_opt is not None:
        overrides["use_cls_query_opt"] = True
    if args.no_full_diagnostics:
        overrides["collect_full_diagnostics"] = False

    snap = run_ssp2_stage(
        cfg,
        assets,
        run_id=args.run_id,
        stage=args.stage,
        methods=args.methods,
        effective_overrides=overrides,
        custom_sample_ids=args.sample_ids,
        category=args.category,
        retry_failed=args.retry_failed,
    )
    print(
        json.dumps(
            {
                "run_id": snap["run_id"],
                "committed_task_count": snap["committed_task_count"],
                "budget_accounting": snap["budget_accounting"],
                "decision": snap["decision"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
