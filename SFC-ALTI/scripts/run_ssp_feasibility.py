"""CLI entry point for Sparse Shapley Propagation (SSP) Stage S0 & S1 Feasibility Study (schema v2.0).

Recommended shortest verification path on AutoDL GPU server (`/root/autodl-tmp/SFC-ALTI`):
  1. Environment, asset check & CUDA deterministic prefix probe:
       python scripts/run_ssp_feasibility.py --stage check-assets --run-id ssp_v1_s0s1_k64
       python scripts/run_ssp_feasibility.py --stage probe-gpu --device cuda --run-id ssp_v1_s0s1_k64
  2. Formal preflight unit-test gate (binds tests + code + execution environment to run_dir):
       python scripts/run_ssp_feasibility.py --stage preflight --device cuda --run-id ssp_v1_s0s1_k64
  3. Stage S0 (22 mathematical, real-BERT, systems & strict deterministic device-probe checks):
       python scripts/run_ssp_feasibility.py --stage s0 --device cuda --run-id ssp_v1_s0s1_k64 --resume
  4. Single-sample trial on sanity_0 for both A and B1 (shares exact S1 parameter resolver):
       python scripts/run_ssp_feasibility.py --stage trial --slices A B1 --device cuda --run-id ssp_v1_s0s1_k64 --resume
  5. Stage S1 frozen 8 stratified dev rows (locked single configuration & environment per run-id):
       python scripts/run_ssp_feasibility.py --stage s1 --slices A --device cuda --run-id ssp_v1_s0s1_k64 --resume
       python scripts/run_ssp_feasibility.py --stage s1 --slices B1 --device cuda --run-id ssp_v1_s0s1_k64 --resume
  6. Read-only viewing (works offline on CPU without mutating any run artifact):
       python scripts/run_ssp_feasibility.py --stage view --run-id ssp_v1_s0s1_k64
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from sfc_alti.config import setup_environment  # noqa: E402
from sfc_alti.ssp_feasibility.assets import (  # noqa: E402
    configure_strict_determinism,
    load_ssp_assets,
    load_ssp_config,
    verify_ssp_assets,
)
from sfc_alti.ssp_feasibility.representations import S1_METHODS  # noqa: E402
from sfc_alti.ssp_feasibility.runner import (  # noqa: E402
    load_s1_summary_readonly,
    resolve_ssp_run_dir,
    run_preflight_unit_tests,
    run_s0_stage,
    run_s1_stage,
    run_single_sample_trial,
    summarize_s1_run,
)
from sfc_alti.ssp_feasibility.sanity import run_systems_and_negative_s0_checks  # noqa: E402


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Sparse Shapley Propagation (SSP v1) Stage S0 & S1 feasibility checks."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "ssp_feasibility_v1.yaml"),
        help="Path to ssp_feasibility_v1.yaml",
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=(
            "check-assets",
            "probe-gpu",
            "preflight",
            "s0",
            "trial",
            "s1",
            "s0_s1",
            "view",
            "summarize",
            "rebuild-summary",
        ),
        help="Execution stage (strictly scoped to S0 and S1; 'view'/'summarize' are read-only).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Explicit run identifier under results/ssp_feasibility_v1/<research|fixture>/<run_id>.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Allow continuing an existing run directory under identical execution configuration and environment.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="When combined with --resume under identical config, archive and retry prior timeout/OOM tasks.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device ('cuda', 'cuda:0', 'cpu', or 'auto').",
    )
    parser.add_argument(
        "--sae-set",
        type=str,
        default=None,
        help="TopK SAE set name (defaults to topk_k64_x16 in config).",
    )
    parser.add_argument(
        "--slices",
        nargs="+",
        default=["A", "B1"],
        choices=("A", "B1"),
        help="Experiment slices to execute during trial or S1.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(S1_METHODS),
        help="Player construction methods to run (default: Dense_Full SAE_Full Dense_Top32 SAE_Top32).",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=None,
        help="Number of permutations M (defaults to config shapley.default_permutations = 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Shapley permutation RNG seed (defaults to config shapley.seed = 42).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Initial coalition forward batch size (defaults to config runtime.default_batch_size = 128).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Per-method per-sample wall-clock budget in seconds (defaults to 60.0).",
    )
    parser.add_argument(
        "--intervention-seed",
        type=int,
        default=None,
        help="Independent B1 intervention subset RNG seed (defaults to config interventions.seed = 1042).",
    )
    parser.add_argument(
        "--max-subsets",
        type=int,
        default=None,
        help="Max held-out B1 content-position subsets per sample (defaults to 32).",
    )
    parser.add_argument(
        "--max-singletons",
        type=int,
        default=None,
        help="Max singleton subsets in B1 intervention evaluation (defaults to 8).",
    )
    parser.add_argument(
        "--joint-ratios",
        nargs="+",
        type=float,
        default=None,
        help="Target joint intervention ratios (defaults to 0.10 0.25 0.50).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="hf",
        choices=("hf", "fixture"),
        help="Model backend ('hf' for real AutoDL experiments; 'fixture' ONLY for CPU synthetic tests).",
    )
    return parser.parse_args(argv)


def _resolve_device(device_arg: str, is_fixture: bool) -> torch.device:
    dev_str = "cpu" if is_fixture else device_arg
    if dev_str == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")
    return torch.device(dev_str)


def main(argv: Optional[List[str]] = None) -> int:
    setup_environment()
    args = parse_args(argv)
    fcfg = load_ssp_config(args.config)
    sae_set = args.sae_set or fcfg["model"]["default_sae_set"]
    is_fixture = args.backend == "fixture"
    target_layers = [0, 1] if is_fixture else [10, 11]

    if args.stage == "check-assets":
        if is_fixture:
            print(json.dumps({"ok": True, "backend": "fixture", "note": "Synthetic test backend"}, indent=2))
            return 0
        report = verify_ssp_assets(fcfg, sae_set=sae_set, layers=target_layers)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 2

    if args.stage in ("view", "summarize"):
        run_dir = resolve_ssp_run_dir(fcfg, run_id=args.run_id, fixture=is_fixture, allow_existing=True)
        summary, _ = load_s1_summary_readonly(run_dir, fcfg)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "rebuild-summary":
        run_dir = resolve_ssp_run_dir(fcfg, run_id=args.run_id, fixture=is_fixture, allow_existing=True)
        summary = summarize_s1_run(run_dir, fcfg, write_artifacts=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    dev = _resolve_device(args.device, is_fixture=is_fixture)
    configure_strict_determinism(
        seed=int(args.seed if args.seed is not None else fcfg["data"]["seed"]),
        device=dev,
    )

    if args.stage == "probe-gpu":
        sys_checks = run_systems_and_negative_s0_checks(device=dev)
        ok = all(bool(v.get("passed")) for v in sys_checks.values())
        print(json.dumps({"ok": ok, "device": str(dev), "checks": sys_checks}, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    run_dir = resolve_ssp_run_dir(
        fcfg,
        run_id=args.run_id,
        fixture=is_fixture,
        allow_existing=bool(args.resume),
    )

    if args.stage == "preflight":
        pf = run_preflight_unit_tests(run_dir=run_dir, fcfg=fcfg, device=dev, backend=args.backend)
        print(json.dumps(pf, indent=2, ensure_ascii=False))
        return 0 if pf["passed"] else 1

    assets = load_ssp_assets(
        fcfg=fcfg,
        device=str(dev),
        sae_set=sae_set,
        layers=target_layers,
        backend_override=("fixture" if is_fixture else None),
    )

    if args.stage == "s0":
        res = run_s0_stage(assets, run_dir)
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "status": res["status"],
                    "s0_passed": res["s0_passed"],
                    "systems_checks_passed": res["systems_checks_passed"],
                    "num_checks_passed": res["num_checks_passed"],
                    "num_checks_total": res["num_checks_total"],
                    "failed_checks": res["failed_checks"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if res["s0_passed"] else 1

    shared_exec_kwargs = {
        "num_permutations": args.permutations,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "per_sample_timeout_sec": args.timeout_sec,
        "intervention_seed": args.intervention_seed,
        "max_subsets_per_sample": args.max_subsets,
        "max_singletons": args.max_singletons,
        "joint_target_ratios": args.joint_ratios,
    }

    if args.stage == "trial":
        for sl in args.slices:
            out = run_single_sample_trial(
                assets=assets,
                run_dir=run_dir,
                slice_name=sl,
                methods=args.methods,
                **shared_exec_kwargs,
            )
            print(
                json.dumps(
                    {
                        "run_dir": str(run_dir),
                        "slice": sl,
                        "sample_id": out["sample_id"],
                        "effective_execution_params": out["effective_execution_params"],
                        "methods_summary": [
                            {
                                "method": r["method"],
                                "status": r["completion_status"],
                                "on_time": r["is_on_time_complete"],
                                "wall_sec": round(r["total_wall_clock_time"], 4),
                                "empty_ep_err": r["empty_endpoint_abs_error"],
                                "full_ep_err": r["full_endpoint_abs_error"],
                            }
                            for r in out["results"]
                        ],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        return 0

    if args.stage == "s1":
        summary = run_s1_stage(
            assets=assets,
            run_dir=run_dir,
            slices=args.slices,
            methods=args.methods,
            retry_failed=bool(args.retry_failed),
            **shared_exec_kwargs,
        )
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "planned_s1_samples": summary["planned_s1_samples"],
                    "session_newly_executed": summary["session_newly_executed"],
                    "session_skipped_existing": summary["session_skipped_existing"],
                    "budget_exhausted": summary["budget_exhausted"],
                    "budget_accounting": summary["budget_accounting"],
                    "s1_aggregates": summary["s1_aggregates"],
                    "b1_paired_comparisons": summary["b1_paired_comparisons"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.stage == "s0_s1":
        s0_res = run_s0_stage(assets, run_dir)
        if not s0_res["s0_passed"]:
            print(
                json.dumps(
                    {
                        "run_dir": str(run_dir),
                        "s0_passed": False,
                        "failed_checks": s0_res["failed_checks"],
                        "error": "Stage S0 failed; Stage S1 execution aborted.",
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 1
        summary = run_s1_stage(
            assets=assets,
            run_dir=run_dir,
            slices=args.slices,
            methods=args.methods,
            retry_failed=bool(args.retry_failed),
            **shared_exec_kwargs,
        )
        print(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "s0_passed": True,
                    "planned_s1_samples": summary["planned_s1_samples"],
                    "budget_accounting": summary["budget_accounting"],
                    "s1_aggregates": summary["s1_aggregates"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    raise ValueError(f"Unhandled stage: {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
