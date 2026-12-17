#!/usr/bin/env python3
"""Unattended AutoDL CLI runner for Note 45 Fast SSP.

Supports running individual stages (exact, preflight, local, pilot, freeze,
test1000, summary) as well as two safe composite workflows:
  - dev-pipeline : pytest -> exact -> preflight -> local -> pilot -> freeze (approve=False)
                   Stops before approval so human review can inspect results and set thresholds.
  - test1000     : Runs approved test1000; with --auto-resume it automatically continues
                   across session_target_sec pauses until complete.

Safety defaults: --run and --confirm-full are disabled by default, freeze is never
auto-approved, and test1000 still enforces StageRunner's approved manifest gate.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfc_alti.ssp_fast.config import FastConfig, STAGES
from sfc_alti.ssp_fast.methods import DEFAULT_LOCAL_METHODS
from sfc_alti.ssp_fast.stages import DEFAULT as DEFAULT_CANDIDATE, StageRunner


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _run_pytest() -> None:
    _log("Running unit tests: python -m pytest -q tests/test_ssp_fast.py")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_ssp_fast.py"],
        cwd=str(ROOT),
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"pytest failed with exit code {proc.returncode}; aborting.")
    _log("Unit tests passed.")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Note 45 Fast SSP AutoDL CLI Runner")
    p.add_argument(
        "--stage",
        required=True,
        choices=(*STAGES, "dev-pipeline"),
        help="Stage to run, or 'dev-pipeline' to run exact->preflight->local->pilot->freeze(unapproved).",
    )
    p.add_argument("--run", action="store_true", help="Actually execute work (default: False / disabled).")
    p.add_argument("--run-name", default="fast_ssp_v2", help="Output subdirectory under results/ssp_fast_45/.")
    p.add_argument("--candidate", default=DEFAULT_CANDIDATE, help="Candidate method name.")
    p.add_argument(
        "--local-methods",
        nargs="+",
        default=list(DEFAULT_LOCAL_METHODS),
        help="Methods for the local stage.",
    )
    p.add_argument("--expand", action="store_true", help="In pilot, expand from 4 to all 32 validation rows.")
    p.add_argument("--approve", action="store_true", help="In freeze, write approved manifest (requires thresholds).")
    p.add_argument("--tests-passed", action="store_true", help="Confirm server pytest passed before approving freeze.")
    p.add_argument("--confirm-full", action="store_true", help="Explicit confirmation required for test1000.")
    p.add_argument("--summary-stage", default="pilot", choices=("pilot", "test1000"))

    # Policy / budget parameters
    p.add_argument("--target-hours", type=float, default=4.0)
    p.add_argument("--max-comp-abs-delta", type=float, default=None)
    p.add_argument("--max-suff-abs-delta", type=float, default=None)
    p.add_argument("--min-input-spearman", type=float, default=None)
    p.add_argument("--max-relative-l2", type=float, default=None)
    p.add_argument("--session-target-sec", type=int, default=7200)
    p.add_argument("--session-reserve-sec", type=int, default=600)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--input-batch", type=int, default=16)
    p.add_argument("--alti-root", default="/root/autodl-tmp/transformer-contributions")

    # Unattended helpers
    p.add_argument("--skip-tests", action="store_true", help="Skip pytest at the start of dev-pipeline.")
    p.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically continue across 'paused' session boundaries until the stage completes.",
    )
    p.add_argument("--max-sessions", type=int, default=24, help="Safety cap for --auto-resume loops.")
    return p.parse_args()


def _build_config(args: argparse.Namespace) -> FastConfig:
    return FastConfig(
        name=args.run_name,
        batch=args.batch,
        input_batch=args.input_batch,
        alti_root=args.alti_root,
        session_target_sec=args.session_target_sec,
        session_reserve_sec=args.session_reserve_sec,
        target_hours=args.target_hours,
        max_comp_abs_delta=args.max_comp_abs_delta,
        max_suff_abs_delta=args.max_suff_abs_delta,
        min_input_spearman=args.min_input_spearman,
        max_relative_l2=args.max_relative_l2,
    )


def _execute_with_resume(
    runner: StageRunner,
    stage: str,
    *,
    auto_resume: bool,
    max_sessions: int,
    **kwargs,
):
    session = 0
    while True:
        session += 1
        _log(f"Starting stage={stage} (session {session})")
        result = runner.execute(stage, **kwargs)
        _log(f"Stage={stage} session {session} finished: {json.dumps(result, ensure_ascii=False, default=str)}")
        if not isinstance(result, dict) or result.get("status") != "paused":
            return result
        if not auto_resume:
            _log(f"Stage={stage} paused at session boundary. Re-run with the same command (or --auto-resume) to continue.")
            return result
        if session >= max_sessions:
            raise RuntimeError(f"Reached --max-sessions={max_sessions} while stage={stage} is still paused.")


def main() -> None:
    args = _parse_args()
    cfg = _build_config(args)
    runner = StageRunner(cfg, run=args.run, confirm_full=args.confirm_full)

    if not args.run:
        res = runner.execute(args.stage if args.stage != "dev-pipeline" else "preflight")
        _log(f"Dry run (pass --run to execute): {res}")
        return

    if args.stage == "dev-pipeline":
        if not args.skip_tests:
            _run_pytest()
        _execute_with_resume(runner, "exact", auto_resume=False, max_sessions=1)
        _execute_with_resume(runner, "preflight", auto_resume=False, max_sessions=1)
        _execute_with_resume(
            runner,
            "local",
            auto_resume=args.auto_resume,
            max_sessions=args.max_sessions,
            local_methods=tuple(args.local_methods),
        )
        _execute_with_resume(
            runner,
            "pilot",
            auto_resume=args.auto_resume,
            max_sessions=args.max_sessions,
            candidate=args.candidate,
            expand=args.expand,
        )
        if args.expand:
            _execute_with_resume(
                runner,
                "freeze",
                auto_resume=False,
                max_sessions=1,
                candidate=args.candidate,
                approve=False,
                tests_passed=False,
            )
            _log(
                f"dev-pipeline complete. Review {cfg.out / 'pilot' / 'summary' / args.candidate} "
                f"and {cfg.out / 'freeze' / f'{args.candidate}.json'} before approving freeze."
            )
        else:
            _log(
                f"dev-pipeline finished 4-row pilot for {args.candidate}. "
                "Inspect pilot/summary and re-run with --expand (or --stage pilot --expand) to run all 32 validation rows."
            )
        return

    _execute_with_resume(
        runner,
        args.stage,
        auto_resume=args.auto_resume,
        max_sessions=args.max_sessions,
        candidate=args.candidate,
        local_methods=tuple(args.local_methods),
        expand=args.expand,
        approve=args.approve,
        tests_passed=args.tests_passed,
        summary_stage=args.summary_stage,
    )


if __name__ == "__main__":
    main()
