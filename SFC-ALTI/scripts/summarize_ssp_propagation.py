"""Read-only cross-run aggregator for SSP Phase 2 stability, paired speedup, completion rates, and B2-vs-B1 analysis."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfc_alti.ssp_propagation.config import load_ssp2_config
from sfc_alti.ssp_propagation.persistence import write_json_atomic_strict
from sfc_alti.ssp_propagation.reporting import summarize_multi_run_stability


def _parse_seed_pairs(raw: Optional[List[str]]) -> Optional[List[Tuple[int, int]]]:
    if not raw:
        return None
    pairs: List[Tuple[int, int]] = []
    for item in raw:
        sep = ":" if ":" in item else ","
        parts = item.split(sep)
        if len(parts) != 2:
            raise ValueError(f"Invalid --seed-pairs entry {item!r}; expected 'seedA:seedInner' (e.g. '1043:42').")
        pairs.append((int(parts[0].strip()), int(parts[1].strip())))
    return pairs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only cross-run SSP Phase 2 stability & comparison summary.")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "ssp_propagation_v2.yaml"))
    p.add_argument("--run-dirs", nargs="+", required=True, help="List of SSP-2 run directories to aggregate.")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="Filter and validate expected seed_inner values.")
    p.add_argument(
        "--seed-pairs",
        nargs="+",
        type=str,
        default=None,
        help="Explicit (seed_A:seed_inner) pairs, e.g. 1043:42 1044:43 1045:44 for Mode C.",
    )
    p.add_argument(
        "--stability-mode",
        type=str,
        default="all",
        choices=["all", "A", "B", "C"],
        help="Stability mode to compute/prioritize: A (fixed top), B (fixed inner), C (independent pairs), or all.",
    )
    p.add_argument(
        "--experiment-plan",
        type=str,
        default=None,
        help="Optional explicit cross-run experiment_plan.json path for complete planned grid denominators.",
    )
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--out-json", type=str, default=None, help="Optional output JSON path")
    p.add_argument("--out-csv", type=str, default=None, help="Optional output stability CSV path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_ssp2_config(args.config)
    dirs = [Path(d) if Path(d).is_absolute() else (ROOT / d) for d in args.run_dirs]
    plan_path = None
    if args.experiment_plan:
        plan_path = Path(args.experiment_plan)
        if not plan_path.is_absolute():
            plan_path = ROOT / plan_path

    summary = summarize_multi_run_stability(
        dirs,
        seeds=args.seeds,
        seed_pairs=_parse_seed_pairs(args.seed_pairs),
        stability_mode=args.stability_mode,
        experiment_plan=plan_path,
        topk=args.topk,
        bootstrap_repetitions=int(cfg["statistics"].get("bootstrap_repetitions", 20000)),
        bootstrap_seed=int(cfg["statistics"].get("bootstrap_seed", 42)),
        cfg_decision=cfg.get("decision"),
    )

    if args.out_json:
        out_j = Path(args.out_json)
        if not out_j.is_absolute():
            out_j = ROOT / out_j
        write_json_atomic_strict(out_j, summary)

    if args.out_csv:
        out_c = Path(args.out_csv)
        if not out_c.is_absolute():
            out_c = ROOT / out_c
        out_c.parent.mkdir(parents=True, exist_ok=True)
        rows: List[Dict[str, Any]] = []
        for label, g in sorted(summary["groups"].items()):
            mode_a = next(iter(g["mode_A_fixed_top_varying_inner"].values()), None)
            mode_b = next(iter(g["mode_B_fixed_inner_varying_top"].values()), None)
            mode_c = g.get("mode_C_independent_seed_pairs")
            rows.append(
                {
                    "group": label,
                    "method_id": g["method_id"],
                    "M_A": g["M_A"],
                    "M_inner": g["M_inner"],
                    "planned_task_count": g["planned_task_count"],
                    "on_time_valid_task_count": g["on_time_valid_task_count"],
                    "task_completion_rate": g["task_completion_rate"],
                    "complete_seed_sample_rate": g["complete_seed_sample_rate"],
                    "math_failed_task_count": g["math_failed_task_count"],
                    "timeout_task_count": g["timeout_task_count"],
                    "dependency_failed_task_count": g["dependency_failed_task_count"],
                    "distinct_seed_A": str(g["distinct_seed_A"]),
                    "distinct_seed_inner": str(g["distinct_seed_inner"]),
                    "primary_pos_rel_l1": g["primary_position_stability_rel_l1"],
                    "mode_A_pos_rel_l1": mode_a["all_valid_positions"]["median_relative_l1"] if mode_a else None,
                    "mode_A_feat_rel_l1": mode_a["feature_space"]["median_relative_l1"] if mode_a else None,
                    "mode_B_pos_rel_l1": mode_b["all_valid_positions"]["median_relative_l1"] if mode_b else None,
                    "mode_C_pos_rel_l1": mode_c["all_valid_positions"]["median_relative_l1"] if mode_c else None,
                    "mean_joint_mae": g["mean_joint_mae_across_sentences"],
                    "median_wall_sec": g["median_wall_sec_across_sentences"],
                }
            )
        if rows:
            with out_c.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
