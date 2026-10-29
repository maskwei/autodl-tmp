#!/usr/bin/env python3
"""CPU verification and visual polish of an already completed Stage B run.

Scientific CSVs are immutable. Initial generated report/plots are preserved.
"""
import argparse

import numpy as np
import pandas as pd

from analyze import paired_support, plot_results, report, row_at
from protocol import effect_gate, file_sha, verify_splits
from run import (context, examples_for, journal, jsonlines, load_targets, now,
                 read_json, script_hashes, write_csv, write_json, REPO)


def review(output):
    output, config, candidates = context(output)
    receipt = read_json(output / "final_validation.json")
    for name, sha in receipt["output_hashes"].items():
        if file_sha(output / name) != sha:
            raise AssertionError(f"Scientific result changed: {name}")
    splits = {n: examples_for(output, n) for n in config["split_lemmas"]}
    old = jsonlines(REPO / "data/simple_train.json") + jsonlines(REPO / "data/simple_test.json")
    verify_splits(splits, {e[k] for e in old for k in ("clean_prefix", "patch_prefix")})
    frame = pd.read_csv(output / "ablation_per_sample.csv")
    summary = pd.read_csv(output / "causal_effect_summary.csv")
    controls = pd.read_csv(output / "control_comparison.csv")
    selected = pd.read_csv(output / "validated_concepts.csv").to_dict("records")
    decisions = pd.read_csv(output / "concept_decisions.csv")
    if set(r["node_id"] for r in selected) != set(decisions.loc[decisions.causal_validated, "node_id"]):
        raise AssertionError("Concept CSV and decision table disagree")
    np.testing.assert_allclose(frame.delta_margin, frame.original_margin - frame.ablated_margin,
                               atol=2e-9, rtol=2e-9)
    if frame.duplicated(["split", "node_id", "method", "sample_id"]).any():
        raise AssertionError("Duplicate sample/node/method identity")
    if (frame.groupby(["split", "sample_id"]).original_margin.agg(lambda x: x.max() - x.min()) > 1e-9).any():
        raise AssertionError("Different features or control groups have different clean baselines")
    details = []
    for candidate in candidates:
        rank = candidate["candidate_rank"]
        reasons = []
        for split in ("evaluation", "confirmation"):
            s = summary[summary.split == split]
            a, b = row_at(s, rank, "mean"), row_at(s, rank, "counterfactual")
            criterion = config["criteria"]
            if not (a["ci_low"] > 0 or a["ci_high"] < 0): reasons.append(split + ": CI includes zero")
            if abs(a["mean_delta_margin"]) < criterion["min_abs_mean_effect"]: reasons.append(split + ": abs(mean) < 0.05")
            if a["q_value"] > criterion["fdr"]: reasons.append(split + ": q > 0.05")
            if a["direction_consistency_among_changed"] < criterion["min_direction_consistency"]:
                reasons.append(split + ": direction consistency < 0.65")
            if a["changed_fraction"] < criterion["min_changed_fraction"]: reasons.append(split + ": changed fraction < 0.1")
            if not paired_support(a, b): reasons.append(split + ": counterfactual support fails")
        dev = row_at(summary[summary.split == "evaluation"], rank, "mean")
        conf = row_at(summary[summary.split == "confirmation"], rank, "mean")
        if dev["mean_delta_margin"] * conf["mean_delta_margin"] <= 0:
            reasons.append("signed replication fails")
        valid = next(r["causal_validated"] for r in decisions.to_dict("records") if r["candidate_rank"] == rank)
        if bool(valid) != (not reasons):
            raise AssertionError("Frozen gates and recorded selection disagree")
        details.append(dict(candidate_rank=rank, node_id=candidate["node_id"], causal_validated=valid,
                            failure_details="; ".join(reasons) or "passed",
                            evaluation_direction_consistency=dev["direction_consistency_among_changed"],
                            confirmation_direction_consistency=conf["direction_consistency_among_changed"],
                            confirmation_mean_delta=conf["mean_delta_margin"]))
    write_csv(output / "concept_failure_details.csv", details)
    plot_results(output, frame, summary, selected, config, suffix="_reviewed")
    report(output, frame, summary, controls, candidates, selected, decisions.to_dict("records"),
           read_json(output / "ie_effect_correlations.json"), config,
           name="stage_B_report_reviewed.md", image_suffix="_reviewed")
    reviewed_path = output / "stage_B_report_reviewed.md"
    text = reviewed_path.read_text(encoding="utf-8")
    extra = ["## 未通过门槛的具体原因", "",
             "这些节点仍有可测的输出效应，未通过严格稳定性/幅度门槛不能解释为无用。", "",
             "| 原排名 | 完整身份 | 未通过原因 |", "|---:|---|---|"]
    for r in details:
        if not r["causal_validated"]:
            identity = r["node_id"].replace("|", " / ")
            extra.append(f"| {r['candidate_rank']} | {identity} | {r['failure_details']} |")
    text = text.replace("## 重现与证据文件", "\n".join(extra) + "\n\n## 重现与证据文件")
    reviewed_path.write_text(text, encoding="utf-8")
    # Preserve the earlier generated presentation before making the reviewed
    # report canonical. No model, circuit, raw inference CSV or old figure changes.
    with (output / "stage_B_report_initial.md").open("xb") as f:
        f.write((output / "stage_B_report.md").read_bytes())
    (output / "stage_B_report.md").write_text(text, encoding="utf-8")
    write_json(output / "artifact_review.json", dict(time_utc=now(),
        scientific_csv_sha256_unchanged=True, split_integrity_pass=True,
        frozen_selection_recomputed_identically=True, baseline_consistency_pass=True,
        measured_rows=len(frame), validated_concepts=len(selected),
        script_hashes=script_hashes(),
        reviewed_figure_hashes={p.name: file_sha(p) for p in (output / "figures").glob("*_reviewed.*")},
        report_sha256=file_sha(output / "stage_B_report.md"),
        note="Rendered label placement and tiny-value precision corrected; source statistics unchanged. Visual inspection is separate."))
    journal(output, "artifact_review_pass", command="review_outputs.py --output " + str(output),
            measured_rows=len(frame), concepts=len(selected), scientific_data_unchanged=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    review(parser.parse_args().output)
