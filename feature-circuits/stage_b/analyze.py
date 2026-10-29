"""Paired subject-cluster inference, frozen selection and inspectable evidence."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from protocol import (benjamini_hochberg, cluster_statistics, direction_metrics,
                      effect_gate, file_sha)
from run import (context, examples_for, journal, load_targets, now, read_json,
                 script_hashes, write_csv, write_json)


def read_trials(output, split):
    folder = output / split
    manifest = read_json(folder / "completed.json")
    if manifest["status"] != "PASS":
        raise ValueError(f"Incomplete {split} inference")
    frames = []
    for name, sha in manifest["csv_hashes"].items():
        if file_sha(folder / name) != sha:
            raise ValueError(f"Inference CSV changed: {name}")
        frames.append(pd.read_csv(folder / name))
    frame = pd.concat(frames, ignore_index=True)
    expected_ids = {e["sample_id"] for e in examples_for(output, split)}
    for _, part in frame.groupby(["node_id", "method"]):
        if len(part) != len(expected_ids) or set(part.sample_id) != expected_ids:
            raise ValueError("Features were not evaluated on the identical complete sample set")
    if frame.duplicated(["node_id", "method", "sample_id"]).any():
        raise ValueError("Duplicate measurements")
    np.testing.assert_allclose(frame.delta_margin, frame.original_margin - frame.ablated_margin,
                               atol=2e-9, rtol=2e-9)
    return frame


def summarize(frame, config):
    keys = ["split", "group", "method", "candidate_rank", "node_id", "target_node_id",
            "submodule", "layer", "token_position", "feature_id", "sfc_ie_score"]
    rows = []
    for identity, part in frame.groupby(keys, sort=True):
        row = dict(zip(keys, identity))
        signed = cluster_statistics(part.delta_margin.to_numpy(), part.cluster_id.to_numpy(),
            seed=config["seed"], key=list(identity), repeats=config["bootstrap_repeats"])
        magnitude = cluster_statistics(part.abs_delta_margin.to_numpy(), part.cluster_id.to_numpy(),
            seed=config["seed"], key=[*identity, "absolute"], repeats=config["bootstrap_repeats"])
        row.update(n_samples=signed["n_samples"], n_clusters=signed["n_clusters"],
                   mean_delta_margin=signed["mean"], std_delta_margin=signed["std"],
                   ci_low=signed["ci_low"], ci_high=signed["ci_high"], p_value=signed["p_value"],
                   mean_absolute_delta_margin=magnitude["mean"],
                   absolute_ci_low=magnitude["ci_low"], absolute_ci_high=magnitude["ci_high"],
                   clean_activation_frequency=float((part.clean_feature_activation > 1e-6).mean()),
                   mean_intervention_l2=float(part.intervention_l2.mean()),
                   clean_margin_positive_fraction=float(part.clean_margin_positive.mean()),
                   ablated_margin_positive_fraction=float(part.ablated_margin_positive.mean()))
        row.update(direction_metrics(part.delta_margin.to_numpy(), np.sign(row["sfc_ie_score"]),
                                     config["numerical"]["effect_epsilon"]))
        rows.append(row)
    result = pd.DataFrame(rows)
    result["q_value"] = np.nan
    for _, indices in result.groupby(["split", "group", "method"]).groups.items():
        result.loc[indices, "q_value"] = benjamini_hochberg(result.loc[indices, "p_value"])
    return result


def comparison(frame, config, targets):
    rows = []
    matches = {int(r["candidate_rank"]): r for r in targets if r["group"] == "matched"}
    for (split, method), part in frame.groupby(["split", "method"]):
        for comparator in ("random", "matched"):
            c = part[part.group == "sfc"]
            d = part[part.group == comparator]
            paired = c.merge(d, on=["candidate_rank", "sample_id", "cluster_id"],
                             suffixes=("_sfc", "_control"), validate="one_to_one")
            if len(paired) != len(c):
                raise ValueError("Control comparison dropped observations")
            paired["difference"] = paired.abs_delta_margin_sfc - paired.abs_delta_margin_control
            for rank, pair in paired.groupby("candidate_rank"):
                stats = cluster_statistics(pair.difference.to_numpy(), pair.cluster_id.to_numpy(),
                    seed=config["seed"], key=[split, method, comparator, int(rank)],
                    repeats=config["bootstrap_repeats"])
                rows.append(dict(split=split, method=method, comparator=comparator,
                    candidate_rank=int(rank), comparison_level="feature_pair", **stats,
                    mean_abs_effect_sfc=float(pair.abs_delta_margin_sfc.mean()),
                    mean_abs_effect_control=float(pair.abs_delta_margin_control.mean()),
                    match_within_tolerance=(matches[int(rank)]["match_within_tolerance"]
                                            if comparator == "matched" else None)))
            # Equal weights for the fixed 20 nodes, then resample shared subjects.
            aggregate = paired.groupby(["sample_id", "cluster_id"], as_index=False).agg(
                difference=("difference", "mean"), candidate=("abs_delta_margin_sfc", "mean"),
                control=("abs_delta_margin_control", "mean"))
            stats = cluster_statistics(aggregate.difference.to_numpy(), aggregate.cluster_id.to_numpy(),
                seed=config["seed"], key=[split, method, comparator, "fixed_panel"],
                repeats=config["bootstrap_repeats"])
            rows.append(dict(split=split, method=method, comparator=comparator,
                candidate_rank=0, comparison_level="fixed_20_node_panel", **stats,
                mean_abs_effect_sfc=float(aggregate.candidate.mean()),
                mean_abs_effect_control=float(aggregate.control.mean()),
                match_within_tolerance=all(r["match_within_tolerance"] for r in matches.values())
                if comparator == "matched" else None))
            if comparator == "matched":
                good_ranks = [rank for rank, r in matches.items() if r["match_within_tolerance"]]
                good_pairs = paired[paired.candidate_rank.isin(good_ranks)]
                if len(good_ranks) >= 1:
                    aggregate = good_pairs.groupby(["sample_id", "cluster_id"], as_index=False).agg(
                        difference=("difference", "mean"), candidate=("abs_delta_margin_sfc", "mean"),
                        control=("abs_delta_margin_control", "mean"))
                    stats = cluster_statistics(aggregate.difference.to_numpy(), aggregate.cluster_id.to_numpy(),
                        seed=config["seed"], key=[split, method, comparator, "qualified_subset"],
                        repeats=config["bootstrap_repeats"])
                    rows.append(dict(split=split, method=method, comparator=comparator,
                        candidate_rank=0, comparison_level="qualified_matched_subset", **stats,
                        mean_abs_effect_sfc=float(aggregate.candidate.mean()),
                        mean_abs_effect_control=float(aggregate.control.mean()),
                        match_within_tolerance=True, matched_node_pairs=len(good_ranks)))
    result = pd.DataFrame(rows).rename(columns={"mean": "mean_abs_effect_difference",
                                               "std": "std_paired_difference"})
    result["q_value"] = np.nan
    for _, indices in result.groupby(["split", "method", "comparison_level"]).groups.items():
        result.loc[indices, "q_value"] = benjamini_hochberg(result.loc[indices, "p_value"])
    return result


def row_at(summary, rank, method):
    selected = summary[(summary.group == "sfc") & (summary.candidate_rank == rank)
                       & (summary.method == method)]
    if len(selected) != 1:
        raise ValueError("Missing or duplicated candidate summary")
    return selected.iloc[0].to_dict()


def paired_support(primary, secondary):
    return bool((secondary["ci_low"] > 0 or secondary["ci_high"] < 0)
                and primary["mean_delta_margin"] * secondary["mean_delta_margin"] > 0)


def development(output):
    output, config, candidates = context(output)
    folder = output / "development"
    folder.mkdir(exist_ok=False)
    frame = read_trials(output, "evaluation")
    summary = summarize(frame, config)
    controls = comparison(frame, config, load_targets(output))
    decisions = []
    for candidate in candidates:
        rank = candidate["candidate_rank"]
        primary, secondary = row_at(summary, rank, "mean"), row_at(summary, rank, "counterfactual")
        gate = effect_gate(primary, config["criteria"])
        support = paired_support(primary, secondary)
        decisions.append(dict(candidate_rank=rank, node_id=candidate["node_id"],
            primary_gate=gate, counterfactual_support=support,
            eligible_for_confirmation=gate and support,
            expected_effect_sign=int(np.sign(primary["mean_delta_margin"]))))
    write_csv(folder / "causal_effect_summary.csv", summary)
    write_csv(folder / "control_comparison.csv", controls)
    write_csv(folder / "decisions.csv", decisions)
    write_json(folder / "decisions.json", dict(time_utc=now(),
        protocol_sha256=file_sha(output / "protocol.json"),
        development_data_sha256=read_json(output / "evaluation/completed.json")["csv_hashes"],
        eligible_ranks=[r["candidate_rank"] for r in decisions if r["eligible_for_confirmation"]],
        all_20_will_be_measured_in_confirmation=True, criteria=config["criteria"],
        counterfactual_support="95% CI excludes zero and sign agrees with primary",
        code_sha256=script_hashes()))
    journal(output, "development_decisions_frozen", eligible=len([r for r in decisions if r["eligible_for_confirmation"]]))


def final_analysis(output):
    output, config, candidates = context(output)
    if (output / "stage_B_report.md").exists() or (output / "causal_effect_summary.csv").exists():
        raise FileExistsError("Final analysis artifacts already exist")
    decisions = pd.read_csv(output / "development/decisions.csv")
    frozen = read_json(output / "development/decisions.json")
    if sorted(decisions.loc[decisions.eligible_for_confirmation, "candidate_rank"].tolist()) != sorted(frozen["eligible_ranks"]):
        raise ValueError("Development CSV decisions disagree with their frozen manifest")
    if frozen["protocol_sha256"] != file_sha(output / "protocol.json"):
        raise ValueError("Protocol changed after development decisions")
    frames = [read_trials(output, n) for n in ("evaluation", "confirmation")]
    frame = pd.concat(frames, ignore_index=True)
    summary = summarize(frame, config)
    targets = load_targets(output)
    controls = comparison(frame, config, targets)
    dev = summary[summary.split == "evaluation"]
    conf = summary[summary.split == "confirmation"]
    selected, all_decisions = [], []
    for candidate in candidates:
        rank = candidate["candidate_rank"]
        a, b = row_at(dev, rank, "mean"), row_at(conf, rank, "mean")
        ca, cb = row_at(dev, rank, "counterfactual"), row_at(conf, rank, "counterfactual")
        frozen_pass = rank in frozen["eligible_ranks"]
        confirm_pass = effect_gate(b, config["criteria"])
        replicated_sign = a["mean_delta_margin"] * b["mean_delta_margin"] > 0
        secondary_pass = paired_support(a, ca) and paired_support(b, cb)
        valid = frozen_pass and confirm_pass and replicated_sign and secondary_pass
        contrasts = controls[(controls.split == "confirmation") & (controls.method == "mean")
                             & (controls.candidate_rank == rank)]
        control_supported = (len(contrasts) == 2 and (contrasts.ci_low > 0).all()
                             and (contrasts.q_value <= config["criteria"]["fdr"]).all()
                             and bool(contrasts[contrasts.comparator == "matched"].match_within_tolerance.iloc[0]))
        reasons = []
        if not frozen_pass: reasons.append("development_gate_or_paired_support_failed")
        if not confirm_pass: reasons.append("confirmation_primary_gate_failed")
        if not replicated_sign: reasons.append("signed_effect_did_not_replicate")
        if not secondary_pass: reasons.append("counterfactual_cross_baseline_support_failed")
        all_decisions.append(dict(candidate_rank=rank, node_id=candidate["node_id"],
            causal_validated=valid, control_supported=control_supported, reason=";".join(reasons) or "passed",
            development_mean_delta=a["mean_delta_margin"], confirmation_mean_delta=b["mean_delta_margin"],
            confirmation_ci_low=b["ci_low"], confirmation_ci_high=b["ci_high"],
            confirmation_q_value=b["q_value"]))
        if valid:
            result = dict(candidate, **{k: b[k] for k in ["n_samples", "n_clusters", "mean_delta_margin",
                "std_delta_margin", "mean_absolute_delta_margin", "ci_low", "ci_high", "q_value",
                "expected_direction_consistency", "direction_consistency_among_changed", "changed_fraction"]},
                primary_method="mean", development_mean_delta_margin=a["mean_delta_margin"],
                development_ci_low=a["ci_low"], development_ci_high=a["ci_high"],
                counterfactual_mean_delta_margin=cb["mean_delta_margin"],
                counterfactual_ci_low=cb["ci_low"], counterfactual_ci_high=cb["ci_high"],
                causal_validated=True, control_supported=control_supported,
                phase_c_priority="higher" if control_supported else "causal_effect_only",
                replication="disjoint novel-subject evaluation and confirmation",
                intervention_error_handling="retain_original_clean_residual")
            for contrast in contrasts.to_dict("records"):
                key = contrast["comparator"]
                result[f"vs_{key}_mean_abs_effect_difference"] = contrast["mean_abs_effect_difference"]
                result[f"vs_{key}_ci_low"] = contrast["ci_low"]
                result[f"vs_{key}_ci_high"] = contrast["ci_high"]
            selected.append(result)
    write_csv(output / "ablation_per_sample.csv", frame)
    write_csv(output / "causal_effect_summary.csv", summary)
    write_csv(output / "control_comparison.csv", controls)
    quality = []
    for candidate in candidates:
        rank = candidate["candidate_rank"]
        c = next(r for r in targets if r["candidate_rank"] == rank and r["group"] == "sfc")
        m = next(r for r in targets if r["candidate_rank"] == rank and r["group"] == "matched")
        quality.append(dict(candidate_rank=rank, target_node_id=c["node_id"], control_node_id=m["node_id"],
            target_mean_abs_activation=c["calibration_mean_abs_activation"],
            control_mean_abs_activation=m["calibration_mean_abs_activation"],
            activation_ratio=(m["calibration_mean_abs_activation"] + 1e-6) / (c["calibration_mean_abs_activation"] + 1e-6),
            target_activation_frequency=c["calibration_activation_frequency"],
            control_activation_frequency=m["calibration_activation_frequency"],
            frequency_difference=abs(m["calibration_activation_frequency"] - c["calibration_activation_frequency"]),
            counterfactual_delta_ratio=(m["calibration_mean_abs_counterfactual_delta"] + 1e-6) /
                (c["calibration_mean_abs_counterfactual_delta"] + 1e-6),
            within_tolerance=m["match_within_tolerance"], matching_eligible_count=m["matching_eligible_count"]))
    write_csv(output / "matching_quality.csv", quality)
    write_csv(output / "concept_decisions.csv", all_decisions)
    empty_columns = [*candidates[0], "n_samples", "n_clusters", "mean_delta_margin", "std_delta_margin",
                     "mean_absolute_delta_margin", "ci_low", "ci_high", "q_value", "causal_validated",
                     "control_supported", "phase_c_priority"]
    write_csv(output / "validated_concepts.csv", selected, columns=empty_columns if not selected else None)
    strata = frame[frame.group == "sfc"].groupby(
        ["split", "method", "candidate_rank", "node_id", "case"], as_index=False).agg(
            n_samples=("delta_margin", "size"), mean_delta_margin=("delta_margin", "mean"),
            mean_absolute_delta_margin=("abs_delta_margin", "mean"))
    write_csv(output / "number_stratified_effects.csv", strata)
    correlations = correlate(summary)
    write_json(output / "ie_effect_correlations.json", correlations)
    plot_results(output, frame, summary, selected, config)
    audit = read_json(output / "resource_audit.json")
    immutable = {"core_source_sha256_unchanged": all(file_sha(info["path"]) == info["sha256"]
                 for info in audit["core_sources"].values()),
                 "all_19_sae_sha256_unchanged": all(file_sha(info["path"]) == info["sha256"]
                 for info in audit["sae_weights"]),
                 "circuit_sha256_unchanged": file_sha(audit["circuit"]["path"]) == audit["circuit"]["sha256"]}
    immutable["original_data_sha256_unchanged"] = all(file_sha(v["path"]) == v["sha256"]
                                                       for v in audit["original_data"].values())
    if not all(immutable.values()):
        raise AssertionError("An original model resource changed")
    write_json(output / "final_validation.json", dict(time_utc=now(), status="PASS", **immutable,
        measured_rows=len(frame), candidate_nodes=20, control_nodes=40,
        validated_concepts=len(selected), control_supported_concepts=sum(r["control_supported"] for r in selected),
        script_hashes=script_hashes(), output_hashes={p.name: file_sha(p) for p in output.glob("*.csv")}))
    report(output, frame, summary, controls, candidates, selected, all_decisions, correlations, config)
    journal(output, "stage_b_complete", measured_rows=len(frame), validated_concepts=len(selected),
            control_supported_concepts=sum(r["control_supported"] for r in selected))


def correlate(summary):
    from scipy.stats import pearsonr, spearmanr
    rows = []
    for (split, method), part in summary[summary.group == "sfc"].groupby(["split", "method"]):
        for measure, x, y in [
            ("signed_ie_vs_signed_mean", part.sfc_ie_score, part.mean_delta_margin),
            ("absolute_ie_vs_mean_absolute_effect", part.sfc_ie_score.abs(), part.mean_absolute_delta_margin)]:
            p, s = pearsonr(x, y), spearmanr(x, y)
            rows.append(dict(split=split, method=method, relationship=measure, n_nodes=len(part),
                             pearson=float(p.statistic), spearman=float(s.statistic),
                             interpretation="descriptive; nodes and shared samples are dependent"))
    return rows


def plot_results(output, frame, summary, selected, config, suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#252525", "text.color": "#252525",
                         "pdf.fonttype": 42})
    folder = output / "figures"
    folder.mkdir(exist_ok=bool(suffix))
    blue, orange, gray = "#285F9A", "#C47A24", "#80868D"
    conf = summary[(summary.split == "confirmation") & (summary.group == "sfc")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    failed_matches = read_json(output / "design/completed.json")["unmatched_ranks"]
    match_label = "Matched / nearest" if failed_matches else "Activation matched"
    for ax, method in zip(axes, ("mean", "counterfactual")):
        part = conf[conf.method == method]
        ax.scatter(part.sfc_ie_score, part.mean_delta_margin, color=blue, s=34)
        ax.errorbar(part.sfc_ie_score, part.mean_delta_margin,
                    yerr=np.vstack((part.mean_delta_margin - part.ci_low,
                                    part.ci_high - part.mean_delta_margin)),
                    fmt="none", ecolor=gray, alpha=0.5, linewidth=0.8)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set(xlabel="Original SFC IE (negative-margin metric)",
               ylabel="Mean original - intervened logit margin", title=method.capitalize() + " replacement")
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("SFC IE and measured single-feature effects\nConfirmation: 100 prompts / 50 subject pairs; 95% cluster bootstrap CI")
    fig.canvas.draw()
    for ax, method in zip(axes, ("mean", "counterfactual")):
        label_scatter(ax, conf[conf.method == method])
    save_figure(fig, folder / ("ie_vs_ablation" + suffix))

    part = conf[conf.method == "mean"].sort_values("mean_delta_margin")
    fig, ax = plt.subplots(figsize=(10, 8.5), constrained_layout=True)
    validated = {r["node_id"] for r in selected}
    for i, r in enumerate(part.itertuples()):
        color = blue if r.mean_delta_margin >= 0 else orange
        ax.plot([r.ci_low, r.ci_high], [i, i], color=color, linewidth=1.4)
        ax.plot(r.mean_delta_margin, i, "o", color=color,
                markerfacecolor=color if r.node_id in validated else "white", markersize=6)
    ax.set_yticks(range(len(part)),
                  [f"#{r.candidate_rank} {r.submodule} / pos {r.token_position} / f{r.feature_id}"
                   for r in part.itertuples()])
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set(xlabel="Mean original - mean-ablated logit margin (95% CI)",
           title="Top-20 candidate effects on independent confirmation subjects\nFilled markers: replicated causal concepts; open markers: remaining candidates")
    ax.grid(axis="x", alpha=0.15)
    save_figure(fig, folder / ("top20_effects" + suffix))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, method in zip(axes, ("mean", "counterfactual")):
        for i, (group, color, label) in enumerate([
            ("sfc", blue, "SFC Top-20"), ("random", gray, "Uniform random"),
            ("matched", orange, match_label)]):
            subset = frame[(frame.split == "confirmation") & (frame.method == method) & (frame.group == group)]
            per_sample = subset.groupby(["sample_id", "cluster_id"], as_index=False).abs_delta_margin.mean()
            stats = cluster_statistics(per_sample.abs_delta_margin.to_numpy(), per_sample.cluster_id.to_numpy(),
                seed=config["seed"], key=["plot", method, group], repeats=config["bootstrap_repeats"])
            ax.errorbar(stats["mean"], i,
                        xerr=[[stats["mean"] - stats["ci_low"]], [stats["ci_high"] - stats["mean"]]],
                        fmt="o", color=color, capsize=4)
            number = f'{stats["mean"]:.3f}' if stats["mean"] >= 0.001 else f'{stats["mean"]:.2e}'
            ax.annotate(number, (stats["mean"], i),
                        xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9)
        ax.set_yticks([0, 1, 2], ["SFC Top-20", "Uniform random", match_label])
        ax.set_xlim(left=0)
        ax.set_ylim(-0.5, 2.6)
        ax.invert_yaxis()
        ax.set(xlabel="Mean absolute logit-margin effect (95% CI)", title=method.capitalize() + " replacement")
        ax.grid(axis="x", alpha=0.15)
    fig.suptitle("Fixed candidate and control panels on confirmation subjects\n"
                 f"20 nodes per panel; {len(failed_matches)} matches fail calibration tolerances; 95% subject-cluster CI")
    save_figure(fig, folder / ("control_effects" + suffix))


def label_scatter(ax, part):
    """Keep every rank visible without moving data points or adding dependencies."""
    from matplotlib.transforms import Bbox
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    pixels = ax.transData.transform(part[["sfc_ie_score", "mean_delta_margin"]].to_numpy())
    occupied = []
    offsets = [(6, 6), (6, -12), (-20, 6), (-20, -12),
               (6, 18), (6, -24), (-26, 18), (-26, -24),
               (18, 6), (18, -12), (-36, 6), (-36, -12),
               (18, 24), (18, -30), (-36, 24), (-36, -30)]
    def overlap(a, b):
        return max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    for row in part.sort_values("candidate_rank").itertuples():
        label = str(row.candidate_rank)
        probe = ax.text(0, 0, label, fontsize=8)
        size = probe.get_window_extent(renderer)
        probe.remove()
        anchor = ax.transData.transform((row.sfc_ie_score, row.mean_delta_margin))
        options = []
        for dx, dy in offsets:
            factor = fig.dpi / 72
            box = Bbox.from_bounds(anchor[0] + dx * factor - 1,
                                   anchor[1] + dy * factor - 2, size.width + 2, size.height + 2)
            collision = sum(overlap(box, other) for other in occupied)
            collision += sum(overlap(box, Bbox.from_bounds(x - 4, y - 4, 8, 8)) for x, y in pixels)
            outside = box.width * box.height - overlap(box, ax.bbox)
            options.append((10000 * (collision + max(outside, 0)) + dx * dx + dy * dy, dx, dy, box))
        _, dx, dy, box = min(options, key=lambda item: item[0])
        annotation = ax.annotate(label, (row.sfc_ie_score, row.mean_delta_margin),
            xytext=(dx, dy), textcoords="offset points", fontsize=8,
            arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.45, shrinkA=1, shrinkB=4))
        annotation.set_in_layout(False)
        occupied.append(box)


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    for ext in ("png", "pdf"):
        destination = path.with_suffix("." + ext)
        if destination.exists():
            raise FileExistsError(destination)
        fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


def report(output, frame, summary, controls, candidates, selected, decisions, correlations, config,
           name="stage_B_report.md", image_suffix=""):
    from datetime import datetime, timedelta, timezone
    audit = read_json(output / "resource_audit.json")
    integrity = read_json(output / "split_integrity.json")
    noop = read_json(output / "noop/completed.json")
    design = read_json(output / "design/completed.json")
    conf = summary[(summary.split == "confirmation") & (summary.group == "sfc")]
    primary = conf[conf.method == "mean"].sort_values("candidate_rank")
    primary_valid = {r["candidate_rank"] for r in selected}
    supported = sum(r["control_supported"] for r in selected)
    contrasts = controls[(controls.split == "confirmation") & (controls.candidate_rank == 0)]
    baseline = frame[frame.split == "confirmation"].drop_duplicates("sample_id")
    weak = primary[(primary.mean_delta_margin.abs() < config["criteria"]["min_abs_mean_effect"])
                   | ((primary.ci_low <= 0) & (primary.ci_high >= 0))]
    lines = ["# 阶段 B：Simple Agreement SAE 特征筛选与独立因果验证", "",
        f"报告生成时间（Asia/Taipei）：{datetime.now(timezone(timedelta(hours=8))).isoformat()}。仅执行阶段 B；未训练模型或 SAE，未重跑电路发现或阶段 A 图片。", "",
        f"**结果：20 个原始候选中，{len(selected)} 个满足预先冻结的重复验证规则；其中 {supported} 个还通过两种逐特征对照的效应优势检查。**",
        "这证明相应层/子模块/位置上的 SAE 坐标干预能改变任务输出；它不单独证明该特征的人类语义标签或 Token→Concept→Output 路径。", "",
        "## 目的、假设与预先冻结的协议", "",
        "检验高 SFC IE 是否对应实际单特征输出效应，是否优于同位置随机及激活匹配对照，以及是否在独立主语上重复出现。候选、词表、划分、种子、阈值在任何正式评价推理前冻结于 `protocol.json`。", "",
        "允许正负效应。Δ = 原始 Margin − 干预 Margin；正值表示干预降低正确答案优势，负值表示干预提高该优势。IE 只是筛选证据，不等同于真实消融效应。", "",
        "## 原始资源与复用", "",
        f"- Python：`{audit['python']}`；版本 `{audit['python_version'].splitlines()[0]}`。",
        f"- GPU：{audit['gpu']}；PyTorch {audit['versions']['torch']}；nnsight {audit['versions']['nnsight']}。",
        f"- 模型：`{config['model']}`，缓存 revision `{config['revision']}`，全程离线加载。",
        f"- 图 11 电路：`{config['circuit']}`，SHA-256 `{audit['circuit']['sha256']}`。",
        "- 使用仓库 `load_saes_and_submodules` 加载原 19 个 SAE，复用 `Submodule` 的实际 Hook 定义。模型、SAE 均为 eval，无梯度更新。",
        "- 所有核心源码、原电路和 19 个 SAE 的哈希在结束时复核未变，详见 `resource_audit.json` 和 `final_validation.json`。", "",
        "## 特征选择", "",
        "对实际 `SparseAct.act[position, feature]` 按 |IE| 排序，保留原 Top-20，排除 `res/resc`。节点使用 submodule、layer、feature_id、token_position 完整标识。前 20 名实际均为正 IE，未人为补入负节点，也未删除原候选。",
        "原 `circuit.py` 的发现指标为 incorrect − correct，即本报告 Margin 的负值；其 patch − clean IE 与本报告 Original − Ablated 的符号约定一致。IE 来自配对替换，故与反事实干预的基准更直接可比。", "",
        "## 数据独立性与新刺激", "",
        f"原训练文件 {integrity['original_train_rows']} 条、测试文件 {integrity['original_test_rows']} 条，各只有 {integrity['original_train_subject_pairs']} 个不同主语词对，全部 {integrity['original_train_test_subject_pair_overlap']} 对交叠。发现集覆盖 {integrity['discovery_subject_pairs']} 对。原测试文件曾参与阶段 A 评价，不能声称是新的独立测试。",
        "因此排除**全部**原 simple_train 和 simple_test 的主语，以预先列出的英语可数名词单复数词对构造同一 `The + subject` 模板。只按分词长度、词形和历史曝光筛选，不按模型正确率或干预结果筛选；答案沿用原来的 is/are、does/do、goes/go、has/have。",
        "这些是公开保存的真实语言实验刺激，并非模拟模型输出。所有 Margin 和消融效应均由已缓存的真实 Pythia 推理产生。新词表包含不同语义类型的可数名词，结论限定于这套新词汇刺激，不能声称是自然语料分布的无偏估计。", "",
        "| 用途 | 主语词对 | 样本数 | 用法 |", "|---|---:|---:|---|",
        "| 校准 | 24 | 48 | 固定均值基线、激活属性和对照身份 |",
        "| 调试 | 6 | 12 | No-op、原函数核对、5 特征小测 |",
        "| 初步评价 | 50 | 100 | 执行冻结规则并保存候选决定 |",
        "| 独立确认 | 50 | 100 | 决定冻结后才运行真实推理 |", "",
        "四组的主语、clean/patch prompt 和反向词对均不交叠；每对主语保留单复数两种方向，重复答案不冒充独立观测。原数据全部排除，历史手工使用记录无法完全复原的局限已显式记录。", "",
        "## 干预实现与正确性", "",
        "在原 SAE 训练 Hook 上仅替换一个位置的一个特征：`x′ = x + (b − f_i) W_dec[:, i]`。这与 `decode(f′) + (x − decode(f))` 代数等价，保留原 clean 重建误差，避免额外重建其他特征引入的漂移。其他位置/Hook 不施加干预，后续网络正常重新计算；不要求重新 encode 后的非正交 SAE 坐标不变。", "",
        "主干预 b 为独立校准集 patch 激活的全局固定均值，不随评价 batch 改变。辅助干预 b 为同一样本反事实 patch prompt 的对应激活。原 SFC `run_with_ablations(..., handle_errors='keep')` 用于直接数值核对，原核心文件未修改。", "",
        f"No-op 检查覆盖 {noop['full_logit_noop_hooks']} 个不同 Hook；差量干预 No-op 最大误差为 0，原函数核对 {noop['original_function_comparisons']} 次，最大 Margin 差为 {noop['max_reference_margin_error']:.6g}。误差细节及 float32 重建诊断见 `noop/` 与 `implementation_notes.md`。",
        "先完成 No-op，再完成 5 个候选 × 12 样本 × 2 种干预以及小规模两组对照；全部通过唯一行、有限值、Margin 差值和共同基线检查后才扩展至 Top-20。", "",
        "## 统计与筛选规则", "",
        f"种子 {config['seed']}，batch {config['batch_size']}，float32，eager attention，关闭 TF32。每种干预/每个节点均使用完全相同的 100 个样本。",
        f"报告样本标准差、平均 Δ、平均 |Δ| 和 {config['bootstrap_repeats']} 次主语词对级 Bootstrap 95% CI。词对两种数方向共同重采样，n=50 个独立实验单位。显著性采用词对均值的随机符号翻转（对称零假设），主候选每种干预的 20 个检验分别 BH 校正；对照每种干预的 40 个逐节点比较另行校正。",
        "因果通过规则在评价和确认两组均要求：均值 CI 不跨 0、|平均 Δ|≥0.05 logit、BH q≤0.05、超过 5e−4 的变化占比≥10%、变化样本中与实测均值同向的比例≥65%，两组均值同号；反事实替换还需在两组均 CI 不跨 0 且与主干预同号。方向不要求等于 IE 预测。",
        "`expected_direction_consistency` 的分母为全部样本（数值零值计为不一致）；另列变化样本中的方向一致率，避免稀疏激活被悄悄排除。对照优势是额外证据，不作为输出因果效应存在的必要条件。", "",
        "## 实测结果", "",
        f"确认集原始平均 Margin={baseline.original_margin.mean():.4f}；Margin>0 比例={baseline.clean_margin_positive.mean():.1%}。未按基线预测正确性丢弃样本。",
        "",
        "| 原排名 | 节点（位置均为 1） | IE | 平均 Δ | 95% CI | q | 实测同向率（变化样本） | 因果通过 |", "|---:|---|---:|---:|---|---:|---:|---|",
    ]
    for r in primary.itertuples():
        lines.append(f"| {r.candidate_rank} | {r.submodule}:f{r.feature_id} | {r.sfc_ie_score:.3f} | {r.mean_delta_margin:.4f} | [{r.ci_low:.4f}, {r.ci_high:.4f}] | {r.q_value:.4g} | {r.direction_consistency_among_changed:.1%} | {'是' if r.candidate_rank in primary_valid else '否'} |")
    lines += ["", "![IE 与真实干预](figures/ie_vs_ablation.png)", "",
              "![Top-20 效应及区间](figures/top20_effects.png)", "",
              "## 与两组对照比较", "",
              "随机对照在相同子模块/层/位置的完整特征字典中均匀抽样，只排除候选及已用控制身份，不按 IE 或是否激活筛选。激活匹配对照基于校准集的 mean|activation|、activation frequency 及配对激活差进行匹配，不使用输出效应选择。每候选各 1 个随机与匹配控制。",
              f"匹配不达预定容差的排名：{design['unmatched_ranks'] or '无'}。没有强行把最近邻当作合格匹配；不达标时相关激活匹配优越性不能成立。",
              "以下区间直接对同样本的 |Δ_SFC|−|Δ_control| 做配对词对级重采样，避免以两组 CI 是否重叠推断差异。固定 20 节点等权；置信区间只反映新主语变动，不包含重新抽取控制特征的随机性。", "",
              "| 干预 | 对照面板 | SFC mean absolute Δ | Control mean absolute Δ | 配对差 | 95% CI |", "|---|---|---:|---:|---:|---|"]
    for r in contrasts.itertuples():
        label = r.comparator + ("（仅合格匹配子集）" if r.comparison_level == "qualified_matched_subset" else "（固定20节点，含失配时见标记）")
        lines.append(f"| {r.method} | {label} | {r.mean_abs_effect_sfc:.4f} | {r.mean_abs_effect_control:.4f} | {r.mean_abs_effect_difference:.4f} | [{r.ci_low:.4f}, {r.ci_high:.4f}] |")
    lines += ["", "![三组干预效应](figures/control_effects.png)", "", "## IE 与干预的一致性", ""]
    for row in correlations:
        if row["split"] == "confirmation":
            lines.append(f"- {row['method']} / {row['relationship']}：Pearson={row['pearson']:.3f}，Spearman={row['spearman']:.3f}（20 个相关节点，描述性）。")
    lines += ["", "IE 与效应关系用于检验近似归因的排序，不将相关性本身当作因果验证。原发现主语与本次新词汇不同，且 mean 替换与 paired IE 的干预基准不同。", "",
              "## 验证概念与进入阶段 C", "",
              f"可供阶段 C 直接加载的完整身份及实测效应已写入 `validated_concepts.csv`，共 {len(selected)} 个。其中 `phase_c_priority=higher` 的 {supported} 个还具备对随机和合格匹配对照的个体优势证据。"]
    if selected:
        lines += ["", "| 节点 | 确认 mean Δ | 确认 paired Δ | 对照支持 |", "|---|---:|---:|---|"]
        for r in sorted(selected, key=lambda r: abs(r["mean_delta_margin"]), reverse=True):
            lines.append(f"| {r['submodule']} / layer {r['layer']} / pos {r['token_position']} / f{r['feature_id']} | {r['mean_delta_margin']:.4f} | {r['counterfactual_mean_delta_margin']:.4f} | {'是' if r['control_supported'] else '尚不足'} |")
        lines += ["", "这些概念可进入下一阶段作为目标坐标；本次没有运行 Token→Concept 归因、联合路径干预或方法对比。尚需独立语义检查，不能仅凭特征编号命名为某个人类概念。"]
    else:
        lines += ["", "没有节点满足冻结的全部规则，不能据此宣布已得到可靠概念集合；保留空表和未通过原因，不放宽阈值以制造成功。"]
    lines += ["", "## 未通过节点、局限与研究问题回答", "",
              f"主干预均值较弱或 CI 跨零的原候选排名：{weak.candidate_rank.tolist() or '无'}。所有节点均保留在结果中；独立效应弱不等于无用，可能来自冗余、协同、输入异质性或干预基准差异，本实验没有区分这些解释。", "",
              "- RQ1：由真实单坐标干预结果作答，逐节点见上表；不能把整个 SFC 的忠实度外推为每个节点都有效。",
              f"- RQ2：见配对差及 `control_comparison.csv`；{supported} 个验证概念有逐特征双对照优势。一个固定控制实现不能代表所有随机/匹配控制，失配结果不可过度解释。",
              f"- RQ3：{len(selected)} 个节点在主语互斥的评价与确认集上达到同号、幅度、区间、FDR 和跨基准支持规则。对新模板、新任务、其他模型/SAE 的稳定性尚未检验。",
              "- 所有 Top-20 原 IE 为正，因此本次无法评价负 IE 候选的总体可靠性；代码和规则允许负向效应，未强制单向筛选。",
              "- 名词类别与原人称/职业词汇存在分布差异；推理验证使用真实模型，但新刺激本身是模板化作者词表，并非额外自然语料测试集。",
              "- 不同层 SAE 坐标可能表征同一潜在信息；20 个节点及多个效果相关，不能当作 20 个独立机制。组合消融可作为后续阶段 B 补充，当前未据此进行无必要扩展。", "",
              "## 重现与证据文件", "",
              "新实验使用独立输出目录；`stage_b/README_zh.md` 给出顺序命令。每次执行命令、代码哈希、失败原因和完成标记见 `execution.jsonl`；实际绝对路径与权重哈希见 `resource_audit.json`；每组具体刺激见 `datasets/`；控制选择及属性见 `design/`。", "",
              "最终表：`candidate_features.csv`、`ablation_per_sample.csv`、`causal_effect_summary.csv`、`control_comparison.csv`、`validated_concepts.csv`。未通过原因见 `concept_decisions.csv`，单复数异质性见 `number_stratified_effects.csv`。图片同时保存 PNG 和 PDF。", ""]
    text = "\n".join(lines)
    if image_suffix:
        for figure in ("ie_vs_ablation", "top20_effects", "control_effects"):
            text = text.replace(f"figures/{figure}.png", f"figures/{figure}{image_suffix}.png")
    with (output / name).open("x", encoding="utf-8") as f:
        f.write(text)
