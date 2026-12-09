#!/usr/bin/env python3
"""Confidence intervals and paired deltas around the exact official Comp/Suff."""
import argparse,csv,json,statistics,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from sfc_alti.io_utils import read_json,write_json,bootstrap_ci
from scripts.official_comp_suff import notebook_metrics

def summarize(output,run_dir=ROOT/"results/bert/bert_sst2",bootstrap_repetitions=None):
    output=Path(output).resolve();run_dir=Path(run_dir).resolve()
    if not output.is_relative_to(ROOT.resolve()):raise ValueError("Output outside project")
    result=read_json(output/"summary.json")
    manifest=read_json(run_dir/"manifest.json")
    seed=manifest["config"]["seed"]
    repetitions=bootstrap_repetitions or manifest["config"]["bootstrap_repetitions"]
    comp=read_json(output/"data/AUPC/bert_sst2_comp_bins.json")
    suff=read_json(output/"data/AUPC/bert_sst2_suff_bins.json")
    scores=notebook_metrics(comp,suff)
    if "ours" not in scores:raise ValueError("Official ALTI baseline missing")
    n=result["sample_count"]
    alignment=read_json(output/"sample_alignment.json")["included"]
    if len(alignment)!=n or len({r["sample_id"] for r in alignment})!=n:
        raise ValueError("Sample alignment incomplete/duplicated")
    reference=output.parent/"original_alti"
    reference_verified=False
    if output.name=="all" and (reference/"summary.json").exists():
        old=read_json(reference/"summary.json")
        for key in ("model_fingerprint","dataset_fingerprint","consider_first_rows","split","bins"):
            if old["protocol"][key]!=result["protocol"][key]:raise ValueError("Reference baseline protocol differs")
        old_comp=read_json(reference/"data/AUPC/bert_sst2_comp_bins.json")["ours"]
        old_suff=read_json(reference/"data/AUPC/bert_sst2_suff_bins.json")["ours"]
        if comp["ours"]!=old_comp or suff["ours"]!=old_suff:
            raise ValueError("Recomputed ALTI probabilities differ from the audited baseline")
        reference_verified=True
    rows=[];detail={}
    for name in result["methods"]:
        official="ours" if name=="original_alti" else name
        if official not in scores:raise ValueError("Method missing from probability curves")
        intervals={};deltas={}
        for kind in ("comp","suff"):
            values=scores[official][kind]["per_sample"]
            baseline=scores["ours"][kind]["per_sample"]
            if len(values)!=n or len(baseline)!=n:raise ValueError("Methods are not sample aligned")
            if any(len(curve)!=6 for curve in (comp if kind=="comp" else suff)[official]):
                raise ValueError("Official six-bin curve expected")
            if kind=="comp" and any(comp[official][i][0]!=comp["ours"][i][0] for i in range(n)):
                raise ValueError("Methods use different original probabilities")
            interval=bootstrap_ci(values,seed,repetitions)
            # Preserve upstream statistics.mean for the point estimate.
            interval["mean"]=scores[official][kind]["mean"]
            if interval["mean"]!=result["methods"][name][kind]["mean"]:
                raise ValueError("Official point estimate changed")
            paired=[v-b for v,b in zip(values,baseline)]
            delta=bootstrap_ci(paired,seed,repetitions)
            delta["mean"]=statistics.mean(paired)
            intervals[kind]=interval;deltas[kind]=delta
        row={"method":name,"Comp":intervals["comp"]["mean"],
             "Comp CI low":intervals["comp"]["ci_low"],"Comp CI high":intervals["comp"]["ci_high"],
             "Suff":intervals["suff"]["mean"],"Suff CI low":intervals["suff"]["ci_low"],
             "Suff CI high":intervals["suff"]["ci_high"],"delta Comp":deltas["comp"]["mean"],
             "delta Suff":deltas["suff"]["mean"],"n":n}
        rows.append(row)
        detail[name]={"comp":intervals["comp"],"suff":intervals["suff"],
                     "comp_difference_vs_original":deltas["comp"],"suff_difference_vs_original":deltas["suff"]}
    summary={"methods":detail,"table":rows,"sample_count":n,
        "sample_ids":[r["sample_id"] for r in alignment],"protocol":result["protocol"],
        "statistics":{"confidence":.95,"method":"sample percentile bootstrap","repetitions":repetitions,
            "seed":seed,"deltas":"paired per-sample method minus original ALTI, same resamples",
            "point_estimate":"unmodified official notebook statistics.mean of five drops / 6",
            "reference_baseline_probabilities_exactly_verified":reference_verified}}
    write_json(output/"comparison_summary.json",summary)
    csv_path=output/"comparison.csv";temp=csv_path.with_suffix(".csv.tmp")
    with temp.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    temp.replace(csv_path)
    md_path=output/"comparison.md"
    columns=list(rows[0])
    lines=["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |"]
    for row in rows:
        lines.append("| "+" | ".join(str(row[k]) if k in ("method","n") else f"{row[k]:.6f}" for k in columns)+" |")
    md_path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path,default=ROOT/"results/bert/bert_sst2")
    args=parser.parse_args()
    summarize(args.output,args.run_dir)
