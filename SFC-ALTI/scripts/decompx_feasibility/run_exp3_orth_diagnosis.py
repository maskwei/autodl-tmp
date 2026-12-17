#!/usr/bin/env python3
"""Experiment 3 Runner (decompx_orth_diagnosis_v1): Multi-layer SAE vs OP-SAE geometric diagnosis.

Outputs:
  results/decompx_feasibility/decompx_orth_diagnosis_v1/<split>/<sae_set>/
    - summary.json
    - metrics.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

from sfc_alti.io_utils import bootstrap_ci  # noqa: E402
from sfc_alti.decompx_feasibility.metrics_and_eval import (  # noqa: E402
    compute_comp_suff_single,
    paired_noninferiority_ci,
)
from sfc_alti.decompx_feasibility.orth_diagnosis import diagnose_multilayer_propagation  # noqa: E402


def run_exp3(args: argparse.Namespace) -> Dict[str, Any]:
    fcfg = C.load_feasibility_yaml(args.config)
    exp_cfg = fcfg["exp3_orth_diagnosis"]
    sae_set = args.sae_set or fcfg["model"]["default_sae_set"]
    model, tokenizer, metadata, base_cfg, rows, train = C.load_model_and_data(
        fcfg, split=args.split, device=args.device, backend_override=args.backend, fit_pca=True
    )
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    saes = C.load_saes_for_set(fcfg, base_cfg, metadata, device, sae_set=sae_set, layers=list(range(L)))

    rank = C.resolve_rank(args.rank, saes)
    pca_bases, pca_stats = C.fit_training_pca(model, tokenizer, base_cfg, train, range(L), rank)
    out_dir = C.resolve_output_dir(fcfg, exp_cfg["experiment_id"], f"{args.split}/{sae_set}",
                                   args.run_id, metadata["fixture"])

    depths = [int(dp) for dp in exp_cfg["depths"] if 1 <= int(dp) <= L]
    methods = tuple(exp_cfg["methods"])
    lam = float(fcfg["model"]["op_sae_lambda"])
    seed = int(fcfg["data"]["seed"])
    ratios = tuple(fcfg["exp0_baseline"]["comp_suff_ratios"])
    agg = str(fcfg["exp0_baseline"]["comp_suff_aggregation"])

    flat_rows: List[Dict[str, Any]] = []
    comp_by_method: Dict[str, List[float]] = {}
    suff_by_method: Dict[str, List[float]] = {}
    smax_by_method_depth: Dict[str, List[float]] = {}

    atol = float(fcfg["exp0_baseline"]["equivalence_atol"])
    spectral_tol = float(exp_cfg["spectral_tolerance"])
    for row in rows:
        batch = C.encode_row(tokenizer, row, base_cfg, device)
        ids_list = batch["input_ids"][0].tolist()
        diag = diagnose_multilayer_propagation(
            model=model,
            batch=batch,
            saes=saes,
            rank=rank,
            lam=lam,
            depths=depths,
            methods=methods,
            pca_bases=pca_bases,
            bias_decomp_type=str(exp_cfg["bias_decomp_type"]),
            power_iters=int(exp_cfg["power_iters"]),
            seed=seed,
        )
        target_class = diag["target_class"]
        for mname, mres in diag["methods"].items():
            if max(mres["final_logit_recon_error"], mres["max_layer_reconstruction_error"]) > atol:
                raise RuntimeError(f"{row['sample_id']} {mname}: contribution conservation failed")
            cs = compute_comp_suff_single(
                model, ids_list, mres["margin_scores"], target_class, ratios=ratios, aggregation=agg
            )
            comp_val = cs["metrics"]["comp"]
            suff_val = cs["metrics"]["suff"]
            comp_by_method.setdefault(mname, []).append(comp_val)
            suff_by_method.setdefault(mname, []).append(suff_val)

            last_lm = mres["layer_metrics"][-1]
            rec = {
                "sample_id": row["sample_id"],
                "seq_len": len(ids_list),
                "method": mname,
                "comp": comp_val,
                "suff": suff_val,
                "aopc": cs["metrics"]["aopc"],
                "final_margin_rel_error": mres["final_margin_rel_error"],
                "final_logit_rel_error": mres["final_logit_rel_error"],
                "effective_decoder_ranks": diag["effective_active_decoder_ranks"],
                "layer_metrics": mres["layer_metrics"],
                "bias_logits": mres["unallocated_bias_logits"],
                "last_layer_cosine_vs_dense": last_lm["cosine_vs_dense"],
                "last_layer_rel_error_vs_dense": last_lm["rel_error_vs_dense"],
                "mean_unattributed_residual_ratio": float(
                    np.mean([lm["unattributed_residual_ratio"] for lm in mres["layer_metrics"]])
                ),
            }
            for dp, sp in mres["spectral_by_depth"].items():
                rec[f"sigma_max_L{dp}"] = sp["sigma_max"]
                rec[f"sigma_convergence_L{dp}"] = sp["rel_convergence"]
                rec[f"sigma_converged_L{dp}"] = sp["rel_convergence"] <= spectral_tol
                if rec[f"sigma_converged_L{dp}"]:
                    smax_by_method_depth.setdefault(f"{mname}__L{dp}", []).append(sp["sigma_max"])
            flat_rows.append(rec)

    # Aggregate paired CIs and non-inferiority vs Dense-DecompX
    thresh = fcfg["acceptance_thresholds"]
    reps = int(fcfg["exp0_baseline"]["bootstrap_repetitions"])
    summary_methods: Dict[str, Any] = {}
    dense_comp = comp_by_method.get("Dense-DecompX", [])
    dense_suff = suff_by_method.get("Dense-DecompX", [])

    for mname in comp_by_method:
        m_summary: Dict[str, Any] = {
            "comp": bootstrap_ci(comp_by_method[mname], seed=seed, repetitions=reps),
            "suff": bootstrap_ci(suff_by_method[mname], seed=seed, repetitions=reps),
            "sigma_max_by_depth": {
                f"L{dp}": float(np.mean(smax_by_method_depth[f"{mname}__L{dp}"]))
                for dp in depths
                if f"{mname}__L{dp}" in smax_by_method_depth
            },
        }
        if mname != "Dense-DecompX" and len(dense_comp) >= 2:
            m_summary["non_inferiority_comp_vs_dense"] = paired_noninferiority_ci(
                comp_by_method[mname],
                dense_comp,
                margin=float(thresh["comp_noninferiority_margin"]),
                higher_is_better=True,
                seed=seed,
                repetitions=reps,
            )
            m_summary["non_inferiority_suff_vs_dense"] = paired_noninferiority_ci(
                suff_by_method[mname],
                dense_suff,
                margin=float(thresh["suff_noninferiority_margin"]),
                higher_is_better=False,
                seed=seed,
                repetitions=reps,
            )
        summary_methods[mname] = m_summary

    summary = {
        "experiment_id": exp_cfg["experiment_id"],
        "split": args.split,
        "sae_set": sae_set,
        "rank": rank,
        "depths": depths,
        "num_rows": len(rows),
        "pca_stats": pca_stats,
        "provenance": C.dataset_provenance(metadata, rows, train),
        "spectral_operator": "frozen linear source-token stack, none bias allocation",
        "spectral_convergence_coverage": {key: len(vals) for key, vals in smax_by_method_depth.items()},
        "paired_op_sae_minus_control": _paired_op_sae(flat_rows, seed, reps),
        "methods": summary_methods,
    }
    C.write_stage_outputs(out_dir, summary, flat_rows)
    print(f"[Exp3] Completed {len(rows)} rows ({sae_set}) -> {out_dir}")
    return summary


def _paired_op_sae(records, seed, reps):
    by_method = {}
    for record in records:
        by_method.setdefault(record["method"], {})[record["sample_id"]] = record
    candidate = by_method.get("OP-SAE-DecompX")
    if candidate is None:
        return {}
    result = {}
    for name, control in by_method.items():
        if name == "OP-SAE-DecompX":
            continue
        if candidate.keys() != control.keys():
            raise RuntimeError(f"Unaligned samples for {name}")
        keys = ("comp", "suff", "aopc", "final_margin_rel_error", "last_layer_rel_error_vs_dense")
        result[name] = {k: bootstrap_ci([candidate[i][k] - control[i][k] for i in candidate], seed, reps)
                        for k in keys}
        for key in next(iter(candidate.values())):
            if key.startswith("sigma_max_"):
                suffix = key.removeprefix("sigma_max_")
                gate = f"sigma_converged_{suffix}"
                diffs = [candidate[i][key] - control[i][key] for i in candidate
                         if candidate[i][gate] and control[i][gate]]
                result[name][key] = bootstrap_ci(diffs, seed, reps)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Experiment 3: OP-SAE vs SAE Multi-Layer Diagnosis")
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", choices=("sanity", "dev"), default="sanity")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", choices=("fixture",))
    ap.add_argument("--run-id")
    ap.add_argument("--sae-set", default=None)
    ap.add_argument("--rank", type=int, default=None)
    args = ap.parse_args()
    run_exp3(args)


if __name__ == "__main__":
    main()
