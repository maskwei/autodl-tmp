#!/usr/bin/env python3
"""Compare DecompX and project baselines on aligned feasibility rows."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

sys.path.insert(0, str(C.ROOT / "scripts"))

from sfc_alti import unified_margin as UM
from sfc_alti.attribution_graph import FrozenBert
from sfc_alti.io_utils import bootstrap_ci, read_json, write_json
from sfc_alti.topk_sae import sae_set_root
from sfc_alti.decompx_feasibility.decompx_core import (
    DecompXConfig,
    check_backward_equivalence,
    decompx_equivalent_backward,
    decompx_forward,
)
from sfc_alti.decompx_feasibility.metrics_and_eval import (
    compute_comp_suff_single,
    compute_nae,
    compute_single_token_deletion_effects,
    compute_spearman,
)


def _margin(logits, target_class):
    return logits[0, target_class] - logits[0, 1 - target_class]


def _word_gradient_scores(model, tokenizer, batch, target_class, steps):
    """Use word embeddings; BERT adds positions/types and applies embedding LN once."""
    ids = batch["input_ids"]
    kwargs = {key: value for key, value in batch.items() if key != "input_ids"}
    mask_ids = ids.clone()
    mask_ids[:, 1:-1] = tokenizer.mask_token_id
    with torch.no_grad():
        word = model.get_input_embeddings()(ids)
        baseline = model.get_input_embeddings()(mask_ids)
        endpoint = model(inputs_embeds=word, **kwargs).logits
        clean = model(**batch).logits
        if not torch.allclose(endpoint, clean, atol=3e-5, rtol=0):
            raise RuntimeError("Word embedding endpoint differs from the original prediction")
        baseline_margin = _margin(model(inputs_embeds=baseline, **kwargs).logits, target_class)
    with torch.enable_grad():
        x = word.detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(_margin(model(inputs_embeds=x, **kwargs).logits, target_class), x)
        grad_x_input = (grad * word)[0].sum(-1)
        grad_sum = torch.zeros_like(word)
        for i in range(steps):
            point = (baseline + ((i + 0.5) / steps) * (word - baseline)).detach().requires_grad_(True)
            (g,) = torch.autograd.grad(_margin(model(inputs_embeds=point, **kwargs).logits, target_class), point)
            grad_sum += g
    ig = ((word - baseline) * (grad_sum / steps))[0].sum(-1)
    ig_error = float((ig.sum() - (_margin(clean, target_class) - baseline_margin)).abs())
    return grad_x_input.detach().cpu().numpy(), ig.detach().cpu().numpy(), ig_error


def _concept_engine(model, tokenizer, saes, fcfg, sae_set):
    from topk_concept_pipeline import PreActivationReadout
    from sfc_alti.concept_integrated_gradients import ConceptIG, NUMERICS

    base = C.ROOT / fcfg["model"]["sae_run_base"]
    pipeline = sae_set_root(base, sae_set) / "concept_pipeline" / "v1"
    weights = read_json(pipeline / "concept_ig/frozen_causal_weights.json")
    sets = read_json(pipeline / "layers/layer_11/causal_selection.json")["feature_sets"]
    identity = read_json(pipeline / "identity.json")
    sae = saes[11]
    if identity["ig_readout"] == "preact":
        sae = PreActivationReadout(sae)
    settings = {**NUMERICS, "steps": identity["ig_steps"], "max_steps": identity["ig_max_steps"]}
    return ConceptIG(model, tokenizer, sae, sets["selected"]["11"], sets["activation_matched"]["11"], weights, settings)


def _concept_scores(engine, ids, target_class):
    _, word, baseline = engine.inputs(ids)
    features = engine.ids["selected"]
    weights = engine.weights["coefficients"][str(target_class)]

    def forward(x):
        return engine.target(x, features, weights)

    with torch.no_grad():
        delta = float((forward(word) - forward(baseline)).item())
    scores, _ = engine.adaptive_scalar(forward, word, baseline, delta, engine.numerics["max_steps"])
    return scores


def run_exp0(args):
    fcfg = C.load_feasibility_yaml(args.config)
    exp = fcfg["exp0_baseline"]
    model, tokenizer, metadata, cfg, rows, _ = C.load_model_and_data(fcfg, args.split, args.device, args.backend)
    device = next(model.parameters()).device
    sae_set = args.sae_set or fcfg["model"]["default_sae_set"]
    fixture = metadata["fixture"]
    out = C.resolve_output_dir(fcfg, exp["experiment_id"], f"{args.split}/{sae_set}",
                               args.run_id, fixture)
    saes = C.load_saes_for_set(fcfg, cfg, metadata, device, sae_set)
    concept = None if fixture else _concept_engine(model, tokenizer, saes, fcfg, sae_set)
    if not fixture:
        from official_comp_suff import official_scores
    records, audits = [], []
    atol = float(exp["equivalence_atol"])
    ratios, aggregation = exp["comp_suff_ratios"], exp["comp_suff_aggregation"]
    for row in rows:
        batch = C.encode_row(tokenizer, row, cfg, device)
        ids = batch["input_ids"][0].tolist()
        original = decompx_forward(model, batch, DecompXConfig(bias_decomp_type="absdot"))
        errors = [original.final_logit_recon_error, *original.layer_recon_errors.values(),
                  *original.hook_recon_errors.values()]
        if not np.isfinite(errors).all() or max(errors) > atol:
            raise RuntimeError(f"{row['sample_id']}: original DecompX reconstruction failed ({max(errors):.3g})")
        target = original.target_class

        if args.split == "sanity" or len(audits) < 10:
            for root in ("margin", "logit"):
                audit = check_backward_equivalence(model, batch, root=root, atol=atol)
                audits.append({"sample_id": row["sample_id"], **audit})
                if not all(audit["modes"][mode]["exact_equivalent"] for mode in ("none", "uniform")):
                    raise RuntimeError(f"{row['sample_id']}: equivalent backward parity failed for {root}")

        dx_none = decompx_forward(model, batch, DecompXConfig(bias_decomp_type="none"))
        backward = decompx_equivalent_backward(model, batch, root="margin", bias_decomp_type="none")
        grad, ig, ig_error = _word_gradient_scores(model, tokenizer, batch, target, int(exp["ig_steps"]))
        methods = {
            "Original_DecompX_absdot__margin": (original.margin_scores.cpu().numpy(), "margin"),
            "Original_DecompX_absdot__logit": (original.logit_scores.cpu().numpy(), "logit"),
            "DecompX_none__margin": (dx_none.margin_scores.cpu().numpy(), "margin"),
            "Equivalent_Backward_none__margin": (backward["scores"].cpu().numpy(), "margin"),
            "GradxInput__margin": (grad, "margin"),
            "IntegratedGradients__margin": (ig, "margin"),
        }
        fb = FrozenBert(model, saes, batch, concepts=None)
        if fb.target != target:
            raise RuntimeError("FrozenBert and DecompX targets differ")
        for name in ("AttnLRP_NoSAE", "SAE_Vanilla", "OP_SAE_OV", "OP_SAE_Single", "OP_SAE_Dual"):
            result = UM.unified_forward_backward(
                fb, tokenizer, method=name, root="margin",
                lam=float(fcfg["model"]["op_sae_lambda"]), use_gpu_cholesky=device.type == "cuda",
                check_tol=atol,
            )
            methods[f"{name}__margin"] = (result["token_scores"].detach().cpu().numpy(), "margin")
        if concept is not None:
            alti, logits = official_scores(model, batch, Path(cfg["alti_root"]))
            if int(logits.argmax()) != target:
                raise RuntimeError("ALTI and DecompX targets differ")
            methods["ALTI"] = (alti, None)
            methods["SFC_IG__concept"] = (_concept_scores(concept, ids, target), None)

        effects = {
            root: compute_single_token_deletion_effects(model, ids, target, root)[1:-1]
            for root in ("margin", "logit")
        }
        for name, (scores, root) in methods.items():
            cs = compute_comp_suff_single(model, ids, scores, target, ratios, aggregation)
            rec = {"sample_id": row["sample_id"], "method": name, "seq_len": len(ids),
                   "target_class": target, **cs["metrics"]}
            rec["spearman_del"] = None if root is None else compute_spearman(scores[1:-1], effects[root])
            rec["nae"] = None if root is None else compute_nae(scores[1:-1], effects[root])
            if name.startswith("Original_DecompX"):
                rec.update(runtime_sec=original.timings_sec["total"],
                           layer_max_abs=original.layer_recon_errors, layer_relative=original.layer_relative_errors,
                           hook_max_abs=original.hook_recon_errors, hook_relative=original.hook_relative_errors,
                           final_logit_max_abs=original.final_logit_recon_error)
            if name.startswith("IntegratedGradients"):
                rec["ig_completeness_abs"] = ig_error
            records.append(rec)

    seed, reps = fcfg["data"]["seed"], exp["bootstrap_repetitions"]
    keys = ("comp", "suff", "aopc", "spearman_del", "nae")
    by_method = {}
    for rec in records:
        by_method.setdefault(rec["method"], {})[rec["sample_id"]] = rec
    metrics = {name: {key: bootstrap_ci([rr[key] for rr in vals.values() if rr[key] is not None],
                                       seed=seed, repetitions=reps)
                      for key in keys} for name, vals in by_method.items()}
    pairing = {}
    ref = by_method["Original_DecompX_absdot__margin"]
    for method, values in by_method.items():
        if method.endswith("__logit") or method == "Original_DecompX_absdot__margin":
            continue
        if values.keys() != ref.keys():
            raise RuntimeError(f"{method}: unaligned sample IDs")
        pairing[method] = {
            k: bootstrap_ci([ref[i][k] - values[i][k] for i in ref
                            if ref[i][k] is not None and values[i][k] is not None],
                            seed=seed, repetitions=reps) for k in keys
        }
    summary = {"experiment_id": exp["experiment_id"], "split": args.split, "num_rows": len(rows),
               "provenance": C.dataset_provenance(metadata, rows), "methods": metrics,
               "paired_absdot_margin_minus_reference": pairing,
               "omitted_baselines": ["ALTI", "SFC_IG"] if fixture else [],
               "reconstruction_and_equivalence_passed": True,
               "aopc_protocol": "raw ALTI physical-deletion bins"}
    write_json(out / "equivalence_audit.json", {"audits": audits})
    C.write_stage_outputs(out, summary, records)
    print(out)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--split", choices=("sanity", "dev"), default="sanity")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", choices=("fixture",))
    ap.add_argument("--sae-set")
    ap.add_argument("--run-id")
    run_exp0(ap.parse_args())


if __name__ == "__main__":
    main()
