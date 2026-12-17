#!/usr/bin/env python3
"""Measure local and downstream effects of compressing one DecompX hook."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

from sfc_alti.decompx_feasibility.compression_analysis import (
    evaluate_layer_compression,
    summarize_compression_records,
)
from sfc_alti.decompx_feasibility.decompx_core import DecompXConfig, decompx_forward
from sfc_alti.decompx_feasibility.metrics_and_eval import compute_nae, compute_spearman
from sfc_alti.decompx_feasibility.sae_subspace import apply_subspace_to_contributions


def _compute_hook_target_gradients(model, batch, layers, target_class):
    """Ordinary margin sensitivity at the actual clean BERT endpoint."""
    saved = {}
    handles = []

    def capture(layer):
        def hook(_module, _inputs, output):
            saved[layer] = output
        return hook

    for layer in layers:
        module = model.bert.encoder.layer[layer].attention.output.LayerNorm
        handles.append(module.register_forward_hook(capture(layer)))
    try:
        with torch.enable_grad():
            word = model.get_input_embeddings()(batch["input_ids"]).detach().requires_grad_(True)
            kwargs = {key: value for key, value in batch.items() if key != "input_ids"}
            logits = model(inputs_embeds=word, **kwargs).logits[0]
            margin = logits[target_class] - logits[1 - target_class]
            grads = torch.autograd.grad(margin, tuple(saved[l] for l in layers))
    finally:
        for handle in handles:
            handle.remove()
    with torch.no_grad():
        if not torch.allclose(logits, model(**batch).logits[0], atol=3e-5, rtol=0):
            raise RuntimeError("Hook gradient was evaluated away from the clean prediction")
    return {l: grad[0].detach() for l, grad in zip(layers, grads)}


def _downstream_measure(model, batch, source, layer_idx, mode, atol, operator):
    if operator.left is None:
        return {"downstream_score_nae": 0.0, "downstream_score_spearman": 1.0,
                "downstream_logit_reconstruction_error": source.final_logit_recon_error,
                "downstream_unallocated_margin": float(source.bias_logits[source.target_class]
                                                      - source.bias_logits[1 - source.target_class])}

    def splice(layer, contribution, bias, _hidden):
        if layer != layer_idx:
            return contribution, bias
        projected, _ = apply_subspace_to_contributions(operator, contribution)
        return projected, bias + (contribution - projected).sum(dim=1)

    out = decompx_forward(model, batch, DecompXConfig(bias_decomp_type=mode), layer_hook_fn=splice)
    if out.final_logit_recon_error > atol or not torch.isfinite(out.margin_scores).all():
        raise RuntimeError("Single-hook propagation failed the finite/logit reconstruction check")
    s0, s1 = (x[1:-1].cpu().numpy() for x in (source.margin_scores, out.margin_scores))
    t = source.target_class
    return {"downstream_score_nae": compute_nae(s1, s0),
            "downstream_score_spearman": compute_spearman(s1, s0),
            "downstream_logit_reconstruction_error": out.final_logit_recon_error,
            "downstream_unallocated_margin": float(out.bias_logits[t] - out.bias_logits[1 - t])}


def run_exp1(args):
    cfg = C.load_feasibility_yaml(args.config)
    exp = cfg["exp1_projection"]
    sae_set = args.sae_set or cfg["model"]["default_sae_set"]
    model, tokenizer, metadata, base, rows, train = C.load_model_and_data(
        cfg, args.split, args.device, args.backend, fit_pca=True,
    )
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    layers = list(range(L)) if args.all_layers else [l for l in exp["initial_layers"] if l < L]
    if not layers:
        raise ValueError("No valid SAE layers selected")
    saes = C.load_saes_for_set(cfg, base, metadata, device, sae_set, layers)
    rank = C.resolve_rank(args.rank, saes)
    pca_bases, pca_stats = C.fit_training_pca(model, tokenizer, base, train, layers, rank)
    out = C.resolve_output_dir(cfg, exp["experiment_id"], f"{args.split}/{sae_set}", args.run_id, metadata["fixture"])
    mode = exp["bias_decomp_type"]
    atol = float(cfg["exp0_baseline"]["equivalence_atol"])
    dx_cfg = DecompXConfig(bias_decomp_type=mode, record_layers=tuple(layers), record_layer_contributions=False)
    records = []
    for row in rows:
        batch = C.encode_row(tokenizer, row, base, device)
        dx = decompx_forward(model, batch, dx_cfg)
        if dx.final_logit_recon_error > atol:
            raise RuntimeError(f"{row['sample_id']}: dense DecompX logit reconstruction failed")
        g_targets = _compute_hook_target_gradients(model, batch, layers, dx.target_class)
        for l in layers:
            def downstream(operator):
                return _downstream_measure(model, batch, dx, l, mode, atol, operator)

            result = evaluate_layer_compression(
                l, dx.hook_contributions[l], dx.hook_hiddens[l], saes[l], rank,
                g_target=g_targets[l], pca_basis=pca_bases[l], lam=float(cfg["model"]["op_sae_lambda"]),
                methods=exp["methods"], input_ids=batch["input_ids"][0].tolist(), tokenizer=tokenizer,
                seed=cfg["data"]["seed"], downstream_check=downstream,
            )
            records.extend({"sample_id": row["sample_id"], **rec} for rec in result.values())
    summary = {"experiment_id": exp["experiment_id"], "split": args.split, "sae_set": sae_set,
               "rank": rank, "layers": layers, "num_rows": len(rows), "pca_stats": pca_stats,
               "E_target_scope": "ordinary clean margin gradient proxy",
               "downstream_scope": "one hook, actual subsequent DecompX propagation, content token margin",
               "provenance": C.dataset_provenance(metadata, rows, train),
               "aggregated": summarize_compression_records(records)}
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
    ap.add_argument("--rank", type=int)
    ap.add_argument("--all-layers", action="store_true")
    ap.add_argument("--run-id")
    run_exp1(ap.parse_args())


if __name__ == "__main__":
    main()
