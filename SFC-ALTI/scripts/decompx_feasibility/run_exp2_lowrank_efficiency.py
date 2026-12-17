#!/usr/bin/env python3
"""Measure single FFN blocks and full attribution on aligned, unpadded inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

from sfc_alti.io_utils import write_json
from sfc_alti.decompx_feasibility.complexity_and_profiler import (
    benchmark_lowrank_efficiency, compute_theoretical_complexity, estimate_breakeven_length,
    measure_computation,
)
from sfc_alti.decompx_feasibility.decompx_core import DecompXConfig, decompx_forward
from sfc_alti.decompx_feasibility.lowrank_propagation import (
    dense_ffn_decomp_step, lowrank_input_ffn_decomp_step, verify_lowrank_ffn_equivalence,
)
from sfc_alti.decompx_feasibility.sae_subspace import apply_subspace_to_contributions, build_subspace_operator


def _full_attribution_comparison(model, batch, saes, rank, lam, mode, seed, chunk, warmup, repeats, atol):
    cfg = DecompXConfig(bias_decomp_type=mode)
    device = next(model.parameters()).device

    def op_for(l, h):
        return build_subspace_operator("OP-SAE", h, rank, saes[l], lam,
                                       seed=seed, record_diagnostics=False)

    def dense(l, layer, C_h, b_h, h, options):
        return dense_ffn_decomp_step(layer, C_h, b_h, h, options.bias_decomp_type,
                                     source_chunk=chunk)

    def projected_dense(l, layer, C_h, b_h, h, options):
        projected, _ = apply_subspace_to_contributions(op_for(l, h), C_h)
        return dense(l, layer, projected, b_h + (C_h - projected).sum(1), h, options)

    def lowrank(l, layer, C_h, b_h, h, options):
        return lowrank_input_ffn_decomp_step(layer, C_h, b_h, h, op_for(l, h), options.bias_decomp_type)

    def run(step):
        return decompx_forward(model, batch, cfg, ffn_step_fn=step)

    try:
        orig, tiled, matched, approx = (run(step) for step in (None, dense, projected_dense, lowrank))
        errors = {"optimized_vs_reference_token_logits_max": float((tiled.token_logits - orig.token_logits).abs().max()),
                  "lowrank_vs_projected_dense_token_logits_max": float((approx.token_logits - matched.token_logits).abs().max()),
                  "logit_reconstruction_max": max(r.final_logit_recon_error for r in (orig, tiled, matched, approx))}
        if any(not torch.isfinite(torch.tensor(v)) or v > atol for v in errors.values()):
            raise RuntimeError(f"Full DecompX parity failed: {errors}")
        fidelity = float((approx.token_logits - orig.token_logits).norm() / (orig.token_logits.norm() + 1e-12))
        del orig, tiled, matched, approx
    except torch.cuda.OutOfMemoryError:
        return {"status": "oom_during_parity"}
    return {"status": "ok", "parity": errors, "lowrank_vs_uncompressed_token_logits_rel_l2": fidelity,
            "optimized_dense": measure_computation(lambda: run(dense), device, warmup, repeats),
            "projected_optimized_dense": measure_computation(lambda: run(projected_dense), device, warmup, repeats),
            "lowrank": measure_computation(lambda: run(lowrank), device, warmup, repeats)}


def run_exp2(args):
    cfg = C.load_feasibility_yaml(args.config)
    exp = cfg["exp2_efficiency"]
    sae_set = args.sae_set or cfg["model"]["default_sae_set"]
    model, tokenizer, meta, base, rows, train = C.load_model_and_data(
        cfg, args.split, args.device, args.backend, fit_pca=True,
    )
    device = next(model.parameters()).device
    setattr_dtype = getattr(torch, exp["dtype"], None)
    if exp["batch_size"] != 1 or next(model.parameters()).dtype != setattr_dtype:
        raise ValueError("Configured batch size or precision does not match the loaded model")
    L = model.config.num_hidden_layers
    l = min(exp["layer_idx"], L - 1)
    layer = model.bert.encoder.layer[l]
    saes = C.load_saes_for_set(cfg, base, meta, device, sae_set)
    sae = saes[l]
    rank = C.resolve_rank(args.rank, saes)
    pca, _ = C.fit_training_pca(model, tokenizer, base, train, [l], rank)
    out = C.resolve_output_dir(cfg, exp["experiment_id"], f"{args.split}/{sae_set}", args.run_id, meta["fixture"])
    d, m, H = model.config.hidden_size, model.config.intermediate_size, model.config.num_attention_heads
    lengths = args.seq_lengths or exp["seq_lengths"]
    if any(t < 2 for t in lengths):
        raise ValueError("Benchmark sequence lengths must be at least two")
    lam, seed = float(cfg["model"]["op_sae_lambda"]), cfg["data"]["seed"]
    atol = float(cfg["exp0_baseline"]["equivalence_atol"])
    warmup = exp["warmup"] if args.warmup is None else args.warmup
    repeats = exp["repeats"] if args.repeats is None else args.repeats
    chunk, full_n = int(exp["dense_source_chunk"]), int(exp["end_to_end_rows"])
    if chunk < 1 or not 1 <= full_n <= len(rows):
        raise ValueError("Invalid source chunk or end-to-end row count")
    dim = {"d": d, "m": m, "k": rank, "M_sae": sae.dict_size, "H": H}
    theory = {str(t): compute_theoretical_complexity(t, **dim, L=L) for t in lengths}
    breakeven = {basis: estimate_breakeven_length(**dim, basis_mode=basis) for basis in ("op_sae", "svd")}
    write_json(out / "theoretical_complexity.json", {
        "scope": "leading-order arithmetic and selected tensor sizes, not measured",
        "by_T": theory, "breakeven": breakeven,
    })
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h = torch.randn(8, d, generator=gen).to(device)
    tensor = torch.randn(8, 8, d, generator=gen).to(device) / 8
    bias = h - tensor.sum(1)
    records, parity = [], []
    for mode in exp["bias_decomp_types"]:
        for method in exp["methods"]:
            op = build_subspace_operator(method, h, rank, sae, lam, pca_basis=pca[l],
                                         seed=seed, record_diagnostics=False)
            check = verify_lowrank_ffn_equivalence(
                layer, tensor, bias, h, op, bias_decomp_type=mode, atol=atol,
            )
            parity.append({"method": method, **check})
            if not check["passed"]:
                raise RuntimeError(f"{method}: FFN parity failed: {check}")
            records.extend(benchmark_lowrank_efficiency(
                layer, sae, lengths, method, rank, lam, mode, warmup, repeats,
                seed, pca_basis=pca[l], source_chunk=chunk,
            ))
        for row in rows[:full_n]:
            batch = C.encode_row(tokenizer, row, base, device)
            values = _full_attribution_comparison(model, batch, saes, rank, lam, mode,
                                                  seed, chunk, warmup, repeats, atol)
            records.append({"scope": "end_to_end_original_input", "sample_id": row["sample_id"],
                            "T": int(batch["input_ids"].shape[1]), "bias_decomp_type": mode,
                            "dtype": str(next(model.parameters()).dtype), "batch_size": 1,
                            "method": "OP-SAE", **values})
    summary = {"experiment_id": exp["experiment_id"], "split": args.split, "sae_set": sae_set,
               "rank": rank, "ffn_layer": l, "device": str(device),
               "theoretical_breakeven": breakeven, "parity_checks": parity,
               "warmup": warmup, "repeats": repeats, "dense_source_chunk": chunk,
               "provenance": C.dataset_provenance(meta, rows[:full_n], train),
               "gpu_timing_requested": device.type == "cuda", "output_scope": "per-token class logits",
               "scopes": sorted({row["scope"] for row in records}), "num_records": len(records)}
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
    ap.add_argument("--seq-lengths", type=int, nargs="+")
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--run-id")
    run_exp2(ap.parse_args())


if __name__ == "__main__":
    main()
