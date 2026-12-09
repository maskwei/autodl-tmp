#!/usr/bin/env python3
"""Minimal BERT bridge to the EXISTING SFC Figure 3 implementation.

The actual intervention function and normalization statements are extracted
from the existing SFC files, exactly as in the completed Pythia notebook.
No BERT/SAE training, feature discovery, or ALTI evaluation is performed.
"""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import argparse
import ast
import csv
import hashlib
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def log(message):
    print(message, flush=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def official_functions(sfc):
    """Reuse the same AST extraction approach as the existing Pythia notebook."""
    import torch
    sys.path.append(str(sfc))
    from activation_utils import SparseAct
    from loading_utils import Submodule
    tree = ast.parse((sfc / "ablation.py").read_text())
    function = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_with_ablations"]
    if len(function) != 1:
        raise ValueError("Cannot uniquely locate upstream run_with_ablations")
    namespace = {"t": torch, "SparseAct": SparseAct}
    exec(compile(ast.Module(body=function, type_ignores=[]), str(sfc / "ablation.py"), "exec"), namespace)
    nb = _bert_paths().loads_result_json((sfc / "experiments/faithfulness.ipynb").read_text())
    sources = ["".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "code"]
    source = next(s for s in sources if "def get_fcs(" in s)
    get_fcs = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "get_fcs")
    assignments = []
    for node in ast.walk(get_fcs):
        if isinstance(node, ast.Assign) and any(ast.unparse(t) in
                {"out[threshold]['faithfulness']", "out[threshold]['completeness']"} for t in node.targets):
            assignments.append(node)
    if len(assignments) != 2:
        raise ValueError("Upstream Figure 3 normalization changed")
    formula = compile(ast.Module(body=assignments, type_ignores=[]), "<existing SFC get_fcs normalization>", "exec")

    def scores(fm, fc, fempty, fccomp):
        out = {"fm": fm, "fempty": fempty, 0: {"fc": fc, "fccomp": fccomp}}
        exec(formula, {}, {"out": out, "threshold": 0})
        return {k: out[0][k] for k in ["faithfulness", "completeness"]}

    return namespace["run_with_ablations"], SparseAct, Submodule, scores, sources


def roles_for(batch, tokenizer, maximum):
    import torch
    ids = batch["input_ids"]
    active = batch["attention_mask"].bool()
    roles = torch.arange(ids.shape[1], device=ids.device).expand_as(ids).clone()
    roles[ids == tokenizer.cls_token_id] = 0
    roles[ids == tokenizer.sep_token_id] = maximum - 1
    roles[~active] = 0
    content = active & (ids != tokenizer.cls_token_id) & (ids != tokenizer.sep_token_id)
    return roles, active, content


def make_reference(model, tokenizer, saes, rows, cfg, batch_size):
    """Only new science adapter: fixed position/role means on training-side data.

    Existing capture(), encode(), SAE.encode/decode() are called directly.
    Unobserved content positions fall back to the pooled CONTENT mean.
    """
    import torch
    from sfc_alti.model_loader import encode
    from sfc_alti.sae_hooks import capture
    maximum, device = cfg["max_length"], cfg["device"]
    result, counts_out = {}, None
    with torch.no_grad():
        for layer, sae in saes.items():
            counts = torch.zeros(maximum + 1, device=device)
            zsum = torch.zeros(maximum + 1, sae.dict_size, device=device)
            esum = torch.zeros(maximum + 1, model.config.hidden_size, device=device)
            for offset in range(0, len(rows), batch_size):
                batch = encode(tokenizer, [r["text"] for r in rows[offset:offset + batch_size]], cfg, device)
                _, hidden = capture(model, batch, layer)
                z = sae.encode(hidden)
                error = hidden - sae.decode(z)
                roles, active, content = roles_for(batch, tokenizer, maximum)
                counts += torch.bincount(roles[active], minlength=maximum + 1)
                counts[-1] += content.sum()
                zsum.index_add_(0, roles[active], z[active])
                esum.index_add_(0, roles[active], error[active])
                zsum[-1] += z[content].sum(0)
                esum[-1] += error[content].sum(0)
            if min(counts[0].item(), counts[-2].item(), counts[-1].item()) == 0:
                raise ValueError("Missing CLS, SEP or content reference activations")
            values = {}
            for name, total in [("z", zsum), ("error", esum)]:
                mean = total / counts.clamp_min(1)[:, None]
                mean = torch.where((counts == 0)[:, None], mean[-1:].expand_as(mean), mean)
                if not torch.isfinite(mean).all():
                    raise ValueError("Nonfinite reference activation")
                values[name] = mean.cpu()
            result[layer] = values
            counts_out = counts.cpu()
            log(f"reference: layer {layer + 1}/12, {len(rows)} fixed reference samples")
    return {"layers": result, "counts": counts_out}


class BertBridge:
    """Interface adaptation only; every intervention calls the upstream function."""
    def __init__(self, model, tokenizer, saes, reference, cfg, official):
        import torch
        from nnsight import LanguageModel
        run, sparse, submodule, self.scores, self.plot_sources = official
        self.run, self.sparse = run, sparse
        self.model, self.tokenizer, self.saes, self.cfg = model, tokenizer, saes, cfg
        self.wrapped = LanguageModel(model, tokenizer=tokenizer)
        state = self.state = {}

        class PaddedBertSubmodule(submodule):
            # Preserve PAD through the existing setter; all valid-token semantics
            # remain entirely in the author's run_with_ablations().
            def set_activation(self, value):
                super().set_activation(torch.where(state["active"][..., None], value, self.get_activation()))

        self.submodules = {
            layer: PaddedBertSubmodule(f"attn_{layer}", self.wrapped.bert.encoder.layer[layer].attention.output.LayerNorm)
            for layer in saes
        }
        self.reference = {layer: {k: v.to(cfg["device"]) for k, v in values.items()}
                          for layer, values in reference["layers"].items()}

    def masks(self, selected, start, error_in_c=False, full=False, empty=False):
        import torch
        result = {}
        for layer, sae in self.saes.items():
            if layer < start:
                continue
            mask = torch.full((sae.dict_size,), full, dtype=torch.bool, device=self.cfg["device"])
            if not full and not empty:
                mask[selected.get(str(layer), [])] = True
            result[self.submodules[layer]] = self.sparse(
                act=mask, resc=torch.tensor([full or (error_in_c and not empty)], dtype=torch.bool, device=mask.device))
        return result

    def evaluate(self, batch, target, nodes, complement=False):
        import torch
        from nnsight import apply
        from sfc_alti.sae_hooks import margin
        roles, active, _ = roles_for(batch, self.tokenizer, self.cfg["max_length"])
        self.state["active"] = active
        layers = [layer for layer in self.saes if self.submodules[layer] in nodes]
        means = iter([self.sparse(act=self.reference[layer]["z"][roles], res=self.reference[layer]["error"][roles])
                      for layer in layers])
        # The official first trace is retained. A tiny shape-compatible patch is
        # sufficient because ablation_fn supplies the PRECOMPUTED fixed means.
        dummy = self.tokenizer("", return_tensors="pt", return_token_type_ids=False)
        dummy = {k: v.to(self.cfg["device"]) for k, v in dummy.items()}
        fresh = {s: n.clone() for s, n in nodes.items()}  # upstream mutates resc
        return self.run(batch, dummy, self.wrapped, [self.submodules[l] for l in layers],
                        {self.submodules[l]: self.saes[l] for l in layers}, fresh,
                        lambda m: apply(margin, m.output.logits, target),
                        complement=complement, ablation_fn=lambda unused: next(means), handle_errors="default")


def aggregate(records, score_fn):
    import numpy as np
    result = []
    for name, target in [("overall", None), ("negative", 0), ("positive", 1)]:
        selected = [r for r in records if target is None or r["target_class"] == target]
        if not selected:
            continue
        means = {k: float(np.mean([r[k] for r in selected])) for k in ["fm", "fc", "fempty", "fccomp"]}
        denominator = means["fm"] - means["fempty"]
        unstable = abs(denominator) < max(1e-6, 1e-4 * max(1, abs(means["fm"]), abs(means["fempty"])))
        values = {"faithfulness": None, "completeness": None} if unstable else score_fn(**means)
        result.append(dict(group=name, n=len(selected), denominator=denominator,
                           denominator_unstable=unstable, **means, **values))
    return result


def export_results(output, rows, sources, options, manifest, reference_info, checks, complete=False):
    """Reuse upstream plotting calculations; Matplotlib only exports its traces."""
    import numpy as np
    import torch as t
    from sfc_alti.io_utils import write_json
    write_json(output / "summary.json", {"complete": complete, "options": options, "checks": checks, "rows": rows})
    if rows:
        with (output / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from scipy import interpolate
    overall = [r for r in rows if r["group"] == "overall" and r["error_mode"] != "remove"]
    colors = {"default": "#CF792F", "keep": "#3D6DAD"}
    modes = {"selected": ("solid", "o"), "random": ("dashed", "s"), "activation_matched": ("dotted", "^")}
    for metric, ideal in [("faithfulness", 1), ("completeness", 0)]:
        starts = sorted({r["start_layer"] for r in overall}, reverse=True)
        if not starts:
            continue
        fig_mpl, axes = plt.subplots(1, len(starts), figsize=(6.2 * len(starts), 4.5), squeeze=False)
        for ax, start in zip(axes[0], starts):
            scoped = [r for r in overall if r["start_layer"] == start and r[metric] is not None]
            outs, palette = {}, {}
            for method in modes:
                for error in colors:
                    subset = sorted([r for r in scoped if r["method"] == method and r["error_mode"] == error], key=lambda r: r["top_k_per_layer"])
                    if not subset:
                        continue
                    key = f"{method} / errors {'in C' if error == 'keep' else 'excluded'}"
                    outs[key] = {"sst2": {r["top_k_per_layer"]: dict(n_nodes=r["node_count"], **{metric: r[metric]}) for r in subset}}
                    palette[key] = colors[error]
            shared = sorted(set.intersection(*[set(v["sst2"]) for v in outs.values()])) if outs else []
            if len(shared) >= 2:
                # Same source-cell reuse as the completed Pythia Figure 3 code.
                source = next(s for s in sources if f"# plot {metric} results" in s)
                tree = ast.parse(source)
                kept = []
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "colors" for x in node.targets):
                        node.value = ast.parse(repr(palette), mode="eval").body
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                        if node.value.func.attr in {"show", "write_image"}:
                            continue
                    kept.append(node)
                ns = dict(go=go, outs=outs, datasets=["sst2"], thresholds=shared, t=t, math=math, interpolate=interpolate)
                exec(compile(ast.fix_missing_locations(ast.Module(body=kept, type_ignores=[])), "<reused official Figure 3 plot>", "exec"), ns)
                interactive = ns["fig"]
                interactive.update_xaxes(autorange=True)
                interactive.update_yaxes(autorange=True, title_text=metric.capitalize())
                interactive.add_hline(y=ideal, line_dash="dash", line_color="#555555")
                interactive.write_html(str(output / f"{metric}_start_{start:02d}.html"), include_plotlyjs=True)
                for trace in interactive.data:
                    if trace.showlegend is False:
                        continue
                    method = trace.name.split(" / ")[0]
                    ax.plot(np.asarray(trace.x), np.asarray(trace.y), color=palette[trace.name],
                            linestyle=modes[method][0], linewidth=1.6, label=trace.name)
                for key, data in outs.items():
                    points = sorted(data["sst2"].values(), key=lambda r: r["n_nodes"])
                    method = key.split(" / ")[0]
                    ax.scatter([p["n_nodes"] for p in points], [p[metric] for p in points],
                               color=palette[key], marker=modes[method][1], s=25, zorder=3)
            else:
                for key, data in outs.items():
                    method = key.split(" / ")[0]
                    ax.scatter([p["n_nodes"] for p in data["sst2"].values()], [p[metric] for p in data["sst2"].values()],
                               color=palette[key], marker=modes[method][1], s=35, label=key)
            ax.axhline(ideal, color="#555555", linestyle="--", linewidth=1)
            ax.set(xlabel="Selected aggregate nodes (layer, feature/error)", ylabel=metric.capitalize(),
                   title=f"SST2 test | layers {start}–11")
            ax.grid(axis="y", color="#DDDDDD", linewidth=.6); ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, loc="best")
        fig_mpl.suptitle(f"Node-set {metric.capitalize()} | n={options['samples']} requested", fontsize=12)
        fig_mpl.tight_layout()
        fig_mpl.savefig(output / f"figure3_{metric}.png", dpi=190)
        fig_mpl.savefig(output / f"figure3_{metric}.pdf")
        plt.close(fig_mpl)
    table = ["| Method | K/layer | Start | Error | Nodes | m(M) | m(C) | m(∅) | m(M\\C) | Faithfulness | Completeness |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in overall:
        def fmt(value):
            return "unstable" if value is None else f"{value:.6f}"
        table.append(f"| {r['method']} | {r['top_k_per_layer']} | {r['start_layer']} | {r['error_mode']} | {r['node_count']} | " +
                     " | ".join(fmt(r[k]) for k in ["fm", "fc", "fempty", "fccomp", "faithfulness", "completeness"]) + " |")
    text = f"""# BERT-SFC Figure 3 validation

Status: {'completed requested scope' if complete else 'in progress; table contains completed conditions only'}.

## Reused implementation
- Existing SFC `ablation.py:run_with_ablations()` is executed directly after AST extraction, as in the completed `stage_a/SFC_Fig9_11_13_Fig3_fin.ipynb`. No intervention algorithm was reimplemented.
- Both normalization statements are executed directly from existing `experiments/faithfulness.ipynb:get_fcs()`. Means are taken before normalization. No clipping or absolute-value replacement is used.
- Its original plotting/interpolation cell supplies the plotted traces when two or more measured sizes exist. Matplotlib exports those traces to PNG/PDF because Kaleido is unavailable. A single measured size is shown as scatter points.
- Existing BERT `load_model`, `encode`, SAE `load_sae`, Hook `capture`, classification `margin`, `validate_noop`, `first_field`, JSON IO and `file_lock` are reused.

## Necessary BERT adaptations
Only the new bridge/execution script and companion Notebook are added. nnsight wraps the already loaded frozen classifier; nnsight.apply calls the existing margin function on actual tensors. A small Submodule setter adapter preserves PAD. The existing official ablation function still performs feature replacement, residual replacement and complement inversion in graph order.

Checkpoint: `{manifest['model']['checkpoint']}`; revision `{manifest['model']['resolved_revision']}`; FP32; all 12 existing 49,152-dimensional attention.output.LayerNorm SAEs. No weights, SAE configuration, source node results, or ALTI results were changed.

## Definitions and error semantics
F(C) keeps the selected coordinates and mean-ablates every other SAE coordinate in the evaluated layers. F(M\\C) uses the official complement flag. F(∅) mean-ablates all feature AND error nodes in those layers. Layers before start_layer remain native.

Existing discovery contains layer/feature sets aggregated over positions, NOT selected error nodes or cross-layer edges. The primary default therefore excludes unscored errors from C, explicitly adapting the feature-only existing set; it is NOT the original paper's error-selected `features` curve. `remove` is an exact alias of default, not an additional independent experiment. `keep` adds every evaluated error node to C. Error bits are flipped for the complement, exactly as the Figure 3 Notebook does. Thus 'keep' describes C; it does not force errors to be kept in both C and its complement. All empty baselines use the same all-nodes-ablated universe. The official CLI's post-complement handle_errors override is deliberately not substituted for Notebook node-mask semantics.

Node counts are aggregate (layer, feature) coordinates, applied at every non-PAD position; an error is one vector node per evaluated layer. Selected feature/error counts and their sum are saved separately; plots use their sum. No residual-only, neuron, or edge-circuit curve is claimed.

## Data and reference
Evaluation: GLUE/SST2 official test, first {options['samples']} rows in original order; tokenized length including CLS/SEP above 200 is skipped without refill. Target is the original BERT prediction, fixed before ALL interventions. Positive/negative groups in results.csv refer to those fixed predicted classes; public test ground-truth labels are unavailable.

Reference: first {reference_info['samples']} eligible rows of the pre-existing independent training-side SAE-validation partition. No labels or evaluation activations enter reference means. CLS and SEP have separate means; content uses absolute-position means; PAD is excluded. Unobserved content positions use a pooled content mean. This explicit variable-length BERT adaptation is not the paper's templatic position alignment. Role counts are saved in reference_info.json. Text overlap audit: {reference_info['overlaps']}.

## Executed correctness checks
`checks.json` records only actual runs: {checks}.
Near-zero aggregate denominators retain raw margins and receive null normalized scores with an instability flag. All non-null scores use the exact upstream statements. Small single-feature effects are not summed to infer joint effects.

## Actual results
{chr(10).join(table)}

Class-separated raw margins and scores are in results.csv. Scan sizes are nested prefixes of the saved selected/control lists, never features rediscovered on evaluation data. Existing random and activation-matched sets use equal per-layer feature counts and the same error policy. These controls represent the existing one fixed control draw, not a multi-seed ensemble.

## Scope and interpretation
Requested options: `{json.dumps(options, sort_keys=True)}`.
Only SST2 has been evaluated; IMDB/Yelp and Pythia experiments were not executed. The table and summary.json distinguish completed conditions from pending ones. Faithfulness/completeness here concern joint NODE SETS; previous single-feature interventions measure individual effects; ALTI Comp/Suff evaluates input-token rankings. They are different evaluations.

Outputs: `{output}`. Per-batch raw margins in `cases/`; reference metadata in `reference_info.json`; figures in `figure3_faithfulness.png/.pdf` and `figure3_completeness.png/.pdf`; exact effective options in `identity.json`. Rerunning the same options reuses completed batch files.

Run: `/root/autodl-tmp/envs/feature-circuits/bin/python {ROOT}/scripts/bert_figure3_validation.py --samples {options['samples']} --batch-size {options['batch_size']} --top-k {' '.join(map(str,options['top_k']))} --start-layers {' '.join(map(str,options['start_layers']))}`.

Sources: [SFC paper](https://arxiv.org/html/2403.19647v3), [official ablation](https://github.com/saprmarks/feature-circuits/blob/7fbd82b895ae16294f4e6fc7bfc675d1d680d659/ablation.py), [official Figure 3 Notebook](https://github.com/saprmarks/feature-circuits/blob/7fbd82b895ae16294f4e6fc7bfc675d1d680d659/experiments/faithfulness.ipynb). The actual server working-file hashes are recorded in identity.json, since existing upstream working files already contain historical changes.
"""
    (output / "SFC_BERT_FIGURE3_VALIDATION_REPORT.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--reference-samples", type=int, default=128)
    parser.add_argument("--top-k", nargs="+", type=int, default=[32, 8, 16])
    parser.add_argument("--start-layers", nargs="+", type=int, default=[4, 0])
    parser.add_argument("--error-modes", nargs="+", choices=["default", "keep", "remove"], default=["default", "keep", "remove"])
    parser.add_argument("--no-controls", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--output-root", default="results/bert/bert_sst2/figure3_validation",
                        help="output parent, relative to SFC-ALTI/ (e.g. results/circuit/bert_sst2/node_set_faithfulness)")
    args = parser.parse_args()
    # start_layer = first layer whose SAE nodes are ablated; earlier layers stay native.
    # 11 = the single-layer Layer-11 node set (the historical 0.985 scope); 0 = all layers.
    if min(args.samples, args.batch_size, args.reference_samples, *args.top_k) <= 0 or any(not 0 <= s <= 11 for s in args.start_layers):
        parser.error("Positive sizes required; start layers must lie in 0..11")
    from sfc_alti.config import setup_environment
    setup_environment()
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HF_DATASETS_OFFLINE"] = "1"
    import torch
    from datasets import Dataset
    from sfc_alti.io_utils import canonical_hash, read_json, write_json, file_lock
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.sae_hooks import margin
    from sfc_alti.feature_ablation import validate_noop
    from sfc_alti.data_loader import text_hash
    from full_workflow_notebook import first_field
    run = ROOT / "results/bert/bert_sst2"
    manifest = read_json(run / "manifest.json")
    cfg = dict(manifest["config"])
    cfg["activation_floor"] = float(cfg["activation_floor"])
    cfg["revision"] = manifest["model"]["resolved_revision"]
    sfc = Path(cfg["sfc_root"])
    official = official_functions(sfc)
    sets = first_field(run / "causal_selection.json", "feature_sets")
    if max(args.top_k) > min(map(len, sets["selected"].values())):
        raise ValueError("Only nested subsets of the saved final feature set are allowed")
    parts = read_json(run / "data_partitions.json")
    paths = sorted((ROOT / "cache/datasets/glue/sst2").rglob("glue-test.arrow"))
    if len(paths) != 1:
        raise ValueError("Cannot uniquely identify the existing SST2 official test cache")
    dataset = Dataset.from_file(str(paths[0]))
    model, tokenizer, metadata = load_model(cfg)
    if metadata["weights_sha256"] != manifest["model"]["weights_sha256"]:
        raise ValueError("Existing BERT weight identity changed")
    evaluation, skipped = [], []
    for index in range(min(args.samples, len(dataset))):
        text = dataset[index]["sentence"]
        if len(tokenizer(text)["input_ids"]) > cfg["max_length"]:
            skipped.append(index); continue
        evaluation.append(dict(sample_id=f"sst2:official_test:{index}", text=text, original_index=index))
    if not evaluation:
        raise ValueError("No eligible evaluation rows")
    hashes = {text_hash(r["text"]) for r in evaluation}
    overlaps = {role: sum(text_hash(r["text"]) in hashes for r in rows) for role, rows in parts.items()}
    if any(overlaps.values()):
        raise ValueError(f"Held-out overlap detected, do not claim independent validation: {overlaps}")
    reference_rows = [r for r in parts["validation"] if len(tokenizer(r["text"])["input_ids"]) <= cfg["max_length"]][:args.reference_samples]
    if len(reference_rows) != args.reference_samples:
        raise ValueError("Not enough existing reference samples")
    completions = {layer: read_json(run / "checkpoints" / f"layer_{layer:02d}_{cfg['sae_hook']}" / "complete.json") for layer in cfg["sae_layers"]}
    if len(completions) != 12 or any(c["layer"] != l or c["hook"] != "attention.output.LayerNorm" for l,c in completions.items()):
        raise ValueError("Existing twelve-layer SAE mapping mismatch")
    options = vars(args)
    identity = dict(options=options, model=metadata["model_fingerprint"],
                    sae_hashes={l:c["checkpoint_sha256"] for l,c in completions.items()},
                    selected_sets=sets, evaluation_ids=[r["sample_id"] for r in evaluation],
                    evaluation_hashes=[text_hash(r["text"]) for r in evaluation],
                    reference_ids=[r["sample_id"] for r in reference_rows],
                    sources={str(p):digest(p) for p in [Path(__file__), sfc/"ablation.py", sfc/"activation_utils.py", sfc/"experiments/faithfulness.ipynb"]})
    output = ROOT / args.output_root / canonical_hash(identity)[:16]
    output.mkdir(parents=True, exist_ok=True)
    log(f"OUTPUT={output}")
    with file_lock(output / "run.lock"):
        write_json(output / "identity.json", identity)
        log("Loading existing twelve SAE checkpoints; no training/discovery")
        saes = {layer:load_sae(c,metadata,cfg["device"]) for layer,c in completions.items()}
        ref_identity = dict(model=metadata["model_fingerprint"], sae=identity["sae_hashes"],
                            reference=[text_hash(r["text"]) for r in reference_rows],
                            adapter=inspect.getsource(make_reference)+inspect.getsource(roles_for), batch_size=8)
        reference_path = run / "figure3_validation" / f"reference_{canonical_hash(ref_identity)[:16]}.pt"
        if reference_path.exists():
            reference = torch.load(reference_path, map_location="cpu", weights_only=True)
            log("Reusing completed reference means")
        else:
            reference = make_reference(model,tokenizer,saes,reference_rows,cfg,8)
            temporary = reference_path.with_suffix(".pt.tmp"); torch.save(reference,temporary); temporary.replace(reference_path)
        ref_info = dict(samples=len(reference_rows), source="existing training-side validation", labels_used=False,
                        counts=reference["counts"].tolist(), fallback_positions=(reference["counts"]==0).nonzero().flatten().tolist(),
                        overlaps=overlaps, evaluation_count=len(evaluation), skipped_original_indices=skipped,
                        cache=str(reference_path))
        write_json(output / "reference_info.json",ref_info)
        small = encode(tokenizer,[r["text"] for r in evaluation[:2]],cfg,cfg["device"])
        legacy_noop = validate_noop(model, {k:v[:1] for k,v in small.items()}, saes[11], 11)
        bridge = BertBridge(model,tokenizer,saes,reference,cfg,official)
        with torch.no_grad():
            clean = model(**small).logits.detach(); target=clean.argmax(-1); original=margin(clean,target)
        full = bridge.evaluate(small,target,bridge.masks({},0,full=True))
        if not torch.allclose(full,original,atol=3e-5,rtol=2e-5):
            raise AssertionError(f"Full nodes failed: {(full-original).abs().max()}")
        empty = bridge.evaluate(small,target,bridge.masks({},0,empty=True))
        chosen=bridge.masks(sets["selected"],0)
        inverted={s:~n for s,n in chosen.items()}
        if not all(torch.equal(n.act,~inverted[s].act) and torch.equal(n.resc,~inverted[s].resc) for s,n in chosen.items()):
            raise AssertionError("Feature/error complement mismatch")
        complement=bridge.evaluate(small,target,chosen,complement=True)
        explicit=bridge.evaluate(small,target,inverted)
        if not torch.allclose(complement,explicit,atol=3e-5,rtol=2e-5):
            raise AssertionError("Official complement flag differs from explicit masks")
        if not torch.isfinite(empty).all():
            raise AssertionError("Nonfinite empty-node output")
        checks=dict(passed=True,legacy_noop=legacy_noop,full_nodes_max_margin_error=float((full-original).abs().max()),
                    empty_margins=empty.tolist(),complement_max_error=float((complement-explicit).abs().max()),
                    hooks_verified=list(saes),target_fixed=True,reference_labels_used=False,
                    error_mask_inverted=True,padding_preserved=True,actual_smoke_samples=len(target))
        write_json(output / "checks.json",checks)
        log(f"SMOKE PASSED: full-node max error={checks['full_nodes_max_margin_error']:.3g}")
        if args.smoke_only:
            export_results(output,[],official[4],options,manifest,ref_info,checks,True); return
        rows=[]
        methods=["selected"] if args.no_controls else ["selected","random","activation_matched"]
        effective_modes=list(dict.fromkeys("default" if m=="remove" else m for m in args.error_modes))
        for k in args.top_k:
            for start in args.start_layers:
                baselines=[]
                for offset in range(0,len(evaluation),args.batch_size):
                    path=output/"cases"/f"baseline_start_{start:02d}"/f"batch_{offset:05d}.json"
                    if path.exists():
                        values=read_json(path)
                    else:
                        subset=evaluation[offset:offset+args.batch_size];batch=encode(tokenizer,[r['text'] for r in subset],cfg,cfg['device'])
                        with torch.no_grad():
                            logits=model(**batch).logits;targets=logits.argmax(-1);fm=margin(logits,targets)
                        fe=bridge.evaluate(batch,targets,bridge.masks({},start,empty=True))
                        values=[dict(sample_id=r['sample_id'],original_index=r['original_index'],target_class=int(targets[i]),
                                     fm=float(fm[i]),fempty=float(fe[i])) for i,r in enumerate(subset)]
                        write_json(path,values)
                    baselines.extend(values)
                for mode in effective_modes:
                    for method in methods:
                        selected={layer:values[:k] for layer,values in sets[method].items()}
                        nodes=bridge.masks(selected,start,error_in_c=mode=="keep")
                        n_features=sum(len(v) for l,v in selected.items() if int(l)>=start)
                        n_errors=12-start if mode=="keep" else 0
                        records=[]
                        case_name=f"k{k:03d}_start{start:02d}_{mode}_{method}"
                        for offset in range(0,len(evaluation),args.batch_size):
                            path=output/"cases"/case_name/f"batch_{offset:05d}.json"
                            if path.exists():
                                values=read_json(path)
                            else:
                                subset=evaluation[offset:offset+args.batch_size];base=baselines[offset:offset+len(subset)]
                                batch=encode(tokenizer,[r['text'] for r in subset],cfg,cfg['device'])
                                targets=torch.tensor([r['target_class'] for r in base],device=cfg['device'])
                                fc=bridge.evaluate(batch,targets,nodes)
                                fccomp=bridge.evaluate(batch,targets,nodes,complement=True)
                                values=[dict(base[i],fc=float(fc[i]),fccomp=float(fccomp[i])) for i in range(len(base))]
                                write_json(path,values)
                            records.extend(values)
                            if offset==0 or (offset//args.batch_size+1)%10==0:
                                log(f"{case_name}: {len(records)}/{len(evaluation)}")
                        aliases=[m for m in args.error_modes if ("default" if m=="remove" else m)==mode]
                        stats=aggregate(records,bridge.scores)
                        for requested_mode in aliases:
                            for stat in stats:
                                rows.append(dict(dataset="sst2",method=method,top_k_per_layer=k,start_layer=start,error_mode=requested_mode,
                                                 feature_node_count=n_features,error_node_count=n_errors,node_count=n_features+n_errors,**stat))
                        log("RESULT "+json.dumps(dict(condition=case_name,**stats[0])))
                        # First real result is reviewable immediately; final plots follow the sweep.
                        write_json(output/"summary.json",dict(complete=False,options=options,checks=checks,rows=rows))
                        with (output/"results.csv").open("w",newline="") as stream:
                            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            export_results(output,rows,official[4],options,manifest,ref_info,checks,False)
        export_results(output,rows,official[4],options,manifest,ref_info,checks,True)
        log(f"COMPLETE: {output}")


if __name__ == "__main__":
    main()
