#!/usr/bin/env python3
"""BERT-IMDB with the existing mixed SAEs. No classifier or SAE training entrypoint.

The SAE's source identity is verified against its original BERT-SST2 metadata.
Its applicability to BERT-IMDB is a separate, measured transfer-quality gate.
"""
import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NAME = "bert_imdb_reuse_mixed_sae_20261024_v1"
OUT = ROOT / "results" / NAME
SOURCE = ROOT / "results/bert_sst2_mixed_sst2_imdb_yelp_wikitext2"
CHECKPOINT = "textattack/bert-base-uncased-imdb"
REVISION = "c70b9f391af2067f7eff69a03940218bba9b8d39"
PYTHON = "/root/autodl-tmp/envs/feature-circuits/bin/python"
NOTEBOOK = ROOT / "notebooks/bert_imdb/09_BERT_IMDB_Reuse_Mixed_SAE.ipynb"
METHODS = ("sfc_concept_ig", "sfc_concept_ig_unweighted", "matched_feature_concept_ig")
TERMINAL = ("complete", "completed_with_failed_gates", "stage_complete", "failed")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_write(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_status():
    result = read_json(OUT / "status.json", {"state": "not_started"})
    quality = [read_json(OUT / "sae_transfer_quality" / f"layer_{l:02d}.json") for l in range(12)]
    result["sae_layers"] = [q for q in quality if q is not None]
    result["sae_training_enabled"] = False
    result["output"] = str(OUT)
    formal = read_json(OUT / "sfc/imdb/analysis/progress_imdb.json")
    if formal:
        result["formal_progress"] = formal
    batches = list((OUT / "sfc/imdb/analysis/stage_a_batches").glob("batch_*.json"))
    result["node_validation_completed"] = min(256, len(batches) * 16)
    return result


def status_update(**values):
    current = read_json(OUT / "status.json", {})
    current.update(values, updated_unix=time.time(), sae_training_enabled=False)
    write_json(OUT / "status.json", current)


def live_worker(pid):
    try:
        args = (Path("/proc") / str(int(pid)) / "cmdline").read_bytes().split(b"\0")
        return str(Path(__file__).resolve()).encode() in args and b"--worker" in args
    except (OSError, ValueError, TypeError):
        return False


def ensure_job(stage="all"):
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "launch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_status()
        if live_worker(state.get("pid")):
            return dict(action="attached", **state)
        if stage == "all" and state.get("state") in ("complete", "completed_with_failed_gates"):
            return dict(action="reused_complete", **state)
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if busy:
            raise RuntimeError("GPU already has a compute process; existing jobs left untouched: " + busy)
        # Clear only this new run's old transient errors, never a historical experiment status.
        write_json(OUT / "status.json", {"state": "starting", "requested_stage": stage,
                                        "updated_unix": time.time(), "sae_training_enabled": False})
        with (OUT / "workflow.log").open("a", buffering=1) as stream:
            process = subprocess.Popen([PYTHON, "-u", str(Path(__file__).resolve()), "--worker", "--stage", stage],
                                       cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        status_update(pid=process.pid)
        return dict(action="started", **read_status())


def libraries():
    # Set before any Transformers imports; the pinned classifier is predownloaded.
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from sfc_alti.config import setup_environment
    setup_environment()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the real IMDB run; no CPU fallback")
    torch.set_num_threads(2)
    return torch


def verify_source_completion(completion, source_metadata, target_metadata):
    if completion["model_fingerprint"] != source_metadata["model_fingerprint"]:
        raise ValueError("Source SAE does not belong to its recorded source classifier")
    if source_metadata["model_fingerprint"] == target_metadata["model_fingerprint"]:
        raise ValueError("IMDB target unexpectedly equals the SST2 source model")
    if completion["hook"] != "attention.output.LayerNorm" or completion["fixture"]:
        raise ValueError("Unsupported or fixture SAE source")
    if completion["trainer_config"]["activation_dim"] != target_metadata["hidden_size"]:
        raise ValueError("SAE activation width differs from target BERT")
    if target_metadata["layers"] != 12 or target_metadata["vocabulary_sha256"] != source_metadata["vocabulary_sha256"]:
        raise ValueError("Target architecture/tokenizer differs from the frozen transfer design")
    checkpoint = (ROOT / completion["best_checkpoint"]).resolve()
    if not checkpoint.is_relative_to(SOURCE.resolve()) or sha256(checkpoint) != completion["checkpoint_sha256"]:
        raise ValueError("Source checkpoint location or checksum mismatch")


class Experiment:
    def __init__(self):
        self.torch = libraries()
        from sfc_alti.model_loader import load_model
        from sfc_alti.io_utils import canonical_hash
        from sfc_alti.data_loader import validate_disjoint
        original = read_json(SOURCE / "manifest.json")
        self.source_metadata = original["model"]
        self.cfg = copy.deepcopy(original["config"])
        self.cfg.update(dataset="imdb", checkpoint=CHECKPOINT, revision=REVISION, experiment_id=NAME,
                        run_training=False, general_corpus=None, general_corpus_path=None)
        self.cfg["activation_floor"] = float(self.cfg["activation_floor"])
        self.model, self.tokenizer, self.metadata = load_model(self.cfg)
        if self.metadata["resolved_revision"] != REVISION:
            raise ValueError("IMDB checkpoint revision changed")
        self.parts = read_json(SOURCE / "data_partitions.json")["imdb"]
        validate_disjoint(self.parts)
        for role in ("discovery", "causal_validation", "reference", "concept_development", "test"):
            if any(len(self.tokenizer(r["text"])["input_ids"]) > 200 for r in self.parts[role]):
                raise ValueError("Frozen IMDB rows exceed the shared skip-length protocol")
        self.completions = {l: read_json(SOURCE / "checkpoints" / f"layer_{l:02d}_attention_output_ln/complete.json") for l in range(12)}
        for completion in self.completions.values():
            verify_source_completion(completion, self.source_metadata, self.metadata)
        source_profile = SOURCE / "sfc/sst2/analysis/method_frozen.json"
        self.profile = copy.deepcopy(read_json(source_profile)["config"])
        self.profile.update(model="bert_imdb", sae_family="reused_mixed_sst2_to_imdb", selection_scope="imdb",
                            formal_previously_inspected=True)
        self.source_files = [SOURCE / "manifest.json", SOURCE / "identity.json", SOURCE / "data_partitions.json",
                             SOURCE / "all_comp_suff_comparisons.csv", source_profile]
        self.source_files.extend(SOURCE / "checkpoints" / f"layer_{l:02d}_attention_output_ln" / name
                                 for l in range(12) for name in ("best.pt", "complete.json"))
        code = [Path(__file__), ROOT / "scripts/mixed_sae_workflow.py", ROOT / "scripts/sfc_concept_ig_workflow.py",
                ROOT / "scripts/official_comp_suff.py", ROOT / "scripts/bert_figure3_validation.py",
                ROOT / "sfc_alti/evaluate_sae.py", ROOT / "sfc_alti/concept_integrated_gradients.py",
                ROOT / "sfc_alti/causal_feature_selection.py"]
        self.sources = {str(p): sha256(p) for p in code}
        identity = {"target_model": self.metadata, "source_model": self.source_metadata,
                    "source_sae_hashes": {str(l): c["checkpoint_sha256"] for l, c in self.completions.items()},
                    "source_partitions_sha256": sha256(SOURCE / "data_partitions.json"),
                    "profile": self.profile, "config": self.cfg, "code": self.sources,
                    "sae_training_enabled": False}
        path = OUT / "identity.json"
        if path.exists() and read_json(path) != identity:
            raise ValueError("New run identity changed; existing outputs protected, choose a new run name")
        write_json(path, identity)
        if not (OUT / "protected_sources.json").exists():
            write_json(OUT / "protected_sources.json", {str(p): sha256(p) for p in self.source_files})
        write_json(OUT / "data_partitions.json", self.parts)
        labels = {str(k): sum(r["label"] == k for r in self.parts["test"]) for k in (0, 1)}
        protocol = {"dataset": "stanfordnlp/imdb", "dataset_revision": "e6281661ce1c48d982bc483cf8a173c1bbeb5d31",
                    "source_partitions": str(SOURCE / "data_partitions.json"),
                    "counts": {k: len(v) for k, v in self.parts.items()}, "test_label_counts": labels,
                    "official_test_consider_first": 1000, "test_length_skipped": 1000 - len(self.parts["test"]),
                    "order": "same fixed IMDB official-test prefix as prior run, skip >200, no refill/shuffle",
                    "test_class_balance_limit": "The fixed official prefix may contain one sentiment class; show counts, do not claim balanced population accuracy.",
                    "training": "none; original 12 mixed-corpus SAE checkpoints are read-only references",
                    "new_classifier": CHECKPOINT, "new_classifier_revision": REVISION,
                    "sae_source_classifier": self.source_metadata["checkpoint"],
                    "cross_checkpoint_transfer": True, "sae_reconstruction_gate_required": True,
                    "bins": [0, .01, .05, .1, .2, .5], "aggregation": "five nonzero probability drops divided by six",
                    "model_dataset_association": "BERT-IMDB classifier evaluated on IMDB; SAEs trained on BERT-SST2 mixed text"}
        protocol["partitions_sha256"] = sha256(OUT / "data_partitions.json")
        write_json(OUT / "data_protocol.json", protocol)
        write_json(OUT / "manifest.json", {"config": self.cfg, "model": self.metadata,
                    "sae_source_model": self.source_metadata, "source_sae_directory": str(SOURCE),
                    "cross_checkpoint_transfer": True, "sae_training_enabled": False,
                    "source_checkpoint_hashes": identity["source_sae_hashes"], "data_protocol": protocol})
        self.key = canonical_hash(identity)[:16]

    def load_sae(self, layer):
        from sfc_alti.train_sae import load_sae
        completion = self.completions[layer]
        verify_source_completion(completion, self.source_metadata, self.metadata)
        # Do not relabel an old completion as if it was trained on the IMDB model.
        sae = load_sae(completion, self.source_metadata, self.cfg["device"])
        if any(p.requires_grad for p in sae.parameters()) or self.model.training:
            raise RuntimeError("Classifier and SAE must remain frozen")
        return sae

    def verify_source_unchanged(self):
        expected = read_json(OUT / "protected_sources.json")
        differences = [p for p, value in expected.items() if sha256(p) != value]
        result = {"passed": not differences, "files": len(expected), "changed": differences,
                  "sae_training_performed": False, "checkpoint_weights_copied_or_written": False}
        write_json(OUT / "source_integrity_check.json", result)
        if differences:
            raise RuntimeError("Protected source files changed: " + str(differences))

    def quality(self):
        from sfc_alti.evaluate_sae import evaluate_sae
        from sfc_alti.model_loader import encode
        from sfc_alti.sae_hooks import attention_module, output_hook
        rows = []
        for layer in range(12):
            status_update(stage="sae_transfer_quality", current_layer=layer, completed_layers=len(rows), expected_layers=12)
            path = OUT / "sae_transfer_quality" / f"layer_{layer:02d}.json"
            if path.exists():
                result = read_json(path)
            else:
                sae = self.load_sae(layer)
                started = time.time()
                result = evaluate_sae(self.model, self.tokenizer, sae, layer, self.parts["validation"], self.cfg,
                                      {int(k): v for k, v in self.metadata["class_to_dataset_label"].items()})
                batch = encode(self.tokenizer, self.parts["validation"][0]["text"], self.cfg, self.cfg["device"], training=True)
                with self.torch.no_grad():
                    clean = self.model(**batch).logits
                    def restored(hidden):
                        reconstruction = sae.decode(sae.encode(hidden))
                        return reconstruction + (hidden - reconstruction)
                    with output_hook(attention_module(self.model, layer), restored):
                        changed = self.model(**batch).logits
                error = float((changed - clean).abs().max())
                if error > 3e-5:
                    raise RuntimeError(f"Layer {layer} reconstruction-plus-error no-op failed")
                result.update(checkpoint_sha256=self.completions[layer]["checkpoint_sha256"],
                              source_model_fingerprint=self.source_metadata["model_fingerprint"],
                              target_model_fingerprint=self.metadata["model_fingerprint"],
                              transfer=True, trained_on_target=False, no_op_max_logit_error=error,
                              elapsed_seconds=time.time() - started)
                write_json(path, result)
                del sae
                self.torch.cuda.empty_cache()
            rows.append(result)
            print(f"SAE_TRANSFER_LAYER {layer + 1}/12 quality={result['quality_gate_passed']} "
                  f"VE={result['reconstruction']['variance_explained']:.6f} agreement={result['prediction_agreement']:.6f}", flush=True)
            quality_tables(rows)
        result = {"complete": True, "passed": all(r["quality_gate_passed"] for r in rows),
                  "passed_layers": [r["layer"] for r in rows if r["quality_gate_passed"]],
                  "failed_layers": [r["layer"] for r in rows if not r["quality_gate_passed"]],
                  "rules": {k: self.cfg[k] for k in ("quality_min_ve", "quality_min_agreement", "quality_max_ce_increase")},
                  "sae_training_enabled": False}
        write_json(OUT / "sae_transfer_gate.json", result)
        return result


def quality_tables(rows=None):
    if rows is None:
        rows = [read_json(OUT / "sae_transfer_quality" / f"layer_{l:02d}.json") for l in range(12)]
        rows = [r for r in rows if r]
    flat = [{"layer": r["layer"], "samples": r["samples"], "mse": r["reconstruction"]["mse"],
             "variance_explained": r["reconstruction"]["variance_explained"],
             "cls_mse": r["cls_reconstruction"]["mse"], "l0": r["l0"],
             "prediction_agreement": r["prediction_agreement"], "ce_change": r.get("ce_change"),
             "original_accuracy": r.get("original_accuracy"), "reconstructed_accuracy": r.get("reconstructed_accuracy"),
             "no_op_max_logit_error": r["no_op_max_logit_error"], "quality_passed": r["quality_gate_passed"]} for r in rows]
    csv_write(OUT / "sae_transfer_quality.csv", flat)
    return flat


def official_imdb_evaluate(ctx, row, methods, directory):
    """Original upstream evaluator/math; only the explicit IMDB data/file labels differ."""
    import numpy as np
    from datasets import Dataset
    from official_comp_suff import upstream_evaluator, notebook_metrics, working_directory
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data").mkdir(exist_ok=True)
    payload = {"ours" if k == "original_alti" else k: [np.asarray(v["scores"])] for k, v in methods.items()}
    with (directory / "data/bert_imdb_attributions.npy").open("wb") as stream:
        np.save(stream, payload)
    dataset = Dataset.from_dict({"text": [row["text"]], "label": [row["label"]]})
    evaluator = upstream_evaluator(ctx.cfg["alti_root"], ctx.model, ctx.tokenizer, dataset, list(payload))
    with contextlib.redirect_stdout(io.StringIO()):
        for kind in ("comp", "suff"):
            args = SimpleNamespace(model="bert", dataset="imdb", samples=1, fidelity_type=kind,
                                   bins=True, max_len=200, max_skip=30, test=False)
            with working_directory(directory):
                evaluator(args)
    comp = read_json(directory / "data/AUPC/bert_imdb_comp_bins.json")
    suff = read_json(directory / "data/AUPC/bert_imdb_suff_bins.json")
    scores = notebook_metrics(comp, suff)
    names = [(m, "ours" if m == "original_alti" else m) for m in methods]
    return {"sample_id": row["sample_id"],
            "metrics": {m: {k: scores[key][k]["per_sample"][0] for k in ("comp", "suff")} for m, key in names},
            "curves": {m: {"comp": comp[key][0], "suff": suff[key][0]} for m, key in names}}


class Baselines:
    def __init__(self, experiment):
        self.experiment = experiment

    def path(self, row):
        return OUT / "baselines/imdb" / f"sample_{row['original_index']:05d}.json"

    def save(self, domain, row, result):
        from sfc_alti.io_utils import canonical_hash
        identity = {"sample_id": row["sample_id"], "text_hash": row["text_hash"],
                    "model": self.experiment.metadata["model_fingerprint"]}
        write_json(self.path(row), {"identity": identity, "result": result, "checksum": canonical_hash(result)})

    def load(self, context, domain, row):
        from sfc_alti.io_utils import canonical_hash
        from sfc_alti.model_loader import encode
        from official_comp_suff import official_scores
        path = self.path(row)
        identity = {"sample_id": row["sample_id"], "text_hash": row["text_hash"],
                    "model": context.metadata["model_fingerprint"]}
        if path.exists():
            saved = read_json(path)
            if saved["identity"] != identity or saved["checksum"] != canonical_hash(saved["result"]):
                raise ValueError("IMDB baseline identity/checksum mismatch")
            return saved["result"]
        batch = encode(context.tokenizer, row["text"], context.cfg, context.cfg["device"])
        started = time.perf_counter()
        scores, logits = official_scores(context.model, batch, context.cfg["alti_root"])
        target = int(logits.argmax(-1))
        method = {"scores": scores.tolist(), "runtime_seconds": time.perf_counter() - started}
        result = {"input_ids": batch["input_ids"][0].tolist(), "target_class": target,
                  "original_probability": float(logits.softmax(-1)[0, target]), "methods": {"original_alti": method}}
        evaluation = official_imdb_evaluate(context, row, result["methods"], path.parent / path.stem / "official")
        method.update(metrics=evaluation["metrics"]["original_alti"], curves=evaluation["curves"]["original_alti"])
        if abs(method["curves"]["comp"][0] - result["original_probability"]) > 1e-5:
            raise RuntimeError("Baseline original probability mismatch")
        self.save(domain, row, result)
        return result


def baseline_all(experiment):
    from sfc_alti.io_utils import bootstrap_ci
    store = Baselines(experiment)
    context = SimpleNamespace(model=experiment.model, tokenizer=experiment.tokenizer, cfg=experiment.cfg, metadata=experiment.metadata)
    rows = []
    for index, row in enumerate(experiment.parts["test"], 1):
        result = store.load(context, "imdb", row)
        rows.append({"sample_id": row["sample_id"], "label": row["label"], "target_class": result["target_class"],
                     "method": "original_alti", **result["methods"]["original_alti"]["metrics"]})
        status_update(stage="original_alti_comp_suff", completed_samples=index, expected_samples=len(experiment.parts["test"]))
        if index == 1 or index % 10 == 0:
            print(f"ORIGINAL_ALTI_IMDB {index}/{len(experiment.parts['test'])}", flush=True)
    record = {"domain": "imdb", "method": "original_alti", "N": len(rows)}
    for metric in ("comp", "suff"):
        stats = bootstrap_ci([r[metric] for r in rows], 42, 1000)
        record.update({metric: stats["mean"], metric + "_ci_low": stats["ci_low"], metric + "_ci_high": stats["ci_high"]})
    csv_write(OUT / "original_alti_per_sample.csv", rows)
    csv_write(OUT / "original_alti_comp_suff.csv", [record])
    write_json(OUT / "original_alti_summary.json", {"complete": True, "N": len(rows),
                "methods": [record], "accuracy": sum(r["label"] == r["target_class"] for r in rows) / len(rows),
                "label_counts": {str(k): sum(r["label"] == k for r in rows) for k in (0, 1)}})
    return store


def prepare_selection(experiment, scope):
    from sfc_alti import causal_feature_selection as selection
    path = scope / "causal_selection.json"
    if path.exists():
        return
    sae = experiment.load_sae(11)
    discovery_path = scope / "candidate_discovery.json"
    status_update(stage="feature_discovery", completed_samples=0, expected_samples=128)
    discovery = read_json(discovery_path)
    if discovery is None:
        discovery = selection.discover_features(experiment.model, experiment.tokenizer, {11: sae},
                                               experiment.parts["discovery"], experiment.cfg)
        write_json(discovery_path, discovery)
    status_update(stage="causal_feature_selection", completed_samples=0, expected_samples=128)
    original = selection.active_nodes
    selection.active_nodes = lambda features, universe, cfg, mean_reference=None: [
        n for n in original(features, universe, cfg, mean_reference) if n[0] == 0]
    try:
        result = selection.validate_candidates(experiment.model, experiment.tokenizer, {11: sae},
                                              experiment.parts["causal_validation"], discovery, experiment.cfg)
    finally:
        selection.active_nodes = original
    result.update(target_model_fingerprint=experiment.metadata["model_fingerprint"],
                  source_sae_checkpoint_sha256=experiment.completions[11]["checkpoint_sha256"],
                  intervention_position_scope="Layer11/CLS", old_feature_ids_or_weights_reused=False)
    write_json(path, result)
    csv_write(scope / "feature_effects.csv", result["feature_effects"])
    del sae
    experiment.torch.cuda.empty_cache()


class AnalysisContext:
    def __init__(self, experiment, scope):
        import bert_figure3_validation as figure3
        from sfc_alti.io_utils import canonical_hash
        self.parent = experiment
        self.cfg, self.model, self.tokenizer, self.metadata = experiment.cfg, experiment.model, experiment.tokenizer, experiment.metadata
        self.parts, self.completions = experiment.parts, experiment.completions
        self.scope, self.out = scope, scope / "analysis"
        self.out.mkdir(parents=True, exist_ok=True)
        self.dev, self.test = self.parts["concept_development"], self.parts["test"]
        self.sae = experiment.load_sae(11)
        self.sets = read_json(scope / "causal_selection.json")["feature_sets"]
        self.selected, self.matched = self.sets["selected"]["11"], self.sets["activation_matched"]["11"]
        if len(self.selected) != 32 or len(self.matched) != 32:
            raise RuntimeError("The fixed Top32 design was not obtained")
        self.reference_path = scope / "reference.pt"
        if not self.reference_path.exists():
            values = figure3.make_reference(self.model, self.tokenizer, {11: self.sae}, self.parts["reference"], self.cfg, 8)
            temporary = self.reference_path.with_suffix(".pt.tmp")
            experiment.torch.save(values, temporary)
            temporary.replace(self.reference_path)
        self.official = figure3.official_functions(Path(self.cfg["sfc_root"]))
        self.config = copy.deepcopy(experiment.profile)
        self.config.update(selected=self.selected, matched=self.matched, dev_samples=len(self.dev),
                           cross_checkpoint_sae_reuse=True, training_data_protocol_sha256=sha256(OUT / "data_protocol.json"))
        self.numerics = self.config["numerics"]
        self.identity = {"config": self.config, "model": self.metadata["model_fingerprint"],
                         "sae_source_model": experiment.source_metadata["model_fingerprint"],
                         "sae_hashes": {str(l): c["checkpoint_sha256"] for l, c in self.completions.items()},
                         "selection_sha256": sha256(scope / "causal_selection.json"),
                         "reference_sha256": sha256(self.reference_path),
                         "dev_hashes": [r["text_hash"] for r in self.dev], "sources": experiment.sources}
        self.key = canonical_hash(self.identity)[:16]
        previous = read_json(self.out / "identity.json")
        if previous is not None and previous != self.identity:
            raise ValueError("Analysis identity changed; existing outputs protected")
        write_json(self.out / "identity.json", self.identity)
        write_json(self.out / "fixed_samples.json", {"development": self.dev, "formal": self.test,
                    "reference": self.parts["reference"], "formal_previously_inspected": True})

    def native_again(self):
        from sfc_alti.model_loader import load_model
        self.model, self.tokenizer, metadata = load_model(self.cfg)
        if metadata["model_fingerprint"] != self.metadata["model_fingerprint"]:
            raise ValueError("Target IMDB classifier changed")
        self.parent.model = self.model
        self.parent.tokenizer = self.tokenizer

    def engine(self):
        from sfc_alti.concept_integrated_gradients import ConceptIG
        return ConceptIG(self.model, self.tokenizer, self.sae, self.selected, self.matched,
                         read_json(self.out / "frozen_causal_weights.json"), self.numerics)


def analyze(experiment, store):
    import sfc_concept_ig_workflow as wf
    import mixed_sae_workflow as shared
    scope = OUT / "sfc/imdb"
    scope.mkdir(parents=True, exist_ok=True)
    # Module-local adapters in this fresh worker; upstream files are never edited.
    wf.RUN = scope
    wf.reuse_development_phase = lambda *args, **kwargs: False
    wf.official_evaluate = official_imdb_evaluate
    prepare_selection(experiment, scope)
    context = AnalysisContext(experiment, scope)
    try:
        status_update(stage="node_validation_and_ig_preflight", completed_samples=0, expected_samples=256)
        wf.stage_preflight(context)
        status_update(stage="formal_concept_ig", completed_samples=0, expected_samples=len(context.test))
        summary = shared.evaluate_formal(context, "imdb", context.test, store, context.out / "preflight_gate.json")
        csv_write(OUT / "all_comp_suff_comparisons.csv", summary["methods"])
        write_json(OUT / "analysis_summary.json", {"complete": True, "N": summary["N"], "errors": []})
    finally:
        wf.figures(context)


def report_and_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = quality_tables()
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    if rows:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
        for ax, metric, title, threshold in zip(axes,
                ("variance_explained", "prediction_agreement", "ce_change"),
                ("Reconstruction variance explained", "Prediction agreement", "CE increase"), (.7, .95, .1)):
            ax.plot([r["layer"] for r in rows], [r[metric] for r in rows], "o-", color="#24618c")
            ax.axhline(threshold, color="#555555", ls="--", label=f"Gate {threshold}")
            ax.set(xlabel="BERT layer (0-11)", ylabel=title, xticks=range(12))
            ax.grid(axis="y", alpha=.18)
            ax.legend(fontsize=8)
        fig.suptitle("BERT-IMDB | unchanged mixed SAE transfer | validation n=128")
        fig.savefig(folder / "sae_transfer_quality.png", dpi=150)
        plt.close(fig)
    status = read_json(OUT / "status.json", {})
    gate = read_json(OUT / "sae_transfer_gate.json")
    comparison = OUT / "all_comp_suff_comparisons.csv"
    baseline = OUT / "original_alti_comp_suff.csv"
    measured = comparison if comparison.exists() else baseline
    values = []
    if measured.exists():
        with measured.open(encoding="utf-8") as stream:
            values = list(csv.DictReader(stream))
        if values:
            fig, axes = plt.subplots(1, 2, figsize=(12, max(2.8, len(values) * .45 + 1.6)), layout="constrained")
            for ax, metric in zip(axes, ("comp", "suff")):
                points = [float(r[metric]) for r in values]
                low = [max(0, float(r[metric]) - float(r[metric + "_ci_low"])) for r in values]
                high = [max(0, float(r[metric + "_ci_high"]) - float(r[metric])) for r in values]
                ax.errorbar(points, range(len(values)), xerr=[low, high], fmt="o", capsize=4, color="#24618c")
                ax.set(yticks=range(len(values)), yticklabels=[r["method"] for r in values],
                       xlabel=metric + " | sample bootstrap 95% CI")
                ax.grid(axis="x", alpha=.18)
            fig.suptitle("BERT-IMDB | same fixed official-test prefix / length <=200")
            fig.savefig(folder / "comp_suff_comparison.png", dpi=150)
            plt.close(fig)
    text = ["# BERT-IMDB with unchanged mixed SAE checkpoints", "", f"State: {status.get('state', 'not_started')}.",
            "Classifier: " + CHECKPOINT + " @ " + REVISION + ".",
            "SAE source: BERT-SST2 mixed SST2/IMDB/Yelp/WikiText2; no training or weight updates.",
            "Cross-checkpoint transfer is measured; the original SAE completion identity is never relabeled.",
            "", "Transfer quality: " + (json.dumps(gate, ensure_ascii=False) if gate else "PENDING"), "",
            "Stage A / weight / IG gates are identical to the SST2 Concept IG profile. Failed gates block formal SAE methods.",
            "Original ALTI can be evaluated independently of SAE transfer quality.",
            "The first 1000 official IMDB test rows yield 371 eligible rows under the frozen length<=200 protocol; inspect the recorded label counts before population claims.",
            "Token metrics use the unchanged upstream evaluator and five nonzero probability drops divided by six.",
            "D2/historical-SAE comparators from the SST2 classifier are not reused on this different classifier.", "",
            "| Method | N | Comp | Suff |", "|---|---:|---:|---:|"]
    text.extend(f"| {r['method']} | {r['N']} | {float(r['comp']):.6f} | {float(r['suff']):.6f} |" for r in values)
    if status.get("blocked_reason"):
        text.extend(["", "Stopped at gate: " + str(status["blocked_reason"])])
    (OUT / "BERT_IMDB_REUSE_MIXED_SAE_REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def worker(stage):
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_update(state="running", pid=os.getpid(), stage="prepare", started_unix=time.time())
        experiment = None
        try:
            experiment = Experiment()
            quality = experiment.quality() if stage in ("quality", "all") else read_json(OUT / "sae_transfer_gate.json")
            store = baseline_all(experiment) if stage in ("baseline", "all") else Baselines(experiment)
            if stage in ("analyze", "all"):
                if not quality or not quality.get("passed"):
                    status_update(state="completed_with_failed_gates", stage="sae_transfer_quality",
                                  blocked_reason="Reused mixed SAEs failed target BERT-IMDB reconstruction-quality gate; no training and no forced SAE formal evaluation.")
                else:
                    analyze(experiment, store)
                    status_update(state="complete", stage="all")
            else:
                status_update(state="stage_complete", stage=stage)
        except BaseException as exc:
            if type(exc).__name__ == "GateFailure":
                status_update(state="completed_with_failed_gates", blocked_reason=str(exc))
                write_json(OUT / "analysis_summary.json", {"complete": False, "errors": [str(exc)]})
            else:
                status_update(state="failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
            traceback.print_exc()
        finally:
            if experiment is not None:
                try:
                    experiment.verify_source_unchanged()
                except BaseException as exc:
                    status_update(state="failed", error="Source integrity check: " + str(exc))
            status_update(finished_unix=time.time())
            try:
                report_and_figures()
            except BaseException:
                traceback.print_exc()
                status_update(report_error=traceback.format_exc())
            renderer = ROOT / "scripts/execute_imdb_reuse_notebook.py"
            if renderer.exists():
                with (OUT / "notebook_render.log").open("a") as stream:
                    subprocess.Popen(["/root/miniconda3/bin/python", "-u", str(renderer), "--report-only"],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "quality", "baseline", "analyze"), default="all")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--worker", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(read_status(), indent=2, ensure_ascii=False))
    elif args.start:
        print(json.dumps(ensure_job(args.stage), indent=2, ensure_ascii=False))
    else:
        worker(args.stage)


if __name__ == "__main__":
    main()
