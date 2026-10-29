#!/usr/bin/env python3
"""One configured SAE/Concept-IG workflow; datasets differ only in Notebook inputs.

All numerical methods come from the existing evaluation, selection and IG modules.
This entrypoint has no classifier/SAE training operation.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/root/autodl-tmp/envs/feature-circuits/bin/python"
JUPYTER_PYTHON = "/root/miniconda3/bin/python"
CONFIG = None
NAME = OUT = SOURCE = CHECKPOINT = REVISION = DATASET = None
METHODS = ("sfc_concept_ig", "sfc_concept_ig_unweighted", "matched_feature_concept_ig")
TERMINAL = ("complete", "completed_with_failed_gates", "stage_complete", "failed")
DEFAULT_PARAMETERS = dict(top_k=32, candidate_features=256, sae_validation_samples=128,
                          discovery_samples=128, causal_samples=128, dev_samples=256,
                          formal_limit=None, seed=42, ig_steps=100, ig_max_steps=6400,
                          ig_internal_batch_size=10)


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


def normalize_config(raw):
    config = copy.deepcopy(raw)
    required = ("project", "output", "source", "dataset", "checkpoint", "revision", "profile_path", "notebook")
    if any(not config.get(key) for key in required):
        raise ValueError("Notebook configuration requires " + ", ".join(required))
    for key in ("project", "output", "source", "profile_path", "notebook"):
        config[key] = str(Path(config[key]).resolve())
    project, output, source = [Path(config[k]) for k in ("project", "output", "source")]
    if output.parent != project / "results" or output == source:
        raise ValueError("Output must be a separate direct child of project/results")
    if not config["dataset"].replace("_", "").isalnum() or "/" in config["dataset"]:
        raise ValueError("Dataset must be a simple label; use partitions_path for data locations")
    config["partitions_path"] = str(Path(config.get("partitions_path") or source / "data_partitions.json").resolve())
    config["stage"] = config.get("stage", "all")
    if config["stage"] not in ("all", "quality", "baseline", "analyze"):
        raise ValueError("Unsupported workflow stage")
    if config.get("sae_training_enabled", False) is not False:
        raise ValueError("SAE training cannot be enabled in this workflow")
    config["sae_training_enabled"] = False
    unknown = set(config.get("parameters", {})) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError("Unsupported method parameters: " + str(sorted(unknown)))
    config["parameters"] = {**DEFAULT_PARAMETERS, **config.get("parameters", {})}
    p = config["parameters"]
    if p["top_k"] < 1 or p["candidate_features"] < 2 * p["top_k"]:
        raise ValueError("Candidate universe must permit equal-size selected and matched control sets")
    if not 200 <= p["dev_samples"] <= 256:
        raise ValueError("This frozen validation design requires 200-256 independent development rows")
    if any(p[k] < 1 for k in ("sae_validation_samples", "discovery_samples", "causal_samples", "ig_steps", "ig_internal_batch_size")):
        raise ValueError("Sample and integration budgets must be positive")
    if p["ig_max_steps"] < p["ig_steps"] or (p["formal_limit"] is not None and p["formal_limit"] < 1):
        raise ValueError("Invalid integration/formal budget")
    if p["seed"] != 42:
        raise ValueError("The shared frozen validation/bootstrap design uses seed 42")
    if config.get("search"):
        search = config["search"]
        for key in ("reuse_run", "confirmation_pool"):
            search[key] = str(Path(search[key]).resolve())
        search["k_values"] = sorted(set(search["k_values"]))
        if not search["k_values"] or any(not isinstance(k, int) or k < 1 or 2 * k > p["candidate_features"] for k in search["k_values"]):
            raise ValueError("Search K values need an equal-size unselected control pool")
        if search["confirmation_samples"] != p["dev_samples"] or search["confirmation_samples"] % 2:
            raise ValueError("Confirmation uses the same even sample budget as development")
        if search["confirmation_start"] < search["formal_prefix"] or not search.get("confirmation_pool_sha256"):
            raise ValueError("Confirmation must exclude the frozen formal prefix and pin the source file")
    return config


def configure(raw):
    global CONFIG, ROOT, NAME, OUT, SOURCE, CHECKPOINT, REVISION, DATASET
    CONFIG = normalize_config(raw)
    ROOT, OUT, SOURCE = [Path(CONFIG[k]) for k in ("project", "output", "source")]
    NAME, DATASET = OUT.name, CONFIG["dataset"]
    CHECKPOINT, REVISION = CONFIG["checkpoint"], CONFIG["revision"]
    return CONFIG


def scientific_config(config):
    return {k: v for k, v in config.items() if k not in ("stage", "notebook")}


def read_status(config=None):
    config = normalize_config(config or CONFIG)
    output = Path(config["output"])
    analysis = output / "sfc" / config["dataset"] / "analysis"
    result = read_json(output / "status.json", {"state": "not_started"})
    quality = [read_json(output / "sae_transfer_quality" / f"layer_{l:02d}.json") for l in range(12)]
    result["sae_layers"] = [q for q in quality if q is not None]
    result["sae_training_enabled"] = False
    result["output"] = str(output)
    result["completed_layers"] = len(result["sae_layers"])
    formal = read_json(analysis / ("progress_" + config["dataset"] + ".json"))
    if formal:
        result["formal_progress"] = formal
    batches = list((analysis / "stage_a_batches").glob("batch_*.json"))
    result["node_validation_completed"] = min(config["parameters"]["dev_samples"], len(batches) * 16)
    gate = read_json(analysis / "stage_a_gate.json")
    weights_gate = read_json(analysis / "stage_b_gate.json")
    ig_gate = read_json(analysis / "preflight_gate.json")
    if gate:
        result["node_validation_completed"] = gate.get("samples", result["node_validation_completed"])
    if gate and not gate.get("passed"):
        observed = []
        table = analysis / "layer11_validation.csv"
        if table.exists():
            with table.open(encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if row["method"] == "selected" and row["error_mode"] == "default":
                        observed.append({"group": row["group"], "n": int(row["n"]),
                                         "faithfulness": float(row["faithfulness"]) if row["faithfulness"] else None,
                                         "completeness": float(row["completeness"]) if row["completeness"] else None,
                                         "required_f": gate["rules"]["overall_f_min" if row["group"] == "overall" else "class_f_min"]})
        result["stop_details"] = {"gate": "stage_a", "kind": "scientific_gate", "path": str(analysis / "stage_a_gate.json"),
                                  "reasons": gate["reasons"], "observed": observed, "rules": gate["rules"],
                                  "message": "节点验证已完成，但未通过预先固定的门槛；因果权重和正式 IG 尚未执行。"}
    result["stage_status"] = {
        "sae_quality": "passed" if read_json(output / "sae_transfer_gate.json", {}).get("passed") else "pending_or_failed",
        "original_alti": "complete" if (output / "original_alti_summary.json").exists() else "pending",
        "node_validation": "passed" if gate and gate.get("passed") else "failed" if gate else "pending",
        "causal_weights": "blocked" if gate and not gate.get("passed") else "passed" if weights_gate and weights_gate.get("passed") else "failed" if weights_gate else "pending",
        "concept_ig": "blocked" if any(g and not g.get("passed") for g in (gate, weights_gate, ig_gate)) else "complete" if (analysis / ("formal_summary_" + config["dataset"] + ".json")).exists() else "pending"}
    if config.get("search"):
        result["search_progress"] = read_json(output / "search/progress.json", {})
        result["search_decision"] = read_json(output / "search/selection_decision.json")
    return result


def status_update(**values):
    current = read_json(OUT / "status.json", {})
    current.update(values, updated_unix=time.time(), sae_training_enabled=False)
    write_json(OUT / "status.json", current)


def live_worker(pid):
    try:
        args = (Path("/proc") / str(int(pid)) / "cmdline").read_bytes().split(b"\0")
        return b"--worker" in args and any(Path(a.decode(errors="replace")).name in
            ("sae_concept_workflow.py", "imdb_reuse_mixed_sae_workflow.py") for a in args if a)
    except (OSError, ValueError, TypeError):
        return False


class Workflow:
    """Notebook handle. Configuration is per handle, never shared kernel globals."""
    def __init__(self, configuration):
        self.config = normalize_config(configuration)
        self.output = Path(self.config["output"])

    def status(self):
        return read_status(self.config)

    def check_existing_configuration(self):
        saved = read_json(self.output / "workflow_config.json")
        if saved is not None:
            if scientific_config(saved) != scientific_config(self.config):
                raise ValueError("Method/model/data configuration changed; use a new output directory")
            protected = read_json(self.output / "protected_sources.json", {})
            for key in ("partitions_path", "profile_path"):
                path = self.config[key]
                if path in protected and sha256(path) != protected[path]:
                    raise ValueError("Frozen data/profile content changed; use a new output directory")
            return
        manifest = read_json(self.output / "manifest.json")
        if manifest is None:
            existing = [p.name for p in self.output.glob("*") if p.name not in ("launch.lock", "notebook_snapshots")]
            if existing:
                raise ValueError("Unrecognized existing output files; use a new output directory: " + str(existing))
            return
        # Completed pre-refactor results remain immutable and readable.
        model = manifest["model"]
        old = manifest["config"]
        p = self.config["parameters"]
        matches = (model["checkpoint"] == self.config["checkpoint"] and model["resolved_revision"] == self.config["revision"]
                   and old["dataset"] == self.config["dataset"]
                   and Path(manifest["source_sae_directory"]).resolve() == Path(self.config["source"])
                   and p == DEFAULT_PARAMETERS)
        protected = read_json(self.output / "protected_sources.json", {})
        matches = matches and all(protected.get(self.config[k]) == sha256(self.config[k])
                                  for k in ("partitions_path", "profile_path"))
        if not matches:
            raise ValueError("Existing result uses different inputs or method settings; choose a new output directory")

    def start(self):
        import fcntl
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / "launch.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.check_existing_configuration()
            state = self.status()
            if live_worker(state.get("pid")):
                return dict(action="attached", **state)
            if state.get("state") in ("complete", "completed_with_failed_gates"):
                return dict(action="reused_complete", **state)
            if (self.output / "manifest.json").exists() and not (self.output / "workflow_config.json").exists():
                raise ValueError("Historical run has a different code identity; inspect it or choose a new output directory")
            busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
            if busy:
                raise RuntimeError("GPU has existing compute processes; leave them untouched: " + busy)
            config_path = self.output / "workflow_config.json"
            write_json(config_path, self.config)
            write_json(self.output / "status.json", {"state": "starting", "requested_stage": self.config["stage"],
                       "updated_unix": time.time(), "sae_training_enabled": False})
            with (self.output / "workflow.log").open("a", buffering=1) as stream:
                process = subprocess.Popen([PYTHON, "-u", str(Path(__file__).resolve()), "--config", str(config_path), "--worker"],
                                           cwd=self.config["project"], stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            state = read_json(self.output / "status.json")
            state["pid"] = process.pid
            write_json(self.output / "status.json", state)
            return dict(action="started", **self.status())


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
        raise RuntimeError("CUDA is required for this workflow")
    torch.set_num_threads(2)
    return torch


def verify_source_completion(completion, source_metadata, target_metadata, project=None, source=None):
    if completion["model_fingerprint"] != source_metadata["model_fingerprint"]:
        raise ValueError("Source SAE does not belong to its recorded source classifier")
    if completion["hook"] != "attention.output.LayerNorm" or completion["fixture"]:
        raise ValueError("Unsupported or fixture SAE source")
    if completion["trainer_config"]["activation_dim"] != target_metadata["hidden_size"]:
        raise ValueError("SAE activation width differs from target BERT")
    if target_metadata["layers"] != 12 or target_metadata["vocabulary_sha256"] != source_metadata["vocabulary_sha256"]:
        raise ValueError("Target architecture/tokenizer differs from the frozen transfer design")
    checkpoint = (Path(project or ROOT) / completion["best_checkpoint"]).resolve()
    if not checkpoint.is_relative_to(Path(source or SOURCE).resolve()) or sha256(checkpoint) != completion["checkpoint_sha256"]:
        raise ValueError("Source checkpoint location or checksum mismatch")


def diagnose_node_counts(configuration, counts=(32, 64, 128, 256), include_all_features=True, destination=None):
    """Development-only K scan using saved selection and the existing ablation bridge.

    No discovery, fitting, gate changes or formal-test evaluation. The original
    completed run is read-only. An all-feature condition probes SAE reconstruction
    under the SAME mean-error baseline; it is not a mathematical upper bound.
    """
    config = normalize_config(configuration)
    session = Workflow(config)
    session.check_existing_configuration()
    project, run, source = [Path(config[k]) for k in ("project", "output", "source")]
    scope = run / "sfc" / config["dataset"]
    required = [run / "manifest.json", run / "data_partitions.json", scope / "causal_selection.json", scope / "reference.pt"]
    if not all(p.exists() for p in required):
        raise ValueError("Diagnosis needs an existing frozen selection/reference and model identity")
    saved = read_json(run / "manifest.json")
    selection = read_json(scope / "causal_selection.json")
    ranked = sorted(selection["feature_effects"], key=lambda r: (-abs(r["mean_effect"]), r["feature_id"]))
    counts = list(dict.fromkeys(int(k) for k in counts))
    if not counts or any(k < 1 or k > len(ranked) for k in counts):
        raise ValueError("K must be within the already measured candidate universe")
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if busy:
        raise RuntimeError("GPU has existing compute work: " + busy)
    output = Path(destination) if destination else project / "results" / (run.name + "_node_count_diagnostic_" + time.strftime("%Y%m%d_%H%M%S"))
    if output.parent.resolve() != (project / "results").resolve() or output.resolve() in (run.resolve(), source.resolve()):
        raise ValueError("Diagnostic output must be a fresh separate child of project/results")
    output.mkdir(exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_XET="1")
    sys.path[:0] = [str(project), str(project / "scripts")]
    from sfc_alti.config import setup_environment
    setup_environment()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(2)
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.sae_hooks import margin
    import bert_figure3_validation as figure3
    cfg = saved["config"]
    model, tokenizer, metadata = load_model(cfg)
    if metadata["model_fingerprint"] != saved["model"]["model_fingerprint"]:
        raise ValueError("Target model identity differs from the saved run")
    source_metadata = read_json(source / "manifest.json")["model"]
    completion = read_json(source / "checkpoints/layer_11_attention_output_ln/complete.json")
    verify_source_completion(completion, source_metadata, metadata, project=project, source=source)
    sae = load_sae(completion, source_metadata, cfg["device"])
    cached = torch.load(scope / "reference.pt", map_location="cpu", weights_only=True)
    reference = {"layers": {11: cached["layers"][11]}, "counts": cached["counts"]}
    official = figure3.official_functions(Path(cfg["sfc_root"]))
    bridge = figure3.BertBridge(model, tokenizer, {11: sae}, reference, cfg, official)
    conditions = {"top_" + str(k): [r["feature_id"] for r in ranked[:k]] for k in counts}
    if include_all_features:
        conditions["all_sae_features"] = list(range(sae.dict_size))
    rows = read_json(run / "data_partitions.json")["concept_development"]
    identity = {"source_run": str(run), "model": metadata["model_fingerprint"], "checkpoint_sha256": completion["checkpoint_sha256"],
                "selection_sha256": sha256(scope / "causal_selection.json"), "reference_sha256": sha256(scope / "reference.pt"),
                "counts": counts, "include_all_features": include_all_features,
                "development_sample_ids": [r["sample_id"] for r in rows], "primary_error_mode": "default",
                "scope": "exploratory development diagnosis; no formal-test tuning or gate override", "source_code_sha256": sha256(__file__)}
    write_json(output / "identity.json", identity)
    records = {name: [] for name in conditions}
    max_error = 0.0
    for offset in range(0, len(rows), 16):
        batch_rows = rows[offset:offset + 16]
        batch = encode(tokenizer, [r["text"] for r in batch_rows], cfg, cfg["device"])
        with torch.no_grad():
            logits = model(**batch).logits
            targets = logits.argmax(-1)
            fm = margin(logits, targets)
        full = bridge.evaluate(batch, targets, bridge.masks({}, 11, full=True))
        error = float((full - fm).abs().max())
        max_error = max(max_error, error)
        if not torch.allclose(full, fm, atol=3e-5, rtol=2e-5):
            raise RuntimeError("All-node restoration failed")
        empty = bridge.evaluate(batch, targets, bridge.masks({}, 11, empty=True))
        for name, features in conditions.items():
            mask = bridge.masks({"11": features}, 11)
            fc = bridge.evaluate(batch, targets, mask)
            complement = bridge.evaluate(batch, targets, mask, complement=True)
            records[name].extend({"sample_id": r["sample_id"], "target_class": int(targets[i]),
                                  "fm": float(fm[i]), "fempty": float(empty[i]), "fc": float(fc[i]), "fccomp": float(complement[i])}
                                 for i, r in enumerate(batch_rows))
        write_json(output / "progress.json", {"completed": min(offset + 16, len(rows)), "expected": len(rows)})
        print(f"NODE_COUNT_DIAGNOSIS {min(offset + 16, len(rows))}/{len(rows)}", flush=True)
    table = []
    import numpy as np
    rng = np.random.default_rng(42)
    for name, values in records.items():
        for group in figure3.aggregate(values, official[3]):
            subset = [r for r in values if group["group"] == "overall" or r["target_class"] == (0 if group["group"] == "negative" else 1)]
            denominator = np.array([r["fm"] - r["fempty"] for r in subset])
            f = np.array([r["fc"] - r["fempty"] for r in subset])
            c = np.array([r["fccomp"] - r["fempty"] for r in subset])
            draws = rng.integers(0, len(subset), (1000, len(subset)))
            d = denominator[draws].mean(1)
            fb = np.quantile(f[draws].mean(1) / d, [.025, .975])
            cb = np.quantile(c[draws].mean(1) / d, [.025, .975])
            table.append({"condition": name, "K": len(conditions[name]), **group,
                          "faithfulness_ci_low": float(fb[0]), "faithfulness_ci_high": float(fb[1]),
                          "completeness_ci_low": float(cb[0]), "completeness_ci_high": float(cb[1])})
    csv_write(output / "node_count_curve.csv", table)
    write_json(output / "records.json", records)
    reproduced_error = None
    original_table = scope / "analysis/layer11_validation.csv"
    original_count = len(selection["feature_sets"]["selected"]["11"])
    if original_count in counts and original_table.exists():
        with original_table.open(encoding="utf-8") as stream:
            original_f = next(float(r["faithfulness"]) for r in csv.DictReader(stream)
                              if r["method"] == "selected" and r["error_mode"] == "default" and r["group"] == "overall")
        current_f = next(r["faithfulness"] for r in table if r["condition"] == "top_" + str(original_count) and r["group"] == "overall")
        reproduced_error = abs(current_f - original_f)
        if reproduced_error > 2e-5:
            raise RuntimeError("Saved Top-K result was not reproduced; do not interpret the diagnostic curve")
    write_json(output / "summary.json", {"complete": True, "development_samples": len(rows), "full_restore_max_margin_error": max_error,
                "results": table, "original_topk_f_absolute_error": reproduced_error,
                "sae_training_performed": False, "formal_test_evaluated": False, "gate_changed": False})
    print("NODE_COUNT_DIAGNOSIS_SAVED " + str(output), flush=True)
    return output


class Experiment:
    def __init__(self):
        self.torch = libraries()
        from sfc_alti.model_loader import load_model
        from sfc_alti.io_utils import canonical_hash
        from sfc_alti.data_loader import validate_disjoint
        original = read_json(SOURCE / "manifest.json")
        self.source_metadata = original["model"]
        self.cfg = copy.deepcopy(original["config"])
        self.cfg.update(dataset=DATASET, checkpoint=CHECKPOINT, revision=REVISION, experiment_id=NAME,
                        run_training=False, general_corpus=None, general_corpus_path=None)
        parameters = CONFIG["parameters"]
        self.cfg.update(selected_features_per_layer=parameters["top_k"], candidate_universe_size=parameters["candidate_features"],
                        sae_validation_samples=parameters["sae_validation_samples"],
                        discovery_samples=parameters["discovery_samples"], causal_samples=parameters["causal_samples"])
        self.cfg["activation_floor"] = float(self.cfg["activation_floor"])
        self.model, self.tokenizer, self.metadata = load_model(self.cfg)
        if self.metadata["resolved_revision"] != REVISION:
            raise ValueError("Target checkpoint revision changed")
        partitions_path = Path(CONFIG["partitions_path"])
        partitions = read_json(partitions_path)
        self.parts = copy.deepcopy(partitions.get(DATASET, partitions))
        validate_disjoint(self.parts)
        for role, budget in (("validation", parameters["sae_validation_samples"]),
                             ("discovery", parameters["discovery_samples"]),
                             ("causal_validation", parameters["causal_samples"]),
                             ("concept_development", parameters["dev_samples"])):
            if len(self.parts[role]) < budget:
                raise ValueError(f"Frozen {role} partition has fewer than {budget} rows")
            self.parts[role] = self.parts[role][:budget]
        if parameters["formal_limit"] is not None:
            self.parts["test"] = self.parts["test"][:parameters["formal_limit"]]
        if not self.parts["test"] or not self.parts["reference"]:
            raise ValueError("Reference and test partitions must be nonempty")
        # evaluate_sae deliberately uses encode(training=True), truncating the
        # frozen SAE-validation rows to 200. The attribution roles use skip.
        for role in ("discovery", "causal_validation", "reference", "concept_development", "test"):
            if any(len(self.tokenizer(r["text"])["input_ids"]) > 200 for r in self.parts[role]):
                raise ValueError("Frozen " + role + " rows exceed the shared skip-length protocol")
        self.reuse = Path(CONFIG["search"]["reuse_run"]) if CONFIG.get("search") else None
        if self.reuse:
            previous = read_json(self.reuse / "manifest.json")
            if previous["model"]["model_fingerprint"] != self.metadata["model_fingerprint"]:
                raise ValueError("Reuse requires exactly the same target classifier")
            previous_parts = read_json(self.reuse / "data_partitions.json")
            for role in ("validation", "reference", "discovery", "causal_validation", "concept_development", "test"):
                signature = lambda rows: [(r["sample_id"], r["text_hash"], r["label"]) for r in rows]
                if signature(previous_parts[role]) != signature(self.parts[role]):
                    raise ValueError("Reuse partition changed: " + role)
            for field in ("max_length", "length_policy", "sae_hook", "ablation_reference", "activation_floor", "seed"):
                if previous["config"][field] != self.cfg[field]:
                    raise ValueError("Reuse protocol changed: " + field)
        self.completions = {l: read_json(SOURCE / "checkpoints" / f"layer_{l:02d}_attention_output_ln/complete.json") for l in range(12)}
        for completion in self.completions.values():
            verify_source_completion(completion, self.source_metadata, self.metadata)
        source_profile = Path(CONFIG["profile_path"])
        self.profile = copy.deepcopy(read_json(source_profile)["config"])
        if (self.profile["layer"], self.profile["position"]) != (11, 0):
            raise ValueError("This shared method requires the existing Layer11/CLS profile")
        self.profile.update(model="bert_" + DATASET, sae_family="reused_existing", selection_scope=DATASET,
                            formal_previously_inspected=True)
        self.profile["numerics"].update(steps=parameters["ig_steps"], max_steps=parameters["ig_max_steps"],
                                        internal_batch_size=parameters["ig_internal_batch_size"])
        self.source_files = [SOURCE / "manifest.json", SOURCE / "identity.json", partitions_path, source_profile]
        if (SOURCE / "all_comp_suff_comparisons.csv").exists():
            self.source_files.append(SOURCE / "all_comp_suff_comparisons.csv")
        self.source_files.extend(SOURCE / "checkpoints" / f"layer_{l:02d}_attention_output_ln" / name
                                 for l in range(12) for name in ("best.pt", "complete.json"))
        if self.reuse:
            old_scope = self.reuse / "sfc" / DATASET
            self.source_files.extend([self.reuse / "manifest.json", self.reuse / "identity.json", self.reuse / "data_partitions.json",
                                      old_scope / "candidate_discovery.json", old_scope / "reference.pt"])
            self.source_files.extend(self.reuse / "sae_transfer_quality" / f"layer_{layer:02d}.json" for layer in range(12))
            self.source_files.extend(sorted((self.reuse / "baselines" / DATASET).glob("sample_*.json")))
        code = [Path(__file__), ROOT / "scripts/mixed_sae_workflow.py", ROOT / "scripts/sfc_concept_ig_workflow.py",
                ROOT / "scripts/official_comp_suff.py", ROOT / "scripts/bert_figure3_validation.py",
                ROOT / "sfc_alti/evaluate_sae.py", ROOT / "sfc_alti/concept_integrated_gradients.py",
                ROOT / "sfc_alti/causal_feature_selection.py"]
        self.sources = {str(p): sha256(p) for p in code}
        identity = {"target_model": self.metadata, "source_model": self.source_metadata,
                    "source_sae_hashes": {str(l): c["checkpoint_sha256"] for l, c in self.completions.items()},
                    "source_partitions_sha256": sha256(partitions_path), "workflow_configuration": scientific_config(CONFIG),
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
        cross_checkpoint = self.source_metadata["model_fingerprint"] != self.metadata["model_fingerprint"]
        protocol = {"dataset": DATASET,
                    "source_partitions": str(partitions_path),
                    "counts": {k: len(v) for k, v in self.parts.items()}, "test_label_counts": labels,
                    "official_test_consider_first": self.profile.get("formal_consider_first", 1000),
                    "order": "frozen source-partition order, length<=200, no refill/shuffle; optional formal_limit truncates this order",
                    "test_class_balance_limit": "The fixed official prefix may contain one sentiment class; show counts, do not claim balanced population accuracy.",
                    "training": "none; original 12 mixed-corpus SAE checkpoints are read-only references",
                    "new_classifier": CHECKPOINT, "new_classifier_revision": REVISION,
                    "sae_source_classifier": self.source_metadata["checkpoint"],
                    "cross_checkpoint_transfer": cross_checkpoint, "sae_reconstruction_gate_required": True,
                    "bins": [0, .01, .05, .1, .2, .5], "aggregation": "five nonzero probability drops divided by six",
                    "model_dataset_association": CHECKPOINT + " evaluated on " + DATASET + "; SAE source " + self.source_metadata["checkpoint"]}
        protocol["partitions_sha256"] = sha256(OUT / "data_partitions.json")
        write_json(OUT / "data_protocol.json", protocol)
        write_json(OUT / "manifest.json", {"config": self.cfg, "model": self.metadata,
                    "sae_source_model": self.source_metadata, "source_sae_directory": str(SOURCE),
                    "cross_checkpoint_transfer": cross_checkpoint, "sae_training_enabled": False,
                    "source_checkpoint_hashes": identity["source_sae_hashes"], "data_protocol": protocol})
        self.key = canonical_hash(identity)[:16]

    def load_sae(self, layer):
        from sfc_alti.train_sae import load_sae
        completion = self.completions[layer]
        verify_source_completion(completion, self.source_metadata, self.metadata)
        # Preserve the original classifier identity when loading existing SAEs.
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
                old = self.reuse / "sae_transfer_quality" / path.name if self.reuse else None
                if old and old.exists():
                    result = read_json(old)
                    if (result["checkpoint_sha256"] != self.completions[layer]["checkpoint_sha256"] or
                        result["target_model_fingerprint"] != self.metadata["model_fingerprint"] or
                        result["samples"] != len(self.parts["validation"])):
                        raise ValueError("Cached reconstruction validation identity changed")
                    result["reused_from"] = {"path": str(old), "sha256": sha256(old)}
                    write_json(path, result)
                    rows.append(result)
                    quality_tables(rows)
                    print(f"REUSE_SAE_QUALITY {layer + 1}/12", flush=True)
                    continue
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
                              transfer=self.source_metadata["model_fingerprint"] != self.metadata["model_fingerprint"],
                              sae_training_performed=False, no_op_max_logit_error=error,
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


class Baselines:
    def __init__(self, experiment):
        self.experiment = experiment

    def path(self, row):
        return OUT / "baselines" / DATASET / f"sample_{row['original_index']:05d}.json"

    def save(self, domain, row, result):
        from sfc_alti.io_utils import canonical_hash
        identity = {"sample_id": row["sample_id"], "text_hash": row["text_hash"],
                    "model": self.experiment.metadata["model_fingerprint"]}
        write_json(self.path(row), {"identity": identity, "result": result, "checksum": canonical_hash(result)})

    def load(self, context, domain, row):
        from sfc_alti.io_utils import canonical_hash
        from sfc_alti.model_loader import encode
        from official_comp_suff import official_scores
        from sfc_concept_ig_workflow import official_evaluate
        path = self.path(row)
        identity = {"sample_id": row["sample_id"], "text_hash": row["text_hash"],
                    "model": context.metadata["model_fingerprint"]}
        cached = path
        if not cached.exists() and self.experiment.reuse:
            cached = self.experiment.reuse / "baselines" / DATASET / path.name
        if cached.exists():
            saved = read_json(cached)
            if saved["identity"] != identity or saved["checksum"] != canonical_hash(saved["result"]):
                raise ValueError("Baseline identity/checksum mismatch")
            return saved["result"]
        batch = encode(context.tokenizer, row["text"], context.cfg, context.cfg["device"])
        started = time.perf_counter()
        scores, logits = official_scores(context.model, batch, context.cfg["alti_root"])
        target = int(logits.argmax(-1))
        method = {"scores": scores.tolist(), "runtime_seconds": time.perf_counter() - started}
        result = {"input_ids": batch["input_ids"][0].tolist(), "target_class": target,
                  "original_probability": float(logits.softmax(-1)[0, target]), "methods": {"original_alti": method}}
        evaluation = official_evaluate(context, row, result["methods"], path.parent / path.stem / "official")
        method.update(metrics=evaluation["metrics"]["original_alti"], curves=evaluation["curves"]["original_alti"])
        if abs(method["curves"]["comp"][0] - result["original_probability"]) > 1e-5:
            raise RuntimeError("Baseline original probability mismatch")
        self.save(domain, row, result)
        return result


def baseline_all(experiment):
    from sfc_alti.io_utils import bootstrap_ci
    store = Baselines(experiment)
    context = SimpleNamespace(model=experiment.model, tokenizer=experiment.tokenizer, cfg=experiment.cfg,
                              metadata=experiment.metadata, evaluation_dataset=DATASET)
    rows = []
    for index, row in enumerate(experiment.parts["test"], 1):
        result = store.load(context, DATASET, row)
        rows.append({"sample_id": row["sample_id"], "label": row["label"], "target_class": result["target_class"],
                     "method": "original_alti", **result["methods"]["original_alti"]["metrics"]})
        status_update(stage="original_alti_comp_suff", completed_samples=index, expected_samples=len(experiment.parts["test"]))
        if index == 1 or index % 10 == 0:
            print(f"ORIGINAL_ALTI_{DATASET} {index}/{len(experiment.parts['test'])}", flush=True)
    record = {"domain": DATASET, "method": "original_alti", "N": len(rows)}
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
    status_update(stage="feature_discovery", completed_samples=0, expected_samples=len(experiment.parts["discovery"]))
    discovery = read_json(discovery_path)
    if discovery is None:
        if experiment.reuse:
            source_discovery = experiment.reuse / "sfc" / DATASET / "candidate_discovery.json"
            discovery = read_json(source_discovery)
            if discovery["discovery_sample_ids"] != [r["sample_id"] for r in experiment.parts["discovery"]]:
                raise ValueError("Discovery rows differ from cached full-dictionary scores")
            for stats in discovery["layers"].values():
                scores = stats["discovery_attribution_abs_sum"]
                if len(scores) != stats["dictionary_size"]:
                    raise ValueError("Cached discovery scores do not cover the whole dictionary")
                stats["universe"] = selection.candidate_universe(scores, experiment.cfg["candidate_universe_size"])
                stats["universe_size"] = len(stats["universe"])
            discovery["node_attributions"] = []
            discovery["reused_from"] = {"path": str(source_discovery), "sha256": sha256(source_discovery),
                                         "scope": "full-dictionary discovery statistics; token-node detail is not regenerated"}
        else:
            discovery = selection.discover_features(experiment.model, experiment.tokenizer, {11: sae},
                                                   experiment.parts["discovery"], experiment.cfg)
        write_json(discovery_path, discovery)
    status_update(stage="causal_feature_selection", completed_samples=0, expected_samples=len(experiment.parts["causal_validation"]))
    original = selection.active_nodes
    selection.active_nodes = lambda features, universe, cfg, mean_reference=None: [
        n for n in original(features, universe, cfg, mean_reference) if n[0] == 0]
    try:
        def progress(layer, completed, total):
            if completed == 1 or completed % 8 == 0 or completed == total:
                status_update(completed_samples=completed, expected_samples=total)
                print(f"CAUSAL_SELECTION layer={layer} {completed}/{total}", flush=True)
        result = selection.validate_candidates(experiment.model, experiment.tokenizer, {11: sae},
                                              experiment.parts["causal_validation"], discovery, experiment.cfg, progress=progress)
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
        self.evaluation_dataset = DATASET
        self.cfg, self.model, self.tokenizer, self.metadata = experiment.cfg, experiment.model, experiment.tokenizer, experiment.metadata
        self.parts, self.completions = experiment.parts, experiment.completions
        self.scope, self.out = scope, scope / "analysis"
        self.out.mkdir(parents=True, exist_ok=True)
        self.dev, self.test = self.parts["concept_development"], self.parts["test"]
        self.sae = experiment.load_sae(11)
        self.sets = read_json(scope / "causal_selection.json")["feature_sets"]
        self.selected, self.matched = self.sets["selected"]["11"], self.sets["activation_matched"]["11"]
        if len(self.selected) != experiment.cfg["selected_features_per_layer"] or len(self.matched) != experiment.cfg["selected_features_per_layer"]:
            raise RuntimeError("The predeclared feature-count design was not obtained")
        self.reference_path = Path(experiment.reference_path) if hasattr(experiment, "reference_path") else scope / "reference.pt"
        if not self.reference_path.exists():
            values = figure3.make_reference(self.model, self.tokenizer, {11: self.sae}, self.parts["reference"], self.cfg, 8)
            temporary = self.reference_path.with_suffix(".pt.tmp")
            experiment.torch.save(values, temporary)
            temporary.replace(self.reference_path)
        self.official = figure3.official_functions(Path(self.cfg["sfc_root"]))
        self.config = copy.deepcopy(experiment.profile)
        self.config.update(selected=self.selected, matched=self.matched, dev_samples=len(self.dev),
                           evaluation_role=getattr(experiment, "evaluation_role", "development"),
                           cross_checkpoint_sae_reuse=experiment.source_metadata["model_fingerprint"] != self.metadata["model_fingerprint"],
                           training_data_protocol_sha256=sha256(OUT / "data_protocol.json"))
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
            raise ValueError("Target classifier changed")
        self.parent.model = self.model
        self.parent.tokenizer = self.tokenizer

    def engine(self):
        from sfc_alti.concept_integrated_gradients import ConceptIG
        return ConceptIG(self.model, self.tokenizer, self.sae, self.selected, self.matched,
                         read_json(self.out / "frozen_causal_weights.json"), self.numerics)


def analyze(experiment, store):
    import sfc_concept_ig_workflow as wf
    import mixed_sae_workflow as shared
    scope = OUT / "sfc" / DATASET
    scope.mkdir(parents=True, exist_ok=True)
    # These legacy phase functions use RUN for weights and optional cache lookup.
    # This worker has its own process; independent Notebook handles share no state.
    wf.RUN = scope
    wf.reuse_development_phase = lambda *args, **kwargs: False
    prepare_selection(experiment, scope)
    context = AnalysisContext(experiment, scope)
    try:
        status_update(stage="node_validation_and_ig_preflight", completed_samples=0, expected_samples=len(context.dev))
        wf.stage_preflight(context)
        status_update(stage="formal_concept_ig", completed_samples=0, expected_samples=len(context.test))
        summary = shared.evaluate_formal(context, DATASET, context.test, store, context.out / "preflight_gate.json",
                                         references=["original_alti"])
        csv_write(OUT / "all_comp_suff_comparisons.csv", summary["methods"])
        write_json(OUT / "analysis_summary.json", {"complete": True, "N": summary["N"], "errors": []})
    finally:
        wf.figures(context)


def prepare_confirmation(experiment, settings):
    """Freeze balanced, length-eligible, unused rows before K-selection outcomes."""
    import pandas as pd
    from sfc_alti.data_loader import text_hash, validate_disjoint
    folder = OUT / "search"
    saved = folder / "confirmation_samples.json"
    if saved.exists():
        protocol = read_json(folder / "confirmation_protocol.json", {})
        if protocol.get("samples_sha256") != sha256(saved) or protocol.get("source_sha256") != settings["confirmation_pool_sha256"]:
            raise ValueError("Frozen confirmation sample identity changed or is incomplete")
        return read_json(saved)
    pool = Path(settings["confirmation_pool"])
    if sha256(pool) != settings["confirmation_pool_sha256"]:
        raise ValueError("Confirmation source checksum changed")
    text_column, label_column = settings.get("text_column", "text"), settings.get("label_column", "label")
    data = pd.read_parquet(pool, columns=[text_column, label_column])
    excluded, partition_files = set(), {}
    def collect(value):
        if isinstance(value, dict):
            if "text" in value:
                excluded.add(text_hash(value["text"]))
            else:
                for v in value.values(): collect(v)
        elif isinstance(value, list):
            for v in value: collect(v)
    # Exclude text from every pre-existing project partition, including SAE
    # training, feature fitting, previous development and formal evaluation.
    for path in sorted((ROOT / "results").glob("*/data_partitions.json")):
        collect(read_json(path))
        partition_files[str(path)] = sha256(path)
    for text in data[text_column].iloc[:settings["formal_prefix"]]:
        excluded.add(text_hash(text))
    candidates = []
    for index in range(settings["confirmation_start"], len(data)):
        raw = data.iloc[index]
        text, label = str(raw[text_column]), int(raw[label_column])
        key = text_hash(text)
        if label not in (0, 1) or not text.strip() or key in excluded:
            continue
        order = hashlib.sha256(f"42:confirmation:{DATASET}:{index}:{key}".encode()).hexdigest()
        candidates.append((order, index, text, label, key))
    candidates.sort()
    target = settings["confirmation_samples"] // 2
    counts, rows, seen = {0: 0, 1: 0}, [], set()
    for order, index, text, label, key in candidates:
        if counts[label] >= target or key in seen:
            continue
        if len(experiment.tokenizer(text)["input_ids"]) > experiment.cfg["max_length"]:
            continue
        counts[label] += 1
        seen.add(key)
        rows.append({"sample_id": f"{DATASET}:confirmation:{index}", "role": "confirmation", "text": text,
                     "label": label, "text_hash": key, "source": str(pool), "domain": DATASET, "original_index": index})
        if all(n == target for n in counts.values()):
            break
    if not all(n == target for n in counts.values()):
        raise ValueError("Not enough unused, length-eligible confirmation rows in each class")
    validate_disjoint({**experiment.parts, "confirmation": rows})
    write_json(saved, rows)
    write_json(folder / "confirmation_protocol.json", {"source": str(pool), "source_sha256": sha256(pool),
        "source_start_index": settings["confirmation_start"], "excluded_formal_prefix": settings["formal_prefix"],
        "excluded_partition_sha256": partition_files, "label_counts": counts, "samples": len(rows),
        "selection": "seed42 salted hash order within balanced labels; skip length>200 and duplicates; no model outcomes used",
        "frozen_before_K_comparison": True, "formal_test_used_for_tuning": False,
        "classifier_training_exposure": settings.get("classifier_training_exposure", "not established"),
        "samples_sha256": sha256(saved),
        "sample_ids": [r["sample_id"] for r in rows]})
    return rows


def choose_search_k(gates):
    """Choose once on development; confirmation never selects an alternative K."""
    eligible = [int(k) for k, gate in gates.items() if gate.get("passed")]
    return min(eligible) if eligible else None


def search_and_confirm(experiment, store):
    import gc
    import sfc_concept_ig_workflow as wf
    import mixed_sae_workflow as shared
    from sfc_alti import causal_feature_selection as selection
    from sfc_alti.model_loader import load_model
    settings = CONFIG["search"]
    root = OUT / "search"
    root.mkdir(exist_ok=True)
    confirmation = prepare_confirmation(experiment, settings)
    pool = root / "pool"
    pool.mkdir(exist_ok=True)
    maximum = max(settings["k_values"])
    previous_k = experiment.cfg["selected_features_per_layer"]
    experiment.cfg["selected_features_per_layer"] = maximum
    try:
        prepare_selection(experiment, pool)
    finally:
        experiment.cfg["selected_features_per_layer"] = previous_k
    measured = read_json(pool / "causal_selection.json")
    discovery = read_json(pool / "candidate_discovery.json")
    reference = experiment.reuse / "sfc" / DATASET / "reference.pt"
    wf.reuse_development_phase = lambda *args, **kwargs: False
    table, gates = [], {}

    def context_for(k, scope, rows, role):
        variant = copy.copy(experiment)
        variant.cfg = copy.deepcopy(experiment.cfg)
        variant.cfg["selected_features_per_layer"] = k
        variant.parts = {**experiment.parts, "concept_development": rows}
        variant.reference_path, variant.evaluation_role = reference, role
        # A fresh native classifier prevents an earlier nnsight wrapper from
        # changing the state of the next K or the independent confirmation.
        variant.model, variant.tokenizer, metadata = load_model(variant.cfg)
        if metadata["model_fingerprint"] != experiment.metadata["model_fingerprint"]:
            raise ValueError("Search classifier identity changed")
        payload = copy.deepcopy(measured)
        local_discovery = copy.deepcopy(discovery)
        payload["feature_sets"] = selection.select_feature_sets(payload["feature_effects"], local_discovery, variant.cfg)
        payload["activation_matching"] = {key: val.get("control_matching", []) for key, val in local_discovery["layers"].items()}
        if len(payload["feature_sets"]["selected"]["11"]) != k:
            raise ValueError("Insufficient measured eligible features for K=" + str(k))
        scope.mkdir(parents=True, exist_ok=True)
        path = scope / "causal_selection.json"
        if path.exists() and read_json(path) != payload:
            raise ValueError("Frozen per-K selection changed")
        write_json(path, payload)
        csv_write(scope / "feature_effects.csv", payload["feature_effects"])
        wf.RUN = scope
        return AnalysisContext(variant, scope)

    for index, k in enumerate(settings["k_values"], 1):
        scope = root / "tuning" / f"k_{k:04d}"
        context = context_for(k, scope, experiment.parts["concept_development"], "tuning")
        status_update(stage="K_search", current_k=k, completed_k=index - 1, expected_k=len(settings["k_values"]))
        try:
            wf.stage_a(context)
        except wf.GateFailure:
            # Only scientific gate failures continue to the next predeclared K.
            # Missing artifacts or runtime errors must stop the worker.
            if not (context.out / "stage_a_gate.json").exists():
                raise
        gate = read_json(context.out / "stage_a_gate.json")
        gates[k] = gate
        with (context.out / "layer11_validation.csv").open(encoding="utf-8") as stream:
            table.extend({"K": k, "gate_passed": gate["passed"], "gate_reasons": json.dumps(gate["reasons"]), **row}
                         for row in csv.DictReader(stream) if row["method"] == "selected" and row["error_mode"] == "default")
        csv_write(root / "K_comparison.csv", table)
        write_json(root / "progress.json", {"completed_k": index, "expected_k": len(settings["k_values"]), "current_k": k})
        print(f"K_SEARCH {index}/{len(settings['k_values'])} K={k} passed={gate['passed']}", flush=True)
        wf.figures(context)
        del context
        gc.collect()
        experiment.torch.cuda.empty_cache()
    chosen = choose_search_k(gates)
    decision = {"selected_k": chosen, "rule": "smallest predeclared K passing ALL original Stage A rules on development",
                "development_gate_sha256": {str(k): sha256(root / "tuning" / f"k_{k:04d}" / "analysis/stage_a_gate.json") for k in gates},
                "confirmation_sha256": sha256(root / "confirmation_samples.json"), "confirmation_used_for_selection": False,
                "confirmation_failure_policy": "stop; do not try a different K", "formal_test_used_for_selection": False}
    path = root / "selection_decision.json"
    if path.exists() and read_json(path) != decision:
        raise ValueError("Frozen K decision changed")
    write_json(path, decision)
    if chosen is None:
        status_update(state="completed_with_failed_gates", stage="K_search", completed_k=len(gates),
                      blocked_reason="No predeclared K passed the original development gates; confirmation and formal IG not run")
        write_json(OUT / "analysis_summary.json", {"complete": False, "scope": "K_search", "selected_k": None,
                                                  "confirmation_evaluated": False, "formal_ig_evaluated": False})
        return
    context = context_for(chosen, OUT / "sfc" / DATASET, confirmation, "confirmation")
    status_update(stage="independent_confirmation", selected_k=chosen, completed_samples=0, expected_samples=len(confirmation))
    try:
        # stage_preflight applies the unchanged Stage A/B/numerical gates.
        wf.stage_preflight(context)
        status_update(stage="formal_concept_ig", completed_samples=0, expected_samples=len(context.test))
        summary = shared.evaluate_formal(context, DATASET, context.test, store, context.out / "preflight_gate.json",
                                         references=["original_alti"])
        csv_write(OUT / "all_comp_suff_comparisons.csv", summary["methods"])
        write_json(OUT / "analysis_summary.json", {"complete": True, "N": summary["N"], "selected_k": chosen, "errors": []})
        status_update(state="complete", stage="all", selected_k=chosen)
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
        fig.suptitle(f"BERT-{DATASET.upper()} | reused SAE | validation n={rows[0]['samples']}")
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
            fig.suptitle(f"BERT-{DATASET.upper()} | frozen test rows / length <=200")
            fig.savefig(folder / "comp_suff_comparison.png", dpi=150)
            plt.close(fig)
    protocol = read_json(OUT / "data_protocol.json", {})
    text = [f"# BERT-{DATASET.upper()} with reused SAE checkpoints", "", f"State: {status.get('state', 'not_started')}.",
            "Classifier: " + CHECKPOINT + " @ " + REVISION + ".",
            "SAE source: " + str(SOURCE) + "; no training or weight updates.",
            "Original SAE classifier identity is retained when loading checkpoints.",
            "", "Transfer quality: " + (json.dumps(gate, ensure_ascii=False) if gate else "PENDING"), "",
            "Stage A / weight / IG gates are identical to the SST2 Concept IG profile. Failed gates block formal SAE methods.",
            "Original ALTI can be evaluated independently of SAE transfer quality.",
            "Frozen test counts: " + str(protocol.get("counts", {})) + "; labels: " + str(protocol.get("test_label_counts", {})) + ".",
            "Token metrics use the unchanged upstream evaluator and five nonzero probability drops divided by six.",
            "Configured formal comparators: original_alti.", "",
            "| Method | N | Comp | Suff |", "|---|---:|---:|---:|"]
    text.extend(f"| {r['method']} | {r['N']} | {float(r['comp']):.6f} | {float(r['suff']):.6f} |" for r in values)
    if status.get("blocked_reason"):
        text.extend(["", "Stopped at gate: " + str(status["blocked_reason"])])
    (OUT / "SAE_CONCEPT_REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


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
                                  blocked_reason="Reused SAEs failed target reconstruction-quality gate; formal SAE methods blocked.")
                else:
                    if CONFIG.get("search"):
                        search_and_confirm(experiment, store)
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
            with (OUT / "notebook_render.log").open("a") as stream:
                subprocess.Popen([JUPYTER_PYTHON, "-u", str(Path(__file__).resolve()),
                                  "--config", str(OUT / "workflow_config.json"), "--render"],
                                 cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)


def render_notebook(config, destination=None):
    """Refresh Notebook outputs without starting/resuming the scientific worker."""
    import nbformat
    from nbclient import NotebookClient
    config = normalize_config(config)
    target = (Path(destination) if destination else
              Path(config["output"]) / "notebook_snapshots" / (Path(config["notebook"]).stem + ".executed.ipynb"))
    # Save the renderer's inputs beside its new snapshot, leaving historical
    # result metadata untouched when rendering a pre-refactor completed run.
    config_path = target.parent / "render_config.json"
    write_json(config_path, config)
    os.environ["SFC_SHARED_CONFIG"] = str(config_path)
    os.environ["SFC_WORKFLOW_REPORT_ONLY"] = "1"
    notebook = nbformat.read(config["notebook"], as_version=4)
    client = NotebookClient(notebook, timeout=600, kernel_name="feature-circuits-uv",
                            resources={"metadata": {"path": config["project"]}})
    def save(**kwargs):
        temporary = target.with_suffix(".ipynb.tmp")
        nbformat.write(notebook, temporary)
        temporary.replace(target)
    client.on_cell_executed = save
    try:
        client.execute()
    finally:
        save()
    errors = [output for cell in notebook.cells if cell.cell_type == "code"
              for output in cell.get("outputs", []) if output.output_type == "error"]
    print(json.dumps({"notebook": str(target), "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
                      "errors": len(errors)}, ensure_ascii=False), flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Configuration serialized from the Notebook")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--worker", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--render", action="store_true")
    args = parser.parse_args()
    config = configure(read_json(args.config))
    if args.status:
        print(json.dumps(read_status(), indent=2, ensure_ascii=False))
    elif args.start:
        print(json.dumps(Workflow(config).start(), indent=2, ensure_ascii=False))
    elif args.render:
        render_notebook(config)
    else:
        worker(config["stage"])


if __name__ == "__main__":
    main()
