#!/usr/bin/env python3
"""One configured SAE/Concept-IG workflow; datasets differ only in Notebook inputs.

All numerical methods come from the existing evaluation, selection and IG modules.
This entrypoint has no classifier/SAE training operation.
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
import copy
import csv
import hashlib
import json
import os
import shutil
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
        return _bert_paths().loads_result_json(Path(path).read_text(encoding="utf-8"))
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
    if output.parent not in (project / "results", project / "results" / "bert") or output == source:
        raise ValueError("Output must be a separate direct child of project/results or project/results/bert")
    if not config["dataset"].replace("_", "").isalnum() or "/" in config["dataset"]:
        raise ValueError("Dataset must be a simple label; use partitions_path for data locations")
    config["partitions_path"] = str(Path(config.get("partitions_path") or source / "data_partitions.json").resolve())
    config["stage"] = config.get("stage", "all")
    if config["stage"] not in ("all", "quality", "baseline", "analyze", "inspect", "causal", "preflight", "report", "layer_screening"):
        raise ValueError("Unsupported workflow stage")
    if config.get("sae_training_enabled", False) is not False:
        raise ValueError("SAE training cannot be enabled in this workflow")
    config["sae_training_enabled"] = False
    if config.get("node_gate_policy", "strict") not in ("strict", "record_only"):
        raise ValueError("Node gate policy must be strict or explicitly record_only")
    for key in ("reuse_run", "continue_from"):
        if config.get(key):
            config[key] = str(Path(config[key]).resolve())
            if not Path(config[key]).is_relative_to(project / "results") or Path(config[key]) == output:
                raise ValueError("Reuse/continuation must reference a separate existing project result")
    if config.get("continue_from") and not config.get("reuse_run"):
        raise ValueError("Continuation must name the compatible model/data cache run")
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
    if config.get("layer_screening"):
        settings = config["layer_screening"]
        layers = settings.get("layers")
        if not layers or layers != sorted(set(layers)) or any(type(l) is not int or not 0 <= l < 12 for l in layers):
            raise ValueError("Screening layers must be ordered unique BERT layer indices 0..11")
        if config.get("transfer_validation") or config.get("search") or config.get("continue_from"):
            raise ValueError("Layer screening is a separate development-only run")
        if not config.get("reuse_run") or config["stage"] != "layer_screening":
            raise ValueError("Layer screening requires existing quality/data caches and its own stage")
        if settings.get("sae_architecture") != "relu_l1" or settings.get("selection_position") != "cls":
            raise ValueError("Layer screening uses recorded ReLU-L1 SAEs and the existing CLS selection rule")
        settings["reuse_selection"] = {str(k): str(Path(v).resolve()) for k, v in settings.get("reuse_selection", {}).items()}
        if any(int(k) not in layers for k in settings["reuse_selection"]):
            raise ValueError("Reused selection must belong to a screened layer")
        config["node_gate_policy"] = "record_only"  # Record every layer; only passed layers are retained.
    if config.get("transfer_validation"):
        settings = config["transfer_validation"]
        if config.get("node_gate_policy") != "record_only" or not config.get("continue_from"):
            raise ValueError("Exploratory transfer validation requires explicit record_only and frozen continuation")
        if settings.get("eval_split", "both") not in ("both", "existing", "independent"):
            raise ValueError("eval_split must be both/existing/independent")
        if settings.get("sae_architecture") != "relu_l1" or settings.get("sae_position") != "cls":
            raise ValueError("Use the recorded ReLU-L1 / CLS method")
        if settings.get("sae_layers") != [11]:
            raise ValueError("The saved transfer method uses Layer11; no new cross-layer aggregation")
        if settings.get("methods") != ["original_alti", *METHODS]:
            raise ValueError("Transfer validation uses Original ALTI and the three existing Concept IG methods")
        for key in ("confirmation_samples", "confirmation_protocol", "selection_decision"):
            settings[key] = str(Path(settings[key]).resolve())
        if not settings.get("confirmation_sha256") or not settings.get("confirmation_protocol_sha256"):
            raise ValueError("Pin the existing independent sample file and protocol, do not draw replacements")
        if not config.get("reuse_run"):
            raise ValueError("Completed quality checks and baseline must be reused, not recomputed")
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
    if config.get("layer_screening"):
        result["sae_quality_completed_layers"] = len(result["sae_layers"])
        result["layer_selection"] = read_json(output / "selected_layers.json")
    else:
        result["completed_layers"] = len(result["sae_layers"])
    formal = read_json(analysis / ("progress_" + config["dataset"] + ".json"))
    if formal:
        result["formal_progress"] = formal
    if config.get("transfer_validation"):
        result["independent_formal_progress"] = read_json(analysis / ("progress_" + config["dataset"] + "_independent.json"))
        result["transfer_validation_splits"] = [read_json(p) for p in
            sorted((output / "transfer_validation").glob("*/summary.json"))]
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
        if config.get("node_gate_policy") == "record_only":
            result["stop_details"]["message"] = "节点验证未通过；本轮按显式 record_only 配置继续探索性 Comp/Suff，数值和架构检查仍须通过。"
    node_blocked = gate and not gate.get("passed") and config.get("node_gate_policy", "strict") == "strict"
    result["stage_status"] = {
        "sae_quality": "passed" if read_json(output / "sae_transfer_gate.json", {}).get("passed") else "pending_or_failed",
        "original_alti": "complete" if (output / "original_alti_summary.json").exists() else "pending",
        "node_validation": "passed" if gate and gate.get("passed") else "failed" if gate else "pending",
        "causal_weights": "blocked" if node_blocked else "passed" if weights_gate and weights_gate.get("passed") else "failed" if weights_gate else "pending",
        "concept_ig": "blocked" if node_blocked or any(g and not g.get("passed") for g in (weights_gate, ig_gate)) else "complete" if (analysis / ("formal_summary_" + config["dataset"] + ".json")).exists() else "pending"}
    result["evaluation_policy"] = "exploratory" if config.get("node_gate_policy") == "record_only" else "strict"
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
        if self.config["stage"] == "inspect":
            result = inspect_transfer_inputs(self.config)
            return dict(action="inspected", state="inputs_ready" if result["ready"] else "inputs_incomplete", **result)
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
            busy = (subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
                    if self.config["stage"] != "report" else "")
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


def inspect_transfer_inputs(raw):
    """Read-only preparation; no classifier, Torch, dataset resampling or GPU."""
    config = normalize_config(raw)
    errors, details = [], {}
    for key in ("partitions_path", "profile_path"):
        if not Path(config[key]).is_file():
            errors.append("Missing " + key)
    target = read_json(Path(config["reuse_run"]) / "manifest.json", {}) if config.get("reuse_run") else {}
    if target and (target["model"]["checkpoint"] != config["checkpoint"] or target["model"]["resolved_revision"] != config["revision"]):
        errors.append("Target classifier differs from the baseline cache")
    settings = config.get("transfer_validation", {})
    if settings:
        continuation = Path(config["continue_from"])
        identity = read_json(continuation / "analysis/identity.json", {})
        gate = read_json(continuation / "analysis/stage_a_gate.json", {})
        if len(identity.get("config", {}).get("selected", [])) != config["parameters"]["top_k"]:
            errors.append("Concept Top-K differs from saved continuation IDs")
        if len(identity.get("config", {}).get("matched", [])) != config["parameters"]["top_k"]:
            errors.append("Activation-matched controls differ from the required size")
        for key, sha_key in (("confirmation_samples", "confirmation_sha256"),
                             ("confirmation_protocol", "confirmation_protocol_sha256")):
            path = Path(settings[key])
            if not path.is_file() or sha256(path) != settings[sha_key]:
                errors.append("Missing/changed " + key)
        parts = read_json(config["partitions_path"], {})
        parts = parts.get(config["dataset"], parts)
        confirmation = read_json(settings["confirmation_samples"], [])
        details.update(existing_samples=len(parts.get("test", [])), independent_samples=len(confirmation),
                       original_node_gate_passed=gate.get("passed"), original_node_gate_reasons=gate.get("reasons"),
                       original_selected_k=read_json(settings["selection_decision"], {}).get("selected_k"),
                       exploratory_concept_topk=config["parameters"]["top_k"],
                       independent_label_counts={str(k): sum(r["label"] == k for r in confirmation) for k in (0, 1)})
        if settings.get("existing_samples") != details["existing_samples"]:
            errors.append("Existing sample count differs from the frozen plan")
        if settings.get("independent_samples") != details["independent_samples"]:
            errors.append("Independent count differs from the frozen plan")
        usage = Path(config["project"]) / "exports/validation_usage" / (settings["confirmation_sha256"] + ".json")
        consumed = read_json(usage)
        if consumed and consumed["identity"]["owner_output"] != config["output"]:
            errors.append("Independent data were already consumed by another run")
        details["independent_usage"] = consumed
    return {"ready": not errors, "errors": errors, "details": details,
            "evaluation_policy": "exploratory" if config.get("node_gate_policy") == "record_only" else "strict",
            "gpu_work_executed": False}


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
    checkpoint = (_bert_paths().result_path(Path(project or ROOT) / completion["best_checkpoint"])).resolve()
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
    output = Path(destination) if destination else project / "results" / "bert" / (run.name + "_node_count_diagnostic_" + time.strftime("%Y%m%d_%H%M%S"))
    if output.parent.resolve() not in ((project / "results").resolve(), (project / "results" / "bert").resolve()) or output.resolve() in (run.resolve(), source.resolve()):
        raise ValueError("Diagnostic output must be a fresh separate child of project/results or project/results/bert")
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
        reuse = CONFIG.get("reuse_run") or CONFIG.get("search", {}).get("reuse_run")
        self.reuse = Path(reuse) if reuse else None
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
        if "node_gate_policy" in CONFIG:
            self.profile["node_gate_policy"] = CONFIG["node_gate_policy"]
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
        if CONFIG.get("continue_from"):
            old_scope = Path(CONFIG["continue_from"])
            self.source_files.append(old_scope / "causal_selection.json")
            self.source_files.extend(old_scope / "analysis" / name for name in
                ("identity.json", "stage_a_gate.json", "stage_a_records.json", "layer11_validation.csv",
                 "layer11_paired_controls.csv", "layer11_fixed_folds.csv"))
        if CONFIG.get("transfer_validation"):
            self.source_files.extend(Path(CONFIG["transfer_validation"][key]) for key in
                                     ("confirmation_samples", "confirmation_protocol", "selection_decision"))
        if CONFIG.get("layer_screening"):
            for directory in CONFIG["layer_screening"]["reuse_selection"].values():
                self.source_files.append(Path(directory) / "causal_selection.json")
                self.source_files.append(Path(directory) / "analysis/identity.json")
        code = [Path(__file__), ROOT / "scripts/mixed_sae_workflow.py", ROOT / "scripts/sfc_concept_ig_workflow.py",
                ROOT / "scripts/official_comp_suff.py", ROOT / "scripts/bert_figure3_validation.py",
                ROOT / "sfc_alti/evaluate_sae.py", ROOT / "sfc_alti/concept_integrated_gradients.py",
                ROOT / "sfc_alti/causal_feature_selection.py"]
        if CONFIG.get("layer_screening"):
            code.append(ROOT / "scripts/sae_layer_screening.py")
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
        protocol["evaluation_policy"] = "exploratory" if CONFIG.get("node_gate_policy") == "record_only" else "strict"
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
            if CONFIG.get("layer_screening"):
                status_update(stage="sae_transfer_quality", current_sae_quality_layer=layer,
                              sae_quality_completed_layers=len(rows), current_layer=None,
                              completed_layers=0, expected_layers=len(CONFIG["layer_screening"]["layers"]))
            else:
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
                if CONFIG.get("transfer_validation") or CONFIG.get("layer_screening"):
                    raise FileNotFoundError("Required completed quality artifact missing; not rerunning quality: " + str(old))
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
    def __init__(self, experiment, namespace=None):
        self.experiment = experiment
        self.namespace = namespace or DATASET

    def path(self, row):
        return OUT / "baselines" / self.namespace / f"sample_{row['original_index']:05d}.json"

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
        if not cached.exists() and self.experiment.reuse and self.namespace == DATASET:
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


def analyze(experiment, store, phase="all"):
    import sfc_concept_ig_workflow as wf
    import mixed_sae_workflow as shared
    scope = OUT / "sfc" / DATASET
    scope.mkdir(parents=True, exist_ok=True)
    # These legacy phase functions use RUN for weights and optional cache lookup.
    # This worker has its own process; independent Notebook handles share no state.
    wf.RUN = scope
    wf.reuse_development_phase = lambda *args, **kwargs: False
    if CONFIG.get("continue_from"):
        reuse_analysis(experiment, scope)
    else:
        prepare_selection(experiment, scope)
    context = AnalysisContext(experiment, scope)
    try:
        if CONFIG.get("transfer_validation"):
            freeze_transfer_plan(experiment, context)
            transfer_model_smoke(context)
        if phase == "causal":
            wf.stage_a(context)
            wf.stage_weights(context)
            return
        status_update(stage="node_validation_and_ig_preflight", completed_samples=0, expected_samples=len(context.dev))
        wf.stage_preflight(context)
        if phase == "preflight":
            return
        status_update(stage="formal_concept_ig", completed_samples=0, expected_samples=len(context.test))
        summary = shared.evaluate_formal(context, DATASET, context.test, store, context.out / "preflight_gate.json",
                                         references=["original_alti"])
        csv_write(OUT / "all_comp_suff_comparisons.csv", summary["methods"])
        write_json(OUT / "analysis_summary.json", {"complete": True, "N": summary["N"],
                    "evaluation_policy": summary.get("evaluation_policy", "strict"),
                    "node_validation_passed": read_json(context.out / "stage_a_gate.json")["passed"], "errors": []})
        if CONFIG.get("transfer_validation"):
            labels = {r.get("label") for r in context.test}
            population = "negative-class" if labels == {0} else "positive-class" if labels == {1} else "mixed-label"
            transfer_split_report(context, DATASET, context.test, store,
                                  "existing_" + str(len(context.test)), DATASET.upper() +
                                  " exploratory evaluation - " + population + " short-text subset")
            settings = CONFIG["transfer_validation"]
            if settings.get("eval_split", "both") in ("both", "independent"):
                rows = read_json(settings["confirmation_samples"])
                if sha256(settings["confirmation_samples"]) != settings["confirmation_sha256"]:
                    raise ValueError("Independent sample file changed after method freezing")
                domain = DATASET + "_independent"
                mark_validation_used(context, rows)
                status_update(stage="independent_token_attribution", completed_samples=0, expected_samples=len(rows))
                independent_store = Baselines(experiment, namespace=domain)
                shared.evaluate_formal(context, domain, rows, independent_store,
                                       context.out / "preflight_gate.json", references=["original_alti"])
                transfer_split_report(context, domain, rows, independent_store,
                                      "independent_" + str(len(rows)), DATASET.upper() +
                                      " independent token-attribution validation - balanced short-text subset")
                update_validation_usage(context, "complete")
            transfer_report()
    finally:
        if not CONFIG.get("transfer_validation"):
            wf.figures(context)


def freeze_transfer_plan(experiment, context):
    """Record exploratory K and independent-set purpose before any test outcomes."""
    from sfc_alti.data_loader import validate_disjoint
    settings = CONFIG["transfer_validation"]
    if sha256(settings["confirmation_samples"]) != settings["confirmation_sha256"]:
        raise ValueError("Frozen independent sample file changed")
    if sha256(settings["confirmation_protocol"]) != settings["confirmation_protocol_sha256"]:
        raise ValueError("Frozen independent protocol changed")
    rows = read_json(settings["confirmation_samples"])
    protocol = read_json(settings["confirmation_protocol"])
    if protocol["samples_sha256"] != settings["confirmation_sha256"]:
        raise ValueError("Confirmation protocol/sample identity mismatch")
    # Preserve the frozen rows' role metadata; purpose changes are recorded in
    # the separate consumption ledger, never by editing source samples.
    validate_disjoint({**experiment.parts, "confirmation": rows})
    counts = {str(label): sum(r["label"] == label for r in rows) for label in (0, 1)}
    if counts != protocol["label_counts"] or counts["0"] != counts["1"] or not counts["0"]:
        raise ValueError("Frozen independent set is not the recorded balanced population")
    if [r["sample_id"] for r in rows] != protocol["sample_ids"]:
        raise ValueError("Independent sample IDs/order differ from the frozen protocol")
    if settings.get("existing_samples") and len(context.test) != settings["existing_samples"]:
        raise ValueError("Existing evaluation partition count differs from the declared configuration")
    if settings.get("independent_samples") and len(rows) != settings["independent_samples"]:
        raise ValueError("Independent evaluation count differs from the declared configuration")
    decision = read_json(settings["selection_decision"])
    gate = read_json(context.out / "stage_a_gate.json")
    plan = {"schema": 1, "run_key": context.key, "dataset": DATASET,
            "checkpoint": CHECKPOINT, "revision": REVISION,
            "sae_source_model": experiment.source_metadata,
            "sae_checkpoint_sha256": experiment.completions[11]["checkpoint_sha256"],
            "layer": 11, "position": 0, "concept_topk": len(context.selected),
            "candidate_pool_size": experiment.cfg["candidate_universe_size"],
            "selected_feature_ids": context.selected, "activation_matched_ids": context.matched,
            "selection_sha256": sha256(context.scope / "causal_selection.json"),
            "original_selected_k": decision["selected_k"], "original_decision_sha256": sha256(settings["selection_decision"]),
            "node_validation_passed": gate["passed"], "original_gate_sha256": sha256(context.out / "stage_a_gate.json"),
            "original_gate_reasons": gate.get("reasons", []), "original_gate_rules": gate["rules"],
            "evaluation_policy": "exploratory", "exploratory_k_is_not_a_passed_or_test_selected_optimum": True,
            "existing_ids": [r["sample_id"] for r in context.test], "existing_count": len(context.test),
            "independent_ids": [r["sample_id"] for r in rows], "independent_count": len(rows),
            "independent_label_counts": counts, "independent_source_sha256": settings["confirmation_sha256"],
            "independent_previous_purpose": "unused node confirmation after calibration K search",
            "independent_new_purpose": "one-time token-attribution validation after fixed K and method",
            "independent_used_for_k_or_weight_fit": False, "numerics": context.numerics,
            "methods": ["original_alti", *METHODS], "protocol": protocol,
            "code": experiment.sources, "no_sae_training": True, "no_new_selection_or_scan": True}
    target = OUT / "transfer_validation_plan.json"
    previous = read_json(target)
    if previous is not None and previous != plan:
        raise ValueError("Frozen transfer validation plan changed; do not adapt to test outcomes")
    write_json(target, plan)
    write_json(OUT / "independent_validation_samples.json", rows)
    write_json(OUT / "existing_sample_ids.json", plan["existing_ids"])
    write_json(OUT / "independent_sample_ids.json", plan["independent_ids"])


def transfer_model_smoke(context):
    """One existing calibration example; no repeated reconstruction-quality run."""
    path = context.out / "model_smoke.json"
    if path.exists():
        if read_json(path).get("run_key") != context.key:
            raise ValueError("Smoke identity changed")
        return
    from sfc_alti.model_loader import encode
    from sfc_alti.sae_hooks import capture
    import torch
    row = context.parts["causal_validation"][0]
    batch = encode(context.tokenizer, row["text"], context.cfg, context.cfg["device"])
    with torch.no_grad():
        output, activation = capture(context.model, batch, 11)
        features = context.sae.encode(activation)
        reconstruction = context.sae.decode(features)
    if activation.shape[-1] != context.model.config.hidden_size or reconstruction.shape != activation.shape:
        raise ValueError("SAE input/output dimensions differ from target BERT")
    if features.shape[-1] != context.sae.dict_size or not torch.isfinite(features).all() or bool((features < 0).any()):
        raise ValueError("Invalid ReLU-L1 feature shape/activation")
    if not torch.isfinite(output).all() or output.shape != (1, 2):
        raise ValueError("Invalid classifier output in smoke test")
    if any(p.requires_grad for p in context.model.parameters()) or any(p.requires_grad for p in context.sae.parameters()):
        raise ValueError("Classifier/SAE parameters must be frozen")
    write_json(path, {"passed": True, "run_key": context.key, "sample_id": row["sample_id"],
                     "activation_shape": list(activation.shape), "feature_shape": list(features.shape),
                     "activation": "ReLU", "sae_architecture": "relu_l1", "model_and_sae_frozen": True,
                     "reconstruction_quality_repeated": False})


def validation_usage_path():
    settings = CONFIG["transfer_validation"]
    return ROOT / "exports/validation_usage" / (settings["confirmation_sha256"] + ".json")


def mark_validation_used(context, rows):
    """Consume before the first validation-model call; same-run resume is allowed."""
    from sfc_alti.io_utils import file_lock
    target = validation_usage_path()
    with file_lock(target.with_suffix(".lock")):
        existing = read_json(target)
        identity = {"owner_output": str(OUT), "run_key": context.key,
                    "frozen_method_sha256": sha256(context.out / "method_frozen.json"),
                    "weight_sha256": sha256(context.out / "frozen_causal_weights.json"),
                    "samples_sha256": CONFIG["transfer_validation"]["confirmation_sha256"],
                    "sample_ids": [r["sample_id"] for r in rows],
                    "purpose": "token_attribution_validation; no longer unused node confirmation"}
        if existing is not None:
            if existing["identity"] != identity:
                raise ValueError("Independent set was already used/reserved by a different frozen method/run")
            return
        write_json(target, {"identity": identity, "state": "in_progress", "consumed_unix": time.time(),
                            "no_parameter_selection_from_this_set": True})
        write_json(OUT / "independent_validation_usage.json", read_json(target))


def update_validation_usage(context, state):
    from sfc_alti.io_utils import file_lock
    target = validation_usage_path()
    with file_lock(target.with_suffix(".lock")):
        value = read_json(target)
        if value["identity"]["run_key"] != context.key or value["identity"]["owner_output"] != str(OUT):
            raise ValueError("Independent set ownership changed")
        value.update(state=state, updated_unix=time.time())
        write_json(target, value)
        write_json(OUT / "independent_validation_usage.json", value)


def transfer_split_report(context, domain, rows, store, split, population):
    """Reconcile saved curves and report true-label strata with paired draws."""
    import numpy as np
    from sfc_alti.io_utils import bootstrap_ci
    summary = read_json(context.out / ("formal_summary_" + domain + ".json"))
    if summary["sample_ids"] != [r["sample_id"] for r in rows]:
        raise ValueError("Completed evaluation does not match the fixed ordered partition")
    with (context.out / ("per_sample_metrics_" + domain + ".csv")).open() as stream:
        metrics = list(csv.DictReader(stream))
    names = ["original_alti", *METHODS]
    records = {method: {r["sample_id"]: r for r in metrics if r["method"] == method} for method in names}
    expected = {r["sample_id"] for r in rows}
    if any(set(own) != expected for own in records.values()):
        raise ValueError("Methods have missing/extra sample IDs")
    folder = OUT / "transfer_validation" / split
    folder.mkdir(parents=True, exist_ok=True)
    tables, contrasts = [], []
    for group, selected in [("overall", rows), ("negative", [r for r in rows if r["label"] == 0]),
                             ("positive", [r for r in rows if r["label"] == 1])]:
        arrays = {m: {k: np.asarray([float(records[m][r["sample_id"]][k]) for r in selected])
                      for k in ("comp", "suff")} for m in names}
        if any(not np.isfinite(v).all() for own in arrays.values() for v in own.values()):
            raise ValueError("Nonfinite Comp/Suff")
        for method in names:
            record = {"split": split, "population": population, "group": group, "method": method,
                      "n": len(selected), "evaluation_policy": "exploratory",
                      "node_validation_passed": summary["node_validation_passed"]}
            for metric in ("comp", "suff"):
                ci = bootstrap_ci(arrays[method][metric], 42, 1000)
                delta = bootstrap_ci(arrays[method][metric] - arrays["original_alti"][metric], 42, 1000)
                record.update({metric: ci["mean"], metric + "_ci_low": ci["ci_low"], metric + "_ci_high": ci["ci_high"],
                               "delta_" + metric + "_vs_alti": delta["mean"]})
            tables.append(record)
        for left, right in [(m, "original_alti") for m in METHODS] + [
                (METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2])]:
            for metric in ("comp", "suff"):
                ci = bootstrap_ci(arrays[left][metric] - arrays[right][metric], 42, 1000)
                valid = ci["ci_low"] is not None
                contrasts.append({"split": split, "group": group, "left": left, "right": right,
                    "metric": metric, **ci, "ci_contains_zero": None if not valid else ci["ci_low"] <= 0 <= ci["ci_high"],
                    "left_significantly_better": None if not valid else ci["ci_low"] > 0 if metric == "comp" else ci["ci_high"] < 0,
                    "better_difference_direction": "positive" if metric == "comp" else "negative"})
    budgets, aligned = [], []
    for row in rows:
        base = store.load(context, domain, row)
        evaluation = read_json(context.out / "formal" / domain / f"sample_{row['original_index']:05d}/official_metrics.json")["evaluation"]
        for method in names:
            values = base["methods"][method] if method == "original_alti" else {
                "metrics": evaluation["metrics"][method], "curves": evaluation["curves"][method]}
            aligned.append({"sample_id": row["sample_id"], "label": row["label"], "target_class": base["target_class"],
                            "method": method, **values["metrics"]})
            for metric in ("comp", "suff"):
                curve = values["curves"][metric]
                score = sum(base["original_probability"] - p for p in curve[1:]) / 6
                if abs(score - float(records[method][row["sample_id"]][metric])) > 1e-12:
                    raise ValueError("Comp/Suff failed per-budget curve reconciliation")
                for budget, probability in zip([0, .01, .05, .1, .2, .5], curve):
                    budgets.append({"sample_id": row["sample_id"], "label": row["label"], "method": method,
                                    "metric": metric, "budget": budget, "envelope_probability": probability,
                                    "original_probability": base["original_probability"],
                                    "probability_drop": base["original_probability"] - probability})
    csv_write(folder / "summary.csv", tables)
    csv_write(folder / "paired_differences_95ci.csv", contrasts)
    csv_write(folder / "per_sample_comp_suff.csv", aligned)
    csv_write(folder / "per_budget_comp_suff.csv", budgets)
    write_json(folder / "summary.json", {"complete": True, "split": split, "population": population,
                "n": len(rows), "sample_ids": summary["sample_ids"], "methods": tables,
                "paired_differences": contrasts, "mean_curves": summary["mean_curves"],
                "independent_not_used_for_tuning": "independent" in split,
                "source_summary": str(context.out / ("formal_summary_" + domain + ".json"))})


def transfer_report():
    """Figures and claims consume completed populations separately."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summaries = [read_json(p) for p in sorted((OUT / "transfer_validation").glob("*/summary.json"))]
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    names = ["original_alti", *METHODS]
    labels = ["Original ALTI", "Causal weighted", "Selected unweighted", "Matched unweighted"]
    colors = ["#536b7a", "#28756d", "#ba762d", "#86729a"]
    text = ["# " + DATASET.upper() + " mixed-SAE transfer validation", "",
            "Frozen classifier and four-source ReLU-L1 SAEs; no retraining, rescanning, or test-driven K choice.",
            "Layer11/CLS, candidate pool " + str(CONFIG["parameters"]["candidate_features"]) +
            ", predeclared exploratory K=" + str(CONFIG["parameters"]["top_k"]) + ".",
            "Original Stage A failure and selected_k=null are retained. This is token-attribution evidence, not a passed high-faithfulness circuit.",
            "Signed class-conditioned secant weights and MASK-embedding Concept IG follow the existing SST2 implementation.",
            "Comp/Suff use the actual upstream perturbation evaluator: five nonzero probability drops / 6.",
            "95% CIs use paired sample bootstrap (seed42, 1000 draws); positive Comp / negative Suff differences favor the left method.", ""]
    for summary in summaries:
        split = summary["split"]
        overall = [r for r in summary["methods"] if r["group"] == "overall"]
        text += ["## " + summary["population"], "", "n=" + str(summary["n"]) + ".", "",
                 "| Method | Comp higher | Suff lower |", "|---|---:|---:|"]
        for method in names:
            r = next(r for r in overall if r["method"] == method)
            text.append(f"| {method} | {r['comp']:.9f} | {r['suff']:.9f} |")
        text += ["", "| Group | Comparison | Metric | Paired delta | 95% CI | Contains zero |",
                 "|---|---|---|---:|---|---|"]
        for r in summary["paired_differences"]:
            if r["n"]:
                text.append(f"| {r['group']} | {r['left']} minus {r['right']} | {r['metric']} | {r['mean']:.9f} | "
                            f"[{r['ci_low']:.9f}, {r['ci_high']:.9f}] | {r['ci_contains_zero']} |")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
        for ax, metric in zip(axes, ("comp", "suff")):
            values = [next(r for r in overall if r["method"] == m) for m in names]
            points = [r[metric] for r in values]
            intervals = [[r[metric] - r[metric + "_ci_low"] for r in values],
                         [r[metric + "_ci_high"] - r[metric] for r in values]]
            ax.bar(range(4), points, yerr=intervals, capsize=4, color=colors)
            ax.set(xticks=range(4), xticklabels=["ALTI", "Weighted", "Unweighted", "Matched"],
                   ylabel=metric.upper(), title=metric.upper() + (" higher better" if metric == "comp" else " lower better"))
            ax.grid(axis="y", alpha=.2)
        fig.suptitle(summary["population"] + " | n=" + str(summary["n"]) + " | sample bootstrap 95% CI", fontsize=11)
        fig.savefig(folder / (split + "_comp_suff.png"), dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
        for ax, metric in zip(axes, ("comp", "suff")):
            for method, label, color, marker in zip(names, labels, colors, "os^D"):
                curves = summary["mean_curves"][method]
                ax.plot([0, .01, .05, .1, .2, .5], [curves["comp"][0] - p for p in curves[metric]],
                        label=label, color=color, marker=marker)
            ax.set(xlabel="Content-token fraction", ylabel="Original-class probability drop", title=metric.upper())
            ax.grid(alpha=.2)
            ax.legend(fontsize=9)
        fig.suptitle(summary["population"] + " | n=" + str(summary["n"]), fontsize=11)
        fig.savefig(folder / (split + "_curves.png"), dpi=180)
        plt.close(fig)
        text += ["", "Group results are in summary.csv; the existing single-class population has no positive-class estimate.", ""]
    text += ["## Interpretation boundaries", "",
             "The 371-row prefix subset and independent balanced 256-row subset are different populations and are never pooled.",
             "A confidence interval containing zero does not establish a difference. All intervals are descriptive with no multiplicity correction.",
             "Reconstruction quality already passed on separate quality-check samples; those samples are not these attribution populations.",
             "Improvement over ALTI, if present, supports the tested shared-SAE attribution configuration; it does not establish equivalence to an IMDB-trained SAE.",
             "The independent set changes purpose from unused node confirmation to consumed token-attribution validation and must not later be called unused."]
    (OUT / "TRANSFER_VALIDATION_REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def reuse_analysis(experiment, scope):
    """Copy only verified derived artifacts; preserve the original failed gate."""
    source = Path(CONFIG["continue_from"])
    identity = read_json(source / "analysis/identity.json")
    selection_path = source / "causal_selection.json"
    reference = experiment.reuse / "sfc" / DATASET / "reference.pt"
    checks = {
        "model": identity["model"] == experiment.metadata["model_fingerprint"],
        "sae_hashes": identity["sae_hashes"] == {str(l): c["checkpoint_sha256"] for l, c in experiment.completions.items()},
        "selection": identity["selection_sha256"] == sha256(selection_path),
        "reference": identity["reference_sha256"] == sha256(reference),
        "development": identity["dev_hashes"] == [r["text_hash"] for r in experiment.parts["concept_development"]],
        "top_k": len(identity["config"]["selected"]) == experiment.cfg["selected_features_per_layer"],
        "numerics": identity["config"]["numerics"] == experiment.profile["numerics"],
        "gate_rules": identity["config"]["stageA_gate"] == experiment.profile["stageA_gate"],
    }
    if not all(checks.values()):
        raise ValueError("Continuation input identity mismatch: " + str(checks))
    selection = read_json(selection_path)
    if (selection["target_model_fingerprint"] != experiment.metadata["model_fingerprint"] or
        selection["validation_sample_ids"] != [r["sample_id"] for r in experiment.parts["causal_validation"]] or
        selection["feature_sets"]["selected"]["11"] != identity["config"]["selected"] or
        len(selection["feature_sets"]["all"]["11"]) != experiment.cfg["candidate_universe_size"]):
        raise ValueError("Continuation feature selection differs from the fixed data/configuration")
    experiment.reference_path = reference
    experiment.evaluation_role = "exploratory" if CONFIG.get("node_gate_policy") == "record_only" else "development"
    files = [(selection_path, scope / "causal_selection.json")]
    files.extend((source / "analysis" / name, scope / "analysis" / name) for name in
                 ("stage_a_gate.json", "stage_a_records.json", "layer11_validation.csv",
                  "layer11_paired_controls.csv", "layer11_fixed_folds.csv"))
    provenance = {}
    for old, target in files:
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(old)
        if target.exists() and sha256(target) != digest:
            raise ValueError("Existing continuation artifact changed: " + str(target))
        if not target.exists():
            shutil.copyfile(old, target)
        provenance[str(old)] = {"destination": str(target), "sha256": digest}
    write_json(scope / "analysis_reuse.json", {"checks": checks, "files": provenance,
                "node_validation_passed": read_json(source / "analysis/stage_a_gate.json")["passed"],
                "node_gate_policy": CONFIG.get("node_gate_policy", "strict")})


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
    for path in sorted((ROOT / "results").glob("**/data_partitions.json")):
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
            "Node gate policy: " + CONFIG.get("node_gate_policy", "strict") + ". Original node gate results are preserved.",
            "Numerical and architecture checks remain required; record_only metrics are exploratory.",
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
            if stage == "report":
                report_and_figures()
                if CONFIG.get("transfer_validation"):
                    transfer_report()
                status_update(state="stage_complete", stage="report")
                return
            experiment = Experiment()
            if stage == "layer_screening":
                from sae_layer_screening import screen_layers
                if not experiment.quality().get("passed"):
                    raise RuntimeError("Target SAE reconstruction-quality gate failed")
                screen_layers(experiment, workflow=sys.modules[__name__])
                return
            quality = (experiment.quality() if stage in ("quality", "all") or
                       CONFIG.get("transfer_validation") and stage in ("analyze", "causal", "preflight")
                       else read_json(OUT / "sae_transfer_gate.json"))
            store = baseline_all(experiment) if stage in ("baseline", "all") else Baselines(experiment)
            if stage in ("analyze", "all", "causal", "preflight"):
                if not quality or not quality.get("passed"):
                    status_update(state="completed_with_failed_gates", stage="sae_transfer_quality",
                                  blocked_reason="Reused SAEs failed target reconstruction-quality gate; formal SAE methods blocked.")
                else:
                    if CONFIG.get("search"):
                        search_and_confirm(experiment, store)
                    else:
                        analyze(experiment, store, phase=stage if stage in ("causal", "preflight") else "all")
                        status_update(state="stage_complete" if stage in ("causal", "preflight") else "complete", stage=stage)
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
                if CONFIG.get("transfer_validation"):
                    transfer_report()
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


# Shared post-SAE dispatch; original entrypoints and defaults remain above.
"""Continuation/IO only; reuse original SFC, causal weights, IG, ALTI and statistics."""
from pathlib import Path
from types import SimpleNamespace
import argparse, copy, hashlib, json, os, subprocess, sys, time, traceback

def _post_read(p, default=None):
    p = Path(p)
    return _bert_paths().loads_result_json(p.read_text()) if p.exists() else default

def _post_digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda : stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def _post_write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(p)

def _post_configure(raw):
    c = copy.deepcopy(raw)
    for k in ('project', 'source_run', 'output', 'profile_path', 'training_notebook'):
        c[k] = str(Path(c[k]).resolve())
    root = Path(c['project'])
    out = Path(c['output'])
    if out.parent not in (root / 'results', root / 'results' / 'bert') or out == Path(c['source_run']):
        raise ValueError('Use a separate results output')
    if c['diagnostic_samples'] != 16 or c['confirmation_samples'] != 256:
        raise ValueError('Require n=16 diagnostic and n=256 confirmation')
    if c.get('stage', 'inspect') not in ('inspect', 'all', 'discover', 'diagnose', 'confirm', 'formal'):
        raise ValueError('Unknown stage')
    c['stage'] = c.get('stage', 'inspect')
    if 'baseline_methods' in c:
        allowed=('original_alti','all_feature_alti','random_feature_alti','activation_matched_alti','sfc_gated_alti','feature_conditioned_alti')
        methods=c['baseline_methods']
        if not methods or len(set(methods))!=len(methods) or 'original_alti' not in methods or any(m not in allowed for m in methods):
            raise ValueError('Require distinct known baseline methods including original_alti')
    c['decision_path'] = str(Path(c.get('decision_path') or out / 'layer_choice.reviewed.json').resolve())
    if c.get('evaluation_from'):
        c['evaluation_from']=str(Path(c['evaluation_from']).resolve())
        c['evaluation_test_path']=str(Path(c['evaluation_test_path']).resolve())
        if Path(c['evaluation_from'])==out or Path(c['evaluation_test_path']).parent!=out:
            raise ValueError('Frozen evaluation requires separate output and local test manifest')
        if c.get('baseline_methods')!=['original_alti'] or c.get('evaluation_length_policy')!='truncate':
            raise ValueError('Frozen evaluation uses original ALTI plus three IG methods and explicit truncation')
        if not 3<=c['evaluation_max_length']<=512 or c['evaluation_prefix']<1:
            raise ValueError('Invalid BERT evaluation length or prefix')
    return c

def _post_update(c, state, stage, **kw):
    _post_write(Path(c['output']) / 'status.json', dict(state=state, stage=stage, pid=os.getpid(), updated_unix=time.time(), **kw))

def _post_conflicting_workers(c):
    hits = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            args = (p / 'cmdline').read_bytes().split(b'\x00')
        except OSError:
            continue
        if any((b'execute_parameterized_notebook.py' in a for a in args)) and b'SFC_IMDB_ONLY_STAGE=layer_diagnosis' in args:
            hits.append(int(p.name))
    return hits

def _post_inspect(c):
    source = Path(c['source_run'])
    rows = []
    for layer in range(12):
        d = source / 'checkpoints' / f'layer_{layer:02d}_attention_output_ln'
        done = _post_read(d / 'complete.json')
        resume = _post_read(d / 'resume_status.json', {})
        rows.append(dict(layer=layer, complete=bool(done), completed_steps=resume.get('completed_steps', 0), quality_passed=done.get('quality', {}).get('quality_gate_passed') if done else None))
    return dict(training=rows, completed_layers=sum((r['complete'] for r in rows)), conflicting_old_dispatchers=_post_conflicting_workers(c), native_ig_supported_layers=[11], chosen_layer=None, deployed_stages=['exact-resume training only', 'SFC + real ablations', 'one global control RNG', '16-example 14-scope diagnostic', 'freeze candidate', '256-example candidate-only confirmation', 'class-conditional weights', 'IG numerical/linearity preflight', 'configured ALTI + three Concept IG', 'official Comp/Suff', 'paired bootstrap, rankings, figures, report'])

def _post_freeze(c):
    out = Path(c['output'])
    out.mkdir(parents=True, exist_ok=True)
    value = {k: v for (k, v) in c.items() if k != 'stage'}
    p = out / 'configuration.json'
    if p.exists() and _post_read(p) != value:
        raise ValueError('Configuration changed; choose a fresh output')
    _post_write(p, value)
    return out

def _post_ensure_training(c):
    inventory = _post_inspect(c)
    if inventory['conflicting_old_dispatchers']:
        _post_update(c, 'handoff_required', 'training', conflicting_pids=inventory['conflicting_old_dispatchers'])
        return False
    if inventory['completed_layers'] < 12:
        if not c.get('resume_training', False):
            _post_update(c, 'waiting_for_training', 'training', inventory=inventory)
            return False
        out = Path(c['output'])
        _post_update(c, 'running', 'training_only_resume')
        with (out / 'training_only.log').open('ab', buffering=0) as log:
            subprocess.run(['/root/miniconda3/bin/python', '-u', c['project'] + '/scripts/execute_parameterized_notebook.py', '--notebook', c['training_notebook'], '--output', str(out / 'training_only.executed.ipynb'), '--cwd', c['project'], '--env', 'SFC_IMDB_ONLY_STAGE=train'], cwd=c['project'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
    inventory = _post_inspect(c)
    if inventory['completed_layers'] != 12:
        raise RuntimeError('Training returned without 12 completed layers')
    if not all((r['quality_passed'] for r in inventory['training'])):
        _post_update(c, 'completed_with_failed_gates', 'sae_quality', inventory=inventory)
        return False
    return True

class _post_Runtime:

    def __init__(self, c):
        self.c = c
        self.source = Path(c['source_run'])
        self.out = Path(c['output'])
        sys.path[:0] = [c['project'], c['project'] + '/scripts']
        from sfc_alti.config import setup_environment
        setup_environment()
        os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
        import torch
        torch.set_num_threads(2)
        from sfc_alti.model_loader import load_model
        from sfc_alti.train_sae import load_sae
        from sfc_alti.data_loader import validate_disjoint
        self.manifest = _post_read(self.source / 'manifest.json')
        self.cfg = self.manifest['config']
        self.parts = _post_read(self.source / 'data_partitions.json')
        validate_disjoint(self.parts)
        self.profile = _post_read(c['profile_path'])['config']
        (self.model, self.tokenizer, self.metadata) = load_model(self.cfg)
        if self.metadata['model_fingerprint'] != self.manifest['model']['model_fingerprint']:
            raise ValueError('Classifier identity differs')
        self.completions = {l: _post_read(self.source / 'checkpoints' / f'layer_{l:02d}_attention_output_ln/complete.json') for l in range(12)}
        if not all((v and v['quality']['quality_gate_passed'] for v in self.completions.values())):
            raise ValueError('All SAE quality gates required')
        self.saes = {l: load_sae(v, self.metadata, self.cfg['device']) for (l, v) in self.completions.items() if not c.get('evaluation_from') or l==11}
        self.diagnostic = self.parts['layer_diagnostic'][:16]
        self.confirmation = self.parts['layer_confirmation']
        if len(self.diagnostic) != 16 or len(self.confirmation) != 256:
            raise ValueError('Development budget differs')
        self.scopes = {f'layer_{l:02d}': [l] for l in range(12)}
        self.scopes.update(layers_00_11=list(range(12)), layers_04_11=list(range(4, 12)))
        files = [Path(__file__), Path(c['profile_path']), self.source / 'manifest.json']
        files += [Path(c['project']) / 'scripts' / n for n in ('sfc_concept_ig_workflow.py', 'official_comp_suff.py', 'official_compare_all.py', 'bert_figure3_validation.py')]
        files += [Path(self.cfg['alti_root']) / n for n in ('aupc.py', 'attributions.py', 'evaluation.ipynb', 'src/contributions.py')]
        files += [Path(self.cfg['sfc_root']) / n for n in ('ablation.py', 'activation_utils.py')]
        files += list((Path(c['project']) / 'sfc_alti').glob('*.py'))
        self.identity = dict(model=self.metadata['model_fingerprint'], config=self.cfg, profile=self.profile, sae_hashes={str(l): v['checkpoint_sha256'] for (l, v) in self.completions.items()}, source_partitions_sha256=_post_digest(self.source / 'data_partitions.json'), sources={str(p): _post_digest(p) for p in files})
        if c.get('evaluation_from'):
            prior=Path(c['evaluation_from'])
            self.identity['evaluation']=dict(prefix=c['evaluation_prefix'],max_length=c['evaluation_max_length'],length_policy=c['evaluation_length_policy'],test_sha256=_post_digest(c['evaluation_test_path']),frozen_source=str(prior),frozen_inputs={name:_post_digest(prior/name) for name in ('identity.json','frozen_layer_decision.json','causal_selection.json','confirmation/frozen_causal_weights.json','confirmation/preflight_gate.json')})
        p = self.out / 'identity.json'
        if p.exists() and _post_read(p) != self.identity:
            raise ValueError('Input/code identity changed; use fresh output')
        _post_write(p, self.identity)

    def discovery(self):
        from sfc_alti.causal_feature_selection import discover_features, validate_candidates, select_feature_sets
        discovery = {'layers': {}}
        table = []
        for layer in range(12):
            folder = self.out / 'sfc' / f'layer_{layer:02d}'
            _post_update(self.c, 'running', 'discovery_and_ablation', layer=layer)
            p = folder / 'candidate_discovery.json'
            if not p.exists():
                _post_write(p, discover_features(self.model, self.tokenizer, {layer: self.saes[layer]}, self.parts['discovery'], self.cfg))
            found = _post_read(p)
            discovery['layers'].update(found['layers'])
            p = folder / 'causal_selection.json'
            if not p.exists():
                _post_write(p, validate_candidates(self.model, self.tokenizer, {layer: self.saes[layer]}, self.parts['causal_validation'], found, self.cfg, cache_dir=folder / 'causal_batches'))
            table.extend(_post_read(p)['feature_effects'])
        sets = select_feature_sets(table, discovery, self.cfg)
        if any((len(sets[m][str(l)]) != 32 for m in ('selected', 'random', 'activation_matched') for l in range(12))):
            raise ValueError('Insufficient candidates; do not reduce K')
        _post_write(self.out / 'candidate_discovery.json', discovery)
        _post_write(self.out / 'causal_selection.json', dict(feature_sets=sets, feature_effects=table, node_effects_sources=[str(self.out / 'sfc' / f'layer_{l:02d}/causal_selection.json') for l in range(12)]))
        self.sets = sets

    def context(self, layers, rows, folder, diagnostic=False):
        import bert_figure3_validation as figure3
        from sfc_alti.model_loader import load_model
        reference = self.out / 'reference.pt'
        if not reference.exists():
            from scripts.sae_state import atomic_torch
            atomic_torch(reference, figure3.make_reference(self.model, self.tokenizer, self.saes, self.parts['validation'], self.cfg, 8))
        config = copy.deepcopy(self.profile)
        config.update(model='bert_' + self.cfg['dataset'], layer=layers[0] if len(layers) == 1 else None, node_gate_policy='strict', selected=self.sets['selected'][str(layers[0])] if len(layers) == 1 else {str(l): self.sets['selected'][str(l)] for l in layers}, matched=self.sets['activation_matched'][str(layers[0])] if len(layers) == 1 else {str(l): self.sets['activation_matched'][str(l)] for l in layers})
        ctx = SimpleNamespace(model=self.model, tokenizer=self.tokenizer, cfg=self.cfg, metadata=self.metadata, parts=self.parts, saes={l: self.saes[l] for l in layers}, validation_layers=layers, validation_batch_size=4, reference_path=reference, dev=rows, test=self.parts['test'], sets=self.sets, out=folder, config=config, diagnostic_only=diagnostic, official=figure3.official_functions(Path(self.cfg['sfc_root'])), evaluation_dataset=self.cfg['dataset'], numerics=copy.deepcopy(self.profile['numerics']), identity={**self.identity, 'selection_sha256': _post_digest(self.out / 'causal_selection.json')})
        folder.mkdir(parents=True, exist_ok=True)

        def native_again():
            (self.model, self.tokenizer, metadata) = load_model(self.cfg)
            if metadata['model_fingerprint'] != self.metadata['model_fingerprint']:
                raise ValueError('Classifier changed')
            (ctx.model, ctx.tokenizer) = (self.model, self.tokenizer)
        ctx.native_again = native_again
        return ctx

    def diagnose(self):
        import sfc_concept_ig_workflow as wf
        import pandas as pd
        tables = []
        for (name, layers) in self.scopes.items():
            _post_update(self.c, 'running', 'descriptive_layer_diagnosis', scope=name)
            ctx = self.context(layers, self.diagnostic, self.out / 'diagnostic' / name, True)
            wf.stage_a(ctx)
            tag = 'layer11' if layers == [11] else f'layer{layers[0]:02d}' if len(layers) == 1 else 'joint'
            table = pd.read_csv(ctx.out / (tag + '_validation.csv'))
            table.insert(0, 'scope', name)
            tables.append(table)
        pd.concat(tables, ignore_index=True).to_csv(self.out / 'layer_diagnostic.csv', index=False)
        _post_write(self.out / 'diagnostic_complete.json', dict(complete=True, samples=16, scientific_gate_evaluated=False, table_sha256=_post_digest(self.out / 'layer_diagnostic.csv'), selection_sha256=_post_digest(self.out / 'causal_selection.json'), confirmation_used=False))
        (self.out / 'BERT_IMDB_LAYER_SELECTION_REPORT.md').write_text('\n'.join(['# BERT-IMDB layer-selection evidence', '', 'Descriptive diagnostic n=16; no candidate selected and no confirmation used at this stage.', '12 single layers and original 0-11/4-11 scopes; all class/control/error-mode rows are in layer_diagnostic.csv.', pd.concat(tables, ignore_index=True).to_csv(index=False), 'Candidate reasons and feature sets must be frozen before independent n=256 confirmation.', 'The small diagnostic has no n=256 eligibility gate.']) + '\n')

    def freeze_candidate(self):
        decision = _post_read(self.c['decision_path'])
        diagnostic = _post_read(self.out / 'diagnostic_complete.json')
        if not decision:
            _post_update(self.c, 'layer_review_required', 'freeze_candidate', diagnostic_table=str(self.out / 'layer_diagnostic.csv'), decision_path=self.c['decision_path'])
            return None
        if not diagnostic or not diagnostic['complete']:
            raise ValueError('Diagnostic evidence required before candidate freeze')
        if decision.get('scope') not in self.scopes:
            raise ValueError('Unknown candidate scope')
        if not decision.get('reason') or not decision.get('reviewed_from_diagnostic', False):
            raise ValueError('Require evidence-based choice; no automatic maximum-F or Layer11 fallback')
        for k in ('table_sha256', 'selection_sha256'):
            if decision.get(k) != diagnostic[k]:
                raise ValueError('Decision does not match diagnostic inputs')
        frozen = {**decision, 'layers': self.scopes[decision['scope']], 'confirmation_ids': [r['sample_id'] for r in self.confirmation], 'test_used_for_selection': False}
        p = self.out / 'frozen_layer_decision.json'
        if p.exists() and _post_read(p) != frozen:
            raise ValueError('Candidate cannot change after confirmation; require untouched data')
        _post_write(p, frozen)
        return frozen

    def confirm(self, decision):
        import sfc_concept_ig_workflow as wf
        ctx = self.context(decision['layers'], self.confirmation, self.out / 'confirmation')
        _post_update(self.c, 'running', 'independent_confirmation', layers=decision['layers'])
        ledger = self.out / 'confirmation_usage.json'
        previous = _post_read(ledger)
        if previous and previous['candidate_sha256'] != _post_digest(self.out / 'frozen_layer_decision.json'):
            raise ValueError('Confirmation already consumed for another candidate')
        if not previous:
            _post_write(ledger, dict(candidate_sha256=_post_digest(self.out / 'frozen_layer_decision.json'), sample_ids=[r['sample_id'] for r in self.confirmation], started_unix=time.time(), policy='no candidate changes or alternative searches on this set'))
        wf.stage_a(ctx)
        with (self.out / 'BERT_IMDB_LAYER_SELECTION_REPORT.md').open('a') as report:
            report.write('\nConfirmed frozen candidate: ' + json.dumps(decision, ensure_ascii=False) + '\n')
            report.write('Confirmation gate: ' + json.dumps(_post_read(ctx.out / 'stage_a_gate.json'), ensure_ascii=False) + '\n')
        return ctx

    def formal(self, ctx, decision):
        import sfc_concept_ig_workflow as wf
        ctx.baseline_methods=tuple(self.c.get('baseline_methods',wf.LEGACY))
        from sfc_alti.concept_integrated_gradients import ConceptIG
        if decision['layers'] != [11]:
            _post_update(self.c, 'blocked_unsupported_ig_target', 'concept_ig', selected_layers=decision['layers'], reason='Original target, causal reader and CLS-isolation gate support Layer11/CLS only; no replacement layer or cross-layer formula')
            return
        # Training-side frozen rows encode their dataset index in sample_id;
        # the original IG preflight uses original_index only for case names.
        # Copy metadata here without changing frozen partitions or row order.
        ctx.dev = [dict(row, original_index=(row['original_index'] if 'original_index' in row
                                           else int(row['sample_id'].rsplit(':', 1)[1])))
                   for row in ctx.dev]
        ctx.selected = self.sets['selected']['11']
        ctx.matched = self.sets['activation_matched']['11']
        ctx.sae = self.saes[11]
        ctx.selection_path = self.out / 'sfc/layer_11/causal_selection.json'
        ctx.engine = lambda : ConceptIG(ctx.model, ctx.tokenizer, ctx.sae, ctx.selected, ctx.matched, _post_read(ctx.out / 'frozen_causal_weights.json'), ctx.numerics)
        from sfc_alti.io_utils import canonical_hash
        ctx.key = canonical_hash(ctx.identity)
        _post_update(self.c, 'running', 'causal_weights_and_ig_preflight')
        wf.stage_weights(ctx)
        wf.stage_preflight(ctx)
        self.baselines(ctx)
        _post_update(self.c, 'running', 'formal_three_concept_ig')
        wf.formal_run(ctx)
        summary = wf.collect_comparison(ctx)
        method_count=len(ctx.baseline_methods)+len(wf.METHODS)
        if not summary or not summary['complete'] or len(summary['methods']) != method_count:
            raise ValueError('Require complete configured-method paired sample alignment')
        wf.figures(ctx, summary)
        import pandas as pd
        table = pd.read_csv(ctx.out / 'comparison.csv')
        protocol_note=(f"Fixed official prefix: {self.c['evaluation_prefix']}; retain every row; truncate only beyond {self.c['evaluation_max_length']} tokens including CLS/SEP; identical inputs for all methods." if self.c.get('evaluation_from') else 'Fixed official prefix: 1000; original length filter; no refill.')
        lines = ['# BERT-' + self.cfg['dataset'].upper() + ' SFC + Concept IG experiment report', '', f'Complete {method_count}-method official evaluation; no test-driven layer/feature/weight tuning.', 'Selected scope: ' + decision['scope'], 'Decision: ' + decision['reason'], 'Effective test N: ' + str(summary['N']), protocol_note, 'Comp higher is better; Suff lower is better. CIs crossing zero do not establish improvement.', '', table.to_csv(index=False), '', 'Evidence: paired_method_contrasts.csv, token_ranking_diagnostics.csv, ig_completeness_and_cost.csv.', 'Node Completeness differs from ALTI Comprehensiveness.', 'A single-layer result is not a complete cross-layer causal circuit.']
        (self.out / 'BERT_IMDB_SFC_CONCEPT_IG_EXPERIMENT_REPORT.md').write_text('\n'.join(lines) + '\n')
        _post_update(self.c, 'complete', 'nine_method_report' if method_count==9 else 'configured_method_report', sample_count=summary['N'], methods=method_count)

    def baselines(self, ctx):
        import sfc_concept_ig_workflow as wf
        from sfc_alti.compute_attributions import compute_sample
        from official_compare_all import compact_write
        legacy = self.out / 'baselines'
        ctx.baseline_dir = legacy
        methods=tuple(getattr(ctx,'baseline_methods',wf.LEGACY))
        original_only=methods==('original_alti',)
        discovery = None if original_only else _post_read(self.out / 'candidate_discovery.json')
        selection = None if original_only else _post_read(self.out / 'causal_selection.json')
        metrics = {'ours' if m == 'original_alti' else m: {k: {'per_sample': []} for k in ('comp', 'suff')} for m in methods}
        curves = {k: {'ours' if m == 'original_alti' else m: [] for m in methods} for k in ('comp', 'suff')}
        included = []
        for (index, row) in enumerate(ctx.test):
            _post_update(self.c, 'running', 'original_alti_baseline' if original_only else 'six_alti_baselines', completed_samples=index, expected_samples=len(ctx.test))
            p = legacy / 'attributions' / f"sample_{row['original_index']:05d}.json"
            if not p.exists():
                record = compute_sample(ctx.model, ctx.tokenizer, row, {} if original_only else self.saes, selection, discovery, dict(ctx.cfg, method='original_alti' if original_only else 'all'), self.metadata)
                compact_write(p, record)
            record = _post_read(p)
            ids = ctx.tokenizer(row['text'])['input_ids']
            if record['input_ids'] != ids or record['sample_id'] != row['sample_id'] or record['model_fingerprint'] != self.metadata['model_fingerprint']:
                raise ValueError('Baseline model/sample mismatch')
            if not set(methods).issubset(record['methods']):
                raise ValueError('Missing configured ALTI scorers')
            q = legacy / 'cases' / f"sample_{row['original_index']:05d}.json"
            result = _post_read(q)
            if result is None:
                result = wf.official_evaluate(ctx, row, {m:record['methods'][m] for m in methods}, legacy / 'official' / f"sample_{row['original_index']:05d}")
                _post_write(q, result)
            for method in methods:
                key = 'ours' if method == 'original_alti' else method
                for kind in ('comp', 'suff'):
                    metrics[key][kind]['per_sample'].append(result['metrics'][method][kind])
                    curves[kind][key].append(result['curves'][method][kind])
            included.append(dict(sample_id=row['sample_id'], dataset_index=row['original_index'], token_count=len(ids)))
        for kind in ('comp', 'suff'):
            _post_write(legacy / 'data/AUPC' / ('bert_' + self.cfg['dataset'] + '_' + kind + '_bins.json'), curves[kind])
        _post_write(legacy / 'per_sample_metrics.json', metrics)
        ctx.old_alignment = dict(included=included)
        _post_write(legacy / 'sample_alignment.json', ctx.old_alignment)

    def evaluate_frozen(self):
        """Reuse passed node/IG gates; evaluate a new explicitly frozen test protocol."""
        import shutil
        import sfc_concept_ig_workflow as wf
        from sfc_alti.model_loader import LengthLimitedTokenizer
        from sfc_alti.io_utils import canonical_hash
        prior=Path(self.c['evaluation_from'])
        original=_post_read(prior/'identity.json')
        for key in ('model','config','profile','sae_hashes','source_partitions_sha256'):
            if original[key]!=self.identity[key]:raise ValueError('Frozen scientific input differs: '+key)
        decision=_post_read(prior/'frozen_layer_decision.json')
        if decision['layers']!=[11]:raise ValueError('Only previously confirmed native Layer11 IG is supported')
        for name in ('stage_a_gate.json','stage_b_gate.json','preflight_gate.json'):
            if not _post_read(prior/'confirmation'/name)['passed']:raise ValueError('Frozen source gate did not pass: '+name)
        data=_post_read(self.c['evaluation_test_path']);rows=data['rows']
        if len(rows)!=self.c['evaluation_prefix'] or [row['original_index'] for row in rows]!=list(range(len(rows))):
            raise ValueError('Require every row of the ordered official prefix')
        if self.c['evaluation_max_length']>self.model.config.max_position_embeddings:
            raise ValueError('Evaluation exceeds native model position capacity')
        self.tokenizer=LengthLimitedTokenizer(self.tokenizer,self.c['evaluation_max_length'])
        for row in rows:
            if self.tokenizer(row['text'])['input_ids']!=row['evaluation_input_ids']:
                raise ValueError('Evaluation token IDs differ: '+row['sample_id'])
        def retain(source,target):
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if _post_digest(source)!=_post_digest(target):raise ValueError('Reused artifact changed: '+str(target))
            else:
                try:os.link(source,target)
                except OSError:shutil.copy2(source,target)
        for name in ('reference.pt','causal_selection.json','frozen_layer_decision.json'):
            retain(prior/name,self.out/name)
        frozen_files={'stage_a_gate.json','stage_a_records.json','stage_b_gate.json','preflight_gate.json',
                      'frozen_causal_weights.json','cls_architecture_checks.json','cls_development_interventions.csv',
                      'cls_feature_effects_and_weights.csv','layer11_validation.csv','layer11_paired_controls.csv','layer11_fixed_folds.csv'}
        for source in (prior/'confirmation').iterdir():
            if source.is_file() and source.name in frozen_files:
                retain(source,self.out/'confirmation'/source.name)
        selection=_post_read(prior/'causal_selection.json');self.sets=selection['feature_sets']
        ctx=self.context([11],self.confirmation,self.out/'confirmation')
        ctx.cfg=copy.deepcopy(self.cfg);ctx.cfg.update(max_length=self.c['evaluation_max_length'],length_policy='truncate')
        ctx.evaluation_max_length=self.c['evaluation_max_length'];ctx.test=rows
        ctx.parts=dict(self.parts,test=rows)
        ctx.selection_path=prior/'sfc/layer_11/causal_selection.json'
        # formal() assigns selection_path again; retain the original source file.
        retain(ctx.selection_path,self.out/'sfc/layer_11/causal_selection.json')
        frozen=_post_read(prior/'confirmation/method_frozen.json')
        frozen=dict(frozen,input_identity=ctx.identity,evaluation_protocol=data['protocol'],source_method_frozen_sha256=_post_digest(prior/'confirmation/method_frozen.json'))
        target=self.out/'confirmation/method_frozen.json'
        if target.exists() and _post_read(target)!=frozen:raise ValueError('Frozen evaluation method changed')
        _post_write(target,frozen)
        reused_baselines=0;reused_ig=0
        for row in rows:
            filename=f"sample_{row['original_index']:05d}.json"
            source=prior/'baselines/attributions'/filename
            if not source.exists():continue
            record=_post_read(source)
            if record['sample_id']!=row['sample_id'] or record['text_hash']!=row['text_hash'] or record['input_ids']!=row['evaluation_input_ids'] or record['model_fingerprint']!=self.metadata['model_fingerprint']:
                continue
            retain(source,self.out/'baselines/attributions'/filename);reused_baselines+=1
            source_case=prior/'baselines/cases'/filename
            if source_case.exists():retain(source_case,self.out/'baselines/cases'/filename)
            # Only identical token inputs and frozen scientific inputs qualify.
            oldcase=prior/'confirmation/formal'/filename[:-5];newcase=self.out/'confirmation/formal'/filename[:-5]
            copied=[]
            for method in wf.METHODS:
                source_attr=oldcase/(method+'.json')
                if not source_attr.exists():continue
                saved=_post_read(source_attr);inp=saved['input']
                if saved['checksum']!=canonical_hash(saved['result']):raise ValueError('Source IG checksum failure')
                if any(inp[k]!=v for k,v in dict(sample_id=row['sample_id'],text_hash=row['text_hash'],input_ids=row['evaluation_input_ids'],target_class=record['target_class'],method=method).items()):continue
                target_attr=newcase/(method+'.json')
                if not target_attr.exists():
                    _post_write(target_attr,dict(saved,input=dict(inp,run_key=canonical_hash(ctx.identity)),reuse_provenance=dict(source=str(source_attr),source_input=inp,unchanged_result_checksum=saved['checksum'])))
                copied.append(method);reused_ig+=1
            source_metrics=oldcase/'official_metrics.json'
            if len(copied)==len(wf.METHODS) and source_metrics.exists():retain(source_metrics,newcase/'official_metrics.json')
        _post_write(self.out/'evaluation_reuse.json',dict(source=str(prior),reused_original_alti=reused_baselines,reused_ig_records=reused_ig,all_reused_token_inputs_verified=True,scientific_inputs_unchanged=True))
        self.formal(ctx,decision)


def _post_run(raw):
    c = _post_configure(raw)
    out = _post_freeze(c)
    if c['stage'] == 'inspect':
        value = _post_inspect(c)
        _post_write(out / 'deployment_inspection.json', value)
        if not (out / 'status.json').exists():
            _post_update(c, 'inspected', 'deployment', completed_layers=value['completed_layers'])
        return value
    import fcntl
    with (out / 'worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not _post_ensure_training(c):
                return _post_inspect(c)
            runtime = _post_Runtime(c)
            if c.get('evaluation_from'):
                runtime.evaluate_frozen()
                return
            runtime.discovery()
            if c['stage'] == 'discover':
                _post_update(c, 'stage_complete', 'discovery')
                return
            runtime.diagnose()
            if c['stage'] == 'diagnose':
                _post_update(c, 'stage_complete', 'diagnostic')
                return
            decision = runtime.freeze_candidate()
            if not decision:
                return
            ctx = runtime.confirm(decision)
            if c['stage'] == 'confirm':
                _post_update(c, 'stage_complete', 'independent_confirmation')
                return
            runtime.formal(ctx, decision)
        except Exception as exc:
            state = 'completed_with_failed_gates' if exc.__class__.__name__ == 'GateFailure' else 'failed'
            _post_update(c, state, 'stopped', error=traceback.format_exc())
            raise

def _post_start(raw):
    c = _post_configure(raw)
    out = _post_freeze(c)
    old = _post_conflicting_workers(c)
    if old:
        return dict(state='handoff_required', old_dispatcher_pids=old, reason='Old loaded Notebook still has superseded Stage C/D; replace controller at a verified full-state checkpoint')
    p = out / 'worker_config.json'
    _post_write(p, c)
    with (out / 'workflow.log').open('ab', buffering=0) as log:
        process = subprocess.Popen(['/root/autodl-tmp/envs/feature-circuits/bin/python', '-u', str(Path(__file__).resolve()), '--post-sae', '--config', str(p)], cwd=c['project'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    _post_write(out / 'launcher.json', dict(pid=process.pid, config=str(p)))
    return dict(state='started', pid=process.pid, output=str(out))

def _post_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    value = _post_run(_post_read(args.config))
    if value is not None:
        print(json.dumps(value, indent=2))

post_sae = SimpleNamespace(read=_post_read, digest=_post_digest, write=_post_write, configure=_post_configure, update=_post_update, conflicting_workers=_post_conflicting_workers, inspect=_post_inspect, freeze=_post_freeze, ensure_training=_post_ensure_training, Runtime=_post_Runtime, run=_post_run, start=_post_start, main=_post_main)

if __name__ == "__main__":
    if "--post-sae" in sys.argv:
        sys.argv.remove("--post-sae")
        _post_main()
    else:
        main()
