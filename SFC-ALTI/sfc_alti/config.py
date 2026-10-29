import copy
import os
from pathlib import Path
import yaml
from .io_utils import ROOT, canonical_hash

DATASETS = {
    "sst2": {"hf_path": "glue", "hf_name": "sst2", "text_key": "sentence",
             "test_split": "validation", "checkpoint": "textattack/bert-base-uncased-SST-2",
             "test_note": "GLUE validation is held out as labeled final evaluation; hidden test labels are unavailable."},
    "imdb": {"hf_path": "imdb", "hf_name": None, "text_key": "text", "test_split": "test",
             "checkpoint": "textattack/bert-base-uncased-imdb"},
    "yelp": {"hf_path": "yelp_polarity", "hf_name": None, "text_key": "text", "test_split": "test",
             "checkpoint": None,
             "checkpoint_note": "Upstream ALTI uses an unpublished author-local BERT-Yelp checkpoint. Supply a path or verified ID."},
}
DEFAULT = {
    "model": "bert", "dataset": "sst2", "checkpoint": None, "revision": "main",
    "class_to_dataset_label": None, "backend": "auto", "device": "auto",
    "seed": 42, "mode": "smoke", "num_samples": 20, "method": "all",
    "sae_type": "relu_l1", "sae_expansion": 2, "sae_layers": [0],
    "sae_hook": "attention_output_ln", "sae_steps": 40, "sae_lr": 1e-4,
    "sae_l1": .1, "sae_batch_size": 64, "buffer_tokens": 512,
    "model_batch_size": 4, "max_length": 32, "length_policy": "skip",
    "warmup_steps": 2, "sparsity_warmup_steps": 4, "resample_steps": 20,
    "validation_interval": 10, "sae_validation_samples": 12,
    "train_samples": 48, "discovery_samples": 8, "causal_samples": 8,
    "candidate_universe_size": None, "selected_features_per_layer": 4,
    "ablation_batch_size": 16, "ablation_reference": "zero", "activation_floor": 1e-8,
    "causal_min_abs_effect": 0.0, "effect_weighting": "absolute",
    "gated_mix": .5, "bootstrap_repetitions": 200,
    "ratios": [.01, .05, .1, .2, .5], "aggregation": "official_legacy_bins",
    "quality_min_ve": .7, "quality_min_agreement": .95, "quality_max_ce_increase": .1,
    "require_sae_quality": False, "allow_large_run": False,
    "general_corpus": None, "general_corpus_path": None, "dataset_files": None,
    "run_training": False, "run_feature_selection": False,
    "run_attribution": True, "run_evaluation": False,
    "alti_root": "/root/autodl-tmp/transformer-contributions",
    "sfc_root": "/root/autodl-tmp/feature-circuits",
    "experiment_id": None,
}

def load_config(source=None, overrides=None):
    config = copy.deepcopy(DEFAULT)
    if isinstance(source, (str, Path)):
        source = yaml.safe_load(Path(source).read_text()) or {}
    source = source or {}
    if source.get("mode", "smoke") in ("pilot", "full"):
        config.update(sae_expansion=64, sae_layers=list(range(12)), max_length=200,
                      sae_steps=10000 if source.get("mode") == "pilot" else 100000,
                      sae_batch_size=1024, buffer_tokens=32768, model_batch_size=8,
                      train_samples=5000, discovery_samples=64, causal_samples=64,
                      sae_validation_samples=128, warmup_steps=500, sparsity_warmup_steps=1000,
                      resample_steps=5000, validation_interval=500, bootstrap_repetitions=1000,
                      selected_features_per_layer=32, candidate_universe_size=256,
                      require_sae_quality=True,
                      general_corpus={"path": "wikitext", "name": "wikitext-2-raw-v1", "split": "train", "limit": 5000})
    config.update(source)
    config.update(overrides or {})
    unknown = set(config) - set(DEFAULT)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    if config["mode"] not in ("smoke", "pilot", "full"):
        raise ValueError("mode must be smoke/pilot/full")
    if config["model"] != "bert" or config["dataset"] not in DATASETS:
        raise ValueError("Implemented architecture: BERT; datasets: sst2/imdb/yelp")
    if config["sae_type"] != "relu_l1" or config["sae_hook"] != "attention_output_ln":
        raise ValueError("Only ReLU/L1 SAE at attention.output.LayerNorm is implemented")
    if config["ablation_reference"] not in ("zero", "mean"):
        raise ValueError("Reference must be zero or discovery-set mean; counterfactual references are not implemented")
    if config["effect_weighting"] != "absolute":
        raise ValueError("Ranking uses absolute causal effects; signed evidence is always saved separately")
    if config["backend"] == "auto":
        config["backend"] = "fixture" if config["mode"] == "smoke" else "hf"
    if config["backend"] not in ("fixture", "hf"):
        raise ValueError("backend must be fixture/hf/auto")
    if config["backend"] == "fixture" and config["mode"] != "smoke":
        raise ValueError("Synthetic fixture data cannot be used as pilot/full results")
    if config["backend"] == "hf" and config["checkpoint"] is None:
        config["checkpoint"] = DATASETS[config["dataset"]]["checkpoint"]
        if config["checkpoint"] is None:
            raise ValueError(DATASETS[config["dataset"]]["checkpoint_note"])
    if config["mode"] != "smoke" and not config["allow_large_run"]:
        raise ValueError("Pilot/full requires explicit allow_large_run=true")
    if config["aggregation"] not in ("official_legacy_bins", "mean_bins"):
        raise ValueError("Unknown aggregation")
    if config["ratios"] != sorted(set(config["ratios"])) or not all(0 < r <= 1 for r in config["ratios"]):
        raise ValueError("ratios must be increasing unique fractions in (0,1]")
    if config["aggregation"] == "official_legacy_bins" and config["ratios"] != DEFAULT["ratios"]:
        raise ValueError("Official legacy bins requires exactly 1%,5%,10%,20%,50%")
    for key in ("num_samples", "sae_expansion", "sae_steps", "sae_batch_size", "buffer_tokens",
                "model_batch_size", "discovery_samples", "causal_samples", "train_samples",
                "bootstrap_repetitions", "validation_interval", "ablation_batch_size", "selected_features_per_layer"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["warmup_steps"] >= config["sae_steps"] or config["sparsity_warmup_steps"] >= config["sae_steps"]:
        raise ValueError("SAE warmup must be shorter than training")
    if not config["sae_layers"] or len(set(config["sae_layers"])) != len(config["sae_layers"]):
        raise ValueError("sae_layers must be unique and nonempty")
    if not 0 <= config["gated_mix"] <= 1:
        raise ValueError("gated_mix must be in [0,1]")
    return config

def setup_environment():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(ROOT / "cache/datasets")
    os.environ["MPLCONFIGDIR"] = str(ROOT / "cache/matplotlib")
    os.environ["TORCH_HOME"] = str(ROOT / "cache/torch")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import sys
    sys.dont_write_bytecode = True
