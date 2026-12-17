"""Shared runner utilities for the 4 DecompX + OP-SAE feasibility scripts.

Reuses existing SFC-ALTI config, model loader, data partitioner, and hash-checked TopK SAE loader.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from sfc_alti.config import load_config  # noqa: E402
from sfc_alti.data_loader import load_data, text_hash  # noqa: E402
from sfc_alti.io_utils import read_json, write_json  # noqa: E402
from sfc_alti.model_loader import eligible_rows, encode, load_model  # noqa: E402
from sfc_alti.sae_hooks import capture  # noqa: E402
from sfc_alti.topk_sae import TopKSAE  # noqa: E402
from sfc_alti.wrapup_experiments import fit_layer_pca_bases  # noqa: E402
from sfc_alti.decompx_feasibility.sae_subspace import (  # noqa: E402
    load_existing_topk_saes,
    verify_sae_hook_alignment,
)


def load_feasibility_yaml(path: Optional[str | Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path is not None else (ROOT / "configs/decompx_feasibility_v1.yaml")
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg["data"]["dataset"] != "sst2":
        raise ValueError("This protocol is defined for SST-2")
    if any(cfg["data"]["splits"][split]["role"] != "validation" for split in ("sanity", "dev")):
        raise ValueError("Both feasibility splits must use the internal validation role")
    return cfg


def resolve_output_dir(fcfg: Dict[str, Any], exp_id: str, split_name: str,
                       run_id: Optional[str] = None, fixture: bool = False) -> Path:
    run_id = run_id or uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run_id must contain only letters, digits, hyphens and underscores")
    base = ROOT / fcfg["output_root"]
    out_dir = (base / ("fixture" if fixture else "research") / exp_id / split_name / run_id).resolve()
    if not base.resolve().is_relative_to(ROOT / "results") or not out_dir.is_relative_to(base.resolve()):
        raise ValueError("Output must stay under the configured project results directory")
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def load_model_and_data(
    fcfg: Dict[str, Any],
    split: str = "sanity",
    device: str = "auto",
    backend_override: Optional[str] = None,
    fit_pca: bool = False,
) -> Tuple[Any, Any, Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load frozen BERT + tokenizer + eligible SST-2 validation rows (sanity-10 or dev-128)."""
    if split not in ("sanity", "dev"):
        raise ValueError(f"Feasibility experiments only allow split in ('sanity', 'dev'), got {split!r}")
    data_cfg = fcfg["data"]
    splits = data_cfg["splits"]
    if any(splits[name]["role"] != "validation" for name in ("sanity", "dev")):
        raise ValueError("Feasibility evaluation requires internal validation rows")
    fixture = backend_override == "fixture"
    manifest = None
    overrides: Dict[str, Any] = {
        "device": device,
        "max_length": int(fcfg["data"]["max_length"]),
        "length_policy": str(fcfg["data"]["length_policy"]),
        "seed": int(fcfg["data"]["seed"]),
    }
    if fixture:
        if device not in ("auto", "cpu"):
            raise ValueError("Synthetic fixtures run on CPU")
        oversample = sum(int(splits[name]["num_rows"]) for name in ("sanity", "dev"))
        base_cfg = load_config(overrides={
            **overrides, "device": "cpu", "backend": "fixture",
            "num_samples": oversample,
            "train_samples": int(data_cfg["pca_train_rows"]) if fit_pca else 8,
        })
    else:
        base = ROOT / fcfg["model"]["sae_run_base"]
        manifest = read_json(base / "manifest.json")
        base_cfg = load_config(manifest["config"], overrides={
            **overrides, "revision": manifest["model"]["resolved_revision"],
        })
        if base_cfg["dataset"] != "sst2" or base_cfg["backend"] != "hf":
            raise ValueError("Expected the frozen SST-2 Hugging Face manifest")
    model, tokenizer, metadata = load_model(base_cfg)
    if fixture:
        partitions, _ = load_data(base_cfg)
    else:
        if metadata["model_fingerprint"] != manifest["model"]["model_fingerprint"]:
            raise ValueError("Model/tokenizer fingerprint differs from the frozen manifest")
        partitions = read_json(base / "data_partitions.json")
    eligible, _ = eligible_rows(partitions["validation"], tokenizer, base_cfg)
    n_sanity, n_dev = (int(splits[name]["num_rows"]) for name in ("sanity", "dev"))
    if n_sanity <= 0 or n_dev <= 0 or len(eligible) < n_sanity + n_dev:
        raise ValueError(f"Need {n_sanity + n_dev} eligible validation rows, found {len(eligible)}")
    sanity, dev = eligible[:n_sanity], eligible[n_sanity:n_sanity + n_dev]
    training = []
    if fit_pca:
        train_eligible, _ = eligible_rows(partitions["train"], tokenizer, base_cfg)
        n_train = int(data_cfg["pca_train_rows"])
        if n_train <= 0 or len(train_eligible) < n_train:
            raise ValueError(f"Insufficient PCA training rows: {len(train_eligible)} < {n_train}")
        training = train_eligible[:n_train]
    all_rows = [*sanity, *dev, *training]
    for expected_role, role_rows in (("validation", sanity + dev), ("train", training)):
        if any(row["role"] != expected_role for row in role_rows):
            raise ValueError(f"Invalid role in {expected_role} data")
    if len({r["sample_id"] for r in all_rows}) != len(all_rows) or len({
        text_hash(r["text"]) for r in all_rows
    }) != len(all_rows):
        raise ValueError("Feasibility splits overlap in sample ID or normalized text")
    return model, tokenizer, metadata, base_cfg, (sanity if split == "sanity" else dev), training


def load_saes_for_set(
    fcfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    metadata: Dict[str, Any],
    device: str | torch.device,
    sae_set: Optional[str] = None,
    layers: Optional[Sequence[int]] = None,
):
    """Load existing hash-verified TopK SAE checkpoints without retraining."""
    sae_set_name = sae_set or fcfg["model"]["default_sae_set"]
    if sae_set_name not in fcfg["model"]["sae_sets"].values():
        raise ValueError(f"Unknown SAE set {sae_set_name!r}")
    k = int(sae_set_name.split("_")[1][1:])
    if metadata["fixture"]:
        d = metadata["hidden_size"]
        target_layers = range(metadata["layers"]) if layers is None else layers
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(530)
            return {l: TopKSAE(d, 4 * d, 8).to(device).eval().requires_grad_(False) for l in target_layers}
    run_base = ROOT / fcfg["model"]["sae_run_base"]
    return load_existing_topk_saes(
        run_base=run_base,
        cfg=base_cfg,
        model_metadata=metadata,
        device=device,
        sae_set=sae_set_name,
        layers=layers,
        expected_k=k,
        expected_dict_size=int(fcfg["model"]["dict_size"]),
    )


def resolve_rank(requested, saes):
    k = next(iter(saes.values())).k_int
    if requested is not None and requested != k:
        raise ValueError(f"Requested rank {requested} differs from checkpoint TopK {k}")
    return k


def fit_training_pca(model, tokenizer, cfg, rows, layers, rank):
    device = next(model.parameters()).device
    activations = {layer: [] for layer in layers}
    for row in rows:
        batch = encode_row(tokenizer, row, cfg, device)
        for layer in layers:
            _, hidden = capture(model, batch, layer)
            activations[layer].append(hidden[0].cpu())
    bases, stats = fit_layer_pca_bases(activations, rank=rank)
    if any(basis.shape[-1] != rank for basis in bases.values()):
        raise ValueError("PCA training activations do not support the requested rank")
    return bases, stats


def dataset_provenance(metadata, rows, training=()):
    def ids(items):
        return [{"sample_id": r["sample_id"], "role": r["role"],
                 "text_sha256": text_hash(r["text"])} for r in items]

    return {"fixture": metadata["fixture"], "model_fingerprint": metadata["model_fingerprint"],
            "evaluation_rows": ids(rows), "pca_training_rows": ids(training)}


def save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            flat = {
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                for k, v in r.items()
            }
            writer.writerow(flat)


def write_stage_outputs(out_dir: Path, summary: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    save_csv(out_dir / "metrics.csv", rows)
    write_json(out_dir / "summary.json", {**summary, "run_id": out_dir.name})


def encode_row(tokenizer, row: Dict[str, Any], base_cfg: Dict[str, Any], device: str | torch.device):
    return encode(tokenizer, row["text"], base_cfg, device, training=False)


def verify_and_record_hooks(model, fcfg: Dict[str, Any]) -> Dict[str, Any]:
    return verify_sae_hook_alignment(model, sae_hook_name=fcfg["model"]["sae_hook"])
