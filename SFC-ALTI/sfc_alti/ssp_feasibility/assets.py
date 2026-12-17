"""Asset resolution, hash verification, dual-reference construction, and stratified sampling.

Reuses SFC-ALTI model_loader, data_loader, topk_sae, and result_paths without altering
any existing checkpoints, SAEs, or manifests. Never folds or mutates TopKSAE weights in-place
so that `input_scale` and `b_dec` are preserved in their exact checkpoint form and verified
directly against the mathematical decoding specification.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from ..config import load_config
from ..data_loader import load_data, text_hash
from ..decompx_feasibility.sae_subspace import verify_sae_hook_alignment
from ..io_utils import ROOT, canonical_hash, read_json, seed_all
from ..model_loader import eligible_rows, encode, load_model
from ..result_paths import result_path
from ..topk_sae import TopKSAE, completion_path, load_any_sae, sae_set_root

SSP_SCHEMA_VERSION = "2.0"
REQUIRED_ENV_BINDING_KEYS = (
    "backend",
    "device_type",
    "gpu_name",
    "gpu_compute_capability",
    "gpu_total_memory_bytes",
    "gpu_multi_processor_count",
    "gpu_uuid",
    "gpu_uuid_verified",
    "torch_version",
    "cuda_runtime_version",
    "cudnn_version",
    "compute_dtype",
    "deterministic_algorithms_enabled",
    "deterministic_algorithms_warn_only",
    "cudnn_deterministic",
    "cudnn_benchmark",
    "cuda_matmul_allow_tf32",
    "cudnn_allow_tf32",
    "cublas_workspace_config",
)


@dataclass
class LoadedSSPAssets:
    """Verified frozen BERT classifier, tokenizer, SAEs, and validation rows."""

    fcfg: Dict[str, Any]
    base_cfg: Dict[str, Any]
    model: Any
    tokenizer: Any
    model_metadata: Dict[str, Any]
    saes: Dict[int, TopKSAE]
    sae_set_name: str
    sae_checkpoint_hashes: Dict[int, str]
    sae_input_scales: Dict[int, float]
    hook_verification: Dict[str, Any]
    sanity_rows: List[Dict[str, Any]]
    dev_rows: List[Dict[str, Any]]
    device: torch.device


def load_ssp_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load and validate `configs/ssp_feasibility_v1.yaml`."""
    cfg_path = Path(path) if path is not None else (ROOT / "configs" / "ssp_feasibility_v1.yaml")
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"SSP feasibility config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("experiment_family") != "ssp_feasibility_v1":
        raise ValueError(f"Unexpected experiment_family in {cfg_path}: {cfg.get('experiment_family')!r}")
    if cfg["data"]["dataset"] != "sst2":
        raise ValueError("SSP v1 feasibility protocol is defined strictly for SST-2")
    for sp in ("sanity", "dev"):
        if cfg["data"]["splits"][sp]["role"] != "validation":
            raise ValueError(f"Split {sp!r} must use internal validation role during feasibility stage")
    return cfg


def configure_strict_determinism(
    seed: int = 42,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """Explicitly enable strict deterministic algorithms, cuDNN determinism, and disable TF32."""
    dev_str = str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    if dev_str.startswith("cuda"):
        ws_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if ws_cfg not in (":4096:8", ":16:8"):
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=False)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False

    det_enabled = bool(torch.are_deterministic_algorithms_enabled())
    warn_only = bool(
        torch.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    if not det_enabled or warn_only:
        raise RuntimeError(
            f"Strict determinism verification failed: enabled={det_enabled}, warn_only={warn_only}"
        )
    return {
        "seed": int(seed),
        "deterministic_algorithms_enabled": det_enabled,
        "deterministic_algorithms_warn_only": warn_only,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def _query_gpu_uuid(device_index: int, props: Any) -> Optional[str]:
    """Best-effort physical GPU UUID lookup; returns None if unavailable (never fabricated)."""
    uuid_attr = getattr(props, "uuid", None)
    if uuid_attr is not None:
        s = str(uuid_attr).strip()
        if s:
            return s
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if 0 <= int(device_index) < len(lines):
                return lines[int(device_index)]
    except Exception:
        pass
    return None


def _git_audit_info() -> Dict[str, Optional[str]]:
    info: Dict[str, Optional[str]] = {"git_commit": None, "git_dirty": None}
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            info["git_commit"] = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            info["git_dirty"] = "true" if st.stdout.strip() else "false"
    except Exception:
        pass
    return info


def collect_execution_environment(
    device: torch.device,
    backend: str = "hf",
    compute_dtype: str = "float32",
) -> Dict[str, Any]:
    """Build stable execution-environment binding fields separated from transient audit metadata.

    Binding fields identify hardware/software/precision/determinism properties that affect GPU
    timing or numerical reproducibility. Dynamic fields (timestamp, pid, free memory) live only
    under `audit` so valid same-machine resumes are never broken.
    """
    dev_type = str(device.type)
    device_index: Optional[int] = None
    gpu_name: Optional[str] = None
    gpu_cc: Optional[str] = None
    gpu_mem: Optional[int] = None
    gpu_mp: Optional[int] = None
    gpu_uuid: Optional[str] = None

    if dev_type == "cuda" and torch.cuda.is_available():
        device_index = int(device.index if device.index is not None else torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device_index)
        gpu_name = str(props.name)
        gpu_cc = f"{props.major}.{props.minor}"
        gpu_mem = int(props.total_memory)
        gpu_mp = int(props.multi_processor_count)
        gpu_uuid = _query_gpu_uuid(device_index, props)

    warn_only = bool(
        torch.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    cudnn_avail = bool(hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available())
    binding: Dict[str, Any] = {
        "backend": str(backend),
        "device_type": dev_type,
        "gpu_name": gpu_name,
        "gpu_compute_capability": gpu_cc,
        "gpu_total_memory_bytes": gpu_mem,
        "gpu_multi_processor_count": gpu_mp,
        "gpu_uuid": gpu_uuid,
        "gpu_uuid_verified": bool(gpu_uuid is not None),
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "cudnn_version": str(torch.backends.cudnn.version()) if cudnn_avail else None,
        "compute_dtype": str(compute_dtype),
        "deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
        "deterministic_algorithms_warn_only": warn_only,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic) if hasattr(torch.backends, "cudnn") else None,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if hasattr(torch.backends, "cudnn") else None,
        "cuda_matmul_allow_tf32": (
            bool(torch.backends.cuda.matmul.allow_tf32)
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
            else None
        ),
        "cudnn_allow_tf32": (
            bool(torch.backends.cudnn.allow_tf32)
            if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32")
            else None
        ),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    audit: Dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "device_str": str(device),
        "device_index": device_index,
        "cuda_available": bool(torch.cuda.is_available()),
        "pid": int(os.getpid()),
        "gpu_uuid_policy": (
            "physical_uuid_verified"
            if gpu_uuid is not None
            else ("not_applicable_cpu" if dev_type != "cuda" else "uuid_unavailable_model_and_spec_bound_only")
        ),
        **_git_audit_info(),
    }
    return {
        "binding": binding,
        "audit": audit,
        "environment_fingerprint_sha256": canonical_hash(binding),
    }


def compare_execution_environments(
    expected_env: Optional[Dict[str, Any]],
    current_env: Optional[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Compare two execution environments strictly on all required binding fields."""
    reasons: List[str] = []
    if not isinstance(expected_env, dict) or not isinstance(current_env, dict):
        return False, ["missing execution environment dictionary"]

    exp_b = expected_env.get("binding")
    cur_b = current_env.get("binding")
    if not isinstance(exp_b, dict) or not isinstance(cur_b, dict):
        return False, ["missing binding environment fields"]

    for key in REQUIRED_ENV_BINDING_KEYS:
        if key not in exp_b or key not in cur_b:
            reasons.append(f"missing required binding field {key!r}")
            continue
        if exp_b[key] != cur_b[key]:
            reasons.append(f"{key}: expected={exp_b[key]!r} vs current={cur_b[key]!r}")

    exp_fp = expected_env.get("environment_fingerprint_sha256")
    cur_fp = current_env.get("environment_fingerprint_sha256")
    if not exp_fp or not cur_fp:
        reasons.append("missing environment_fingerprint_sha256")
    elif exp_fp != cur_fp and not reasons:
        reasons.append(f"environment_fingerprint_sha256 mismatch: {exp_fp} != {cur_fp}")

    return len(reasons) == 0, reasons


def asset_resource_fingerprint(fcfg: Dict[str, Any], sae_set: str, backend: str) -> str:
    """Hash fields that determine whether loaded model/tokenizer/SAE/data assets must be reloaded."""
    payload = {
        "experiment_family": fcfg["experiment_family"],
        "schema_version": str(fcfg.get("schema_version", SSP_SCHEMA_VERSION)),
        "model": fcfg["model"],
        "reference": fcfg["reference"],
        "data": fcfg["data"],
        "slices": fcfg["slices"],
        "sae_set": sae_set,
        "backend": backend,
    }
    return canonical_hash(payload)


def config_core_fingerprint(fcfg: Dict[str, Any], sae_set: str, backend: str) -> str:
    """Hash core mathematical, asset & S0 tolerance fields that bind an S0 gate to an S1 run."""
    payload = {
        "experiment_family": fcfg["experiment_family"],
        "schema_version": str(fcfg.get("schema_version", SSP_SCHEMA_VERSION)),
        "model": fcfg["model"],
        "reference": fcfg["reference"],
        "data": fcfg["data"],
        "slices": fcfg["slices"],
        "methods": fcfg["methods"],
        "s0_tolerances": fcfg["s0_tolerances"],
        "sae_set": sae_set,
        "backend": backend,
    }
    return canonical_hash(payload)


def config_resolved_fingerprint(fcfg: Dict[str, Any], sae_set: str, backend: str) -> str:
    """Hash the COMPLETE resolved configuration (including runtime, shapley, interventions, decision)."""
    payload = {
        "fcfg": fcfg,
        "sae_set": sae_set,
        "backend": backend,
    }
    return canonical_hash(payload)


def resolve_effective_execution_params(
    fcfg: Dict[str, Any],
    *,
    num_permutations: Optional[int] = None,
    seed: Optional[int] = None,
    batch_size: Optional[int] = None,
    per_sample_timeout_sec: Optional[float] = None,
    antithetic: Optional[bool] = None,
    top_m: Optional[int] = None,
    intervention_seed: Optional[int] = None,
    max_subsets_per_sample: Optional[int] = None,
    max_singletons: Optional[int] = None,
    joint_target_ratios: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Single source of truth for effective trial & S1 execution parameters.

    Separates `shapley_seed`, `data_seed`, and `intervention_seed` explicitly and only applies
    overrides when the caller supplies a non-None value.
    """
    sh_cfg = fcfg["shapley"]
    rt_cfg = fcfg["runtime"]
    m_cfg = fcfg["methods"]
    int_cfg = fcfg["interventions"]

    eff_ratios = (
        [float(x) for x in joint_target_ratios]
        if joint_target_ratios is not None
        else [float(x) for x in int_cfg["joint_target_ratios"]]
    )
    return {
        "num_permutations": int(num_permutations) if num_permutations is not None else int(sh_cfg["default_permutations"]),
        "shapley_seed": int(seed) if seed is not None else int(sh_cfg["seed"]),
        "data_seed": int(fcfg["data"]["seed"]),
        "antithetic": bool(antithetic) if antithetic is not None else bool(sh_cfg.get("antithetic", False)),
        "batch_size": int(batch_size) if batch_size is not None else int(rt_cfg["default_batch_size"]),
        "oom_fallback_batch_sizes": [int(x) for x in rt_cfg["oom_fallback_batch_sizes"]],
        "per_sample_timeout_sec": (
            float(per_sample_timeout_sec)
            if per_sample_timeout_sec is not None
            else float(rt_cfg["per_method_sample_timeout_sec"])
        ),
        "first_perm_hard_abort_multiplier": float(rt_cfg.get("first_perm_hard_abort_multiplier", 3.0)),
        "s1_total_budget_gpu_hours": float(rt_cfg["s1_total_budget_gpu_hours"]),
        "warmup_batches": int(rt_cfg["warmup_batches"]),
        "top_m": int(top_m) if top_m is not None else int(m_cfg["top_m_default"]),
        "ranking_rule": str(m_cfg["ranking_rule"]),
        "tie_break": str(m_cfg["tie_break"]),
        "compute_dtype": str(fcfg["model"].get("dtype", "float32")),
        "telescoping_atol_fp32": float(sh_cfg["telescoping_atol_fp32"]),
        "interventions": {
            "seed": int(intervention_seed) if intervention_seed is not None else int(int_cfg["seed"]),
            "max_subsets_per_sample": (
                int(max_subsets_per_sample)
                if max_subsets_per_sample is not None
                else int(int_cfg["max_subsets_per_sample"])
            ),
            "max_singletons": (
                int(max_singletons) if max_singletons is not None else int(int_cfg["max_singletons"])
            ),
            "joint_target_ratios": eff_ratios,
        },
    }


def ssp_code_fingerprint() -> str:
    """Content SHA-256 over `sfc_alti/*.py`, `sfc_alti/ssp_feasibility/*.py`, and `scripts/run_ssp_feasibility.py`."""
    files = (
        sorted((ROOT / "sfc_alti").glob("*.py"))
        + sorted((ROOT / "sfc_alti" / "ssp_feasibility").glob("*.py"))
        + [ROOT / "scripts" / "run_ssp_feasibility.py"]
    )
    mapping = {
        str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if p.is_file()
    }
    return canonical_hash(mapping)


def ssp_test_fingerprint() -> str:
    """Content SHA-256 over `tests/test_ssp_feasibility.py` for preflight binding."""
    test_path = ROOT / "tests" / "test_ssp_feasibility.py"
    if not test_path.is_file():
        raise FileNotFoundError(f"SSP unit test file not found: {test_path}")
    return hashlib.sha256(test_path.read_bytes()).hexdigest()


def sample_manifest_fingerprint(
    sanity_rows: Sequence[Dict[str, Any]],
    s1_rows: Sequence[Dict[str, Any]],
    dev_pool_rows: Sequence[Dict[str, Any]],
) -> str:
    """Hash `(sample_id, role, label, text_sha256)` so altering text under the same ID invalidates S0/resume."""
    def _pack(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "sample_id": r["sample_id"],
                "role": r["role"],
                "label": r["label"],
                "text_sha256": r.get("text_sha256") or text_hash(r["text"]),
            }
            for r in rows
        ]

    return canonical_hash(
        {
            "sanity": _pack(sanity_rows),
            "s1_timing": _pack(s1_rows),
            "dev_pool": _pack(dev_pool_rows),
        }
    )


def verify_ssp_assets(
    fcfg: Dict[str, Any],
    sae_set: Optional[str] = None,
    layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Check presence of required manifest, partition, and SAE checkpoint files without loading GPU weights.

    Lists all missing paths explicitly and never falls back to synthetic or alternative checkpoints.
    """
    sae_set_name = sae_set or fcfg["model"]["default_sae_set"]
    if sae_set_name not in fcfg["model"]["sae_sets"].values():
        raise ValueError(f"Unknown SAE set {sae_set_name!r}; allowed: {list(fcfg['model']['sae_sets'].values())}")

    run_base = ROOT / fcfg["model"]["sae_run_base"]
    manifest_path = run_base / "manifest.json"
    partitions_path = run_base / "data_partitions.json"
    sae_root = sae_set_root(run_base, sae_set_name)

    missing: List[str] = []
    for p in (manifest_path, partitions_path, sae_root):
        if not p.exists():
            missing.append(str(p))

    num_layers = int(fcfg["model"].get("expected_num_layers", 12))
    target_layers = list(range(num_layers)) if layers is None else [int(l) for l in layers]
    sae_hook = str(fcfg["model"]["sae_hook"])
    layer_files: Dict[int, Dict[str, Any]] = {}

    for l in target_layers:
        cpath = completion_path(run_base, {"sae_hook": sae_hook}, l, sae_set=sae_set_name)
        if not cpath.is_file():
            missing.append(str(cpath))
            layer_files[l] = {"completion_path": str(cpath), "exists": False}
            continue
        comp = read_json(cpath)
        ckpt_rel = comp.get("best_checkpoint")
        ckpt_path = result_path(ROOT / ckpt_rel) if ckpt_rel else None
        ckpt_exists = bool(ckpt_path is not None and ckpt_path.is_file())
        if not ckpt_exists:
            missing.append(str(ckpt_path or f"<missing best_checkpoint in {cpath}>"))
        layer_files[l] = {
            "completion_path": str(cpath),
            "checkpoint_path": str(ckpt_path) if ckpt_path else None,
            "exists": ckpt_exists,
            "arch": comp.get("arch"),
            "k": comp.get("k"),
            "dict_size": comp.get("dict_size"),
            "checkpoint_sha256": comp.get("checkpoint_sha256"),
        }

    return {
        "ok": len(missing) == 0,
        "sae_set": sae_set_name,
        "run_base": str(run_base),
        "manifest_path": str(manifest_path),
        "partitions_path": str(partitions_path),
        "sae_root": str(sae_root),
        "target_layers": target_layers,
        "layer_files": layer_files,
        "missing_paths": missing,
    }


def _load_unfolded_topk_saes(
    run_base: Path,
    base_cfg: Dict[str, Any],
    model_metadata: Dict[str, Any],
    device: torch.device,
    sae_set_name: str,
    target_layers: Sequence[int],
    expected_k: int,
    expected_dict_size: int,
) -> Tuple[Dict[int, TopKSAE], Dict[int, str], Dict[int, float]]:
    """Load hash-verified TopK SAEs keeping `input_scale` and `b_dec` unfolded as stored."""
    root = sae_set_root(run_base, sae_set_name)
    if not root.exists():
        raise FileNotFoundError(f"SAE set directory not found: {root}")

    saes: Dict[int, TopKSAE] = {}
    hashes: Dict[int, str] = {}
    scales: Dict[int, float] = {}
    for l in target_layers:
        cpath = completion_path(run_base, base_cfg, int(l), sae_set=sae_set_name)
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing TopK SAE completion metadata for layer {l}: {cpath}")
        comp = read_json(cpath)
        if (
            comp.get("arch") != "topk"
            or int(comp.get("layer", -1)) != int(l)
            or comp.get("hook") != "attention.output.LayerNorm"
            or int(comp.get("activation_dim", -1)) != int(model_metadata["hidden_size"])
        ):
            raise ValueError(f"Unexpected SAE metadata in {cpath}: {comp}")
        sae = load_any_sae(comp, model_metadata, device)
        if int(sae.k_int) != int(expected_k) or int(sae.dict_size) != int(expected_dict_size):
            raise ValueError(
                f"SAE layer {l} k/dict_size ({sae.k_int}, {sae.dict_size}) != expected "
                f"({expected_k}, {expected_dict_size})"
            )
        scale_val = float(sae.input_scale.detach().cpu().item())
        if not np.isfinite(scale_val) or scale_val <= 0.0:
            raise ValueError(f"Invalid SAE input_scale={scale_val} at layer {l}")
        saes[int(l)] = sae.eval().requires_grad_(False)
        hashes[int(l)] = str(comp["checkpoint_sha256"])
        scales[int(l)] = scale_val
    return saes, hashes, scales


def load_ssp_assets(
    fcfg: Dict[str, Any],
    device: str = "auto",
    sae_set: Optional[str] = None,
    layers: Optional[Sequence[int]] = None,
    backend_override: Optional[str] = None,
) -> LoadedSSPAssets:
    """Load frozen BERT-SST2, tokenizer, TopK SAEs, and disjoint sanity-10 / dev-128 rows.

    Note: `backend_override='fixture'` is strictly permitted ONLY for automated unit tests,
    never as a silent fallback when real HuggingFace/SAE assets are missing.
    """
    sae_set_name = sae_set or fcfg["model"]["default_sae_set"]
    if sae_set_name not in fcfg["model"]["sae_sets"].values():
        raise ValueError(f"Unknown SAE set {sae_set_name!r}")
    expected_k = int(sae_set_name.split("_")[1][1:])
    fixture = backend_override == "fixture"

    data_cfg = fcfg["data"]
    splits_cfg = data_cfg["splits"]
    overrides: Dict[str, Any] = {
        "device": device,
        "max_length": int(data_cfg["max_length"]),
        "length_policy": str(data_cfg["length_policy"]),
        "seed": int(data_cfg["seed"]),
    }

    if fixture:
        if device not in ("auto", "cpu"):
            raise ValueError("Synthetic fixture backend runs only on CPU")
        total_rows = int(splits_cfg["sanity"]["num_rows"]) + int(splits_cfg["dev"]["num_rows"])
        base_cfg = load_config(
            overrides={
                **overrides,
                "device": "cpu",
                "backend": "fixture",
                "num_samples": total_rows,
                "train_samples": 16,
            }
        )
        model, tokenizer, metadata = load_model(base_cfg)
        partitions, _ = load_data(base_cfg)
    else:
        asset_check = verify_ssp_assets(fcfg, sae_set=sae_set_name, layers=layers)
        if not asset_check["ok"]:
            missing_fmt = "\n  - ".join(asset_check["missing_paths"])
            raise FileNotFoundError(
                f"Required BERT/SAE assets are missing (no silent fallback permitted):\n  - {missing_fmt}"
            )
        run_base = ROOT / fcfg["model"]["sae_run_base"]
        manifest = read_json(run_base / "manifest.json")
        base_cfg = load_config(
            manifest["config"],
            overrides={**overrides, "revision": manifest["model"]["resolved_revision"]},
        )
        if base_cfg["dataset"] != "sst2" or base_cfg["backend"] != "hf":
            raise ValueError("Expected frozen SST-2 HuggingFace manifest")
        model, tokenizer, metadata = load_model(base_cfg)
        if metadata["model_fingerprint"] != manifest["model"]["model_fingerprint"]:
            raise ValueError(
                "Loaded BERT/tokenizer fingerprint does not match frozen manifest: "
                f"{metadata['model_fingerprint']} != {manifest['model']['model_fingerprint']}"
            )
        expected_L = int(fcfg["model"]["expected_num_layers"])
        expected_d = int(fcfg["model"]["expected_hidden_size"])
        if int(metadata["layers"]) != expected_L or int(metadata["hidden_size"]) != expected_d:
            raise ValueError(
                f"Expected BERT ({expected_L} layers, d={expected_d}), got "
                f"({metadata['layers']} layers, d={metadata['hidden_size']})"
            )
        partitions = read_json(run_base / "data_partitions.json")

    if tokenizer.mask_token_id is None or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("Tokenizer must define cls_token_id, sep_token_id, and mask_token_id")

    model = model.eval().requires_grad_(False)
    if str(fcfg["model"].get("dtype", "float32")) == "float32":
        model = model.float()
    resolved_device = next(model.parameters()).device

    hook_info = verify_sae_hook_alignment(model, sae_hook_name=str(fcfg["model"]["sae_hook"]))

    L = int(metadata["layers"])
    target_layers = list(range(L)) if layers is None else [int(l) for l in layers]
    for l in target_layers:
        if not (0 <= l < L):
            raise ValueError(f"Requested SAE layer {l} out of range [0, {L - 1}]")

    if fixture:
        d = int(metadata["hidden_size"])
        saes = {}
        hashes = {}
        scales = {}
        with torch.random.fork_rng(devices=[]):
            for l in target_layers:
                torch.manual_seed(700 + l)
                sae = TopKSAE(activation_dim=d, dict_size=4 * d, k=min(8, d))
                with torch.no_grad():
                    sae.input_scale.fill_(1.75 + 0.25 * l)
                    sae.b_dec.normal_(mean=0.0, std=0.05)
                sae = sae.to(resolved_device).float().eval().requires_grad_(False)
                saes[l] = sae
                hashes[l] = f"fixture-layer-{l:02d}"
                scales[l] = float(sae.input_scale.item())
    else:
        saes, hashes, scales = _load_unfolded_topk_saes(
            run_base=ROOT / fcfg["model"]["sae_run_base"],
            base_cfg=base_cfg,
            model_metadata=metadata,
            device=resolved_device,
            sae_set_name=sae_set_name,
            target_layers=target_layers,
            expected_k=expected_k,
            expected_dict_size=int(fcfg["model"]["dict_size"]),
        )
        for l in target_layers:
            saes[l] = saes[l].float().eval().requires_grad_(False)

    eligible, _ = eligible_rows(partitions["validation"], tokenizer, base_cfg)
    n_sanity = int(splits_cfg["sanity"]["num_rows"])
    n_dev = int(splits_cfg["dev"]["num_rows"])
    if len(eligible) < n_sanity + n_dev:
        raise ValueError(f"Need {n_sanity + n_dev} eligible validation rows, found {len(eligible)}")
    sanity_rows = eligible[:n_sanity]
    dev_rows = eligible[n_sanity : n_sanity + n_dev]

    combined = [*sanity_rows, *dev_rows]
    if any(r["role"] != "validation" for r in combined):
        raise ValueError("All sanity and dev rows must belong to the internal validation partition")
    if len({r["sample_id"] for r in combined}) != len(combined):
        raise ValueError("Duplicate sample_id detected across sanity/dev splits")
    if len({text_hash(r["text"]) for r in combined}) != len(combined):
        raise ValueError("Duplicate normalized text detected across sanity/dev splits")

    # Verify zero overlap with held-out test partition if present in data_partitions.json
    test_rows = partitions.get("test", [])
    if test_rows:
        test_ids = {r["sample_id"] for r in test_rows}
        test_hashes = {text_hash(r["text"]) for r in test_rows}
        for r in combined:
            if r["sample_id"] in test_ids or text_hash(r["text"]) in test_hashes:
                raise ValueError(f"Validation row {r['sample_id']} overlaps held-out test partition!")

    return LoadedSSPAssets(
        fcfg=fcfg,
        base_cfg=base_cfg,
        model=model,
        tokenizer=tokenizer,
        model_metadata=metadata,
        saes=saes,
        sae_set_name=sae_set_name,
        sae_checkpoint_hashes=hashes,
        sae_input_scales=scales,
        hook_verification=hook_info,
        sanity_rows=sanity_rows,
        dev_rows=dev_rows,
        device=resolved_device,
    )


def encode_single_row(
    tokenizer,
    row: Dict[str, Any],
    base_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Encode a single validation row without truncation under skip policy."""
    batch = encode(tokenizer, row["text"], base_cfg, device, training=False)
    ids = batch["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError(f"Expected [1, T] single sequence, got {tuple(ids.shape)}")
    if "attention_mask" not in batch:
        batch["attention_mask"] = torch.ones_like(ids)
    return batch


def identify_sequence_positions(
    input_ids_1d: Sequence[int] | torch.Tensor,
    attention_mask_1d: Sequence[int] | torch.Tensor,
    tokenizer,
) -> Dict[str, Any]:
    """Identify `[CLS]`, content WordPieces, `[SEP]`, and `[PAD]` positions for one sequence."""
    ids = input_ids_1d.detach().cpu().tolist() if isinstance(input_ids_1d, torch.Tensor) else [int(x) for x in input_ids_1d]
    mask = (
        attention_mask_1d.detach().cpu().tolist()
        if isinstance(attention_mask_1d, torch.Tensor)
        else [int(x) for x in attention_mask_1d]
    )
    if len(ids) != len(mask) or len(ids) < 2:
        raise ValueError("BERT sequence must have aligned input_ids and attention_mask of length >= 2")

    valid_positions = [idx for idx, m in enumerate(mask) if int(m) == 1]
    pad_positions = [idx for idx, m in enumerate(mask) if int(m) == 0]
    if len(valid_positions) < 2:
        raise ValueError("Valid BERT sequence must contain at least [CLS] and [SEP]")
    # Ensure valid positions form a contiguous prefix (standard BERT tokenization) or valid span
    cls_pos = valid_positions[0]
    sep_pos = valid_positions[-1]
    if ids[cls_pos] != tokenizer.cls_token_id:
        raise ValueError(f"Expected [CLS] ({tokenizer.cls_token_id}) at {cls_pos}, got {ids[cls_pos]}")
    if ids[sep_pos] != tokenizer.sep_token_id:
        raise ValueError(f"Expected [SEP] ({tokenizer.sep_token_id}) at {sep_pos}, got {ids[sep_pos]}")

    pad_id = tokenizer.pad_token_id
    for p in pad_positions:
        if pad_id is not None and ids[p] != pad_id:
            raise ValueError(f"Masked-out position {p} does not carry pad_token_id ({ids[p]} != {pad_id})")

    special_ids = {
        x for x in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id) if x is not None
    }
    content_positions = [p for p in valid_positions[1:-1] if ids[p] not in special_ids]
    if len(content_positions) != len(valid_positions) - 2:
        raise ValueError("Unexpected special token found inside single-sequence content span")

    return {
        "total_length": len(ids),
        "valid_length": len(valid_positions),
        "cls_position": cls_pos,
        "sep_position": sep_pos,
        "valid_positions": valid_positions,
        "content_positions": content_positions,
        "pad_positions": pad_positions,
    }


def build_mask_reference_batch(
    batch: Dict[str, torch.Tensor],
    tokenizer,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, Any]]]:
    """Construct dual-input reference `x0` replacing all content WordPieces with `[MASK]`.

    Preserves `[CLS]`, `[SEP]`, `[PAD]`, sequence length, `attention_mask`, `token_type_ids`,
    and `position_ids` identically across single or padded multi-sample batches.
    """
    input_ids = batch["input_ids"]
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, T], got shape {tuple(input_ids.shape)}")
    attention_mask = batch.get("attention_mask", torch.ones_like(input_ids))
    ref_ids = input_ids.clone()
    mask_id = int(tokenizer.mask_token_id)

    pos_infos: List[Dict[str, Any]] = []
    for b in range(input_ids.shape[0]):
        info = identify_sequence_positions(input_ids[b], attention_mask[b], tokenizer)
        if info["content_positions"]:
            idx_t = torch.tensor(info["content_positions"], device=ref_ids.device, dtype=torch.long)
            ref_ids[b, idx_t] = mask_id
        pos_infos.append(info)

    ref_batch: Dict[str, torch.Tensor] = {
        **batch,
        "input_ids": ref_ids,
        "attention_mask": attention_mask.clone(),
    }
    if "token_type_ids" in batch and batch["token_type_ids"] is not None:
        ref_batch["token_type_ids"] = batch["token_type_ids"].clone()
    if "position_ids" in batch and batch["position_ids"] is not None:
        ref_batch["position_ids"] = batch["position_ids"].clone()
    return ref_batch, pos_infos


def select_stratified_dev_samples(
    dev_rows: Sequence[Dict[str, Any]],
    tokenizer,
    base_cfg: Dict[str, Any],
    seed: int = 42,
    num_quartiles: int = 4,
    pool_per_quartile: int = 8,
    s1_per_quartile: int = 2,
) -> Dict[str, Any]:
    """Select frozen length-quartile dev samples per SSP_FEASIBILITY_PLAN_v1 Section 2.

    Sorts `dev_rows` deterministically by `(valid_token_length, sample_id)`, splits into
    `num_quartiles` equal-sized quartile bins, draws `pool_per_quartile` rows per bin with
    `seed=42` (forming the 32-row dev pool), and takes the first `s1_per_quartile` rows of
    each quartile (forming the 8-row S1 timing set).
    """
    annotated: List[Dict[str, Any]] = []
    for row in dev_rows:
        tok_ids = tokenizer.encode(row["text"], add_special_tokens=True)
        if len(tok_ids) > int(base_cfg["max_length"]):
            raise ValueError(f"Row {row['sample_id']} length {len(tok_ids)} exceeds max_length")
        annotated.append(
            {
                **row,
                "valid_token_length": int(len(tok_ids)),
                "text_sha256": text_hash(row["text"]),
            }
        )

    annotated.sort(key=lambda r: (r["valid_token_length"], str(r["sample_id"])))
    bins = np.array_split(np.arange(len(annotated)), int(num_quartiles))

    rng = np.random.default_rng(int(seed))
    dev_32: List[Dict[str, Any]] = []
    s1_8: List[Dict[str, Any]] = []
    quartile_meta: List[Dict[str, Any]] = []

    for q_idx, bin_indices in enumerate(bins):
        q_label = f"Q{q_idx + 1}"
        bin_list = [annotated[int(i)] for i in bin_indices.tolist()]
        take_pool = min(int(pool_per_quartile), len(bin_list))
        perm = rng.permutation(len(bin_list))[:take_pool].tolist()
        picked_pool = [{**bin_list[i], "length_quartile": q_label} for i in perm]
        picked_s1 = picked_pool[: min(int(s1_per_quartile), len(picked_pool))]

        dev_32.extend(picked_pool)
        s1_8.extend(picked_s1)
        lengths = [r["valid_token_length"] for r in bin_list]
        quartile_meta.append(
            {
                "quartile": q_label,
                "total_candidates": len(bin_list),
                "min_length": int(min(lengths)) if lengths else 0,
                "max_length": int(max(lengths)) if lengths else 0,
                "dev_pool_selected": [r["sample_id"] for r in picked_pool],
                "s1_timing_selected": [r["sample_id"] for r in picked_s1],
            }
        )

    return {
        "seed": int(seed),
        "num_quartiles": int(num_quartiles),
        "quartiles": quartile_meta,
        "s1_timing_rows": s1_8,
        "dev_pool_32_rows": dev_32,
    }
