"""Configuration loading, canonical method specs, fingerprints, and strict environment binding for SSP Phase 2."""
from __future__ import annotations

import copy
import hashlib
import math
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from ..io_utils import ROOT, canonical_hash
from ..ssp_feasibility.assets import configure_strict_determinism

SSP2_EXPERIMENT_FAMILY = "ssp_propagation_v2"
SSP2_SCHEMA_VERSION = "2.1"
SSP2_ALGORITHM_VERSION = "ssp2_scalarized_v1"

# Canonical method IDs (Section 12)
METHOD_A_DENSE = "A_Dense_Full"
METHOD_A_SAE = "A_SAE_Full"
METHOD_B1_DENSE = "B1_Dense_Full"
METHOD_B1_SAE = "B1_SAE_Full"
METHOD_B2_DENSE = "B2_Dense_Full"
METHOD_B2_SAE = "B2_SAE_Full"
METHOD_B2_ID_DENSE = "B2_Identity_Dense"
METHOD_B2_ID_SAE = "B2_Identity_SAE"
METHOD_B2_DENSE_TO_SAE = "B2_Dense_to_SAE"

ALL_SSP2_METHODS: Tuple[str, ...] = (
    METHOD_A_DENSE,
    METHOD_A_SAE,
    METHOD_B1_DENSE,
    METHOD_B1_SAE,
    METHOD_B2_DENSE,
    METHOD_B2_SAE,
    METHOD_B2_ID_DENSE,
    METHOD_B2_ID_SAE,
    METHOD_B2_DENSE_TO_SAE,
)

CORE_B1_B2_METHODS: Tuple[str, ...] = (
    METHOD_B1_DENSE,
    METHOD_B1_SAE,
    METHOD_B2_DENSE,
    METHOD_B2_SAE,
)

P1_SMOKE_METHODS: Tuple[str, ...] = (
    METHOD_A_DENSE,
    METHOD_A_SAE,
    METHOD_B1_DENSE,
    METHOD_B1_SAE,
    METHOD_B2_ID_DENSE,
    METHOD_B2_ID_SAE,
    METHOD_B2_DENSE,
    METHOD_B2_SAE,
)

METHOD_SPECS: Dict[str, Dict[str, Any]] = {
    METHOD_A_DENSE: {
        "kind": "A",
        "upstream_rep": "Dense",
        "intermediate_rep": None,
        "requires_top_layer": None,
    },
    METHOD_A_SAE: {
        "kind": "A",
        "upstream_rep": "SAE",
        "intermediate_rep": None,
        "requires_top_layer": None,
    },
    METHOD_B1_DENSE: {
        "kind": "B1",
        "upstream_rep": "Dense",
        "intermediate_rep": None,
        "requires_top_layer": None,
    },
    METHOD_B1_SAE: {
        "kind": "B1",
        "upstream_rep": "SAE",
        "intermediate_rep": None,
        "requires_top_layer": None,
    },
    METHOD_B2_DENSE: {
        "kind": "B2",
        "upstream_rep": "Dense",
        "intermediate_rep": "Dense",
        "requires_top_layer": METHOD_A_DENSE,
    },
    METHOD_B2_SAE: {
        "kind": "B2",
        "upstream_rep": "SAE",
        "intermediate_rep": "SAE",
        "requires_top_layer": METHOD_A_SAE,
    },
    METHOD_B2_ID_DENSE: {
        "kind": "B2_Identity",
        "upstream_rep": "Dense",
        "intermediate_rep": "Identity",
        "requires_top_layer": None,
    },
    METHOD_B2_ID_SAE: {
        "kind": "B2_Identity",
        "upstream_rep": "SAE",
        "intermediate_rep": "Identity",
        "requires_top_layer": None,
    },
    METHOD_B2_DENSE_TO_SAE: {
        "kind": "B2",
        "upstream_rep": "Dense",
        "intermediate_rep": "SAE",
        "requires_top_layer": METHOD_A_SAE,
    },
}

REQUIRED_ENV_BINDING_KEYS: Tuple[str, ...] = (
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


def validate_method_id(method_id: str) -> str:
    """Validate and return canonical SSP-2 method_id."""
    m = str(method_id).strip()
    if m not in METHOD_SPECS:
        raise ValueError(f"Unknown SSP-2 method_id {method_id!r}. Allowed: {ALL_SSP2_METHODS}")
    return m


def resolve_player_space_info(
    method_id: str,
    source_layer: int,
    intermediate_layer: int,
) -> Dict[str, Any]:
    """Return canonical player layer, player space, and game kind for a method."""
    canon = validate_method_id(method_id)
    spec = METHOD_SPECS[canon]
    kind = str(spec["kind"])
    rep = str(spec["upstream_rep"])
    player_layer = int(intermediate_layer) if kind == "A" else int(source_layer)
    scope = "cls" if kind == "A" else "all_valid"
    return {
        "game_kind": kind,
        "player_layer": player_layer,
        "player_space": f"{rep}:L{player_layer}:{scope}",
    }


def load_ssp2_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load and validate `configs/ssp_propagation_v2.yaml`."""
    cfg_path = Path(path) if path is not None else (ROOT / "configs" / "ssp_propagation_v2.yaml")
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"SSP Phase 2 config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("experiment_family") != SSP2_EXPERIMENT_FAMILY:
        raise ValueError(f"Unexpected experiment_family: {cfg.get('experiment_family')!r}")
    if cfg["data"]["dataset"] != "sst2" or cfg["data"]["split"] != "validation":
        raise ValueError("SSP Phase 2 is strictly restricted to SST-2 internal validation split")
    src = int(cfg["model"]["source_layer"])
    inter = int(cfg["model"]["intermediate_layer"])
    if not (0 <= src < inter < int(cfg["model"]["expected_num_layers"])):
        raise ValueError(f"Invalid layer pair: source_layer={src}, intermediate_layer={inter}")
    return cfg


def build_phase1_compatible_fcfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build a Phase-1-compatible asset config view so we can reuse `verify_ssp_assets` & `load_ssp_assets`."""
    sae_set_name = str(cfg["model"]["sae_set"])
    sae_sets = dict(cfg["model"].get("sae_sets") or {})
    if sae_set_name not in sae_sets.values():
        sae_sets[f"k{int(cfg['model']['k'])}"] = sae_set_name
    return {
        "experiment_family": "ssp_feasibility_v1",
        "schema_version": "2.0",
        "model": {
            "sae_run_base": cfg["model"]["sae_run_base"],
            "default_sae_set": sae_set_name,
            "sae_sets": sae_sets,
            "sae_hook": cfg["model"]["sae_hook"],
            "expected_num_layers": int(cfg["model"]["expected_num_layers"]),
            "expected_hidden_size": int(cfg["model"]["expected_hidden_size"]),
            "dict_size": int(cfg["model"]["dict_size"]),
            "k": int(cfg["model"]["k"]),
            "dtype": str(cfg["model"].get("dtype", "float32")),
        },
        "reference": copy.deepcopy(cfg["reference"]),
        "data": {
            "dataset": cfg["data"]["dataset"],
            "max_length": int(cfg["data"]["max_length"]),
            "length_policy": str(cfg["data"]["length_policy"]),
            "seed": int(cfg["data"]["seed"]),
            "splits": copy.deepcopy(cfg["data"]["splits"]),
            "s1_stratified_count": int(cfg["data"]["pilot_sample_count"]),
        },
        "slices": {
            "A": {"layer": int(cfg["model"]["intermediate_layer"]), "cls_only": True},
            "B1": {"layer": int(cfg["model"]["source_layer"]), "cls_only": False},
        },
    }


def _query_gpu_uuid_strict(props: Any) -> Tuple[Optional[str], bool, str]:
    """Read physical GPU UUID directly from PyTorch CUDA device properties only.

    Unlike falling back to `nvidia-smi` by logical index (which can misidentify GPUs under
    `CUDA_VISIBLE_DEVICES` remapping, as flagged in R3 static review), this only marks
    `gpu_uuid_verified=True` when the CUDA runtime directly exposes `props.uuid`.
    """
    uuid_attr = getattr(props, "uuid", None)
    if uuid_attr is not None:
        s = str(uuid_attr).strip()
        if s and s.lower() != "none":
            return s, True, "cuda_runtime_props_uuid_verified"
    return None, False, "cuda_runtime_uuid_unavailable_unverified"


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


def collect_ssp2_environment(
    device: torch.device,
    backend: str = "hf",
    compute_dtype: str = "float32",
) -> Dict[str, Any]:
    """Collect strict execution environment binding and separate transient audit metadata."""
    dev_type = str(device.type)
    device_index: Optional[int] = None
    gpu_name: Optional[str] = None
    gpu_cc: Optional[str] = None
    gpu_mem: Optional[int] = None
    gpu_mp: Optional[int] = None
    gpu_uuid: Optional[str] = None
    gpu_uuid_verified = False
    uuid_policy = "not_applicable_cpu"

    if dev_type == "cuda" and torch.cuda.is_available():
        device_index = int(device.index if device.index is not None else torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device_index)
        gpu_name = str(props.name)
        gpu_cc = f"{props.major}.{props.minor}"
        gpu_mem = int(props.total_memory)
        gpu_mp = int(props.multi_processor_count)
        gpu_uuid, gpu_uuid_verified, uuid_policy = _query_gpu_uuid_strict(props)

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
        "gpu_uuid_verified": bool(gpu_uuid_verified),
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
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pid": int(os.getpid()),
        "gpu_uuid_policy": uuid_policy,
        **_git_audit_info(),
    }
    return {
        "binding": binding,
        "audit": audit,
        "environment_fingerprint_sha256": canonical_hash(binding),
    }


def compare_ssp2_environments(
    expected_env: Optional[Dict[str, Any]],
    current_env: Optional[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Strictly compare two SSP-2 execution environments on all required binding fields."""
    reasons: List[str] = []
    if not isinstance(expected_env, dict) or not isinstance(current_env, dict):
        return False, ["missing execution environment dictionary"]
    exp_b = expected_env.get("binding")
    cur_b = current_env.get("binding")
    if not isinstance(exp_b, dict) or not isinstance(cur_b, dict):
        return False, ["missing binding fields in execution environment"]
    for key in REQUIRED_ENV_BINDING_KEYS:
        if key not in exp_b or key not in cur_b:
            reasons.append(f"missing binding key {key!r}")
            continue
        if exp_b[key] != cur_b[key]:
            reasons.append(f"{key}: expected={exp_b[key]!r} vs current={cur_b[key]!r}")
    if expected_env.get("environment_fingerprint_sha256") != current_env.get("environment_fingerprint_sha256"):
        if not reasons:
            reasons.append("environment_fingerprint_sha256 mismatch")
    return len(reasons) == 0, reasons


def ssp2_code_fingerprint() -> str:
    """Hash all SSP-2 and reused Phase-1 core Python source files."""
    files: Dict[str, str] = {}
    for rel_dir in ("sfc_alti/ssp_propagation", "sfc_alti/ssp_feasibility"):
        d = ROOT / rel_dir
        if d.is_dir():
            for p in sorted(d.glob("*.py")):
                files[str(p.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    for rel_file in ("sfc_alti/topk_sae.py", "sfc_alti/sae_hooks.py", "sfc_alti/io_utils.py"):
        p = ROOT / rel_file
        if p.is_file():
            files[rel_file] = hashlib.sha256(p.read_bytes()).hexdigest()
    return canonical_hash(files)


def ssp2_test_fingerprint() -> str:
    """Hash the Phase 2 test suite file."""
    p = ROOT / "tests" / "test_ssp_propagation.py"
    if not p.is_file():
        return "missing"
    return hashlib.sha256(p.read_bytes()).hexdigest()


def resolve_ssp2_execution_params(
    cfg: Dict[str, Any],
    *,
    M_A: Optional[int] = None,
    M_inner: Optional[int] = None,
    seed_A: Optional[int] = None,
    seed_inner: Optional[int] = None,
    antithetic: Optional[bool] = None,
    batch_size: Optional[int] = None,
    timeout_per_method_sample_sec: Optional[float] = None,
    global_budget_gpu_hours: Optional[float] = None,
    use_cls_query_opt: Optional[bool] = None,
    collect_full_diagnostics: Optional[bool] = None,
    balance_method_order: Optional[bool] = None,
    intervention_seed: Optional[int] = None,
    max_subsets_per_sample: Optional[int] = None,
    max_singletons: Optional[int] = None,
    joint_target_ratios: Optional[Sequence[float]] = None,
    zero_delta_approx_threshold: Optional[float] = None,
    budget_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Single source of truth for effective SSP-2 runtime parameters across CLI, Notebook, and tests."""
    sh = cfg["shapley"]
    rt = cfg["runtime"]
    iv = cfg["interventions"]
    md = cfg["model"]

    eff_bs = int(rt["batch_size"] if batch_size is None else batch_size)
    if eff_bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {eff_bs}")

    fallback_sizes = [int(x) for x in rt.get("oom_fallback_batch_sizes", [128, 64, 32, 16, 8, 4, 2, 1])]
    if eff_bs not in fallback_sizes:
        fallback_sizes = sorted(set(fallback_sizes + [eff_bs]), reverse=True)
    fallback_sizes = [x for x in fallback_sizes if x <= eff_bs]
    if 1 not in fallback_sizes:
        fallback_sizes.append(1)

    eff_M_A = int(sh["M_A"] if M_A is None else M_A)
    eff_M_inner = int(sh["M_inner"] if M_inner is None else M_inner)
    if eff_M_A < 1 or eff_M_inner < 1:
        raise ValueError(f"M_A and M_inner must be >= 1, got M_A={eff_M_A}, M_inner={eff_M_inner}")

    eff_timeout = float(
        rt["timeout_per_method_sample_sec"]
        if timeout_per_method_sample_sec is None
        else timeout_per_method_sample_sec
    )
    if eff_timeout <= 0.0:
        raise ValueError(f"timeout_per_method_sample_sec must be > 0, got {eff_timeout}")

    eff_ratios = [float(r) for r in (iv["joint_target_ratios"] if joint_target_ratios is None else joint_target_ratios)]
    eff_budget_mode = str(rt.get("budget_mode", "post_hoc_cold_classification") if budget_mode is None else budget_mode)
    if eff_budget_mode not in ("post_hoc_cold_classification", "hard_cold_budget"):
        raise ValueError(f"Unsupported budget_mode: {eff_budget_mode!r}")

    return {
        "schema_version": str(cfg.get("schema_version", SSP2_SCHEMA_VERSION)),
        "algorithm_version": str(cfg.get("algorithm_version", SSP2_ALGORITHM_VERSION)),
        "sae_set": str(md["sae_set"]),
        "sae_hook": str(md["sae_hook"]),
        "source_layer": int(md["source_layer"]),
        "intermediate_layer": int(md["intermediate_layer"]),
        "compute_dtype": str(md.get("dtype", "float32")),
        "use_cls_query_opt": bool(md.get("use_cls_query_opt", False) if use_cls_query_opt is None else use_cls_query_opt),
        "reference_strategy": str(cfg["reference"]["strategy"]),
        "M_A": eff_M_A,
        "M_inner": eff_M_inner,
        "seed_A": int(sh["seed_A"] if seed_A is None else seed_A),
        "seed_inner": int(sh["seed_inner"] if seed_inner is None else seed_inner),
        "antithetic": bool(sh.get("antithetic", False) if antithetic is None else antithetic),
        "near_zero_denominator_threshold": float(sh.get("near_zero_denominator_threshold", 1e-5)),
        "dummy_player_tol": float(sh.get("dummy_player_tol", 1e-6)),
        "zero_delta_approx_threshold": (
            sh.get("zero_delta_approx_threshold")
            if zero_delta_approx_threshold is None
            else float(zero_delta_approx_threshold)
        ),
        "batch_size": eff_bs,
        "oom_fallback_batch_sizes": fallback_sizes,
        "timeout_per_method_sample_sec": eff_timeout,
        "budget_mode": eff_budget_mode,
        "first_perm_hard_abort_multiplier": float(rt.get("first_perm_hard_abort_multiplier", 3.0)),
        "global_budget_gpu_hours": float(
            rt["global_budget_gpu_hours"] if global_budget_gpu_hours is None else global_budget_gpu_hours
        ),
        "warmup_batches": int(rt.get("warmup_batches", 3)),
        "balance_method_order": bool(
            rt.get("balance_method_order", True) if balance_method_order is None else balance_method_order
        ),
        "collect_full_diagnostics": bool(
            rt.get("collect_full_diagnostics", True) if collect_full_diagnostics is None else collect_full_diagnostics
        ),
        "interventions_config": {
            "seed": int(iv["seed"] if intervention_seed is None else intervention_seed),
            "max_subsets_per_sample": int(
                iv["max_subsets_per_sample"] if max_subsets_per_sample is None else max_subsets_per_sample
            ),
            "max_singletons": int(iv["max_singletons"] if max_singletons is None else max_singletons),
            "joint_target_ratios": eff_ratios,
        },
        "data_seed": int(cfg["data"]["seed"]),
    }


def build_ssp2_execution_spec(
    cfg: Dict[str, Any],
    effective_params: Dict[str, Any],
    environment: Dict[str, Any],
    model_fingerprint: str,
    sae_checkpoint_hashes: Dict[int, str],
    sample_manifest_sha256: str,
    code_sha256: Optional[str] = None,
    test_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct canonical execution specification dict and SHA-256 digest."""
    c_sha = code_sha256 or ssp2_code_fingerprint()
    t_sha = test_sha256 or ssp2_test_fingerprint()
    spec = {
        "experiment_family": SSP2_EXPERIMENT_FAMILY,
        "schema_version": effective_params["schema_version"],
        "algorithm_version": effective_params["algorithm_version"],
        "environment_binding": copy.deepcopy(environment["binding"]),
        "environment_fingerprint_sha256": environment["environment_fingerprint_sha256"],
        "model_fingerprint": str(model_fingerprint),
        "sae_checkpoint_hashes": {str(int(k)): str(v) for k, v in sorted(sae_checkpoint_hashes.items())},
        "sample_manifest_sha256": str(sample_manifest_sha256),
        "code_sha256": str(c_sha),
        "test_sha256": str(t_sha),
        "effective_params": copy.deepcopy(effective_params),
        "tolerances": copy.deepcopy(cfg["tolerances"]),
    }
    return {
        "spec": spec,
        "execution_spec_sha256": canonical_hash(spec),
    }


def sanitize_json_strict(value: Any, *, allow_none_for_nonfinite: bool = False) -> Any:
    """Recursively convert numpy/torch scalars and enforce strict finite JSON numbers.

    If `allow_none_for_nonfinite=False` (default), any NaN or Inf raises ValueError so
    numerical bugs are never silently masked during serialization.
    """
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            if allow_none_for_nonfinite:
                return None
            raise ValueError(f"Non-finite float encountered in strict JSON serialization: {value!r}")
        return value
    if isinstance(value, np.floating):
        f = float(value.item())
        if not math.isfinite(f):
            if allow_none_for_nonfinite:
                return None
            raise ValueError(f"Non-finite numpy float encountered: {f!r}")
        return f
    if isinstance(value, np.integer):
        return int(value.item())
    if isinstance(value, np.bool_):
        return bool(value.item())
    if isinstance(value, np.ndarray):
        return [sanitize_json_strict(v, allow_none_for_nonfinite=allow_none_for_nonfinite) for v in value.tolist()]
    if isinstance(value, torch.Tensor):
        return [
            sanitize_json_strict(v, allow_none_for_nonfinite=allow_none_for_nonfinite)
            for v in value.detach().cpu().tolist()
        ]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(k): sanitize_json_strict(v, allow_none_for_nonfinite=allow_none_for_nonfinite)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_json_strict(v, allow_none_for_nonfinite=allow_none_for_nonfinite) for v in value]
    return value


__all__ = [
    "ALL_SSP2_METHODS",
    "CORE_B1_B2_METHODS",
    "METHOD_A_DENSE",
    "METHOD_A_SAE",
    "METHOD_B1_DENSE",
    "METHOD_B1_SAE",
    "METHOD_B2_DENSE",
    "METHOD_B2_DENSE_TO_SAE",
    "METHOD_B2_ID_DENSE",
    "METHOD_B2_ID_SAE",
    "METHOD_B2_SAE",
    "METHOD_SPECS",
    "P1_SMOKE_METHODS",
    "REQUIRED_ENV_BINDING_KEYS",
    "SSP2_ALGORITHM_VERSION",
    "SSP2_EXPERIMENT_FAMILY",
    "SSP2_SCHEMA_VERSION",
    "build_phase1_compatible_fcfg",
    "build_ssp2_execution_spec",
    "collect_ssp2_environment",
    "compare_ssp2_environments",
    "configure_strict_determinism",
    "load_ssp2_config",
    "resolve_player_space_info",
    "resolve_ssp2_execution_params",
    "sanitize_json_strict",
    "ssp2_code_fingerprint",
    "ssp2_test_fingerprint",
    "validate_method_id",
]
