"""Frozen scientific inputs are independent of per-session scheduling choices."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "results/ssp_depth_boundary_41/long_depth_v3"
GRID = (32, 64, 96, 128, 160, 192, 256, 320, 384, 448, 512)
MAIN = (64, 128, 192, 256, 384, 512)
DEPTHS = (2, 4, 6, 8, 10, 12)
REPS = ("Dense", "SAE")


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def freeze(path, obj):
    if path.exists():
        if digest(read(path)) != digest(obj):
            raise ValueError(f"Frozen data differ: {path}. Check assets or choose a new RUN_NAME.")
    else:
        save(path, obj)


@dataclass(frozen=True)
class Config:
    name: str = "scalability_v1"
    seeds: tuple = (0,)
    batch: int = 128
    budgets: tuple = (60, 180, 600, 1800, 3600, 7200, 14400)
    primary: int = 3600
    shared: bool = True
    top: int = 64
    inner: int = 32
    formula: str = "41-raw-Full-k64-mask"

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.name):
            raise ValueError("Invalid RUN_NAME")
        if (self.top, self.inner) != (64, 32) or self.batch not in (128,64,32,16,8,4,2,1):
            raise ValueError("Use 64/32 permutations and a supported batch")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError("Invalid seeds")
        if self.primary not in self.budgets or sorted(set(self.budgets)) != list(self.budgets) or min(self.budgets) <= 0:
            raise ValueError("Invalid budgets")

    @property
    def out(self):
        return ROOT / "results/ssp_scalability_43" / self.name


def environment():
    import torch
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                          "--format=csv,noheader"], text=True).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        driver = "unknown"
    return dict(gpu=torch.cuda.get_device_name(), memory=torch.cuda.get_device_properties(
        torch.cuda.current_device()).total_memory, torch=str(torch.__version__),
        cuda=torch.version.cuda, driver=driver, dtype=str(torch.get_default_dtype()),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32=torch.backends.cuda.matmul.allow_tf32)


def initialize(cfg):
    import torch
    from sfc_alti.ssp_propagation import runner as r
    from sfc_alti.ssp_propagation.config import load_ssp2_config
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("CUDA and enabled assertions required")
    r.configure_strict_determinism(seed=42, device="cuda")
    base = load_ssp2_config()
    a = r.load_ssp_assets(fcfg=r.build_phase1_compatible_fcfg(base), device="cuda",
                          sae_set=base["model"]["sae_set"], layers=list(range(12)))
    old = read(OLD / "plan.json")
    assert old["model"] == a.model_metadata["weights_sha256"]
    assert old["sae"] == {str(k): v for k,v in a.sae_checkpoint_hashes.items()}
    assert len(a.saes) == 12 and all(s.k_int == 64 for s in a.saes.values())
    assert a.model.config.hidden_size == 768 and a.model.config.num_hidden_layers == 12
    env = environment()
    source = ROOT / "sfc_alti"
    files = [source / "topk_sae.py", source / "io_utils.py", source / "model_loader.py"]
    for package in ("ssp_scalability", "ssp_propagation", "ssp_feasibility"):
        files.extend((source / package).rglob("*.py"))
    code = {str(p.relative_to(source).as_posix()): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
    evidence = {p.name: digest(read(p)) for p in
                (OLD/f"s0_d4_{i}_{rep}.json" for i in (0,4,5) for rep in REPS)}
    fp = dict(protocol=asdict(cfg), code=code, history=digest(old), evidence=evidence, environment=env,
              model=old["model"], sae=old["sae"], base_max_length=a.base_cfg["max_length"])
    freeze(cfg.out / "environment.json", env)
    freeze(cfg.out / "fingerprints.json", fp)
    print(env, "Note 41 max_length", a.base_cfg["max_length"])
    return a, old, digest(fp)
