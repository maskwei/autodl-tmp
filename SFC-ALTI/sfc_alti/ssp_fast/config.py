"""Frozen Note 45 configuration, asset loading, and content fingerprints."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import re

from sfc_alti.ssp_scalability.config import OLD, ROOT, digest, environment, freeze, read


STAGES = ("preflight", "exact", "local", "pilot", "freeze", "test1000", "summary")
OFFICIAL_RATIOS = (1, 5, 10, 20, 50)
NOTE44_RATIOS = (5, 10, 20, 30, 40, 50)


def file_hash(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@dataclass(frozen=True)
class FastConfig:
    name: str = "fast_ssp_v2"
    batch: int = 128
    input_batch: int = 16
    input_permutations: int = 64
    ig_steps: int = 64
    top_permutations: int = 64
    depth: int = 12
    max_length: int = 200
    validation_seed: int = 42
    exact_seeds: tuple = (42, 43, 44)
    local_seeds: tuple = (0, 1, 2)
    original_pilot_seeds: tuple = (0, 1)
    fast_pilot_seeds: tuple = (0, 1, 2)
    test_seed: int = 0
    local_validation_states: int = 256
    bootstrap: int = 2000
    source_run_name: str = "scalability_v1"
    alti_root: str = "/root/autodl-tmp/transformer-contributions"
    include_alti: bool = True
    include_historical_attnlrp: bool = True
    session_target_sec: int = 7200
    session_reserve_sec: int = 600
    target_hours: float = 4.0
    max_comp_abs_delta: float | None = None
    max_suff_abs_delta: float | None = None
    min_input_spearman: float | None = None
    max_relative_l2: float | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.name):
            raise ValueError("Invalid RUN_NAME")
        if self.depth != 12 or self.top_permutations != 64 or self.input_permutations != 64:
            raise ValueError("Note 45 fixes D12, top P=64 and input P=64; use a separate protocol for changes")
        if self.max_length != 200:
            raise ValueError("The historical Test1000 protocol fixes max_length=200")
        if self.batch not in (128, 64, 32, 16, 8, 4, 2, 1) or self.input_batch < 1:
            raise ValueError("Invalid batch size")
        if self.ig_steps != 64 or self.local_validation_states != 256:
            raise ValueError("Frozen input IG=64 and local validation states=256")
        for seeds in (self.exact_seeds, self.local_seeds, self.original_pilot_seeds, self.fast_pilot_seeds):
            if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
                raise ValueError("Invalid seed list")
        if len(self.original_pilot_seeds) < 2 or len(self.fast_pilot_seeds) < 3:
            raise ValueError("Pilot requires two original and three fast seeds")
        if len(self.local_seeds)<3 or len(self.exact_seeds)<3 or self.test_seed<0:
            raise ValueError("Need three local/exact seeds and a nonnegative test seed")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.source_run_name):
            raise ValueError("Invalid source run")
        if self.bootstrap != 2000 or self.target_hours <= 0:
            raise ValueError("Invalid reporting or target budget")
        if not 0 <= self.session_reserve_sec < self.session_target_sec:
            raise ValueError("Invalid session budget")

    @property
    def out(self):
        return ROOT / "results" / "ssp_fast_45" / self.name

    def as_dict(self):
        return {k:v for k,v in asdict(self).items()
                if not k.startswith(("session_", "min_", "max_comp", "max_suff", "max_relative", "target_hours"))}

    def policy(self):
        return dict(hours=self.target_hours, comp=self.max_comp_abs_delta,
                    suff=self.max_suff_abs_delta, rho=self.min_input_spearman,
                    l2=self.max_relative_l2)


def load_assets(cfg: FastConfig):
    """Load the unchanged Note 43 assets; no historical output is written."""
    import torch
    from sfc_alti.ssp_propagation import runner as r
    from sfc_alti.ssp_propagation.config import load_ssp2_config

    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("CUDA and enabled assertions are required")
    r.configure_strict_determinism(seed=42, device="cuda")
    base = load_ssp2_config()
    a = r.load_ssp_assets(fcfg=r.build_phase1_compatible_fcfg(base), device="cuda",
                          sae_set=base["model"]["sae_set"], layers=list(range(12)))
    old = read(OLD / "plan.json")
    if old["model"] != a.model_metadata["weights_sha256"]:
        raise ValueError("Classifier weights differ from Note 41/43")
    if old["sae"] != {str(k): v for k, v in a.sae_checkpoint_hashes.items()}:
        raise ValueError("SAE weights differ from Note 41/43")
    if len(a.saes) != 12 or any(s.k_int != 64 or s.dict_size != 12288 for s in a.saes.values()):
        raise ValueError("Expected twelve unchanged K64 x16 SAEs")
    if a.model.config.hidden_size != 768 or a.model.config.num_hidden_layers != 12:
        raise ValueError("Unexpected BERT architecture")
    if int(a.base_cfg["max_length"]) != 200:
        raise ValueError("Historical max_length changed")

    src = ROOT / "sfc_alti"
    files = [p for p in src.rglob("*.py")
             if "__pycache__" not in p.parts and ".ipynb_checkpoints" not in p.parts]
    code = {p.relative_to(src).as_posix(): file_hash(p) for p in files}
    drivers = {}
    for rel in ("scripts/run_token_test1000.py", "scripts/sfc_concept_ig_workflow.py",
                "scripts/official_comp_suff.py", "scripts/run_test1000_orth.py",
                "scripts/generate_note45_notebook.py",
                "tests/test_ssp_fast.py"):
        path = ROOT / rel
        if path.is_file():
            drivers[rel] = file_hash(path)
    upstream = {}
    for rel in ("aupc.py", "evaluation.ipynb", "src/contributions.py", "src/utils_contributions.py"):
        path = Path(cfg.alti_root) / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing official ALTI dependency: {path}")
        upstream[rel] = file_hash(path)
    fp = dict(schema="ssp_fast_45_v2", settings=cfg.as_dict(), model=old["model"], sae=old["sae"],
              formula="41-raw-Full-k64-mask", environment=environment(), code=code,
              drivers=drivers, upstream=upstream,
              history=digest(old), test_labels_used=False)
    freeze(cfg.out / "fingerprint.json", fp)
    freeze(cfg.out / "environment.json", fp["environment"])
    return a, fp
