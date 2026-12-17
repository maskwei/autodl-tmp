"""Note 45 method registry.

M0 = permutation SSP; M1 = uncorrected local Gradient/IG4; M2 = the
project-specific shared-coalition residual estimator.  Complete names, rather
than the family labels alone, are stored in every checkpoint and result.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str
    permutations: int | None = None
    antithetic: bool = False
    budget: int | None = None
    proxy: str = "none"       # none / grad / ig4
    sampling: str = "none"    # none / independent / complement

    def __post_init__(self):
        if self.family not in ("M0", "M1", "M2"):
            raise ValueError(f"Unknown family: {self.family}")
        if self.family == "M0":
            if self.permutations not in (1, 2, 4, 32):
                raise ValueError("M0 implements P=1/2/4/32 only")
            if self.antithetic and self.permutations not in (2, 4):
                raise ValueError("Antithetic M0 requires P=2 or P=4")
            if self.permutations == 32 and self.antithetic:
                raise ValueError("The original P=32 reference is independent")
        elif self.family == "M1":
            if self.proxy not in ("grad", "ig4"):
                raise ValueError("M1 requires grad or ig4")
        else:
            if self.budget not in (128, 512, 2048):
                raise ValueError("M2 implements B=128/512/2048")
            if self.proxy not in ("none", "grad", "ig4"):
                raise ValueError("Invalid M2 proxy")
            if self.sampling not in ("independent", "complement"):
                raise ValueError("Invalid M2 sampling")
            if self.sampling == "complement" and self.budget % 2:
                raise ValueError("Complement sampling needs an even evaluation budget")


def m2(budget: int, proxy: str, sampling: str) -> MethodSpec:
    tag = {"independent": "IND", "complement": "COMP"}[sampling]
    return MethodSpec(f"M2_B{budget}_{proxy.upper()}_{tag}", "M2", budget=budget,
                      proxy=proxy, sampling=sampling)


def method(name: str) -> MethodSpec:
    match = re.fullmatch(r"M0_P(1|2|4|32)(_ANTI)?", name)
    if match:
        p = int(match.group(1))
        return MethodSpec(name, "M0", permutations=p, antithetic=bool(match.group(2)))
    if name in ("M1_GRAD", "M1_IG4"):
        return MethodSpec(name, "M1", proxy=name[3:].lower())
    match = re.fullmatch(r"M2_B(128|512|2048)_(NONE|GRAD|IG4)_(IND|COMP)", name)
    if match:
        return m2(int(match.group(1)), match.group(2).lower(),
                  "independent" if match.group(3) == "IND" else "complement")
    raise ValueError(f"Unknown complete Note 45 method name: {name}")


M0_REFERENCE = "M0_P32"
M0_LOW_BUDGET = ("M0_P1", "M0_P2", "M0_P4", "M0_P2_ANTI", "M0_P4_ANTI")
M1_METHODS = ("M1_GRAD", "M1_IG4")
M2_PRIMARY = (
    m2(512, "none", "independent").name,
    m2(512, "none", "complement").name,
    m2(512, "grad", "independent").name,
    m2(512, "grad", "complement").name,
    m2(512, "ig4", "complement").name,
)
DEFAULT_LOCAL_METHODS = (M0_REFERENCE, *M0_LOW_BUDGET, *M1_METHODS, *M2_PRIMARY)
DEFAULT_PILOT_METHODS = DEFAULT_LOCAL_METHODS


def validate_methods(names):
    names = tuple(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Method list must be nonempty and unique")
    for name in names:
        method(name)
    return names
