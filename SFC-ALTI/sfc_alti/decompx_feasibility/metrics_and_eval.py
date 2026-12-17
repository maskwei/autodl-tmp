"""ALTI-style physical deletion metrics, raw deletion AOPC, and paired comparisons.

Reuses `sfc_alti.evaluate_comp_suff` perturbation/envelope rules and `sfc_alti.io_utils.bootstrap_ci`
so that all new DecompX feasibility experiments are 100% comparable to historical SFC-ALTI tables.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..compute_attributions import content_positions, token_order
from ..evaluate_comp_suff import perturbation_ids, probability_envelope
from ..io_utils import bootstrap_ci


DEFAULT_COMP_SUFF_RATIOS = (0.01, 0.05, 0.10, 0.20, 0.50)


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Average-tie rank transform (scipy-free, deterministic)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_arr = arr[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_arr[j + 1] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation coefficient (returns 0.0 for constant inputs)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Spearman requires aligned score vectors")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Spearman requires finite scores")
    if a.size < 2:
        return 0.0
    ra = _rankdata_avg(a)
    rb = _rankdata_avg(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(ra, rb) / denom)


def compute_nae(
    scores: Sequence[float],
    true_effects: Sequence[float],
    eps: float = 1e-12,
) -> Optional[float]:
    """Normalized Attribution Error: ||s_hat - e_true||_1 / (||e_true||_1 + eps)."""
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(true_effects, dtype=np.float64)
    if s.shape != e.shape or not np.isfinite(s).all() or not np.isfinite(e).all():
        raise ValueError("NAE requires finite, aligned score vectors")
    mass = float(np.abs(e).sum())
    if mass <= eps:
        return None
    return float(np.abs(s - e).sum() / (mass + eps))


@torch.no_grad()
def compute_single_token_deletion_effects(
    model,
    input_ids: Sequence[int],
    target_class: int,
    root: str = "margin",
) -> np.ndarray:
    """Real-model physical single-token deletion effect for each content token position."""
    if root not in ("margin", "logit"):
        raise ValueError(f"Unknown deletion root: {root}")
    device = next(model.parameters()).device
    ids = list(int(x) for x in input_ids)
    T = len(ids)
    logits0 = model(input_ids=torch.tensor([ids], device=device)).logits[0]
    base_val = float(
        logits0[target_class].item()
        if root == "logit"
        else (logits0[target_class] - logits0[1 - target_class]).item()
    )
    effects = np.zeros(T, dtype=np.float64)
    for pos in range(1, T - 1):
        sub_ids = ids[:pos] + ids[pos + 1 :]
        lg = model(input_ids=torch.tensor([sub_ids], device=device)).logits[0]
        val = float(
            lg[target_class].item()
            if root == "logit"
            else (lg[target_class] - lg[1 - target_class]).item()
        )
        effects[pos] = base_val - val
    return effects


@torch.no_grad()
def compute_comp_suff_single(
    model,
    input_ids: Sequence[int],
    scores: Sequence[float],
    target_class: int,
    ratios: Sequence[float] = DEFAULT_COMP_SUFF_RATIOS,
    aggregation: str = "official_legacy_bins",
) -> Dict[str, Any]:
    """Compute official-protocol Comp, Suff, and AOPC on the frozen original classifier."""
    if any(m._forward_hooks for m in model.modules()):
        raise AssertionError("Comp/Suff evaluation must run without SAE hooks attached")
    device = next(model.parameters()).device
    ids = list(int(x) for x in input_ids)
    logits0 = model(input_ids=torch.tensor([ids], device=device)).logits[0]
    p0 = float(logits0.softmax(-1)[target_class].item())
    if len(scores) != len(ids):
        raise ValueError("Comp/Suff requires a score per original position")
    positions = content_positions(ids)
    if aggregation not in ("official_legacy_bins", "mean_bins"):
        raise ValueError(f"Unknown bin aggregation: {aggregation}")
    if aggregation == "official_legacy_bins" and tuple(ratios) != DEFAULT_COMP_SUFF_RATIOS:
        raise ValueError("Official ALTI legacy aggregation requires the five official ratios")
    counts = [0] + [math.ceil(len(positions) * float(r)) for r in ratios]
    order = token_order(list(scores), positions)

    metrics: Dict[str, float] = {}
    curves: Dict[str, Any] = {}
    for kind in ("comp", "suff"):
        raw = []
        for count in counts:
            sel = perturbation_ids(ids, order, count, kind)
            pred = float(model(input_ids=torch.tensor([sel], device=device)).logits.softmax(-1)[0, target_class].item())
            raw.append(pred)
        env = probability_envelope(raw, kind)
        drops = p0 - env
        legacy = float(drops[1:].sum() / 6.0)
        mean_bins = float(drops[1:].mean())
        metrics[kind] = legacy if aggregation == "official_legacy_bins" else mean_bins
        metrics[f"{kind}_official_legacy"] = legacy
        metrics[f"{kind}_mean_bins"] = mean_bins
        curves[kind] = {
            "raw_probability": raw,
            "envelope_probability": env.tolist(),
            "probability_drop": drops.tolist(),
        }

    # AOPC: mean probability drop over deletion bins (1..K) using raw (non-envelope) deletion curve
    raw_comp_drops = p0 - np.asarray(curves["comp"]["raw_probability"], dtype=np.float64)
    metrics["aopc"] = float(raw_comp_drops[1:].mean())
    return {"metrics": metrics, "curves": curves, "order": order, "p0": p0}


def compute_aopc(raw_deletion_probs: Sequence[float], p0: float) -> float:
    """Area Over the Perturbation Curve from raw deletion probabilities [p0, p1, ..., pK]."""
    arr = np.asarray(raw_deletion_probs, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float((float(p0) - arr[1:]).mean())


def paired_noninferiority_ci(
    candidate_vals: Sequence[float],
    reference_vals: Sequence[float],
    margin: float,
    higher_is_better: bool = True,
    seed: int = 42,
    repetitions: int = 2000,
) -> Dict[str, Any]:
    """Paired bootstrap CI and non-inferiority test (Section 8).

    For Comp (higher_is_better=True, margin=0.01):
      non-inferior if lower bound of (candidate - reference) CI >= -margin.
    For Suff (higher_is_better=False, margin=0.005):
      non-inferior if upper bound of (candidate - reference) CI <= +margin.
    """
    a = np.asarray(candidate_vals, dtype=np.float64)
    b = np.asarray(reference_vals, dtype=np.float64)
    if (a.shape != b.shape or a.ndim != 1 or a.size < 2
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Paired non-inferiority requires aligned arrays with >= 2 samples")
    diff = a - b
    ci_res = bootstrap_ci(diff.tolist(), seed=seed, repetitions=repetitions)
    if higher_is_better:
        passed = float(ci_res["ci_low"]) >= -float(margin)
    else:
        passed = float(ci_res["ci_high"]) <= float(margin)
    return {
        "n": int(a.size),
        "diff_mean": float(ci_res["mean"]),
        "ci_low": float(ci_res["ci_low"]),
        "ci_high": float(ci_res["ci_high"]),
        "margin": float(margin),
        "higher_is_better": bool(higher_is_better),
        "non_inferiority_passed": bool(passed),
    }
