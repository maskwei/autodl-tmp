"""Cross-seed stability, sentence-level paired bootstrap, and fair paired speedup statistics (Section 17)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..decompx_feasibility.metrics_and_eval import compute_spearman


def symmetric_relative_l1(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray, eps: float = 1e-8) -> Optional[float]:
    """Compute symmetric relative L1: `2 ||x - y||_1 / (||x||_1 + ||y||_1 + eps)`."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size == 0 or a.shape != b.shape:
        return None
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        return None
    num = 2.0 * float(np.abs(a - b).sum())
    den = float(np.abs(a).sum() + np.abs(b).sum()) + float(eps)
    return float(num / den)


def safe_cosine(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> Optional[float]:
    """Cosine similarity returning None on empty, zero-norm, or non-finite vectors."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size == 0 or a.shape != b.shape:
        return None
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return None
    val = float(np.dot(a, b) / (na * nb))
    return max(-1.0, min(1.0, val))


def safe_spearman(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> Optional[float]:
    """Spearman rank correlation returning None on length < 2, constant, or non-finite vectors."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size < 2 or a.shape != b.shape:
        return None
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        return None
    if float(np.ptp(a)) <= 1e-12 or float(np.ptp(b)) <= 1e-12:
        return None
    val = float(compute_spearman(a.tolist(), b.tolist()))
    return val if math.isfinite(val) else None


def safe_topk_overlap(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray, k: int = 10) -> Optional[float]:
    """Top-K overlap by absolute magnitude returning None on empty or non-finite vectors."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size == 0 or a.shape != b.shape or int(k) <= 0:
        return None
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        return None
    kk = min(int(k), int(a.size))
    top_a = set(np.argsort(-np.abs(a), kind="mergesort")[:kk].tolist())
    top_b = set(np.argsort(-np.abs(b), kind="mergesort")[:kk].tolist())
    return float(len(top_a & top_b) / kk)


def compute_cross_seed_stability(
    vectors_by_sample_and_seed: Dict[str, Dict[int, np.ndarray]],
    *,
    seeds: Sequence[int] = (42, 43, 44),
    eps: float = 1e-8,
    topk: int = 10,
) -> Dict[str, Any]:
    """Compute within-sentence 3-pair median relative L1 / Spearman / Top-K overlap, then cross-sentence median."""
    seed_list = [int(s) for s in seeds]
    seed_pairs: List[Tuple[int, int]] = []
    for i in range(len(seed_list)):
        for j in range(i + 1, len(seed_list)):
            seed_pairs.append((seed_list[i], seed_list[j]))

    per_sample: Dict[str, Dict[str, Any]] = {}
    sample_rel_l1_medians: List[float] = []
    sample_spearman_medians: List[float] = []
    sample_topk_medians: List[float] = []
    excluded: List[Dict[str, Any]] = []

    for sample_id in sorted(vectors_by_sample_and_seed.keys()):
        s_map = vectors_by_sample_and_seed[sample_id]
        missing_seeds = [s for s in seed_list if s not in s_map]
        if missing_seeds:
            excluded.append({"sample_id": sample_id, "reason": f"missing_seeds:{missing_seeds}"})
            continue

        pair_l1s: List[float] = []
        pair_rhos: List[float] = []
        pair_topks: List[float] = []
        shape_err = False
        for s1, s2 in seed_pairs:
            v1 = np.asarray(s_map[s1], dtype=np.float64).reshape(-1)
            v2 = np.asarray(s_map[s2], dtype=np.float64).reshape(-1)
            if v1.shape != v2.shape:
                shape_err = True
                break
            rl1 = symmetric_relative_l1(v1, v2, eps=eps)
            if rl1 is not None:
                pair_l1s.append(rl1)
            rho = safe_spearman(v1, v2)
            if rho is not None:
                pair_rhos.append(rho)
            tk = safe_topk_overlap(v1, v2, k=topk)
            if tk is not None:
                pair_topks.append(tk)

        if shape_err or not pair_l1s:
            excluded.append(
                {
                    "sample_id": sample_id,
                    "reason": "shape_mismatch_across_seeds" if shape_err else "no_valid_finite_pairs",
                }
            )
            continue

        med_l1 = float(np.median(pair_l1s))
        med_rho = float(np.median(pair_rhos)) if pair_rhos else None
        med_tk = float(np.median(pair_topks)) if pair_topks else None
        sample_rel_l1_medians.append(med_l1)
        if med_rho is not None:
            sample_spearman_medians.append(med_rho)
        if med_tk is not None:
            sample_topk_medians.append(med_tk)

        per_sample[sample_id] = {
            "median_relative_l1": med_l1,
            "pair_relative_l1s": [float(x) for x in pair_l1s],
            "median_spearman": med_rho,
            "median_topk_overlap": med_tk,
        }

    return {
        "seeds": seed_list,
        "valid_sample_count": len(sample_rel_l1_medians),
        "excluded_sample_count": len(excluded),
        "excluded_details": excluded,
        "median_relative_l1": float(np.median(sample_rel_l1_medians)) if sample_rel_l1_medians else None,
        "mean_relative_l1": float(np.mean(sample_rel_l1_medians)) if sample_rel_l1_medians else None,
        "p90_relative_l1": float(np.percentile(sample_rel_l1_medians, 90)) if sample_rel_l1_medians else None,
        "median_spearman": float(np.median(sample_spearman_medians)) if sample_spearman_medians else None,
        "median_topk_overlap": float(np.median(sample_topk_medians)) if sample_topk_medians else None,
        "per_sample": per_sample,
    }


def paired_sentence_bootstrap(
    lhs_by_sample: Dict[str, Optional[float]],
    rhs_by_sample: Dict[str, Optional[float]],
    *,
    repetitions: int = 20000,
    seed: int = 42,
    lower_is_better: bool = True,
) -> Dict[str, Any]:
    """Sentence-level paired bootstrap on `diff = lhs - rhs` (never treats seeds or subsets as sentences)."""
    all_samples = sorted(set(lhs_by_sample.keys()) | set(rhs_by_sample.keys()))
    diffs: List[float] = []
    valid_ids: List[str] = []
    exclusion_reasons: Dict[str, str] = {}

    for sid in all_samples:
        lv = lhs_by_sample.get(sid)
        rv = rhs_by_sample.get(sid)
        if lv is None or rv is None:
            exclusion_reasons[sid] = "missing_lhs_or_rhs_value"
            continue
        lf, rf = float(lv), float(rv)
        if not (math.isfinite(lf) and math.isfinite(rf)):
            exclusion_reasons[sid] = "nonfinite_value"
            continue
        diffs.append(lf - rf)
        valid_ids.append(sid)

    n = len(diffs)
    if n == 0:
        return {
            "mean": None,
            "median": None,
            "p90": None,
            "paired_difference": None,
            "confidence_interval": [None, None],
            "win_count": 0,
            "valid_pair_count": 0,
            "excluded_pair_count": len(exclusion_reasons),
            "exclusion_reasons": exclusion_reasons,
            "repetitions": int(repetitions),
            "seed": int(seed),
            "note": "no_valid_pairs",
        }

    arr = np.asarray(diffs, dtype=np.float64)
    wins = int((arr < 0.0).sum()) if lower_is_better else int((arr > 0.0).sum())
    if n < 2:
        # Single-sample bootstrap produces a degenerate point interval; never treat as valid CI
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)),
            "paired_difference": float(arr.mean()),
            "confidence_interval": [None, None],
            "win_count": wins,
            "valid_pair_count": n,
            "excluded_pair_count": len(exclusion_reasons),
            "exclusion_reasons": exclusion_reasons,
            "per_sample_diff": {sid: float(d) for sid, d in zip(valid_ids, diffs)},
            "repetitions": int(repetitions),
            "seed": int(seed),
            "note": "insufficient_samples_for_bootstrap_n<2",
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(repetitions), n))
    boot_means = arr[idx].mean(axis=1)
    ci_low = float(np.quantile(boot_means, 0.025))
    ci_high = float(np.quantile(boot_means, 0.975))

    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "paired_difference": float(arr.mean()),
        "confidence_interval": [ci_low, ci_high],
        "win_count": wins,
        "valid_pair_count": n,
        "excluded_pair_count": len(exclusion_reasons),
        "exclusion_reasons": exclusion_reasons,
        "per_sample_diff": {sid: float(d) for sid, d in zip(valid_ids, diffs)},
        "repetitions": int(repetitions),
        "seed": int(seed),
    }


def paired_speedup_summary(
    lhs_wall_by_sample: Dict[str, Optional[float]],
    rhs_wall_by_sample: Dict[str, Optional[float]],
) -> Dict[str, Any]:
    """Compute paired speedup `rhs_wall / lhs_wall` strictly rejecting `<= 0` or non-finite timings."""
    all_samples = sorted(set(lhs_wall_by_sample.keys()) | set(rhs_wall_by_sample.keys()))
    ratios: List[float] = []
    valid_ids: List[str] = []
    exclusion_reasons: Dict[str, str] = {}

    for sid in all_samples:
        lv = lhs_wall_by_sample.get(sid)
        rv = rhs_wall_by_sample.get(sid)
        if lv is None or rv is None:
            exclusion_reasons[sid] = "missing_timing"
            continue
        lf, rf = float(lv), float(rv)
        if not (math.isfinite(lf) and math.isfinite(rf)):
            exclusion_reasons[sid] = "nonfinite_timing"
            continue
        if lf <= 0.0 or rf <= 0.0:
            exclusion_reasons[sid] = "nonpositive_timing_rejected"
            continue
        ratios.append(rf / lf)
        valid_ids.append(sid)

    n = len(ratios)
    if n == 0:
        return {
            "mean": None,
            "median": None,
            "p90": None,
            "paired_speedup": None,
            "win_count": 0,
            "valid_pair_count": 0,
            "excluded_pair_count": len(exclusion_reasons),
            "exclusion_reasons": exclusion_reasons,
            "per_sample_speedup": {},
        }

    arr = np.asarray(ratios, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "paired_speedup": float(np.median(arr)),
        "win_count": int((arr > 1.0).sum()),
        "valid_pair_count": n,
        "excluded_pair_count": len(exclusion_reasons),
        "exclusion_reasons": exclusion_reasons,
        "per_sample_speedup": {sid: float(r) for sid, r in zip(valid_ids, ratios)},
    }


__all__ = [
    "compute_cross_seed_stability",
    "paired_sentence_bootstrap",
    "paired_speedup_summary",
    "safe_cosine",
    "safe_spearman",
    "safe_topk_overlap",
    "symmetric_relative_l1",
]
