"""Held-out common hidden-position intervention evaluation for Experiment B1.

Implements SSP_FEASIBILITY_PLAN_v1 Section 6:
  - Draws up to 32 unique non-empty content-position subsets U using fixed independent
    `seed=1042` (shared identically across Dense Full, SAE Full, Dense Top-32, SAE Top-32),
    covering singletons and ~10%, 25%, 50% joint replacements.
  - Replaces rows `t in U` of `h_10` with `h_10^0` and runs real BERT tail:
        d(U) = m(x) - q(F(h_10^{U <- 0}))
  - Compares against total position Shapley prediction (including reconstruction error and
    screening remainder at positions `t in U`):
        d_hat(U) = sum_{t in U} sum_{i : pos(i) == t} R_i
  - Reports joint MAE (primary metric), overall MAE, singleton MAE, NAE, Spearman, sign
    agreement, plus diagnostic feature-only prediction `d_hat_feature_only(U)`.
"""
from __future__ import annotations

import hashlib
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..decompx_feasibility.metrics_and_eval import compute_spearman
from .representations import PlayerSet


def _sample_specific_seed(base_seed: int, sample_id: Any) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}::{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**31 - 1)


def sample_content_position_subsets(
    content_positions: Sequence[int],
    sample_id: Any,
    seed: int = 1042,
    max_subsets: int = 32,
    max_singletons: int = 8,
    joint_ratios: Sequence[float] = (0.10, 0.25, 0.50),
) -> List[Dict[str, Any]]:
    """Sample up to `max_subsets` unique non-empty subsets of `content_positions` deterministically."""
    c_pos = sorted({int(p) for p in content_positions})
    c_len = len(c_pos)
    if c_len == 0 or max_subsets <= 0:
        return []

    rng = np.random.default_rng(_sample_specific_seed(seed, sample_id))
    chosen: List[Dict[str, Any]] = []
    seen: set[Tuple[int, ...]] = set()

    def _try_add(subset: Tuple[int, ...], bucket: str) -> bool:
        if not subset or subset in seen or len(chosen) >= int(max_subsets):
            return False
        seen.add(subset)
        chosen.append(
            {
                "positions": list(subset),
                "size": len(subset),
                "kind": "single" if len(subset) == 1 else "joint",
                "bucket": bucket,
            }
        )
        return True

    # If total possible subsets 2^C - 1 <= max_subsets, enumerate all deterministically
    if c_len <= 10 and ((1 << c_len) - 1) <= int(max_subsets):
        for p in c_pos:
            _try_add((p,), "single")
        for sz in range(2, c_len + 1):
            for comb in combinations(c_pos, sz):
                _try_add(tuple(comb), f"exact_size_{sz}")
        return chosen

    # 1. Singletons
    take_single = min(c_len, int(max_singletons), int(max_subsets))
    single_order = rng.permutation(c_len)[:take_single].tolist()
    for idx in single_order:
        _try_add((c_pos[int(idx)],), "single")

    if c_len < 2 or len(chosen) >= int(max_subsets):
        return chosen

    # 2. Joint subsets targeting ~10%, 25%, 50% of content length
    target_Buckets: List[Tuple[int, str]] = []
    for r in joint_ratios:
        sz = max(2, min(c_len, int(round(float(r) * c_len))))
        target_Buckets.append((sz, f"ratio_{int(round(float(r) * 100))}pct"))

    # Round-robin random sampling across target joint sizes
    max_attempts = 600
    attempts = 0
    b_ptr = 0
    while len(chosen) < int(max_subsets) and attempts < max_attempts:
        sz, b_name = target_Buckets[b_ptr % len(target_Buckets)]
        b_ptr += 1
        attempts += 1
        picked = tuple(sorted(int(c_pos[i]) for i in rng.choice(c_len, size=sz, replace=False).tolist()))
        _try_add(picked, b_name)

    # 3. Fill any remaining quota across all joint sizes 2..C if small C exhausted target ratios
    if len(chosen) < int(max_subsets):
        other_sizes = [sz for sz in range(2, c_len + 1)]
        rng.shuffle(other_sizes)
        for sz in other_sizes:
            if len(chosen) >= int(max_subsets):
                break
            if c_len <= 14:
                all_combs = list(combinations(c_pos, sz))
                for idx in rng.permutation(len(all_combs)).tolist():
                    _try_add(tuple(all_combs[int(idx)]), f"fill_size_{sz}")
                    if len(chosen) >= int(max_subsets):
                        break
            else:
                for _ in range(64):
                    picked = tuple(sorted(int(c_pos[i]) for i in rng.choice(c_len, size=sz, replace=False).tolist()))
                    _try_add(picked, f"fill_size_{sz}")
                    if len(chosen) >= int(max_subsets):
                        break

    return chosen


def compute_true_position_intervention_effects(
    h_orig: torch.Tensor,
    h_ref: torch.Tensor,
    original_margin: float,
    subsets: Sequence[Dict[str, Any]],
    batch_margin_fn: Callable[[torch.Tensor], torch.Tensor],
    batch_size: int = 64,
) -> List[Dict[str, Any]]:
    """Compute true intervention drop `d(U) = m(x) - q(F(h_10^{U <- 0}))` once per sample."""
    if not subsets:
        return []
    n_sets = len(subsets)
    device, dtype = h_orig.device, h_orig.dtype
    intervened_margins: List[float] = []

    step = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, n_sets, step):
            chunk = subsets[start : min(n_sets, start + step)]
            b = len(chunk)
            batch_h = h_orig.unsqueeze(0).repeat(b, 1, 1).to(dtype=dtype)
            for r_idx, item in enumerate(chunk):
                pos_idx = torch.tensor(item["positions"], device=device, dtype=torch.long)
                batch_h[r_idx, pos_idx, :] = h_ref.index_select(0, pos_idx).to(dtype=dtype)
            m_vals = batch_margin_fn(batch_h).reshape(-1).to(torch.float64).detach().cpu().tolist()
            intervened_margins.extend(float(v) for v in m_vals)

    results: List[Dict[str, Any]] = []
    for item, m_int in zip(subsets, intervened_margins):
        results.append(
            {
                **item,
                "intervened_margin": float(m_int),
                "true_effect": float(original_margin) - float(m_int),
            }
        )
    return results


def _subset_error_metrics(
    true_vals: Sequence[float],
    pred_vals: Sequence[float],
    eps: float = 1e-8,
) -> Dict[str, Optional[float]]:
    if not true_vals:
        return {
            "count": 0,
            "mae": None,
            "nae": None,
            "spearman": None,
            "sign_agreement": None,
            "mean_abs_true_effect": None,
        }
    d_true = np.asarray(true_vals, dtype=np.float64)
    d_hat = np.asarray(pred_vals, dtype=np.float64)
    abs_err = np.abs(d_true - d_hat)
    denom = float(np.abs(d_true).sum())

    if d_true.size >= 2 and np.ptp(d_true) > 1e-12 and np.ptp(d_hat) > 1e-12:
        rho: Optional[float] = float(compute_spearman(d_true.tolist(), d_hat.tolist()))
    else:
        rho = None

    # Sign agreement on non-negligible true effects (or exact sign match)
    nonzero_mask = np.abs(d_true) > 1e-12
    if bool(nonzero_mask.any()):
        sign_agree: Optional[float] = float(
            np.mean(np.sign(d_true[nonzero_mask]) == np.sign(d_hat[nonzero_mask]))
        )
    else:
        sign_agree = None

    return {
        "count": int(d_true.size),
        "mae": float(abs_err.mean()),
        "nae": float(abs_err.sum() / (denom + float(eps))),
        "spearman": rho,
        "sign_agreement": sign_agree,
        "mean_abs_true_effect": float(np.abs(d_true).mean()),
    }


def evaluate_common_position_interventions(
    player_set: PlayerSet,
    phi_cpu: torch.Tensor,
    true_interventions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare method Shapley position sums `d_hat(U)` against shared true effects `d(U)`."""
    phi64 = phi_cpu.detach().cpu().to(torch.float64).numpy()
    pos_np = player_set.positions.detach().cpu().to(torch.int64).numpy()
    codes_np = player_set.type_codes.detach().cpu().to(torch.int64).numpy()

    T = player_set.seq_len
    pos_total_contrib = np.zeros(T, dtype=np.float64)
    pos_feat_contrib = np.zeros(T, dtype=np.float64)
    pos_err_contrib = np.zeros(T, dtype=np.float64)
    pos_rem_contrib = np.zeros(T, dtype=np.float64)

    if phi64.size > 0:
        np.add.at(pos_total_contrib, pos_np, phi64)
        feat_m = codes_np == 0
        err_m = codes_np == 1
        rem_m = codes_np == 2
        if bool(feat_m.any()):
            np.add.at(pos_feat_contrib, pos_np[feat_m], phi64[feat_m])
        if bool(err_m.any()):
            np.add.at(pos_err_contrib, pos_np[err_m], phi64[err_m])
        if bool(rem_m.any()):
            np.add.at(pos_rem_contrib, pos_np[rem_m], phi64[rem_m])

    subset_records: List[Dict[str, Any]] = []
    all_true, all_pred, all_pred_feat = [], [], []
    joint_true, joint_pred, joint_pred_feat = [], [], []
    single_true, single_pred, single_pred_feat = [], [], []

    for item in true_interventions:
        u = item["positions"]
        d_true = float(item["true_effect"])
        d_hat = float(pos_total_contrib[u].sum())
        d_hat_feat = float(pos_feat_contrib[u].sum())
        err_val = abs(d_true - d_hat)

        all_true.append(d_true)
        all_pred.append(d_hat)
        all_pred_feat.append(d_hat_feat)
        if item["kind"] == "joint":
            joint_true.append(d_true)
            joint_pred.append(d_hat)
            joint_pred_feat.append(d_hat_feat)
        else:
            single_true.append(d_true)
            single_pred.append(d_hat)
            single_pred_feat.append(d_hat_feat)

        subset_records.append(
            {
                "positions": u,
                "size": item["size"],
                "kind": item["kind"],
                "bucket": item["bucket"],
                "intervened_margin": float(item["intervened_margin"]),
                "true_effect": d_true,
                "predicted_effect": d_hat,
                "predicted_effect_feature_only": d_hat_feat,
                "abs_error": err_val,
            }
        )

    return {
        "ranking_eligible": not player_set.cls_only,
        "joint_metrics": _subset_error_metrics(joint_true, joint_pred),
        "single_metrics": _subset_error_metrics(single_true, single_pred),
        "all_metrics": _subset_error_metrics(all_true, all_pred),
        "joint_feature_only_diagnostic": _subset_error_metrics(joint_true, joint_pred_feat),
        "per_position_contributions": {
            "total": pos_total_contrib.tolist(),
            "feature": pos_feat_contrib.tolist(),
            "reconstruction_error": pos_err_contrib.tolist(),
            "screening_remainder": pos_rem_contrib.tolist(),
        },
        "subsets": subset_records,
    }
