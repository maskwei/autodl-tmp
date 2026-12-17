"""Auditable Shapley arithmetic for Note 45.

For the fixed local game v and frozen proxy c, define
    r(S) = v(S) - v(empty) - sum_{i in S} c_i
    b = r(N) / M
    e(S) = r(S) - |S| b.
Since e(empty)=e(N)=0, Shapley linearity gives phi(v)=c+b+phi(e).
For a size-k subset sampled with q(k) and then uniformly without replacement,
    X_i(S) = e(S)/q(k) * (1[i in S]/k - 1[i not in S]/(M-k)).
Taking expectations over the included and excluded cases yields phi_i(e).
Each X sums to zero; this is only an efficiency check, not evidence of accuracy.
Complement mode averages X(S) and X(N\\S), with the complement's own size.
Because q(k)=q(M-k), both terms have the same residual-Shapley expectation.
This is a project-specific combination, not the original SVARM, Adalina,
OddSHAP, or regression-adjusted Monte Carlo algorithm.
"""
from __future__ import annotations

import math
import numpy as np
import torch


def size_distribution(m: int) -> np.ndarray:
    """Normalized q(k), k=1..M-1, proportional to 1/sqrt(k*(M-k))."""
    if m < 2:
        raise ValueError("q is defined for M>=2")
    k = np.arange(1, m, dtype=np.float64)
    q = 1.0 / np.sqrt(k * (m - k))
    q /= q.sum()
    if not np.isfinite(q).all() or abs(q.sum() - 1) > 1e-12:
        raise FloatingPointError("Invalid size distribution")
    return q


def permutation_orders(m: int, p: int, seed: int, antithetic: bool = False) -> torch.Tensor:
    """CPU randperm stream matching Note 43 for independent permutations.

    P=2 antithetic is one random order and its reverse; P=4 is two such pairs.
    Reverse permutations are unrelated to M2 complement-coalition sampling.
    """
    if p < 1 or m < 0 or (antithetic and p % 2):
        raise ValueError("Invalid permutation request")
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    rows = []
    while len(rows) < p:
        order = torch.randperm(m, generator=rng)
        rows.append(order)
        if antithetic:
            rows.append(order.flip(0))
    return torch.stack(rows) if m else torch.empty((p, 0), dtype=torch.long)


def values_to_array(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite one-dimensional coalition values")
    return values


def shapley_from_values(values) -> np.ndarray:
    """Exact Shapley values from v indexed by bit mask, including both endpoints."""
    values = values_to_array(values)
    m = int(round(math.log2(len(values)))) if len(values) else -1
    if len(values) != 1 << m or m > 20:
        raise ValueError("Exact enumeration expects 2^M values with M<=20")
    phi = np.zeros(m, dtype=np.float64)
    fact = [math.factorial(i) for i in range(m + 1)]
    for i in range(m):
        bit = 1 << i
        for mask in range(len(values)):
            if mask & bit:
                continue
            k = mask.bit_count()
            weight = fact[k] * fact[m - k - 1] / fact[m]
            phi[i] += weight * (values[mask | bit] - values[mask])
    return phi


def exact_shapley(value, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate a small fixed game; callers must label real subsets as subgames."""
    if not 0 <= m <= 20:
        raise ValueError("Exact calibration supports M=0..20")
    values = np.empty(1 << m, dtype=np.float64)
    for mask in range(len(values)):
        indices = [i for i in range(m) if mask & (1 << i)]
        values[mask] = float(value(indices))
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite exact game")
    return shapley_from_values(values), values


def residual_correction(values, c) -> tuple[np.ndarray, float, np.ndarray]:
    """Return r, b and e for every bitmask coalition."""
    values = values_to_array(values)
    m = int(round(math.log2(len(values))))
    c = values_to_array(c)
    if len(c) != m:
        raise ValueError("Proxy dimension mismatch")
    r = np.empty_like(values)
    sizes = np.empty(len(values), dtype=np.int64)
    for mask in range(len(values)):
        indices = [i for i in range(m) if mask & (1 << i)]
        sizes[mask] = len(indices)
        r[mask] = values[mask] - values[0] - c[indices].sum()
    b = float(r[-1] / m) if m else 0.0
    e = r - sizes * b
    if m and (abs(e[0]) > 1e-10 or abs(e[-1]) > 1e-10):
        raise FloatingPointError("Residual endpoints must vanish")
    return r, b, e


def subset_term(e_value: float, mask: int, m: int, q: np.ndarray) -> np.ndarray:
    """Evaluate X(S) for one nonempty, nonfull bitmask coalition."""
    k = mask.bit_count()
    if not 0 < k < m:
        raise ValueError("X excludes empty and full endpoints")
    members = np.array([(mask >> i) & 1 for i in range(m)], dtype=np.float64)
    return e_value * (members / k - (1.0 - members) / (m - k)) / q[k - 1]


def exact_subset_expectation(values, c) -> np.ndarray:
    """Exact q-weighted expectation of X, equal to the residual Shapley value."""
    values = values_to_array(values)
    m = int(round(math.log2(len(values))))
    if m < 2:
        return np.zeros(m, dtype=np.float64)
    _, _, e = residual_correction(values, c)
    q = size_distribution(m)
    out = np.zeros(m, dtype=np.float64)
    for mask in range(1, len(values) - 1):
        k = mask.bit_count()
        probability = q[k - 1] / math.comb(m, k)
        out += probability * subset_term(e[mask], mask, m, q)
    return out


def exact_m2(values, c) -> np.ndarray:
    """Exact counterpart of the M2 formula, useful for tests and small games."""
    values = values_to_array(values)
    m = int(round(math.log2(len(values))))
    c = values_to_array(c)
    if len(c) != m:
        raise ValueError("Proxy dimension mismatch")
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    if m == 1:
        return np.array([values[1] - values[0]], dtype=np.float64)
    _, b, _ = residual_correction(values, c)
    return c + b + exact_subset_expectation(values, c)


def permutation_estimate(value, m: int, p: int, seed: int, antithetic: bool = False):
    """Small-game M0 reference; GPU experiments use the historical streaming kernel."""
    orders = permutation_orders(m, p, seed, antithetic).numpy()
    samples = np.empty((p, m), dtype=np.float64)
    for row, order in enumerate(orders):
        coalition = []
        previous = float(value(coalition))
        for i in order:
            coalition.append(int(i))
            current = float(value(coalition))
            samples[row, i] = current - previous
            previous = current
        if m == 0:
            samples[row] = []
    return samples.mean(0), samples, orders


def comparison_metrics(estimate, reference) -> dict:
    """Feature/error metrics; a high R^2 alone is never a pass criterion."""
    estimate, reference = values_to_array(estimate), values_to_array(reference)
    if estimate.shape != reference.shape:
        raise ValueError("Credit vectors are not aligned")
    diff = estimate - reference
    den = float(np.linalg.norm(reference))
    rel_l2 = float(np.linalg.norm(diff) / den) if den else float(np.linalg.norm(diff))
    cosine = None
    if den and np.linalg.norm(estimate):
        cosine = float(np.dot(estimate, reference) / (np.linalg.norm(estimate) * den))
    if len(estimate) > 1 and np.ptp(estimate) and np.ptp(reference):
        from scipy.stats import spearmanr
        spearman = float(spearmanr(estimate, reference).statistic)
    else:
        spearman = None
    k = max(1, math.ceil(len(estimate) * .1)) if len(estimate) else 0
    left = set(np.argsort(-np.abs(estimate), kind="stable")[:k].tolist())
    right = set(np.argsort(-np.abs(reference), kind="stable")[:k].tolist())
    return dict(relative_l2=rel_l2, cosine=cosine, spearman=spearman,
                top10_overlap=(len(left & right) / k if k else None),
                mae=float(np.mean(np.abs(diff))) if len(diff) else 0.0,
                max_abs=float(np.max(np.abs(diff))) if len(diff) else 0.0)
