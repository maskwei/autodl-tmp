"""CPU-only identities, split integrity, paired cluster statistics and decisions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(safe_json(value), sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def node_id(submodule, layer, position, feature_id):
    return f"{submodule}|layer={int(layer)}|pos={int(position)}|feature={int(feature_id)}"


def pair_id(example):
    """Ignore orientation and answer choice: both prompts belong to one cluster."""
    return digest(sorted(" ".join(example[k].split())
                         for k in ("clean_prefix", "patch_prefix")))[:24]


def verify_splits(splits, old_prompts):
    seen_ids, seen_prompts, seen_clusters = set(), set(old_prompts), set()
    for split, examples in splits.items():
        ids = [e["sample_id"] for e in examples]
        prompts = {e[k] for e in examples for k in ("clean_prefix", "patch_prefix")}
        clusters = {e["cluster_id"] for e in examples}
        if len(ids) != len(set(ids)) or seen_ids.intersection(ids):
            raise ValueError(f"Duplicate sample identity in {split}")
        if seen_prompts.intersection(prompts) or seen_clusters.intersection(clusters):
            raise ValueError(f"Prompt/subject leakage into {split}")
        for e in examples:
            if e["cluster_id"] != pair_id(e):
                raise ValueError("Cluster identity does not match prompt pair")
        seen_ids.update(ids)
        seen_prompts.update(prompts)
        seen_clusters.update(clusters)
    return True


def seeded_rng(seed, key):
    return np.random.default_rng([int(seed), int(digest(key)[:8], 16)])


def cluster_values(values, clusters):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) != len(clusters) or not np.isfinite(values).all():
        raise ValueError("Expected finite, equally sized paired observations")
    labels = sorted(set(clusters))
    if len(labels) < 2:
        raise ValueError("At least two independent subject clusters are required")
    groups = [values[np.asarray(clusters) == k] for k in labels]
    # The experiment gives each subject the same two orientations. Refuse silent
    # weighting changes if rows were dropped, duplicated or selectively filtered.
    if len({len(g) for g in groups}) != 1:
        raise ValueError("Unequal cluster sizes; possible missing/duplicate rows")
    return np.array([g.mean() for g in groups])


def cluster_statistics(values, clusters, *, seed, key, repeats=5000):
    values = np.asarray(values, dtype=float)
    means = cluster_values(values, clusters)
    rng = seeded_rng(seed, [key, "bootstrap"])
    draws = means[rng.integers(0, len(means), size=(repeats, len(means)))].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    signs = seeded_rng(seed, [key, "sign_flip"]).choice(
        [-1.0, 1.0], size=(repeats, len(means)))
    null = (signs * means).mean(1)
    observed = abs(means.mean())
    p = (1 + np.sum(np.abs(null) >= observed - 1e-14)) / (repeats + 1)
    return dict(n_samples=len(values), n_clusters=len(means),
                mean=float(values.mean()), std=float(values.std(ddof=1)),
                ci_low=float(lo), ci_high=float(hi), p_value=float(p))


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid multiple-testing family")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


def direction_metrics(values, expected_direction, epsilon):
    v = np.asarray(values, dtype=float)
    changed = np.abs(v) > epsilon
    observed_sign = np.sign(v.mean())
    return dict(
        expected_direction=int(np.sign(expected_direction)),
        expected_direction_consistency=float(np.mean(v * expected_direction > epsilon))
        if expected_direction else None,
        observed_direction_consistency=float(np.mean(v * observed_sign > epsilon)),
        direction_consistency_among_changed=float(np.mean(v[changed] * observed_sign > 0))
        if changed.any() else 0.0,
        changed_fraction=float(changed.mean()),
        positive_fraction=float(np.mean(v > epsilon)),
        negative_fraction=float(np.mean(v < -epsilon)),
        numerical_zero_fraction=float(np.mean(~changed)),
    )


def effect_gate(row, criteria):
    """Signed stable effects in either direction; IE agreement is not required."""
    return bool(
        (row["ci_low"] > 0 or row["ci_high"] < 0)
        and abs(row["mean_delta_margin"]) >= criteria["min_abs_mean_effect"]
        and row["q_value"] <= criteria["fdr"]
        and row["direction_consistency_among_changed"] >= criteria["min_direction_consistency"]
        and row["changed_fraction"] >= criteria["min_changed_fraction"]
    )


def safe_json(value):
    """Produce strict JSON, representing unavailable numeric estimates as null."""
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value
