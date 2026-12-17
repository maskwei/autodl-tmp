"""Note 45 Fast SSP: low-budget permutation, local gradient/IG4 proxy, and the
project-specific shared-coalition residual estimator (M2).

This package is strictly additive.  It never writes into Note 40-44 result
directories, never modifies existing models/SAE weights/configs, and keeps the
formal experiment switches (RUN, CONFIRM_FULL) defaulted off.
"""
from .methods import (
    MethodSpec,
    M0_REFERENCE,
    M0_LOW_BUDGET,
    M1_METHODS,
    M2_PRIMARY,
    DEFAULT_LOCAL_METHODS,
    DEFAULT_PILOT_METHODS,
    method,
    m2,
    validate_methods,
)
from .config import FastConfig, STAGES, load_assets
from .estimators import (
    size_distribution,
    permutation_orders,
    shapley_from_values,
    exact_shapley,
    residual_correction,
    subset_term,
    exact_subset_expectation,
    exact_m2,
    permutation_estimate,
    comparison_metrics,
)
from .sampling import (
    M2Result,
    size_distribution_tensor,
    sample_size_sequence,
    run_m2,
    grad_proxy,
)

__all__ = [
    "MethodSpec",
    "M0_REFERENCE",
    "M0_LOW_BUDGET",
    "M1_METHODS",
    "M2_PRIMARY",
    "DEFAULT_LOCAL_METHODS",
    "DEFAULT_PILOT_METHODS",
    "method",
    "m2",
    "validate_methods",
    "FastConfig",
    "STAGES",
    "load_assets",
    "size_distribution",
    "permutation_orders",
    "shapley_from_values",
    "exact_shapley",
    "residual_correction",
    "subset_term",
    "exact_subset_expectation",
    "exact_m2",
    "permutation_estimate",
    "comparison_metrics",
    "M2Result",
    "size_distribution_tensor",
    "sample_size_sequence",
    "run_m2",
    "grad_proxy",
]
