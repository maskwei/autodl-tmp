"""Sparse Shapley Propagation (SSP) Stage S0 & S1 Feasibility Package.

Implements exact local BERT forward segments, unified dual-reference increment games
(Dense Full, SAE Full, Dense Top-32, SAE Top-32), Exact & GPU-chunked Permutation
Shapley estimators, held-out common-position L10 intervention evaluation, S0 correctness
verification gates, and S1 GPU runtime/memory profiling.
"""
from __future__ import annotations

from .assets import (
    SSP_SCHEMA_VERSION,
    LoadedSSPAssets,
    asset_resource_fingerprint,
    build_mask_reference_batch,
    collect_execution_environment,
    compare_execution_environments,
    config_core_fingerprint,
    config_resolved_fingerprint,
    configure_strict_determinism,
    load_ssp_assets,
    load_ssp_config,
    resolve_effective_execution_params,
    sample_manifest_fingerprint,
    select_stratified_dev_samples,
    ssp_code_fingerprint,
    ssp_test_fingerprint,
    verify_ssp_assets,
)
from .interventions import (
    evaluate_common_position_interventions,
    sample_content_position_subsets,
)
from .local_forward import (
    capture_dual_layer_activations,
    compute_fixed_class_margin,
    compute_upstream_margin_gradient,
    forward_b1_from_hook,
    forward_hook_to_hook,
    forward_tail_from_last_hook_cls,
    forward_tail_from_last_hook_full,
    get_bert_extended_attention_mask,
)
from .profiler import (
    MethodTimingRecord,
    StageTimer,
    estimate_segment_forward_flops,
    run_gpu_warmup,
)
from .representations import (
    PLAYER_TYPE_ERROR,
    PLAYER_TYPE_FEATURE,
    PLAYER_TYPE_REMAINDER,
    S1_METHODS,
    Player,
    PlayerSet,
    build_player_set,
    reconstruct_hidden_from_coalition,
)
from .runner import (
    build_s1_summary,
    load_s1_summary_readonly,
    require_preflight_gate,
    require_s0_gate,
    resolve_ssp_run_dir,
    run_dir_write_lock,
    run_preflight_unit_tests,
    run_s0_stage,
    run_s1_stage,
    run_single_sample_trial,
    summarize_s1_run,
)
from .sanity import (
    EndpointVerificationError,
    run_all_s0_checks,
    verify_sample_endpoints_and_conservation,
)
from .shapley import (
    ExactShapleyResult,
    PermutationShapleyResult,
    compute_exact_unique_coalitions,
    deterministic_prefix_sum,
    exact_shapley,
    generate_nested_permutations,
    permutation_shapley,
)

__all__ = [
    "ExactShapleyResult",
    "LoadedSSPAssets",
    "MethodTimingRecord",
    "PLAYER_TYPE_ERROR",
    "PLAYER_TYPE_FEATURE",
    "PLAYER_TYPE_REMAINDER",
    "PermutationShapleyResult",
    "Player",
    "PlayerSet",
    "S1_METHODS",
    "StageTimer",
    "build_mask_reference_batch",
    "build_player_set",
    "capture_dual_layer_activations",
    "compute_fixed_class_margin",
    "compute_upstream_margin_gradient",
    "estimate_segment_forward_flops",
    "evaluate_common_position_interventions",
    "exact_shapley",
    "forward_b1_from_hook",
    "forward_hook_to_hook",
    "forward_tail_from_last_hook_cls",
    "forward_tail_from_last_hook_full",
    "generate_nested_permutations",
    "get_bert_extended_attention_mask",
    "load_ssp_assets",
    "load_ssp_config",
    "permutation_shapley",
    "reconstruct_hidden_from_coalition",
    "require_s0_gate",
    "resolve_ssp_run_dir",
    "run_all_s0_checks",
    "run_gpu_warmup",
    "run_s0_stage",
    "run_s1_stage",
    "sample_content_position_subsets",
    "select_stratified_dev_samples",
    "summarize_s1_run",
    "verify_ssp_assets",
]
