"""Feasibility study package for OP-SAE + DecompX input token attribution.

This package is strictly additive and never modifies existing SFC-ALTI modules,
BERT weights, or pre-trained TopK SAE checkpoints.

Experiments:
  - Exp 0 (decompx_baseline_v1): Faithful DecompX reproduction + backward equivalence audit.
  - Exp 1 (decompx_sae_projection_v1): SAE subspace compression of per-token contribution vectors.
  - Exp 2 (decompx_lowrank_efficiency_v1): Factored low-rank FFN propagation & GPU benchmarking.
  - Exp 3 (decompx_orth_diagnosis_v1): Multi-layer spectral & geometric stability diagnosis.
"""

from .decompx_core import (
    DecompXConfig,
    DecompXResult,
    FiniteDiffOVQKInterface,
    check_backward_equivalence,
    decompx_equivalent_backward,
    decompx_forward,
)
from .sae_subspace import (
    SUBSPACE_METHODS,
    SubspaceOperator,
    apply_subspace_to_contributions,
    build_subspace_operator,
    extract_active_sae_subspace,
    load_existing_topk_saes,
    verify_sae_hook_alignment,
)
from .compression_analysis import (
    evaluate_layer_compression,
    summarize_compression_records,
)
from .lowrank_propagation import (
    analyze_hook_to_hook_complexity,
    dense_ffn_decomp_step,
    lowrank_input_ffn_decomp_step,
    verify_lowrank_ffn_equivalence,
)
from .complexity_and_profiler import (
    benchmark_lowrank_efficiency,
    compute_theoretical_complexity,
    estimate_breakeven_length,
)
from .orth_diagnosis import (
    ORTH_DIAG_METHODS,
    composite_spectral_norm_power_iter,
    diagnose_multilayer_propagation,
)
from .metrics_and_eval import (
    compute_aopc,
    compute_comp_suff_single,
    compute_nae,
    compute_spearman,
    paired_noninferiority_ci,
)

__all__ = [
    "DecompXConfig",
    "DecompXResult",
    "FiniteDiffOVQKInterface",
    "check_backward_equivalence",
    "decompx_equivalent_backward",
    "decompx_forward",
    "SUBSPACE_METHODS",
    "SubspaceOperator",
    "apply_subspace_to_contributions",
    "build_subspace_operator",
    "extract_active_sae_subspace",
    "load_existing_topk_saes",
    "verify_sae_hook_alignment",
    "evaluate_layer_compression",
    "summarize_compression_records",
    "analyze_hook_to_hook_complexity",
    "dense_ffn_decomp_step",
    "lowrank_input_ffn_decomp_step",
    "verify_lowrank_ffn_equivalence",
    "benchmark_lowrank_efficiency",
    "compute_theoretical_complexity",
    "estimate_breakeven_length",
    "ORTH_DIAG_METHODS",
    "composite_spectral_norm_power_iter",
    "diagnose_multilayer_propagation",
    "compute_aopc",
    "compute_comp_suff_single",
    "compute_nae",
    "compute_spearman",
    "paired_noninferiority_ci",
]
