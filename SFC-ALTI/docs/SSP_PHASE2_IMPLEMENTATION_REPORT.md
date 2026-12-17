# SSP Phase 2 Implementation Report & Independent Audit Checklist

Status: **Code implemented & statically audited locally (Windows). Zero Python/pytest/Notebook/GPU executions were run locally. All runtime verification awaits AutoDL GPU execution.**

## 1. File Inventory

### New Files Created
| File | Responsibility |
|---|---|
| `configs/ssp_propagation_v2.yaml` | Phase 2 configuration (`schema_version: "2.1"`, `source_layer: 10`, `intermediate_layer: 11`, default `M_A=64, M_inner=32`, strict FP32/determinism) |
| `sfc_alti/ssp_propagation/__init__.py` | Public package exports |
| `sfc_alti/ssp_propagation/config.py` | Canonical method IDs, unified param resolver, strict CUDA runtime UUID binding (no `nvidia-smi` index guessing), fingerprints, strict JSON finite sanitizer |
| `sfc_alti/ssp_propagation/diagnostics.py` | Online `SmallDenominatorDiagnostics`, `TransientActivationDiagnostics`, `ResidualProjectionDiagnostics` |
| `sfc_alti/ssp_propagation/local_games.py` | `forward_l10_to_l11_cls` (default + verified `[CLS]`-query opt), `build_ssp2_player_bundle`, `build_top_layer_player_records`, `run_streaming_permutation_shapley` (Welford variance, OOM/timeout accounting) |
| `sfc_alti/ssp_propagation/intermediate.py` | `SAEIntermediateTarget`, `DenseIntermediateTarget`, `IdentityIntermediateTarget` |
| `sfc_alti/ssp_propagation/propagation.py` | `run_top_layer_A`, `run_direct_B1`, `run_propagated_B2`, `compute_explicit_edge_matrix_propagation` |
| `sfc_alti/ssp_propagation/exact.py` | Exact $2^n$ scalar & vector Shapley, 10-case FP64 synthetic suite, real small-game builder, MC calibration |
| `sfc_alti/ssp_propagation/stability.py` | Symmetric relative L1, within-sentence 3-pair median, cross-sentence median, sentence-level 20k paired bootstrap, non-positive-timing-rejecting paired speedup |
| `sfc_alti/ssp_propagation/evaluation.py` | Shared L10 intervention evaluation, same-space B2-vs-B1 alignment (forbids cross-space feature L1), H1/H4 decision gates |
| `sfc_alti/ssp_propagation/persistence.py` | Atomic strict JSON, exclusive directory lock, immutable `attempt_history/`, 1-to-1 ledger cross-check, strict `top_layer_cache/` & `shared_interventions/`, non-pickle `.npz` contributions |
| `sfc_alti/ssp_propagation/reporting.py` | Read-only snapshot builder, CSV/JSONL/summary/decision materializer, cross-run stability aggregator |
| `sfc_alti/ssp_propagation/runner.py` | Real subprocess `run_preflight_p0` (no mock callback), `run_p0_checks`, `select_ssp2_samples`, `run_ssp2_stage` (P1/P2/P3/P4) |
| `scripts/run_ssp_propagation.py` | CLI entrypoint (`check-assets`, `preflight`, `P0`, `P1`, `P2`, `P3`, `P4`, `view`, `rebuild-summary`) |
| `scripts/summarize_ssp_propagation.py` | Standalone read-only multi-run stability & Pareto aggregator |
| `tests/test_ssp_propagation.py` | 16 automated unit & regression tests covering Categories A–F |
| `notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb` | AutoDL-ready Chinese Notebook (`nbformat 4.5`, all `RUN_* = False` by default) |
| `docs/SSP_PHASE2_DESIGN.md` | Mathematical specification & limitations |
| `docs/SSP_PHASE2_RUNBOOK.md` | Upload checklist, CLI execution order, download list |
| `docs/SSP_PHASE2_IMPLEMENTATION_REPORT.md` | This report & audit checklist |

### Existing Files Modified
- **None.** Zero Phase 1 files, configs, weights, notebooks, or `results/ssp_feasibility_v1/` artifacts were modified.

## 2. Independent Audit Checklist (Function & Test Mapping)

| Requirement | Implementation Location | Test Coverage (`tests/test_ssp_propagation.py`) |
|---|---|---|
| 10-case FP64 Exact Shapley suite | `exact.py:run_synthetic_exact_calibration_suite` | `test_01_synthetic_exact_10_cases_fp64` |
| Nested permutation prefixes & telescoping | `local_games.py:run_streaming_permutation_shapley` | `test_02_nested_permutation_prefixes_and_telescoping` |
| Explicit edge matrix == scalarized `g(S)` | `propagation.py:compute_explicit_edge_matrix_propagation` | `test_03_explicit_edge_matrix_equals_scalarized_exact_and_mc` |
| Identity intermediate `B2_Identity == B1` | `intermediate.py:IdentityIntermediateTarget` | `test_04_identity_intermediate_matches_b1_exact` |
| Dual-support overlap & exact zero delta | `local_games.py:build_ssp2_player_bundle` | `test_05_sae_dual_support_overlap_and_exact_zero_delta` |
| Real L11 re-encoding & transient activations | `intermediate.py:SAEIntermediateTarget`, `diagnostics.py:TransientActivationDiagnostics` | `test_06_transient_activation_and_endpoint_equal_interior_change` |
| Vector residual projection & zero-error dummy check | `intermediate.py:SAEIntermediateTarget`, `diagnostics.py:ResidualProjectionDiagnostics` | `test_07_vector_residual_projection_orthogonal_and_zero_error` |
| Small denominator, cancellation & empty player set | `diagnostics.py:SmallDenominatorDiagnostics`, `local_games.py:run_streaming_permutation_shapley` | `test_08_small_denominator_cancellation_and_empty_player_set` |
| Identity SAE == Dense & cross-space L1 guard | `intermediate.py`, `evaluation.py:compare_b2_vs_b1_same_space` | `test_09_identity_sae_matches_dense_and_forbids_cross_space_feature_compare` |
| `[CLS]`-query opt, padding mask & fixed margin | `local_games.py:forward_l10_to_l11_cls`, `forward_cls_attention_only` | `test_10_cls_query_opt_and_padding_mask_equivalence` |
| Strict JSON rejects NaN/Inf | `config.py:sanitize_json_strict`, `persistence.py:write_json_atomic_strict` | `test_11_strict_json_rejects_nonfinite` |
| Immutable attempt history, 65+30+5=100s budget & ledger check | `persistence.py:SSP2RunStore` | `test_12_attempt_history_immutability_budget_and_ledger_cross_checks` |
| Cache cross-sample swap rejection | `persistence.py:load_shared_interventions_strict`, `load_top_layer_cache_strict` | `test_13_top_layer_and_shared_intervention_cache_reject_cross_sample_swap` |
| Read-only view never creates dir & non-pickle `.npz` | `reporting.py:build_single_run_snapshot`, `persistence.py:save_player_contributions_npz` | `test_14_readonly_view_never_creates_dir_and_npz_roundtrip` |
| OOM fallback & timeout budget classification | `local_games.py:run_streaming_permutation_shapley` | `test_15_oom_fallback_and_timeout_budget_classification` |
| Stability, bootstrap, non-positive timing rejection & H1/H4 | `stability.py`, `evaluation.py:evaluate_phase2_decision_criteria` | `test_16_stability_bootstrap_and_speedup_edge_cases` |

## 3. Verification Status Boundary
- **Implemented**: All Phase 2 modules, CLI scripts, YAML config, 16 unit tests, Notebook 40, and docs.
- **Locally Verified (Static Only)**: JSON validity of Notebook 40, YAML structure, import/symbol cross-check, zero mutations to Phase 1 files.
- **Written But NOT Executed Locally**: All 16 unit tests in `tests/test_ssp_propagation.py`, `preflight`, `P0`, `P1`, `P2`, `P3`, and Notebook 40.
- **Awaiting AutoDL Execution**: Real RTX 4090 D CUDA strict-determinism run, real BERT + `topk_k64_x16` L10/L11 P0 checks, P1 single-sample diagnosis, P2 8-sample pilot, and P3 multi-seed stability grid.
