# QK diagnostic: sanity checks

Rows: 10 development rows; model-level checks on the first 3, float64 finite differences on the first 2, float64 small-alpha convergence on all sanity rows.

| check | observed | limit | passed |
|---|---|---|---|
| frozen / restored chains vs real model at every freezing point (max) | 1.08e-04 | 0.001 | yes |
| forward value: every restore subset and E(γov,γqk) vs frozen chain (max abs) | 0.00e+00 | exactly 0 | yes |
| Restore-All gradient vs real-model gradient, EVERY integration point, 3 baselines (max rel) | 4.31e-06 | 0.0001 | yes |
| Restore-All / Restore-OV vs Real-OV+QK / Real-OV at the clean point (max rel) | 3.35e-06 / 3.09e-06 | 0.0001 | yes |
| reductions: M6, M5, M6+QK (qk_path), IFP-16 (max rel) | 3.23e-07 | 1e-05 | yes |
| token_sources cross-check, concept root (max rel) | 3.31e-05 | 0.0001 | yes |
| routing reductions E(g,g) = chain(g)+QK, E without QK = OV(γov), float64 (max rel) | 2.49e-15 | 1e-06 | yes |
| same routing reductions, float32 (rounding diagnostic, max rel) | 1.03e-06 | descriptive | — |
| splice conservation <g,h> = features + bias + error (max rel) | 1.21e-07 | 0.0001 | yes |
| float64 surrogate: FD (best eps) and surrogate = stop-gradient gradient (max) | 4.21e-08 | 0.0001 | yes |
| small α (float64): rel. error of E/α vs real scores at α = 1e-4, and decreasing from 1e-2 | see below | 0.05 | yes |
| α = 1 effects vs the saved qk_path_v1 mechanism rows (max abs) | 6.20e-06 | 0.001 | yes |
| finite | True | true | yes |
| official evaluator on every row | | all rows | yes |

**Sanity passed: True**

## Small-α convergence (float64): Σ|E/α − score| / Σ|score| over content tokens

| row | root | quantity | α=0.0001 | α=0.001 | α=0.01 | α=0.1 |
|---|---|---|---|---|---|---|
| sst2:token_dev:329 | concept | live → Real-OV+QK | 2.3e-04 | 2.3e-03 | 2.3e-02 | 2.1e-01 |
| sst2:token_dev:329 | concept | pinned → Real-OV | 1.0e-04 | 1.0e-03 | 1.1e-02 | 1.2e-01 |
| sst2:token_dev:329 | concept | QK (pinned) → Real-QK | 2.3e-04 | 2.3e-03 | 2.3e-02 | 2.0e-01 |
| sst2:token_dev:329 | concept | QK (pattern) → Real-QK | 1.8e-04 | 1.8e-03 | 1.8e-02 | 1.6e-01 |
| sst2:token_dev:329 | margin | live → Real-OV+QK | 2.6e-04 | 2.6e-03 | 2.6e-02 | 2.4e-01 |
| sst2:token_dev:329 | margin | pinned → Real-OV | 1.0e-04 | 1.0e-03 | 1.1e-02 | 1.2e-01 |
| sst2:token_dev:329 | margin | QK (pinned) → Real-QK | 2.8e-04 | 2.8e-03 | 2.8e-02 | 2.5e-01 |
| sst2:token_dev:329 | margin | QK (pattern) → Real-QK | 2.3e-04 | 2.3e-03 | 2.3e-02 | 2.1e-01 |
| sst2:token_dev:330 | concept | live → Real-OV+QK | 1.2e-04 | 1.2e-03 | 1.3e-02 | 1.4e-01 |
| sst2:token_dev:330 | concept | pinned → Real-OV | 8.0e-05 | 8.0e-04 | 8.0e-03 | 9.0e-02 |
| sst2:token_dev:330 | concept | QK (pinned) → Real-QK | 1.3e-04 | 1.3e-03 | 1.3e-02 | 1.4e-01 |
| sst2:token_dev:330 | concept | QK (pattern) → Real-QK | 1.3e-04 | 1.3e-03 | 1.3e-02 | 1.3e-01 |
| sst2:token_dev:330 | margin | live → Real-OV+QK | 1.2e-04 | 1.2e-03 | 1.3e-02 | 1.4e-01 |
| sst2:token_dev:330 | margin | pinned → Real-OV | 8.0e-05 | 8.0e-04 | 8.1e-03 | 9.1e-02 |
| sst2:token_dev:330 | margin | QK (pinned) → Real-QK | 1.4e-04 | 1.4e-03 | 1.4e-02 | 1.6e-01 |
| sst2:token_dev:330 | margin | QK (pattern) → Real-QK | 1.4e-04 | 1.4e-03 | 1.4e-02 | 1.4e-01 |
| sst2:token_dev:331 | concept | live → Real-OV+QK | 1.5e-04 | 1.5e-03 | 1.5e-02 | 1.4e-01 |
| sst2:token_dev:331 | concept | pinned → Real-OV | 9.6e-05 | 9.6e-04 | 9.7e-03 | 1.1e-01 |
| sst2:token_dev:331 | concept | QK (pinned) → Real-QK | 1.7e-04 | 1.7e-03 | 1.7e-02 | 1.6e-01 |
| sst2:token_dev:331 | concept | QK (pattern) → Real-QK | 1.1e-04 | 1.1e-03 | 1.1e-02 | 9.7e-02 |
| sst2:token_dev:331 | margin | live → Real-OV+QK | 1.6e-04 | 1.6e-03 | 1.6e-02 | 1.6e-01 |
| sst2:token_dev:331 | margin | pinned → Real-OV | 7.3e-05 | 7.3e-04 | 7.4e-03 | 8.2e-02 |
| sst2:token_dev:331 | margin | QK (pinned) → Real-QK | 1.7e-04 | 1.7e-03 | 1.7e-02 | 1.7e-01 |
| sst2:token_dev:331 | margin | QK (pattern) → Real-QK | 1.3e-04 | 1.3e-03 | 1.3e-02 | 1.3e-01 |
| sst2:token_dev:334 | concept | live → Real-OV+QK | 2.0e-04 | 1.9e-03 | 1.9e-02 | 1.7e-01 |
| sst2:token_dev:334 | concept | pinned → Real-OV | 6.9e-05 | 6.9e-04 | 7.0e-03 | 7.9e-02 |
| sst2:token_dev:334 | concept | QK (pinned) → Real-QK | 2.0e-04 | 2.0e-03 | 2.0e-02 | 1.8e-01 |
| sst2:token_dev:334 | concept | QK (pattern) → Real-QK | 2.0e-04 | 2.0e-03 | 2.0e-02 | 1.8e-01 |
| sst2:token_dev:334 | margin | live → Real-OV+QK | 1.8e-04 | 1.8e-03 | 1.8e-02 | 1.6e-01 |
| sst2:token_dev:334 | margin | pinned → Real-OV | 7.7e-05 | 7.7e-04 | 7.8e-03 | 8.9e-02 |
| sst2:token_dev:334 | margin | QK (pinned) → Real-QK | 2.2e-04 | 2.2e-03 | 2.2e-02 | 2.0e-01 |
| sst2:token_dev:334 | margin | QK (pattern) → Real-QK | 2.0e-04 | 2.0e-03 | 2.0e-02 | 1.9e-01 |
| sst2:token_dev:342 | concept | live → Real-OV+QK | 2.4e-04 | 2.4e-03 | 2.5e-02 | 2.4e-01 |
| sst2:token_dev:342 | concept | pinned → Real-OV | 9.8e-05 | 9.9e-04 | 9.9e-03 | 1.1e-01 |
| sst2:token_dev:342 | concept | QK (pinned) → Real-QK | 1.8e-04 | 1.8e-03 | 1.8e-02 | 1.8e-01 |
| sst2:token_dev:342 | concept | QK (pattern) → Real-QK | 1.7e-04 | 1.7e-03 | 1.7e-02 | 1.7e-01 |
| sst2:token_dev:342 | margin | live → Real-OV+QK | 2.6e-04 | 2.6e-03 | 2.6e-02 | 2.5e-01 |
| sst2:token_dev:342 | margin | pinned → Real-OV | 9.9e-05 | 9.9e-04 | 1.0e-02 | 1.1e-01 |
| sst2:token_dev:342 | margin | QK (pinned) → Real-QK | 2.1e-04 | 2.1e-03 | 2.1e-02 | 2.0e-01 |
| sst2:token_dev:342 | margin | QK (pattern) → Real-QK | 1.9e-04 | 1.9e-03 | 1.9e-02 | 1.9e-01 |
| sst2:token_dev:344 | concept | live → Real-OV+QK | 2.1e-04 | 2.1e-03 | 2.1e-02 | 1.9e-01 |
| sst2:token_dev:344 | concept | pinned → Real-OV | 5.2e-05 | 5.2e-04 | 5.2e-03 | 5.7e-02 |
| sst2:token_dev:344 | concept | QK (pinned) → Real-QK | 2.7e-04 | 2.7e-03 | 2.7e-02 | 2.5e-01 |
| sst2:token_dev:344 | concept | QK (pattern) → Real-QK | 2.0e-04 | 2.0e-03 | 2.0e-02 | 1.8e-01 |
| sst2:token_dev:344 | margin | live → Real-OV+QK | 1.9e-04 | 1.9e-03 | 1.9e-02 | 1.7e-01 |
| sst2:token_dev:344 | margin | pinned → Real-OV | 4.9e-05 | 4.9e-04 | 5.0e-03 | 5.6e-02 |
| sst2:token_dev:344 | margin | QK (pinned) → Real-QK | 2.4e-04 | 2.4e-03 | 2.4e-02 | 2.2e-01 |
| sst2:token_dev:344 | margin | QK (pattern) → Real-QK | 1.6e-04 | 1.6e-03 | 1.6e-02 | 1.4e-01 |
| sst2:token_dev:348 | concept | live → Real-OV+QK | 2.0e-04 | 2.0e-03 | 2.0e-02 | 2.0e-01 |
| sst2:token_dev:348 | concept | pinned → Real-OV | 7.7e-05 | 7.7e-04 | 7.8e-03 | 9.1e-02 |
| sst2:token_dev:348 | concept | QK (pinned) → Real-QK | 2.2e-04 | 2.2e-03 | 2.2e-02 | 2.2e-01 |
| sst2:token_dev:348 | concept | QK (pattern) → Real-QK | 1.6e-04 | 1.6e-03 | 1.6e-02 | 1.3e-01 |
| sst2:token_dev:348 | margin | live → Real-OV+QK | 1.7e-04 | 1.7e-03 | 1.7e-02 | 1.6e-01 |
| sst2:token_dev:348 | margin | pinned → Real-OV | 8.4e-05 | 8.4e-04 | 8.5e-03 | 9.7e-02 |
| sst2:token_dev:348 | margin | QK (pinned) → Real-QK | 2.0e-04 | 2.0e-03 | 2.0e-02 | 2.0e-01 |
| sst2:token_dev:348 | margin | QK (pattern) → Real-QK | 1.6e-04 | 1.6e-03 | 1.6e-02 | 1.3e-01 |
| sst2:token_dev:356 | concept | live → Real-OV+QK | 1.8e-04 | 1.8e-03 | 1.8e-02 | 1.6e-01 |
| sst2:token_dev:356 | concept | pinned → Real-OV | 7.1e-05 | 7.1e-04 | 7.2e-03 | 8.2e-02 |
| sst2:token_dev:356 | concept | QK (pinned) → Real-QK | 2.1e-04 | 2.1e-03 | 2.1e-02 | 1.9e-01 |
| sst2:token_dev:356 | concept | QK (pattern) → Real-QK | 1.9e-04 | 1.9e-03 | 1.9e-02 | 1.7e-01 |
| sst2:token_dev:356 | margin | live → Real-OV+QK | 1.8e-04 | 1.8e-03 | 1.8e-02 | 1.6e-01 |
| sst2:token_dev:356 | margin | pinned → Real-OV | 7.2e-05 | 7.2e-04 | 7.3e-03 | 8.2e-02 |
| sst2:token_dev:356 | margin | QK (pinned) → Real-QK | 2.2e-04 | 2.2e-03 | 2.2e-02 | 1.9e-01 |
| sst2:token_dev:356 | margin | QK (pattern) → Real-QK | 1.9e-04 | 1.9e-03 | 1.9e-02 | 1.7e-01 |
| sst2:token_dev:358 | concept | live → Real-OV+QK | 2.1e-04 | 2.1e-03 | 2.1e-02 | 1.8e-01 |
| sst2:token_dev:358 | concept | pinned → Real-OV | 8.1e-05 | 8.1e-04 | 8.2e-03 | 9.0e-02 |
| sst2:token_dev:358 | concept | QK (pinned) → Real-QK | 2.7e-04 | 2.7e-03 | 2.6e-02 | 2.3e-01 |
| sst2:token_dev:358 | concept | QK (pattern) → Real-QK | 2.3e-04 | 2.3e-03 | 2.3e-02 | 1.9e-01 |
| sst2:token_dev:358 | margin | live → Real-OV+QK | 2.2e-04 | 2.2e-03 | 2.1e-02 | 1.8e-01 |
| sst2:token_dev:358 | margin | pinned → Real-OV | 8.5e-05 | 8.5e-04 | 8.5e-03 | 9.5e-02 |
| sst2:token_dev:358 | margin | QK (pinned) → Real-QK | 2.7e-04 | 2.7e-03 | 2.6e-02 | 2.3e-01 |
| sst2:token_dev:358 | margin | QK (pattern) → Real-QK | 2.3e-04 | 2.3e-03 | 2.3e-02 | 1.9e-01 |
| sst2:token_dev:363 | concept | live → Real-OV+QK | 2.7e-04 | 2.7e-03 | 2.6e-02 | 2.0e-01 |
| sst2:token_dev:363 | concept | pinned → Real-OV | 8.4e-05 | 8.4e-04 | 8.4e-03 | 9.2e-02 |
| sst2:token_dev:363 | concept | QK (pinned) → Real-QK | 2.7e-04 | 2.7e-03 | 2.7e-02 | 1.9e-01 |
| sst2:token_dev:363 | concept | QK (pattern) → Real-QK | 2.2e-04 | 2.2e-03 | 2.1e-02 | 1.8e-01 |
| sst2:token_dev:363 | margin | live → Real-OV+QK | 2.9e-04 | 2.9e-03 | 2.8e-02 | 2.1e-01 |
| sst2:token_dev:363 | margin | pinned → Real-OV | 8.2e-05 | 8.2e-04 | 8.3e-03 | 9.1e-02 |
| sst2:token_dev:363 | margin | QK (pinned) → Real-QK | 3.5e-04 | 3.5e-03 | 3.4e-02 | 2.6e-01 |
| sst2:token_dev:363 | margin | QK (pattern) → Real-QK | 2.9e-04 | 2.9e-03 | 2.8e-02 | 2.3e-01 |

## Time per row (s)

exp1_concept 8.0, exp2_concept 1.4, exp1_margin 8.2, exp2_margin 1.4, effects 0.4, f64 2.0, evaluation 10.4

Projected diagnostics stage (128 rows, float64 block on 16): ≈ 1.1 h; path_error is a small fraction of that.
