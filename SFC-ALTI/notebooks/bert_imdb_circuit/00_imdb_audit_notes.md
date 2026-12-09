# Phase 0 Audit Notes: `bert_imdb` OP-SAE Generalization Pipeline

> Audited on: 2026-12-01  
> Workspace: `f:\Code\autodl-tmp\SFC-ALTI` (local) + AutoDL RTX 4090 D 24 GB (`/root/autodl-tmp/SFC-ALTI`)

---

## 1. Existing `bert_imdb` Assets & Official ALTI Length-Filter Protocol (SSOT)

All `bert_imdb` base assets, 12-layer TopK SAEs, concept root, official ALTI baseline (`M1`), Concept IG (`M2–M4`), and frozen graph token attributions (`M5–M7`) are **already frozen and verified** on the AutoDL server under `/root/autodl-tmp/SFC-ALTI/results/bert_topk/bert_imdb/`:

| Item | Verified Value (SSOT) |
|---|---|
| Classifier checkpoint | `textattack/bert-base-uncased-imdb` (`revision=c70b9f391af2067f7eff69a03940218bba9b8d39`, `weights_sha256=70933b4c724a76bba02facda476d1c598bf45007cce0d9e20b31f79b9210671d`) |
| 12-Layer TopK SAE | `results/bert_topk/bert_imdb/topk_k64_x16/checkpoints/layer_{00..11}_attention_output_ln` (`TopK`, `k=64`, `expansion=16`, `d_sae=12,288`, hook=`attention.output.LayerNorm`) |
| Official length filter (`sfc_alti/dataset_profile.py:25,49-51`) | **`max_length = 200`** (tokenized length **including `[CLS]`/`[SEP]`**), `length_policy = 'skip'` (**no truncation, no refill**), matching ALTI `attributions.py:107-116` & `aupc.py:48-62` |
| Official test pool (`eval_rows_official.json`) | Raw pool scanned: `1,000` (IMDB test rows `0..999`); **$N_{\text{valid}} = 371$** included, **$N_{\text{skipped}} = 629$** excluded (`> 200` tokens). Token length stats: `min=16, mean=145.79, median=159.00, max=200`. |
| Official ALTI baseline (`M1`) | `official_protocol/first_1000_test/original_alti/` (`371/371` attributions; `sample_alignment.json` `sample_id` list matches `eval_rows_official.json` **100% 1-to-1**). |
| Concept root (`concept_pipeline/v1/`) | Already exists: L11 `[CLS]` Top-32 causally selected concepts (`layers/layer_11/causal_selection.json`) + class-conditional causal weights (`concept_ig/frozen_causal_weights.json`) + `371/371` `M2` (`sfc_concept_ig`) formal metrics. |
| Frozen graph baselines (`circuit_graphs/v1/tokens/`) | Already exists: `371/371` `M5` (`BERT-Frozen`, `graph_total`), `M6` (`SAE-Vanilla`, `graph_feature_paths`), `M7` (`graph_circuit`). |
| Existing IMDB `test` Comp / Suff (`seven_methods/report/summary.md`) | `M1 (ALTI)`: `0.3081 / 0.0313`; `M2 (SFC-IG)`: `0.3804 / 0.0364`; `M5 (BERT-Frozen)`: `0.4143 / 0.0290`; `M6 (SAE-Vanilla)`: `0.4448 / 0.0178`. |
| Development pool (`dev_pool.json`) | Training-side hash buckets `70–99` (strictly disjoint from SAE train corpus AND strictly disjoint from entire IMDB `test` split), all `<= 200` tokens: `dev=256`, `confirmation=256` (128 neg / 128 pos), `token_dev=64` (unused), plus `1,293` unused pool rows. |
| Missing for OP-SAE E0–E7 | `dev-128` rows file (`token_sources/imdb_dev128/rows.json`, built deterministically from `dev_pool.json`: 64 `token_dev` + first 64 balanced `confirmation` rows = 128 length-filtered, 100% test-disjoint rows), plus OP-SAE runs E0–E7 (`deletion_split_v1`, `qk_path_v1`, `composite_spectrum_v1`, `pa_ablation_v1`, `dyn_orth_ablation_v1`, `test_orth_v1`, `edge_loc_bench_v1`, `qk_feat_inter_v1`, `qk_shuffled_v1`, `efficiency_lambda_v1`, `qk_case_study_v1`). |

---

## 2. Audit of `bert_sst2` Core Modules & Hardcoded Points

### Core Algorithm Modules (`sfc_alti/`)
- `sfc_alti/orth_sae_attribution.py`: Dataset-agnostic. `orth_splice()` already avoids materializing `[B, T, d, d]` by solving `[B, T, k, k]` (`k=64`) on CPU `float64` (`K_mat = (D_a^T D_a + lam I)^{-1} D_a^T`, shape `[B, T, k, d]`). We will additionally add an implicit Cholesky linear-solve helper `orth_project_implicit(D_a, v, lam)` (`D_a @ cholesky_solve(D_a^T v, D_a^T D_a + lam I)`) and unit-test its equivalence to explicit `P_A @ v` (`< 1e-5`) and `T=512` memory/finite safety.
- `sfc_alti/qk_feature_interactions.py`: Dataset-agnostic. Stage 1–3, bilinear `C_ij` in `float64`, and `row_analysis_shuffled` are clean. Will ensure relative margin drop `delta_margin / |ref_margin|` is reported in `run_qk_shuffled_pairs.py`.
- `sfc_alti/wrapup_experiments.py`: Dataset-agnostic. 25-step JVP/VJP power iteration (`composite_spectral_norm_power_iter`) and `specnorm_splice` / `pca_splice` run cleanly in `float32`.
- `sfc_alti/edge_localization_and_dyn_ablation.py`: Dataset-agnostic. `run_with_edge_knockout` has explicit `-inf` NaN protection (`row_exhausted_count`), and `topk_neuron_splice` / `rand_orth_splice` are deterministic.

### Scripts (`scripts/run_*.py`) — Hardcoded Points Found
All OP-SAE scripts inherit from `RS.Runner -> D.Runner -> QP.Runner -> T.Runner`:
1. **Dataset wiring (`T.BASE`, `wf.RUN`, `wf.OLD`, `wf.official_evaluate`, `T.Runner.test_rows`)**:
   - Currently none of `run_deletion_split.py`, `run_qk_path.py`, `run_orth_sae_attribution.py`, `run_composite_spectrum.py`, `run_pa_ablation.py`, `run_dyn_orth_ablation.py`, `run_test1000_orth.py`, `run_edge_localization_benchmark.py`, `run_qk_feature_interactions.py`, `run_qk_shuffled_pairs.py`, `run_qk_case_study.py` accept `--dataset`.
   - **Fix**: Add `--dataset` (default `'sst2'`, choices `['sst2', 'imdb']`) and invoke `dataset_adapter.activate(args.dataset)` at entry before constructing `Runner(args)`. Default `'sst2'` is a strict no-op (100% backward compatible).
2. **`scripts/run_deletion_split.py`**:
   - `split_row()` currently hard-requires Notebook 27's `diag_record(row)` (`qk_diag_v1`). On IMDB, `qk_diag_v1` does not exist.
   - **Fix**: Make `diag_record(row)` optional when `--diag-run none` or the file is absent (still computes exact 4-part telescoping deletion split `E_del = ov + renorm + score + position`, `E_mask` vs `E_del` $\rho$, and saves `E_del`/`E_mask` records needed by E2/E6).
3. **`scripts/run_qk_path.py`**:
   - Line 239 hardcodes `row['sample_id'].startswith('sst2:official_test:')`.
   - **Fix**: Check `':official_test:' in row['sample_id']`.
4. **Hardcoded `N=1000` / SST-2 report strings**:
   - No script asserts `len(rows) == 1000`; `run_test1000_orth.py`, `run_edge_localization_benchmark.py`, and `run_qk_shuffled_pairs.py` all slice dynamically (`rows[:self.args.rows]` / `min(rows, len(all_rows))`).
   - Report headers in `summary.md` will dynamically display the active dataset name, protocol stats (`raw_pool_size`, `N_valid`, `N_skipped`, token length stats), and `sample_ids` file path.

---

## 3. Long-Sequence (`T <= 512`) VRAM & Numerical Safety Audit

- **Implicit `P_A` projection**: `orth_project_implicit(D_a, v, lam)` solves `(D_a^T D_a + lam I) z = D_a^T v` via `torch.linalg.cholesky_ex` + `torch.cholesky_solve` in `float64`/`float32`, never materializing `[B, T, d, d]`. At `T=512, k=64, d=768`, Gram matrix is `[1, 512, 64, 64]` (~8 MB float32 / 16 MB float64), well within 24 GB VRAM (RTX 4090 D).
- **Physical deletion & 25-step JVP/VJP power iteration**: Both operate single-sample (`batch=1`) with chunked deletion (`--chunk 16` or `8`), peak VRAM `< 4 GB` even at `T=512`, and IMDB official valid sequences have `T <= 200` (mean `145.79`).
- **Numerical precision**: All `P_A` solves, 25-step power iterations, and bilinear `C_ij` decompositions execute in `float32`/`float64` (zero `float16`).
