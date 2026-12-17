# SSP Phase 2 AutoDL Execution Runbook

Server workspace: `/root/autodl-tmp/SFC-ALTI`
Results root: `results/ssp_propagation_v2/research/<run_id>/`

## 1. Upload Checklist (Local -> AutoDL)

Upload ONLY these new Phase 2 files (do NOT overwrite existing `results/ssp_feasibility_v1/` or Phase 1 code):
- `configs/ssp_propagation_v2.yaml`
- `sfc_alti/ssp_propagation/__init__.py`
- `sfc_alti/ssp_propagation/config.py`
- `sfc_alti/ssp_propagation/diagnostics.py`
- `sfc_alti/ssp_propagation/local_games.py`
- `sfc_alti/ssp_propagation/intermediate.py`
- `sfc_alti/ssp_propagation/propagation.py`
- `sfc_alti/ssp_propagation/exact.py`
- `sfc_alti/ssp_propagation/stability.py`
- `sfc_alti/ssp_propagation/evaluation.py`
- `sfc_alti/ssp_propagation/persistence.py`
- `sfc_alti/ssp_propagation/reporting.py`
- `sfc_alti/ssp_propagation/runner.py`
- `scripts/run_ssp_propagation.py`
- `scripts/summarize_ssp_propagation.py`
- `tests/test_ssp_propagation.py`
- `notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb`
- `docs/SSP_PHASE2_DESIGN.md`
- `docs/SSP_PHASE2_RUNBOOK.md`
- `docs/SSP_PHASE2_IMPLEMENTATION_REPORT.md`

## 2. Step-by-Step AutoDL CLI Commands

```bash
cd /root/autodl-tmp/SFC-ALTI
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Step 1: Verify frozen BERT, L10/L11 SAEs, and SST-2 validation partitions
python scripts/run_ssp_propagation.py --stage check-assets

# Step 2: P1 smoke run (preflight -> P0 -> P1 single-sample full diagnostic)
python scripts/run_ssp_propagation.py --stage preflight --run-id ssp_v2_p1_smoke_k64
python scripts/run_ssp_propagation.py --stage P0 --run-id ssp_v2_p1_smoke_k64
python scripts/run_ssp_propagation.py --stage P1 --run-id ssp_v2_p1_smoke_k64
python scripts/run_ssp_propagation.py --stage view --run-id ssp_v2_p1_smoke_k64
```

**STOP & INSPECT P1 BEFORE RUNNING P2**:
- Confirm `preflight.json` = `16/16` passed, `0` skipped.
- Confirm `checks.json` = `passed`, `identity_intermediate_SAE/Dense` max abs err `<= 1e-4`, `explicit_edge_vs_scalarized_exact_SAE/Dense` max abs err `<= 1e-4`.
- Confirm in P1 `summary.json` / `propagation_diagnostics.jsonl`: `nonfinite_count == 0`, `unassigned_abs_share <= 0.01`, `conservation_error <= 1e-4`.

```bash
# Step 3: P2 fixed 8-sample pilot (M_A=64, M_inner=32, seed_A=1043, seed_inner=42)
python scripts/run_ssp_propagation.py --stage preflight --run-id ssp_v2_p2_mA64_mi32_s42
python scripts/run_ssp_propagation.py --stage P0 --run-id ssp_v2_p2_mA64_mi32_s42
python scripts/run_ssp_propagation.py --stage P2 --run-id ssp_v2_p2_mA64_mi32_s42 --M-A 64 --M-inner 32 --seed-A 1043 --seed-inner 42

# Step 4: P3 multi-budget & multi-seed sweep (M_inner in {16, 32} x seed_inner in {42, 43, 44})
for M_IN in 16 32; do
  for S_IN in 42 43 44; do
    RID="ssp_v2_p3_mA64_mi${M_IN}_s${S_IN}"
    python scripts/run_ssp_propagation.py --stage preflight --run-id "${RID}"
    python scripts/run_ssp_propagation.py --stage P0 --run-id "${RID}"
    python scripts/run_ssp_propagation.py --stage P3 --run-id "${RID}" --M-A 64 --M-inner "${M_IN}" --seed-A 1043 --seed-inner "${S_IN}"
  done
done

# Step 5: Read-only cross-run stability & Pareto aggregation
python scripts/summarize_ssp_propagation.py \
  --run-dirs results/ssp_propagation_v2/research/ssp_v2_p3_mA64_mi16_s42 \
             results/ssp_propagation_v2/research/ssp_v2_p3_mA64_mi16_s43 \
             results/ssp_propagation_v2/research/ssp_v2_p3_mA64_mi16_s44 \
             results/ssp_propagation_v2/research/ssp_v2_p3_mA64_mi32_s42 \
             results/ssp_propagation_v2/research/ssp_v2_p3_mA64_mi32_s43 \
             results/ssp_propagation_v2/research/ssp_v2_p3_mA64_mi32_s44 \
  --out-json results/ssp_propagation_v2/research/p3_multi_run_stability.json \
  --out-csv results/ssp_propagation_v2/research/p3_multi_run_stability.csv
```

## 3. Files to Download After Execution

Download `results/ssp_propagation_v2/research/<run_id>/`:
- `summary.json`, `decision.md`, `preflight.json`, `checks.json`, `manifest.json`, `sample_ids.json`, `environment.json`
- `timing.csv`, `paired_comparisons.csv`, `metrics.jsonl`, `interventions.jsonl`, `propagation_diagnostics.jsonl`, `exact_calibration.jsonl`, `failures.jsonl`
- `player_contributions/` (if running offline feature-level stability locally)
- `p3_multi_run_stability.json` and `p3_multi_run_stability.csv`
