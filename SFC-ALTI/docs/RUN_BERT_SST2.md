# BERT-SST2 complete execution code

Run these commands in the AutoDL server's Bash terminal after starting the instance WITH a GPU. No training was started when these files were prepared. Do not use the synthetic smoke command for formal results.

## 1. Hardware check

```bash
cd /root/autodl-tmp/SFC-ALTI
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
nvidia-smi
"$PY" -c 'import torch; assert torch.cuda.is_available(), "No GPU"; print(torch.__version__, torch.cuda.get_device_name(0))'
```

The runner uses the existing environment and refuses to fall back to CPU or fixture data.

## 2. Real one-layer pilot, validation only

```bash
bash /root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh pilot prepare
bash /root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh pilot validate --allow-training
```

Prepare downloads the actual SST2 fine-tuned BERT, tokenizer and data, pins the resolved model revision, checks original validation accuracy and runs a real GPU ALTI repeatability/decomposition preflight. Its accuracy sanity threshold is 0.75, not a claimed benchmark result.

Validate trains or loads the one-layer SAE, checks quality, discovers features, performs actual causal validation and matched controls, computes all six attribution methods on the VALIDATION role, evaluates Comp/Suff and exports reports. It does not evaluate the final test role. The default pilot is 10,000 SAE steps, expansion 64, one layer, 128-feature candidate universe.

If quality fails, inspect MSE, VE, CLS quality, L0, alive features, CE/accuracy changes and agreement; adjust using validation data. Do not disable the gate to force a formal run. Editing the dedicated config produces a new pinned run namespace; completed incompatible results are not overwritten.

## 3. Full 12-layer training and validation

After the pilot is satisfactory, execute:

```bash
bash /root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh full prepare
bash /root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh full validate --allow-training
```

Full settings are 12 separate SAEs, 100,000 steps EACH, expansion 64, 10,000 comment training rows plus up to 5,000 WikiText-2 training lines, 128 discovery examples, 128 causal-validation examples, a declared 256-feature universe per layer, and 200 requested final examples. It is not automatically the complete SST2 held-out split. Actual retained counts reflect the fixed skip-above-200-token policy. Training adequacy and GPU throughput have not yet been validated.

The runner prints RUN_DIR and PINNED_CONFIG. Keep the dedicated config unchanged across stages. Full and pilot are separate experiments; do not mix their feature tables or attributions.

For disconnect-safe execution of a long stage, run ONLY that stage in the background:

```bash
LOG=/root/autodl-tmp/SFC-ALTI/logs/full_sst2_validation_$(date +%Y%m%d_%H%M%S).log
nohup bash /root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh full validate --allow-training > "$LOG" 2>&1 < /dev/null &
printf 'PID=%s\nLOG=%s\n' "$!" "$LOG"
tail -f "$LOG"
```

Ctrl+C stops tail, not the nohup training process. Do not launch the same stage twice. Completed SAE layers are loaded on rerun; optimizer-state continuation of a partly trained layer is not implemented.

## 4. Final held-out evaluation

ONLY after selecting/fixing the protocol using validation data:

```bash
bash /root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh full test --confirm-final
bash /root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh full report
```

The test stage refuses to train missing SAEs, requires completed validation and quality checks, then computes all six methods and Comp/Suff on the same held-out examples using the unmodified frozen classifier. For SST2, the labeled GLUE validation split is reserved as the project's final test role; the tuning-validation role comes from the official training split. No test outcomes may select settings.

Outputs include per-example effects, token scores, ranking comparisons, raw/envelope curves, paired confidence intervals, differences vs Original ALTI, comparison/quality/timing CSVs and plots. Comp higher is better; Suff lower is better. No improvement is assumed. All-Feature means all features in the declared universe; set candidate_universe_size=null only if you explicitly want and can afford whole-dictionary exact intervention.

## 5. Use the same trained run in the Notebook

Open `/root/autodl-tmp/SFC-ALTI/notebooks/01_SFC_Guided_ALTI.ipynb`, select Python (feature-circuits uv), and replace its MAIN CONFIG cell with the following. This reads the same pinned revision/config, avoiding accidental return to fixture settings:

```python
import json, sys
from pathlib import Path
PROJECT = Path('/root/autodl-tmp/SFC-ALTI')
sys.dont_write_bytecode = True
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from sfc_alti.config import load_config
from sfc_alti.io_utils import canonical_hash
base = load_config(PROJECT / 'configs/bert_sst2_full_run.yaml')
state = PROJECT / 'logs/bert_sst2_runs' / canonical_hash(base)[:16]
CONFIG = json.loads((state / 'pinned_config.json').read_text())['effective_config']
CONFIG.update(run_training=False, run_feature_selection=False,
              run_attribution=True, run_evaluation=True)
```

Use this after final-test execution when you want the notebook to display the completed final results. Before protocol lock, view the validation report produced by the CLI instead of running the notebook's final-test cells.

## Files

- `/root/autodl-tmp/SFC-ALTI/scripts/bert_sst2_runner.py`
- `/root/autodl-tmp/SFC-ALTI/scripts/run_bert_sst2.sh`
- `/root/autodl-tmp/SFC-ALTI/configs/bert_sst2_pilot_run.yaml`
- `/root/autodl-tmp/SFC-ALTI/configs/bert_sst2_full_run.yaml`

The entire source package is `/root/autodl-tmp/SFC-ALTI/exports/SFC-ALTI-code.zip`. It includes source, tests, all configurations, notebook and documentation; excludes model weights, SAE weights and large experiment caches/results. It calls the existing original repositories at their configured paths.
