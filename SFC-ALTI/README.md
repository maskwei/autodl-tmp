# SFC-Guided ALTI

Independent experiment project at `/root/autodl-tmp/SFC-ALTI`. It reads the existing official ALTI and SFC repositories and imports the installed `dictionary_learning`; it does not edit or install into them. All new caches, code, checkpoints, logs and results stay inside this project.

## Current validation scope

CPU software correctness and a synthetic-fixture experiment are distinct from scientific validation. There is no visible GPU or cached real BERT at initial inspection. `logs/TEST_REPORT.md` records executed tests and the actual output locations. Do not interpret synthetic fixture results as SST2/IMDB/Yelp performance. Research runs require real fine-tuned weights, real disjoint data and acceptable SAE reconstruction/classification preservation.

## Environment and commands

Use the existing interpreter exactly:

```bash
cd /root/autodl-tmp/SFC-ALTI
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
export PYTHONDONTWRITEBYTECODE=1
"$PY" -m sfc_alti.cli status
"$PY" -m unittest discover -s tests -t . -v
"$PY" scripts/run_smoke.py --config configs/smoke.yaml
```

No additional installation is required. Tests use Python `unittest`, not pytest. Exact packages are in `logs/environment_before.txt`. Do not apply the upstream historical requirements or recreate the SFC environment.

Open the existing AutoDL JupyterLab, navigate to `/root/autodl-tmp/SFC-ALTI/notebooks/01_SFC_Guided_ALTI.ipynb`, and select **Python (feature-circuits uv)**. One main CONFIG cell selects the model, dataset, checkpoint, SAE, stages and mode. The default explicitly enables only a small synthetic smoke. Compatible completed stages are reused. A missing prerequisite is shown as pending when its execution flag is off.

## Real models and dataset roles

- SST2 defaults to the checkpoint used in ALTI `load_model_data`: `textattack/bert-base-uncased-SST-2`.
- IMDB defaults to `textattack/bert-base-uncased-imdb`.
- Yelp's upstream BERT checkpoint is an unpublished author-local path. There is deliberately no fabricated fallback: provide `checkpoint` explicitly, plus `class_to_dataset_label` for custom ambiguous class labels.
- Only binary BERT is implemented. RoBERTa/DistilBERT extension is not claimed.
- Model state SHA-256, tokenizer vocabulary, resolved revision, labels, dimensions, source commits and sample IDs are saved. SAE checkpoints are bound to that exact model/tokenizer, hook, training and validation texts and SAE parameters.

Official training rows are deterministically hash-partitioned into SAE training (70%), validation (10%), discovery (10%), and causal validation (10%). Final evaluation is kept separate. SST2 uses the labeled GLUE validation split as the final held-out split because public GLUE test labels are unavailable. IMDB/Yelp use their official test split. Exact normalized-text duplicates are removed across roles; the actual retained/skipped counts and fingerprints are recorded.

Real pilot/full presets add only the **training** split of WikiText-2 as independent general English SAE text, with cross-role exact-text duplicate exclusion. `general_corpus_path` accepts JSONL `{"text": ...}` instead; `dataset_files` accepts five explicitly separated JSONL datasets with `text` and binary `label`. Training labels are not used to optimize the classifier. Validation selects SAE checkpoints and thresholds; discovery proposes the candidate universe; causal validation selects features and builds CIs. No final-test outcomes select hyperparameters or features. Test-time interventions are per-example attribution computations with the original predicted target, not parameter fitting.

## SAE and interventions

`train_sae.py` imports the actual installed `StandardTrainer` and `AutoEncoder`, using its `ConstrainedAdam`, ReLU, decoder column normalization and dead-neuron resampling. The eager BERT activation buffer adapts the upstream half-refresh design; it is not the nnsight/Pythia-specific `ActivationBuffer` class. The training loss is

`mean_tokens(sum_hidden((x-reconstruction)^2)) + lambda * sparsity_warmup * mean_tokens(sum_features(abs(f)))`.

No hidden-dimension or feature-dimension mean is substituted. The reference learning rate is 1e-4, L1 is 0.1 on raw attention LayerNorm activations, and expansion 64 is the real-run preset. This coefficient is a starting point requiring validation, not evidence that every layer has adequate sparsity. Layers train sequentially with independent SAEs.

Quality JSON includes elementwise MSE, centered variance explained, L0, alive features, CLS reconstruction, cross-entropy/accuracy changes and prediction agreement. Formal presets enforce quality gates before attribution; the 40-step synthetic smoke is explicitly allowed to fail scientific quality thresholds. Best checkpoint selection uses SAE validation MSE. Incomplete attempts get separate attempt directories; completed compatible training is loaded without retraining. Optimizer-state continuation of interrupted attempts is not implemented.

SFC-style node attribution uses a detached error term and decoder-space feature leaf. For target margin `m`, `attribution_drop=(f-reference)*dm/df`; the saved SFC patch-minus-clean IE is its negative. The eager adapter implements the SFC formula rather than claiming the Pythia-specific tracing CLI was run on BERT.

Single-node intervention is `y' = y + W_dec[:,f]*(reference-f)`, exactly equivalent to `decode(f') + (y-decode(f))`. Other coordinates used by the decoder and the original reconstruction error are retained. Re-encoding the edited activation may change other coordinates because encoder/decoder directions are not orthogonal; no re-encoding invariance is claimed. Clean logits are cached at each actual intervention batch size, so batch numerical differences are not treated as intervention effects. Singleton and batched no-ops are tested. Zero and discovery-mean references are implemented; counterfactual replacements are not.

All active positions of every feature in the predeclared candidate universe are evaluated, in batches of independent single-node replicas. There is no hidden Top-20 intervention cap. A feature's reported statistic is the per-example sum of separately measured node drops, not the effect of jointly ablating that feature everywhere. Positive/negative signs, sample-bootstrap CIs, random controls and joint activation-strength/frequency nearest-neighbor controls are retained. CIs are descriptive, without multiplicity correction. Small effects do not exclude redundancy or synergy. This is node screening, not full SFC edge discovery.

## D1, D2 and controls

Full definitions and assumptions are in `docs/METHODS.md`.

- Original ALTI calls unmodified official functions. A regression test requires exact score equality.
- D1 mixes the baseline with causal-effect-weighted rows of ALTI rollout at selected layer/position nodes. This avoids the cancelling row-rescale-then-normalize construction.
- D2 projects source-token transformed vectors onto SAE encoder covectors, handles affine bias and ReLU with a local secant identity, allocates measured causal node effects, and propagates through earlier ALTI layers. Signed evidence and a separate unattributed bias/reference bucket are saved; the token ranking uses absolute net signed evidence.
- All-Feature, Random-Feature, Activation-Matched, and selected D2 use **the same D2 algorithm**, replacing only their feature sets. The D1-vs-D2 comparison is a separate algorithm comparison.
- “All-Feature” means all features in the **declared candidate universe**. With `candidate_universe_size: null` this is the entire SAE dictionary; real presets use a declared discovery-ranked 128/256-feature universe to bound exact-intervention cost. Never describe that preset as all 49,152 SAE coordinates.
- D1/D2 save ranking changes, proportional-scaling flags, Spearman, Top-K Jaccard, feature effects and timings. Zero measured evidence triggers an explicit baseline fallback with a recorded reason.

Optional official IG/Gradient×Input baselines are not added in this version. Concept IG, token-to-concept attribution and joint interventions are out of scope.

## Comp/Suff protocol

All methods are recomputed on the same original frozen classifier, original predicted class, token sequence and sample IDs. SAE hooks must be absent during evaluation. Content tokens are physically removed; original order and boundary CLS/SEP remain, without re-tokenization. Positions are naturally renumbered. Ties use original token index, matching upstream stable ordering. No additional positivity clipping is applied.

Bins are 1%,5%,10%,20%,50% of content tokens, rounded up; duplicate deletion counts in short examples remain. Comp uses the running minimum original-class probability. Suff uses the running maximum, starting from CLS/SEP-only input. The main default `official_legacy_bins` reproduces upstream `evaluation.ipynb`'s sum of five probability drops **divided by 6**. JSON additionally exposes a conventional five-bin mean and separately labeled trapezoid integrals. These integrals are not silently substituted for the upstream Table-2 aggregation. One-by-one/max-skip evaluation is not implemented in this version.

The unit test actually invokes unmodified official `aupc.main` in a sandbox below this project, substituting only the tiny fixture model/data, and requires exact envelope-curve equality for both metrics. This validates implemented bins protocol equivalence, not real benchmark performance. Confidence intervals and differences use sample-level paired bootstrap. Comp is higher-is-better; Suff lower-is-better. Identical rankings or worse results remain valid outcomes.

`max_length` and `length_policy` are fixed per run for all methods. The default real protocol is skip-above-200, as upstream; actual sample counts can therefore be lower than requested. `truncate` is a separate explicit protocol variant. Never mix these result sets.

## Real pilot/full entry points

These require a visible GPU and explicit large-run permission. Start with one SAE layer. Flags below are deliberate opt-ins, not run automatically by installation or smoke.

```bash
# SST2, one SAE layer; tune quality only using validation data.
"$PY" scripts/train_sae.py --config configs/pilot_sst2.yaml --set allow_large_run=true
"$PY" scripts/discover_features.py --config configs/pilot_sst2.yaml --set allow_large_run=true
"$PY" scripts/validate_features.py --config configs/pilot_sst2.yaml --set allow_large_run=true
"$PY" scripts/run_attribution.py --config configs/pilot_sst2.yaml --set allow_large_run=true --role validation
"$PY" scripts/run_evaluation.py --config configs/pilot_sst2.yaml --set allow_large_run=true --role validation
# Once the protocol is fixed, final-test evaluation:
"$PY" scripts/run_attribution.py --config configs/pilot_sst2.yaml --set allow_large_run=true --role test
"$PY" scripts/run_evaluation.py --config configs/pilot_sst2.yaml --set allow_large_run=true --role test

# IMDB: use configs/pilot_imdb.yaml in the same commands.
# Yelp: provide the SAME real checkpoint/mapping consistently at EVERY stage:
"$PY" scripts/train_sae.py --config configs/pilot_yelp.yaml --set allow_large_run=true \
  --checkpoint /absolute/path/to/bert-yelp --set 'class_to_dataset_label={0: 0, 1: 1}'

# Explicit full 12-layer SST2 experiment; large training and exact interventions:
"$PY" scripts/run_experiment.py --config configs/full_sst2.yaml --set allow_large_run=true \
  --set run_training=true --set run_feature_selection=true \
  --set run_attribution=true --set run_evaluation=true
```

All important fields can be overridden using repeated `--set KEY=JSON/YAML`. Reuse exactly the same scientific config for all stages; execution flags and validation/test role do not change experiment identity. Changing model, SAE parameters, data or scientific code produces a new experiment namespace. Exact model/tokenizer and training/validation identities prevent unsafe SAE reuse. Stage locks avoid concurrent duplicate writes. There is no job scheduler or automatic multi-GPU launch.

Formal exact single-node evaluation can be expensive: cost grows with eligible feature-position nodes and examples. Candidate-universe size and ablation batching are explicit; full-dictionary intervention is not claimed cheap. No throughput or GPU budget has been validated without hardware.

## Artifacts

Results: `results/<checkpoint-and-weight-hash>/<dataset>/<experiment-id>/`.

- `manifest.json`: effective config, identities, source commits, environment, split roles and stage status.
- `data_partitions.json`: exact selected data/IDs and roles.
- `sae_quality.json`, `candidate_discovery.json`, `causal_selection.json`, `feature_effects.csv`.
- `attributions/<role>/<sample-hash>.json`: aligned tokens/scores, actual interventions, signs, ranking diagnostics and timing.
- `evaluation/<role>/<sample-hash>.json`: deletion/retention IDs, raw/envelope probability curves and metrics.
- `comp_suff_summary_<role>.json`, `figures_<role>/comparison.csv`, `figures_<role>/comp_suff_curves.png`.
- Bound SAE checkpoints and training logs under `checkpoints/`, initial and final protection snapshots under `logs/`.

Existing original SFC experiments and upstream ALTI outputs are never used as writable destinations. Completed stage artifacts are read on rerun rather than recalculated.

## Executed acceptance evidence

See `logs/TEST_REPORT.md` and `DELIVERY.json`. Final acceptance: 19 unit tests, 10 notebook code cells, 20 synthetic held-out examples across six methods, completed-stage cache check, and original-repository/package preservation audit passed. These are CPU software checks; no real-data or GPU result is claimed.

Export fresh, non-overwriting report tables/plots with:

```bash
"$PY" scripts/summarize_results.py --run-dir /root/autodl-tmp/SFC-ALTI/results/synthetic-random-tiny-bert-d40e6a8f4e/sst2/smoke-778ddd4e6d5ded
```


## BERT-SST2 训练进度 Notebook

打开 notebooks/02_BERT_SST2_Training.ipynb，可通过按钮启动独立后台训练、自动查看阶段与优化器进度，以及 loss/重建曲线和 Comp/Suff 结果。默认不启动训练。详细说明见 docs/NOTEBOOK_TRAINING.md。

## 官方 ALTI 评价入口

与官方仓库对照请使用 [03_Official_ALTI_Comp_Suff.ipynb](notebooks/03_Official_ALTI_Comp_Suff.ipynb)。
它使用 GLUE SST2 test 原顺序前1000条、直接执行官方 aupc.py 和 Notebook 汇总公式。
原 validate/test 结果使用自定义划分，已保留，但不能当作官方数据协议复现。
详见 [对齐说明和证据](docs/OFFICIAL_ALTI_PROTOCOL.md)。

## BERT-SST2 全流程 Jupyter（新增）

打开 [04_BERT_SST2_Full_Workflow.ipynb](notebooks/04_BERT_SST2_Full_Workflow.ipynb)，选择 Python (feature-circuits uv) 后运行全部单元格。模型、checkpoint、数据来源与数量均以真实表格显示；依次完成 SAE训练/加载、质量与No-op、候选发现、真实消融、六方法归因和严格官方Comp/Suff。已完成12层自动复用，进行中的同配置官方任务接管原PID。无需按钮，不重复训练或发现。

详细配置、实际数据划分、产物与验证边界见 [完整流程说明](docs/FULL_WORKFLOW_NOTEBOOK.md)。当前入口固定BERT-SST2，保持既有模型和训练设置；不会静默切换到其他数据集或权重。
