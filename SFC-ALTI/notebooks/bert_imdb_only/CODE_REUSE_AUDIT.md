# BERT-IMDB only：代码复用与配置审计

审计日期：2026-10-25。以下路径均以实际在线读取的 `/root/autodl-tmp/SFC-ALTI/` 为根。
本地原始证据：`imdb_experiment/strict_reproduction_20261025/live_audit.json`；逐文件源码与 SHA256 已保存。

## 本次入口

`notebooks/bert_imdb_only/14_BERT_IMDB_Only_SFC_Concept_IG.ipynb`。
命名接续已有 13 号 Notebook，但目录与旧混合 SAE 实验分开。
新结果：`results/bert/bert_imdb_only_sst2_protocol_20261025_v1/`。
没有新建 IMDB Trainer、Faithfulness、IG 或 Comp/Suff 算法脚本。
新增 `scripts/execute_parameterized_notebook.py` 仅为通用 nbclient 调度及逐单元输出保存器。

## 真实复用对照表

| 实验阶段 | SST2 已有代码和真实入口 | 是否直接复用 | 必要适配/边界 |
|---|---|---|---|
| 模型加载 | `sfc_alti/model_loader.py::load_model`, `encode`, `eligible_rows` | 是 | Notebook 传 checkpoint/revision/dataset/class mapping；核对历史模型指纹 |
| IMDB 数据读取 | `sfc_alti/data_loader.py::load_data` | 最小参数化 | 新增可选 `source_datasets`，传已验证 hash 的既有 IMDB parquet DatasetDict；默认 Hub 读取不变，分桶/排序/去重/截断全部原样复用 |
| SAE 训练 | `sfc_alti/train_sae.py::train_or_load`；正式运行由 `scripts/sae_resume.py::install`, `train_or_load` 接管；`StandardTrainer` | 是 | 调用通用 trainer，独立 experiment_id；不使用限定 SST2 的 runner |
| SAE 断点 | `scripts/sae_state.py::snapshot`, `restore`, `save_latest`；`sae_resume.train_or_load` | 是 | 原优化器、scheduler、buffer/RNG 全状态；Notebook 包装原保存调用，额外保留最终及倒数第二验证点 SAE 权重 |
| SAE 质量验证 | `sfc_alti/evaluate_sae.py::evaluate_sae`；`sfc_alti/feature_ablation.py::validate_noop` | 是 | 原 VE/MSE/L0/预测保持率/CE 门槛；不重写公式 |
| SFC 特征发现 | `sfc_alti/causal_feature_selection.py::discover_features`；`sfc_alti/sfc_attribution.py::feature_attribution` | 是 | IMDB 新 SAE/发现数据，每层 256；`record_nodes=False` 只省略可再生的逐节点 IE 存储，原候选排序不变 |
| 因果消融 | `causal_feature_selection.py::validate_candidates`, `active_nodes`；`feature_ablation.py::ablate_nodes` | 是 | 原全有效 Token 节点，固定原预测类别、zero 单节点 reference、保留重建误差；按层缓存 |
| Top-K/随机/匹配对照 | `causal_feature_selection.py::select_feature_sets` | 是 | 每层 Top-32；原 abs(mean 单节点累积效应) 排序与匹配，不复制 SST2 Feature ID |
| Faithfulness/Completeness | `scripts/bert_figure3_validation.py::official_functions`, `make_reference`, `BertBridge`, `aggregate`；`scripts/sfc_concept_ig_workflow.py::stage_a` | 是 | 直接使用原 Mean Ablation、error/complement 和 ratio-of-means；Notebook 组装层位上下文 |
| Layer Selection | `sfc_concept_ig_workflow.py::stage_a` 及冻结 `stageA_gate` | 部分 | 全部 12 单层 + 0–11/4–11 组合分别在诊断/确认集评价；原工程没有可直接调用的“唯一最优层”决策 API，不创造综合评分或最大 F fallback |
| 类别条件因果权重 | `sfc_alti/concept_integrated_gradients.py::effect_records`, `fit_frozen_weights` | 算法存在，尚未接通新目标 | 当前 reader 固定 Layer11/CLS；其他层需最小参数化并验证，不能复用 SST2 权重 |
| Concept IG | `sfc_alti/concept_integrated_gradients.py::ConceptIG` | 算法存在，条件复用 | 原生 hook 固定 Layer11/CLS；多层不受原实现支持。新 Notebook 不调用旧 JoinedIG 或创造聚合 |
| 六种 ALTI 基线 | `sfc_alti/compute_attributions.py::compute_sample`；原 `official_compare_all.py::main` | 模块存在，CLI需适配 | 六种真实 token scoring 已有；官方 CLI 主入口仍限制 SST2，不能直接把它标为已支持 IMDB 九方法 |
| Comp/Suff | `scripts/official_comp_suff.py::upstream_evaluator`, `notebook_metrics`；上游 `aupc.py::main` | 核心可直接复用 | 评价 adapter 已接受实际 model/tokenizer/dataset/methods，后续只接冻结 IMDB 分区；不复制公式 |
| 结果分析 | `sfc_concept_ig_workflow.py::collect_comparison`, `figures`, `report`；`scripts/mixed_sae_workflow.py::evaluate_formal` | 部分 | 原九方法汇总与 bootstrap 存在，但报告/上下文中有 SST2/Layer11/旧结果路径，待目标冻结后适配来源；不引用旧模型数字 |

以上“存在/可复用”不代表本次对应阶段已运行。

## 实际 SST2 → IMDB 配置

| 项目 | 已验证 SST2 基线 | 本次 IMDB |
|---|---|---|
| Checkpoint | `textattack/bert-base-uncased-SST-2` | `textattack/bert-base-uncased-imdb` |
| resolved revision | `95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2` | `c70b9f391af2067f7eff69a03940218bba9b8d39` |
| 模型权重 SHA256 | 保存在原 manifest | `70933b4c724a76bba02facda476d1c598bf45007cce0d9e20b31f79b9210671d` |
| 模型指纹 | `c8e6ef4b0787e709f690ef19fcb85020eae30d740a738f29496f0b9df32777ba` | `fd82ba828545cf1e6689bfe0866d67ffdc26136dd2f34b8463ebff9c1e6ef7b6` |
| Tokenizer | BertTokenizerFast | 同一加载 API，词表 hash `4d340ba6df0d188a0bc2fdae2f8f4279427ea92d4c2457be7ae8fa149027d0b4` |
| Label mapping | 原模型 manifest | 历史验证过的 0→negative/0，1→positive/1；原 config 为 LABEL_0/LABEL_1 |
| SAE | ReLU+L1，768→49152，12 层 | 完全相同，新训练；无旧混合 SAE 输入 |
| Hook | `bert.encoder.layer.{0..11}.attention.output.LayerNorm` | 完全相同 |
| 训练 | 100000 steps/layer，lr 1e-4，activation batch 1024 | 完全相同 |
| 稀疏项 | 最终 .1，warmup 1000 | 完全相同 |
| 优化器/初始化/调度 | StandardTrainer/ConstrainedAdam；原模块实现，LR warmup 500 | 直接调用，不重新实现 |
| Dead feature | 原 trainer resample_steps=5000 | 完全相同 |
| 归一化/损失 | raw post-LN；mean_tokens(sum_hidden MSE)+lambda mean_tokens(sum_feature L1) | 完全相同 |
| seed/精度 | seed42，trainer seed42+layer；原 float32/无 AMP runtime | 原接口与执行设置；续训校验 execution identity |
| 激活 buffer | 32768 tokens，half-refresh；model batch8；排除 padding，包含 CLS/SEP | 原 IndexedActivationBuffer；不改成 mixed BalancedActivationBuffer |
| SAE train | SST2 train10000 + WikiText2去重4730 | IMDB train10000 + **相同顺序、相同 hash** 的 WikiText2 4730；不一致则停止 |
| 模型输入 | max_length200；训练截断，评价超长跳过 | 完全相同；不为长影评扩大到512 |
| discovery/causal | 实际128/128，互斥训练侧分区 | 保持128/128；预先固定1500候选/角色，原长度过滤后取前128，明确登记为数据适配 |
| quality/reference | 独立 validation；quality最多128，参考128 | 128，同源参考可与质量集共享；与其他角色互斥 |
| diagnostic/confirmation | SST2小规模诊断/独立256开发验证 | 预先固定64/256，互斥训练侧数据，不使用 test |
| 单节点消融 | zero reference，原误差保留 | 相同；与联合 Figure3 的 Mean Ablation 区分 |
| 候选/Top-K | 256/32；原跨有效位置累积节点效应 | 相同；不使用1024/256或CLS-only筛选 |
| 联合评价 | role/position-aware mean，default/keep error，complement原函数 | 相同，不把单层 sufficiency 当完整跨层电路 |
| 原 Concept IG numerics | steps100，max6400，internal_batch10；adaptive Captum Gauss；atol.005+rtol.03 | 冻结保存，尚未运行；不使用旧 v2 的25600预算 |
| Comp/Suff | 官方原序前1000，>200跳过不补；ceil1/5/10/20/50%；包络；sum五drop/6 | 固定 IMDB 原序前1000，同样过滤；所有方法必须同一冻结 ID 集 |
| Bootstrap | 因果候选2000；Concept IG比较/节点1000，seed42 | 各阶段保持原配置，不能笼统统一为一种重复数 |

## 必须区分的限制

1. 旧 13 号 Notebook 是 mixed-SAE、C1024/K256、四方法及新增跨层聚合，不符合本次实验合同，未复用。
2. `notebook_training.TrainingNotebook` 和 `bert_sst2_runner` 明确拒绝 IMDB；直接调用已有通用 trainer 即可，无需复制 runner。
3. 原 quality API 没有导出逐特征 activation frequency 或每 token L0 向量。本次为通用 `evaluate_sae` 添加可选 `feature_statistics=False` 参数；默认返回不变，显式启用时仅从原有效 Token 的特征张量导出频率、每 Token L0、dead ratio。Notebook 保存于每层 `quality_feature_statistics.json`；不改变训练或门槛。
4. 原成功清理会删除完整训练状态，仅留 best.pt。本 Notebook 在原保存调用后另存 final.pt/intermediate.pt 及步数/hash；续训机制不变。磁盘不足时停止当前新实验，不删除旧产物。
5. 当前 Notebook 实际接通 A–D；E–I 必须在真实层位证据和支持情况明确后接通。不能把“算法已存在”写成完整九方法已完成。
6. 首次 prepare 已核实模型加载成功，但 `load_dataset('imdb')` 的 Hub 元数据在离线缓存不可用。必要适配仅为通用 `load_data` 增加可选 DatasetDict 输入，读取历史 manifest 已固定且逐文件 hash 校验的同一 IMDB parquet；不复制混合数据分区或 SAE。

## 执行与续算

同一 Notebook 首个单元配置 `RUN_STAGE`。后台通用 dispatcher 可由 Miniconda 的 nbclient 调度，内核仍固定 feature-circuits 环境。
运行前先审计、执行 prepare 并检查模型/数据/资源；训练/发现/诊断使用相同协议和独立新结果目录。
Notebook 输出每完成一个单元保存一次；训练单元内部的最新进度以 `checkpoints/layer_XX_attention_output_ln/resume_status.json` 和 `training_log.json` 为准。
原 trainer 在同层的 `training.lock` 下续训，不从错误断点静默重启。阶段缺失时如实保持缺失，不填零。
