# BERT + 已有混合 SAE：复用统一方法

079 服务器 Notebook：

`/root/autodl-tmp/SFC-ALTI/notebooks/bert_imdb/09_BERT_IMDB_Reuse_Mixed_SAE.ipynb`

本次新版带输出快照：

`/root/autodl-tmp/SFC-ALTI/results/bert_imdb_reuse_mixed_sae_20261024_v1/notebook_snapshots/09_BERT_IMDB_Reuse_Mixed_SAE.executed.ipynb`

选择 `Python (feature-circuits uv)` 内核，运行全部单元。同一配置附着已运行的后台任务或读取已完成结果；修改实验设置必须填写新的 `EXPERIMENT`。后台阶段完成后自动保存结果快照，进度单元可单独刷新。

## 已核实的停止原因

IMDB v1 在 2026-10-24 12:09:20 +08 完成独立节点验证后，因 Stage A 科学门槛未通过停止，状态为 `completed_with_failed_gates`。这不是 CUDA、服务器离线或 Notebook 异常。

- 12/12 层 SAE 的跨 checkpoint 重建适配质量通过，每层验证 n=128；没有重训 SAE 或分类器。
- 独立节点验证 n=256，Layer11 / CLS / Top32 总体 Faithfulness=0.539483，要求 >=0.8；负类 0.502891、正类 0.572676，要求 >=0.7；四个固定折也均低于 0.7。
- 节点 Completeness=0.922376，是补集残留比例。预测保持率 0.996094 不等于 Margin 恢复率达到门槛。全节点恢复最大 logit 误差 9.54e-7，no-op 检查通过。
- 因此因果权重拟合、IG preflight、正式 SAE Comp/Suff 尚未执行；缺失结果不会填值，不降低门槛强行通过。
- 原始 ALTI 已独立完成：N=371，Comp=0.308072036，Suff=0.031292912。该冻结官方 test 前缀的合格样本全部为负类，仅代表这个分区。

## 原则：算法共用，变化在 Jupyter 配置

统一入口为 `scripts/sae_concept_workflow.py`。原 IMDB 专用脚本已经缩减为兼容入口，没有第二套 IMDB 评价算法或 Notebook 内嵌调度实现。

Jupyter 第一个代码单元集中设置：`DATASET`、`CHECKPOINT`、`REVISION`、`SOURCE`、`PARTITIONS_PATH`、`PROFILE_PATH`、`EXPERIMENT` / `OUTPUT`、`STAGE`，以及 Top-K、候选数、各分区预算和积分预算。配置序列化后交给同一后台工作流；自动 Notebook 快照读取后台实际配置。改模型、分区或方法设置需要新输出目录；同一内核中的不同 Notebook 句柄互不共享实验配置。

数值实现继续调用已有模块：

- `sfc_alti/evaluate_sae.py`、`train_sae.load_sae`：重建评价和只读加载原 SAE，保留原训练模型身份。
- `sfc_alti/causal_feature_selection.py`：发现、单节点干预和特征选择。
- `scripts/sfc_concept_ig_workflow.py`：节点门槛、权重、IG、官方 Comp/Suff 入口。官方入口新增 dataset 标签参数，默认行为仍为原 SST2。
- `scripts/mixed_sae_workflow.py::evaluate_formal`：原汇总、置信区间、配对比较与排名；可显式传入已有比较方法，默认 SST2 比较顺序保持原样。
- `sfc_alti/concept_integrated_gradients.py`、`official_comp_suff.py` 及上游 ALTI 评价器：不改积分、Token 排名、扰动、概率曲线和聚合公式。

本轮共用入口选择只比较相同目标分类器的原始 ALTI，不混用 SST2 分类器的历史 D2/IG 数字。对新的分类器重新选择特征和拟合因果权重，已有 SAE 权重始终只读使用。

## 可追溯性与检查范围

服务器旧脚本、原 Notebook、原已执行快照和 SHA256 已归档至：

`/root/autodl-tmp/SFC-ALTI/exports/workflow_refactor_20261024_125526/`

旧实验的输出目录和科学结果保留，新版结果展示只新增 `notebook_snapshots` 文件。旧运行来自归档中的旧代码，不把它冒充为重构后代码跑出的新实验。

检查包括 12 项本地配置/来源/保护检查；3 条固定测试记录上原 SST2 汇总、置信区间及比较顺序完全一致；1 条真实 BERT-IMDB 样本在旧 IMDB、旧 SST2 路由与共享评价器下概率曲线和 Comp/Suff 完全一致；加入特征数诊断后的 Notebook 在正式内核执行 9/9 个单元，0 异常。这些回归检查不代表新的正式实验，也不改变 Stage A 失败结论。

回归结果：`exports/workflow_refactor_20261024_125526/checks/evaluator_regression/regression.json`。

最终原文件校验：`exports/workflow_refactor_20261024_125526/checks/final_verification.json`。

## 停止后的开发集诊断

原 SAE、同一候选排序、同一 256 条 development 数据、原固定参考与官方干预函数，均保持不变。只改变保留的特征数量：

| 保留条件 | 总体 F | 节点 Completeness |
|---|---:|---:|
| Top-32 | 0.539483 | 0.922376 |
| Top-64 | 0.549806 | 0.924616 |
| Top-128 | 0.587336 | 0.917907 |
| 全部 256 个候选 | 0.643610 | 0.904488 |
| 全字典 49,152 个 SAE 特征 | 0.990345 | -0.272967 |

Top-32 精确复现原 F，绝对误差为 0。全节点恢复最大 Margin 误差为 1.91e-6。全字典条件仍使用相同 mean-error 基线，不是严格数学上界；归一化 Margin 比率也不是概率，不要求落在 [0,1]。

这些结果说明当前 SAE 整体在该开发集与该基线下可恢复接近原模型的 Margin，而当前稀疏特征集合恢复不足。增大现有 256 候选中的 K 还不足以达到原门槛。下一步建议单独扩大候选池到 1024/2048，复用完整 discovery 分数与同一特征选择方法，在开发数据上诊断；不能保证新候选池或更大的 K 一定通过。修改后的设置需要独立确认，正式测试不参与选择。

这条曲线保存在：

`results/bert_imdb_reuse_mixed_sae_20261024_v1_node_count_diagnostic_20261024_131238/`

Notebook 新增“可选：开发集上的特征数诊断”，默认只显示已完成结果。首个配置单元的 `RUN_NODE_DIAGNOSTIC=True` 才执行，`DIAGNOSTIC_K_VALUES` 和 `DIAGNOSTIC_ALL_FEATURES` 控制条件。结果写入新的独立目录，不启动训练、不改原门槛、不跑正式测试。实现共用 `sae_concept_workflow.diagnose_node_counts` 与原 `BertBridge` / `aggregate`，没有新增每数据集一套的算法。

1024/2048 候选的重新选择与正式 Concept IG 尚未执行。


## 1024 候选与独立确认：v2

服务器 Notebook：`/root/autodl-tmp/SFC-ALTI/notebooks/bert_imdb/10_BERT_IMDB_C1024_K_Search.ipynb`。

新输出：`/root/autodl-tmp/SFC-ALTI/results/bert_imdb_reuse_mixed_sae_c1024_ksearch_20261024_v2/`。

通过同一共享入口和 Notebook 配置启动。复用同一 BERT-IMDB、原12层混合 SAE、已完成的 SAE 重建验证和371条原始 ALTI 缓存。完整 discovery 分数已覆盖全部49152维，可直接扩大候选池到1024；新的因果干预仍使用原128条 causal_validation。排名、随机对照和激活匹配对照从原共享模块原样抽出，CPU多层回归以及原真实256候选对照均精确一致。

预设 K=[32,64,128,256]，每个 K 保留原 Stage A 全部门槛和相同大小的随机/匹配对照。开发集仍为原256条。只选择通过全部规则的最小 K；没有任何 K 通过就停止，不执行独立确认或正式 IG。

独立确认集在 K 比较前冻结：固定版本 IMDB official test 原始下标>=1000，排除项目所有既有 data_partitions 文本、正式前1000条和重复文本，按 seed42 盐化哈希顺序选择长度<=200的正负各128条。确认不参与选择 K；确认失败就停止，不换另一个 K 继续试。通过确认及原权重/积分门槛后，才自动执行原371条正式分区的 Concept IG Comp/Suff。

进度、各 K 的 Stage A、冻结决策及确认来源分别位于 status.json、search/tuning、search/selection_decision.json、search/confirmation_protocol.json。后台完成或失败后会自动生成结果快照。新 Notebook 的所有运行参数仍集中在第一个配置单元。上一次失败的准备检查已归档：原 SAE-validation 必须保留训练侧截断200规则，不能误按正式 attribution 的跳过规则检查；修复没有删改任何样本或门槛。

## 刚核实的 SST2 结果

同一 BERT-SST2 分类器，正式评价 n=1000：混合 SAE 加权 Concept IG 为 Comp=0.346193643、Suff=0.029655998；原 SAE 在同一干净 discovery/causal 数据上重算为0.342240854/0.029622528；原始 ALTI 为0.282599260/0.049857355。混合减原 SAE 的 Comp 差值0.003952789，配对样本bootstrap95%区间[-0.000021107,0.007758913]；Suff差值0.000033470，区间[-0.002680811,0.002940577]。均跨0，不能据此认定混合训练稳定提升。

独立 development n=256，Layer11/CLS/Top32：混合 SAE F=0.817201、节点补集残留C=0.602603；原 SAE 同数据重算F=0.984984、C=0.344729。SST2分支 Stage A/B/IG 门槛都通过。原始CSV只读副本在本地 sst2_reference_20261024 文件夹。12层混合SAE重建质量在SST2各128条上全部通过，VE范围0.991050-0.996047、预测保持均为1；这些重建样本与256条节点验证、1000条正式评价分别统计。


v2 本轮已完成（2026-10-24）：1024 个候选均已测量，causal_validation n=128、每个K的development n=256。K=32/64/128/256 的总体 F 分别为0.539483/0.549806/0.588726/0.624441，节点 C 为0.922376/0.924616/0.917509/0.912501。四组都未通过原门槛，selected_k=null；独立确认只完成冻结（正负各128），没有进入模型验证；正式IG未执行。扩大候选池未使这些K通过，且 K=256 的联合恢复低于旧256候选池的0.643610，不能假定候选增多会单调改善联合恢复。来源完整性417文件通过，原1547个结果文件无变化。Notebook正式内核10/10单元执行无异常；原门槛失败是科学结果，不是Notebook执行失败。最终带输出副本和原始K表在本地c1024_ksearch_20261024目录，服务器路径同上。
