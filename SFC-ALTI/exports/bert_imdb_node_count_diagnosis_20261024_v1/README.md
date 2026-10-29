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
