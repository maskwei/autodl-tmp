# BERT 关键因果概念专属电路与 Edge Faithfulness 验证报告

日期：2026-10-29。下文路径都相对于工作区根目录 `.`。

## 状态（如实区分）

| 项目 | 状态 |
|---|---|
| M0 代码审查 | 已完成：逐行阅读了 Notebook 17、`run_module_circuit.py`、`bert_module_*`、`module_circuit_validation.py`、`edge_calibration.py`、`causal_feature_selection.py` |
| M0 读取 `mean_ref_v1` 结果 | **未完成**：本地工作区没有 `SFC-ALTI/results/circuit/bert_sst2/module_aware_circuit/mean_ref_v1/`，结果只在服务器上。本报告没有引用或伪造任何该目录下的数值 |
| M1–M3 代码 | 已完成（文件见下文） |
| 静态检查 | py_compile 和 AST 未定义名检查已通过 |
| 单元测试 `tests/test_concept_circuit.py` | 已编写，**未运行**（本地无环境） |
| M4 dev 运行、M5 独立验证 | **未运行**，需要在服务器上执行；结果会由脚本自动写入 `report.md` |

---

## Q5 / Q6：旧版 Edge Faithfulness 的零值（结论来自代码分析，待服务器数值确认）

**旧版实现**（`module_circuit_validation.py::edge_circuit_faithfulness`，保留未改）：
- 全集 = **全部结构直接边**（s00 约 14,684 条）。
- 排名池 = 其中 metric-sensitive 且 |IE| > 0 的边。
- 保留电路 C = 重放（replay）除 C 之外的所有边；Complement = 只重放 C；Empty = 重放全部边。
- F = (M(C) − M(∅)) / (M(clean) − M(∅))。

公式本身和 SFC 一致。**问题出在全集的定义上**：它把结构必经边和可选择的机制边混在同一个 Top-K 预算里。输出端是一条单链：`L11.output p0 → CLS → pooler_dense → pooler_tanh → classifier_input → logits → margin`。

1. 只要 `logits→margin` 这条边被重放，margin 就直接读取参考 logits，结果与 M(∅) **逐位相同**，F = 0。如果被重放的是这条链上的其他边，M 会变成一个与所有上游机制无关的常数。
2. 这几条链上的边 |IE| 最大，必然排在 Top 的最前面，所以 Top 一定包含它们。Top 的 Complement 恰好重放了这些边，**所以 Complement 由构造必然等于 0**。
3. 等预算的随机集合是从约 1.2 万条边里随机抽取的，几乎不可能把这几条链边都抽到，**所以 Random 由构造必然等于 0**。
4. Top 在 1%–10% 时为负，可能的原因是：保留下来的少数强边所依赖的大量同目标输入被重放到了参考值，产生了"半参考、半 clean"的不一致状态。50% 时 Top 恢复到 0.984，说明保留了足够多的机制。这些负值不能解释为电路"反向"。

因此，旧版中 Random 和 Complement 为 0 **不是因果证据，而是评价全集定义造成的伪影**（对应任务书中的第 2、3、4 种原因）。

**验证方式**：`diagnose_legacy_faithfulness` 用相同的排名和相同的随机数序列，**逐个重新抽出**旧版的电路，对每一项记录：是否含有 `logits→margin`、M 是否与 M(∅) 逐位相等、是否复现了旧值，以及 Top 中 backbone 边的数量。单元测试也会在 fixture 上断言这一机制成立。

**修正版**（`edge_circuit_faithfulness_v2`，新增函数，旧函数不动）：
- `edge_class()` 把边分成两类：
  - **可选择机制**：SAE Feature / feature_group / Error → reconstruction（D(z)+e 可加）；Residual 主分支和 Skip 分支 → Add；head_context → 合并头；q/k → scores（QK 路由，含全部跨位置 key）；v → head_context（OV 路由）。
  - **结构骨架**：其余所有边，包括 clone、LN 的输入和输出、MLP 内部的 dense→GELU→dense、mask、softmax、CLS/pooler/classifier 链。骨架边**永远保留，不进入预算**。
- 定义：
  - Full：不重放任何边。
  - Empty：所有可选择边都重放到参考值，骨架保留。
  - Complement：同一全集下只重放 C。
  - Random：按（类别 × 目标层 × 是否跨位置）分层，组成与 C 完全相同，在每层内均匀抽样。
- 门禁不变量：Full = clean，No-op（参考值取 clean 状态、重放全部可选择边）= clean，Empty 为有限值，|M(full) − M(∅)| ≥ 1e-3，否则标记为不可归一化。不变量不通过就停止，不做稀疏度比较。
- 稀疏度扫描 1%、5%、10%、25%、50%、100%（100% 用作检查：F 应为 1，Complement 应为 0，Random 应为 1）。每一档同时保存原始 margin、概念保留率、仍保留输出边的关键概念数、有效路径数和归因质量占比。

## Q1–Q4、Q7–Q9：需要服务器运行后回答

运行后，`report.md` 和 `summary.json` 会给出：
- **Q1** 各样本 Top-32 的节点、激活、上游、输出效应四种覆盖率（`target_coverage/`）。旧图（mean_ref_v1）和扩展图分别统计。旧图里有缺失的可能原因有两个：原规则只在特征"激活或参考值 > 0"时才纳入种子；另外 `features_per_position=1` 的预算较窄。扩展图强制纳入全部 Top-32 @ CLS（只强制节点，边仍由真实模型重新计算）。
- **Q2** 能追溯到 L10、L9 的比例：分别用概念条件边（concept-conditioned）和通用 margin 边两种口径统计。
- **Q3** `feature_summary_graphs/` 里按总影响排序的上游 Feature/Error，以及 `paths/`。
- **Q4** 路径上各模块类型的组成，以及模块分支干预（Head、Attention 主分支、Skip 分支、MLP、LN 输出替换）的实测效应（`interventions/`）。
- **Q7、Q8** concept_top 和 margin_top 相对分层随机的 Top−Random 差值、bootstrap 95% CI 和胜率；以及达到冻结阈值时的稀疏度。
- **Q9** 单边重放、路径特异 patch、上游特征干预、模块分支干预四类：估计值与实测值的 Spearman、MAE 和符号一致率。

还有一个值得记录的对齐事实：原 Top-32 的统计量是**所有 token 位置单节点效应的总和**，并且是在 causal_validation 划分上排名的；Concept 电路只看 CLS。为此 `causal_targets.json` 里给出了每个特征 CLS 位置的效应占比。另外两者的参考也不同：原筛选用的是单节点 SAE 消融参考，电路用的是按位置对齐的 mean 状态。这些都已在 `alignment` 字段中写明。

## Q10：可直接用于下一阶段的输入

- `concept_graphs/<sample>/{nodes,edges,concept_edge_ie,reference}.json`：Module-Level 直接图，含 margin 边权和每个概念的条件边权。
- `feature_summary_graphs/<sample>.json`：Feature-Level 汇总图，**只是汇总视图，不能与直接边相加**。
- `paths/<sample>.json`：每条路径的节点、边、各边权，以及 bottleneck 选择分数（这个分数不是因果效应）。
- `interventions/<sample>.json`：实测效应，可用于校准。

## 实际修改的文件

修改（原文件备份在 `SFC-ALTI/exports/concept_circuit_20261029/before/`）：
- `SFC-ALTI/sfc_alti/bert_module_attribution.py`：`choose_features` 增加 `force` 参数，只强制纳入节点，强制节点同时作为自顶向下扩展的目标。
- `SFC-ALTI/sfc_alti/module_circuit_validation.py`：新增 `edge_class`、`diagnose_legacy_faithfulness`、`faithfulness_invariants`、`edge_circuit_faithfulness_v2`；旧的 `edge_circuit_faithfulness` 保持不变。

新增：
- `SFC-ALTI/sfc_alti/concept_circuit.py`：目标对齐（`load_causal_targets`）、覆盖率、概念条件边（复用 `direct_edges`）、汇总图、最宽路径、路径特异 patch，以及特征 / 模块 / 单边干预。
- `SFC-ALTI/sfc_alti/concept_circuit_report.py`：汇总、bootstrap、四张图、`report.md`。
- `SFC-ALTI/scripts/run_concept_circuit.py`：dev / eval 两种模式，含冻结配置与断点续跑；复用 `run_module_circuit.Workspace` 和 `pick_references`。
- `SFC-ALTI/tests/test_concept_circuit.py`
- `SFC-ALTI/notebooks/bert_sst2_circuit/18_BERT_Concept_Specific_Circuit.ipynb`

复用的旧函数：`forward_gate`、`reference_states`、`choose_features`、`make_nodes`、`direct_edges`、`select/assign/direction/patched`、`replay_edges`、`faithfulness_metrics`、`load_model/encode/load_sae`、`bootstrap_ci`、`plot_nodes`、`write_json/digest/canonical_hash`。

## 运行命令（在服务器的工作区根目录执行）

```bash
source activate-feature-circuits.sh
cd SFC-ALTI && python -m unittest tests.test_module_circuit tests.test_concept_circuit -v && cd ..
python SFC-ALTI/scripts/run_concept_circuit.py --mode dev  --run-id concept_dev_v1  --source-run mean_ref_v1
python SFC-ALTI/scripts/run_concept_circuit.py --mode eval --run-id concept_eval_v1 --frozen-from concept_dev_v1 --samples 50
```

dev 和 eval 的数据隔离：dev 使用 mean_ref_v1 的 4 个 discovery 样本。eval 默认从 `validation` 划分（SAE 验证集，从未用于电路或特征筛选）取样，并排除 dev 样本、causal_validation 中的筛选样本以及所有参考样本。eval 只接受修改样本数；`circuit_fraction` 按预先声明的规则在 dev 上确定：取 concept_top 均值达到 0.8 的最小预算。

## 已知局限

- 所有实验数值都要等服务器运行后才有。
- 边权和路径分数是一阶、局部的选择依据；因果结论以重放和干预的实测为准。
- 路径特异 patch 只沿列出的直接边传播变化，不包括经由其他并行路径的交互。
- 每个样本默认只分析 4 个概念：取在 CLS 位置激活、且实测输出效应最大的 Top-K 特征。
- 范围限于 L9–L11，不涉及贡献传播、Token IG 或 Comp/Suff。

---

## 修正记录 v2（2026-10-29，依据 concept_eval_v1 的结果）

concept_eval_v1（50 个独立样本）暴露了以下问题。v1 结果保留不动，仅供对照；修正后需要用新的 run id 重跑 dev 和 eval（`concept_dev_v2` / `concept_eval_v2`）。

1. **concept_top 的 margin 忠实度约等于 0（49/50 个样本正好为 0）**。原因：概念条件边权只对概念上游的边非零；概念自身的 `feature→reconstruction` 边，以及 L11 CLS 位置 MLP 残差加法的两个输入，都位于 z_c 下游，边权恒为 0，于是被排到最后。电路因此在读出处被切断。修正：把这条"概念输出路径"排在最前面（按 margin |IE| 排序），并计入同一个预算。分层随机对照在同一层里也会抽到这些边（L11 CLS 的读出分支在各自层内唯一），所以比较仍然公平。路径写入 `concept_graphs/<样本>/concept_output_route.json`。
2. **`circuit_fraction` 被冻结为 1.0**。原因：`pick_fraction` 没有排除用于自检的 100% 档。修正：只在小于 1 的预算中选择；eval 模式会拒绝 1.0，也会拒绝缺少新参数的旧冻结配置。
3. **margin_top 的归一化值不稳定**（均值为负、CI 很宽）。原因：部分样本的分母 |M(full)−M(empty)| 很小。修正：预先声明 |M(full)−M(empty)| ≥ max(0.1·|M(full)|, 0.1) 才进行归一化，否则记为 None。报告同时给出中位数 [IQR] 和原始恢复量 M(C)−M(empty)。
4. **约一半被分析的概念没有上游连接**。原因：概念按实测效应选取，会选到"在该输入上未激活、但参考值大于 0"的特征，这类特征上游梯度全为 0。修正：只分析激活的概念（z>0）；未激活的 Top-K 单独统计在 `target_coverage/*.json → inactive_targets` 中。
5. **Complement 正好为 0**。原因：L11 CLS 的读出加法是单点瓶颈。修正：每个电路都记录 `kept/complement_cuts_readout` 和 `*_equals_empty_exactly`，报告中单列，不作为因果证据。

v2 修改的文件：`sfc_alti/module_circuit_validation.py`（新增 `readout_edges`，`edge_circuit_faithfulness_v2` 加入归一化规则和瓶颈标注）、`sfc_alti/concept_circuit_report.py`、`scripts/run_concept_circuit.py`、`tests/test_concept_circuit.py`、Notebook 18。所有结果仍然写在 `results/circuit/bert_sst2/` 下。
