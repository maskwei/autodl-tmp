# BERT Module-Aware Sparse Feature Circuit 本地实现与实验报告

日期：2026-10-29。工作区根目录记为 `.`（包含 `SFC-ALTI/`、`feature-circuits/`、`transformer-contributions/`）。

**状态总览（如实区分）**

| 类别 | 状态 |
|---|---|
| 代码实现 | 已完成（本报告列出的所有文件） |
| 语法与未定义名静态检查 | 已通过（py_compile + AST 未定义名检查） |
| 单元测试 `tests/test_module_circuit.py` | **已编写，未运行**：本地只有代码、没有 Python/torch 环境，按要求不在本地安装 |
| 真实模型实验（L10→11、L9→10→11） | **未运行**：模型权重、SAE Checkpoint、`manifest.json` 等只在服务器上。需在服务器执行第 H 节命令；结果和 `report.md` 由脚本根据实际产物自动生成 |

旧运行 `original_sst2_20261028_v2`（零参考、单样本）的结果保留不动，本次不覆盖任何已有结果或 Checkpoint。

---

## A. 现有代码复用了什么

| 功能 | 本地文件及函数 | 原状态 | 本次处理 |
|---|---|---|---|
| BERT 加载 | `SFC-ALTI/sfc_alti/model_loader.py::load_model, encode` | 已有 | 直接调用 |
| SAE 加载 | `SFC-ALTI/sfc_alti/train_sae.py::load_sae` | 已有 | 直接调用（同时校验 SHA256） |
| SAE Error | `bert_module_graph.py::ModuleGraph`（z=E(h)，e=h−D(E(h))，D(z)+e） | 已有 | 保留原语义 |
| Attention / MLP / Residual / LayerNorm 节点 | `bert_module_graph.py::ModuleGraph._build`、`capture_original` | 已有（显式算子 DAG 和 Hook 对照） | **修改**：支持任意起始层；每个算子标注 `linear`；新增 `reference_states`、`zero_states`、`disable_tf32` |
| 前向一致性 | `bert_module_graph.py::forward_gate`，`feature_ablation.py::validate_noop` | 已有 | 保留；No-op 结果计入门禁；记录 dtype 和 device |
| 节点归因 | `bert_module_attribution.py::make_nodes` | 已有（零参考） | **修改**：改用参考方向；补充 `module_type`、`node_role`、`branch_id`、`selection_reasons` 字段 |
| 边归因 | `bert_module_attribution.py::direct_edges` | 已有（零参考一阶） | **修改**：结构依赖全集 + exact local patch 边权，同时保留一阶值 |
| 特征候选 | `make_nodes` 内每位置 top-3 | 已有（过窄） | **新增** `choose_features`：全局 top-K、每位置 top-1、L11 种子、自顶向下扩展 |
| 跨层总影响 | `bert_module_attribution.py::total_feature_edges` | 已有 | 修改为参考方向；仍不进入邻接图 |
| 单边重放 | `edge_calibration.py::replay_edges, faithfulness_metrics` | 已有，但只在 `F:\Code\feature-circuits\sfc_alti\` 的副本里，且从未在真实 BERT 上运行 | **原样复制**到 `SFC-ALTI/sfc_alti/` 后调用 |
| 单节点特征消融 | `feature_ablation.py::ablate_nodes` | 已有 | 作为显式图零替换的独立对照 |
| 单层特征梯度 | `sfc_attribution.py::feature_attribution` | 已有 | 作为显式图梯度的独立对照 |
| 官方收缩 | `feature-circuits/activation_utils.py::SparseAct.__matmul__` | 官方 | 节点 IE 收缩对照 |
| 写入与哈希 | `circuit_graph.py::write_json, digest`，`io_utils.py::canonical_hash` | 已有 | 直接调用 |
| 可视化 | `module_circuit_plotting.py` | 已有 | **修改**：层数泛化、模块类型统计、阈值可达性、按阈值搜索实际路径、Feature/Error 总影响图 |

调用关系：`scripts/run_module_circuit.py::run` → `load_model` / `load_sae` → `forward_gate` → `feature_attribution`（对照）→ `reference_states` → `choose_features` → `make_nodes` → `direct_edges` → `module_circuit_validation.*`（其中 `replay_edges` 来自 `edge_calibration`）→ `export_views` → `write_report`。

## B. 参考了哪些已有研究

| 来源 | 实际读取的代码 | 复用或适配 | 不能直接复用的原因 |
|---|---|---|---|
| Sparse Feature Circuits，arXiv:2403.19647；github.com/saprmarks/feature-circuits（本地 `feature-circuits/`） | `attribution.py::_pe_attrib`（节点 `delta @ grad`；patch 为空时 delta=−clean，否则为 patch−clean）、`jvp`；`activation_utils.py::SparseAct` | 节点 IE 定义；边 IE 采用"下游梯度 · 局部响应 · 干预方向"的形式；Error 作为向量节点 | 官方 `patching_effect` 和 `jvp` 依赖 NNsight Envoy 和 SAE submodule 输入约定，表达不了 QKᵀ、Head、显式 Add 这类局部算子。所以执行入口用自己的显式 DAG，用 `SparseAct` 和既有函数做数值对照 |
| 同上，issue #10 / #16（上一轮运行记录过链接） | 本次未重新联网阅读 | 沿用 stop-gradient 直接路径隔离的思路：co-parent 设为 detached clean leaf | — |
| Circuit Tracer（github.com/decoderesearch/circuit-tracer） | **本次没有读取源码**（未联网核查） | 未复用 | 它基于 Transcoder，本任务禁止替换 SAE；它的图影响传播属于下一阶段 |
| Hierarchical Attribution，arXiv:2405.13868 | **本次没有读取原文和代码** | 只借用了"高层种子自顶向下筛选、避免稠密展开"这一思想，在 `choose_features` 里自行实现 | 不假设 BERT 模块图具有该论文依赖的线性性质 |
| HF Transformers BERT | 服务器实际安装的 `modeling_bert.py`（4.45.2，上一轮 M0 已审计；本次运行会记录其哈希） | 按实际 eager 计算顺序构建 | 不使用最新主干源码 |

## C. 实际修改的文件

修改：
- `SFC-ALTI/sfc_alti/bert_module_graph.py`
- `SFC-ALTI/sfc_alti/bert_module_attribution.py`
- `SFC-ALTI/sfc_alti/module_circuit_validation.py`
- `SFC-ALTI/sfc_alti/module_circuit_plotting.py`
- `SFC-ALTI/scripts/run_module_circuit.py`

新增：
- `SFC-ALTI/sfc_alti/module_circuit_report.py`（只从已保存产物生成 `report.md`）
- `SFC-ALTI/sfc_alti/edge_calibration.py`（从现有本地副本原样复制，未改内容）
- `SFC-ALTI/tests/test_module_circuit.py`
- `SFC-ALTI/docs/MODULE_AWARE_CIRCUIT_REPORT.md`（本报告）

修改前的版本备份在 `SFC-ALTI/exports/module_aware_mean_ref_20261029/before/`。

## D. 生成的 BERT 计算图

每层的算子（每个都是真实张量节点，并标注所属模块）：`input → attn_skip`（Skip 分支）；`q, k, v`（Head×Position×64）→ `scores`（QKᵀ/√d，Head×query 行）→ `masked_scores` → `probabilities`（完整 Softmax）→ `head_context`（P·V）→ `attention_output`（合并 Head）→ `attention_projection`（主分支）→ `attention_add` → `attention_ln` → SAE `features` + `error` → `reconstruction` → `mlp_skip`（Skip 分支）、`mlp_dense → mlp_gelu → mlp_output`（主分支）→ `mlp_add` → `mlp_ln` → `output`。最后一层之后接 `CLS → pooler_dense → pooler_tanh → dropout → classifier → margin`。

- QK 路径（scores、probabilities）和 OV 路径（v → head_context）是两个独立的算子。
- 跨位置依赖只存在于 `k → scores` 和 `v → head_context` 两处，由 `depends()` 结构规则限定。Head 之间互不相连。
- Residual 的主分支和 Skip 分支分别是 Add 的两个父节点。Add 本身是线性算子，所以两条入边之和恰好等于 Add 节点的一阶 IE（实验中会检查可加性，确保没有重复计入）。
- LayerNorm 每次都调用真实模块，不固定均值和方差。
- SAE 分解后没有 h → reconstruction 的旁路。Error 始终是 768 维向量，未展开的特征以每位置一个 `feature_group` 节点保存。

节点字段：`node_id, sample_id, site, layer, position, node_type`（沿用历史类型名）、`module_type`（任务要求的标准名：sae_feature / sae_error / attention_head / attention_output / mlp_intermediate / mlp_output / residual_skip / residual_add / layernorm / output 等）、`node_role`（activation 或 sae_coordinate）、`module_name, head_id, feature_id, branch_id, tensor_shape, activation_reference, attribution_value, actual_patch_effect`。

## E. 是否完成真实跨层边归因

**代码已完成，真实模型运行待服务器执行。**

关键修正：上一轮实测（`original_sst2_20261028_v2`）中，50 条 Residual Add→LN 边的 |IE| 都 ≤ 3.05e-7，50 对 Residual 分支边之和都 ≤ 4.8e-7。原因是 LN 对缩放不变，J_LN·x ≈ γ(x−μ)/σ·ε/(var+ε) ≈ 0，而零参考的干预方向 −x 正好是缩放方向。本次做了两处修改：

1. **参考状态**：取同一 token 长度的参考输入（来自非测试、非电路样本的 discovery → causal_validation → validation → train），把它们各自经过同一张显式图，按 site / position / head 逐元素求平均。这相当于按位置对齐的 SFC mean ablation，Attention 行和 Head 的形状天然一致。
2. **边权** `edge_ie_signed = ⟨∇_d M（clean）, f_d(u←r_u, co-parents clean) − f_d(clean)⟩`。对 LN、Softmax、GELU、SAE ReLU 和 tanh 精确保留非线性；对线性算子，它和一阶值 `edge_ie_first_order` 完全相等。两者都会保存。

跨层 Feature→Feature 的总影响（9→10、10→11、9→11）单独保存在 `edges/<phase>/<sample>_total_effects.json`，标记为 `is_direct_dependency=false`，不与直接边相加。跨位置边的实际例子会出现在运行产物的 `edges/` 和 `validation/.../edge_interventions.json` 中（`cross_position=true`）。

## F. 验证项目（运行时作为门禁；任何一项失败就停止后续实验）

| 检查 | 实现位置 | 状态 |
|---|---|---|
| Forward Equivalence（原始 / Hook / 显式算子 / SAE 分解，含 logits 和边界梯度；记录 dtype 和 device） | `forward_gate` | 待服务器运行 |
| SAE No-op | `validate_noop`（每层） | 待运行 |
| SAE Reconstruction | `forward_gate`（`L*:reconstruction`） | 待运行 |
| JVP / 有限差分 / VJP 收缩 / exact-local 复算 / 路径积分收敛 | `local_edge_checks`（要求 attention、mlp、residual、layernorm 四类全覆盖，含跨位置 K、V） | 待运行 |
| 参考诊断：零参考与当前参考下 Add→LN 边权的对比；Residual 分支抵消率；可加性 | `reference_diagnostics`（门禁：LN 边非退化、可加） | 待运行 |
| Feature / Error 跨层总影响的有限差分 | `feature_total_checks` | 待运行 |
| Module Intervention：Attention 主分支、Skip 分支、Add（LN 输入）、LN 输出、MLP、Head、Pattern、Feature、Error | `node_interventions`（Feature 额外与 `ablate_nodes` 对照） | 待运行 |
| 单边因果干预（目标端重放）、高低分匹配对照、Spearman 相关、符号一致率 | `edge_interventions` | 待运行 |
| 边级 keep / complement / 等预算随机电路 | `edge_circuit_faithfulness` | 待运行 |
| 跳层隔离、重复前向与梯度逐位一致、JSON 回读 | runner | 待运行 |
| 单元测试（fixture tiny BERT + 随机 SAE；包括复现零参考退化、验证 mean 参考修复） | `tests/test_module_circuit.py` | 已编写，待运行 |

## G. 结果文件路径（运行后生成）

`SFC-ALTI/results/circuit/bert_sst2/module_aware_circuit/<run_id>/`：
`config.json, source_manifest.json, status.json, statistics.json, protected_integrity.json, complete.json, report.md`，以及 `nodes/<phase>/sNN.json`、`edges/<phase>/sNN.json`、`edges/<phase>/sNN_total_effects.json`、`graphs/<phase>/sNN.json`、`tensors/<phase>/sNN/{activations,gradients,reference,edge_derivatives}.pt`、`validation/<phase>/sNN/*.json`、`figures/<phase>/sNN/*.svg`、`logs/run.log`、`cache/`（断点续跑用）。其中 phase 为 `two_layer` 或 `three_layer`。

## H. 运行方法（在服务器上，从工作区根目录执行，全部使用相对路径）

```bash
cd <工作区根目录>                 # 即包含 SFC-ALTI/ 和 feature-circuits/ 的目录
source activate-feature-circuits.sh  # 使用已有环境，不重新安装

# 1) 单元测试（不需要真实 Checkpoint，约 1 分钟）
cd SFC-ALTI && python -m unittest tests.test_module_circuit -v && cd ..

# 2) M1/M2 冒烟：1 个样本，只跑 L10→11
python SFC-ALTI/scripts/run_module_circuit.py --run-id smoke_m2_20261029 --samples 1 --through m2

# 3) 正式：4 个样本，L10→11 + L9→10→11 + 稀疏化 + 可视化 + 干预 + 边级电路
python SFC-ALTI/scripts/run_module_circuit.py --run-id mean_ref_v1 --samples 4 --device auto
```

同一个 `--run-id` 重跑时，会校验配置和哈希，然后从缓存续跑；配置或代码一旦变化就拒绝复用缓存，需要换一个新的 run-id。`--reference zero` 只用于复现历史的退化设置。

## I. 限制

- 真实模型实验和单元测试都还没有执行（原因见文首）。`report.md` 中的数值全部来自运行产物。
- 参考状态是"同长度参考输入的逐元素均值"，不是某一次真实前向；结论依赖这个参考策略，这一点已写入每个节点和每条边的 `reference_strategy` 字段。
- 边权是"局部精确、下游一阶"：下游梯度固定在 clean 点。完整的非线性下游效应由单边重放干预单独测量，不把两者混为一谈。
- 每个位置只单独展开有限个特征，其余合并为 `feature_group`。
- Circuit Tracer 和 Hierarchical Attribution 本次没有读取源码或原文。
- 范围限于 L9–L11、少量样本，不代表全部 12 层或跨样本的统计结论。

## J. 下一阶段的接入接口（本次不实现传播）

自顶向下传播应读取：
- `nodes/<phase>/sNN.json`：用 `node_id, site, layer, position, head_id, feature_id, module_type, branch_id, attribution_value, actual_patch_effect` 定位节点；`feature_group` 需要按 `excluded_feature_ids` 解码。
- `edges/<phase>/sNN.json`：使用 `source_node_id, target_node_id, edge_ie_signed, edge_ie_first_order, edge_kind, is_direct_dependency, metric_sensitive_target, reference_strategy`。
- `graphs/<phase>/sNN.json`：其中的 `operations`（父子关系，可用于拓扑排序，以及 `linear_in_each_parent`）。
- `tensors/<phase>/sNN/`：原始激活、梯度和参考状态。

总影响文件不能与直接边相加；Residual 两个分支的边权之和等于 Add 节点的 IE，不能再额外重复计入 Add。
