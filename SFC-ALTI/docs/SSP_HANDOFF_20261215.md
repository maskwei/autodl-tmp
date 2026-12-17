# SSP 研究交接 · 从内部计算边界到输入忠实性

更新于 2026-12-15。适用于 SFC-ALTI 项目的下一次会话。

## 1. 接手先读

> 用户确定的研究目标是“SAE 动态稀疏性能够让原本因稠密维度爆炸而算不动的内部逐层 Shapley 博弈传播变得可计算，并且计算出来的归因结果具有可靠的解释意义。”

研究名暂用 Sparse Shapley Propagation（SSP）。目标按 CCF B 类会议规划。核心证据有两部分，一是同等资源和排列预算下 Dense 无法完成而 SAE 完成，二是这些新增可计算任务有可信的内部归因及输入证据。只报加速倍数不够。

**当前停在 Notebook 42 的 pilot。** 本地有 Notebook 41 的 28 个任务，未发现 `results/ssp_propagation_42/`。42 已编写并静态审核，服务器是否执行未知。43 尚未创建。接手时先看用户是否已下载 42 的结果。有结果就优先分析，未取得结果时不要假设预检或实验已通过。

最新取舍是先完成 42 的误差定位，再实现 43 的输入 Token 归因和 Comp/Suff。完整 SFC 风格电路、边矩阵、高阶交互与 OP-SAE 暂留作扩展。保留内部特征消融，避免只用输入指标证明内部解释有效。

### 工作方式

- 本地项目根目录为 `F:\Code\autodl-tmp\SFC-ALTI`，AutoDL 项目根目录为 `/root/autodl-tmp/SFC-ALTI`。用户自行上传、运行和下载。默认本地只编辑和静态核对，不运行 Python、训练或 GPU 实验。
- 区分已写代码、静态检查、服务器运行、初步观测和正式结论。保护历史结果，改实验协议或指纹后用新 RUN_NAME。不要覆盖 41 v3 或把 42 诊断耗时并入 41。
- 使用中文解释，给出文件、参数、继续与停止条件。优先读项目 AGENTS.md。若仓库根存在 .codegraph，先用 CodeGraph 定位代码。

## 2. 项目入口与数学定义

| 入口 | 用途 |
|---|---|
| [Notebook 40](../notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb) | Phase 2 预实验与多种子证据 |
| [Notebook 41](../notebooks/bert_sst2_circuit/41_BERT_SSP_Long_Depth_Boundary.ipynb) | 多层传播和等预算边界 |
| [Notebook 42](../notebooks/bert_sst2_circuit/42_BERT_SSP_Propagation_Diagnostics.ipynb) | 自包含诊断流程，仍依赖项目模块、模型和数据 |
| [数学审计](ssp_42_math_audit.md) | 代理函数推导、反例、误差分解 |
| [Phase 2 设计](SSP_PHASE2_DESIGN.md) | 原有博弈定义与实现背景 |
| [local_games.py](../sfc_alti/ssp_propagation/local_games.py) | Full 玩家构造与流式排列估计 |
| [intermediate.py](../sfc_alti/ssp_propagation/intermediate.py) 和 [stability.py](../sfc_alti/ssp_propagation/stability.py) | 原传播公式与对称相对 L1 |

模型为 BERT SST-2，12 层，隐藏维度 768，钩子位于 attention output LayerNorm。目标为固定原始预测类别的分类 margin，参考输入用 mask。Dense Full 使用端点差非零的隐藏坐标。SAE Full 使用原始及参考端点激活并集中差非零的特征，并保留每位置残差向量玩家。两者均不做额外 Top-M 玩家筛选。

L11 只用 CLS，后续向下传播时使用所有有效位置。顶层计算真实输出博弈。较低层将上层特征信用 φ 除以端点差 Δ 得到固定权重，对相邻层前向输出构建标量代理，再做本层排列采样。SAE 每次联盟前向重新执行动态 TopK，残差按位置投影到残差端点差方向。这个投影与历史 OP-SAE 方法不同，当前未引入 OP-SAE。

必须保留以下限制。

1. 使用 Monte Carlo 排列 Shapley。SAE 改变了玩家与联盟定义，端点重构相同不保证 Dense 与 SAE 的归因等价。
2. 逐层代理通常没有精确的 Shapley 链式法则。贡献守恒不能保证中间联盟准确。当前得到节点和位置分数，尚无显式边贡献或经验证的因果电路。
3. 深度 d 的终点为 L(12−d)。12 层到 L0 注意力输出，已经混合不同输入位置。该位置分数不能直接当作输入 Token 贡献。
4. 端点外短暂激活的 SAE 特征没有独立下游权重。残差可能承载预测信息。后续应测支持集变化与残差依赖。

## 3. 已有证据

### Notebook 40

目录为 `results/ssp_propagation_v2/research/`。P1 为 smoke，P2 为冻结 SST-2 8 句，P4 为较长 SST-2 8 句（29–43 Token）。P3 的三个种子组合为 1043/42、1044/43、1045/44。A 为 L11 到输出，B1 为 L10 直接到输出，B2 为 L10 经 L11 传播。

此前会话复核记录显示 P2/P4 的 B2 配对加速约为 4.02×/4.88×，均在 60 秒内完成。P3 全位置相对 L1 的 Dense/SAE 约为 0.02943/0.05503，差约 0.0256。仅内容位置的差约 0.05003，值得留意。此处沿用前次分析，正式引用前查回原始结果。0.05 是方法间稳定性差距阈值，不能用作任意单对分数的合格线。

### Notebook 41 · long_depth_v3

[计划与样本](../results/ssp_depth_boundary_41/long_depth_v3/plan.json) 和同目录下 28 份任务 JSON 是依据。下表由本地记录重新摘取。只用种子索引 0，共 6 个样本、14 对任务。顶层 64 次排列，内部每层 32 次，batch 128。单方法、单样本、单深度归因累计上限 600 秒，不计模型加载和归因后干预评价。180 秒为预设主预算。各档预算复用同一批运行，不能算独立重复。

| 预算（秒） | Dense 完成 | SAE 完成 | 仅 SAE 完成 | 两者均未完成 |
|---:|---:|---:|---:|---:|
| 60 | 1 | 5 | 4 | 9 |
| 180 | 5 | 11 | 6 | 3 |
| 300 | 9 | 14 | 5 | 0 |
| 600 | 12 | 14 | 2 | 0 |

| Token | 深度 | Dense 秒 | SAE 秒 | Dense NMAE | SAE NMAE |
|---:|---:|---:|---:|---:|---:|
| 29 | 4 | 41.4 | 18.7 | 0.152 | 0.146 |
| 29 | 6 | 68.8 | 34.5 | 0.355 | 0.333 |
| 29 | 12 | 152.4 | 79.8 | 1.352 | 1.058 |
| 43 | 4 | 88.5 | 40.0 | 1.637 | 1.492 |
| 43 | 6 | 147.8 | 74.1 | 2.490 | 2.415 |
| 43 | 12 | 325.8 | 171.6 | 3.999 | 3.782 |
| 64 | 4 | 211.5 | 89.5 | 1.998 | 1.876 |
| 64 | 6 | 354.8 | 165.9 | 2.512 | 2.216 |
| 69 | 4 | 246.9 | 104.2 | 0.380 | 0.402 |
| 69 | 6 | 413.9 | 193.9 | 0.414 | 0.387 |
| 103 | 2 | 192.8 | 32.3 | 1.537 | 1.144 |
| 103 | 4 | 超时 | 237.5 | — | 3.478 |
| 105 | 2 | 201.6 | 33.5 | 0.392 | 0.638 |
| 105 | 4 | 超时 | 247.3 | — | 0.640 |

NMAE 为删除效应 MAE 除以真实删除效应绝对值均值。小于 1 表示优于恒预测零效应，仅作诊断。报告时同时列出原始 MAE 与效应尺度。未完成的任务无质量分数。

- 105 Token、4 层的 L10 玩家数从 80,640 降至 13,015，联盟状态从 2,580,450 降至 416,450。103 和 105 Token 的 Dense 超时时末层分别完成 31/32、27/32 次排列。证据仅支持给定资源预算下的边界差异。
- 两个长句均为 IMDB train 压力测试，模型和 SAE 仍来自 SST-2。两者 SAE 都完成，但只有 105 Token 的 NMAE 低于 1。180 秒下 6 个仅 SAE 完成的任务中仅 2 个低于 1。不得筛掉失败样本或声称稳定有效。
- 12 对双方完成的任务中 SAE 有 10 对 MAE 较低。43 Token、12 层两者特征小分母计数均为 0，仍有高误差。SAE 在该例的平均删除效应约 0.579，预测约 2.968。小分母无法单独解释这一现象。

## 4. 下一步执行 Notebook 42

服务器保留 41 的 `long_depth_v3/plan.json`、`s0_d4_0_Dense.json` 和 `s0_d4_0_SAE.json`。42 按模型、SAE 哈希、文本哈希、标签和长度核对冻结样本。即便 pilot 只跑短句，当前预检也恢复全部 6 条。IMDB 可指定 IMDB_JSONL 或 SSP_IMDB_DISK（save_to_disk 目录），缓存不可用时仍可能尝试联网。不要重新随机抽样。41 早期 v2 的 IMDB 顺序不保证按组排列，不能直接取前六项。

1. 上传最新 42，重启内核。保持 `RUN=False`、`STAGE="pilot"`、`TAU=1e-5`、`BUDGET=1800.0`、`SKIP_INACTIVE_GUARD=True`，Run All。此步骤会实际跑 GPU smoke 和 41 回放。
2. 两种表征回放通过后设 `RUN=True`，重跑参数、正式实验及后续汇总。失败时保留 traceback，先定位端点、指纹、数据或数值问题，不能放宽断言绕过。
3. 先只跑 pilot。下载整个 `results/ssp_propagation_42/diagnostics_v1/`，包括计划、阶段清单、任务 JSON、tasks.csv、layers.csv、comparisons.csv、error_decomposition.csv、error_by_subset_size.csv。

| 阶段 | 范围与用途 |
|---|---|
| pilot | 29 Token 的 4、6 层和 43 Token 的 4 层，Dense/SAE × raw/guard/direct，18 个实测任务 |
| boundary | 可选，103/105 Token 的 4 层 SAE raw 与 direct，复用已完成任务 |
| depth | P4 2/4/6/8/10/12 层，64/69 Token 2/4/6 层，103/105 Token 2/4 层，短句含 direct |
| convergence | 29/43 Token 的 4、6 层，三个种子，64/32、128/64、256/128。direct 仅基准种子与采样量 |

raw 沿用 41。guard 屏蔽绝对端点差或残差范数低于 1e−5 的项，沿同位置隐藏端点差方向补回有符号信用，保持位置端点守恒。Phase 2 的 near_zero_threshold 只作诊断，另一个过滤选项默认关闭。direct 从相同隐藏层玩家直接算到真实输出，仍含采样误差。

depth/convergence 可跳过已完成 raw 且所有实际传播层均未触发保护的非 pilot guard。跳过项只记清单，不能当作独立实测。对称相对 L1 已改为项目函数。1800 秒只用于诊断超时保护。

### 收到 pilot 后如何决定

- 先核对 18 个任务状态、同子集、守恒、direct 一致性、无触发时 raw 与 guard 复现。排除超时和异常后再比较。关注 29 Token 6 层 Dense 的触发与 43 Token 4 层的阴性对照。
- 同一删除子集上 D 为真实效应，G 为最终局部博弈效应，P 为归因和，I 为反向插入效应。逐子集满足 **D−P = (D−G) + (G−P)**。绝对误差不可直接相加，检查 cancellation。two_way_floor 只约束双向平均误差。
- 若 surrogate_gap 主导且 direct 明显更好，先检查代理与下游采样，再考虑修正公式。若 local_additive_gap 主导且 direct 也高，检查非加性与采样，结合插入、删除和 Token 排序评价。种子波动大时优先做收敛实验。不能凭一次分解确定因果来源。
- 若 guard 只在触发案例改善，保留配对消融。若无改善，不预设保护有效。按需复核 boundary，不自动全跑后续网格。

## 5. Notebook 43 设计草案（尚未实现）

**目的**：把内部归因真正传回输入，并用原始模型的独立干预检验支持目标类别的 Token 排序。

1. 对完整 12 层结果，以 L0 玩家信用构建 g₀。以内容 Token 为玩家，联盟保留原词，其余采用参考 token，保持特殊符号、位置和注意力掩码一致。运行 Embedding 到 L0 的真实前向，定义 v(S)=g₀(T输入→L0(x_S))，再估计 Token Shapley。核对空/满端点、固定类别和守恒。若从 L8 等较浅传播出口接入输入，应运行至对应钩子的完整前缀，单列传播深度与计时。
2. 输入 Direct SHAP 直接使用真实模型输出作参照。输入评价也用完整真实模型，不能用代理函数给自己打分。另做同隐藏层 SAE 高贡献特征删除/保留，与等规模随机特征比较，分开报告残差保留与移除。
3. 先检查 P2/P4 各 8 句与四条 IMDB 的 ID 去重、标签、长度和截断。探索后扩大独立样本。统一比较 Random、Gradient × Input、IG、ALTI、Direct Input SHAP、Dense SSP、SAE SSP。先做小规模预检，再考虑三个种子与 SFC 风格基线。
4. 建议比例 5/10/20/30/40/50%。按固定目标的有符号支持分数排序，绝对值版本另报。预先约定负分、并列、WordPiece、短句重复 k 的处理。排除 CLS、SEP、PAD。主评估用 mask，另测参考基线敏感性。记录目标类别概率与 margin。
5. Comp(k)=F(x)−F(删除前 k)，支持性排序通常越大越好。Suff(k)=F(x)−F(仅保留前 k)，同时报告有符号差与绝对偏差。AOPC 按预定比例汇总，绘制删除和插入曲线。报告配对差异、种子稳定性和按样本重采样的置信区间。
6. 正式扩展前在独立验证集冻结质量要求。分别报告预算完成率、完成任务质量、全体任务中按时且质量达标的比例，以及 Dense 超时而 SAE 达标的比例。超时无质量观测。新加入的输入前缀计算应计入新端到端预算，不能沿用 41 时间当作完整时间。

## 6. 论文边界与风险

输入 SHAP 可直接解释输入，SSP 的额外产物是逐层内部信用。需要用同规模特征消融和输入验证回答额外计算带来的解释价值。SFC 已使用 SAE、IG 和高效边归因，不能将“使用 SAE”或“换成 Shapley”单独宣称为首创。后续查重可从 [SFC](https://arxiv.org/abs/2403.19647)、[Neuron Shapley](https://arxiv.org/abs/2002.09815)、[Shapley Flow](https://arxiv.org/abs/2010.14592)、[Generalized DeepSHAP](https://arxiv.org/abs/2105.11659) 和 [Slaying the Hydra](https://arxiv.org/abs/2610.04017) 开始。尚未系统查重或证明优于 SFC。

**下一会话可直接使用的指令**：先阅读这份交接和数学审计，检查 42 pilot 是否已下载。若已有结果，按样本配对定位误差，明确是否需要 boundary 或 convergence。随后设计 Notebook 43，保留内部归因主线，补齐输入 Token 局部博弈和 Comp/Suff。只在本地修改与静态核验，服务器实验由用户运行。
