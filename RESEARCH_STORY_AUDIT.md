# OP-SAE 本地实证盘点、循证论文故事线重构与严格审稿人压力测试报告

> **审计基准目录**：`f:/Code/autodl-tmp`（核心实验仓库：`SFC-ALTI/`；上游对照代码：`feature-circuits/`、`transformer-contributions/`）  
> **审计日期**：2026-12-10  
> **审计纪律**：
> 1. **零编造**：文中所有论点、指标、置信区间与检验结论均 100% 对应本地落盘文件（JSON / CSV / Markdown 报告 / Python 源码），逐处标注精确路径与字段。本地不存在的数据一律标明缺失，绝不推测补全。
> 2. **零强行圆谎**：凡出现控制变量混杂、统计不显著、负向结果或方法间逻辑断层之处，直接暴露实验边界与矛盾。
> 3. **证据等级标注**：全篇显式区分 `[已验证事实]`、`[基于数据的合理推断]`、`[证据不足/待补实验]`。

---

## 第一步：本地证据盘点（Inventory of Local Empirical Evidence）

### 1.1 模型、SAE 配置与数据集划分

#### A. 目标分类模型（全程冻结参数，`eval()` 模式，`float32`）
1. **短文本主基准模型（SST-2）**：`textattack/bert-base-uncased-SST-2`（12 层，隐藏维度 $d=768$，12 个注意力头，`attn_implementation="eager"`）`[已验证事实]`（出处：`SFC-ALTI/sfc_alti/model_loader.py:35-55`）。
   - 泛化准确率参考：在 GLUE SST-2 `validation` 划分抽取的 200 条内部 `test` 角色样本上，干净预测准确率为 **`0.9450`**（交叉熵 `0.1462`）；在来自 GLUE `train`（hash bucket 70–79）的 200 条内部 `validation` 角色样本上准确率为 `0.9750`（因可能与分类器外部微调训练集重叠，不可作为泛化准确率引用）`[已验证事实]`（出处：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/sae_stack_quality/stack_topk_k64_x16/summary.md:5,33`、`SFC-ALTI/sfc_alti/data_loader.py:85-94`）。
2. **长文本跨长度复验模型（IMDB）**：`textattack/bert-base-uncased-imdb`（同架构 12 层 BERT-base，冻结参数）`[已验证事实]`（出处：`SFC-ALTI/results/bert_topk/bert_imdb/data_protocol.json:27`）。
   - 泛化准确率参考：在官方长度过滤测试集 `eval_official`（$N=371$）上准确率为 **`0.9326`**（预测正类 25 条、负类 346 条）；在类别平衡附录集 `eval_balanced`（$N=379$）上准确率为 **`0.9499`**；在全量 25,000 条截断至 512 的测试集上准确率为 **`0.9303`**`[已验证事实]`（出处：`SFC-ALTI/results/bert_topk/bert_imdb/model_check.json:9-26`）。

#### B. 稀疏自编码器（SAE）配置与本地资产状态
- **挂载位置**：每层 `bert.encoder.layer[l].attention.output.LayerNorm` 的输出 $h_l \in \mathbb{R}^{768}$（即同层 FFN 的输入侧；相邻两层 SAE 之间跨越同层 `FFN -> Residual -> LN2` 与下一层 `Attention -> Residual -> LN1`）`[已验证事实]`（出处：`SFC-ALTI/scripts/train_topk_sae.py:4,293`、`SFC-ALTI/docs/DECOMPX_FEASIBILITY_README.md:33-39`）。
- **主线架构（`topk_k64_x16`）**：TopK SAE，$z = \text{TopK}_k(\text{ReLU}(W_{\text{enc}}(s \cdot x - b_{\text{dec}}) + b_{\text{enc}}))$，$\hat{x} = (W_{\text{dec}} z + b_{\text{dec}})/s$，字典规模 $M = 12{,}288$（$16\times$ 扩展），每位置固定激活 $k=64$，解码器列单位范数约束，损失函数含 $(1/32)\cdot\text{AuxK}$ 死特征辅助损失，每层训练 20 epochs（SST-2 共 14,304 步）`[已验证事实]`（出处：`SFC-ALTI/sfc_alti/topk_sae.py:45-101`、`SFC-ALTI/audit/sae_status.csv`）。
- **前向重构与质量门状态（SST-2 `topk_k64_x16`）**：
  - 逐层解释方差（VE）：`0.8604`（L9）至 `0.9701`（L0）；`[CLS]` 位置解释方差（CLS-VE）：`0.7952`（L6）至 `0.9073`（L11）。**注：第 6 层因 `cls_ve = 0.7952 < 0.80` 未通过预设质量门（`quality_gate.json` 中 `"passed": false, "failed_layers": [6]`），但后续实验照常使用该套权重**`[已验证事实]`（出处：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/concept_pipeline/v1/quality/quality_gate.json:1-114`）。
  - 有损直接替换诊断（丢弃重构误差 $e_l$，在 `test` 角色 200 条上）：单层替换预测一致率 `0.980`（L5）至 `1.000`（L9–L11），其中 L7 的单层失真最大（`KL = 0.0236, ΔCE = 0.0442, CE recovered = 0.933`）；12 层全栈同时有损替换（`L0-11`）预测一致率为 **`0.950`**（准确率从 `0.945` 降至 `0.895`，`CE recovered = 0.690`）`[已验证事实]`（出处：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/sae_stack_quality/stack_topk_k64_x16/summary.md:7-31`）。
- **其他本地存在的 SAE 变体**：
  1. **SST-2 `topk_k32_x16`**（字典 12,288，$k=32$）：12 层训练日志完整（14,304 步），但在 `concept_pipeline/v1/logs/failure_screen_1793724...` 后中断，**从未接入后续 OP-SAE 谱诊断、主表或 DecompX 评测**`[已验证事实]`（出处：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k32_x16/` 目录扫描）。
  2. **IMDB `topk_k64_x16`**（字典 12,288，$k=64$）：由 IMDB `train`（hash bucket < 70）+ WikiText-2 窗口训练，完整支撑 IMDB E0–E7 实验`[已验证事实]`（出处：`SFC-ALTI/results/bert_topk/bert_imdb/data_protocol.json:83`）。
  3. **早期遗留 ReLU+L1 SAE**（字典 49,152，$64\times$，10 万步）：实际活跃特征数 $L_0 \approx 6{,}955\text{--}9{,}875$（严重稠密化），仅用于早期旧版 D1/D2 ALTI 变体，与当前 OP-SAE 主线无关`[已验证事实]`（出处：`SFC-ALTI/audit/WORK_AUDIT_REPORT.md:105,113`）。
  - *本地资产限制*：`.pt` 模型与 SAE 权重二进制文件不在本地副本中，本地保存的是训练日志、指标 JSON/CSV 与已执行 Notebook`[已验证事实]`。

#### C. 数据集划分与实际样本量（关键口径核查）

| 数据集与子集名称 | 实际底层数据来源 | 样本量 $N$ | 长度统计 / 过滤规则 | 用途与对应实验目录 | 证据状态与出处 |
|---|---|---:|---|---|---|
| **SST-2 SAE 语料** | GLUE `train` (bucket < 70) + WikiText-2 train | 46,883 句 + 25,912 窗口 (2.93M tokens) | 126-wordpiece 窗口；**仅排除了 GLUE val，代码未对 GLUE test 去重** | 训练 12 层 TopK SAE | `[已验证事实]` `scripts/train_topk_sae.py:54-107`, `audit/WORK_AUDIT_REPORT.md:71,82` |
| **SST-2 概念筛选集** | GLUE `train` buckets `70-79` / `80-89` / `90-99` | 128 / 128 / 128 (stack 质量用 200) | `validation` / `discovery` / `causal_validation` 互斥桶 | 筛选 L11 `[CLS]` Top-32 概念并拟合类条件权重 | `[已验证事实]` `sfc_alti/data_loader.py:87-94` |
| **SST-2 `dev-128` (`token_dev`)** | **GLUE `validation`** 中未被内部角色占用的剩余行（tier 1） | 128（`dev-32` 取其前 32 条） | 与 GLUE `test` 精确文本重叠为 0 | 删词四项分解、复合谱 (`dev-32`)、Rank-64 消融、`unified_margin_v1` Task 1/3、Shapley (`Notebook 37`) | `[已验证事实]` `qk_diag_v1/report/qk_diagnostic_report.md:33-35` |
| **SST-2 DecompX `dev-128`** | **GLUE `train`** 的内部 `validation` 角色（`sst2:official_train:*`） | 128（Exp 2 端到端计时取前 4 条） | **注意：与上行 `token_dev` 并非同一批样本！** | `Notebook 38` DecompX Exp 0–3 全部开发集实验 | `[已验证事实]` `results/decompx_feasibility/.../decompx_baseline_v1/.../summary.json:8-45` |
| **SST-2 `test-1000`** | **GLUE `test`** 原顺序索引 `0..999`（无金标，用模型预测类） | 1000（跳过超长 0 条） | `max_length=200`，token 长度 `mean=24.97, median=24.0, max=59` | 所有 SST-2 Token 归因主表（早期 M1–M9、`test1000_orth_v1`、`test1000_nae_v1`、`unified_margin_v1` Task 2） | `[已验证事实]` `test1000_nae_v1/evaluate/summary.md:1-3` |
| **SST-2 `test-256`** | `test-1000` 的固定随机子样本（`sampled_rows.json`） | 256 | 与 `test-1000` 同源 | 注意力边定位（E4）与 QK 特征对干预（3 臂 / 5 臂） | `[已验证事实]` `unified_margin_v1/04_edge_loc_test256/summary.md:3` |
| **SST-2 `blind 1000-1820`** | GLUE `test` 索引 `1000..1820` | 821（配置） | `max_length=200` | 预设作单次最终盲评，**本地从未运行，无任何结果** | `[已验证事实]` `configs/idea4_blind_sst2_test1000_1820.yaml:1` |
| **IMDB `dev-128` / `dev-32`** | IMDB `train` 划分出的 `dev_pool` | 128 / 32 | `max_length=200, length_policy=skip`（不截断） | IMDB E0 删词分解、E1 复合谱、E2 消融、E5 分解占比、E6 $\lambda$ 敏感性 | `[已验证事实]` `bert_imdb/data_protocol.json:42-50,78-83` |
| **IMDB `test-371` (`eval_official`)** | **IMDB `test` 原顺序索引 `0..999`** | **371**（因长度 $>200$ 跳过 629 条） | token 长度 `mean=145.79, median=159.0, max=200`；**因 IMDB test 按标签排序，前 1000 条金标 100% 为负类（label 0: 371, label 1: 0）** | IMDB E3 主表（`test_orth_v1`）；E4/E5 的 `test-256` 亦从此集抽样 | `[已验证事实]` `bert_imdb/data_protocol.json:57-65` |
| **IMDB `eval_balanced`** | IMDB `test` `0..499` (负类) + `12500..12999` (正类) | **379**（跳过 621 条；金标 0: 176, 1: 203） | 已在 `eval_rows_balanced.json` 定义，**但本地未见在此集合上跑出的 E3–E5 结果表** | 预设附录平衡测试集（未执行归因评测） | `[已验证事实]` `bert_imdb/data_protocol.json:67-76` |

---

### 1.2 方法演进与代码变体全景清单

按算法机制与代码演进顺序，工作区内实际实现并评测的方法分为 6 类`[已验证事实]`：

1. **外部与无 SAE 稠密基线（External & Dense No-SAE Baselines）**
   - `ALTI`（`M1`）：官方层间 token 贡献矩阵 rollout（复用 `transformer-contributions/`）`[已验证事实]`。
   - `SFC-IG`（`M2`）：在真实非线性 BERT 词嵌入空间从 `[MASK]` 做 100 步 Gauss–Legendre 积分梯度，目标为 L11 `[CLS]` 经单特征消融拟合类条件权重后的 Top-32 概念根（另有等权 `unweighted` 与激活匹配 `matched_feature` 对照）`[已验证事实]`（出处：`sfc_alti/concept_integrated_gradients.py`）。
   - `BERT-Frozen`（原 `M5` / `Real_Frozen`）：不插入 SAE；冻结清洁输入处的注意力概率 $P_l$、LayerNorm 分母 $\sigma$、GELU 门控 $\Phi(u)=\text{GELU}(u)/u$ 及 pooler $\tanh$ 割线，保持前向输出与真实 BERT 逐位一致，反向沿冻结线性链求输入梯度`[已验证事实]`（出处：`sfc_alti/attribution_graph.py:531-535`、`sfc_alti/unified_margin.py:95`）。
   - `AttnLRP (No-SAE)`（原 `AttnLRP_full_mask`）：不插入 SAE；解冻注意力 Softmax 梯度，并在双线性乘积 $QK^\top$ 与 $PV$ 处施加 ICML 2024 AttnLRP 的 `half_rule`（反向乘 `0.5` 消除双线性重复计数），配合冻结 LN/GELU 门控`[已验证事实]`（出处：`sfc_alti/unified_margin.py:61-75,171-181`）。

2. **原生深层 SAE 归因与早期探索变体（Vanilla SAE & Early Variants）**
   - `SAE-Vanilla`（原 `M6` / `graph_feature_paths`）：冻结注意力 $P_l$；每层前向拼接 $h_l = D_A a_A(h_l) + c + \text{stopgrad}(e_l)$（前向值与原 BERT 精确一致），反向切断重构误差 $e_l$ 的梯度，迫使信号仅经活跃 Top-64 特征传播，局部反向算子为非对称斜交矩阵 $J_{A,l} = D_{A,l} W_{\text{enc},A,l}$`[已验证事实]`（出处：`sfc_alti/attribution_graph.py:538-563`）。
   - 早期受挫变体：图剪枝 `M9 / graph_circuit`（节点累计影响力留 0.8、边留 0.98）、多点重冻结积分特征路径 `IFP-16` / `IFull-16`（`Notebook 25`）、朴素解冻 Softmax 梯度的 `M5+QK` / `M6+QK` / `IFP+QK`（`Notebook 26`）、门控逐项恢复与路径误差路由（`Notebook 27`）、未加正交化的 `AttnLRP_feat_mask` 与 `AsymAttnLRP_stream_mask`（`Notebook 30`）`[已验证事实]`。

3. **正交投影 SAE 核心方法族（OP-SAE Family，核心代码 `sfc_alti/orth_sae_attribution.py` & `unified_margin.py`）**
   - **局部算子定义**：保留原 TopK SAE 字典与每位置动态选出的 Top-64 活跃集合 $A$，前向仍精确输出原隐藏状态 $h_l$，反向将斜交算子 $J_A = D_A W_{e,A}$ 替换为活跃解码子空间 $\text{span}(D_A)$ 上的岭正则化正交投影算子：
     $$P_A = D_A (D_A^\top D_A + \lambda I)^{-1} D_A^\top \quad (\text{默认 } \lambda = 10^{-6}, \; \|P_A\|_2 \le 1)$$
     在 `Notebook 36` 中进一步实现了纯 GPU 自定义 `autograd.Function`（`_OrthProjectGPUFn`，Cholesky 求解，无需物化 $K$ 矩阵或拷贝至 CPU）`[已验证事实]`（出处：`sfc_alti/orth_sae_attribution.py:86-120`）。
   - `OP-SAE (OV)`（原 `M6_orth`）：注意力 $P_l$ 冻结（仅传播 OV 与残差/MLP 流），每层 $h_l$ 反向施加 $P_A$`[已验证事实]`。
   - `OP-SAE (Dual)`（原 `OP-SAE (OV+QK)` / `AsymAttnLRP_orth_stream_mask`，`Notebook 30–34` 阶段的主推分支 A）：**非对称双流**——OV 内容流经过 12 层 $P_A$，但 QK 路由流 `x_route` **完全绕开全部 12 层 SAE**，按稠密 `AttnLRP (No-SAE)` 传播`[已验证事实]`（出处：`sfc_alti/unified_margin.py:211-256`）。
   - **`OP-SAE (Single)`**（原 `AttnLRP_orth_mask`，`Notebook 35–36` 定稿的**核心单流主方法**）：**单流纯稀疏架构**——消除稠密路由旁路，OV 与 QK（含 `half_rule`）共享同一条隐藏状态流，全栈 12 层均受同一动态 SAE 子空间正交投影 $P_A$ 约束，一次反向传播同时产出输入 token 归因与 12 层注意力边打分`[已验证事实]`（出处：`sfc_alti/unified_margin.py:165-210`）。

4. **同秩子空间与尺度补偿消融变体（Rank-64 Subspace & Gain Ablations）**
   - 同秩（rank-64）替换对照：`SAE-SpecNorm`（仅对原生斜交算子做谱归一化 $J_A / \sigma_{\max}(J_A)$）、`PCA64-Orth`（训练集拟合的每层固定 64 维 PCA 正交投影）、`Top64-Neuron`（每位置动态取激活幅值最大的 64 个神经元坐标轴投影）、`RandOrth64`（每层固定种子的随机 64 维正交子空间投影）`[已验证事实]`（出处：`sfc_alti/unified_margin.py:103-113`）。
   - 深度衰减补偿尝试：双流权重与线性增益扫描 $\beta, \alpha$（`Notebook 34` `ov_qk_balance_v1`）；截断逐层能量守恒投影 $\tilde{g} = \min(\tau, \|g\|_2 / \|P_A g\|_2) P_A g$（`Notebook 36` Task 3C，$\tau \in \{1.0, 1.25, 1.5, 2.0\}$）`[已验证事实]`。

5. **内部注意力边定位与双线性 QK 特征对干预管线（Internal Edge & QK Feature-Pair Pipeline）**
   - **Stage 1（边打分定位）**：旧版模式代理 `p_grad`（$L = P \odot \nabla_P R$）与新版精确预 Softmax 梯度 `presoftmax_grad`（$L = P \odot (\nabla_P R - \sum_{k'} P_{\cdot,k'} \nabla_{P_{\cdot,k'}} R)$）`[已验证事实]`（出处：`sfc_alti/unified_margin.py:678-681`）。
   - **Stage 2（双线性 QK 分解）**：对层 $l \ge 1$ 的选中边 $(l,h,q,k)$，将上游 $l-1$ 层活跃 SAE 特征 $a_i d_i$、重构误差 $e_{l-1}$ 与等效偏置经冻结的本层 FFN 与 LN2 精确线性映射至层 $l$ 输入 $x_l$，展开双线性注意力打分 $s_h(q,k)$ 与行中心化打分 $\tilde{s}_h(q,k)$，提取逐特征对交互矩阵 $C_{ij} = \frac{1}{\sqrt{d_h}} \langle W_Q^h \tilde{v}_{q,i}, W_K^h \tilde{v}_{k,j} \rangle$`[已验证事实]`（出处：`sfc_alti/qk_feature_interactions.py:262-375`）。
   - **Stage 3（真实 BERT 前向干预）**：保持 OV 内容流完全不动，包含早期 3 臂标量打分注入（`Top-k Original`、`Top-k Shuffled`、`Random-k`）以及 `Notebook 36` 新增的两项无循环对照——**Control A**（同幅值 $\Delta s$ 注入同层同头随机边）与 **Control B**（在进入指定头 $W_Q^h / W_K^h$ 前直接消融高分特征对涉及的 Q/K 特征向量并集 vs 同位置、同数量、同 $L_2$ 范数的随机活跃特征方向）`[已验证事实]`（出处：`sfc_alti/unified_margin.py:725-965`）。

6. **局部传播规则与前向分解扩展探索（Exploratory Extensions）**
   - `Bilinear Shapley`（`Notebook 37`）：以 `[MASK]` 基线锚定的双参与者 Shapley 规则替换 `half_rule`（`V1_PV_shap`、`V2_QK_shap`、`V3_QKPV_shap`、`V3p_FullAligned`）`[已验证事实]`（出处：`sfc_alti/bilinear_shapley_orth.py`）。
   - `DecompX + OP-SAE Feasibility`（`Notebook 38`）：将动态 OP-SAE 正交子空间用于压缩 DecompX 跨层前向传播的逐源 token 贡献向量，测试单 hook 压缩失真（Exp 1）、单 FFN 低秩内核与端到端耗时（Exp 2）及 12 层复合谱与非劣效性检验（Exp 3）`[已验证事实]`（出处：`sfc_alti/decompx_feasibility/`）。

---

### 1.3 核心评测任务与关键实证数据表

#### 表 1：跨层传播几何诊断——12 层真实复合谱范数与输入梯度对齐（`dev-32`，25 步幂迭代，冻结注意力，`concept` root）
*数据来源*：SST-2 来自 `SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/composite_spectrum_v1/evaluate/summary.md:7-52`；IMDB 来自 `SFC-ALTI/results/bert_topk/bert_imdb/topk_k64_x16/token_sources/composite_spectrum_v1/evaluate/summary.md:7-52` `[已验证事实]`。

| 数据集 | 传播算子链 | 全序列复合谱范数 $\sigma_{\max}(\mathcal{J}_{11\to 0})$ [95% CI] | `[CLS]` 复合谱范数 $\sigma_{\max}(\mathcal{J}_{11[\text{CLS}]\to 0})$ | 逐样本放大比均值 (`vs Real_Frozen`) | `x0` 内容梯度 $L_2$ 范数 | `x0` 内容梯度方向余弦 (`vs Real_Frozen`) |
|---|---|---:|---:|---:|---:|---:|
| **SST-2** (`dev-32`) | `BERT-Frozen` (`Real_Frozen`) | `142.557 [122.333, 166.110]` | `22.694` | `1.000×` | `1.097` | `1.000` (基准) |
| **SST-2** (`dev-32`) | `SAE-Vanilla` (`M6`, $D_A W_{e,A}$) | **`1286.091 [1152.799, 1418.428]`** | **`178.150`** | **`9.751× [8.852, 10.685]`** | **`4.859`** | `0.136 [0.106, 0.168]` |
| **SST-2** (`dev-32`) | `OP-SAE (OV)` (`M6_orth`, $P_A$) | **`104.250 [89.994, 118.329]`** | **`3.446`** | **`0.753× [0.691, 0.811]`** | `0.152` | **`0.281 [0.232, 0.332]`** |
| **IMDB** (`dev-32`) | `BERT-Frozen` (`Real_Frozen`) | `221.990 [195.407, 249.880]` | `15.298` | `1.000×` | `0.204` | `1.000` (基准) |
| **IMDB** (`dev-32`) | `SAE-Vanilla` (`M6`, $D_A W_{e,A}$) | **`10355.390 [9301.864, 11432.249]`** | **`137.965`** | **`51.600× [45.001, 58.230]`** | **`0.860`** | `0.208 [0.180, 0.237]` |
| **IMDB** (`dev-32`) | `OP-SAE (OV)` (`M6_orth`, $P_A$) | **`176.956 [156.590, 198.229]`** | **`2.505`** | **`0.860× [0.755, 0.966]`** | `0.026` | **`0.409 [0.363, 0.454]`** |

---

#### 表 2：物理删词因果效应的四项精确分解（`dev-128`）与朴素解冻 QK 掉点对照（`test-1000`）
*数据来源*：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/deletion_split_v1/split/summary.md:7-58`、`SFC-ALTI/results/bert_topk/bert_imdb/topk_k64_x16/token_sources/deletion_split_v1/split/summary.md`、`SFC-ALTI/docs/OP_SAE_Research_Summary_and_Paper_Blueprint.md:100-105`（引用自 `qk_path_v1`）`[已验证事实]`。

| 数据集与目标根 | `ov` (Value 移除) | `renorm` (注意力重归一化) | `score` (剩余 QK 打分变化) | `position` (等长掩码→物理删词差) | `renorm + score` 合计 | `E_mask` vs `E_del` Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|
| **SST-2** `concept` (`N=128`) | `47.8% [46.3%, 49.4%]` | `19.1% [17.9%, 20.3%]` | `20.9% [19.7%, 22.1%]` | `12.2% [11.3%, 13.1%]` | **`40.0% [38.7%, 41.3%]`** | `0.913` |
| **SST-2** `margin` (`N=128`) | `47.7% [46.1%, 49.4%]` | `16.6% [15.6%, 17.6%]` | `22.6% [21.3%, 24.0%]` | `13.1% [12.2%, 14.1%]` | **`39.2% [37.9%, 40.5%]`** | `0.913` |
| **IMDB** `concept` (`N=128`) | `28.5% [27.2%, 29.8%]` | `10.9% [10.3%, 11.5%]` | `29.6% [28.5%, 30.7%]` | `31.1% [29.1%, 33.1%]` | **`40.4% [39.1%, 41.8%]`** | `0.810` |

- **朴素解冻 Softmax QK 梯度后果（SST-2 `test-1000`, `concept` root）**：`SAE-Vanilla` 的 Comp 从 `0.3573` 降至 **`0.3471`**（$\Delta\text{Comp} = -0.0102\ [-0.0154, -0.0051]$）；`BERT-Frozen` 的 Comp 从 `0.3568` 降至 **`0.3332`**（$\Delta\text{Comp} = -0.0237\ [-0.0306, -0.0165]$）`[已验证事实]`。

---

#### 表 3：同秩（Rank-64）子空间消融与抗梯度消失指标三元组（SST-2 `dev-128`，统一 `margin` root，`[MASK]` 基线）
*数据来源*：`SFC-ALTI/results/unified_margin_v1/03_dev128_ablation_and_depth/summary.md:5-14` `[已验证事实]`。

| 方法（每层 $h_l$ 施加 rank-64 算子） | Comp ↑ [95% CI] | Suff ↓ [95% CI] | $\rho$ vs $E_{\text{del}}$ ↑ | Mag Ratio ($\|s\|_1 / \|E_{\text{del}}\|_1$) | Cosine vs `AttnLRP` | NAE vs $E_{\text{del}}$ ↓ | $\|\nabla_{x_0}\|_2$ |
|---|---|---|---|---|---|---|---|
| **`OP-SAE (Single)`** (动态 SAE $P_A$ + `half_rule`) | **`0.3568 [0.3072, 0.4074]`** | **`0.0343 [0.0162, 0.0543]`** | **`0.475`** | **`1.664`** | **`0.910`** | **`1.703`** | `0.046` |
| `OP-SAE (OV)` (动态 SAE $P_A$，冻结 $P_l$) | **`0.3692 [0.3201, 0.4188]`** | `0.0345 [0.0163, 0.0543]` | `0.468` | `6.968` | `0.884` | `6.602` | `0.175` |
| `SAE-Vanilla` (原生斜交 $D_A W_{e,A}$) | `0.3483 [0.2999, 0.3967]` | `0.0386 [0.0200, 0.0596]` | `0.433` | **`282.085`** | `0.840` | **`281.497`** | **`6.115`** |
| `SAE-SpecNorm` ($J_A / \sigma_{\max}(J_A)$) | `0.3184 [0.2692, 0.3681]` | `0.0558 [0.0349, 0.0784]` | `0.422` | `0.000` (坍缩) | `0.761` | `1.000`* | `0.000` |
| `PCA64-Orth` (全局固定 64 维 PCA 投影) | `0.3166 [0.2680, 0.3658]` | `0.0441 [0.0226, 0.0672]` | `0.334` | `14.966` | `0.725` | `14.707` | `0.846` |
| `Top64-Neuron` (动态最大 64 神经元投影) | `0.2557 [0.2119, 0.3006]` | `0.0830 [0.0549, 0.1129]` | `0.210` | `0.006` (坍缩) | `0.489` | `0.997`* | `0.000` |
| `RandOrth64` (随机 64 维正交子空间投影) | `0.1440 [0.1067, 0.1831]` | `0.1355 [0.0997, 0.1746]` | `0.027` | `0.000` (坍缩) | `0.059` | `1.000`* | `0.000` |
| *参考上界*：`AttnLRP (No-SAE)` (rank-768) | `0.3657 [0.3159, 0.4168]` | `0.0353 [0.0166, 0.0557]` | `0.525` | `2.293` | `1.000` | `2.133` | `0.191` |

*\*注：当预测归因趋近全零（`Mag Ratio ≈ 0`）时，$\text{NAE} = \sum |s - E_{\text{del}}| / \sum |E_{\text{del}}| \to 1.000$，属于梯度消失导致的平凡假象；IMDB `dev-128`（`concept` root）复现完全一致的排序：`OP-SAE (OV)` `0.4112 / 0.0162` 显著击败 `SpecNorm` (`0.3528/0.0254`)、`PCA64` (`0.2801/0.0329`)、`Top64-Neuron` (`0.2596/0.0295`) 与 `RandOrth64` (`0.0614/0.0983`)，全部 $p_{\text{Holm}} \le 0.0006$`[已验证事实]`（出处：`notebooks/bert_imdb_circuit/IMDB_Research_Summary.md:34-41`）。*

---

#### 表 4：外部输入归因忠实度主表（SST-2 `test-1000` 统一协议 + 单 Token NAE + IMDB `test-371` 跨长度复验）
*数据来源*：
- SST-2 统一 `margin` + `[MASK]` 主表与效率：`SFC-ALTI/results/unified_margin_v1/02_test1000_main/summary.md:7-32`、`01_efficiency/summary.md`；
- SST-2 `test-1000` 单 Token NAE（`margin` root）：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/test1000_nae_v1/evaluate/summary.md:26-38`；
- IMDB `test-371` 旧版主表（混基线，`concept`/`margin`）：`SFC-ALTI/notebooks/bert_imdb_circuit/IMDB_Research_Summary.md:45-60` `[已验证事实]`。

| 方法类别与名称 | SST-2 `test-1000` Comp ↑ (`margin`, `[MASK]`) | SST-2 `test-1000` Suff ↓ (`margin`, `[MASK]`) | SST-2 `Single - Ref` 配对检验 ($p_{\text{Holm}}$) | SST-2 `test-1000` 单词 NAE ↓ / $\rho$ ↑ (`margin`) | SST-2 GPU 耗时 (`bs=1` / `bs=16`, ms/样本) | IMDB `test-371` Comp ↑ / Suff ↓ (旧协议*) |
|---|---|---|---|---|---|---|
| `ALTI` (外部 rollout 参考) | `0.2826 [0.2667, 0.2984]` | `0.0499 [0.0415, 0.0583]` | `+0.0849` / `-0.0328` | — | — | `0.3081` / `0.0313` |
| `SFC-IG` (外部 `concept` IG 参考) | `0.3352 [0.3188, 0.3514]` | `0.0329 [0.0255, 0.0406]` | `+0.0323` / `-0.0159` | — | — | `0.3804` / `0.0364` |
| `BERT-Frozen` (无 SAE，冻结 $P_l$) | `0.3580 [0.3421, 0.3735]` | `0.0346 [0.0267, 0.0428]` | `+0.0095` / `-0.0176` | `8.367` / `0.481` *(zero)* | `83.34` / `4.97` | `0.4143` / `0.0290` *(zero, concept)* |
| `AttnLRP (No-SAE)` (无 SAE 强基线) | **`0.3730 [0.3568, 0.3889]`** | `0.0156 [0.0092, 0.0222]` | **H4: `worse (Comp)`** ($\Delta\text{Comp}=-0.0055\ [-0.0105, -0.0008]$) | `1.851` / **`0.525`** | `108.96` / `6.58` | `0.4558` / `0.0196` *(`[MASK]`, concept)* |
| `SAE-Vanilla` (12 层原生斜交 SAE) | `0.3573 [0.3414, 0.3732]` | `0.0190 [0.0123, 0.0258]` | **H1: `Comp only`** ($\Delta\text{Comp}=+0.0102$, **$p_{\text{Holm}}=0.0088$**; $\Delta\text{Suff}=-0.0020$, $p=0.9464$) | **`242.923`** / `0.417` *(zero)* | `99.62` / `6.03` | `0.4448` / **`0.0178`** *(zero, concept)* |
| `OP-SAE (OV)` (12 层 $P_A$，冻结 $P_l$) | `0.3680 [0.3519, 0.3840]` | `0.0204 [0.0139, 0.0270]` | **H2: `no difference`** ($\Delta\text{Comp}=-0.0005$; $\Delta\text{Suff}=-0.0034, p=0.0666$) | `5.483` / `0.450` | `104.68` / `9.69` *(旧 CPU: `224.54`)* | **`0.4565`** / `0.0206` *(zero, concept)*; `0.4547` / `0.0200` *(zero, margin)* |
| **`OP-SAE (Single)`** (12 层单流纯稀疏 $P_A$) | **`0.3675 [0.3510, 0.3835]`** | **`0.0170 [0.0107, 0.0235]`** | — (主方法基准) | **`1.485`** / `0.461` | `120.40` / `10.71` | **`[证据不足/待补实验]`** *(本地未跑)* |
| `OP-SAE (Dual)` (OV 经 $P_A$，QK 稠密旁路) | `0.3633 [0.3465, 0.3796]` | **`0.0152 [0.0090, 0.0216]`** | **H3: `worse (Suff)`** ($\Delta\text{Comp}=+0.0041, p=0.0574$; $\Delta\text{Suff}=+0.0018$) | `1.524` / `0.484` | `130.26` / `13.62` | `0.4466` / `0.0211` *(`[MASK]`, concept)* |

*\*注 1（Root 一致性）：在 SST-2 `test-1000` 同 `[MASK]` 口径下，`OP-SAE (Single)` 的 `margin` (`0.3675 / 0.0170`) 与 `concept` (`0.3675 / 0.0173`) 配对差为 $\Delta\text{Comp} = +0.0000\ [-0.0020, +0.0021]$`[已验证事实]`。*  
*\*注 2（IMDB 协议差异）：IMDB `test_orth_v1` 跑在 `Notebook 36` 统一协议之前，其中 `SAE-Vanilla` 与 `OP-SAE (OV)` 使用 `zero` 基线，而 `AttnLRP (No-SAE)` 与 `OP-SAE (Dual)` 使用 `[MASK]` 基线，且未纳入单流 `OP-SAE (Single)` 与 GPU Cholesky 加速（当时 CPU `float64` 耗时 `698.4 ms/样本`）`[已验证事实]`。*

---

#### 表 5：内部注意力边因果定位（Edge Knockout，`test-256`，pre-softmax 置 $-\infty$，OV 不动）
*数据来源*：SST-2 统一 `margin` 口径来自 `SFC-ALTI/results/unified_margin_v1/04_edge_loc_test256/summary.md:8-104,109-213`；IMDB `concept` 口径（`p_grad`）来自 `SFC-ALTI/notebooks/bert_imdb_circuit/IMDB_Research_Summary.md:61-85` `[已验证事实]`。

| 评测范围与模式 | 方法 | $K=1$ $\|\Delta R\|$ ↑ | $K=5$ $\|\Delta R\|$ ↑ | $K=10$ $\|\Delta R\|$ ↑ | $K=20$ $\|\Delta R\|$ ↑ | $K=10$ `k [SEP]` 占比 ↓ | Top-20 边在 `L0` / `L11` 的分布占比 |
|---|---|---|---|---|---|---|---|
| **SST-2 `l=0..11`** (`presoftmax_grad`, `margin`) | `SAE-Vanilla` | `0.0243` | `0.0699` | `0.1041` | `0.1422` | `2.4%` | **`71.8%`** / `0.0%` |
| **SST-2 `l=0..11`** (`presoftmax_grad`, `margin`) | **`OP-SAE (Single)`** | **`0.0586`** | **`0.2252`** | **`0.3990`** | **`0.6733`** | **`0.3%`** | `21.9%` / `32.3%` |
| **SST-2 `l=0..11`** (`presoftmax_grad`, `margin`) | `OP-SAE (OV)` | `0.0687` | `0.2602` | `0.4637` | `0.7944` | `2.3%` | `19.2%` / `9.1%` |
| **SST-2 `l=0..11`** (`presoftmax_grad`, `margin`) | `BERT-Frozen` | `0.0729` | `0.2665` | `0.4643` | `0.8675` | `16.9%` | `40.1%` / `0.5%` |
| **SST-2 `l=0..11`** (`presoftmax_grad`, `margin`) | `AttnLRP (No-SAE)` | **`0.0792`** | **`0.3461`** | **`0.6180`** | **`1.0978`** | `9.7%` | `18.7%` / `23.1%` |
| **SST-2 `l=1..11`** (排除 L0, `presoftmax_grad`) | `SAE-Vanilla` / **`Single`** / `OV` / `Frozen` / `No-SAE` | `0.0359` / **`0.0682`** / `0.0741` / `0.0844` / **`0.0877`** | `0.0700` / **`0.2537`** / `0.2771` / `0.3265` / **`0.3812`** | `0.1047` / **`0.4407`** / `0.4941` / `0.5975` / **`0.6793`** | `0.1882` / **`0.7391`** / `0.8544` / `1.0414` / **`1.1837`** | `2.6%` / **`0.6%`** / `3.0%` / `13.6%` / `9.4%` | — |
| **IMDB `l=0..11`** (`p_grad`, `concept` root) | `Raw-Attn` / `SAE-Vanilla` / **`OP-SAE (OV)`** / `BERT-Frozen` / `AttnLRP (No-SAE)` | `0.0081` / `0.0453` / **`0.0718`** / `0.0879` / `0.0737` | `0.0284` / `0.1436` / **`0.2414`** / `0.2556` / `0.2618` | `0.0405` / `0.2094` / **`0.3914`** / `0.4324` / `0.4461` | `0.0609` / `0.3171` / **`0.5994`** / `0.7065` / `0.7342` | `0.0%` / `0.7%` / **`0.8%`** / `9.8%` / `0.4%` | — |

- **打分公式 A/B 对照（`presoftmax_grad - p_grad` on SST-2 `test-256`）**：对 `OP-SAE (Single)` 而言，$K=1, 5, 10, 20$ 的 $\Delta(|\Delta R_{\text{margin}}|)$ 分别为 `-0.0090`、`-0.0124`、`-0.0010 [-0.0512, +0.0422]`、`+0.0017 [-0.0589, +0.0590]`，置信区间全部跨零（数学口径对齐了 Stage 2/3，但未带来经验干预增益）`[已验证事实]`（出处：`unified_margin_v1/04_edge_loc_test256/summary.md:205-213`）。

---

#### 表 6：双线性 QK 特征对分解覆盖率与真实模型 5 臂因果干预（`OP-SAE (Single)` 选边，`l >= 1`，OV 完全不动）
*数据来源*：
- Stage 2 分解占比：`SFC-ALTI/docs/OP_SAE_Research_Summary_and_Paper_Blueprint.md:232-241`（`qk_feat_inter_v1`, SST-2 `dev-128`）与 `IMDB_Research_Summary.md:86-89`（IMDB `dev-128`）；
- Stage 3 五臂干预（SST-2 `test-256`, `margin` root）：`SFC-ALTI/results/unified_margin_v1/05_qk_intervention_test256/summary.md:5-43`；
- Stage 3 三臂干预（IMDB `test-256`, `concept` root）：`SFC-ALTI/notebooks/bert_imdb_circuit/IMDB_Research_Summary.md:90-101` `[已验证事实]`。

- **Stage 2 行中心化打分 $\tilde{s}_h(q,k)$ 的绝对值占比（`dev-128`）**：
  - **SST-2**：纯 `Feature-Feature` ($C_{ij}$) 占 **`58.7% [57.0%, 60.3%]`**，`Feature-Bias` 占 `23.1%`（含特征项合计 `81.8%`），`Feature-Error` 占 `10.6%`，`Error-Error + Bias Residual` 占 `7.6%`；每边 Top-10 正向特征对之和占 $|\tilde{s}_h|$ 的 `66.7%`（机器精度重构误差 $< 10^{-6}$）`[已验证事实]`。
  - **IMDB**：纯 `Feature-Feature` ($C_{ij}$) 占 **`68.6% [67.6%, 69.5%]`**，`Feature-Bias` 占 `19.5%`（含特征项合计 `88.1%`），Top-10 正向特征对占 $|\tilde{s}_h|$ 的 `62.1%` `[已验证事实]`。

| SST-2 `test-256` 干预臂（`OP-SAE (Single)` 定位 `l>=1` Top-$K$ 边，每边最多 Top-10 对） | $K=1$ $\Delta R_{\text{margin}}$ | $K=1$ $\|\Delta R_{\text{margin}}\|$ ↑ | $K=5$ $\Delta R_{\text{margin}}$ | $K=5$ $\|\Delta R_{\text{margin}}\|$ ↑ | $K=10$ $\Delta R_{\text{margin}}$ | $K=10$ $\|\Delta R_{\text{margin}}\|$ ↑ | $K=10$ Flip Rate |
|---|---|---|---|---|---|---|---|
| **Arm 1: `Top-k Original`** (在选中边减去原 Top-10 对标量 $\Delta s$) | `-0.0257` | **`0.0320`** | `-0.1026` | **`0.1076`** | `-0.1726` | **`0.1790 [0.1561, 0.2042]`** | `0.78%` |
| **Arm 2: `Top-k Shuffled`** (同边同特征多重集，打乱 Q-K 配对产生 $\Delta s$) | `-0.0123` | `0.0235` | `-0.0454` | `0.0689` | `-0.0727` | `0.1065 [0.0916, 0.1232]` | `0.78%` |
| **Arm 3: `Random-k`** (同边随机选活跃特征对产生 $\Delta s$) | `-0.0001` | `0.0006` | `-0.0005` | `0.0016` | `-0.0008` | `0.0020 [0.0017, 0.0023]` | `0.00%` |
| **Arm 4 (Ctrl A): `Matched-Δs Same-Layer Random-Edge`** (将 Arm 1 精确相同的 $\Delta s$ 注入同层同头非 Top 随机边) | `+0.0002` | **`0.0007`** | `+0.0003` | **`0.0019`** | `+0.0011` | **`0.0039 [0.0031, 0.0048]`** | `0.00%` |
| **Arm 5a (Ctrl B): `Feature-Vector QK-Only Top`** (在指定头 Q/K 输入侧直接减去高分对涉及的 SAE 特征方向向量并集) | `-0.0823` | **`0.1072`** | `-0.3066` | **`0.3447`** | `-0.4819` | **`0.5485 [0.4605, 0.6434]`** | **`3.91%`** |
| **Arm 5b (Ctrl B): `Feature-Vector Norm-Matched Random`** (同位置、同特征数、严格匹配 $L_2$ 范数的随机活跃 SAE 特征方向消融) | `-0.0210` | **`0.0598`** | `-0.0892` | **`0.1470`** | `-0.1509` | **`0.2271 [0.1963, 0.2601]`** | `1.17%` |

- **统计显著性**：全部 $K \in \{1, 5, 10\}$ 下的 12 项配对 Bootstrap 对比（`Arm 1 vs Arm 2`、`Arm 1 vs Arm 3`、`Arm 1 vs Ctrl A`、`Arm 5a vs Ctrl B 5b`）经 Holm-Bonferroni 校正后**全部达到 $p_{\text{Holm}} = 0.0012$**`[已验证事实]`。

---

#### 表 7：扩展与外推实验（深度补偿 $\tau$、Bilinear Shapley、DecompX 前向分解可行性）
*数据来源*：`unified_margin_v1/03_dev128_ablation_and_depth/summary.md:34-41`、`bilinear_shapley_orth_v1/evaluate/summary.md:9-46`、`decompx_feasibility/research/*/dev/topk_k64_x16/efbdef46cb3c49f5ad9d796583f1fb00/summary.json` & `metrics.csv` `[已验证事实]`。

1. **截断逐层能量守恒投影 $\tau$ 扫描（SST-2 `dev-128`, `margin` root）**：
   - $\tau = 1.00$（标准 `OP-SAE (Single)`）：`Comp = 0.3568, Suff = 0.0343, NAE = 1.703, σ_max = 97.01`；
   - $\tau = 1.25$：`Comp = 0.3568, Suff = 0.0342, NAE = 23.641, σ_max = 1129.32`；
   - $\tau = 2.00$：`Comp = 0.3585, Suff = 0.0296`，但 **`NAE` 暴涨至 `361.295`、`Mag Ratio = 361.898`、复合谱 $\sigma_{\max}$ 爆炸至 `35,583.32`**（重新引入严重尺度失真，尝试失败）`[已验证事实]`。
2. **基线锚定双线性 Shapley 2×2 消融（SST-2 `dev-128`, `Notebook 37`）**：
   - 相对单流对照 `Control_AttnLRP_orth`（`concept` root `0.3577 / 0.0366`），`V1_PV_shap`（`+0.0034 / +0.0020`）、`V2_QK_shap`（`+0.0021 / +0.0011`）、`V3_QKPV_shap`（`-0.0047 / +0.0021`）全部判定为 **`no difference`**（$p_{\text{Holm}} = 1.0000$），完整割线对齐版 `V3p_FullAligned` 为 `worse (Comp)`（$\Delta\text{Comp} = -0.0168\ [-0.0336, +0.0004]$）`[已验证事实]`。
3. **DecompX 前向源 Token 贡献向量压缩可行性与正交诊断（SST-2 内部 validation `dev-128`, `Notebook 38`）**：
   - **跨范式谱诊断（Exp 3，`none` 偏置模式）**：12 层复合谱范数呈现与反向归因完全一致的几何规律——`Dense-DecompX` 为 **`62.12`**，原生斜交 `SAE-DecompX` 放大至 **`726.66`**（**`11.7×`**），而正交投影 `OP-SAE-DecompX` 压回 **`26.43`**；`OP-SAE-DecompX` 的 `Comp / Suff` 为 `0.3230 / 0.0371`，显著击败 `SAE-SpecNorm` (`+0.0312 / -0.0294`)、`PCA` (`+0.1046 / -0.0778`)、`TopK-Neuron` (`+0.0817 / -0.0304`) 与 `RandomOrth` (`+0.2218 / -0.1398`)`[已验证事实]`。
   - **局限与未达标项**：(a) 相对 `Dense-DecompX` (`0.3222 / 0.0386`)，虽然点估计相近（$\Delta\text{Comp}=+0.00084\ [-0.0107, +0.0112]$, $\Delta\text{Suff}=-0.00153\ [-0.0190, +0.0145]$），但因 128 条样本置信区间宽度略超预设非劣效边界（Comp 边界 `0.01`、Suff 边界 `0.005`），**两项非劣效性检验均为 `passed: false`**，且最终 token margin 贡献向量的相对 $L_2$ 误差均值为 **`0.675`**；(b) 单 hook 压缩（Exp 1）在 L10 的下游分数 NAE 上，固定 `PCA` (`0.1017`) 小于 `OP-SAE` (`0.1279`)；(c) 效率测试（Exp 2）中，$T=512$ 合成单 FFN 在**预构建子空间**条件下 `AbsDot` 内核耗时 `37.43 ms`（快于分块稠密 `277.55 ms`），但**计入在线子空间构建（`273.27 ms`）后总耗时为 `310.93 ms`（慢于稠密基线）**；在 4 条真实短句（$T \in \{9, 11, 15, 21\}$）端到端测试中，`AbsDot` 低秩耗时 `108.7–174.6 ms`，慢于优化稠密版 `55.1–57.5 ms`，且增量峰值显存更高（`25.1–74.8 MB` vs `5.3–30.3 MB`）`[已验证事实]`。

---

## 第二步：重构论文故事线（Evidence-Grounded Narrative Architecture）

> **叙事定位建议**：放弃“全面刷爆无 SAE 归因 SOTA”或“端到端计算加速”的脆弱叙事；将论文锚定为**《连接输入归因与内部机制干预的深层稀疏特征传播：斜交谱放大的几何诊断与正交子空间修复》**。以下四节严格按因果链推进，可直接作为论文 Introduction → Motivation/Diagnosis → Method → Experiments 的骨架。

---

### 2.1 现状与核心痛点（Status Quo & Problem）

当我们试图解释冻结的 Transformer 分类器（如 BERT-base）为何做出某一预测时，需要在两个层面上给出自洽且可证伪的回答：**外部输入层**（哪些输入 token 支撑了预测？）与**内部计算层**（这些 token 通过哪些具体的隐藏特征和注意力路由路径发挥了因果作用？）。

现有方法在这两个层面之间存在明显断层：
1. **稠密传播方法忠实度高，但内部变量不可拆解**：以 `AttnLRP (No-SAE)` 和 `BERT-Frozen` 为代表的逐层反向传播方法在连续 768 维隐藏向量空间上分配相关性。在 SST-2 `test-1000` 物理删词评测中，`AttnLRP (No-SAE)` 达到了很强的输入排序性能（`Comp = 0.3730, Suff = 0.0156`，显著优于传统注意力混合基线 `ALTI` 的 `0.2826 / 0.0499`，见 `unified_margin_v1/02_test1000_main/summary.md`）以及注意力边 knockout 破坏力（`test-256` $K=10$ 时 $|\Delta R_{\text{margin}}| = 0.6180$，见 `04_edge_loc_test256/summary.md`）`[已验证事实]`。然而，稠密隐藏状态存在多义叠加（superposition），本身不提供离散、可跨样本索引且可单独消融的特征坐标，难以直接回答“哪几组语义特征的交互驱动了某条关键注意力边”`[基于数据的合理推断]`。
2. **真实模型一阶梯度与简单路径积分严重偏离有限删词效应**：直接在真实非线性 BERT 上求一阶梯度（`RealOVQK`）在 SST-2 `dev-128` 上的 `Comp / Suff` 仅为 `0.150 / 0.181`，与单 token 物理删词效应的 Spearman 相关系数仅 `0.183`（`audit/WORK_AUDIT_REPORT.md:183`、`deletion_split_v1/split/summary.md:42`）；即便引入高层因果筛选概念做词嵌入空间 100 步积分梯度（`SFC-IG`），其在 SST-2 `test-1000`（`0.3352 / 0.0329`）和 IMDB `test-371`（`0.3804 / 0.0364`）上的忠实度仍显著落后于冻结门控/LRP 类传播方法`[已验证事实]`。
3. **注意力路由（QK）在真实删词反事实中占据约四成份额，不能被忽略**：既有稀疏特征电路（SFC）式归因通常冻结注意力矩阵 $P_l$（仅沿 OV 内容路径传播）。我们在 SST-2（`dev-128`）与 IMDB（`dev-128`）上构造了四项依序相减的精确反事实分解（Value 移除 `ov` + 注意力重归一化 `renorm` + 剩余打分改变 `score` + 等长掩码到物理删词残差 `position`）。在该指定分解次序与逐样本绝对值归一化口径下，`renorm + score` 合计占 SST-2 总效应的 **`40.0%`**（`concept` root；`margin` root 为 **`39.2%`**）以及 IMDB 的 **`40.4%`**（其中纯 `score` 项在 SST-2 占 `20.9%`–`22.6%`，在 IMDB 占 `29.6%`，见 `deletion_split_v1/split/summary.md`）`[已验证事实]`。因此，一套完整的内部解释框架必须同时覆盖 OV 内容流与 QK 注意力路由机制`[基于数据的合理推断]`。

---

### 2.2 为什么引入 SAE，以及引入后暴露出的新技术瓶颈（Motivation for SAE & Newly Exposed Bottlenecks）

#### A. 引入 TopK SAE 的不可替代作用
为了在不改变原模型预测的前提下给每层隐藏状态赋予可定位、可干预的特征坐标，我们在 BERT 全栈 12 层的 `attention.output.LayerNorm` 输出端挂载了字典规模为 $12{,}288$、每位置激活 $k=64$ 的 TopK SAE，并将前向计算写为残差保真形式：
$$h_l = b_{\text{dec},l} + D_{A,l} a_{A,l}(h_l) + e_l$$
其中前向保留重构残差 $e_l$ 使分类器输出与原 BERT 逐位精确一致（`unified_margin_v1` 实测前向最大误差 `0.00e+00`–`7.53e-04`），而离散的活跃特征集合 $A$ 则充当：(1) 约束反向归因仅沿稀疏特征通道流动的桥梁；(2) 将高层注意力头的 QK 双线性打分拆解为特征交互项并在原模型中实施特征向量消融的最小操作单元`[已验证事实]`（出处：`sfc_alti/orth_sae_attribution.py:1-15`、`sfc_alti/qk_feature_interactions.py:262-355`）。早期在 L11 `[CLS]` 上的单特征因果消融与加权 vs 等权对照（`SFC-IG` 加权 `0.3352 / 0.0329` vs 等权 `0.0888 / 0.1935`，见 `concept_pipeline/v1/comparison.md:8-9`）证实了所提取的 SAE 特征方向对模型预测具备真实的单节点干预敏感性`[已验证事实]`。

#### B. 引入深层 SAE 后新暴露的三大技术失效现象（量化诊断证据）
为了让反向归因真正落到活跃的 SAE 特征路径上（而非通过误差项 $e_l = h_l - \hat{h}_l$ 与 $\hat{h}_l$ 相互抵消退化回恒等算子 $I$），原生深层 SAE 归因（`SAE-Vanilla` / `M6`）在反向传播时对 $e_l$ 施加 `stop-gradient`。本地诊断实验揭示，这一标准操作在跨越 12 层深度的复合传播中引发了严重的**几何谱放大与信号扭曲**：

1. **失效现象一：非对称斜交雅可比导致的跨层复合谱爆炸与方向漂移**  
   在活跃集合 $A$ 固定时，原生 TopK SAE 的局部反向算子为 $J_{A,l} = D_{A,l} W_{\text{enc},A,l}$。由于过完备字典原子非正交且编码器与解码器非严格伪逆，$J_{A,l}$ 是非幂等的斜交算子：在 SST-2 `dev-128` 上，单层最大奇异值实测达 $\sigma_{\max}(J_{A,l}) \in [2.585, 4.753]$，12 层奇异值连乘理论上界高达 **`3.26 × 10^6`**（`[CLS]`，见 `orth_sae_v1/evaluate/summary.md:7-24`）`[已验证事实]`。  
   通过 25 步 JVP/VJP 幂迭代实测整条 12 层冻结注意力链的**真实复合谱范数** $\sigma_{\max}(\mathcal{J}_{11\to 0})$（`dev-32`，见 `composite_spectrum_v1/evaluate/summary.md`）：
   - 在 **SST-2** 上，复合谱范数从无 SAE 冻结链（`BERT-Frozen`）的 **`142.56`** 暴涨至 `SAE-Vanilla` 的 **`1286.09`**（逐样本比值均值 **`9.75×`**），输入层 `x0` 内容梯度范数从 `1.097` 发散至 **`4.859`**，且与无 SAE 冻结链的输入内容梯度余弦相似度跌至 **`0.136`**`[已验证事实]`。
   - 在长文本 **IMDB** 上，谱放大进一步恶化：复合谱范数从 **`221.99`** 暴涨至 **`10,355.39`**（逐样本比值均值 **`51.60×`**），输入全局梯度余弦仅为 **`0.122`**（内容余弦 `0.208`）`[已验证事实]`。
   - 这种现象并非反向梯度独有：在 `Notebook 38` 的前向源 token 贡献分解（`DecompX` Exp 3，`dev-128`）中，原生斜交 `SAE-DecompX` 的 12 层复合谱同样从稠密基线的 **`62.12`** 爆炸至 **`726.66`**`[已验证事实]`。

2. **失效现象二：单 Token 归因尺度极度失真，且内部注意力边定位近乎瘫痪**  
   - 在单 token 物理删词幅值保真度上，SST-2 `test-1000`（`test1000_nae_v1/evaluate/summary.md`）显示 `SAE-Vanilla` 的归一化绝对误差（NAE）高达 **`175.321`**（`concept` root）与 **`242.923`**（`margin` root，幅值比 `Mag Ratio = 243.51×`）`[已验证事实]`。
   - 更致命的是在内部机制定位上：在 SST-2 `test-256` 真实模型注意力边 knockout 基准（`unified_margin_v1/04_edge_loc_test256/summary.md`，`presoftmax_grad`）中，由于深层斜交谱放大将底层噪声指数级抬高，`SAE-Vanilla` 选出的 Top-20 边有 **`71.8%` 堆积在 L0**、`22.7%` 在 L1，而高层 L9–L11 合计几乎为 **`0.0%`**！敲除其选出的 Top-10 边仅引起 **`0.1041`** 的平均 $|\Delta R_{\text{margin}}|$（预测翻转率仅 `0.39%`），不足无 SAE 基线的五分之一`[已验证事实]`。早期跨层剪枝图（`circuit_graphs/v1/report/summary.md:17`）在 `span_L0-11` 上取得负向的 SFC Faithfulness（`-1.024`），同样印证了未经几何校正的深层原生 SAE 传播无法可靠定位跨层电路`[已验证事实]`。

3. **失效现象三：直接接入 QK 路径或仅加双线性守恒规则均无法解除瓶颈**  
   - 直接在 `SAE-Vanilla` 上解冻朴素 Softmax QK 梯度，不仅在 SST-2 `test-1000` 上使 Comp 显著倒退 `-0.0102`（`0.3573 → 0.3471`），其在 `dev-128` 上提取出的 QK 分量与真实无穷小扰动（$\alpha=0.001$）QK 效应的 Spearman 相关系数仅为 **`0.012`**（`NAE = 1766.86`，即便恢复真实 LN 与 GELU 导数后相关性也仅 `0.108`，见 `qk_diag_v1/report/qk_diagnostic_report.md:415-419`）`[已验证事实]`。
   - 即便引入 AttnLRP 的 `half_rule` 消除双线性重复计数，只要保留原生斜交 SAE 算子（`AttnLRP_feat_mask`），其在 SST-2 `test-1000` 上的 NAE 仍高达 **`51.332`**（`concept`）与 **`71.303`**（`margin`）（`test1000_nae_v1/evaluate/summary.md:16,32`）`[已验证事实]`。

---

### 2.3 方法演进脉络（Methodological Progression：发现问题 $\to$ 提出假设 $\to$ 设计机制 $\to$ 消融与泛化验证）

围绕**“如何在保持 BERT 前向预测精确不变、且全程约束于稀疏活跃 SAE 特征空间的前提下，消除深层跨层谱放大并打通输入归因与内部 QK 干预”**这一核心科学问题，本地工作完成了以下五步推进：

#### 第一步：【核心几何修复】以活跃解码子空间正交投影 $P_A$ 替换斜交算子 $J_A$
- **假设与机制设计**：深层放大的根源不是“稀疏特征子空间本身信息不足”，而是反向算子 $J_A = D_A W_{e,A}$ 用非正交编码器行去读取非正交解码器列造成的斜交拉伸。若固定每位置由编码器选出的同一活跃集合 $A$，仅将反向传播算子替换为活跃解码方向 $\text{span}(D_A)$ 上的岭正则化正交投影：
  $$P_A = D_A (D_A^\top D_A + \lambda I)^{-1} D_A^\top, \quad \text{前向：} h_{\text{out}} = P_A h + \text{stopgrad}(h - P_A h)$$
  由于若 $D_A$ 的非零奇异值为 $s_i$，则 $P_A$ 的非零特征值为 $\frac{s_i^2}{s_i^2 + \lambda} \in (0, 1)$，必有 $\|P_A\|_2 \le 1$（实测 $\sigma_{\max}(P_A) \le 1.000000$），从数学上根除了单层 SAE 算子的局部范数扩张`[已验证事实]`（出处：`sfc_alti/orth_sae_attribution.py:1-15`、`orth_sae_v1/evaluate/summary.md:7-20`）。
- **几何修复实证**：替换为 $P_A$ 后（`OP-SAE (OV)`），SST-2 `dev-32` 全序列复合谱范数从 `1286.09` 骤降至 **`104.25`**（无 SAE 冻结链的 `0.753×`），输入层内容梯度余弦从 `0.136` 翻倍至 **`0.281`**；IMDB `dev-32` 复合谱范数从 `10,355.39` 骤降至 **`176.96`**（无 SAE 冻结链的 `0.860×`），输入层内容梯度余弦从 `0.208` 翻倍至 **`0.409`**（全局余弦 `0.122 → 0.324`）`[已验证事实]`。同时，$\lambda \in [10^{-6}, 10^{-2}]$ 跨越 4 个数量级时，IMDB `dev-128` 的 Comp（`0.4112 → 0.4093`）、Suff（恒为 `0.0162`）与边定位几乎零波动，无需针对数据集调参`[已验证事实]`（出处：`IMDB_Research_Summary.md:111-118`）。
- **工程可行性修复**：通过自定义 GPU 原生 Cholesky 反向算子 `_OrthProjectGPUFn`，在梯度数值一致性达 `max_abs = 5.22e-08, min_cos = 1.000000` 的条件下，将 SST-2 单样本延迟（`bs=1`）从旧版 CPU `float64` 求解的 `224.54 ms` 降至 `104.68 ms`（`OP-SAE (OV)`）与 `120.40 ms`（`OP-SAE (Single)`，仅为 `SAE-Vanilla` 的 `1.21×`；`bs=16` 时为 `10.71 ms/样本`）`[已验证事实]`（出处：`unified_margin_v1/SUMMARY_MASTER.md:9,21-44`）。

#### 第二步：【排除替代解释的消融实验】验证收益来自“动态 SAE 语义子空间 + 正交几何”的缺一不可组合
- **直接动机**：审稿人必然追问——$P_A$ 的改善是否仅仅因为“把每层算子范数压到了 $\le 1$”，或者任何 64 维正交投影都能做到？
- **消融设计与证据**：在 SST-2 `dev-128`（`unified_margin_v1/03_dev128_ablation_and_depth/summary.md`）与 IMDB `dev-128`（`IMDB_Research_Summary.md:32-42`）上固定相同的 rank-64 预算，对比 4 类替代算子：
  1. **只控尺度不改斜交几何（`SAE-SpecNorm`，$J_A/\sigma_{\max}(J_A)$）**：因除掉最大奇异值后其余 63 个方向全部严重收缩，12 层连乘导致输入梯度彻底消失（$\|\nabla_{x_0}\|_2 = 0.000, \text{Mag Ratio} = 0.000$），SST-2 Comp 跌至 `0.3184`（Suff `0.0558`）`[已验证事实]`；
  2. **只用静态正交低秩子空间（`PCA64-Orth`）**：虽每层保留了 71%–82% 的训练语料方差，但缺乏样本与 token 位置自适应性，SST-2 Comp 跌至 `0.3166`（NAE `14.707`），IMDB Comp 跌至 `0.2801` `[已验证事实]`；
  3. **非 SAE 的动态轴对齐或随机正交子空间（`Top64-Neuron` / `RandOrth64`）**：跨层子空间失配导致信号坍缩（`Mag Ratio <= 0.006`），SST-2 Comp 分别崩盘至 `0.2557` 与 `0.1440` `[已验证事实]`。
  - **结论**：在两个数据集（以及 `Notebook 38` DecompX Exp 3）中，唯有“动态 TopK SAE 活跃方向 + 正交投影 $P_A$”能同时维持健康的跨层梯度流与高归因忠实度，对上述 4 类同秩对照全部取得显著胜利`[已验证事实]`。

#### 第三步：【架构收束：确立核心主方法 `OP-SAE (Single)`】剥离双流稠密旁路，统一输入归因与注意力路由
- **过渡弯路与自我纠偏**：项目早期（`Notebook 30`）曾构造非对称双流变体 `OP-SAE (Dual)`（原 `OP-SAE (OV+QK)`），其 OV 流经 $P_A$、但 QK 流走不经 SAE 的稠密旁路。后续在 `Notebook 34`（`ov_qk_balance_v1/evaluate/summary.md:11,30`）诊断发现：由于 12 层 $P_A$ 存在子空间收缩，双流版中 **65.93% 的输入梯度范数来自完全未经过任何 SAE 的稠密 QK 旁路**（且该旁路分数与无 SAE `AttnLRP` 的 QK 分数余弦高达 `0.9512`），在 IMDB `test-371` 上其表现（`0.4466 / 0.0211`）甚至劣于纯 OV 底座 `OP-SAE (OV)`（`0.4565 / 0.0206`），且调节双流权重 $\beta$ 或线性增益 $\alpha$ 均无显著收益`[已验证事实]`。
- **核心主方法定稿（`Notebook 35–36`）**：因此，我们将 **`OP-SAE (Single)`** 确立为唯一纯粹的单流全稀疏主方法——在单条前向/反向传播链中，每层隐藏状态统一经过 $P_A$，同时在注意力层启用 AttnLRP 的双线性 `half_rule`（使 OV 与 QK 梯度全部严格受限于 12 层活跃 SAE 子空间），并将归因目标统一简化为分类器的预测 `margin`（实证确认 `margin` 与 L11 因果 `concept` 根在 `test-1000` 上配对差为 `0.0000 [-0.0020, +0.0021]`，无需依赖复杂的预筛选概念根即可直接解释模型预测）`[已验证事实]`（出处：`unified_margin_v1/02_test1000_main/summary.md:13,27-32`）。
- **外部归因验证与局部规则对照**：
  - 在统一 `margin` 与 `[MASK]` 基线的 SST-2 `test-1000` 主表中，`OP-SAE (Single)` 取得 **`Comp = 0.3675, Suff = 0.0170`**，在 Comp 上显著优于原生 `SAE-Vanilla`（`0.3573`，$\Delta\text{Comp} = +0.0102$, $p_{\text{Holm}} = 0.0088$；Suff 差异 `-0.0020` 未达显著），并将单 token NAE 从 `SAE-Vanilla` 的 **`242.923`**（`concept` 下 `175.321`）压降至 **`1.485`**（`concept` 下 **`1.222`**，甚至低于无 SAE `AttnLRP` 的 `1.851` / `1.388`）`[已验证事实]`。
  - *注（析因说明）*：`OP-SAE (Single)` 与 `SAE-Vanilla` 之间同时改变了“正交投影 $P_A$”和“注意力传播规则（冻结 $P_l$ vs `half_rule` 解冻 QK）”。结合同表中的纯冻结注意力正交版 `OP-SAE (OV)`（`Comp = 0.3680, Suff = 0.0204, NAE = 5.483`）与非正交 `half_rule` 版 `AttnLRP_feat_mask`（`test-1000` `NAE = 71.303`，`dev-128` `Comp = 0.3544`）可知：**Comp 的提升与谱放大的消除主要归功于正交投影 $P_A$**，而引入单流 `half_rule` QK 进一步将单 token 幅值误差 NAE 从 `5.483` 校准至 `1.485` 并把 Suff 点估计从 `0.0204` 压至 `0.0170`（$p_{\text{Holm}} = 0.0666$）`[基于数据的合理推断]`。
  - *局部规则负向消融（`Notebook 37`）*：在 `OP-SAE (Single)` 基础上将 `half_rule` 替换为 `[MASK]` 锚定的双线性 Shapley 分摊，在 `dev-128` 上未产生统计显著收益（`V2_QK_shap` $\Delta\text{Comp} = +0.0021, p_{\text{Holm}}=1.0$），验证了保持简洁无参 `half_rule` 的合理性`[已验证事实]`。

#### 第四步：【内部机制验证】从注意力边定位到双线性 QK 特征对拆解与真实向量干预
- **Stage 1（修复内部注意力边定位）**：在 SST-2 `test-256` 上，将 `OP-SAE (Single)` 的预 Softmax 边梯度打分用于全 12 层 Edge Knockout（`unified_margin_v1/04_edge_loc_test256/summary.md`），$K=10$ 时的平均预测变化 $|\Delta R_{\text{margin}}|$ 从 `SAE-Vanilla` 的 **`0.1041`** 跃升至 **`0.3990`**（$p_{\text{Holm}} = 0.0016$，提升 **`3.8×`**；`OP-SAE (OV)` 达 **`0.4637`**），消除了 `SAE-Vanilla` 将 71.8% 边错误堆积在 L0 的病态塌陷。在长文本 IMDB `test-256` 上，`OP-SAE (OV)` 同样以 $p_{\text{Holm}} = 0.0016$ 在全部 $K \in \{1,5,10,20\}$ 上大幅击败 `SAE-Vanilla`（$K=10$ $|\Delta R_{\text{concept}}|$: `0.3914` vs `0.2094`）`[已验证事实]`。
- **Stage 2（双线性 QK 特征对精确展开）**：对定位出的高层关键边（$l \ge 1$），通过冻结层间映射将 Q、K 输入精确分解为上游活跃 SAE 特征、误差与偏置。实测纯 `Feature × Feature` 交互项 $C_{ij}$ 在行中心化打分中占绝对贡献量的 **`58.7%`**（SST-2）与 **`68.6%`**（IMDB），且每条边不到 0.5% 的 Top-10 正向特征对即可解释超过 62%–66% 的行中心化打分幅值，并能提取出如 `but → tries`（转折连词特征 × 尝试动词特征）、`enjoyable → trash`（褒贬修饰转折）等高可读性案例`[已验证事实]`（出处：`OP_SAE_Research_Summary_and_Paper_Blueprint.md:232-288,358-390`）。
- **Stage 3（双对照真实前向干预，排除标量循环论证）**：针对早期仅在同一条边注入不同大小 $\Delta s$（Original vs Shuffled）存在单调响应循环性的风险，`Notebook 36` Task 5 在真实非线性 BERT（OV 完全不动，SST-2 `test-256`, $K=10$）上完成了严格受控的 5 臂干预（`05_qk_intervention_test256/summary.md`）：
  1. **边位置因果敏感性（Control A）**：将原 Top-10 特征对产生的完全相同标量扰动 $\Delta s$ 注入 `OP-SAE (Single)` 选中的边，引起 **`0.1790`** 的 $|\Delta R_{\text{margin}}|$；而将完全相同的 $\Delta s$ 复制到同层同头非 Top 随机边，仅引起 **`0.0039`**（$p_{\text{Holm}} = 0.0012$），证实所定位的注意力边对路由扰动具有高度特异的因果敏感性`[已验证事实]`。
  2. **特征对配对集中度（Shuffled 对照）**：在同一选中边上保持活跃 Q/K 特征多重集不变、仅打乱配对，效应从 `0.1790` 降至 **`0.1065`**（$p_{\text{Holm}} = 0.0012$；IMDB `test-256` 上 $|\Delta R_{\text{concept}}|$ 从 `0.3220` 降至 `0.1680`, $p_{\text{Holm}} = 0.0006$），证实双线性交互能量集中在特定特征配对上`[已验证事实]`。
  3. **SAE 特征方向集合的真实向量级因果效应（Control B）**：不注入标量 $\Delta s$，而是直接在指定头的 Q/K 输入向量中消融高分交互所涉及的活跃 SAE 特征方向，引起高达 **`0.5485`** 的 $|\Delta R_{\text{margin}}|$（预测翻转率 `3.91%`），显著超过在同位置消融相同数量且**严格匹配 $L_2$ 范数**的随机活跃 SAE 特征方向（**`0.2271`**，翻转率 `1.17%`，$p_{\text{Holm}} = 0.0012$）`[已验证事实]`。

#### 第五步：【跨范式外推诊断】DecompX 前向贡献分解中的几何规律复现
- 在 `Notebook 38` 中将同一套 12 层 SAE 接入完全不同的前向源 token 贡献向量传播框架（`DecompX`），再次观测到原生斜交算子的复合谱放大（`62.12 → 726.66`）与正交投影 `OP-SAE` 的谱压制（`26.43`）及同秩消融全面胜出`[已验证事实]`。这一结果作为独立附录或讨论小节的机制外推证据，表明“深层斜交谱放大与正交子空间修复”是跨层稀疏特征传播的共性几何现象，而非单一反向梯度实现下的偶然伪影`[基于数据的合理推断]`。

---

### 2.4 核心贡献与边界（Claims & Trade-offs）

#### A. 能被本地实证数据 100% 钉死的 3 条核心贡献

1. **揭示并量化了深层原生 SAE 归因中的“前向保真但反向谱爆炸”几何病根** `[已验证事实]`  
   在两套冻结 BERT-base 模型（短文本 SST-2 与长文本 IMDB）及两种跨层归因范式（反向梯度归因与前向 DecompX 分解）中，实证证明：即使通过残差补偿使前向预测 100% 精确一致，重复穿过原生 TopK SAE 的局部非正交斜交算子 $J_A = D_A W_{e,A}$ 仍会导致 12 层复合谱范数放大 **`9.75×`**（SST-2）至 **`51.60×`**（IMDB），造成单 token 归因幅值百倍失真（SST-2 `test-1000` NAE 达 `175.3–242.9`）以及内部注意力边定位向底层 L0 病态塌陷（Top-20 边 `71.8%` 堆积于 L0）。

2. **提出零重训的正交子空间投影传播（OP-SAE），在严格受控的同秩消融下修复深层 SAE 归因与边定位** `[已验证事实]`  
   在不重训 SAE、不改变活跃特征集合且保持前向精确一致的前提下，用活跃解码子空间岭正则正交投影 $P_A$（配合 GPU Cholesky 实现，单样本开销仅 `1.21×`）保证局部算子范数 $\le 1$，将复合谱压回无 SAE 基线的 `0.75×–0.86×` 并使输入梯度方向余弦翻倍。在同秩（rank-64）消融中显著击败谱归一化、固定 PCA、Top-K 神经元与随机正交子空间；在统一协议 SST-2 `test-1000` 上单流主方法 `OP-SAE (Single)` 显著提升原生 SAE 的 Comp（`+0.0102`, $p_{\text{Holm}}=0.0088$）、将单 token NAE 压至 `1.485`（`concept` 下 `1.222`），并在 `test-256` 上将注意力边 knockout 效应提升 **`3.8×`**（`0.1041 → 0.3990`, $p_{\text{Holm}}=0.0016$）。

3. **构建从单流稀疏传播到双线性 QK 特征对分解与范数匹配向量干预的闭环验证协议** `[已验证事实]`  
   基于 `OP-SAE (Single)` 定位的高层注意力边，在机器精度（分解误差 $<10^{-6}$）下证明纯 SAE 特征对交互项 $C_{ij}$ 覆盖了行中心化注意力打分的 **`58.7%`**（SST-2）与 **`68.6%`**（IMDB）；并通过 `test-256` 上保持 OV 不动的**同 $\Delta s$ 跨边随机对照**（`0.1790` vs `0.0039`）与**同范数随机活跃特征方向向量消融对照**（`0.5485` vs `0.2271`，均 $p_{\text{Holm}}=0.0012$），证实所提取的路由边及 Q/K 活跃 SAE 特征方向集合在原模型中具备显著的功能因果效应。

---

#### B. 必须坦诚交代的方法权衡（Trade-offs）与适用边界

1. **稀疏子空间约束相对于无损稠密强基线（`AttnLRP No-SAE`）的忠实度代价** `[已验证事实]`  
   - **客观差距**：在每层将 768 维反向信号强制投影至 64 维子空间（丢弃 11/12 的正交补维度）必然损失部分残差流预测信息。在 SST-2 `test-1000` 上，`OP-SAE (Single)` 的 Comp（`0.3675`）略低于无损 `AttnLRP (No-SAE)`（`0.3730`，配对差 `-0.0055 [-0.0105, -0.0008]`），单 token 排序相关性 $\rho$（`0.461` vs `0.525`）和 `test-256` 边 knockout 绝对破坏力（$K=10$: `0.3990` vs `0.6180`）也低于 `AttnLRP (No-SAE)`。
   - **为何该权衡在研究目标下合理**：`AttnLRP (No-SAE)` 在全 768 维连续空间传播，不提供离散的中间层特征节点；`OP-SAE (Single)` 并非旨在取代稠密方法去刷纯黑盒 token 删除榜单，而是在**付出极小外部归因代价（Comp 仅差 `0.0055`、Suff `0.0170` vs `0.0156` 置信区间跨零、单 token NAE `1.485` 甚至优于 `No-SAE` 的 `1.851`）的前提下，换取全栈 12 层纯稀疏特征路径约束，并比原生 `SAE-Vanilla` 大幅挽回了跨层归因与边定位能力**。

2. **正交投影的深度梯度衰减（Depth Attenuation）与底层召回边界** `[已验证事实]`  
   - 压制谱爆炸的背面代价是深层子空间收缩：经过 12 层 $P_A$（尤其穿过重构相对最弱的 L7–L6 瓶颈层）后，`OP-SAE (Single)` 在输入层 `x0` 的内容梯度范数衰减至 `0.0458`（`BERT-Frozen` 为 `1.4249`，衰减约 `31×`；`OP-SAE (OV)` 为 `0.1754`，衰减约 `8×`，见 `unified_margin_v1/03_dev128_ablation_and_depth/summary.md:32,38`）。
   - 这使跨层混合排序更偏向高层（`OP-SAE (Single)` Top-20 边有 `32.3%` 位于 L11，`AttnLRP No-SAE` 亦有 `23.1%` 位于 L11），削弱了对中底层因果边的召回。**尤其不能将“全层 `k [SEP]` 占比低于 `BERT-Frozen`”包装为 $P_A$ 的语义去噪特性**——实验已证明 `BERT-Frozen` 的 `[SEP]` sink 主要集中在 L0，排除 L0（`l=1..11`）后 `BERT-Frozen` 的边 knockout 破坏力反超 `OP-SAE`（`edge_loc_bench_v1/evaluate/summary.md:60-100`）。同时，简单用截断逐层范数放大（$\tau > 1$）补偿衰减会重新引爆复合谱与 NAE（$\tau=2.0$ 时 NAE 升至 `361.3`），如何在不破坏尺度稳定性的前提下做跨层深度校准仍是开放问题。

3. **内部向量干预的因果粒度边界（集合效应 vs 单特征对二阶交互）** `[已验证事实]`  
   - `Task 5` 的 Control B（`unified_margin.py:783-814`）对每条选中边上 Top-10 特征对涉及的 Query 特征索引取并集、Key 特征索引取并集，并在该头输入侧同时减去两侧向量和。由于修改某一位置的 Q 或 K 向量会同时影响该头注意力矩阵同一行或同一列的其他边，且同时消融 Q 与 K 混合了一阶主效应与二阶交叉项，**当前实验严格证明的是“高分对所涉及的 Q/K 活跃 SAE 特征方向集合的因果功能影响”，尚不能等价于“单个孤立特征对 $(i,j)$ 纯二阶交互项的排他因果认证”**。

4. **计算开销与模型架构适用范围边界** `[已验证事实]`  
   - 在反向梯度框架下，GPU Cholesky 版 `OP-SAE (Single)` 相比无 SAE 的 `AttnLRP` 有约 `1.10×`（`bs=1`: `120.4` vs `109.0 ms`）至 `1.63×`（`bs=16`: `10.71` vs `6.58 ms`）的合理延迟开销；但在前向源 token 贡献传播框架（`DecompX`）下，因在线子空间构建开销高于单层 FFN 节省，**端到端尚未实现加速或降显存**（`Notebook 38` Exp 2）。此外，当前全部实证结论均建立在两套 12 层 encoder-only BERT-base 情感分类模型上，向更深层自回归 Decoder-only 大语言模型（如 Llama/Gemma）及非分类任务的外推尚未在本地验证`[证据不足/待补实验]`。

---

## 第三步：严格审稿人压力测试（《审稿人质疑与漏洞清单》）

> 以下切换为挑剔的顶会（ICLR / NeurIPS / ACL）审稿人视角，对第二步重构后的故事线进行逐项挑刺、核查数据口径隐患，并指出最可能招致拒稿的 3 个致命攻击点及最小补救实验。

---

### 3.1 逻辑断层与控制变量盲区（Logical Gaps & Missing Controls）

1. **【核心断层】“让 SAE 全程参与反向传播”相比“无 SAE 强基线选边 + 事后用同一套 SAE 做 QK 分解”到底有没有增量机制价值？** `[证据不足/待补实验]`  
   - **质疑逻辑**：在 `Task 4`（`04_edge_loc_test256/summary.md`）中，无 SAE 的 `AttnLRP (No-SAE)` 在注意力边 knockout 指标上全面显著强于 `OP-SAE (Single)`（$K=10$ 时 $|\Delta R_{\text{margin}}|$ 为 `0.6180` vs `0.3990`, $p_{\text{Holm}}=0.0016$）。而在 `Task 5` 的 Stage 2 中，`decompose_qk_score_pairs` 只需要给定一条边 $(l,h,q,k)$，利用**前向清洁激活**和训练好的 SAE 字典就能展开 $C_{ij}$，**在数学上根本不要求 Stage 1 的边是由经过 SAE 的反向传播选出来的！**  
   - **漏洞后果**：审稿人会直接发问：“既然 `AttnLRP (No-SAE)` 选出的边因果效应更强，为什么不直接用 `AttnLRP (No-SAE)` 排边，然后再挂上你的 TopK SAE 做 Stage 2/3 的 QK 特征对分解？如果那样做在 Stage 3 干预中效果一样好甚至更好，那费尽周折设计 12 层 `OP-SAE` 反向传播的意义是什么？”本地目前只对 `OP-SAE` 选出的边跑了 Stage 2/3，**完全缺失 `AttnLRP (No-SAE) → Stage 2/3` 的同字典对照**。

2. **【析因断层】SST-2 `test-1000` 主表中 `OP-SAE (Single)` vs `SAE-Vanilla` 同时改变了两个变量，缺少“原生斜交 SAE + 单流 `half_rule`”的同表对照** `[基于数据的合理推断]` / `[证据不足/待补实验]`  
   - **质疑逻辑**：在 `unified_margin_v1` 主表（表 4）中，`SAE-Vanilla` 是“斜交 $J_A$ + **冻结注意力 $P_l$**”，而 `OP-SAE (Single)` 是“正交 $P_A$ + **解冻注意力 `half_rule`**”。两者差出的 `+0.0102` Comp（$p_{\text{Holm}}=0.0088$）在表面上混杂了“正交投影”与“注意力规则”两项改动。
   - **本地可部分回应但主表缺位**：实际上 `test1000_nae_v1` 中已经跑过“原生斜交 $J_A$ + 单流 `half_rule` + `[MASK]` 基线”的变体 `AttnLRP_feat_mask`（其 `margin` NAE 高达 `71.303`，`dev-128` `Comp = 0.3544`），且主表中“正交 $P_A$ + 冻结注意力”的 `OP-SAE (OV)` 拿到了 `Comp = 0.3680`（高于 `Single` 的 `0.3675`）。这足以推断 `+0.0102` 来自 $P_A$ 而非 `half_rule`；但 **`AttnLRP_feat_mask` 没有被送入 `unified_margin_v1` 的 `test-1000` 官方 Comp/Suff 评估表**，未能构成严格的 $2 \times 2$（`{Vanilla, Orth}` $\times$ `{Frozen-OV, AttnLRP-Single}`）正交主表。

3. **【消融断层】同秩消融还未彻底隔离“子空间方向选择”与“保留的前向激活能量”** `[证据不足/待补实验]`  
   - **质疑逻辑**：在表 3 中，`RandOrth64` 和 `Top64-Neuron` 的输入梯度坍缩为 `0.000`，很大程度上是因为它们与当前隐藏向量 $h_l$ 的能量夹角远大于由 Top-64 最大激活选出的 $D_A$。审稿人可能要求一个更苛刻的对照：**“跨位置打乱活跃集合（Token-Permuted Active Set $P_{A_{\pi(t)}}$）”**——即同样使用真实激活出来的 Top-64 SAE 字典子空间（保持字典原子质量与奇异谱结构完全一致），但把句内其他 token 位置的活跃集合错配给当前位置，检验“位置特异的语义特征激活”本身有多大贡献。

4. **【控制变量瑕疵】Control A 随机边未匹配原始注意力权重 $P_{q,k}$，且 Stage 2 挑特征对用的是未中心化 `raw` $C_{ij}$** `[已验证事实]`  
   - **Control A 基率偏低**：在 `unified_margin.py:920-928` 中，Control A 从同层同头所有非 Top 有效位置对 $(q_r, k_r)$ 中均匀随机抽样。对于长度为 $T$ 的句子，绝大多数随机边的原始注意力概率 $P_{q_r, k_r} \approx 0$；给一个 $P \approx 0$ 的边再减去一个正数（$\Delta s < 0$），Softmax 输出几乎不变（因此 $|\Delta R| = 0.0039$ 极小）。更严格的对照应当匹配相近的原始 $P_{q,k}$ 或固定同一 Query 行 `q_pos`。
   - **Stage 2 排序不一致**：`qk_feature_interactions.py:339,353,378` 中，汇报特征覆盖率（58.7% / 68.6%）使用的是**行中心化** `centered` 分解，但挑选 Top-10 特征对送入 Stage 3 干预时，却是按**未中心化**的 `raw` $C_{ij}$ 排序的，可能混入对所有 Key 贡献常数背景的Query-Key 共模特征对（如 Case 2 中的自交互项 `L4.F4945 × L4.F4945`）。

---

### 3.2 数据一致性与协议卫生检查（Data & Protocol Consistency Check）

逐文件交叉比对后，发现以下 **7 处数据口径不一致或工程卫生隐患**，投稿前必须在正文或代码中对齐清理：

1. **跨数据集主表协议割裂（SST-2 用新版 `Notebook 36`，IMDB 停留在旧版 `Notebook 30–33`）** `[已验证事实]`  
   - SST-2 已全面升级至 `unified_margin_v1`（主方法为单流 `OP-SAE (Single)`、全方法统一 `margin` root 与 `[MASK]` 基线、边定位用 `presoftmax_grad`、Stage 3 用 5 臂干预、效率用 GPU Cholesky）。
   - **IMDB 却完全没有跑 `unified_margin_v1`**：本地 IMDB 主表（`IMDB_Research_Summary.md:45-55`）中没有 `OP-SAE (Single)`，没有 `test-371` 单 token NAE，没有 5 臂 Control A/B 向量干预，没有 GPU Cholesky 计时（仍记录着 `698.4 ms` 的 CPU 慢速），且 IMDB 主表内 **`OP-SAE (OV)` 用的是 `zero` 基线，而 `AttnLRP (No-SAE)` 用的是 `[MASK]` 基线**！如果论文主推 `OP-SAE (Single)`，审稿人翻到 IMDB 实验发现主角消失且基线混用，会立刻质疑跨数据集复验的真实性。

2. **IMDB 官方测试集 `eval_official`（$N=371$）存在 100% 单一金标类别偏倚** `[已验证事实]`  
   - `bert_imdb/data_protocol.json:62-65` 明确记录：由于严格照搬上游 ALTI 官方脚本“取 IMDB `test` 原顺序前 1000 条并跳过长度 $>200$ 样本”，而 HuggingFace `stanfordnlp/imdb` 的 `test` 集前 12,500 条全部是负类影评，导致 **`N=371` 条有效测试样本的真实标签 100% 为 Negative（`"0": 371, "1": 0`；模型预测 346 负、25 正）**！尽管代码已准备好正负均衡的 `eval_balanced`（$N=379$，负类 176、正类 203），但本地并未在 `eval_balanced` 上运行 E3–E5。若不在文中主动说明并在 `eval_balanced` 上补跑核验，一旦被审稿人发现“情感分类测试集只有负面影评”，后果极为严重。

3. **两套完全不同的 SST-2 `dev-128` 样本集混用同名标签** `[已验证事实]`  
   - 主线实验（`deletion_split_v1`、`orth_sae_v1`、`unified_margin_v1` Task 3、`bilinear_shapley_orth_v1`）的 `dev-128` 来自 **GLUE `validation`** 的 `token_dev`（样本 ID 如 `sst2:token_dev:329`，在这批样本上 `OP-SAE (Single)` Comp 为 `0.3568`、`AttnLRP No-SAE` 为 `0.3657`）。
   - `Notebook 38`（`decompx_feasibility`）的 `dev-128` 来自 **GLUE `train`** 的内部 `validation` 角色（样本 ID 如 `sst2:official_train:44473`，在这批样本上 `OP-SAE (Single)` Comp 为 `0.3277`、`AttnLRP No-SAE` 为 `0.3318`，见 `decompx_baseline_v1/.../summary.json:846,942`）。两套 `dev-128` 绝不可在同一张表或跨表文字中直接做数值横向比较。

4. **SST-2 `test-1000` 被超过 30 个历史方法变体反复评估，且预设 `blind 1000-1820` 从未启用** `[已验证事实]`  
   - 从早期 ReLU SAE、M1–M9、IFP-16、朴素 QK 18 变体、`test1000_orth_v1`、`test1000_nae_v1` 到 `unified_margin_v1`，所有迭代均在同一批 GLUE `test` 前 1000 条上出表；而专门为防止“测试集选方法”编写的 `configs/idea4_blind_sst2_test1000_1820.yaml`（剩余 821 条）一直处于 `NOT run` 状态。此外，SAE 训练脚本（`train_topk_sae.py:62-64`）虽然是无监督激活重构，但只对 GLUE `validation` 做了文本去重，未显式检查与 GLUE `test` 的短语/句子重叠（`audit/WORK_AUDIT_REPORT.md:80-84`）。

5. **SST-2 第 6 层 TopK SAE 未过预设质量门，以及双 Root 对照在 L11 的算子不对称** `[已验证事实]`  
   - `quality_gate.json` 中 L6 因 `cls_ve = 0.7952 < 0.80` 标记为 `passed: false`，必须在附录如实披露所有层 VE/CLS-VE，不可声称“全部 12 层均通过 `0.80` 门槛”。
   - 在 `unified_margin.py:195-205` 中，`root='margin'` 经过全部 **12 层**（L0–L11）`orth_splice`，而 `root='concept'` 在 `l == 11` 时提前 `break` 跳过 L11 `orth_splice`，直接用原生编码器权重 $W_{\text{enc}}$ 读取预激活（仅经过 **11 层** $P_A$）。描述双 Root 对照时必须准确说明这一实现细节。

6. **统计判决标签（`worse`）的双重标准与均值比值口径** `[已验证事实]`  
   - 项目脚本的自动判决逻辑规定：声称 `win` 必须通过 Holm 多重校正（$p_{\text{Holm}} < 0.05$），但只要反向单侧**未校正** $p < 0.05$（哪怕双侧 95% CI 跨零且 $p_{\text{Holm}} = 1.0000$，例如 IMDB E3 中 `OP-SAE (OV)` vs `SAE-Vanilla` 的 $\Delta\text{Suff} = +0.0029\ [-0.0004, +0.0063]$，或 Shapley H5 的 $\Delta\text{Comp} = -0.0168\ [-0.0336, +0.0004]$）就会自动打上 `worse` 标签。论文正文应统一报告点估计、95% 配对 Bootstrap CI 与双侧校正 $p$ 值，避免读者困惑。
   - 谱放大倍数 `9.75×`（SST-2）与 `51.60×`（IMDB）是**逐样本比值的均值** $\mathbb{E}[\sigma_{\max}(M6) / \sigma_{\max}(\text{Frozen})]$，若读者直接用表中两组均值相除会得到 `1286.09 / 142.56 = 9.02×` 与 `10355.39 / 221.99 = 46.65×`，表注需明确写明“mean of per-sample ratios”。

7. **IMDB 自动生成报告中的 `SST-2` 硬编码标题与长文本单 Token $\rho$ 稀释现象** `[已验证事实]`  
   - 本地 `results/bert_topk/bert_imdb/...` 下多个 `summary.md`（如 `composite_spectrum_v1/evaluate/summary.md:3`）仍硬编码写着 `SST-2 dev-128`，开源代码前需清理脚本字符串。
   - IMDB `dev-128` 上所有方法的单 token 删词 Spearman $\rho$ 仅为 `0.125–0.162`（SST-2 为 `0.433–0.525`）。这与 IMDB 平均长度 `145.8` 词（单字删词绝大多数 $E_{\text{del}} \approx 0$）且位置偏移项 `position` 高达 `31.1%` 吻合，需在正文主动解释，防止审稿人误判为方法在长文本上失效。

---

### 3.3 最可能被拒稿的 3 个致命问题及最小补救实验方案

#### 拒稿风险 1：“无 SAE 强基线性能更好，且你的内部 QK 解释器似乎可以事后（Post-hoc）直接挂在无 SAE 选边结果上——为什么要让 SAE 参与反向传播？”
- **审稿人攻击点**：在外部 token 归因（`0.3730` vs `0.3675`）和内部注意力边 knockout（$K=10$: `0.6180` vs `0.3990`）上，完全不用 SAE 的 `AttnLRP (No-SAE)` 都显著优于 `OP-SAE (Single)`。如果把 `AttnLRP (No-SAE)` 排出的 Top-$K$ 边直接喂给同一套 TopK SAE 字典和 Stage 2/3 QK 分解器，也能得到同样好甚至更强的特征向量干预效果，那么 `OP-SAE` 就退化为“仅仅修补了人为强加的深层 SAE 反向瓶颈，但对最终机制发现没有超越事后分解的独立收益”。
- **基于现有本地数据能否回应？** **不能完全回应** `[证据不足/待补实验]`。现有本地数据只能证明“如果你需要一条全程经过每层稀疏特征的端到端归因链（例如为了构建多层稀疏特征图或约束归因路径），原生 SAE 会崩溃而 `OP-SAE` 能修复它”；但**无法回答**“在注意力边 QK 特征对发现任务上，联合传播选边是否优于 `AttnLRP (No-SAE)` 选边 + 事后 SAE 分解”。
- **必须补的最小实验（零重训，单卡约 20 分钟）**：
  - **实验设计**：固定 SST-2 `test-256`、`margin` root、`presoftmax_grad`、`l >= 1`、同一套 `topk_k64_x16` SAE 字典和完全相同的 Stage 2/3 代码（`evaluate_qk_five_arms_row`），仅将 Stage 1 的排边方法从 `OP_SAE_Single` 分别替换为 `AttnLRP_NoSAE`、`BERT_Frozen`、`OP_SAE_OV` 和 `SAE_Vanilla`。
  - **观测指标与叙事分支**：对比相同预算（$K \in \{1,5,10\}$ 边，每边 Top-10 特征对）下的 (1) Stage 2 纯特征交互 $C_{ij}$ 覆盖率与 Top-10 集中度（Gini / Top-10 share）；(2) Stage 3 Control B 特征向量消融 $|\Delta R_{\text{margin}}|$ 及相对于同范数随机方向的净增益（`Arm 5a - Arm 5b`）。
    - 若 `OP-SAE (Single)` 选出的边特征覆盖率更高或单位范数特征消融特异性更强，则直接钉死“联合稀疏传播能筛出更对齐 SAE 特征字典的纯净路由电路”；
    - 若 `AttnLRP (No-SAE)` 选边 + 事后分解更强，则诚实调整论文主次——将论文核心贡献严格锁定在**“深层跨层稀疏特征传播（含反向归因与前向 DecompX）的斜交谱放大机理与正交修复”**，并将 QK 干预定位为修复后稀疏归因链具备内部可解释性的下游验证，彻底避开过度宣称。

---

#### 拒稿风险 2：“第二个数据集（IMDB）既没有跑你的核心主方法 `OP-SAE (Single)`，测试集又 100% 只有负面影评标签，跨数据集泛化证据不成立！”
- **审稿人攻击点**：(1) 论文正文把 `OP-SAE (Single)` 作为核心主方法，但 IMDB 主表里只有旧版 `OP-SAE (OV)`（`zero` 基线）和带稠密旁路的 `OP-SAE (Dual)`（`[MASK]` 基线），核心方法缺席；(2) IMDB `eval_official`（371 条）因未打乱前 1000 条测试集，金标 100% 为 Negative（label 0），审稿人会质疑结论在 Positive 样本上是否成立。
- **基于现有本地数据能否回应？** **不能回应** `[证据不足/待补实验]`。虽然本地已有 IMDB `eval_rows_balanced.json`（379 条，正负均衡 203:176）和写好的 `unified_margin.py` 引擎，但尚未在 IMDB 上执行。
- **必须补的最小实验（零重训，单卡约 30–40 分钟）**：
  - **实验设计**：直接复用 `unified_margin.py` 脚本，在 IMDB 的 **`eval_official`（371 条）与 `eval_balanced`（379 条）**上运行与 SST-2 100% 同口径的统一协议（`root = margin`，`[MASK]` 基线，GPU Cholesky），输出包含 `BERT-Frozen`、`AttnLRP (No-SAE)`、`SAE-Vanilla`、`OP-SAE (OV)`、**`OP-SAE (Single)`**、`OP-SAE (Dual)`（外加补齐 `AttnLRP_feat_mask` 构成完美 $2\times 2$ 析因）的 Comp/Suff 主表、GPU 耗时，以及 IMDB `test-256` 上的 5 臂 QK 向量干预表。

---

#### 拒稿风险 3：“SST-2 `test-1000` 被几十次迭代反复刷过，存在测试集过拟合嫌疑；且 Stage 3 干预既有高基率空白（随机边 $P \approx 0$），又混杂了 Q/K 主效应与特征对交互效应。”
- **审稿人攻击点**：(1) 仓库历经 20 余个 Notebook 在同一批 `test-1000` 上调优架构（从 M6 → IFP → 朴素 QK → Dual → Single），审稿人会质疑 `+0.0102` 的 Comp 提升是否受多重探索偏差影响；(2) Stage 3 的 Control A 抽到了 $P \approx 0$ 的死边，而 Control B 同时消融 Q 和 K 特征并集，不能证明“特征对 $(i,j)$ 的双线性交互”本身是因果必需的。
- **基于现有本地数据能否回应？** **仅能部分回应** `[基于数据的合理推断]` / `[证据不足/待补实验]`。`OP-SAE (Single)` 没有任何在 `test-1000` 上拟合的连续超参数（唯一数值稳定项 $\lambda=10^{-6}$ 已证实跨 4 个量级不敏感），但缺乏未触碰盲评集的最终确认。
- **必须补的最小实验（零重训，单卡约 25 分钟）**：
  1. **开启单次盲评集确认**：在从未运行过的 **SST-2 `test 1000–1820`（821 条）**上冻结超参运行一次 `unified_margin_v1` Task 2 主表（6 个核心方法），彻底粉碎“测试集过拟合”质疑。
  2. **升级 Stage 3 精细因果对照**：在 `evaluate_qk_five_arms_row` 中增加两个轻量级诊断项：(a) **同 Query 行（或 $P_{q,k}$ 分桶匹配）的非 Top 边**作为更强的 Control A'；(b) 对 Control B 跑四次前向（`clean`、仅消融 Q 特征 $\Delta_Q$、仅消融 K 特征 $\Delta_K$、同时消融 Q 与 K $\Delta_{QK}$），直接汇报纯二阶协同交互效应 $\Delta_{\text{inter}} = \Delta_{QK} - \Delta_Q - \Delta_K$；同时使用已训好的 `topk_k32_x16` 在 `dev-32/128` 上补一组 $k=32$ vs $k=64$ 稀疏度敏感性曲线。

---

## 附录：本地关键证据文件路径速查索引

- **统一协议主表、效率、同秩消融、$\tau$ 扫描、边定位 A/B、5 臂 QK 干预（最新定稿，SST-2）**：
  - 总报告：`SFC-ALTI/results/unified_margin_v1/SUMMARY_MASTER.md`
  - 分项报告与 JSON：`SFC-ALTI/results/unified_margin_v1/{01_efficiency, 02_test1000_main, 03_dev128_ablation_and_depth, 04_edge_loc_test256, 05_qk_intervention_test256}/summary.{md,json}`
  - 实现源码：`SFC-ALTI/sfc_alti/unified_margin.py`、`SFC-ALTI/sfc_alti/orth_sae_attribution.py`、`SFC-ALTI/sfc_alti/qk_feature_interactions.py`
- **SST-2 早期几何诊断、删词四项分解与单 Token NAE**：
  - 12 层单层奇异谱：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/orth_sae_v1/evaluate/summary.md`
  - 25 步幂迭代复合谱与逐层余弦：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/composite_spectrum_v1/evaluate/summary.md`
  - 物理删词四项精确分解：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/deletion_split_v1/split/summary.md`
  - QK 失真与门控恢复诊断：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/qk_diag_v1/report/qk_diagnostic_report.md`
  - 全量 `test-1000` 11 方法单 Token NAE：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/test1000_nae_v1/evaluate/summary.md`
  - 双流梯度占比诊断：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/ov_qk_balance_v1/evaluate/summary.md`
  - 双线性 Shapley 对照：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/bilinear_shapley_orth_v1/evaluate/summary.md`
- **SAE 质量与早期概念/图电路报告**：
  - 逐层质量门：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/concept_pipeline/v1/quality/quality_gate.json`
  - 12 层有损拼接预测一致率：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/sae_stack_quality/stack_topk_k64_x16/summary.md`
  - 概念 IG 对照：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/concept_pipeline/v1/comparison.md`
  - 跨层图电路 F/C 评测：`SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/circuit_graphs/v1/report/summary.md`
- **IMDB 跨长度复验（E0–E7）与数据协议**：
  - 数据过滤与标签分布记录：`SFC-ALTI/results/bert_topk/bert_imdb/data_protocol.json`、`model_check.json`
  - IMDB 全量汇总与各分项：`SFC-ALTI/notebooks/bert_imdb_circuit/IMDB_Research_Summary.md`、`SFC-ALTI/results/bert_topk/bert_imdb/topk_k64_x16/token_sources/*/evaluate/summary.md`
- **DecompX 前向分解可行性与跨范式谱诊断（Notebook 38）**：
  - 说明与结果：`SFC-ALTI/docs/DECOMPX_FEASIBILITY_README.md`、`SFC-ALTI/results/decompx_feasibility/research/{decompx_baseline_v1, decompx_sae_projection_v1, decompx_lowrank_efficiency_v1, decompx_orth_diagnosis_v1}/dev/topk_k64_x16/efbdef46cb3c49f5ad9d796583f1fb00/`
