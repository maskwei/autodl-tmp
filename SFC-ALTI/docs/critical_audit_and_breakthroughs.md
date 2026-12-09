# SFC-ALTI / OP-SAE 第一性原理红队反向审计与突破路线图

> **审计对象**：`f:/Code/autodl-tmp/SFC-ALTI`（核心归因/干预源码、实验脚本、SST-2 与 IMDB 落盘结果、`docs/` 汇总报告）  
> **审计视角**：First-Principles Red-Team Researcher（不盲从既有“设计理由”与既定叙事，逐行核对代码与落盘数据）  
> **审计日期**：2026-12-07

---

## 执行总览：按投入产出比（ROI）排序的 10 项核心发现

| 优先级 | 编号 | 维度 | 核心问题 / 突破机会 | 预期质变 | MVP 耗时（零重训） |
|---|---|---|---|---|---|
| **P0** | **F1** | 隐藏妥协 / 两张皮 | `OP-SAE (OV+QK)` 的 QK 旁路 100% 绕开全部 12 层 SAE 且贡献 65.9% 梯度；真正单流纯稀疏的 `AttnLRP_orth` 拿了 `test-1000` 最低 NAE 却被踢出主表与边定位 | 彻底消除“伪 12 层 SAE”软肋，统一分支 A/B | ≤ 30 min |
| **P0** | **F2** | 数学与实现偏差 | Stage 1 边打分 $L = P \odot \nabla_P R$ 漏掉 Softmax 雅可比行期望项 $-P \mathbb{E}_P[\nabla_P R]$，与 Stage 2/3 的 pre-softmax 干预口径割裂 | 数学严丝合缝，直接提升 Edge Knockout 破坏力 | ≤ 15 min |
| **P0** | **F3** | 异常机制与深层规律 | `[SEP]` sink 暴跌 >10× 实为 L0 梯度被 11 层 $P_A$ 衰减 18.6×–20.3× 的深度屏蔽伪影；L7 为全栈最差 SAE 瓶颈层 | 避免致命过度宣称 + 提出“能量守恒 $P_A$”补齐边定位短板 | ≤ 30 min |
| **P0** | **F4** | 评测漏洞 / 循环论证 | `qk_shuffled_v1` 三臂作用在同一边上仅注入不同标量 $\Delta s$（`-4.7` vs `-1.5` vs `-0.016`），且重合率高达 34%–48%，存在单调映射循环性 | 升级为“同幅值跨边对照 + 真实特征向量级 QK 消融” | ≤ 30 min |
| **P1** | **F5** | 评测口径不公平 | `test1000_orth_v1` / `test_orth_v1` 主表与 H2 拿 `zero` 基线的 `OP-SAE (OV)` 去打 `[MASK]` 基线的 `AttnLRP (No-SAE)` | 剥离基线混杂，建立 100% 公平的同基线主表 | ≤ 20 min |
| **P1** | **F6** | 隐藏妥协 / 口径不一致 | `concept` root 跳过 L11 `orth_splice` 仍用斜交 $W_{\text{enc}}$，而 `margin` root 却执行 L11 `orth_splice` | 统一双 Root 算子口径，排查 L11 斜交偏置 | ≤ 15 min |
| **P1** | **F7** | 工程实现漏洞 | `orth_splice` 每次做 CPU float64 稠密 `K_mat` 求解致延迟暴涨 **18×**（`698 ms` vs `39 ms`），而同文件 `orth_project_implicit` 从未被调用 | GPU Cholesky 自定义 `autograd.Function` 将开销压至 `< 1.6×` | ≤ 30 min |
| **P1** | **F8** | 半成品金矿（三座） | (A) 已训好 12 层 `topk_k32_x16` 闲置；(B) 1,678 行 `adaptive_circuit.py` 搁置；(C) Stage 2 未用行中心化逐对矩阵 $\tilde{C}_{ij}$ | 零重训补齐稀疏度缩放律、多层电路图与更纯特征对 | 20–60 min |
| **P2** | **F9** | 评测细节与报告卫生 | IMDB 5 个脚本硬编码输出 `SST-2` 标题；IMDB $\rho = 0.162$ 暴跌未解释；缺失 IMDB `test-371` 同源 NAE | 堵死复现/开源审核漏洞，解释长文本噪声稀释规律 | ≤ 20 min |
| **P2** | **F10** | 指标陷阱 | 孤立报告 `NAE` 导致全零/梯度消失基线拿 `0.997–1.000` 优于 `OP-SAE (OV+QK)` 的 `1.226` | 升级为 `(NAE, Mag Ratio, Cosine)` 三元组彻底防误读 | ≤ 10 min |

---

## P0 级发现（直接决定论文立意上限与审稿生死）

### [P0-1] `OP-SAE (OV+QK)` 的双流 QK 旁路完全绕开 SAE 且占 65.9% 梯度；真正单流纯稀疏的 `AttnLRP_orth` 反而被踢出主表

1. **问题/机会定位**
   - 源码：`sfc_alti/orth_sae_attribution.py:210-250`（`asym_orth_stream_chain_root`）、`sfc_alti/ov_qk_balance.py:53-132`（`dual_stream_chain_root`）、`scripts/run_test1000_orth.py:45-50`。
   - 数据铁证：
     - 在 `ov_qk_balance_v1/evaluate/summary.md:11,30` 中，`OP-SAE (OV+QK)` 的内容梯度范数为 $\|\nabla_{\text{ov}}\|_2 = 0.023$ vs $\|\nabla_{\text{qk}}\|_2 = 0.042$，**`Grad OV Share = 34.07%`**——也就是说，**65.93% 的输入梯度来自完全不经过任何 SAE 的稠密旁路 `x_route`**！且其 `s_qk` 与无 SAE 的 `AttnLRP (No-SAE)` 的 `s_qk_ref` 余弦高达 **`0.9512`**（Spearman `0.9000`）。
     - 在 `test1000_nae_v1`（见 `docs/OP_SAE_Research_Summary_and_Paper_Blueprint.md:182-183`）中，**真正单流纯稀疏**（OV 与 QK 均受 12 层 $P_A$ 约束、零稠密旁路）的 `AttnLRP_orth_mask` 拿到了全场最低 `test-1000` **`NAE = 1.222`**（优于双流 `OP-SAE (OV+QK)` 的 `1.226` 与无 SAE 的 `1.388`）；在 `orth_sae_v1/evaluate/summary.md:91,95` 上，`AttnLRP_orth_mask` 的 `Comp = 0.3577` 与双流 `0.3581` 仅差 `0.0004`。
     - 在 IMDB `test_orth_v1/evaluate/summary.md:28-29` 上，双流妥协版 `OP-SAE (OV+QK)`（`Comp 0.4466 / Suff 0.0211`）**全面输给纯 OV 单流底座 `OP-SAE (OV)`（`0.4565 / 0.0206`）**，且 Suff 显著差于原生 `M6`（`+0.0033 [+0.0002, +0.0065]`）。
     - 然而，`AttnLRP_orth_mask` 竟然被彻底踢出了 SST-2 `test1000_orth_v1`、IMDB `test_orth_v1` 以及 `edge_loc_bench_v1`！

2. **为什么不合理 / 审稿人会怎么打**
   - 审稿人翻开 `asym_orth_stream_chain_root` 只要 10 秒就会一针见血：“你把 `OP-SAE (OV+QK)` 放在主表的 *12-Layer SAE Circuits* 分组里，宣称它是 12 层 SAE 最高忠实度方法；但你的 `x_route` 流从 L0 到 L11 压根没碰过 SAE，还贡献了 66% 的梯度（和黑盒 AttnLRP 余弦 0.95）！这不是 12 层 SAE 电路，这是拿黑盒 AttnLRP 给衰减掉的 SAE-OV 分数‘续命’。”
   - 更尴尬的是，论文为了圆这个双流妥协，不得不强行画出“分支 A（Token 归因）与分支 B（内部 QK 电路）各走各路”的割裂架构，反而失去了统一的数学美感。

3. **潜在突破点**
   - 直接验证并扶正**单流纯稀疏统一版 `AttnLRP_orth`**（结合 P0-3 的能量守恒 $P_A$）：如果单流 `AttnLRP_orth` 在 SST-2 `test-1000` 和 IMDB `test-371` 上的 Comp/Suff 接近或追平双流版、且在 `edge_loc_bench_v1` 上通过 `P.retain_grad()` 进一步提升边定位，那么**分支 A 与分支 B 就能在一次前/反向传播里 100% 统一**，彻底摘掉“稠密旁路作弊”的帽子。

4. **最小验证实验（MVP，≤ 30 min，零重训）**
   - 在 `scripts/run_test1000_orth.py` 中新增 `AttnLRP_orth_mask__concept`（`test1000_nae_v1` 已算好 SST-2 分数，直接送入官方 ALTI 评估器即可；IMDB 仅 371 条，约 5 分钟）；
   - 在 `sfc_alti/edge_localization_and_dyn_ablation.py` 中仿照 `_attnlrp_full_edge_grads` 新增 `_attnlrp_orth_edge_grads`（加入 `orth_splice`），在 SST-2 `test-256` 上直接对比 `OP_SAE_OV` vs `AttnLRP_orth` vs `AttnLRP_NoSAE`。

---

### [P0-2] Stage 1 边打分公式 $L = P \odot \nabla_P R$ 丢掉了 Softmax 雅可比行中心化项，与 Stage 2/3 存在数学割裂

1. **问题/机会定位**
   - 源码：`sfc_alti/qk_feature_interactions.py:80`（`loadings = g * P`）、`sfc_alti/edge_localization_and_dyn_ablation.py:113,142`（全部 4 个梯度法均用 `g * P`）。
   - 对比：`sfc_alti/qk_feature_interactions.py:267,316`（Stage 2 明确强调 Softmax 平移不变性与行中心化 pre-softmax 打分 $\tilde{s}_h(q,k)$），以及 `409-410`（Stage 3）和 `edge_localization_and_dyn_ablation.py:244`（Edge Knockout）——**所有因果干预全部施加在 pre-softmax 打分 $s_{l,h,q,k}$ 上**！

2. **为什么不合理 / 审稿人会怎么打**
   - 由 Softmax 精确导数公式，目标 $R$ 对 pre-softmax 注意力打分 $s_{l,h,q,k}$ 的真实一阶梯度是：
     $$\frac{\partial R}{\partial s_{l,h,q,k}} = P_{l,h,q,k} \left( \frac{\partial R}{\partial P_{l,h,q,k}} - \sum_{k'} P_{l,h,q,k'} \frac{\partial R}{\partial P_{l,h,q,k'}} \right)$$
   - 当前代码用 $L = P \odot \nabla_P R$，**丢掉了减去行期望 $-\,P_{q,k}\,\mathbb{E}_{P_q}[\nabla_P R]$ 这一项**。
   - 这导致两个直接缺陷：
     1. **破坏 Softmax 平移不变性**：给某 query 行的 $\nabla_P R$ 加上任意常数 $c_q$ 不改变任何真实 Softmax 敏感度，却会按 $c_q P_{q,k}$ 剧烈放大高注意力权重边（如 `[SEP]` attention sink）；
     2. **符号反转错误**：若某条边 $P_{q,k}$ 很大且 $\nabla_P R_{q,k} > 0$，但**低于同一 query 行的加权均值 $\mathbb{E}_{P_q}[\nabla_P R]$**，那么在 pre-softmax 敲掉它（置 $-\infty$）把概率分给同行其他 key，反而会**增大** $R$（反向因果效应）！这就是为什么 `edge_loc_bench_v1` 中 $|\Delta R_{\text{concept}}|$ 始终明显大于 $|\text{mean}(\Delta R_{\text{concept}})|$（例如 SST-2 `K=1`：`OP_SAE_OV` 的 $\Delta R_{\text{concept}} = -0.0599$，但 $|\Delta R_{\text{concept}}| = 0.0866$，说明相当一部分 Top-1 边敲掉后符号是反的！）。

3. **潜在突破点**
   - 仅改 1 行代码，将边打分从“未中心化 OV 权重” $P \odot \nabla_P R$ 升级为**精确 Softmax 评分梯度** $L^{\text{QK}}_{l,h,q,k} = \frac{\partial R}{\partial s_{l,h,q,k}} = P \odot (\nabla_P R - \mathbb{E}_P[\nabla_P R])$：
     - Stage 1（定位对 $s_{q,k}$ 最敏感的边）→ Stage 2（展开 $\tilde{s}_{q,k}$）→ Stage 3（干预 $s_{q,k}$）三阶段在数学上完全统一；
     - 自动消除由高 $P_{q,k}$ 常数偏置引入的 `[SEP]` sink 假阳性，并显著提高 Edge Knockout 的符号一致性与有向破坏力 $\Delta R_{\text{concept}}$！

4. **最小验证实验（MVP，≤ 15 min，零重训）**
   - 在 `edge_localization_and_dyn_ablation.py:113,142` 增加 `score_mode='softmax_grad'` 选项（`p * (g - (p * g).sum(-1, keepdim=True))`），在 SST-2 `test-256` 上跑一遍 `edge_loc_bench_v1` 对比 `P * dR/dP` vs `dR/dS` 在 $K \in \{1,5,10,20\}$ 下的 $\Delta R_{\text{concept}}$、反向符号比例（$\Delta R > 0$ 的占比）与 `[SEP]` 比例。

---

### [P0-3] “7.2×–20.3× 深度梯度衰减”与“`[SEP]` Sink 暴跌 10 倍”的真实机制：被掩盖的 L0 屏蔽伪影与“能量守恒 $P_A$”突破口

1. **问题/机会定位**
   - 逐层梯度数据：
     - SST-2 `composite_spectrum_v1/evaluate/summary.md:20-34`：`M6_orth` 相对 `Real_Frozen` (`BERT_Frozen`) 从 L11 到 L0 持续衰减，`L8→L7` 单层骤降 **2.04×**（`CLS: 0.143 → 0.070`），到 **L0 `CLS` 衰减高达 18.6×**（`0.746` vs `0.040`），`L0 content` 衰减 **7.6×**（`0.503` vs `0.066`），`x0 content` 衰减 **7.2×**（`1.097` vs `0.152`）。
     - IMDB `composite_spectrum_v1/evaluate/summary.md:20-34`：完全相同的规律！`L8→L7` 骤降 **2.13×**（`0.068 → 0.032`），**L0 `CLS` 衰减高达 20.3×**（`0.468` vs `0.023`），`x0 content` 衰减 **7.8×**（`0.204` vs `0.026`）。
   - SAE 逐层重构质量：`results/bert_topk/bert_sst2/topk_k64_x16/sae_stack_quality/stack_topk_k64_x16/summary.md:15-17` 显示 **L7 正是全栈 12 层重构最差的 SAE**（`KL=0.0236, ΔCE=0.0442, CE recovered=0.933`），次差为 L6（`KL=0.0197`），而 L9–L11 高达 `0.995–1.000`——直接对应了 `L8→L7→L6` 的梯度断崖！
   - 边定位真相：`edge_loc_bench_v1/evaluate/summary.md`（SST-2 & IMDB）：
     - 在全 12 层（`l=0..11`）中，`BERT_Frozen` 的 `K=1` `k [SEP]` 为 **22.7%**（SST-2）/ **14.8%**（IMDB），而 `OP_SAE_OV` 为 `1.6%` / `0.0%`。
     - **但一旦切到 `l=1..11`（Section 2）**：`BERT_Frozen` 的 `K=1` `k [SEP]` 瞬间归零至 **`0.0%`**（SST-2 与 IMDB 均是 `0.0%`！`K=5` 也仅 `0.4%` / `0.0%`），**证明 `BERT_Frozen` 的全部 `[SEP]` sink 污染 100% 发生在 L0 一层**！而且在 SST-2 `l=1..11` 上，`BERT_Frozen` 在 **全部 $K=1, 5, 10, 20$ 上均以 $p_{\text{Holm}} \le 0.0130$ 显著击败 `OP_SAE_OV`**！

2. **为什么不合理 / 审稿人会怎么打**
   - 论文目前把“`OP-SAE` 将 `BERT_Frozen` 高达 22.7% 的 `[SEP]` sink 压到 1.6%”当成核心优势大书特书。但只要审稿人看一眼 `l=1..11` 表格或问“各方法 Top-K 边的层级分布是什么”，就会立刻拆穿：
     - `OP-SAE (OV)` 避开 L0 `[SEP]` 并不是因为 $P_A$ 具备某种“语义去 sink 魔法”，而是因为 **11 层 rank-64 投影把 L0 梯度衰减了 ~20 倍**，在跨层混合 Top-K 排序时直接把 L0 全部边缘化了！
     - 同理，这也解释了为什么 `AttnLRP_NoSAE` 的 `k [SEP]` 甚至比 `OP_SAE_OV` 更低（`0.8%` vs `1.6%`）：因为 `half_rule(P @ v)` 每层乘 `0.5`，同样抑制了 L0 相对高层的权重。
   - 同时，这种 18.6×–20.3× 的深度衰减也直接损害了 `OP-SAE (OV)` 对中底层真实因果边的召回，导致它在 $K=10, 20$ 上显著落后无 SAE 方法 13%–15%（SST-2 `0.7675` vs `0.9202 / 0.8941`，IMDB `0.5994` vs `0.7065 / 0.7342`）。

3. **潜在突破点**
   - **揭示“深度衰减定律”并提出“逐层能量守恒正交投影（Norm-Preserving $P_A$）”**：
     - 之前 `ov_qk_balance_v1` 尝试全层统一乘常数 $\alpha \in [1.08, 1.20]$ 之所以把 NAE 吹爆到 `6.99`，是因为衰减高度非均匀（L5–L7 瓶颈层猛掉、L9–L11 几乎不掉）。
     - 若在反向传播中改用**受限逐层能量守恒投影**：
       $$\tilde{g}_{l,p} = \min\!\left(\tau,\; \frac{\|g_{l,p}\|_2}{\|P_{A}^{(l,p)} g_{l,p}\|_2 + \epsilon}\right) P_{A}^{(l,p)} g_{l,p}$$
       （或在全局跨层边排序前做逐层梯度尺度校准），则每层梯度 **100% 严格留在激活 SAE 子空间 $\text{col}(D_A)$ 内**、绝无非正交斜交漂移，又能精准补偿 L5–L7 的投影能量损失，消除 7.2×–20.3× 的指数衰减！

4. **最小验证实验（MVP，≤ 30 min，零重训）**
   - 诊断（5 min）：直接从已落盘的 `edge_loc_bench_v1/evaluate/rows/*/record.json` 统计 5 个方法 Top-20 边的层级分布（L0..L11 占比），坐实 L0 屏蔽假说；
   - 验证（25 min）：在 `composite_spectrum_v1`（`dev-32`）和 `edge_loc_bench_v1`（`test-256`）上测试截断能量守恒 $P_A$（$\tau \in \{1.5, 2.0, 3.0\}$）对逐层余弦、输入 `NAE`、以及 $K=10, 20$ 边定位 $|\Delta R_{\text{concept}}|$ 的提升。

---

### [P0-4] `qk_shuffled_v1` 的“标量 $\Delta s$ 循环论证”隐患与 34%–48% 高重合率漏洞

1. **问题/机会定位**
   - 源码：`sfc_alti/qk_feature_interactions.py:503, 629-656, 704-746`（`_sample_shuffled_pair_sum`, `intervene_qk_shuffled_pairs`）。
   - 数据：`qk_shuffled_v1/evaluate/summary.md`：
     - SST-2 `K=10`：`Top-k Original` `mean Δs = -4.699` vs `Shuffled = -1.468`（小 3.2×）vs `Random = -0.016`（小 **294×**！）；重合率 `34.2%–38.0%`。
     - IMDB `K=10`：`Top-k Original` `mean Δs = -6.065` vs `Shuffled = -3.051`（小 2.0×）vs `Random = -0.015`（小 **404×**！）；重合率高达 **`43.9%–48.2%`**！

2. **为什么不合理 / 审稿人会怎么打**
   - **本质循环性**：在 Stage 3（`run_with_score_deltas`）中，三个干预臂作用在**完全相同的边 $(l, h, q, k)$** 上，喂给真实 BERT 的**唯一变量就是标量 $\Delta s$**！BERT 根本不知道 `-4.70` 是来自 Original 特征对还是天上掉下来的。由于真实模型对单一标量 $\Delta s$ 的响应近似单调，把 `-4.70`、`-1.47` 和 `-0.016` 塞进同一条边，必然得到 $|\Delta R(\text{Orig})| > |\Delta R(\text{Shuf})| > |\Delta R(\text{Rand})|$！
   - 甚至算一下**单位扰动效率** $|\Delta R_{\text{concept}}| / |\Delta s|$：SST-2 `K=10` 上 `Original` 是 `0.2488 / 4.699 = 0.053`，而 `Shuffled` 反而是 `0.1146 / 1.468 = 0.078`！
   - 尽管 `docs/OP_SAE_Research_Summary_and_Paper_Blueprint.md:454` 试图辩护说“单边标量不能对齐 $|\Delta s|$”，但审稿人会直接反击：“既然单边标量不能对齐 $|\Delta s|$，那就说明你在 Stage 3 上拿不同 $|\Delta s|$ 跑出的 $p=0.0006$ **并不是独立的因果特异性检验**——它仅仅是 Stage 2 矩阵 $C_{ij}$ 在特定配对上更集中（`-4.70 > -1.47 > -0.016`）的平凡单调推论！”

3. **潜在突破点**
   - 保留 `Shuffled` 作为 Stage 2 的**双线性交互结构集中度检验**（证明 `sum(Orig C_ij) >> sum(Shuf C_ij)`），同时在 Stage 3 补上两个**真正无循环的因果对照**：
     1. **同幅值跨边对照（Magnitude-Matched Edge Control）**：把完全相同的标量 $\Delta s$ 注入到**同层随机边**或 **`Raw-Attn` Top-K 边**，证明只有在 `OP-SAE` 定位的因果边上注入该 $\Delta s$ 才会引发显著 $|\Delta R|$；
     2. **真实特征向量级 QK-only 消融**：在层 $l-1$ 仅对送入层 $l$ 的 `Q` 或 `K` 输入（保持 `V` 和残差绝对不动！）减去 Top-p 特征的线性映射 $\mathcal{M}_{l-1,p}(a_i d_i)$，对比减去**同 $L_2$ 范数的非 Top-p 活跃特征**——这才是真正检验特征级而非标量级因果性的铁证！

4. **最小验证实验（MVP，≤ 30 min，零重训）**
   - 写一个独立脚本复用 `qk_shuffled_v1` 的 SST-2 `test-256` 样本，在 $K \in \{1, 5, 10\}$ 上运行：(a) 同 $\Delta s$ 注入同层随机边对照；(b) 仅修改层 $l$ 的 `q`/`k` 激活（减去 Top-p 活跃特征 $\tilde{v}_{q,i}, \tilde{v}_{k,j}$ vs 减去同范数随机活跃特征），实测 $|\Delta P|$ 与 $|\Delta R_{\text{concept}}|$。

---

## P1 级发现（高价值的方法论、工程实现与半成品金矿）

### [P1-1] 主表与预注册假设 `H2` 混用 `zero` 基线与 `[MASK]` 基线，存在不公平对比

1. **问题/机会定位**
   - 源码：`scripts/run_test1000_orth.py:59, 95, 103, 111`。
   - 具体现象：`H2` 直接比较 `M6_orth_zero__concept`（`zero` 基线：$x_0 \odot \nabla_{x_0} R$）与 `AttnLRP_full_mask__concept`（`[MASK]` 基线：$(x_0 - x_{\text{mask}}) \odot \nabla_{x_0} R$）。主表 2.4a 与 2.8d 中，`M5`、`M6`、`OP-SAE (OV)` 全用 `zero` 基线，而 `AttnLRP (No-SAE)` 与 `OP-SAE (OV+QK)` 全用 `[MASK]` 基线。
   - 已有证据：`test1000_nae_v1` 已证实仅切换基线（`zero → mask`），`M6_orth` 的 NAE 从 `4.548` 降至 `4.260`，`AsymAttnLRP_orth_stream` 从 `1.328` 降至 `1.226`。

2. **为什么不合理 / 审稿人会怎么打**
   - 将“归因算子差异（SAE vs No-SAE、OV vs OV+QK）”与“输入基线选择（`zero` vs `[MASK]`）”耦合在同一张主表和同一个假设检验里，违反受控变量原则。审稿人会质疑：`OP-SAE (OV+QK)` 的 `Suff = 0.0161` 优于 `OP-SAE (OV)` 的 `0.0220`，到底有多少是 QK 带来的，有多少仅仅是换了 `[MASK]` 基线带来的？

3. **潜在突破点**
   - 补齐严格同基线对照（统一 `[MASK]` 基线对比 `M6_orth_mask`、`AttnLRP_orth_mask`、`AsymAttnLRP_orth_stream_mask`、`AttnLRP_full_mask`，并在附录给 `zero` 基线全套对照），彻底剥离基线混杂因子。

4. **最小验证实验（MVP，≤ 20 min，零重训）**
   - `test1000_nae_v1` 已落盘全量 SST-2 `test-1000` 的 `M6_orth_mask` 和 `AttnLRP_orth_mask` 分数，直接送入官方 ALTI Comp/Suff 评估器（加跑 `AttnLRP_full_zero`）即可输出完全干净的同基线主表。

---

### [P1-2] 隐藏的“第 11 层编码器旁路”：`concept` root 跳过 L11 `orth_splice`，与 `margin` root 算子不一致

1. **问题/机会定位**
   - 源码：`sfc_alti/orth_sae_attribution.py:168-176`（`m6_orth_chain_root`）、`199-207`（`attnlrp_orth_chain_root`）、`234-250`（`asym_orth_stream_chain_root`）、`sfc_alti/integrated_feature_path.py:130-136`（`_concept_root`）。
   - 具体逻辑：当 `l == fb.L - 1` 时，`root == 'concept'` 直接 `break` 跳过 `orth_splice`，然后由 `_concept_root` 用原生编码器行向量 `W_enc[ids]` 读出；而 `root == 'margin'` 时却在 L11 **额外执行了一次 `orth_splice(fb, 11, h)`**。

2. **为什么不合理 / 审稿人会怎么打**
   - 双 Root 对照（`concept` vs `margin`）在论文中被当作“仅替换目标根、保持相同归因链”的严格对照，但实际上 `concept` 经历了 **11 层** $P_A$（L0–L10），而 `margin` 经历了 **12 层** $P_A$（L0–L11）。
   - 更深层地：在 `orth_sae_v1` 表 1 中，L11 的 $\sigma_{\max}(J_{11}) = 2.839$（`CLS`），说明 L11 的编码器权重 $W_{\text{enc}}$ 同样严重偏离解码器正交子空间 $\text{col}(D_{A,11})$。`concept` root 的初始反向梯度 $g_{11} = \sum_c w_c W_{\text{enc},c}$ 在进入 L10 之前并没有被投影到 $\text{col}(D_{A,11})$，可能引入“最后一层斜交偏置”。

3. **潜在突破点**
   - 定量测出 L11 初始梯度 $g_{11}$ 落在 $\text{col}(D_{A,11})$ 内的比例 $\|P_{A,11} g_{11}\|_2 / \|g_{11}\|_2$；若在 L11 同样施加 `orth_splice`（即用解码器子空间正交读出），检查是否能进一步改善 L11 边定位与与 `Real_Frozen` 的梯度方向对齐。

4. **最小验证实验（MVP，≤ 15 min，零重训）**
   - 在 SST-2 `dev-128` 上对比 `concept` root 在 L11 **加 vs 不加** `orth_splice` 的 Comp/Suff、NAE 与 L11 Top-K 边定位差异。

---

### [P1-3] E6 效率基准中的“18× 自残式慢速”：CPU float64 `K_mat` 物化未替换，且同文件 `orth_project_implicit` 形同虚设

1. **问题/机会定位**
   - 源码：`sfc_alti/orth_sae_attribution.py:36-47, 50-83, 86-91`。
     - `orth_splice` 调用 `orth_solve_projection_matrix`：每层把 `[T, 768, 64]` 的 `D_a` 从 GPU 拷到 **CPU float64**，求解带 **768 列右端项**的 `[T, 64, 64]` 稠密线性方程组得到 `[T, 64, 768]` 的 `K_mat`，再拷回 GPU！
     - 同文件第 50–83 行专门实现了不物化 `K_mat` 的 `orth_project_implicit`，但全仓库核心链路**从未调用过它**（且它内部仍硬编码把 Gram 矩阵拷回 CPU float64 做 Cholesky）。
   - 数据：`results/bert_topk/bert_imdb/.../efficiency_lambda_v1/evaluate/summary.md:11-14`：`SAE-Vanilla = 39.1 ms`，`AttnLRP (No-SAE) = 43.9 ms`，而 **`OP-SAE (OV) = 698.4 ms`（17.9× 慢）**，**`OP-SAE (OV+QK) = 731.1 ms`（18.7× 慢）**，峰值显存多出 `0.84 GB`。
   - 文档 `docs/OP_SAE_Research_Summary_and_Paper_Blueprint.md:385` 仅在脚注声称 `run_test1000_nae.py` 里提速了 `7.8×`，但那是因为 `run_test1000_nae.py` 跨 6 条链 × 2 个 root 摊薄了 12 次求解，并非单次归因的真实提速！

2. **为什么不合理 / 审稿人会怎么打**
   - E6 主表白纸黑字写着你的方法比基线慢 **18 倍**，审稿人直接质疑方法在大模型/长序列上的实用性；同时脚注用跨方法缓存的“7.8×”来辩解单方法开销，经不起追问。

3. **潜在突破点**
   - 实现一个 25 行的 **GPU 原生 Cholesky 自定义 `torch.autograd.Function`**（`_OrthProjFn`）：
     - 前向：在 GPU 上计算 `gram = D_a^T D_a + lam I`（`[T, 64, 64]`），仅做一次 `L = torch.linalg.cholesky(gram)`，返回 `h`（前向恒等，**连前向投影都不必算**！）；
     - 反向：直接用保存的 `(D_a, L)` 做单列 `cholesky_solve(D_a^T grad_out, L)` 并左乘 `D_a`！
   - **完全不物化 `K_mat`、零 CPU↔GPU 拷贝、前向零矩阵乘开销**，预期单样本延迟从 **`698 ms` 暴降至 ~50–65 ms（仅 1.3×–1.6× `M6`）**，峰值显存从 `2.53 GB` 降至 `~1.75 GB`！

4. **最小验证实验（MVP，≤ 30 min，零重训）**
   - 在 `orth_sae_attribution.py` 中新增 `_OrthProjFn`（可选开关 `fast_gpu=True`），先在 10 条样本上断言与 CPU float64 版梯度最大误差 `< 1e-5`，再重跑 `run_efficiency_and_lambda.py` Part 1（32 条 IMDB，耗时 < 2 分钟）刷新 E6 基准表。

---

### [P1-4] 被过早搁置的 3 座“半成品金矿”

#### 金矿 A：已训好 12 层但从未用过的 `topk_k32_x16` SAE 家族
- **定位**：`results/bert_topk/bert_sst2/topk_k32_x16/checkpoints/layer_00..11_attention_output_ln` 与 `sae_stack_quality/stack_topk_k32_x16`。
- **为什么被误杀 / 审稿人怎么打**：早期筛选时因 `k=64` 重构误差更低就只盯 `topk_k64_x16`，把训好的 `topk_k32_x16` 彻底束之高阁。但审稿人一定会问：“你的谱放大规律、$P_A$ 收益和 $C_{ij}$ 覆盖率对 SAE 稀疏度 $k$ 敏感吗？”
- **潜在突破点**：零重训直接补出一组 **$k=32$ vs $k=64$ 稀疏度缩放实验（Sparsity Scaling）**——检验更稀疏的子空间（rank-32）下 `M6` 谱放大、$P_A$ 梯度衰减及 $C_{ij}$ 稀疏度如何变化。
- **MVP（≤ 45 min，零重训）**：直接传 `--sae-set topk_k32_x16` 跑 `run_composite_spectrum.py`（`dev-32`）、`run_orth_sae_attribution.py`（`dev-128`）和 `run_qk_feature_interactions.py`（`dev-128`）。

#### 金矿 B：已写完 1,678 行数学完备的 `adaptive_circuit.py`（自顶向下自适应稀疏电路追踪）
- **定位**：`sfc_alti/adaptive_circuit.py:1-1678`、`sfc_alti/concept_circuit.py`、`docs/CONCEPT_CIRCUIT_REPORT.md`。
- **为什么被误杀 / 审稿人怎么打**：早期在原生 `M6`（9.75× 谱放大）上跑全图/自适应电路时，跨层特征边噪声大且受“唯 Comp/Suff 论”影响被搁置；导致现在 `OP-SAE-QK` 只做到了“单跳边 + 相邻两层特征对”，审稿人可能认为“还没构成完整的多层电路（circuit）”。
- **潜在突破点**：把 `adaptive_circuit.py` 中每层的斜交反向传递替换为 $P_A$ 正交投影，立即将 `OP-SAE` 从“单跳 QK 边分析”升级为**端到端 12 层完整稀疏电路提取**，并直接复用已有的 `edge_circuit_faithfulness_v2` 骨架隔离评估！
- **MVP（≤ 60 min，零重训）**：在 `adaptive_circuit.py` 加入 `use_orth_proj=True` 开关，在 `qk_case_study_v1` 的 2 个 SST-2 经典案例上对比 `M6` vs `OP-SAE` 的完整跨层电路忠实度与稀疏度。

#### 金矿 C：Stage 2 中已计算但未用于特征对排序的“行中心化逐对交互矩阵 $\tilde{C}_{ij}$”
- **定位**：`sfc_alti/qk_feature_interactions.py:300-358`。Stage 2 专门算了行中心化汇总项 `centered['ff']`，但逐对矩阵 `C_ij`（line 302）和 Top-10 特征对排序（line 342-356）**全部算在未中心化的原始 `raw` $s_h(q,k)$ 上**！
- **为什么不合理**：由于 Softmax 平移不变，原始 `C_ij` 会把“对所有 key $k'$ 贡献几乎相同的常数背景特征对”排进 Top-10（例如 Case 2 Top-3 出现的 `L4.F4945 × L4.F4945`），而行中心化逐对矩阵 $\tilde{C}_{ij} = \frac{1}{\sqrt{d_h}} (W_Q^h \tilde{v}_{q,i})^\top \bigl(W_K^h (\tilde{v}_{k,j} - \bar{k}_f)\bigr)$ 才真正代表“区分目标 key $k$ 与其他 key 的特异性交互”。
- **MVP（≤ 20 min，零重训）**：在 `decompose_qk_score_pairs` 中输出 `C_ij_centered` 并对比 Top-10 特征对在 Stage 3 QK-only 干预中的 $|\Delta P|$、$|\Delta R_{\text{concept}}|$ 及 Case 1/2 语义纯度。

---

## P2 级发现（投稿前必须清理的工程卫生与指标陷阱）

### [P2-1] IMDB 脚本硬编码 `SST-2` 标题、IMDB $\rho = 0.162$ 暴跌未解释、缺失 IMDB 同源 `test-371` NAE

1. **问题/机会定位**
   - 硬编码标题污染：`results/bert_topk/bert_imdb/topk_k64_x16/token_sources/{test_orth_v1, edge_loc_bench_v1, pa_ablation_v1, qk_shuffled_v1, composite_spectrum_v1}/evaluate/summary.md` 的标题全部硬编码写着 `SST-2 test-1000` / `SST-2 test-256` / `SST-2 dev-128`（源码见 `scripts/run_test1000_orth.py:393`、`scripts/run_edge_localization_benchmark.py:340` 等）。
   - IMDB $\rho$ 暴跌未解释：`bert_imdb/.../pa_ablation_v1/evaluate/summary.md:19-22` 与 `efficiency_lambda_v1/evaluate/summary.md:20` 显示，IMDB `dev-128` 上所有方法的单 token 删词相关性 $\rho$ 均暴跌至 **`0.125–0.162`**（SST-2 为 `0.455–0.485`），但汇总报告对此一字未提！其实原因就在 IMDB `deletion_split_v1`：`position` 项占比高达 **`31.1%`**（SST-2 仅 `12.2%`），且 150 词影评删单个词时绝大多数词 $E_{\text{del}} \approx 0$，导致全序列 Spearman $\rho$ 被海量近零噪声词稀释。
   - 数据口径缺口：SST-2 专门补跑了 `test1000_nae_v1`，但 IMDB 主表 2.8d 缺少同源 `test-371` NAE，且缺少 `ov_qk_balance_v1` 来解释为何 IMDB 上双流 `OP-SAE (OV+QK)` 反而不如纯 OV `OP-SAE (OV)`。

2. **为什么不合理 / 审稿人会怎么打**
   - 开源代码生成错误的 `SST-2` 报告标题会严重损害可信度；隐藏 IMDB 的 $\rho = 0.162$ 而不做长文本稀释分析，一旦被审稿人翻到附录或代码产物就会变成把柄。

3. **潜在突破点**
   - 主动在论文中剖析长文本下全序列单 token $\rho$ 的稀释现象，并补充 **Top-20% 显著因果词上的条件相关性 $\rho_{\text{top20}}$**，展示 `OP-SAE` 在长文本关键情感词上的真实排序能力。

4. **最小验证实验（MVP，≤ 20 min，零重训）**
   - 修复 5 个 runner 脚本中硬编码的 `SST-2` 标题；直接离线读取 IMDB `pa_ablation_v1` 已落盘的每行 `scores` 与 `E_del`，计算全序列 $\rho$ vs Top-20% 显著词 $\rho_{\text{top20}}$。

---

### [P2-2] 孤立报告 `NAE` 的指标陷阱（全零预测拿 `1.000` 优于 `OP-SAE (OV+QK)` 的 `1.226`）

1. **问题/机会定位**
   - 源码：`sfc_alti/gate_restoration.py:340`（`nae = sum|p - e| / sum|e|`）。
   - 数据：`dyn_orth_ablation_v1/evaluate/summary.md:19-22` 中，`SAE-SpecNorm`（`0.999`）、`Top64-Neuron`（`0.997`）、`RandOrth64`（`1.000`）因梯度消失至 `0.000` 而拿到接近 `1.000` 的 NAE，字面上甚至优于 `OP-SAE (OV+QK)` 在 `test-1000` 上的 `1.226` 与 `AttnLRP (No-SAE)` 的 `1.388`。

2. **为什么不合理 / 审稿人会怎么打**
   - 即使你在脚注里解释了梯度消失，审稿人依然会问：“一个全零预测都能拿 `NAE = 1.000` 的指标，你的 `1.226` 仍然大于 `1.0`（意味着 $L_1$ 预测误差大于信号本身），凭什么把 NAE 当核心胜利指标？”

3. **潜在突破点**
   - 在主表与消融表中用 **`(Mag Ratio, Cosine / Pearson, NAE)` 联合口径**替代孤立的 `NAE`：明确展示 `SAE-Vanilla` 尺度爆炸 **`176×`**、`SpecNorm/RandOrth64` 尺度坍缩 **`0.00×`**，而 `OP-SAE (OV+QK)` / `AttnLRP_orth` 精准落在 **`1.19×–1.24×`** 的健康校准区间且保持高方向相关性。

4. **最小验证实验（MVP，≤ 10 min，纯离线后处理）**
   - 直接从 `test1000_nae_v1` 和 `dyn_orth_ablation_v1` 已有 JSON 补充 `Mag Ratio` 与 `Cosine(pred, E_del)` 两列，无需任何前/反向重算。

---

## 推荐执行顺序（半天内可跑完的高杠杆闭环）

1. **第 1 步（≤ 15 min）**：验证 **P0-2**（1 行改 Softmax 精确梯度 `dR/dS` 重跑 `edge_loc_bench_v1`）+ **P0-3 诊断**（统计已有 Top-20 边的 L0..L11 分布）。
2. **第 2 步（≤ 30 min）**：验证 **P0-1**（把单流纯稀疏 `AttnLRP_orth_mask` 补进 SST-2/IMDB 主表与边定位）+ **P1-3**（写 25 行 GPU Cholesky `_OrthProjFn` 把 E6 延迟从 `698 ms` 干到 `~55 ms`）。
3. **第 3 步（≤ 30 min）**：验证 **P0-3 突破**（能量守恒正交投影 $\tilde{P}_A$ 消除 7.2×–20.3× 深度衰减）与 **P0-4**（同幅值跨边对照 + 真实特征向量级 QK 消融）。
4. **第 4 步（≤ 45 min）**：视结果收割 **P1-4 金矿 A**（`topk_k32_x16` 稀疏度缩放律）与 **P1-1 / P2-1 / P2-2** 口径清理。
