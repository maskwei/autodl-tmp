# Note 45 项目背景、加速方案现状、失真原因分析与后续检索指南

> **文档说明**：本文基于仓库中已有的 Note 40–44 历史文档/数据（`docs/SSP_HANDOFF_20261216_FULL.md`、`results/unified_margin_v1/02_test1000_main/summary.md`）与 Note 45 代码实现（`sfc_alti/ssp_fast/`、`scripts/run_ssp_fast.py`、`notebooks/bert_sst2_circuit/45_BERT_Fast_SSP_Test1000.ipynb`）整理，用于梳理整体研究脉络，并指导下一阶段的文献检索与方法重构。

---

## 一、初始研究目标

1. **科学目标**：在 BERT-base (`textattack/bert-base-uncased-SST-2`, 12 层, `d=768`, 钩子位于 `attention.output.LayerNorm`) + 12 层 `TopKSAE` (`K=64`, 字典宽度 `12288`) 上，通过**逐层 Sparse Shapley Propagation (SSP)**，将分类 margin（固定原始预测类别）从顶层 L11 一路传播到 L0，再经真实前缀 `input -> L0` 得到输入 WordPiece 的归因分数。
2. **评价目标**：在标准数据集 **GLUE SST-2 `test` 前 1000 行**（`max_length=200`）上，计算输入归因的 **Comprehensiveness (Comp ↑)** 与 **Sufficiency (Suff ↓)**（官方 ALTI AUPC 1/5/10/20/50% 协议，并列 Note 44 signed MASK 5–50% 协议），与 `AttnLRP`、`IG`、`ALTI` 等基线做同句配对比较。

---

## 二、为什么原有逐层 SAE SSP 无法直接跑 Test1000？

尽管 SAE 的动态稀疏性把每层玩家数从 Dense 的全坐标压低了很多，但计算量依然远超单卡预算（实测依据见 `docs/SSP_HANDOFF_20261216_FULL.md`）：

- **玩家数 $M$ 依然是 $O(\text{seq\_len} \times K)$**：普通内部层（L10–L0）使用所有有效位置，每个位置取原端点与 `[MASK]` 参考端点激活并集中差非零的 SAE 特征 + 1 个残差向量玩家，名义上限约 $129N$。例如在 128 Token 的 L9 层，SAE 玩家数仍有 **15,999** 个（Dense 为 98,304）。
- **原版排列采样需要 $P \times M$ 次前向**：原版（`M0_P32`）顶层 64 次排列、内部每层 32 次排列。128 Token D12 实测 SAE 联盟状态数为 **5,453,080**，单条句子就需要 **26.58 分钟**（Dense 需 58.63 分钟）。
- **即使在较短的 SST-2 句子上也算不动千条**：哪怕平均每句只需几十秒到几分钟，乘以 1000 条也会达到数十小时；而我们的单卡工程目标是 **4 小时以内**（均值 $\le 14.4$ 秒/句，含输入 64 排列归因与双协议评价）。

---

## 三、Note 45 已经实现的整体流程与加速方案

为了在**不改动原有 12 层博弈定义**的前提下压低计算量，Note 45 搭建了完整的 7 阶段实验框架（`sfc_alti/ssp_fast/` + `scripts/run_ssp_fast.py` + `45_BERT_Fast_SSP_Test1000.ipynb`）：

1. **7 阶段流程**：
   - `exact`（CPU 小博弈精确枚举验证）→ `preflight`（资产/指纹/梯度/双协议端到端冒烟）→ `local`（固定 Note 43 L9/L6 下游代理的单层估计器对比）→ `pilot`（32 条分层 `validation`：先 4 条对比 `M0_P32`，再扩展到余下 28 条）→ `freeze`（基于 `validation` 质量与耗时预测人工审核冻结唯一候选）→ `test1000`（仅跑冻结候选与基线，支持 2 小时会话断点自动续跑）→ `summary`（离线配对统计与 2000 次 Bootstrap）。
2. **引入的三类低成本近似/加速路线**：
   - **`M0` 低预算排列与正反排列**：`M0_P1`、`M0_P2`、`M0_P4` 及 `M0_P2_ANTI` / `M0_P4_ANTI`（随机排列 + 逆序排列）。
   - **`M1` 纯局部梯度近似**：`M1_GRAD`（参考到原端点中点处的局部博弈梯度点积 $\langle \nabla g(h_{\text{mid}}), \delta h_i \rangle$）与 `M1_IG4`（4 步积分梯度）。
   - **`M2` 组合残差估计器（主候选，如 `M2_B512_GRAD_COMP` / `M2_B128_GRAD_COMP`）**：
     - 用中点局部梯度 $c_i$ 作控制变量（1 次反向覆盖全部 $M$ 个玩家）；
     - 端点居中 $b = (v(N)-v(\emptyset)-\sum c_i)/M$，$e(S)=v(S)-v(\emptyset)-\sum_{i\in S} c_i - |S|b$；
     - 按 $q(k)\propto 1/\sqrt{k(M-k)}$（参考 Adalina）共享抽取子集 $S$ 并一次性更新所有玩家（参考 SVARM）；
     - 支持独立抽样与互补配对 $(S, N\setminus S)$（参考 OddSHAP），每内部层仅用 `B=128/512` 次非端点前向（与 $M$ 解耦）。

---

## 四、实测对比结果与机理诊断：为什么当前低预算加速比 Random 还差？

### 4.1 AutoDL 实测对比数据（用户提供）

| 方法 | Comp ↑ | Suff ↓ | 相对 Random 表现 |
|---|---:|---:|---|
| **IG** | **0.328059** | **-0.001684** | 显著优于 Random |
| **AttnLRP_full_mask__margin** | 0.320796 | -0.001675 | 显著优于 Random |
| **AttnLRP_NoSAE** | 0.320796 | -0.001675 | 显著优于 Random |
| **ALTI** | 0.193943 | -0.000646 | 明显优于 Random |
| **Gradient_x_Input** | 0.136906 | 0.145790 | 优于 Random |
| **Random** | 0.075196 | 0.168581 | 随机基线 |
| **M2_B512_GRAD_COMP (Ours)** | **0.050402** | **0.211717** | **Comp 与 Suff 均差于 Random** |

### 4.2 机理诊断

从现有代码数学结构与 Note 40–44 已有证据来看，直接把高维逐层 SSP 的内部预算压到 `B=128/512` 或 `P=2` 会触发以下四个叠加问题：

1. **严重欠定（$B \ll M$）：512 次共享评价 vs 数千/上万玩家**
   - `SVARM`、`Adalina`、`Regression-adjusted MC`（NeurIPS 2025 实验从 $10M$ 预算起步）在文献中通常假设评价次数远大于或至少可比于玩家数 $M$。
   - 在 BERT 中间层，$M$ 常达数千甚至上万，而 `B=512`（256 对）只有 $M$ 的几十分之一甚至更少。此时虽然单个估计量在固定局部博弈上理论无偏，但单次抽样方差极大，绝大多数玩家的估计实际上被高方差随机波动淹没。
2. **12 层链式 $\hat{\phi}_i / \Delta a_i$ 放大小误差与采样噪声**
   - 在 `sfc_alti/ssp_scalability/measurement.py` 的 `scalarizer` 中，第 $l+1$ 层每个特征的下游线性权重是 $w_i = \hat{\phi}_i / \Delta a_i$。
   - 只要上层高方差估计在 $\Delta a_i$ 较小的特征上产生噪声，权重 $w_i$ 就会被放大；该错误权重成为第 $l$ 层局部博弈的目标函数，经过 L11→L0 连续 11 次传递，误差逐层滚雪球，最终传到 L0 时已经完全破坏了输入 Token 排名（甚至不如随机排序）。
3. **动态 TopK 切换导致局部中点梯度代理失效**
   - 局部博弈每次前向都会重新执行 `sae.encode(z)` 的 `TopK` 硬阈值截断，且存在端点外短暂激活的“临时特征”。
   - 这使得局部价值函数存在大量非平滑折线和跳变，单点中点梯度 $\nabla g(h_{\text{mid}})$ 往往不能代表全局联盟行为，导致残差 $e(S)$ 本身幅值依然很大，控制变量未能有效降方差。
4. **“逐层特征独立 Shapley”本身的路线负担**
   - 注意到在 `results/unified_margin_v1/02_test1000_main/summary.md` 中，不使用蒙特卡洛 Shapley 的连续/规则类方法（如 `AttnLRP (No-SAE)` Comp=+0.3730 / Suff=+0.0156、`OP-SAE (Single)` Comp=+0.3675 / Suff=+0.0170）在 SST-2 Test1000 上已经取得了远优于随机的结果且只需单次前向+反向；而 Note 44 首条 128 Token 实验中，即使跑满 `P=32` 排列的 `SAE SSP`，其 MASK Comp（4.718）也低于 `Direct Input SHAP`（5.587）、`AttnLRP_NoSAE`（5.578）和 `IG`（5.268）。

---

## 五、发给文献检索 AI 的提示词（Prompt）

你可以把下面这段提示词直接发给支持联网搜索/学术检索的 AI，让它帮你调研“如何在不失真的前提下大幅减少高维/逐层 Shapley 或基于 SAE 的归因计算量”：

```text
我正在做一个基于 BERT-base（12层，隐藏维768）和 12层 TopK SAE（每层字典大小12288，K=64）的可解释性项目。
我的目标是在 GLUE SST-2 test 1000 条句子上，计算输入 Token 的 Comprehensiveness (Comp) 和 Sufficiency (Suff) 指标，并希望利用 SAE 或 Shapley 来做内部到输入的归因（Sparse Shapley Propagation, SSP）。

我目前遇到以下核心瓶颈和失败现象：
1. 原始逐层 Permutation Shapley（顶层64次、内部每层32次排列）在每层全位置上有数千到上万个活跃 SAE 特征玩家（M ≈ 3,000 ~ 16,000），单句12层传播需要数分钟到近30分钟，完全无法在单卡几小时内跑完 1000 句。
2. 我尝试在内部层使用低预算快速估计器来减少前向次数：包括低预算正反排列（P=2）、纯局部中点梯度代理、以及将局部梯度控制变量 + 端点残差居中 + 1/sqrt(k(M-k)) 大小分布共享采样 + 互补配对采样（B=128 或 512 次非端点前向，远小于玩家数 M）结合起来。
3. 但 AutoDL 实测结果非常差，输入端 Comp/Suff 甚至不如随机基线（Random）：
   - M2_B512_GRAD_COMP (Ours): Comp = 0.050402, Suff = 0.211717
   - Random: Comp = 0.075196, Suff = 0.168581
   - Gradient_x_Input: Comp = 0.136906, Suff = 0.145790
   - ALTI: Comp = 0.193943, Suff = -0.000646
   - AttnLRP_NoSAE / AttnLRP_full_mask__margin: Comp = 0.320796, Suff = -0.001675
   - IG: Comp = 0.328059, Suff = -0.001684
   主要原因可能是：B << M 时单层估计方差极大；加上 12 层链式传播中每层通过 w_i = phi_i / delta_a_i 构造下一层代理，采样噪声被逐层放大；以及 TopK SAE 动态门控不连续导致单点梯度代理失效。

请你帮我检索 2022–2026 年机器学习与可解释性顶会（NeurIPS, ICML, ICLR, ACL, EMNLP, AAAI 等）及相关高引用工作，重点回答以下几个方向，给出具体论文标题、年份/会议、核心公式或方法机制，以及它们能否解决我的问题：

1. **B << M（评估次数远少于玩家数）的高维 Shapley 加速方法**：
   - 除了 SVARM / Adalina / Leverage SHAP / Regression-adjusted MC 之外，有哪些专门针对“上万玩家但预算只有几百次前向”的 Shapley 近似或降维方法？（例如：Hierarchical / Owen / Partition / Coalition-grouping Shapley、基于稀疏正则化或 LASSO/KernelSHAP 的高维特征归因、Amortized Shapley / FastSHAP / 神经摊销解释器等）。
   - 特别关注：如何通过**按 Token 位置、注意力头或特征聚类先分组（Owen Value / Hierarchically Grouped Shapley）**来把玩家数 M 从上万降到几十/几百？

2. **避免 12 层逐层 Shapley 误差放大的替代方案**：
   - 在 Transformer + SAE 归因中，除了逐层从 L11 到 L0 传递 phi/delta 代理之外，文献中有没有**一步到位或跨层低成本**的替代方法？例如：
     * 跨层一体化/直接端到端输入+SAE 归因（如 Layer-wise Relevance Propagation / AttnLRP、Integrated Gradients / EAP-IG、AtP* / Attribution Patching、Secant Linearization 等）；
     * 将 Shapley 只用于输入层或关键瓶颈层，而内部层用精确线性化/局部泰勒/积分路径传播（类似 DeepSHAP / GradientSHAP / LinearSHAP 的多层组合规则，但适配 Transformer LayerNorm + Softmax + TopK SAE）。

3. **针对 TopK / ReLU SAE 动态门控不连续的归因方法**：
   - 在做 SAE 特征归因时，如何处理“不同联盟下 TopK 支持集切换”和“SAE 重构残差（residual/error node）”导致的梯度不连续与代理失真？有哪些最新论文专门讨论过这一点？

请按“可直接落地替代当前方案（附预计提速与优缺点）”和“补充对比基线”两类整理，避免泛泛而谈，确保每条建议都对应真实存在的论文和明确的技术路线。
```
