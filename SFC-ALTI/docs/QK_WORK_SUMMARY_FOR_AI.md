# QK 路径工作总结（供 AI 判断用）

> 截至 2026-11-28。数据集：GLUE SST-2，BERT + 每层 TopK SAE（`topk_k64_x16`），概念集合 = Part-1 `concept_pipeline/v1`（L11 Top-32 概念，因果权重）。
> 本文只汇总**已经存在的代码与结果**；凡是本地仓库里找不到数字的地方都明确标为"未知"，不要据此推断。
> 标注【报告原文】= 结果文件里预先写好的判定；【解读】= 本文作者根据数字做的判断，可被推翻。

---

## 0. 一句话结论（先读这里）

1. **数学实现是对的**：所有 sanity check 通过（stop-gradient 恢复、全部恢复 = 真实模型梯度，误差 ~1e-5）。
2. **冻结图（M5 / M6 / IFP）里加上的 QK 项，与真实模型的 QK 效应几乎不相关**：即使 α→0，M6 的 QK 项 Spearman ρ ≈ 0.01，M5 ≈ 0.1；而真实模型 QK 梯度 ρ ≈ 0.996。
3. **失真来源**：在 M5（保留 SAE 误差）上同时恢复 LN + GELU，QK 项就完全变回真实（ρ 0.996）；在 M6（只走特征路径、误差当常数）上恢复 LN/GELU 几乎没用（ρ ≈ 0.1）。→ 失真 = **冻结 LN 分母（主要）+ GELU** ×**SAE 特征路径限制（M6 上无法修复）**。
4. **加 QK 不改善 Comp/Suff**：M6+QK vs M6 在两个 root 上差异都不显著；真实模型梯度（RealOV / RealOVQK / RealQK）的 Comp 反而差很多。**机制更真实 ≠ Comp/Suff 更好**。
5. **路径特定的 SAE 误差路由（实验 3）没有解决 QK 失真**；预注册的"主要恢复因子"选择结果为 **none**。
6. 后续转向：**删除分解（Notebook 28）** 显示真实删除效应中约 40% 属于注意力（renorm + score），一阶 pattern 读出 `cut_lin` 对删除效应的排序（ρ ≈ 0.62）优于 M5/M6（≈0.45–0.50）。据此做的 **Attention-edge（Notebook 29, Step 3a）sanity 未通过**，已上传修复，修复后结果本地尚无。

---

## 1. 术语表（判断前必须对齐）

| 名称 | 含义 |
|---|---|
| x0 | embedding 层输出（word+pos+seg 后再过 embedding LN）；只插值内容 token，[CLS]/[SEP] 保持不变、得分 0 |
| root = concept | L-1 层 CLS 处 SAE **pre-activation** 的加权和 Σ w_c·pre_c（线性读出） |
| root = margin | 预测类别的 logit margin |
| **M6** (`graph_feature_paths`) | 在真实输入处冻结所有门（attention 概率、LN 分母、GELU 门、pooler tanh、TopK 激活集、SAE 误差），只走 SAE 特征路径（γ=0，误差为常数）。对 x0 是仿射的 |
| **M5** (`graph_total`) | 同样冻结，但 γ=1：误差路径保留（链中相当于没有 SAE） |
| **IFP-16** | Integrated Feature-Path：在 16 个插值点 x(α) 上各自重新冻结门、求梯度、取平均 × (x−b)。**不是**单一标量函数的 IG，**没有完备性公理** |
| **IFull** | IFP 的 γ=1 版本（门冻结、误差保留） |
| **RealIG** | 真实模型的 Integrated Gradients（唯一有完备性的方法） |
| **RestoreAll** | 冻结链 + 全部门恢复 + γ=1，数值上 = RealIG（已验证） |
| `_QK / _LN / _GELU / _TANH` 后缀 | 用 stop-gradient 技巧把该冻结非线性"恢复"：前向值不变，反向得到真实导数。`P = P_f + (S − S.detach())` |
| **+QK / total** | 所有层 pattern live 的梯度 × (x−b)；**ov** = 全部 pattern 冻结；**QKonly = total − ov** |
| **RealOV / RealOVQK / RealQK** | 真实模型（无 SAE）中 attention 概率 detach 的梯度分数 / 不 detach 的分数 / 二者之差 |
| E_live / E_pin / E_pat | 有限扰动 x_i + α(b_i − x_i)：真实模型 / pattern 固定为干净 pattern / 干净输入+扰动后 pattern |
| 真实 QK 效应 | pinned 定义 `E_live − E_pin`；pattern 定义 `E_pat`。**两者都是干预特定的定义，不是唯一的因果 QK 贡献** |
| NAE | 归一化绝对误差（越小越好）；ρ = 每行 Spearman 的均值 |
| QK share | |QK| / (|QK|+|OV|) 类的占比 |
| E(γov, γqk) | 局部边级误差路由（双副本链）：经 Q/K 投影离开的信号用 γqk，经 V/残差离开的用 γov。E00 = M6+QK，E11 = M5+QK |
| G(γov, γqk) | 全局路径类路由：OV(γov) + [Total(γqk) − OV(γqk)] |
| Comp / Suff | 官方 ALTI 评估器（**删除 token**）；Comp 越高越好，Suff 越低越好 |

---

## 2. 做了哪些工作（时间线 + 代码位置）

| 步骤 | Notebook | 代码 | 输出目录（`results/bert_topk/bert_sst2/topk_k64_x16/`） | 状态 |
|---|---|---|---|---|
| 早期：头级 pattern 置均匀的影响（描述性） | 21 | `attribution_graph.py` | `circuit_graphs/v1/report/` | 完成 |
| QK path：在 M6/M5/IFP 上加 QK 项，测 Comp/Suff（预注册 H1–H6，test 前 1000） | 26 | `sfc_alti/qk_path_attribution.py`, `scripts/run_qk_path.py` | `token_sources/qk_path_v1/`（**本地无**） | 已在服务器运行；**H1–H6 结论本地没有记录** |
| QK diagnostic：实验 1（完备性）、实验 2（QK 失真）、实验 3（误差路由） | 27 | `sfc_alti/gate_restoration.py`, `sfc_alti/path_error_routing.py`, `scripts/run_qk_diagnostic.py` | `token_sources/qk_diag_v1/report/qk_diagnostic_report.md` | 完成；第 9–11 节（假设/证据/下一步）**尚未写** |
| 删除分解：OV / renorm / score / position | 28 | `sfc_alti/deletion_split.py`, `scripts/run_deletion_split.py` | `token_sources/deletion_split_v1/split/summary.md` | 完成 |
| Attention-edge 分数（AttnCut / AttnCutRen / AttAttr 基线） | 29 | `sfc_alti/attention_edge.py`, `scripts/run_attention_edge.py` | `token_sources/attention_edge_v1/sanity/` | **sanity 失败** → 13:58Z 已重新上传修复，修复后结果未回传 |

测试：`tests/test_qk_path.py`, `test_qk_diagnostic.py`, `test_gate_restoration.py`, `test_path_error_routing.py`, `test_deletion_split.py`, `test_attention_edge.py`。
部署记录：`deployment-records/qk_*`, `deletion_split_*`, `attention_edge_*`。

样本：开发集 token_dev 行，可用 240，使用 128（sanity 10）；与 GLUE test 文本重叠 0。

---

## 3. 结果

### 3.1 正确性检查（Notebook 27 sanity，全部通过）

| 检查 | 观测 | 阈值 |
|---|---|---|
| 冻结/恢复链 vs 真实模型（每个冻结点） | 1.08e-4 | 1e-3 |
| 所有恢复子集的前向值 = 冻结链 | 0 | 0 |
| RestoreAll 梯度 vs 真实梯度（所有积分点、3 种 baseline） | 4.31e-6 | 1e-4 |
| M6 / M5 / M6+QK / IFP-16 复现 | 3.23e-7 | 1e-5 |
| 路由退化 E(g,g)=chain(g)+QK（float64） | 2.49e-15 | 1e-6 |
| float64 有限差分 vs stop-gradient 梯度 | 4.21e-8 | 1e-4 |
| α=1 效应 vs qk_path_v1 保存的机制行 | 6.2e-6 | 1e-3 |

【解读】实现层面可以排除 bug，后面的负面结果是方法本身的性质。

### 3.2 实验 1：完备性（Σ 分数 vs 真实 ΔR，concept root，zero baseline，128 行）

| 方法 | median \|gap\| | median \|gap\|/\|ΔR\| |
|---|---|---|
| RealIG (m=16) | 4.85 | 0.75 |
| IFull | 38 | 4.6 |
| IFull_QK | 170 | 24.9 |
| IFull_LN | 9.0 | 1.56 |
| IFP | 1010 | 101 |
| **IFP_QK** | **3110** | **461** |
| IFP_LN | 5.2 | 0.96 |
| IFP_All | 5.9 | 0.97 |

- RealIG 随积分点收敛：m=16 → 256 的 gap 4.85 → 0.0069（gauss-legendre 更快）。
- "只恢复一个因子"消掉的 gap 比例：**IFP_LN 0.992**，IFP_GELU −0.25，**IFP_QK −2.04（变差）**；IFull_LN 0.78，IFull_GELU 0.59，IFull_QK −3.15。
- 小 α 处 LN 分母最小值 0.062（α=0.031），IFP 被积函数在 α≈0.1–0.2 处爆炸（均值 ~2000，RealIG 在 0.1 以后 <10）。
- margin root、mask/pad baseline 结论一致（mask/pad 下数值小约 3 倍）。
- 历史 test-1000（qk_path_v1 保存值）：IFP gap 中位数 OV 1080、total(+QK) 3390（concept）。

【解读】IFP 的不完备几乎全部来自**冻结 LN 分母**（插值到小 α 时方差趋近 0）；在冻结链里单独打开 QK 会放大误差而不是修正。

### 3.3 实验 2：QK 失真（干净点分数 × α 预测 vs 真实 QK 效应，pinned 定义，concept root）

| QK 项 | ρ α=0.001 | ρ α=1 | NAE α=1 | 符号一致率 α=1 |
|---|---|---|---|---|
| RealQK | **0.996** | 0.145 | 1.05 | 0.55 |
| QKonly_M5 | 0.105 | 0.151 | 29.2 | 0.54 |
| QKonly_M5_LN | 0.503 | 0.100 | 1.55 | 0.55 |
| QKonly_M5_GELU | 0.158 | 0.182 | 7.7 | 0.55 |
| **QKonly_M5_LN_GELU** | **0.996** | 0.145 | 1.05 | 0.55 |
| QKonly_M6 | 0.012 | 0.042 | 535 | 0.50 |
| QKonly_M6_LN | 0.078 | 0.071 | 1.0 | 0.52 |
| QKonly_M6_LN_GELU | 0.108 | 0.104 | 1.0 | 0.53 |

- margin root：M5 需要 LN+GELU+TANH 才完全恢复（LN_GELU 0.913），其余一致。
- pattern 定义（E_pat）下 α=1：RealQK ρ 0.10，M5 0.445，M6 0.355（**冻结方法在大扰动下反而更高**——【解读】这说明 α=1 的"真实 QK 效应"本身高度非线性，用它当金标准要谨慎）。
- 总预测：RealOVQK vs live 效应 ρ α=0.001 0.999，α=1 0.200，vs 删除 0.183；M5_QK vs 删除 0.517，M6_QK 0.438。
- QK share：真实 α=1 为 0.48，α→0 为 0.66；预测 M5 0.74、M6 0.71 → 冻结方法**高估** QK 占比。
- 真实效应的 α 依赖：ρ(RealQK) 从 0.996（α=0.001）降到 0.60（α=0.5）、0.145（α=1）。
- 【报告原文】实验 3 的主要恢复因子（在 M6 上 {_LN, _GELU, _LN_GELU} 中选 α=1 ρ gap-closed 最大且两 root CI 都排除 0 者）：_LN −0.38，_GELU +0.07，_LN_GELU +0.11，均不满足 → **Choice: none**。

【解读】在 M5 上，QK 失真完全可由 LN/GELU 冻结解释；在 M6 上不能——特征路径限制（误差当常数）本身毁掉了 QK 信号。α=1 时所有方法的符号一致率都 ≈ 0.5（随机水平）。

### 3.4 Comp / Suff（开发集 128 行，concept root；margin 结论相同）

| 方法 | Comp | Suff | ΔComp vs M6 [95% CI] |
|---|---|---|---|
| IFull | 0.370 | 0.035 | +0.017 [−0.002, +0.037] |
| M5 | 0.363 | 0.052 | +0.010 [−0.013, +0.033] |
| IFull_QK | 0.361 | 0.040 | +0.008 [−0.011, +0.030] |
| IFP | 0.355 | 0.036 | +0.002 [−0.008, +0.013] |
| **M6** | 0.353 | 0.039 | — |
| M6_QK | 0.340 | 0.035 | −0.013 [−0.030, +0.004] |
| M5_QK | 0.334 | 0.062 | −0.019 [−0.041, +0.004] |
| RealIG | 0.313 | 0.054 | −0.040 [−0.071, −0.010] |
| IFP_All | 0.275 | 0.070 | −0.077 |
| RealOV | 0.189 | 0.120 | −0.164 |
| RealOVQK (= M5_QK_LN_GELU) | 0.150 | 0.181 | −0.203 |
| RealQK | 0.115 | 0.201 | −0.238 |

参照（test-1000，Notebook 21）：graph_feature_paths(M6) Comp 0.357 / Suff 0.020；原始 ALTI 0.283 / 0.050；SFC Concept IG 0.335 / 0.033。

【解读】越接近真实模型梯度的方法（含真实 QK），Comp/Suff 越差。可能原因：(a) 官方评估器是**删除** token，而梯度/扰动用的是置零到 baseline（置零行仍保留 key 偏置 b_K，且该位置 LN 方差趋近 0）；(b) 真实梯度在大扰动下线性外推失效。冻结图的"好 Comp/Suff"不能当作机制正确的证据。

### 3.5 实验 3：路径特定 SAE 误差路由（concept root）

| QK 项 | ρ pin α=0.001 | ρ pin α=1 | NAE α=1 |
|---|---|---|---|
| E00 (=M6) | 0.012 | 0.042 | 535 |
| E01（误差只走 QK 边） | −0.001 | 0.047 | 353 |
| E10 | 0.061 | 0.106 | 53 |
| E11 (=M5) | 0.105 | 0.151 | 29 |
| G01（全局：QK 类路径带误差） | 0.105 | 0.151 | 29 |
| RealQK | 0.996 | 0.145 | 1.05 |

- E01 − M6：ρ +0.005 [−0.012, +0.023]（不显著）；G01 − M6：ρ +0.109 [+0.068, +0.149]（显著但仍远离真实）。
- 交互项 E11−E10−E01+E00：QK ρ +0.04，Comp/Suff 不显著。
- Comp/Suff：E01、G01 与 M6+QK 差异都在 ±0.015 以内。
- 检查全部通过（E00=M6+QK、E11=M5+QK 精确为 0）。

【解读】把 SAE 误差只放回 QK 边不足以恢复 QK 项；QK 失真不是"误差放错了边"的问题。

### 3.6 删除分解（Notebook 28，真实模型，128 行）

E_del = ov + renorm + score + position（精确伸缩分解）。

| 部分 | concept 占比 | margin 占比 |
|---|---|---|
| ov（值被移除） | 0.478 | 0.477 |
| renorm（注意力质量重分配） | 0.191 | 0.166 |
| score（其他 key 打分变化，真正的 QK） | 0.209 | 0.226 |
| position（物理删除的位移） | 0.122 | 0.131 |
| qk = renorm + score | 0.400 | 0.392 |

- E_mask 作为删除的同长度代理：ρ 0.913 → 代理可用。
- 与 E_del 的 Spearman（concept）：**cut_lin 0.618**，cut_lin+ren_lin 0.610，M5 0.504，M5_QK 0.517，M6 0.455，M6_QK 0.438，IFP 0.440，RealIG 0.368，RealOV 0.250，RealOVQK 0.183。
- 预注册判定：proxy 合格；route = **both**（renorm − score 差 CI 不全在一侧）；score oracle 通过（score_lin_clean ρ 0.735）；renorm oracle 通过（0.756）。
- score 部分按层：主要在 L8–L9（0.12），交互项 0.22。
- 【报告原文】下一步：Step 3a 先测闭式 renorm 修正（cut_lin + ren_lin），再做 Steps 2–3 双线性 score 预测器。

### 3.7 Attention-edge（Notebook 29, Step 3a）

- sanity：**未通过**——real AttnCut / AttnCutRen vs deletion_split 的 cut_lin / cut_lin+ren_lin 最大相对误差 1.39e+03（阈值 1e-4）。其余检查通过（γ=1 全恢复链的 pattern 梯度 = 真实，8e-6）。
- AttAttr（Hao et al. 2021 基线）完备性：median 4.5e-4。
- 已在 2026-11-28 13:53Z / 13:58Z 重新上传修复；**修复后的 sanity 与 evaluate 结果本地没有**。

---

## 4. 尚未知道 / 需要注意的地方

1. **qk_path_v1（Notebook 26）test-1000 的 H1–H6 判定结果本地没有**（`token_sources/qk_path_v1/` 不在本地）。不要声称"已证明 +QK 在测试集上无效"；目前只有开发集 128 行的描述性比较（3.4 节）支持"不改善"。
2. Notebook 27 报告的第 9–11 节（假设、证据强度、下一步）**还没写**，第 3 节的【解读】是本文作者的，不是预先注册的结论。
3. "真实 QK 效应"有两种定义（pinned / pattern），在 α=1 处给出的排序差异很大；且都基于**置零**而不是删除。删除分解（3.6）才是与 Comp/Suff 评估器一致的分解。
4. concept root 用的是 SAE **pre-activation** 读出；仓库里还有一个 TopK code 读出（`token_sources.real_root`），两者不同，不要混用。
5. IFP 不是 IG，不应期望其完备；M5/M6（m=1）对 x0 仿射，Σ = F_x(x) − F_x(b) 精确成立，但那是冻结链外推到 baseline，不是真实 ΔR。
6. 所有结果只在 SST-2 / BERT / topk_k64_x16 上；IMDB 尚未做。

---

## 5. 判断时可用的问题清单

- 想要"更真实的 QK 机制"还是"更好的 Comp/Suff"？现有证据显示两者在当前评估器下**冲突**。
- 若目标是 Comp/Suff：最有希望的是 pattern 空间的一阶删除读出（cut_lin / AttnCut），需先等 Notebook 29 修复后 sanity 通过，再在 test-1000 上做预注册比较（对照 M6、ALTI、Concept IG、AttAttr）。
- 若目标是机制解释：在 M6 特征路径框架内 QK 项不可信；需要 γ=1 且 LN/GELU（margin 还要 tanh）恢复，此时就等于真实模型梯度，失去了 SAE 特征路径的意义。
- 写论文时可以作为负面/诊断性结果：冻结特征图忽略 QK 不是简单补一项就能修的，失真来源可定位到 LN 分母冻结 + 特征路径限制。

---

## 6. 关键文件

- 主报告：[results/bert_topk/bert_sst2/topk_k64_x16/token_sources/qk_diag_v1/report/qk_diagnostic_report.md](../results/bert_topk/bert_sst2/topk_k64_x16/token_sources/qk_diag_v1/report/qk_diagnostic_report.md)（含图：`qk_error_vs_alpha_*.png`, `small_alpha_convergence.png`, `exp1_integrand.png`）
- 删除分解：[results/bert_topk/bert_sst2/topk_k64_x16/token_sources/deletion_split_v1/split/summary.md](../results/bert_topk/bert_sst2/topk_k64_x16/token_sources/deletion_split_v1/split/summary.md)
- Attention-edge sanity：[results/bert_topk/bert_sst2/topk_k64_x16/token_sources/attention_edge_v1/sanity/sanity_summary.md](../results/bert_topk/bert_sst2/topk_k64_x16/token_sources/attention_edge_v1/sanity/sanity_summary.md)
- 代码：[sfc_alti/qk_path_attribution.py](../sfc_alti/qk_path_attribution.py)、[sfc_alti/gate_restoration.py](../sfc_alti/gate_restoration.py)、[sfc_alti/path_error_routing.py](../sfc_alti/path_error_routing.py)、[sfc_alti/deletion_split.py](../sfc_alti/deletion_split.py)、[sfc_alti/attention_edge.py](../sfc_alti/attention_edge.py)
- 脚本：[scripts/run_qk_path.py](../scripts/run_qk_path.py)（预注册 H1–H6 见 `PREREG`）、[scripts/run_qk_diagnostic.py](../scripts/run_qk_diagnostic.py)
