# SSP 研究交接｜Note 44 首条输入与内部干预结果

更新于 2026-12-16。本文接续 [12 月 15 日交接](SSP_HANDOFF_20261215.md)，覆盖其中关于 42–44 进度的旧描述。路径均相对 SFC-ALTI 项目根目录。读者可从本文直接接手。

## 1. 当前判断与接手顺序

研究问题是 SAE 动态稀疏性能让多少原本超出预算的内部逐层 Monte Carlo Shapley 解释变得可计算，并保留可靠解释。当前已在一条 128 Token 前缀上完成 Dense 和 SAE 的 12 层传播、输入归因和 L0 特征干预。**计算有收益，删除实验有信号，少量高分特征能否独立保留原预测仍有明显疑问。**

1. 不必重复执行 43 的 128 Token D12 或 44 的本次任务。先读第 3–5 节，特别留意输入前 7 个 WordPiece 和内部保留实验。
2. 下一轮建议先定位原算法的保留失败，同时在固定单层博弈上测试低成本估计器。暂缓 192–512 Token 全深度、大规模 panel 和新权重训练。以下方案尚未实现或获服务器验证。
3. 既有分工为本地只编辑、静态审核及读取下载结果，不在本地执行 Python、Notebook、训练或 GPU 实验。用户自己上传 AutoDL、运行、下载。服务器项目根目录为 `/root/autodl-tmp/SFC-ALTI/`。不覆盖旧结果，不改历史协议与指纹。改算法、参数协议或代码时另建运行名。

## 2. 已有证据与方法边界

固定 BERT SST-2 原预测类别的二分类 margin。参考输入将内容 WordPiece 替换为 MASK，保留特殊符号和注意力掩码。Hook 为 attention.output.LayerNorm。L11 只解释 CLS，L10 至 L0 解释所有有效位置。Dense 用非零端点差坐标，SAE 用 K64、宽度 12288 的两端点支持集并处理每位置残差。中间联盟动态重新编码。raw 代理按特征信用除以端点差构造权重，残差单独投影。两种表征的局部博弈不同。守恒成立不能证明代理忠实或存在精确 Shapley 链式法则。

| 实验 | 状态与关键发现 | 证据 |
|---|---|---|
| 40、41 | 初步实验及 long_depth_v3。103/105 Token Dense D4 曾被 600 秒限制中断 | [旧交接](SSP_HANDOFF_20261215.md) |
| 42 | diagnostics_v1 仅 Pilot，18 项完成。29 Token D4/D6、43 Token D4，单种子。43 Token SAE D4 的 raw / direct 删除 NMAE 为 1.492 / 1.758，直接博弈也有较大非加性误差，不能将全部误差归给传播 | [任务表](../results/ssp_propagation_42/diagnostics_v1/tasks.csv) |
| 43 | scalability_v1。解除限制后 103/105 Token Dense D4 610.61/635.27 秒，SAE 237.81/247.52 秒。长序列探测与完整结果分开 | [配对表](../results/ssp_scalability_43/scalability_v1/summary/paired_comparisons.csv) |
| 44 | input_faithfulness_v1，reuse43，D12，1 条、1 种子。P2 短句预检另存，未计入正式样本 | [计划](../results/ssp_input_44/input_faithfulness_v1/reuse43/d12/plan.json) |

43 的 128 Token 结果来自同一文本、两种方法各一次连续传播的共享快照。顶层 64 次、内部 32 次排列，batch 128，无 OOM 重试。RTX 4090 D、PyTorch 2.4.1+cu121、FP32。

| 深度 | Dense 分钟 | SAE 分钟 | 加速比 |
|---|---:|---:|---:|
| D2 | 5.06 | 0.85 | 5.95× |
| D4 | 15.75 | 6.17 | 2.55× |
| D6 | 26.47 | 11.43 | 2.32× |
| D8 | 37.18 | 16.58 | 2.24× |
| D10 | 47.92 | 21.61 | 2.22× |
| D12 | 58.63 | 26.58 | 2.21× |

D12 联盟状态 34,651,768 对 5,453,080，压缩 6.35 倍，峰值显存约 2245 对 3991 MB。1800 秒下最大实测深度 D6 对 D12，预设主预算 3600 秒下双方均完成 D12。不能用 D2 的特殊 CLS 代理代表完整深度，不能把 192–512 Token 的 Probe 预测当完成时间。详见 [逐层记录](../results/ssp_scalability_43/scalability_v1/summary/layers.csv)。

## 3. Note 44 数据和计时核对

- 运行目录 `results/ssp_input_44/input_faithfulness_v1/reuse43/d12/`。任务 [p0_128_s0.json](../results/ssp_input_44/input_faithfulness_v1/reuse43/d12/tasks/p0_128_s0.json) 使用 IMDB train 958，原长 573，截取 126 个内容 WordPiece 加 CLS/SEP。种子索引 0，预测类别 0，原 margin 2.70545、概率 0.93735，全 MASK margin −2.47559。原文标签不保证截断前缀的语义。
- E0 的 [preflight.json](../results/ssp_input_44/input_faithfulness_v1/preflight.json) 为 smoke，输入精确枚举 6 种排列。正式任务采用 Monte Carlo。计划仅 1 条，pending.txt 为空，原始任务含 408 行输入干预、88 行内部干预。两个来源记录的 checksum 字段均与 44 计划对应，两个 L0 phi_hash 均与 43 记录吻合，same_environment 为 true。本地按原始行复核四项输入均值和全部内部配对差，最大差异小于 1e−12。未加载二进制权重或重新运行模型。
- 由 L0 特征信用构造代理，再对内容 WordPiece 构造输入博弈。Dense、SAE 和 Direct Input SHAP 共享排列顺序，各 64 次、8002 个状态。Direct 使用真实分类输出，SSP 使用真实输入前缀到 L0 再投影。三个输入守恒误差均低于 3e−6。评价独立调用原分类器。
- **复用任务内部计时 43.25 秒**，其中输入干预评价约 0.80 秒。未计整个 Notebook 的启动、预检、汇总。Dense/SAE 恢复与输入归因分别 1.28/3.08 秒，加回 43 来源传播后归因约 3518.93/1597.68 秒。Direct Input SHAP 9.23 秒，AttnLRP_NoSAE 0.156 秒。均为单次记录，不作为稳定基准。详见 [计时及检查](../results/ssp_input_44/input_faithfulness_v1/reuse43/d12/summary/timing_and_checks.csv)。

## 4. 输入忠实性

主协议使用 MASK，按有符号分数降序。5/10/20/30/40/50% 六档等权，分别取 7/13/26/38/51/63 个内容位置。Comp 为原输出减删除后输出，通常越大越好。Suff 为原输出减仅保留后输出。先逐档取绝对值再平均，越小越接近原输出。负 Suff 代表保留后目标得分超过原值。Random 为十次随机排序均值。

| 方法 | Comp margin ↑ | 绝对 Suff margin ↓ | Comp 概率 ↑ | 绝对 Suff 概率 ↓ |
|---|---:|---:|---:|---:|
| Direct Input SHAP | 5.587 | 1.468 | 0.863 | 0.045 |
| AttnLRP_NoSAE | 5.578 | 1.443 | 0.850 | 0.070 |
| IG | 5.268 | 0.546 | 0.852 | 0.025 |
| Dense SSP | 4.906 | 1.047 | 0.807 | 0.038 |
| SAE SSP | 4.718 | 0.965 | 0.770 | 0.124 |
| Gradient × Input | 3.998 | 1.656 | 0.719 | 0.208 |
| ALTI | 3.415 | 3.376 | 0.591 | 0.583 |
| Random | 1.007 | 3.964 | 0.159 | 0.635 |

来源为 [mean_aopc.csv](../results/ssp_input_44/input_faithfulness_v1/reuse43/d12/summary/mean_aopc.csv) 与 [分比例曲线](../results/ssp_input_44/input_faithfulness_v1/reuse43/d12/summary/curves.csv)。单文本不能报告跨样本显著性或种子稳定性。SAE 优于随机，但 Comp 落后于 Dense、IG、AttnLRP 和 Direct。SAE 对比 Dense 的绝对 Suff 在 margin 上略好，在概率上更差。应并列保留两个尺度，注意概率饱和。

| SAE 输入比例 | 删除后目标概率 | 仅保留后目标概率 |
|---|---:|---:|
| 5% | 0.502 | 0.389 |
| 10% | 0.209 | 0.844 |
| 20% | 0.141 | 0.924 |
| 30% | 0.068 | 0.922 |
| 40% | 0.048 | 0.889 |
| 50% | 0.034 | 0.963 |

前 7 个 SAE WordPiece 按位置为 22 nowhere、98 revenge、43 t、124 fate、120 ##chin、21 goes、19 nowhere。仅保留它们时翻转预测，Dense 同档为 0.907，IG 为 0.932。第 8 位 rip、第 11 位 silly 到 10% 才纳入。不能凭词义断定哪一个造成翻转，可对第 8–13 位逐步加入并测试交互。5% 档贡献约 74% 的六档 SAE 绝对 Suff 概率误差总和，不应删去该档。

敏感性分析也提示排名依赖评价设定。SAE 改为绝对值排序时 MASK Comp margin 降至 2.303。改用保持可见的 PAD ID、有符号排序时 Comp margin 降至 1.429，绝对 Suff margin 为 1.437，随机为 0.474。PAD 对照沿用 MASK 归因，不代表重新定义参考博弈或真正缩短序列。

## 5. L0 内部特征干预

14,714 个位置特征玩家和 128 个残差玩家。按有符号信用选非残差特征，与等数量随机选择十次的均值比较。未保留的变化回到参考端点，再用原分类器真实尾部评价。retained 固定原始残差，removed 固定参考残差。两种上下文完整目标概率分别为 0.937 和 0.921。残差绝对信用占比约 8.09%。

| 残差 | 比例 | 删除后概率 | 仅保留后概率 | 相对随机 ΔComp margin | 相对随机 Δ绝对 Suff margin |
|---|---:|---:|---:|---:|---:|
| retained | 1% | 0.506 | 0.211 | +2.714 | −0.296 |
| retained | 5% | 0.071 | 0.263 | +5.425 | −0.567 |
| retained | 10% | 0.008 | 0.087 | +7.584 | +0.886 |
| retained | 20% | 0.013 | 0.022 | +7.361 | +2.356 |
| removed | 1% | 0.215 | 0.623 | +3.592 | −2.417 |
| removed | 5% | 0.046 | 0.442 | +5.107 | +1.160 |
| removed | 10% | 0.046 | 0.409 | +4.500 | +2.311 |
| removed | 20% | 0.013 | 0.191 | +4.990 | +1.041 |

来源为 [内部干预](../results/ssp_input_44/input_faithfulness_v1/reuse43/d12/summary/feature_interventions.csv) 和 [配对差](../results/ssp_input_44/input_faithfulness_v1/reuse43/d12/summary/feature_deltas.csv)。差值为 SAE 减随机，最后一列负数有利。

**8/8 个设置的删除效应大于随机，但只有 3/8 个设置的绝对 Suff 更好。** 这些是同一条文本上的相关设置。保留原残差时，仅保留前 20% 特征与删除它们都让原类别概率降至约 2% 以下或附近。可以说这组特征对原上下文有影响，尚不能说它们独立足以维持预测。可能涉及特征互补、参考状态混合造成的分布偏移、排序或代理失真。现有结果无法判定原因，更不能据此宣称已发现完整因果电路。

## 6. 下一轮建议和验收

**优先排查已有结果，再决定是否投入更多 GPU 时间。** 下列项目为研究建议，并非已完成实验。旧规划 Note 45 为 K 消融，最近讨论拟优先用于估计器研究。创建新文件前确认编号，保留 K 消融、等预算质量与泛化计划。

1. **先分辨排名问题和干预问题。** 冻结 p0_128 与两份 L0 信用。输入端检查 7→13 个词片的逐步保留及多种输入排列种子。内部端增加 0%、100% 端点和 30/50/80% 曲线，核对选中集与补集重构，比较有符号、绝对值、随机以及按位置和增量范数匹配的随机对照。复用 43 的 D4/D8 快照检查趋势，记录浅层输入前缀更长、内部干预出口不同。不要把这些快照当独立样本。固定 43 信用改变输入种子只能测输入估计波动，当前 reuse43 的 SEEDS 与来源绑定，单独改变输入种子需要另设实验。
2. **验证估计器。** 对 8–16 个玩家的受控博弈枚举真值。再冻结同一个上层代理做真实单层试验。现有 128 Token SAE L9 有 15,999 个玩家、511,938 个联盟状态，耗时 160.25 秒。用 layer10.pt 构造下游代理，用 layer9.pt 作 32 排列参照。L6 对应 layer7.pt 和 layer6.pt。32 次排列存在采样误差。先用独立验证联盟比较原端点、参考端点、中点梯度和 IG-4/8，记录拟合误差、Top-K 切换、残差估计方差以及下游投影误差。检查局部前向的禁梯度装饰器和离散门控，不能把整条分类器的梯度当作局部博弈梯度。
3. **公平比较。** 原排列、反向配对、原版 Adalina、纯梯度、共享采样及梯度代理残差校正分别计时。若近似博弈为 u，Shapley 线性性给出 φ(v)=φ(u)+φ(v−u)。估计的无偏性另需正确权重和独立校正或交叉拟合。线性代理在原逐排列校正下会抵消。成对联盟各算一次前向。固定预算和等时两套比较，计入反向、拟合和恢复成本。先验证误差与重要特征排名，再上 D12 和独立干预。分层 Owen 值单列，不能当作同一真值。解码投影优化另设对照，保留 input_scale、动态 Top-K 阈值并列和临时特征，未实测任何额外加速倍数。
4. **扩样门槛。** 先用 29、43 Token 正反例排查，再决定是否跑 P4 八条。若便宜估计器无法改善等时误差，或内部保留持续失败，先定位传播和干预定义。若输入只需排名，必须对照 IG、AttnLRP、Direct Input SHAP 的成本。不要以单个样本宣布最优、推广至 1000 条，或把加速自动解释成质量提升。

## 7. 入口与参考文献

- [43 运行说明](SSP_43_AUTODL.md) · [44 运行说明](SSP_44_AUTODL.md) · [44 Notebook](../notebooks/bert_sst2_circuit/44_BERT_SSP_Input_Attribution_and_Faithfulness.ipynb)
- [局部代理](../sfc_alti/ssp_scalability/measurement.py) · [输入博弈](../sfc_alti/ssp_input/games.py) · [断点恢复](../sfc_alti/ssp_input/sources.py) · [干预协议](../sfc_alti/ssp_input/evaluation.py) · [统计](../sfc_alti/ssp_input/report.py)
- 保留 43 的 plan、samples、fingerprints、tasks、checkpoints 以及 44 整个运行目录。仅汇总已有 44 时用 RUN=False、STAGE="summary"、SUMMARY_STAGE="reuse43"、DEPTH=12，保持原 RUN_NAME。其他新算阶段可能重跑内部传播。
- [SVARM，AAAI 2024](https://doi.org/10.1609/aaai.v38i12.29225) 共享联盟估计。[Sparse Feature Circuits](https://arxiv.org/abs/2403.19647) 梯度干预近似。[回归校正，NeurIPS 2025](https://arxiv.org/abs/2506.11849) 代理及残差校正。其 Figure 2 从 10 倍玩家数的评价预算起，不能推断低于玩家数时仍有相同精度。
- [OddSHAP，ICML 2026](https://icml.cc/virtual/2026/poster/60711) 互补采样的奇分量解释。[Adalina，ICML 2026](https://icml.cc/virtual/2026/poster/62354) 及[官方实现](https://github.com/watml/adalina/blob/main/estimators/Adalina.py) 供复现。标准实现没有开启配对采样，自适应估计与 SSP 跨层提前停止应分开验证。
