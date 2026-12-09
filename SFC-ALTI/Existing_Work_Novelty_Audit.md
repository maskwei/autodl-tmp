# 现有输入归因工作的技术与创新性审计

审计日期：2026-11-26。对象：本工作区 `SFC-ALTI/`、`feature-circuits/`、`transformer-contributions/` 的当前源码和已保存的 SST-2 实验；IFP 的后期报告取自 079 的 `/root/autodl-tmp/SFC-ALTI/results/bert_topk/bert_sst2/topk_k64_x16/token_sources/idea4_ifp_v1/report/idea4_report.md`。本文不把报告中的自述单独当作实现证据。工作树已有大量用户修改，审计未改动算法、训练或实验。文献比较以仓库中的官方源码、明确可辨的经典算法定义为限；本轮没有逐篇核验全部论文原文，因此下文不作全面的优先权断言。

## 执行摘要与五个问题

**最可能成为方法贡献**的是：针对输入归因，把经过真实单节点干预筛选的末层概念目标，与逐层特征通道限制的输入贡献传播连接起来。它目前更像“有针对性的归因约束设计”而非已证明原创的传播定理。关键可检验差异是同一概念目标下 M5/M6：Comp 0.3568/0.3573、Suff 0.0379/0.0196。M5 不在传播链中插入 SAE；M6 在每层以重构值保持前向输出并把误差当常数。这个对照说明路径选择影响 Token 排序，尚不说明路径具有真实跨层因果意义。[E3][E4]

**最可能成为科学发现**的是：保留完整误差梯度与只通过 SAE 特征传播，在同一冻结概念根下产生明显不同的 Suff；且积分版本 IFull-16/IFP-16 也出现同向差异（0.0233/0.0168），同时 Comp 方向相反（0.3664/0.3566）。这是“归因目标与传播通道的选择改变扰动忠实度”的有条件实证现象，不是“误差都是噪声”的证明。[E4][E5]

**看似创新而主要是已有技术组合**：TopK SAE、特征消融、IG、冻结 attention/GELU/LayerNorm 局部线性化、割线、数值积分、影响力累计剪枝本身。M2 的因果权重是实测有限干预效果的回归摘要，有针对性，但并非一个已证实的因果中介效应。IFP 的预设主张“优于 M6”在 first-1000 检验未成立。[E2][E5]

**目前可支持的论文强度**：一篇限定为 SST-2/BERT、审慎提出“概念条件的特征通道输入归因”并报告边界和失败对照的方法/实证论文；尚不足以宣称通用原创归因算法、完整 Token→Concept→Output 因果电路、跨模型规律或数学完备性。**最小补证**：同一候选集的因果/非因果权重与同一权重规则的因果/匹配候选 2×2 对照；对 Token 扰动进行概念与输出的双重中介干预；误差梯度系数或选择性误差通道对照，并在未使用的 blind 集确认方向。这些实验用于辨别机制，不以提高指标为目标。[E2][E5]

## 证据、协议和流程

模型为 `textattack/bert-base-uncased-SST-2` 对应的 BERT 序列分类器；代码强制 `BertForSequenceClassification`、eval 模式、精确 erf-GELU、单条无 padding 输入。12 层 post-attention LayerNorm 激活接 SAE；TopK SAE 的编码是 `TopK(ReLU(W_enc(s h-b_dec)+b_enc),k=64)`，字典扩展 16 倍（768→12288），解码回原尺度。训练是先前完成的实验，此次未复训。输入归因的 M5/M6/IFP 起点为 embedding LayerNorm **之后**的 `x0`，M2–M4 则对 **word embedding** 从 `[MASK]` 词嵌入做 IG；二者输入空间与基线不同，故 M2 与 M5 差异不能纯归于跨层图。[E1][E2][E3][E5]

```mermaid
flowchart LR
 A[BERT SST-2 原预测] --> B[12 层 post-attention 激活]
 B --> C[TopK SAE 编码与重构误差]
 C --> D[发现候选: SFC 梯度乘激活]
 D --> E[真实单节点消融筛选]
 E --> F[按预测类别拟合有限干预权重]
 F --> G[末层 CLS 加权概念根]
 G --> H{Token 归因}
 H --> I[M2-M4: 真实模型词嵌入 IG]
 H --> J[M5: 冻结全路径]
 H --> K[M6: 冻结特征通道]
 K --> L[M7: 影响力剪枝]
 K --> M[IFP: 路径上多点重新冻结]
 J --> N[IFull: 路径上多点重新冻结]
 I & J & K & L & M & N --> O[官方物理删除 Comp/Suff]
```

TopK SAE、SFC 式候选发现和消融、IG、局部冻结、剪枝均有先例；加权根加特征通道限制的**任务化联结**是本工程的设计。图中箭头是工作流，不能解读成所有边已经因果验证。候选集合全局固定；每条样本只使用清洁输入上活跃且权重非零的末层概念，预测类别决定两套固定系数之一。末层 CLS 是分类头实际读取的位置，代码通过清零其他末层位置的输出检查该假设。[E2][E3]

| 阶段 | 输入→输出、实际算法及公式 | 用途与证据性质 |
|---|---|---|
| SAE | `h_l→(z_l,e_l)`，`z=TopK(ReLU(W_e(s h-b)+a),64)`，`e=h-Dz-c` | 稀疏坐标和精确前向残差；已有 SAE 方法。`topk_sae.py:26-70`、`attribution_graph.py:67-79` [E1][E3] |
| 候选发现 | discovery 数据上的 `|z·∂margin/∂z|` 聚合，选预设字典范围 | SFC 型局部筛选；不是因果边。`causal_feature_selection.py:50-83` [E2] |
| 因果筛选 | causal-validation 数据，逐 `(位置,特征)` 真模型消融，汇总每样本 margin drop；选绝对均值过阈且前 `K` | 有限干预，非联合因果效应。`causal_feature_selection.py:15-47,95-135` [E2] |
| 类条件权重 | `β_{t,c}=Σ_i Δz_{ic}Δm_i/Σ_i(Δz_{ic})²`，`w=β/Σ|β|` | 固定干预斜率，不是局部导数或严格中介效应。`concept_integrated_gradients.py:56-107` [E2] |
| 概念根 | `R(x)=Σ_{c∈S∩A(x)}w_{ŷ,c} a_{11,CLS,c}(x)` | M5/IFP 用 pre-TopK 线性读出；M2 用实际 TopK 激活，需区分。`attribution_graph.py:89-93,153-162`、`concept_integrated_gradients.py:130-147` [E2][E3] |
| 冻结算子 | 固定 attention softmax `P`；LN 仅固定分母 `σ`，均值减除/γ/β仍线性可变；GELU 用 `Φ(u)=GELU(u)/u`；残差直接加；分类 margin 时 pooler 用 tanh 比值 | 清洁点前向精确的仿射代理，非真实全局 Jacobian。`attribution_graph.py:67-83,95-119,133-170` [E3] |
| 图边 | 对目标特征求局部梯度，源激活乘梯度，单独分配偏置；`a_t≈Σ_s W_{ts}+b_t` | 显式特征依赖的局部线性分解；边没有逐条真因果干预认证。`attribution_graph.py:246-307` [E3] |
| M5 | `s_q=<x0_q,∂R_frozen/∂x0_q>`；链里无 SAE splice | 全路径及误差的隐含梯度；`attribution_graph.py:531-535` [E3] |
| M6 | 每层 `h←D_A a_A(h)+c+stopgrad(e)`，`s_q=<x0_q,∂R_feature/∂x0_q>` | 前向同值，Jacobian 变成特征通道乘积；`attribution_graph.py:538-563` [E3] |
| M7 | 节点按归一化绝对边积的根影响力累计留 0.8；边按贡献累计留 0.98 | 不是实际干预排序。`attribution_graph.py:319-415` [E3] |
| C-8 / D-8 | C-8：MASK 两端 attention `P`、LN `σ` 均值，GELU 割线，清洁 TopK 集合/误差；D-8：attention 与 GELU 实时、LN 分母在反向停梯度、**特征路径**的 128 点 Gauss–Legendre IG | D-8 不是完整真模型 IG；C-8 与零基线 IFP 的控制变量不止一项。`token_sources.py:30-73,104-116,286-296`、`run_token_round1.py:261-274`、IFP 报告 Step 0 [E5] |
| IFP / IFull | `x_α=b+α(x0-b)`；每点重算真模型门控和误差，`s_q=<x0_q-b_q,(1/m)Σ_j∂R_{G(α_j),γ}(x_αj)/∂x_αj,q>`；γ=0/1 | IFP 限特征通道，IFull 全通道；`m=1` 特设 α=1 复现 M6/M5。`integrated_feature_path.py:47-90,146-198,239-357` [E5] |
| 真实 IG | 同一路径/根对真实模型求平均梯度 | IFP 对照；`integrated_feature_path.py:284-296,345-357` [E5] |
| 评价 | 对内容 Token 排名、按 1/5/10/20/50% 物理删除，比较原预测类别输出；Comp 高、Suff 低为好 | 是输入扰动排序指标，非图的 SFC Faithfulness/Completeness，也非归因求和完备性。`official_comp_suff.py:55-110` [E6] |

M5 与 M6 同点前向相同，因为 `e_l=h_l-Dz_l-c`。若保留完整误差函数而不是 stop-gradient，则局部 `∂(Dz+e)/∂h=I`，SAE 层在 Jacobian 中抵消；M5 在实现上更直接，根本不插入 SAE。M6 的局部导数为 `D_A W_{e,A}`（有输入尺度时计入尺度），所以是**计算路径**的约束。`e` 非零且被加回，不等于删除前向误差；也没有把误差重新计算成可微函数。IFP 每个 α 重新求 `e(α)`，但在该点传播时仍 `detach`。最后概念根在第 11 层读取，故该层之后的误差路径不进入概念根。[E3][E5]

## 结果核查与控制变量

下表前七项来自本地两份原始汇总，后八项来自 079 的 `idea4_report.md` held-out 部分；均为 SST-2 first-1000 测试样本，但前七项的代码与 IFP 对照并非完全同一输入空间。数值为均值，不能据此比较所有机制的单独效应。[E4][E5]

| 方法 | Comp ↑ | Suff ↓ | 根/传播关键区别 |
|---|---:|---:|---|
| M1 ALTI | .2826 | .0499 | 原 ALTI rollout |
| M2 加权 Concept IG | .3352 | .0329 | 真实模型；词嵌入 MASK IG；已选概念 |
| M3 无权重 Concept IG | .0888 | .1935 | 同 M2 概念，权重全 1 |
| M4 激活匹配 Concept IG | .1448 | .1467 | 匹配概念集合，权重全 1 |
| M5 全路径冻结 | .3568 | .0379 | x0 零基线梯度乘输入 |
| M6 特征路径冻结 | .3573 | .0196 | 同 M5，仅特征通道 |
| M7 v0 剪枝 | .3256 | .0317 | M6 系列上的 0.8/0.98 剪枝 |
| C-8 割线特征路径 | .3463 | .0144 | MASK x0 基线与双端割线 |
| D-8 LN 分母停梯度 IG | .3356 | .0307 | 特征路径、实时 attention/GELU、LN 反向改造 |
| IFP-8 / IFP-16 | .3541 / .3566 | .0195 / .0168 | 零 x0 基线，8/16 点 |
| IFull-8 / IFull-16 | .3572 / .3664 | .0226 / .0233 | 同积分但全路径 |
| 真模型 IG-8 / IG-16 | .2533 / .3060 | .0247 / .0423 | 同 x0 路径的真实模型 |
| IFP-16 MASK | .3555 | .0238 | 基线变更 |

M2 对 M3 是相同概念集合的**权重**对照，差异巨大，足以说权重对该协议至关重要；不能推出每个权重都有稳定因果语义。M2 对 M4 同时改变集合和权重，不能单独确认因果筛选的作用。M5 对 M2 同时变更基线、输入空间、TopK/preactivation 读出及传播代理，不能全算作“跨层图提升”。M5 对 M6 更干净：同一样本、根、清洁冻结门控、x0 零基线，仅误差梯度处理不同。M6 对 M7 除剪枝外还有路径结构差异，阈值只是一点，不能证明剪枝普遍有害。[E2][E3][E4]

IFP 报告给出 1000 配对样本的主家族 Holm 校正：IFP-16 vs M6，Comp 差 -0.0007（95% CI [-.0052,.0037]）、Suff 差 -.0027（[-.0056,.0001]），两项均未显著；IFP-16 vs IFull-16，Comp 差 -.0098（[-.0170,-.0025]，Holm p=.00155）、Suff 差 -.0064（[-.0116,-.0012]，Holm p=.0113）。IFull-16 vs M5 的后定义确认家族显示 Comp +.0096、Suff -.0146；不能把这一结果冒充原始 IFP 主张成功。开发集 872 条上 IFP-16/M6 为 .3642/.3603 Comp、.0153/.0194 Suff；与 first-1000 方向相近但强度不同。IFP-16 的零/PAD/MASK 基线在开发集 Suff 为 .0153/.0142/.0204；基线确实是解释变量。[E5]

IFP 的 50 行 sanity 中，`m=1` 复现 M5/M6，最大分数差 1.831e-4；m16 对 m32 的内容 Token Spearman 均值 γ=0 为 .9971、γ=1 为 .9869。可是零基线下 γ=0、m16 的中位 `|Σscore/ΔR|` 约 **542**，γ=1、m16 约 **16.7**，明显不满足真实根变化的 IG 完备性。这三种“完整性”必须分开：SAE 重构质量、因果电路的 Completeness、归因分数和等于目标差。前向冻结值近似精确、有限差分匹配同一冻结图的梯度，也不推出真实模型变化预测准确或 Token 排名最佳。路径中原输入固定的概念约 9.7% 的点处于不活跃状态（50 行诊断），而概念根仍用固定 preactivation 读出，进一步削弱“沿路径的真实 TopK 概念 IG”解释。[E5]

图实验的开发集 32 条显示冻结前向最大差 4.58e-5、边分解残差 9.54e-5；高影响力节点的图/真实单节点效应相关 .980，随机节点只有 .405。这支持局部图对**选中节点**有预测性，不能推广为全部边或长路径因果验证。跨度 L0–11 的 0.8 节点阈值图电路 SFC Faithfulness 为 -1.024、Completeness 约 0，说明整个跨层剪枝电路的干预表现并不可靠；单层结果不同。不能以 Token M7 的 Comp/Suff 代替内部电路质量。[E4]

## 研究历史、失败与机制判断

| 原方法/假设 | 实际记录的问题 | 已实现处理和数学含义 | 支撑与局限 |
|---|---|---|---|
| SFC 候选局部 IE 可用作输入概念目标 | 单纯等权概念 M3 远差于 M2 | 真实消融后拟合类条件有符号 `β`，形成 `Σwz` | M2/M3 强对照；无法证明 Token→概念→预测的中介因果效应 [E2][E4] |
| 完整冻结图的所有输入路径同样有归因价值 | M5 对 M6 Suff .0379→.0196 | 在每层 SAE 重构处令 `∂e/∂h=0`，保留前向 `e` | 一次冻结和积分族均显示路径敏感；误差含有效信息的可能未排除 [E3][E4][E5] |
| 电路影响力能直接决定 Token 归因 | M7 相比 M6 Comp .3256<.3573、Suff .0317>.0196；全层图 F 负 | 0.8/0.98 累计剪枝 | 只检验一个 v0 阈值；图内重要性与输入排序可能错位，尚不能排除预算问题 [E3][E4] |
| 单点冻结足够、增加积分点应改善排名 | IFP-16 对 M6 的预设改善未成立；IFull-16 有另一个方向的改进 | 沿 x0 路径逐点重冻门控、TopK 和误差 | 数值传播变化是真实实现；未证明 IFP 是更忠实的局部干预预测器 [E5] |
| 局部边即跨层因果连接 | 宽跨度剪枝电路 F 异常且仅有少数选中节点的单节点验证 | 图以梯度乘源激活构边，另做部分干预诊断 | 不能把全图称为经过因果认证的跨层电路 [E3][E4] |

从仓库可直接证实的是上述对照结果与后来的修正；“最初为什么选择每个门控”若无日志/提交记录则仅是数学上的动机推断。旧 `README.md` 中 D1/D2 的文字和 `METHODS.md` 描述了另一条路线，不能拿来解释这张 M1–M7 表，也不能把它们预置为当前贡献。[E7]

## 与相关工作的机制矩阵（优先权需继续核实）

| 技术机制 | 已有工作 | 当前实现 | 实质差异/判断 |
|---|---|---|---|
| 沿输入路径积分梯度 | Integrated Gradients、Neuron Conductance | M2–M4 和 IG/IFP | 标准 IG 已有；IFP 在每点求特征限制代理梯度，属于目标/传播约束的组合，原创性未确证 |
| 局部扰动代理和特征分配 | LIME、SHAP | 真模型节点消融后拟合有限斜率 | 目标是 SAE 内部特征，不是输入特征 Shapley；不构成一般因果保证 |
| Attention rollout 至 Token | ALTI（本地 `transformer-contributions` 官方实现） | M1 直接复用，M2–M7 另设目标/通道 | M1 无原创；评价使用官方实现 [E6] |
| 割线分解 | DecompX | C-8 的 GELU 双端割线 | 同类数学规则；C-8 还把 P/σ 取端点均值，不能称割线原创 |
| 稀疏特征候选和消融 | Sparse Feature Circuits（本地 `feature-circuits`） | 复用特征 IE 思路、单节点真模型消融 | 主要改变研究目标；SFC 已有误差节点思想，不能声称首创 [E2][E7] |
| 线性化特征归因图 | Circuit Tracing | BERT 显式冻结门控、逐层特征/误差图 | 实现适配与概念根、Token 终点结合；局部边机制相近，原创性风险高 [E3] |
| 概念条件输入归因 | Concept Relevance Propagation、Neuron Conductance 等 | 类条件加权 SAE 根与 IG/冻结传播 | “内部概念→输入”不是空白；具体固定权重加通道约束需逐篇核验 |
| 真实中介效应 | 因果中介分析、特征 patching | 单节点消融 + 局部路径代理 | 当前缺 Token 经概念影响预测的联合干预；不应称因果路径识别 |

上述涉及未在本轮逐篇阅读全文的论文，仅比较经典机制层面；不能据“某论文没报告 Comp/Suff”认定创新。尤其 SFC 和 Circuit Tracing 是否已有与 `stopgrad(e)` 完全等价的路径定义，是最重要的文献优先权风险。仓库自己的 `MODULE_AWARE_CIRCUIT_REPORT.md:43-45` 已指出 SFC 节点 IE 和 error vector 节点的来源。[E7]

## 候选贡献、审稿反驳及最小核验

**候选 1：类条件因果筛选的概念根。** 科学问题是内部特征对输出有作用，不等于其等权和对输入排序有用。实际机制是 discovery 候选→真模型单点干预→类条件有限斜率→固定概念根（公式见上）。M2/M3 充分支持“权重重要”，M2/M4 不足以隔离筛选效应。归类为已有技术的有针对性组合/可能的实质扩展；证据 **B**，原创性风险高。审稿人会问：只是把 SAE 概念替换预测 Logit 吗？当前不能完全反驳。最小核验是 2×2 集合×权重规则和概念激活/预测变化的独立样本检验。[E2][E4]

**候选 2：前向精确保留、反向仅经特征通道传播。** 科学问题是归因分配不等于全部数学梯度路径。已实现 `h=D_A a_A+c+stopgrad(e)`，M5/M6 同点前向相等，局部 Jacobian 不同；IFull/IFP 进一步把这一对照延伸到多点。归类为可能的方法扩展及现象发现，证据 **B**；审稿风险是“只是截断误差梯度”、已有 attribution graph 的误差处理可能等价、未证明误差梯度无关。最小核验是误差梯度系数扫描和真实输出/概念双目标干预，给出误差本身的预测信息分解。不要把“特征子空间”说成正交投影：`D_AW_{e,A}` 通常非幂等或正交。[E3][E4][E5]

**候选 3：逐点重新冻结的特征路径积分。** 数学机制见 IFP 行。它与单次割线不同，因为平均 Jacobian 的乘积通常不等于平均门控的乘积；但这仍是 IG 与局部代理的组合。IFP-16 对 M6 的原预设主张没有成立，且归因求和完备性很差。归类为已有技术组合/工程扩展，证据 **B**（实现与对照强，创新性弱）。IFull-16 对 M5 的改善可作为后定义方向，不应重写历史。最小核验是改进是否来自正确预测局部 Token 删除效应，而非偶然排序；当前 blind rows 1000–1820 尚未运行。[E5]

**候选 4：内部图重要性与输入重要性错位。** M7 变差及全层图 F 负提供一个值得讨论的科学观察，但阈值/预算/误差处置仍是替代解释。归类为初步科学发现，证据 **B**，不宜写成剪枝必然损害输入归因。最小核验是等预算阈值曲线与相同保留节点的不同剪枝规则。[E3][E4]

统一主线 A：“经输出干预校准的概念目标 + 特征通道限制的输入归因”。它把概念**选择**与跨层**传播**统一为条件贡献：`s_q≈<Δx_q, J_{R←h11} Π_l J^{feat}_l J_{h0←x,q}>`。其中 `J^{feat}_l=D_AW_{e,A}`，这只是代理链，不能称严格因果效应。主线 B：“内部稀疏特征图用于输入归因时的失配与路径选择”，以 M2/M3、M5/M6、M6/M7、IFP/IFull 的负面/混合结果为科学发现，原创算法主张较弱但证据叙事更稳。去掉误差通道约束，A 只剩概念加权 IG 和已有图传播；去掉因果概念筛选，A 失去输出关联的条件根；去掉冻结图，M2 仍成立，但“跨层特征通道”方法不成立。积分是估计精度与诊断扩展，不是 A 的必要部分。[E2][E3][E4][E5]

严苛审稿质疑中，当前能反驳的是“完全没有实现跨层特征依赖图”以及“只换目标不变传播”，因为 M6 的逐层 Jacobian 确实改变。不能反驳的是“跨层边已具因果意义”“已验证 Token→Concept→Output 中介”“IFP 必然优于单点冻结”“方法在不同模型普适”“这些机制早于 SFC/Circuit Tracing 从未存在”。将它们列为限制比用指标掩盖更符合证据。[E3][E5]

## 证据索引和待核查项

- [E1] `sfc_alti/topk_sae.py:26-70`，`scripts/train_topk_sae.py:135-220,261-329`；SAE 质量另见 `results/bert_topk/bert_sst2/topk_k64_x16/sae_stack_quality/stack_topk_k64_x16/summary.md`。这是前向删除误差的质量试验，不能直接推断归因误差路径。
- [E2] `sfc_alti/causal_feature_selection.py:11-47,50-135`；`sfc_alti/concept_integrated_gradients.py:56-107,110-209`；`scripts/sfc_concept_ig_workflow.py:192-335`；`results/bert_topk/bert_sst2/topk_k64_x16/concept_pipeline/v1/comparison.md` 和 `concept_ig/stage_b_gate.json`。
- [E3] `sfc_alti/attribution_graph.py:50-170,246-307,319-415,531-563`；`scripts/run_circuit_graph.py:164-261,333-380`。
- [E4] `results/bert_topk/bert_sst2/topk_k64_x16/circuit_graphs/v1/report/summary.md`、`token_comp_suff.csv`；`scripts/run_seven_methods.py:55-121`。本地表 M1–M4 另见 [E2]。
- [E5] `sfc_alti/integrated_feature_path.py:47-90,146-198,201-223,239-357`；`sfc_alti/token_sources.py:104-116`；`scripts/run_idea4_ifp.py:113-151,467-780`；079 的 `results/bert_topk/bert_sst2/topk_k64_x16/token_sources/idea4_ifp_v1/report/idea4_report.md` 及同目录 `heldout_concept_table.csv`、`heldout_confirmatory_family.csv`、`dev_ablations.csv`、`dev_completeness.csv`。**Blind set 未运行**，报告中的 `blind_check.json` 可核。
- [E6] `scripts/official_comp_suff.py:55-110`，上游 `transformer-contributions/aupc.py`，本地官方协议结果 `results/bert/bert_sst2/official_protocol/first_1000_test/`。
- [E7] `feature-circuits/README.md` 及其 `attribution.py`、`ablation.py`；`docs/MODULE_AWARE_CIRCUIT_REPORT.md:43-45`；`docs/METHODS.md:25-47`、`README.md:58-60`。后两项属于其他路线，不能作为本表算法证据。

本次未逐文件审完所有旧 Notebook、日志、历史 commit 和全部文献原文；因此“最初遇到的问题”的时间顺序仅在结果/脚本明确记录处成立。未找到已完成的误差系数扫描、误差通道预测信息分解或 blind 结果，不能把它们写作既有证据。`run_seven_methods.py` 还定义了 IMDB 复现流程，但本文结果表只审 SST-2，不外推至 IMDB。

| 候选创新点 | 实际解决的问题 | 已实现的机制 | 与已有工作的区别 | 实验证据 | 代码证据 | 证据等级 | 创新性风险 |
|---|---|---|---|---|---|---|---|
| 类条件因果概念根 | 等权内部概念不利于输入排序 | 真消融有限斜率并 L1 归一 | 概念/目标特定的组合 | M2/M3；M2/M4 有混杂 | [E2] | B | 高：概念条件归因已有先例 |
| 特征通道输入传播 | 全路径与特征路径排序不同 | 每层保留误差值、截断误差梯度 | 归因 Jacobian 约束 | M5/M6；IFull/IFP | [E3][E5] | B | 高：可能等价已有图误差规则 |
| 逐点重新冻结积分 | 单点代理的路径敏感性 | 每点重算门控和误差再平均梯度 | 对冻结代理的积分组合 | IFP/M6 原假设未通过 | [E5] | B | 高：IG 组合，完备性差 |
| 图内与输入重要性失配 | 剪枝图未必利于 Token 排序 | 比较图剪枝和未剪枝 | 初步现象而非算法 | M6/M7，宽跨度 F 负 | [E3][E4] | B | 高：阈值替代解释 |
