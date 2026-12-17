# Note 44 · 输入 Shapley 与 Comp/Suff

## 先跑当前 128 Token 样本

将 SSP44_AutoDL.zip 解压至已有的 /root/autodl-tmp/SFC-ALTI/。包里只有 44 新模块、Notebook、本文和三个既有样本清单的副本。已存在的 40、41 清单请保留原件。依赖 43 已用的项目代码、模型、SAE、IMDB train，以及项目中的 unified_margin、attribution_graph、alti_baseline 和上游 transformer-contributions。不要与 43 同卡同时测时。

1. 确认 Note 43 的 depth 阶段已完成两种表征的 D12。保留 results/ssp_scalability_43/scalability_v1 下的 plan.json、samples.json、fingerprints.json，以及 tasks/depth_p0_128_s0_{Dense,SAE}_d12.json 和 checkpoints/depth_p0_128_s0_{Dense,SAE}/layer0.pt。仅有 summary、probes 或位置分数不够。
2. 新内核打开 44，保持 RUN=False 和 STAGE="reuse43"。设置 ALTI_ROOT、IMDB_JSONL 或 SSP_IMDB_DISK，使用同一 IMDB train。默认从 /root/autodl-tmp/transformer-contributions 导入官方 ALTI 源码。缺少时先恢复该目录。确实不测 ALTI 时可以显式改 INCLUDE_ALTI=False 并更换 RUN_NAME，报告为七方法子集。
3. Run All 执行 E0，包含 GPU 计算。它用 P2 最短样本、内部各层两次排列、小规模 IG、精确输入排列完成端到端检查。E0 不需要 43 的 D12 已经完成。预检结果独立写入 preflight.json，临时检查点不保留。
4. 看到 E0 OK 后，确认 SOURCE_RUN_NAME="scalability_v1"、SOURCE_STAGE="depth"、SOURCE_KEYS=("p0_128",)、SEEDS=(0,)、DEPTH=12。将 RUN=True，重新执行参数单元以及“正式任务”和“主结果与配对差”下的代码。缺少 43 完整记录时会停止，不自动重算。
5. 下载整个 results/ssp_input_44/input_faithfulness_v1/。单次任务位于 reuse43/d12/tasks/，汇总在 reuse43/d12/summary/。仅汇总时选 STAGE="summary"、SUMMARY_STAGE="reuse43"，RUN=False 并 Run All。原始任务和指纹文件均需保留。任务完成后以校验和复用，输入排列中途断开会重算当前任务的输入评价。

## 阶段选择

| 阶段 | 输入与计算 |
|---|---|
| sanity | 仅 E0 |
| reuse43 | 只读已完成的双方 checkpoint，输入端单独估计 Shapley。允许 D2、4、6、8、10、12，须有对应的结果和 layer{12−d}.pt |
| pilot | 新算 P2 最短及 P4 最短两句的 D12，即 5、29 Token。无需 43 正式结果 |
| p2 / p4 | 新算 Note 40 对应 8 条 SST-2 样本的 D12 |
| imdb | 新算 Note 41 的 64、69、103、105 Token，共 4 条 IMDB train 压力测试 |
| panel | 新算以上 20 条的 D12。各阶段独立缓存，不要同时安排 panel 和重复子阶段 |
| summary | 仅汇总已选择阶段和深度已有的任务 |

其他可直接使用的 43 对照选项包括 SOURCE_STAGE="replay"、SOURCE_KEYS=("h4","h5")、DEPTH=4，对应 103 和 105 Token 的 L8 出口。必须明确标注为浅层传播，不能称为 D12。选择其他深度、样本或来源时保留原计划，不覆盖已冻结任务。同一输出阶段与深度的种子、样本和来源变化需换新 RUN_NAME。三个种子可设 SEEDS=(0,1,2)，reuse43 需要已有的三个对应内部信用。改动比较参数、环境或代码也需新 RUN_NAME。

## 计算协议

- Dense/SAE SSP 保留 41 raw 口径。恢复真实隐藏层玩家与 phi，检查权重、文本、Token、参考输入、玩家顺序、贡献哈希、固定类别、信用守恒和源结果完整性。新算阶段使用 Note 43 的 64/32 内部排列、初始 batch 128，无硬超时。44 的 BATCH_SIZE=16 仅作用于输入联盟和干预批次。新算阶段可能耗时很久，优先 reuse43。
- 输入玩家是内容 WordPiece。空联盟全部内容 mask，满联盟原句，保持 CLS、SEP、位置、类型和 attention mask。D12 使用 Embedding 到 L0 attention.output.LayerNorm 的真实前向，其他出口运行完整前缀，代理 g 使用冻结信用、动态 TopK 与残差投影。Direct Input SHAP 直接用真实输出 margin。三者默认各 64 次输入排列，按相同种子共享排列顺序。验证空满端点和逐排列望远镜和。输入阶段时间包含恢复与前缀校验，端到端时间加上来源传播时间。跨机器时不能把相加的时间当作同机测量。IG 与 Gradient × Input 采用共同的词嵌入准备流程，计时合报。
- 固定原始预测类别。AttnLRP_NoSAE 复用 unified_margin 的 margin 根及 mask embedding 差分，独立检查前向。Gradient × Input 采用原词嵌入乘梯度，IG 采用 mask 至原词嵌入的 64 步中点积分。ALTI 为类别无关的官方贡献 rollout。Random 默认 10 次均匀随机排列。旧实验的最佳表现不决定本实验排名。
- 独立原分类器评价。按有符号支持分数降序，负分排在正分后，必要时仍填满 k。并列按原位置，绝对值排序另报。k=ceil(内容长度×比例)，至少 1。5/10/20/30/40/50% 六档等权求均值，不加零点。重复 k 另报去重均值。Comp=原输出−删除后输出，Suff=原输出−仅保留后输出，另报 |Suff|。输出包括 margin 和目标概率。主干预为 mask。pad_id_visible 是仅将替换词改为 PAD ID、保持位置可见的敏感性分析，不是移除 attention，也没有重算 PAD 参考归因。
- 独立内部评价仅干预对应出口的 SAE 非残差玩家，按有符号信用选择 1/5/10/20%，位置与特征共同定义玩家。与等数量随机玩家对比。未选中的特征按参考端点处理。残差保持原始端点或固定为参考端点，后者移除的是残差差量。每种上下文均以该上下文的完整特征预测为基准。所有内部干预从 hook 运行真实分类尾部。内部玩家与输入 WordPiece 的比例及数值不混用。

## 阅读结果

1. mean_aopc.csv 看 mask、signed 下的八种方法。Comp 较大、绝对 Suff 较小通常较好，结合 signed Suff 检查是否过度提高目标概率。
2. paired_deltas.csv 为 SAE SSP 减每个基线，包括 AttnLRP_NoSAE。优先检查同一批文本的配对差。feature_deltas.csv 为内部高信用组减随机组，分残差上下文列出。
3. interventions.csv、sample_aopc.csv、unique_k_aopc.csv、curves.csv、删除/插入图及 seed_stability.csv 用于检查曲线、短句重复 k 和跨种子稳定性。timing_and_checks.csv 记录来源和输入计时、守恒、IG 误差、采样信息。pending.txt 标记尚未完成任务。
4. 汇总先平均随机重复，再对比例等权。配对差按原文哈希聚合种子和同源前缀，再按文本做 2000 次 Bootstrap。单条文本不提供置信区间。小样本仅供探索。当前 128 Token 是单条 IMDB 评论前缀，不能论证方法普遍优越，输入忠实性也不能替代内部干预或跨层因果验证。
