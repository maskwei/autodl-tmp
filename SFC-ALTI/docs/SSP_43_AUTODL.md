# Note 43 · AutoDL 运行手册与实验判据

本轮仅测量计算边界。使用 SST-2 BERT、K64 ×16、attention.output.LayerNorm、固定原预测类别 margin 和全内容 mask 参考。Dense Full 按非零坐标差建玩家，SAE Full 使用两端支持并集及每位置残差，按 41 raw 逐层传播。顶层只看 CLS，内部层使用全部有效位置。每个联盟重新执行 TopK。保留所有样本和失败状态。

## 1. 上传与依赖

将下列新增文件按相对路径放入已有的 /root/autodl-tmp/SFC-ALTI。不要覆盖已有历史实验。

- notebooks/bert_sst2_circuit/43_BERT_SSP_Scalability_and_Feasibility.ipynb
- sfc_alti/ssp_scalability/ 整个目录
- docs/SSP_43_AUTODL.md

同一项目应已具备 41 使用的 sfc_alti/ssp_feasibility、ssp_propagation、TopK SAE、分类模型、数据分区、配置与 12 层权重。使用原环境，另外需要 pandas、numpy、matplotlib 和 PyTorch。使用 datasets 读取 IMDB 时需安装对应依赖。

保留 results/ssp_depth_boundary_41/long_depth_v3/ 下的 plan.json 与 s0_d4_{0,4,5}_{Dense,SAE}.json 共七份文件。上传包附带这些文件供缺失时补齐。已有记录不同应先核查，解压时只补缺失文件。首轮建议单独使用 4090 D，历史环境为 PyTorch 2.4.1+cu121。不同机器需要单独报告。当前实现拒绝跨环境拼接，换 GPU 型号或软件环境请另起 RUN_NAME。

IMDB 读取依次采用参数 IMDB_JSONL（每行含 text、label 的官方 train）、环境变量 SSP_IMDB_DISK（save_to_disk 目录）、datasets 的 imdb/train。最后一种可能联网。优先使用与 41 相同的本地数据版本。恢复 103 和 105 Token 样本时按文本哈希与标签核对，保留历史 ID。数据行位置变化会提示。41 未保存 Token ID 和参考 ID 的独立哈希，43 首次用原编码器和原始 tokenizer 交叉核验后冻结，不能追溯验证 41 未保存的 ID。

## 2. 首轮操作

1. 打开 43，新内核。参数单元填写 IMDB 来源。保留 RUN=False、STAGE="replay"、RUN_NAME="scalability_v1"。Run All。
2. 即使关闭 RUN，E0 也会占用 GPU。预检依次检查模型哈希与样本、29 Token 双方法 2 次排列 smoke、29 Token D4 原预算历史回放、D2/D4/D6 小排列前缀对照、层级恢复及 L10 第一排列后模拟中断。确认 smoke、history、prefix 三项均为 OK。若排列恢复比对失败，程序提示只使用层级恢复。其余预检异常请停止，保留 traceback。不得放宽断言。
3. 将参数单元改为 RUN=True、STAGE="first"。运行第 2 号参数单元和第 8 到 16 号单元，无需重复加载。first 先跑 103 Dense、103 SAE、105 SAE、105 Dense，再按 128、192、256、384、512 顺序探测。只复测可选 replay，随后选 probe 会复用已完成的复测。
4. 两小时起点是执行第 1 号单元时。最后 600 秒留作汇总。启动前按估价决定是否延后，已运行任务没有 600 秒或两小时硬中断，实际可能超过租期。剩余时间明显不足时不要启动新任务。估算低于实测时尤其注意服务器到期。
5. 若需要停止，优先用 Jupyter 中断，保留结果目录。在同一环境新内核重做 E0，保持 RUN_NAME、配置、样本、代码和 RESUME=True。不能并发写同一结果目录。强制关机无法记录最后一次未提交排列的耗时。已完成排列和层使用原子快照恢复。有效时间不包含离线间隔。
6. 下载整个 results/ssp_scalability_43/scalability_v1/。如传输受限，分析至少需要 plan.json、environment.json、fingerprints.json、samples.json、preflight、replay、tasks、probes、profiles、summary、figures 与 report.md 中已经产生的项目。服务器保留 checkpoints 用于续跑。只汇总时 STAGE="summary" 并 Run All，不加载模型、不做 E0。

## 3. 可切换阶段

| STAGE | 运行范围 |
|---|---|
| preflight | 仅 E0 |
| replay | 固定四条无超时归因 |
| first / probe | 先补齐 replay，再做 2/1/1 排列探测 |
| refine | 额外测 L8、L7，预测相对误差中位数超过 30% 时优先执行 |
| length | 一条评论独立运行 D4，候选长度为 32、64、96、128、160、192、256、320、384、448、512 |
| depth | 同一评论在主网格共享传播前缀 |
| auto | 先复测与测算，再调度长度、深度。优先选择预测可承受的任务 |
| formal | 冻结六条长评论，正负各三条，主网格的完整配对 |
| natural | 独立自然长度评论，每组目标正负各两条，缺失记入 samples.json |
| profile | 需 PROFILE=True，独立同步计时，64、128、256、512，128 加测至 L6 |
| summary | 从已保存记录重新生成表图 |

- LENGTHS 仅选择本轮要调度的任务。主网格请设为 (64,128,192,256,384,512)。第一轮默认为 (128,192,256,384,512)。复测不受 LENGTHS 影响。长评论前缀在内容 WordPiece 层切到 N−2，再加 CLS、SEP。模型与分词器真实上限均需满足，独立构造输入，不改训练配置。自然评论按目标组选择，实际长度独立报告。
- DEPTHS 选择共享传播最深出口。先用 (2,) 探路，之后切回 (2,4,6,8,10,12)。更深出口沿用已完成快照。中间偶数深度一并保存。SHARED_PREFIX=False 只测该网格最深 D12，独立 D4 请用 length。
- 完成第一轮后检查 summary/runtime_predictions.csv、prediction_errors.csv 与 pending_tasks.csv。预测表给出 0.75、1、1.5 倍调度情景和 GPU 小时，不能解释成统计置信区间。若任务估算超过整个会话，需要按真实租期增大 SESSION_TARGET_SEC 或先测浅层。不要把同一前缀的多次累计时间相加。
- 改动种子、排列协议、初始 batch、预算、共享方式、权重、代码或冻结数据时使用新 RUN_NAME。种子索引 0 是复测固定选择。其余任务采用 SEEDS。顶层 seed=1043+s，内部为 42+s+10000*(10−layer)。
- 只运行一个写入进程。已完成任务经指纹和校验和验证后复用。数值、资产或恢复异常先排查。采样器按 128→64→32→16→8→4→2→1 回退。只有采样器耗尽链才列为 oom。其他异常单列。共同固定批次结果见 common_batch_pairs.csv。若 common_batch_rerun.csv 有记录，按 common_batch 分组，用新的 RUN_NAME 和对应 BATCH_SIZE 重跑同样阶段、长度与深度。E0 历史回放始终保持 128。不同初始 batch 的计时分开报告。

## 4. 解释与验收

- E0 比较 FP64 增量重构 atol=2e−5、rtol=1e−5，守恒、端点和逐排列望远镜误差至多 1e−3。29 Token 历史位置分数、删除效应、MAE 按 atol=1e−5、rtol=1e−4 对照。共享前缀与恢复按玩家清单、逐排列摘要、端点、贡献哈希和状态数对照。
- 43 每次将一条预生成排列交给原流式采样器，复用同一层两个端点，以 FP64 在线均值累计。连续和恢复都使用同一 CPU 生成器序列。每层 n>1 时实际成功前向状态为 2+P(n−1)。封装和同步开销与 41 有差异，正式速度对比仅使用 43 同机配对。每层保存信用、位置和特征 ID、玩家类型、排列摘要与累计时间。长度至少 256 时在排列恢复验证通过后保存 RNG、信用均值和完成数。
- 有效归因时间包含编码和双端前向、玩家、采样、代理构造和位置汇总。写盘、恢复、评价分列。断点恢复的有效时间与实际租卡总开销不同。attempt 文件记录中断及可观察的丢弃时间。普通统计与 profile 分开。profile 的 Other 是剩余值，GPU 事件和同步墙钟计时可能存在差异。
- E1 验收需四次完成记录，或能解释中断的证据。保留真实完成时间、MAE、真实删除尺度、NMAE 和插入误差。未完成任务无质量分。E2 探测绝不进入预算覆盖率。E3 比较随长度的绝对时间差与配对速度比。E4 对比 64、128 的独立 D4 和共享 D4。每个深度沿用同一评论，不能视作独立重复。
- E5 主预算 3600 秒，另报 60、180、600、1800、7200、14400 秒。阶段分母是该阶段冻结的整个计划，LENGTHS 的子集不会改变分母。中断时只有观测下界达到预算才认定未按期完成。未运行、证据不足、普通错误保留未知。类别为 both、SAE、Dense、neither、unknown。观察最大值仅表示至少一个已验证的成功实例。扩展率分母可能为零时不报。正式配对统计按原评论做 2000 次 Bootstrap。缺失任务的速度与质量不插补。
- 图 1–6 来自正式测量，图 7 要有 profile，图 8–9 报告预算与未知项，图 10 需要同文本、同长度、同方法的预测与实测。缺失数据不会绘制伪造曲线。
- H1 检查玩家与联盟压缩，H2 比较配对耗时，H3/H4 分别检验绝对与相对收益随长度的变化，H5 看深度，H6 看可行域，H7 看编码与构造开销。TopK 阈值并列可能保留多于 K 个特征，按实际玩家数分析。不得将加速等同于渐近复杂度降阶、Dense 数学不可计算或归因等价。

## 5. 后续研究入口

首轮后用实测更新第二轮队列。优先 128 D4、192/256 D4、128 D12、384/512 D2、256 D12、极长文本深层，最后进行多评论验证。若 Note 42 修改 raw 传播，另起版本复测 103、105、128、256。Note 44 将输入前缀接到代理，使用原模型做 Comp/Suff 与独立内部特征干预。Note 45 按可用权重消融稀疏度，Note 46 在独立验证集冻结质量要求再比较等排列、等时间和等质量，Note 47 按同分布、跨域、独立任务、跨模型依次验证。上述阶段均不随 43 自动启动。
