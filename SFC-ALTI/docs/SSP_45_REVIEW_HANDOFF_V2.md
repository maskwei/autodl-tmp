# Note 45 第二版复审索引

本版覆盖原审核中的七类阻断和四类质量问题。状态为已修改、待 AutoDL 执行验证。原始审核及第一版交接稿仅供追溯。未执行本地 Python、测试、Notebook、模型或远程操作。

## 阻断问题定位

| 原审核 | 代码定位 | 复核方式 |
|---|---|---|
| P0-1 | scripts/generate_note45_notebook.py 第 5 行起，实际 ipynb 的 ssp45-1、3、5 | 完整字符串保存换行，向上找根。服务器 test_notebook_code 对实际代码格逐格解析。 |
| P0-2 | stages.py 第 77 行 execute、第 200 行 _batch、第 238 行 _summary、第 257 行 _freeze | pilot 首四句、后 28 句、候选证据与只读正式计划分开。test_real_schedule_and_resume 检查任务数。 |
| P0-3 | stages.py 第 17–66 行、第 77–130 行 | RUN 默认关闭，批准需质量、预算、服务器测试人工确认，清单绑定配置、开发证据和两套样本摘要。test_disabled_and_bad_approval、test_approved_only_with_matching_inputs 和 test_checkpoint_identity。 |
| P0-4 | calibration.py 第 14–46 行、estimators.py 第 61–150 行 | 真值取 i 加交互平分。虚玩家为 0，空表博弈返回空向量。测试包含可解析交互、虚玩家、M=0/1/2 和真实抽样内核。 |
| P0-5 | calibration.py 第 76 行 local_checks | 经 sources.existing 验证原 D12 记录，截取对应历史层前缀供 sources.restore 逐层核对，复用原 Journal token、manifest、phi_hash、位置、类型。只读 L10→9 和 L7→6。 |
| P0-6 | sampling.py 第 194 行 grad_proxy | 参考至原端点的中点或四段中点，按 positions 聚合向量点积。test_player_positions_and_midpoint 覆盖跨位置、同一位置多玩家及非线性。 |
| P0-7 | sampling.py 第 101–191 行 run_m2 | 使用张量有限值检查，重构空满并校验，M=0/1 免采样。test_kernel、test_sampler_resume_and_oom。 |

## 质量和成本

- local.py 第 31 行 estimate 调用历史排列内核，P2/P4 反向配对由 ssp_feasibility/shapley.py 第 141–151 行生成。顶层固定 64。M1 记录原始缺口，下一层端点跟随实际信用总和，禁止宣称其满足原始 margin 守恒。
- sampling.py 第 42–100 行给出 q、固定分块随机流和按位置打包的矩阵乘法，避免按联盟逐个重构。第 150–191 行使用非端点预算，补集使用自身大小，成对平均后累加一阶和二阶矩。实际状态、失败尝试、端点、代理反向、估计器时间分列。GPU 浮点随机键排序近似均匀，缩批不改变抽样块，浮点前向仍可能有微小差异。
- calibration.py 第 48 行起固定 256 个独立评价联盟，另按增量范数挑八个玩家做真实条件子游戏，其他玩家固定参考。P32 有采样噪声，不能视作真实特征值。local 的 fit 是信用所诱导的加性预测误差。针对整个局部博弈的理论无偏性不自动扩展至逐层传播。
- pipeline.py 第 19 行 panel 从 Arrow 只读 sentence。第 58 行 propagate 连续执行 L11 到 L0，复用原动态 TopK 和逐位置残差投影。第 148 行 one 调用 games.proxy 和 games.shapley 回到真实输入，再调第 118 行 official 和 evaluation.evaluate_tokens。前四句另做内部干预，0% 由相同上下文的 100% 空满结果互换得到。test_d12_credit_chain 是调度模拟，真实模型由 preflight 验证。
- pipeline.py 第 80 行 historical 复现 orth_sae_attribution.row_scores 的 AttnLRP_full_mask__margin 分支。另算 unified_margin 的 AttnLRP_NoSAE，不假设二者相等。基线重新计算，不依赖历史均值。第 127 行 protocol_check 只在旧分数及评价同时可用时做固定协议回归。缺失会显式记录。
- report.py 第 36 行 paired 按句内重复平均、再句间配对，导出主表、分档曲线、逐层成本和内部结果。comparison 对照原版首种子。forecast 用开发集按长度估算。stages.py 第 169 行 _job 负责原子保存、校验与恢复，超预算时停在下一个任务之前。OOM 发生时 M2 可单独缩批，端到端任务可整句重试。资产、内部干预或公共验证持续 OOM 时保留错误并停止。
- 测试入口、上传清单、默认参数、手动确认和下载目录见 SSP_45_AUTODL.md。不能从本次静态核对推出速度、四小时可行性或 Comp/Suff 改善。

## 文献借鉴

共享评价参考 [SVARM](https://doi.org/10.1609/aaai.v38i12.29225)，局部梯度参考 [Sparse Feature Circuits](https://arxiv.org/abs/2403.19647)，线性残差校正参考 [Regression-adjusted MC](https://arxiv.org/abs/2506.11849)，大小分布参考 [Adalina](https://github.com/watml/adalina/blob/main/estimators/Adalina.py)，互补对参考 [OddSHAP](https://proceedings.mlr.press/v306/fumagalli26a.html)。M2 是项目组合估计器，未实现自适应停止或高阶回归。
