# Note 45 | Fast SSP 第二版 AutoDL 说明

本地只完成源码修改和静态核对。尚无服务器测试、质量、耗时或显存结果。4 小时为含基线的工程目标。

## 上传与依赖

在 /root/autodl-tmp/SFC-ALTI 下按相对路径放置包内文件。若已有同名在改文件先保留副本。包内包含 sfc_alti/ssp_fast/ 全部十个模块、tests/test_ssp_fast.py、scripts/generate_note45_notebook.py、notebooks/bert_sst2_circuit/45_BERT_Fast_SSP_Test1000.ipynb 和两份文档。使用现成 Notebook 即可。保留原项目其余文件和依赖，不要用压缩包替换整个项目。

服务器需要与 Note 43/44 相同的 BERT、12 个 K64×16 SAE、旧代码及 41 的 plan.json。准备 cache/datasets/glue/sst2 下各一份 glue-validation.arrow、glue-test.arrow 和 /root/autodl-tmp/transformer-contributions。local 需要 43 的 scalability_v1 原始 fingerprints、plan、samples、p0_128 两份 D12 任务和 layer0.pt，另需 SAE 的 layer10/9/7/6.pt。沿用 44 的 IMDB train 缓存或 SSP_IMDB_DISK。不会重算 43 断点。

## 首轮

先在服务器终端运行以下命令。不要在本地执行。

```bash
cd /root/autodl-tmp/SFC-ALTI
python -m pytest -q tests/test_ssp_fast.py
```

通过后打开 45 Notebook。每次修改设置格后重新运行设置格、执行格，或从头运行当前 Notebook。RUN=False 仅返回 disabled。运行阶段都需要 RUN=True。保持 RUN_NAME="fast_ssp_v2"，代码、模型、科学配置或环境变化应换新名称并重启内核。禁止并发写同一实验。

| 次序 | STAGE | 操作和停止条件 |
|---|---|---|
| 1 | exact | CPU 枚举 0/1/2/8/12/16 玩家并检查真实采样内核。真值断言失败立即停止。 |
| 2 | preflight | 验证资产、冻结分层 validation 32 句，在最短句跑基线、M2_B128_GRAD_COMP 的 D12 和双协议。异常停止。历史样本 0 评价记录可用时复核官方适配器，缺少时标记 missing_history，基线均重新计算。 |
| 3 | local | 先用下方精简组合，确认 L9、L6 的独立验证误差、排名、估计波动与耗时。可追加其他方法。若明显失真，保留结果先排查。 |
| 4 | pilot | EXPAND=False 先跑 4 句。每句一份基线、原版 P32、候选三种子，前两句额外一份 P32。换候选可复用对照。查看 paired.csv、internal.csv、report.json 的 comparison 以及 layers.csv。 |
| 5 | pilot | 只对审过的入围候选设 EXPAND=True，补 28 句，每句候选一个种子及基线。 |
| 6 | freeze | 先保留 APPROVE=False，生成预测和质量报告。质量未审核时不批准。 |
| 7 | test1000 | 正式批准后单独开启 CONFIRM_FULL=True。仅读取冻结方法和必要基线。 |
| 任意已存在结果 | summary | SUMMARY_STAGE 取 pilot 或 test1000。保留相同设置，按已有逐句文件重建表格，不加载模型。 |

首轮 local 可缩小为以下组合，节省 128 Token 上重复 P32 的时间。P32 参照直接读取 Note 43。需要重测 P32 时再加入 M0_P32。

```python
LOCAL_METHODS = ("M0_P2_ANTI", "M1_GRAD", "M2_B512_NONE_COMP", "M2_B512_GRAD_COMP")
CANDIDATE = "M0_P2_ANTI"
```

默认 DEFAULT_LOCAL_METHODS 还含 P1、独立 P2/P4、正反 P4、P32、IG4 及其他 B512 对照。M2 方法名为 M2_B{128|512|2048}_{NONE|GRAD|IG4}_{IND|COMP}。切换候选后要先有对应的 local 校准。B 不含两个端点，512 互补为 256 对。M1 记录真实守恒缺口，不强制缩放。

## 审核和正式运行

freeze 在 pilot 全部完成后读取 test 前 1000 行的文本和长度，不用标签或测试表现调参。按验证长度线性插值，范围外取边界值。估计包含一次加载、预热、主方法和重新计算的基线。未包含所有磁盘、汇总、多会话重启和未知长尾开销。4 小时对应 14.4 秒/句，2 和 8 小时对应 7.2、28.8 秒/句。

在 FastConfig 中填写审核后的 max_comp_abs_delta、max_suff_abs_delta、min_input_spearman、max_relative_l2。前两项为前四句候选各重复与原版首种子间官方指标绝对差的均值，第三项为相同配对的内容词片 Spearman 均值，第四项为 L9/L6 两层中较大的跨种子平均特征相对 L2。排名无定义会拦截。另看原版自身波动、其余 28 句与基线差异和内部曲线，不能仅依据自动阈值。通过后设置 TESTS_PASSED=True、APPROVE=True 重跑 freeze。正式清单不可覆盖。随后关闭 APPROVE，保持相同阈值，切换 test1000 并显式确认。测试结果出来后不得回调候选。

## 命令行无人值守运行（可选，替代 Notebook 手动逐格点按）

如果不想在 Jupyter 里逐阶段盯着运行，可以使用 `scripts/run_ssp_fast.py` 配合 `tmux` 或 `nohup` 在服务器后台自动推进，同时保留所有安全门禁（默认 `--run` 关闭、不会自动批准 `freeze`、不会自动解锁 `test1000`）：

1. **自动跑完开发期前置流程（`pytest` → `exact` → `preflight` → `local` → `pilot`）**，并在需要人工审核处自动停下：

```bash
cd /root/autodl-tmp/SFC-ALTI
nohup python scripts/run_ssp_fast.py \
  --stage dev-pipeline \
  --run \
  --run-name fast_ssp_v2 \
  --local-methods M0_P2_ANTI M1_GRAD M2_B512_NONE_COMP M2_B512_GRAD_COMP \
  --candidate M0_P2_ANTI \
  --auto-resume \
  > logs/ssp_fast_dev.log 2>&1 &
```

- 上述命令默认先跑 `pilot` 前 4 句；确认前 4 句没问题后，加 `--expand` 跑完余下 28 句并自动生成未批准的 `freeze` 预测与质量报告：

```bash
python scripts/run_ssp_fast.py --stage pilot --run --run-name fast_ssp_v2 --candidate M0_P2_ANTI --expand --auto-resume
python scripts/run_ssp_fast.py --stage freeze --run --run-name fast_ssp_v2 --candidate M0_P2_ANTI
```

2. **人工审核通过后，命令行批准 `freeze` 并无人值守跑完 `test1000`**（会自动跨 2 小时会话断点续跑，需确保 `freeze` 与 `test1000` 传入完全一致的 4 个阈值和 `--target-hours`）：

```bash
python scripts/run_ssp_fast.py --stage freeze --run --run-name fast_ssp_v2 \
  --candidate M0_P2_ANTI --tests-passed --approve \
  --target-hours 4.0 --max-comp-abs-delta <阈值> --max-suff-abs-delta <阈值> \
  --min-input-spearman <阈值> --max-relative-l2 <阈值>

nohup python scripts/run_ssp_fast.py --stage test1000 --run --confirm-full \
  --run-name fast_ssp_v2 --auto-resume \
  --target-hours 4.0 --max-comp-abs-delta <阈值> --max-suff-abs-delta <阈值> \
  --min-input-spearman <阈值> --max-relative-l2 <阈值> \
  > logs/ssp_fast_test1000.log 2>&1 &
```

## 恢复与下载

默认每会话 7200 秒，预留 600 秒，只限制启动下一任务。paused 时原配置重跑。中断按方法、句子、种子重做未完成项，local 按层、方法、种子恢复。精确枚举与 local 公共验证会重做。OOM 可缩批，若失败看 failures/，不要删除失败记录。代码或指纹冲突需要新 RUN_NAME。每次会话耗时另存 sessions/，最后一次可重跑 summary 纳入最新会话。

建议下载 results/ssp_fast_45/fast_ssp_v2/ 全目录。最小复核集包括 fingerprint.json、两个 panel、exact 和 preflight、local/result.json 和 verified 文件、freeze、各阶段 failures、sessions、summary/<候选>/ 及问题句 tasks。断点续跑必须保留服务器 tasks。逐句表按句内种子和随机重复平均，paired.csv 是候选减对照、共同样本数与按句 bootstrap 2000 次的 95% 区间。少量样本仅作诊断。

官方协议复用 wf.official_evaluate，去掉 CLS/SEP 后按有符号得分降序，向上取整，实际删除词片。1/5/10/20/50% 五档采用原评价器的累计最小删除概率和累计最大保留概率，按原 Notebook 以原预测概率为基准将五个差求和除以 6。Comp 越大越好，Suff 保留符号。Note 44 的 MASK 保持长度，5/10/20/30/40/50% 六档等权，分别报告 margin 和概率、有符号 Suff 与逐档绝对 Suff。不要把两套数值混排。输入评价不能证明内部特征构成因果电路。
