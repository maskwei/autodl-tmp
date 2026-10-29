# BERT-IMDB：复用已训练的混合 SAE

服务器 Notebook：

`/root/autodl-tmp/SFC-ALTI/notebooks/bert_imdb/09_BERT_IMDB_Reuse_Mixed_SAE.ipynb`

带输出快照：

`/root/autodl-tmp/SFC-ALTI/notebooks/bert_imdb/09_BERT_IMDB_Reuse_Mixed_SAE.executed.ipynb`

选择现有 `Python (feature-circuits uv)` 内核，运行全部单元。重复运行会附着同一后台任务；进度单元可单独刷新。`WATCH_SECONDS=60` 可短时自动刷新。后台完成后会自动保存最终带输出 Notebook。

## 只在 Jupyter 配置变量

第一段代码中可修改：

- `CHECKPOINT` / `REVISION`：目标分类器及固定版本，当前为已微调的 `textattack/bert-base-uncased-imdb` / `c70b9f391af2067f7eff69a03940218bba9b8d39`。
- `SOURCE`：已有 SAE 目录，当前为 `results/bert_sst2_mixed_sst2_imdb_yelp_wikitext2`，只读使用 12 层 checkpoint。
- `EXPERIMENT` / `OUTPUT`：新实验名与独立输出。模型或 SAE 来源改变时必须使用新输出目录。
- `STAGE`：`all`、`quality`、`baseline`、`analyze`。没有训练选项。

Notebook 会将这些实际变量冻结到新目录的 `notebook_config.json`，交给后台进程。之后的自动快照会读取同一配置，避免“Jupyter 改过变量、后台仍用硬编码默认值”的问题。新参数启动的任务把快照保存在各自输出目录的 `notebook_snapshots` 下。

## 复用的实现与必要适配

本实验的重建评价、SAE 加载、特征发现、单节点干预、SFC 节点验证、因果权重、Concept IG、官方 ALTI 以及 Comp/Suff 计算，均调用项目现有函数。没有重写这些算法，也没有训练分类器或 SAE。

新增调度/适配封装仅负责：区分 SAE 原训练模型与新的 IMDB 模型身份、以原身份校验和加载 SAE、验证跨 checkpoint 适配、指定新目录、串联阶段及保存进度。正在运行的计算没有因 Notebook 变量入口调整而重启。

工作流保持 SST2 的核心协议：

1. 对原 12 层 SAE 在 BERT-IMDB 上进行纯重建质量验证；门槛仍为解释方差 ≥ 0.7、预测保持 ≥ 0.95、CE 增加 ≤ 0.1。
2. 独立计算 BERT-IMDB 的原始 ALTI Comp/Suff。
3. 适配通过后，在 IMDB 自己的 discovery / causal-validation 分区重新选择 Layer11 / CLS / Top32，不复用 SST2 的旧特征选择或权重。
4. 沿用 SST2 的 Stage A / B、随机与激活匹配对照、积分完整性、MASK embedding 路径和数值容差。
5. 评价原始 ALTI、加权 Concept IG、无权重 Concept IG、激活匹配特征 Concept IG。SST2 分类器的历史 D2/IG 数字不混入新分类器结果；本次未增加独立的 BERT-IMDB D2 对照。

## 当前运行

本次独立目录：

`/root/autodl-tmp/SFC-ALTI/results/bert_imdb_reuse_mixed_sae_20261024_v1/`

原后台 PID：`45979`。2026-10-24 核查时，12/12 层适配质量门槛已通过；正在计算原始 ALTI，后续 SFC/IG 由后台继续执行。此处 PID 和进度是部署快照，当前状态以 Notebook 为准。

正式样本继续使用已冻结的 IMDB 官方 test 前 1000 条，排除长度超过 200 的样本后保留 371 条，不补足。Notebook 显示实际标签计数；该固定前缀的结果不能解释为类别均衡的总体评测。

主要产物：

- `status.json` / `workflow.log`：实时阶段与日志。
- `sae_transfer_quality.csv` / `sae_transfer_gate.json`：逐层适配数值及门槛。
- `original_alti_comp_suff.csv`：原始 ALTI，完成后生成。
- `all_comp_suff_comparisons.csv`：通过全部门槛后的正式方法比较。
- `sfc/imdb/analysis`：节点门槛、因果权重、逐样本 IG、正式概率曲线。
- `source_integrity_check.json`：结束时再次检查原 SAE 与历史结果未改变。

若门槛失败，将保存实际失败原因；不会自动重训、调低门槛或把缺失指标填成已有结果。

## 已完成检查

- 本地与服务器 9 项检查通过，包含源模型身份、维度、哈希、源路径保护、无训练入口、Jupyter 变量传到子进程、禁止启用 SAE 训练。
- Notebook 8 个代码单元在正式内核执行完成，0 个单元异常；重复运行实测附着原 PID。
- 实际 BERT-IMDB / 原混合 SAE 的 12 层适配评价已通过。
- 当前没有重跑原 SAE 训练或改写原 SST2 结果。后续 Comp/Suff 是否完成及其科学门槛状态以实际输出为准。
