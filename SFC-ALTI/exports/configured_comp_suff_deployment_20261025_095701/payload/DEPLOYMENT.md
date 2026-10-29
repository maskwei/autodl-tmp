# BERT Comp/Suff 统一入口：部署与使用

本次仅部署、CPU 检查和已有 SST2 结果回归。没有启动 GPU Smoke Test、IMDB attribution、正式 Comp/Suff、SAE 训练或等待 GPU 的后台进程。

## 打开与运行

服务器：`/root/autodl-tmp/SFC-ALTI/notebooks/bert_imdb/11_BERT_IMDB_Comp_Suff.ipynb`

选择 **Python (feature-circuits uv)** 内核。**第 1 个单元格就是配置单元格**；切换数据集、模型、SAE 或 Concept Top-K 只改这一格，其余单元格按顺序执行。同一文件继续用于 SST2、IMDB、Yelp，不需要另建 Python 文件。

保存的默认值为 `RUN_STAGE='inspect'`。它检查当前输入并显示缺项，不使用 GPU。输入补齐后改为 `smoke`，再改为 `all`；`all` 本身也会先执行校准样本上的 Smoke Test。失败以非零退出码返回，Notebook 会抛出异常。

当前 **不能仅靠获得 GPU 就直接完成 IMDB 正式实验**：固定样本与有效选参结果还缺失，详见下面盘点。没有自动新抽样、选一个失败的 K 或放宽门槛。

## 文件盘点（2026-10-25，079 服务器只读核实）

以下路径均相对于 `/root/autodl-tmp/SFC-ALTI/`；ALTI 单独标绝对路径。

| 已有文件/路径 | 功能 | 可复用状态 |
|---|---|---|
| `scripts/official_comp_suff.py` | 调用原 `aupc.py`、Original ALTI、正式五项概率差除以 6 | 直接调用，不改数学定义 |
| `scripts/sfc_concept_ig_workflow.py::official_evaluate` | 单样本官方评价，支持数据集标签 | 直接调用 |
| `sfc_alti/concept_integrated_gradients.py` | signed Token→Concept IG、原 secant 因果权重、矩阵检查 | 直接调用，未修改 |
| `sfc_alti/causal_feature_selection.py` | 真实干预与候选选择方法 | 保留；本次不重新扫描 |
| `sfc_alti/train_sae.py::load_sae` | 原 ReLU-L1 AutoEncoder 加载 | 直接调用；没有训练操作 |
| `sfc_alti/io_utils.py::bootstrap_ci` | 原样本级 Bootstrap | 复用原函数；paired 使用逐样本差值 |
| `results/bert_sst2_mixed_sst2_imdb_yelp_wikitext2/sfc/sst2/analysis/` | 混合 SAE 的 SST2 冻结配置与正式 n=1000 结果 | 正式方法依据和回归对照 |
| 同一结果目录的 `sfc/historical_clean_sst2/analysis/` | 原 SAE 在相同干净 discovery/causal 数据上的正式 n=1000 结果 | 使用修正版，优先于早期 0.342182 结果 |
| `results/bert_sst2/checkpoints/layer_XX_attention_output_ln/` | 原 SST2 ReLU-L1 SAE，各层训练信息和 `best.pt` | 可用于 SST2；不能冒充 IMDB 原 SAE |
| `results/bert_sst2_mixed_sst2_imdb_yelp_wikitext2/checkpoints/layer_XX_attention_output_ln/` | 12 层混合数据 ReLU-L1 SAE | 可复用，不重训 |
| `cache/huggingface/hub/models--textattack--bert-base-uncased-imdb/snapshots/c70b9f391af2067f7eff69a03940218bba9b8d39/` | IMDB 分类器与 tokenizer | 实际缓存存在 |
| `results/bert_imdb_reuse_mixed_sae_20261024_v1/data_partitions.json` | 已验证的旧 IMDB 划分 | 校准 128、测试 371；测试全为负类，不替代所述 300/1000 条 |
| `results/bert_imdb_reuse_mixed_sae_20261024_v1/sfc/imdb/` | 混合 SAE 在 IMDB 分类器上的 discovery、干预和失败节点验证 | 可查阅/复用来源，不能标成通过 |
| `results/bert_imdb_reuse_mixed_sae_c1024_ksearch_20261024_v2/search/` | C1024、K=32/64/128/256 的扫描与冻结确认记录 | 四组原门槛均失败，`selected_k=null`；不自动重扫或取最大 K |
| `/root/autodl-tmp/transformer-contributions/` | 原 ALTI 代码与官方 `aupc.py` | 已找到并复用 |
| `/root/transformer-contributions/` | 任务列出的另一个可能路径 | 本机不存在 |
| `notebooks/bert_imdb/11_BERT_IMDB_Comp_Suff.ipynb` | 前一版探索性评价入口 | 服务器原先没有此文件；本地旧版已备份，新版统一部署到此路径 |
| IMDB 原 SAE、其独立候选/因果效应/权重 | 三方法中的原 SAE 分支 | 在本次检查的服务器目录中未找到，不套用 SST2 Feature ID |
| 所述固定 300 校准 / 1000 测试 IDs | 新正式评价数据 | 未找到，未随机生成替代 |

`server_inventory_20261025.json` 保存了原始只读盘点。还扫描了非标准 checkpoint 目录；额外找到的是 synthetic/tiny-BERT 及早期 SST2 Layer0 试验，未发现 IMDB 原 SAE。

## 配置含义

- `SAE_ARCHITECTURE='relu_l1'`：按实际 AutoEncoder / StandardTrainer 加载。没有 BatchTopK 激活规则或 `SAE_ACTIVATION_TOPK`。
- `SAE_LAYERS=list(range(12))`：逐层检查可用 SAE 的 hook、输入输出维度、state keys、Expansion、L1 和归一化。训练超参数只读 completion / checkpoint。当前检查到的训练记录为维度 768、字典 49152、Expansion 64、L1=0.1，均为文件读数而非新默认值。
- `CONCEPT_TOPK=None`：读取通过的校准选择决策或正式冻结配置；`selected_k=null` 不能推断成 K32 或 K256。
- `CONCEPT_SELECTION_CONFIG`：两套 SAE 可分别提供 `scope`、`identity_path`、`profile_path`、`candidate_pool_path`、`causal_effect_path`、`weights_path`、`fixed_samples_path`、`selection_decision_path`、`gate_paths`。路径值可以是字典；`both` 下不接受一个共享特征文件。整数 K 可同时指定两分支的数量，特征身份与校准选择决策仍各自独立校验；也可分别指定 K 字典。
- 当前正式 Token→Concept 数值实现是 **Layer11 / CLS**。`SAE_LAYERS` 的 12 层检查不表示将 12 层 attribution 混合。实际 Concept 层从每套冻结配置读取；其他单层可使用已验证冻结权重，现有权重拟合器仅支持其原 Layer11 定义；没有新增跨层加权算法。
- 固定 ID 文件支持有序 `sample_ids` / `ids` JSON，也支持含 `sample_id,text,label` 的完整保存行。若是整数 ID，必须能在 `DATA_PATH` 中唯一定位。校准和测试同时查 ID 与文本重叠。正式样本数不足、长度超过 200 或三方法不对齐均会停止，不做补抽样或改截断。
- `BATCH_SIZE` 只控制原 Captum IG 的 internal batch。正式 aupc 仍按其原逐样本实现执行，不为长文本改变排序、预算或概率曲线。

切换 SST2：只把 `DATASET='sst2'`，并清空之前给 IMDB 的手动覆盖；`MODEL_NAME`、模型/数据和 SAE 分支随后自动从实际 manifest/冻结文件解析。切换 Yelp 同理；如果没有该目标分类器及其独立特征来源，检查阶段会列出需填的路径，不会借用 SST2 分类器结果。

## 阶段与结果

`inspect` 不导入 Torch，不加载模型；`causal` 读取已有干预并复用/拟合原 signed 权重；`smoke` 检查真实模型加载、ReLU-L1、IG 梯度、矩阵、三方法归因形状与单样本评价；`attribution`、`evaluation`、`report` 分开运行；`all` 依次补齐，已完成结果可在 CPU 重新汇总。

输出为 `results/configured_comp_suff/<dataset>/<sae_mode>/<run_id-or-config-hash>/`。保存完整配置/代码与模型输入哈希、固定顺序 IDs、各层 SAE 元信息、每样本 Token 归因、各 SAE 独立因果权重和 Concept IG 矩阵、每预算概率/Comp/Suff、均值及配对 CI CSV、曲线/对比图、日志和 Markdown 报告。相同配置复用校验过的缓存；改身份或文件内容必须换输出。

Comp/Suff 完全调用原 ALTI 评价器：固定原预测类、WordPiece 有符号稳定排序、CLS/SEP 规则、`ceil` 的 1/5/10/20/50% 删除/保留、原概率 envelope、五个概率差除以 6。**Suff 曲线第 0 项是空内容输入；Suff 概率差的基准仍是原输入概率（Comp 第 0 项）**，不能误用空输入概率作基准。

当前 SST2 正式来源：ALTI 0.2825992595 / 0.0498573545；原 SAE 0.3422408539 / 0.0296225278；混合 SAE 0.3461936429 / 0.0296559976。配对 CI 均沿用原 1000 次 Bootstrap；混合减原 SAE 的两项 CI 含零。跨数据集图只比较各数据集内相对 ALTI 的变化。

本次 CPU 验证覆盖配置/缓存保护、NaN、样本隔离/顺序、Suff 基准和 Notebook 结构，以及 **真实已保存 SST2 n=1000 的三方法均值与配对 Bootstrap 回归**。这不代表运行了新的 SST2/IMDB 实验。GPU 模型加载、Smoke Test、IMDB 正式结果与正式图均尚未执行。

## 本次新增/修改与保留

- 新增 `scripts/configured_comp_suff.py`：统一配置、自动盘点、阶段、缓存、三方法统计与报告，调用已有数值函数。
- 整理 `notebooks/bert_imdb/11_BERT_IMDB_Comp_Suff.ipynb`：仅首格配置，后续调用脚本、显示日志/当前运行结果；无运行时 Python 源文件生成。
- 新增 `configs/configured_comp_suff_sst2_reference.json`：从实际 SST2 逐样本结果生成的可追溯参考，非手填结果。
- `formal_eval_deployment/`：本地盘点、旧 Notebook 备份、CPU 回归/预览和交付说明；服务器证据保存到独立 `exports/configured_comp_suff_deployment_*/`。
- 现有数值源码、checkpoints、冻结门槛、SST2/IMDB 历史产物原位保留。部署脚本备份已有目标文件并校验原结果目录元信息未变化。
