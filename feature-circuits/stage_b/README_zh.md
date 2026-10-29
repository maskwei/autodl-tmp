# 阶段 B：Simple Agreement 单 SAE 特征验证

仅新增独立脚本，不训练模型/SAE，不执行电路发现，不重跑阶段 A。

本次实际服务器：AutoDL SSH 别名 `autodl-cqa1-079`，仓库
`/root/autodl-tmp/feature-circuits`，既有环境
`/root/autodl-tmp/envs/feature-circuits/bin/python`。

## 重现命令

在服务器终端执行。沿用已安装环境和离线缓存，无需 pip 安装或升级。
每次完整运行使用新的输出目录；代码拒绝覆盖以前的结果。

```bash
cd /root/autodl-tmp/feature-circuits
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
OUT="$PWD/results/stage_b_simple_$(date -u +%Y%m%dT%H%M%SZ)"

"$PY" -m compileall -q stage_b
"$PY" -m unittest discover -s stage_b -p test_protocol.py -v

# CPU：资源哈希、原始节点检查、导出候选、数据独立性、协议冻结
"$PY" stage_b/run.py prepare --output "$OUT" \
  --circuit "$PWD/circuits/pythia-70m-deduped_simple_train_n100_aggnone_node0.2.pt" \
  --hf-home /root/autodl-tmp/.cache/huggingface \
  --seed 20261017 --batch-size 16

# GPU：校准对照；全部 Hook 的 No-op；原 SFC 函数核对；5 特征/12 样本
"$PY" stage_b/run.py smoke --output "$OUT"

# GPU：先完成全部 Top-20，再执行两个对照组；100 个新样本
"$PY" stage_b/run.py evaluate --output "$OUT"

# CPU：冻结评价集的选择决定，此前不推理确认样本
"$PY" stage_b/run.py development --output "$OUT"

# GPU：100 个主语互斥的独立确认样本；评价决定和参数不能更改
"$PY" stage_b/run.py confirm --output "$OUT"

# CPU：汇总、配对统计、图表、通过/未通过清单与报告
"$PY" stage_b/run.py analyze --output "$OUT"
```

如果某一阶段失败，检查该目录的 `execution.jsonl`。先定位问题；保留失败
目录。代码不会把部分结果标为通过，也不会用模拟输出补足推理。
需要修复后重新开始时，仍使用同一种子/科学参数，但创建新目录并记录原因。
不得查看确认结果后改阈值、基准、匹配规则或候选。

## 实际资源结构

原图 11 电路的键为 `examples`、`nodes`、`edges`；19 个 SAE 子模块的
`SparseAct.act` 为 `[2, 32768]`，`resc` 为 `[2, 1]`。排名只读取 `act`。
完整身份为 `submodule|layer=...|pos=...|feature=...`。
层号、位置和特征编号沿用仓库的零起始索引；本次位置 1 为主语 Token。

模型为 `EleutherAI/pythia-70m-deduped`，本次缓存 revision 为
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`。SAE 使用仓库的真实
`dictionary_loading_utils.load_saes_and_submodules` 与 `Submodule`，不手写
替代 Hook。服务器实际使用 nnsight 0.3.7 / PyTorch 2.4.1+cu121。

## 为什么不用原 simple_test 作新测试

480 条原训练行与 120 条原测试行均由同一批 20 个主语词对组合而成，全部
20 对重叠。它们还含两个数方向与四种答案词对；按 JSON 行随机划分会产生
输入泄漏并夸大有效样本量。脚本排除原训练和测试的全部主语，使用
`lexicon.py` 中预先列出的可数名词及其真实单复数词形构造新语言刺激。

新刺激只按分词边界和词形筛选，**不**按模型输出、正确率或消融效应筛选。
每个新词对有单数和复数两个方向；校准 24 对/48 行、调试 6 对/12 行、
评价 50 对/100 行、确认 50 对/100 行，各组主语互斥。统计按词对聚类，
不是把 100 行宣称为 100 个独立主语。词表包含人、动物和物体；报告需保留
这一词汇分布差异。真实模型推理结果与作者构造的语言刺激必须区分。

## 干预与选择

主指标为 `correct logit - incorrect logit`，效应为 `original - intervened`。
默认固定校准 patch 激活均值替换，并增加逐样本反事实替换。直接使用
`x' = x + (replacement - f_i) * decoder_column`，只改一个位置/坐标，保留
原 clean 重建残差。这是 SAE 仿射解码器的精确代数形式；不进行额外全激活重建。

正确性检查包括完整 logits No-op、真实激活上的代数核对、其他 SAE 坐标
未编辑，以及与原 `run_with_ablations(..., handle_errors='keep')` 的对比。
原函数的 float32 全重建有舍入噪声，实测与精度说明见
`IMPLEMENTATION_NOTES.md`。差量干预的 No-op 必须通过严格检查。

筛选规则、最小效应 0.05 logit、FDR 0.05、方向一致率与跨分组重复要求均
在正式评价前冻结。负向效应可以通过，不要求与 IE 同向。未通过不等于无用；
冗余、协同及输入异质性需要补充实验才能解释。

随机与匹配控制都限制在相同层、子模块和位置。随机池不按 IE/激活筛选。
匹配控制仅根据独立校准激活的强度、频率和配对差选择；不合格匹配会显式
标记，不偷偷放宽条件。默认每候选各一个固定控制，推断条件于该控制实现。

## 输出

- `candidate_features.csv`：原始 Top-20 身份与 IE。
- `ablation_per_sample.csv`：两组正式数据、三组特征、两种干预的实际逐样本结果。
- `causal_effect_summary.csv`：均值、标准差、平均绝对效应、聚类 CI、方向一致率、q 值。
- `control_comparison.csv`：逐候选及固定 20 节点面板的配对绝对效应差。
- `validated_concepts.csv`：满足冻结规则的完整节点和独立确认效果，阶段 C 可直接读取。
- `concept_decisions.csv`：保留所有原候选，包括明确的未通过原因。
- `figures/`：IE 散点图、Top-20 区间图、三组对照图，PNG 与 PDF。
- `stage_B_report.md`：实际实验报告及五个研究问题的证据。
- `datasets/`、`design/`、`noop/`、`protocol.json`、`execution.jsonl`：复核证据。

当无节点通过时，`validated_concepts.csv` 保留表头并明确报告零结果。
本程序没有阶段 C/D/E 的输入归因、联合路径干预或方法对比功能。
