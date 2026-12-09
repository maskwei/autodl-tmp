# 官方 ALTI Comp/Suff 对齐说明

先前结果与官方不同的已确认原因是评价样本协议：
- 先前 validation：从 GLUE train 划出的 200 条；
- 先前 test：从 GLUE validation 取出的 200 条；
- 官方 src/utils_contributions.py：GLUE SST2 test；
- 官方 attributions.py / aupc.py：按原数据顺序前 N 条，超过200 Token跳过，不随机重排、不补足；
- 官方 attributions.sh 的 N=1000。

此前五个比例、ceil、特殊Token保留、概率包络、五个drop求和除以6，
经源码核对与官方一致。数据不同意味着不能把旧结果称作官方实验复现。
旧结果全部保留；新版独立保存在 results/bert/bert_sst2/official_protocol/。

## 现在如何计算
scripts/official_comp_suff.py 直接编译执行原 aupc.py 的 main。
唯一 AST 适配是把固定 methods_list 改为传入的真实方法名列表，
以允许同一官方函数评价 original_alti 和五个新增方法。
排序使用原 rankdata(dense)，Token扰动、模型调用和概率包络均执行原源码。
汇总逐样本完全采用 evaluation.ipynb 的五个drop之和/6，再statistics.mean。
原始官方概率曲线保存为 data/AUPC/bert_sst2_{comp,suff}_bins.json，
ALTI本体分数取自官方 attributions.py 的 ours 对应公式。

## 证据
logs/official_protocol_parity/report.json：
- 与未修改的官方 aupc.main 对照，所有逐比例概率JSON完全相等；
- 实际执行官方 evaluation.ipynb 的汇总代码，结果逐值完全相等；
- 覆盖并列排名、短文本重复bin、特殊Token和长文本跳过。
该测试是小型CPU软件fixture，不是论文实验数值。

真实已固定BERT在官方test前2条的最小检查已通过，
位于 official_protocol/first_2_test/original_alti/。
该目录仅是smoke，不能用2条结果作论文结论。

## 模型边界
继续使用现有 textattack/bert-base-uncased-SST-2，
固定revision 95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2。
它与官方 --model bert 的加载ID一致。
仓库的其他脚本/Notebook还使用作者本地MultiBERTs checkpoints，
这些权重并非当前分类器；严格计算协议不能保证与那些论文数值相等。
没有切换BERT、重新训练SAE、修改SAE配置或原SFC/ALTI仓库。

## Jupyter
打开 notebooks/03_Official_ALTI_Comp_Suff.ipynb，全部执行。
默认接管或运行官方test前1000条六方法对比；
若比较六种方法，将methods改为all，同样使用同一官方test协议。
旧TrainingNotebook的validate/test入口继续保持原实验划分，
因此本次官方对照请使用新的独立Notebook。

CLI：
```bash
cd /root/autodl-tmp/SFC-ALTI
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
"$PY" -B -u scripts/official_comp_suff.py --samples 1000 --methods original_alti
"$PY" -B -u scripts/official_compare_all.py --samples 1000 --methods all
```

结果：
results/bert/bert_sst2/official_protocol/first_1000_test/original_alti/summary.json
results/bert/bert_sst2/official_protocol/first_1000_test/all/summary.json

每个输出目录保存数据指纹、样本索引、Token长度、模型与源代码哈希；
配置冲突拒绝覆盖。--stage attribute/evaluate 可分开运行；
默认all会复用已保存归因。完整归因与评价都不启动SAE训练。

## 本次实际重算
官方test前1000条已完成：有效1000，跳过0。
original_alti Comp=0.28259925953781445，Suff=0.04985735452671846。
真实BERT前两条分数与原工程逐位相等，权重及Hook状态正确。Notebook全部代码单元已用指定Python/IPython执行，输出保存在logs/official_protocol_executed.ipynb；未安装nbclient。
六种方法的1000条新官方协议对比已启动，尚在计算。03和04 Notebook均可接管同一后台任务，完成后读取真实比较表。

## 六方法表格
已增加自动95%样本bootstrap置信区间和配对差值；沿用seed42、2000次。点估计仍为官方公式，CI不改变点估计。完成后输出comparison.csv、comparison.md、comparison_summary.json。节点干预明细无损gzip保存，避免1000条累积占满磁盘和RAM。配置、特征集合、SAE、BERT均固定，不重新筛选或训练。
