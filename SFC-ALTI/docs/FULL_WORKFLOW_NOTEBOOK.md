# BERT-SST2 全流程 Jupyter

入口：/root/autodl-tmp/SFC-ALTI/notebooks/04_BERT_SST2_Full_Workflow.ipynb

在 AutoDL Jupyter 选择 Python (feature-circuits uv)，执行 Run → Run All Cells。无需按钮。主配置只有一个 CONFIG 单元格。

## 实际模型和数据

| 项目 | 当前固定内容 |
|---|---|
| 模型 | BERT sequence classifier；冻结权重 |
| checkpoint | textattack/bert-base-uncased-SST-2 |
| revision | 95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2 |
| Tokenizer | BertTokenizerFast，匹配同一 checkpoint |
| Python | /root/autodl-tmp/envs/feature-circuits/bin/python |
| SAE | 12层 attention.output.LayerNorm；每层100000步；Expansion64 |
| 字典大小 | 每层49152 |
| SAE训练 | SST2训练侧10000条 + WikiText-2 train去重后4730条 |
| SAE质量 | 独立训练侧验证集前128条；完整内部验证集200条 |
| 候选发现 / 因果验证 | 独立训练侧128条 / 128条 |
| 官方归因与评价 | GLUE SST2 test 原顺序前1000条，长度>200含CLS/SEP则跳过且不补足 |

Notebook 的表格直接读取 manifest、逐层完成标记、质量报告及官方输出身份。分类准确率为有标签内部验证集的结果，不是隐藏 test 的准确率。IMDB/Yelp 在此已审计入口中明确拒绝，避免未经验证切换权重或复用不兼容SAE。

## 各阶段

| Notebook阶段 | 实际计算/复用 | 可见表格和输出 |
|---|---|---|
| 准备 | 原固定模型、独立数据划分及ALTI检查 | 环境、checkpoint、revision、Tokenizer、数据来源/数量 |
| SAE | 缺失时明确授权才训练；完成层复用；断点自动恢复 | 12层checkpoint、已完成步数、层seed、真实历史MSE/L0曲线 |
| SAE质量 | 读取既有独立验证结果；不合格阻止后续 | MSE/VE/L0/Alive、CLS质量、分类变化、No-op |
| 候选发现 | 发现集近似特征归因；已完成不重算 | 每层固定候选域256、产物状态 |
| 单特征消融/筛选 | 独立causal-validation真实干预；保留正负效应 | selected/random/matched/all集合大小、效应/CI表 |
| Token归因 | 官方ALTI + 五种新方法；进行中任务接管同一PID | 实时日志、已保存样本数、Token分数、Top-K、Spearman/Jaccard |
| 官方Comp/Suff | 同一批test、同一模型、原始预测类、官方函数 | 六方法点估计、95% CI、相对original_alti差值、逐比例曲线 |

SFC阶段是节点级特征筛选，没有声称已验证完整跨层边电路。D2为特征条件化的近似传播。All-Feature的all是预定义候选域，不是完整字典。

## CONFIG 怎么改

- 当前已训练好：保持 allow_training=False，运行全部单元格自动复用12层。
- 从零/缺失SAE且有GPU、确实准备训练：设 allow_training=True。不会重训已完成层。
- wait_for_results=True 为默认：当前阶段完成后才执行后续单元格。
- wait_for_results=False：只查看已有产物与进度，缺失计算可在后台启动；随后重跑相应阶段继续。
- official_samples=1000 只改变最终test前缀，不改变任何SAE配置。
- 当前固定实验训练参数不要变。模型、训练参数或Tokenizer身份冲突时拒绝覆盖。
- 所有主要算法仍在独立Python模块。新worker只将既有阶段拆开调用并报告进度。

## 官方评价

沿用原仓库aupc.py的dense排名、ceil比例、Token扰动、Comp running-min与Suff running-max。汇总是evaluation.ipynb五个非零比例drop求和除以6。比例为1%、5%、10%、20%、50%；样本先逐条汇总再求均值。95%样本bootstrap沿用seed42、2000次。

Comp高更好，Suff低更好。所有方法重新计算同批test；不混入旧200条内部validation/GLUE validation结果。完整1000条六方法任务仍在运行时，表格明确显示未完成，不填入旧数值。

输出目录：
/root/autodl-tmp/SFC-ALTI/results/bert/bert_sst2/official_protocol/first_1000_test/all/

- console.log：后台实时日志
- attributions/：逐样本Token分数；node_effects.json.gz为无损干预明细
- sample_alignment.json：归因完整后写入的实际样本对齐
- data/AUPC/bert_sst2_comp_bins.json 和 bert_sst2_suff_bins.json：原官方概率曲线
- comparison.csv / comparison_summary.json / comparison.md：全部评价完成后的真实对比表

## 本次检查与边界

13个代码单元格在指定Python/IPython中全部执行，无错误。检查副本仅将wait_for_results设为False，以免等待正在运行的1000条任务。确认12层各100000步、质量通过、六方法Token长度一致、接管原PID87236、没有新增SAE训练任务。模型/数据配置冲突检查通过。训练图已渲染；逐比例曲线函数还用已完成的官方1000条原ALTI概率进行了真实检查，并与Comp/Suff表汇总一致。

检查产物：logs/full_workflow_verification/report.json 和 04_BERT_SST2_Full_Workflow_executed.ipynb。

完整六方法1000条评价尚未结束；这次没有重新训练SAE，也没有宣称新worker已重新执行正式训练。旧SFC/ALTI源码、运行中的归因算法及原实验结果保持不变。
