# 四源共享 SAE 实验

服务器：079；项目 `/root/autodl-tmp/SFC-ALTI/`。

新 Notebook：`notebooks/bert_sst2_mixdata/07_BERT_Mixed_SAE_SFC_Concept_IG.ipynb`。

单独的 SAE 训练 Notebook：`notebooks/bert_sst2_mixdata/08_BERT_Mixed_SAE_Training.ipynb`。
它调用相同训练入口，显示固定参数、四源预算、12层保存进度、MSE/L0曲线、采样校验及完成产物。
已有全流程后台任务时连接原任务；没有活动任务且SAE未完成时只启动训练阶段。
重复执行不会另开并行训练。仅查看时设置 `RUN_TRAINING=False`。
带输出快照为同目录 `08_BERT_Mixed_SAE_Training.executed.ipynb`。

固定实验目录：`results/bert_sst2_mixed_sst2_imdb_yelp_wikitext2/`。

本次按用户最新要求，用 SST2、IMDB、Yelp Polarity、WikiText-2 **train** 等比例训练。每个1024位置Batch各来源256个有效位置，12层各100000步。PAD排除，CLS/SEP包含；原模型、SAE结构、Optimizer、精度、损失、Warmup、Resampling均保留。

新增模块：`sfc_alti/mixed_sae_data.py`、`sfc_alti/mixed_sae_buffer.py`、`scripts/mixed_sae_workflow.py`、`scripts/execute_mixed_sae_notebook.py`。它们复用现有训练器、完整状态恢复、SFC、Concept IG与官方评价接口。

Notebook运行全部单元会启动或接管固定配置后台任务，展示当前真实进度。默认不阻塞Jupyter等待数十小时训练；后台按顺序完成12层训练、三域全部层质量、SST2主比较、共享A与各域B验证，生成报告并自动更新带输出Notebook。

```bash
cd /root/autodl-tmp/SFC-ALTI
/root/autodl-tmp/envs/feature-circuits/bin/python -u scripts/mixed_sae_workflow.py --start --stage all
/root/autodl-tmp/envs/feature-circuits/bin/python scripts/mixed_sae_workflow.py --status
/root/miniconda3/bin/python scripts/execute_mixed_sae_notebook.py --report-only
```

Miniconda Python仅提供现有nbclient调度器；Notebook显式使用固定实验环境的`feature-circuits-uv`内核。训练/实验计算均由原Python执行。

历史“SST2-only”SAE其实使用SST2+WikiText-2。新去重发现旧训练池与旧因果验证各有一条文本与正式test重复；新实验排除这些文本，并按原规则补足因果验证128条。为公平比较，另用旧SAE checkpoint和同一干净训练侧样本重算特征/权重/IG对照；不重训旧SAE，不覆盖历史结果。旧checkpoint已有的训练曝光无法撤销，报告保留该限制。

新训练预计耗时以实际日志为准。历史12层训练合计约32小时，不能将少量数值预检的耗时当作本轮完整实验耗时。训练完成前，报告中的后续指标明确标为待运行。
