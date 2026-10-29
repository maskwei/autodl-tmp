# Current complete workflow

Current entry: **13_BERT_IMDB_Complete_Pipeline.ipynb**. Kernel: Python (feature-circuits uv). Run All attaches to the same background worker.

`status.json` and `13_BERT_IMDB_Complete_Pipeline.status.json` now point to the full pipeline. The 12-layer screening retains its own `12_BERT_IMDB_Layer_Screening.status.json`.

Automatically: wait for screening and integrity checks; freeze layers; fit causal weights; numerical preflight; existing 371; independent balanced 256; paired bootstrap; final report and executed Notebook. No SAE retraining. Failed node gates are preserved; a development-only fallback remains exploratory. Numerical failures stop with evidence.

# BERT-IMDB Notebook 索引

当前使用 **12_BERT_IMDB_Layer_Screening.ipynb**。选择 Python (feature-circuits uv) 内核，运行全部单元可附着同一后台任务；参数仅在首个单元修改。后台独立运行，关闭浏览器不影响实验。

## 当前进度

- status.json / 12_BERT_IMDB_Layer_Screening.status.json：当前逐层干预任务的实时状态链接。
- layer_faithfulness_completeness.csv：开发集各层结果，随层完成更新。
- selected_layers.json：通过原门槛的保留层；complete=false 时列表尚未冻结。
- 12_BERT_IMDB_Layer_Screening.executed.ipynb：只展示输出的快照，后台结束后自动刷新。

层编号为 0..11。Faithfulness 越高越好；Completeness 是补集残留比例，越低越好。选层只用 development 256 条，不使用正式 test 371 条或独立 confirmation 256 条。门槛、特征预算 K256、候选池 1024 保持一致。通过的层再做联合干预检查；没有通过层则保留空列表，不强行选 Layer11。

## 已用入口与对应状态

| Notebook | 对应状态 | 用途 |
|---|---|---|
| 09_BERT_IMDB_Reuse_Mixed_SAE.ipynb | 09_BERT_IMDB_Reuse_Mixed_SAE.status.json | 原跨 checkpoint 质量与节点验证 |
| 10_BERT_IMDB_C1024_K_Search.ipynb | 10_BERT_IMDB_C1024_K_Search.status.json | 已完成的候选池扩大与 K 扫描，失败结论保留 |
| 11_BERT_IMDB_Comp_Suff.ipynb | 11_BERT_IMDB_Comp_Suff.status.json | 已停止的固定 Layer11 探索性任务；默认报告模式 |
| 12_BERT_IMDB_Layer_Screening.ipynb | 12_BERT_IMDB_Layer_Screening.status.json | 当前开发集逐层筛选与保留层联合干预 |

状态文件采用符号链接，指向各自 results 目录内真实的原子更新文件，不需要手工复制。原 Notebook、执行快照和实验结果都保留；新增结果写入独立 layer_screen 目录。
