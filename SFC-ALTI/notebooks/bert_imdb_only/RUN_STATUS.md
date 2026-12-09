# 本次运行状态：已启动，未完成

2026-10-25 在线核查快照。该文档不是实时进程监控；最新情况以服务器断点与状态文件为准。

- 服务器目录：`/root/autodl-tmp/SFC-ALTI/notebooks/bert_imdb_only/`。
- 实验入口：`14_BERT_IMDB_Only_SFC_Concept_IG.ipynb`。
- 只读进度：`15_BERT_IMDB_Only_Progress.ipynb`。后台训练期间使用此 Notebook 查看；不要重复启动训练。
- 新结果：`/root/autodl-tmp/SFC-ALTI/results/bert/bert_imdb_only_sst2_protocol_20261025_v1/`。
- 主状态：`status.json`；训练真实步数：`checkpoints/layer_XX_attention_output_ln/resume_status.json`。
- 后台 Notebook 执行器 PID：21741；训练 kernel PID：21743（均仅为本次快照）。

## 已完成

1. 在线审计 SST2 原 manifest、代码、模型指纹、SAE 协议和 Concept IG profile，生成真实复用表。
2. 两个最小通用可选接口：`load_data(..., source_datasets=None)` 和 `evaluate_sae(..., feature_statistics=False)`。原默认行为回归通过；其余既有 scripts/sfc_alti/configs 文件 hash 未变，原源码有备份。
3. 真实 CUDA prepare：模型权重及 tokenizer 指纹符合历史固定 IMDB；质量集分类准确率 127/128。
4. 冻结分区并检查互斥：train14730（IMDB10000+相同WikiText4730）、quality/reference128、discovery128、causal128、diagnostic64、confirmation256。
5. 正式 test 原序前1000固定，长度筛选后371条；629条超长跳过，未补样，未执行正式模型评价。
6. 最终 prepare Notebook 全部单元执行成功；只读进度 Notebook 全部单元执行成功，训练曲线已实际渲染并检查。

## 正在执行

Stage A：Layer0 已有 **1001/100000** 步的完整 latest.pt 断点；当前完成层数 **0/12**。
最后记录的 validation MSE 为 0.0097156；这是早期训练日志，不能当作最终质量门槛通过。
目标为 Layer0–11 每层100000步，顺序执行，不复用旧 mixed SAE 权重。

后台 Notebook 配置为 `RUN_STAGE=layer_diagnosis`：在原门槛允许时自动接续训练、质量/no-op、SFC发现/原单节点消融及完整层位诊断/确认。

## 尚未完成或尚未执行

- 12层完整训练与最终质量/no-op：未完成。
- 本次 SFC 因果筛选、各层 F/Completeness、独立确认、最终 Layer Selection：未执行。
- 类别条件权重、三个 Concept IG、九方法正式 Comp/Suff、最终统计报告：未执行。
- 当前 Notebook 已接通 A–D；E–I 仍依赖真实选层和接口适配。原 ConceptIG/权重 reader 限定 Layer11/CLS，官方六方法 CLI 限定 SST2；不调用旧 mixed 多层聚合，不把四方法探索结果冒充九方法正式结果。

若 SAE 质量、数值、磁盘余量或其他正确性检查失败，新任务停止并保留证据。不会降低阈值、换K、删除旧结果或自动进入失败层的正式归因。

## 检查证据

本地审计与回归：`imdb_experiment/strict_reproduction_20261025/`。
包括 `live_audit.json`、原源码快照、`data_adapter_regression.json`、`quality_statistics_regression.json`、真实 prepare/进度 executed Notebook、启动记录及 `latest_training_status.json`。
服务器备份与部署证据：`exports/imdb_only_protocol_20261025_v1/`。
