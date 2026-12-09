# SAE 之后的服务器接续入口

入口：`16_BERT_IMDB_Only_Post_SAE.ipynb`。算法来源仍为已有通用模块，不新建 IMDB trainer/IG/评价实现。
调度已集成进 `scripts/sae_concept_workflow.py::post_sae`，原默认入口保持不变。

## 接续顺序与真实函数

1. 如需继续训练，原14号入口以 `SFC_IMDB_ONLY_STAGE=train` 运行；只调用原完整断点训练，不执行旧的C/D。
2. `causal_feature_selection.discover_features` / `validate_candidates`：每层实际发现和真实单节点干预，全有效Token，原预算256/32。
3. `select_feature_sets`：汇总12层实测 feature table 后仅调用一次，恢复原跨层连续随机对照抽样；未重新实现匹配。
4. `sfc_concept_ig_workflow.stage_a`：16条描述性诊断全部12单层及0–11/4–11；新可选 diagnostic_only 只导出原指标，不套确认门槛。
5. 根据真实诊断固定候选层/范围及特征集合，保存理由和输入哈希；未预选Layer11，也没有最大F回退。
6. 原 `stage_a`：只对冻结候选执行独立256条的原严格class/fold/control/restoration门槛；失败立即停止正式归因。
7. 原 `stage_weights`：真实保存的CLS单节点干预→类别条件secant/L1权重；原架构检查不省略。
8. 原 `stage_preflight` / `ConceptIG`：原MASK baseline、数值完备性、矩阵线性检查、三种Concept IG及官方评价回归。
9. 原 `compute_attributions.compute_sample(method='all')`：原始、All、Random、Matched、D1、D2六方法，重新在同一IMDB模型计算各自分数。
10. 原 `formal_run` + `official_evaluate`：正式三种IG、官方Comp/Suff；全部方法同一冻结371条，无补样。
11. 原 `collect_comparison` / `figures`：九方法、原1000次paired bootstrap、排名、曲线和最终报告。

新增的通用接口仅涉及输入路径/数据集路由与小样本诊断开关，原默认SST2数值逻辑保持原样，部署前备份。

## 不能掩盖的边界

- 原权重读取器、IG hook和CLS架构门槛原生支持Layer11/CLS。若真实选择其他层/组合，状态为 `blocked_unsupported_ig_target`，明确报告；不会偷换成11或使用旧JoinedIG。
- `layer_review_required` 是等待真实诊断证据形成候选决策，不是未部署权重/IG/评价代码。
- `inspect` 只检查部署/依赖，不加载模型；executed检查结果不代表真实SAE/归因门槛已通过。
- 训练侧数据适配沿用已冻结数据，不能把已记录的筛样差异说成逐项完全相同。

## 当前后台为什么不能只更新一个文件就接上

原后台nbclient已把14号Notebook加载到内存，其中旧Stage C/D仍会按旧单元执行。编辑磁盘上的14号文件不会替换这些内存单元。
新入口识别旧调度进程时返回 `handoff_required`，防止两份流程抢GPU或旧协议混入新结果。
安全接续需要在已验证的完整断点处交接调度器，再由原训练器恢复 optimizer、scheduler、buffer、RNG。不会从零重训或覆盖旧输出。
在交接前，原训练保持运行，新16号只做inspect。

后续新结果目录：`/root/autodl-tmp/SFC-ALTI/results/bert/bert_imdb_only_post_sae_20261025_v2/`。
原SAE目录保持：`results/bert/bert_imdb_only_sst2_protocol_20261025_v1/`。
