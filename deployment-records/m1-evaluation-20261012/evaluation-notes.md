# M1 首轮 Across RC 电路评价

日期：2026-10-12（北京时间）。参考固定研究方案阶段 0–1、§8.2、§9.1、§9.2、M1。原方案未修改。本记录基于用户在 Jupyter 中运行后的输出及服务器现有日志；记录与核对过程中没有启动新实验。

## 配置与资产

- 项目提交：`7fbd82b895ae16294f4e6fc7bfc675d1d680d659`，包含入口修复及 NNsight 代理尺寸兼容修复；详情见复现准备目录的两份记录。
- 独立 uv venv：`/root/autodl-tmp/envs/feature-circuits`，Python 3.10.18、torch 2.4.1+cu121、nnsight 0.3.7。
- 模型：`EleutherAI/pythia-70m-deduped`，固定 revision `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`。
- 作者 SAE：`saprmarks/pythia-70m-deduped-saes`，固定 revision `50a434461d36ed78d1b0b901944e6edc829f1dce`。
- 发现数据：rc_train，100 样本，batch size 10，seed 12，float32，cuda:0，IG 默认 10 步，node threshold 0.1，edge threshold 0.01，aggregation none。
- 评价数据：rc_test，命令请求 40 样本，seed 12，`use_min_length_only=True`，按数据加载器有效性筛选；日志未单独打印实际有效样本数，待后续记录样本清单时确认。
- 评价设置：node threshold 0.1，start layer 2，mean ablation（按 token 位置对 batch 求均值），handle_errors default。一次评价保留所选节点，一次通过 `--complement` 评价其补集。
- 电路：`/root/autodl-tmp/feature-circuits/circuits/pythia-70m-deduped_rc_train_n100_aggnone_node0.1.pt`。
- 电路大小：28867882 字节；SHA256：`16f100af35cec7df86aa00b4484b4a36d2c68586017ff2ee51b145077d0c7401`。

## 结果

以下数值来自程序输出，均只打印四位小数；不假设拥有更高精度的原始值。

| 指标 | 输出值 |
| --- | ---: |
| F(M) | 1.6404 |
| F(C) | 0.2717 |
| F(∅) | -0.0193 |
| Faithfulness(C) | 0.1754 |
| F(M \\ C) | 0.0451 |
| Completeness(C)，即 Faithfulness(M \\ C) | 0.0388 |

两个日志的 F(M) 与 F(∅) 在显示精度内一致。评价没有再出现之前的代理尺寸异常。`torch.load` FutureWarning 和 tokenizer 性能提示没有阻止此次运行。

## 解释与边界

方案 §8.2 和作者 `experiments/faithfulness.ipynb` 定义：

```text
Faithfulness(C) = [F(C) - F(∅)] / [F(M) - F(∅)]
Completeness(C) = [F(M \\ C) - F(∅)] / [F(M) - F(∅)]
```

Faithfulness 理想值为 1，Completeness 在此定义下理想值为 0。0.1754 表示原电路仅恢复约 17.54% 的归一化平均 logit 差；0.0388 表示补集保留约 3.88%。二者不是准确率或概率，也不是相加等于 1 的分解。不能把后者改称为已验证的“96.12% 完整度”。

原电路保真度偏低，补集分数较低；目前仅能判断选中节点的移除显著影响行为，但保留这些节点不足以恢复大部分行为。不能由此识别唯一原因，也不能宣布论文数值或机制复现成功。

仅评价了从第 2 层起的后段电路，符合官方单电路示例，但不能证明完整输入到输出的因果链。对主语数量检测、边界检测和动词促进机制的逐项对应仍未进行；本文扩展方法尚未实现。

## 官方实现对照与建议后续

README 的 0.1 是单电路示例，不是获得论文所有定量结果的统一阈值。作者评价 notebook 对四个主谓一致任务，以 `logspace(-4, 0, 15)` 扫描阈值，并按节点数报告曲线；本次只有 Across RC 的一个阈值，不能直接等同于论文曲线。

静态核对 `get_circuit` 确认：保存的 `nodes` 来自完整 effects；阈值用于选取要计算边的节点，没有截断保存的节点归因。因此后续节点消融的阈值对照可复用现有 `.pt` 的 `nodes`，不必重新计算节点或边。但若降低阈值后需要对应的完整边电路或图，现有边不能自动代表新增节点的所有边。

建议先检查全保留是否恢复 F(M)、全消融是否对齐 F(∅)，再按照预先固定的阈值网格报告 faithfulness/completeness 和节点数。降低阈值导致保真度改善只是待检验解释，不是已确认原因。若为后续新方法选择阈值，应使用独立验证数据，保留 rc_test 作最终测试，不根据本次测试分数挑选最优配置。

## 证据保存

本地证据目录：`实验记录/2026-10-12_M1首轮评价_证据/`。远程归档：`/root/autodl-tmp/deployment-records/m1-evaluation-20261012/`。包含两份原始评价日志、电路及源文件摘要、当前修复补丁、数据摘要和激活文件。完整电路仍保存在服务器项目目录，没有重复下载大文件。

本轮与方案的偏离限于已记录的软件兼容修复；未更换任务、模型、SAE、节点阈值、评价开始层或消融策略。全保留校验、阈值扫描、更多任务和机制对照尚未执行。
