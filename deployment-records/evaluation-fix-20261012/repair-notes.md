# 2026-10-12 评价入口运行兼容性修复

参考研究方案 §9.1、§9.2 和 M1。本次仅定位并修复评价失败，不重新计算电路或运行评价。

## 已有运行证据

- 用户报告环境/GPU 检查与 2 样本电路流程测试通过。
- 用户提供的一个 SAE 检查结果：激活 `(4, 6, 512)`，特征 `(4, 6, 32768)`，重建 MSE `0.009120458737015724`，平均非零特征数 `66.54167175292969`，恢复后的最大 logit 偏差 `0.0032958984375`；原测试的相对/绝对浮点容差检查通过。该结果仅适用于本次少量输入和被检查的一个 SAE。
- 服务器发现正式电路 `circuits/pythia-70m-deduped_rc_train_n100_aggnone_node0.1.pt`，大小 28867882 字节；发现日志显示 10/10 batches 完成，用时约 2 分 26 秒。沿用先前配置：rc_train、100 样本、batch 10、seed 12、node 0.1、edge 0.01、aggregation none、cuda:0。
- 用户尝试 rc_test 的 40 样本 mean-ablation 评价，start_layer=2、threshold=0.1、seed=12；第一次 faithfulness 在消融函数中异常退出，第二次 complement 评价没有启动。尚无有效评价分数。

## 根因与修复

`ablation.py` 的 `run_with_ablations` 将 `res.shape[-1]` 传给一个真实 PyTorch 布尔张量的 `expand()`。在 nnsight 0.3.7 的 trace 内，该尺寸是 `LanguageModelProxy`，无法作为整数使用，日志报错：

```text
TypeError: expand(): argument 'size' failed to unpack the object at pos 2
with error "type must be tuple of ints,but got LanguageModelProxy"
```

将尺寸来源替换为 trace 外已缓存的真实张量 `patch_states[submodule].res.shape[-1]`。两者表示同一模块的残差隐藏维度；仅解决代理对象与 PyTorch 的接口兼容问题，不改变节点选择、均值消融、error node 处理或评价公式。

## 验证范围与待办

已检查远程日志、文件存在性、修复前唯一匹配位置和修复后的差异；`git diff --check` 通过。用户要求在 Jupyter 自行运行代码，本次未执行 Python 验证或评价，因此运行修复仍需用户重新执行评价确认。

远程记录目录：`/root/autodl-tmp/deployment-records/evaluation-fix-20261012/`，保存修复前源文件、失败日志、100 样本发现日志和修复补丁。

当前只能确认电路发现流程运行完成；faithfulness/completeness 与论文机制对照仍待验证，不能称为论文结果已复现。固定研究方案未修改。
