以下为原实现与精度校准的历史记录；本次执行见 Notebook 日志。

# 本次实际执行中的问题与修复记录

日期：2026-10-17（Asia/Taipei）。未改变原模型、SAE、数据文件或电路。

1. 沙箱内 SSH DNS 不可用，经网络权限检查后使用既有 SSH 密钥配置连接。
   `autodl-cqa1-132` 的端口 37453 已关闭；成功连接的现有别名是
   `autodl-cqa1-079`（端口 47845）。没有修改 SSH 配置。
2. SSH 非交互 shell 的 PATH 中没有 `python`。系统 miniconda Python
   未安装 SFC 依赖；读取既有 Jupyter kernelspec 后，定位并使用原环境
   `/root/autodl-tmp/envs/feature-circuits/bin/python`。没有安装、升级依赖。
3. 第一次 CPU prepare 在设置 HF_HOME 前导入 transformers，使其缓存常量
   指向默认目录，离线加载失败。修复为首次导入前配置缓存，并显式传入
   `cache_dir`。模型缓存一直复用 `/root/autodl-tmp/.cache/huggingface`；
   没有联网下载或更换模型。
4. 初始输出目录为 `results/stage_b_simple_20261017`。第一次 GPU smoke
   在原函数核对时因 3e-4 的 Margin 容差失败，失败及命令完整保留在该目录
   `execution.jsonl`。当时尚未执行任何正式评价或确认推理。
5. 使用相同八个调试样本进行 float32 精度诊断，结果保存为初始目录的
   `float32_diagnostics.json`。模型参数、SAE 激活与 logits 均为 float32；
   logits 范围 [223.628479, 1581.342773]。原式 `decode(f)+(x-decode(f))`
   产生最大 5.96e-8 的激活舍入，完整 logits 最大漂移 0.00256348，Margin
   最大漂移 0.000732422；十个原函数与差量干预核对的最大 Margin 差同为
   0.000732422。差量干预不改变特征时，完整 logits 误差始终为零。
   一次诊断脚本因未 detach 后调用 numpy 终止；补上 detach 后完成，仅涉及
   调试输出提取，没有修改模型或实验数据。
6. 根据实测浮点舍入，新增单独的 `original_function_margin_atol=1e-3`，
   用于原函数参考比较；严格差量 No-op 检查、0.05 logit 科学效应门槛、
   数据、候选、种子、匹配规则和筛选规则不变。该容差修正在正式评价前
   重新冻结。新的独立结果目录为 `results/stage_b_simple_20261017_verified`，
   初始失败目录保留。没有覆盖失败结果或依据确认效应调整参数。
7. 在评价结果选择冻结前，为 NumPy 元数据增加与原生 Python 数值一致的
   JSON 归一化，并增加种子身份测试；它不改变数据、参数或效果计算。
   对照匹配质量在校准阶段已决定。报告另外展示只含合格匹配节点的配对
   子集，并把失配的最近邻明确标记；该补充分析不参与改变因果筛选规则。

原公式重建的舍入不代表单坐标干预额外编辑了其他特征；选择差量形式正是
为了保留原 clean 残差并避免全激活重建的附加数值变化。精度容差与科学效应
阈值分别记录；原函数核对不是把高 IE 当作真实因果效应的依据。
