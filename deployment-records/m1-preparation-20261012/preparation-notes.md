# M1 复现准备记录：入口修复与固定资产

日期：2026-10-12（北京时间）。状态：用户要求的前两步已完成；未运行实验。

## 研究方案与授权范围

参考固定研究方案的阶段 0、阶段 1、§9.1、§9.2 和 M1：先准备 Pythia-70M、Across RC 数据和作者 SAE，之后再复现电路发现与评价。本次仅修复入口、下载和核验资产、保存版本记录；不执行 Python 文件、项目导入、模型加载、CUDA 计算、电路发现或评价。没有改写研究方案。

这次的软件版本固定、下载镜像和入口修复是工程准备，不等于论文使用过完全相同的软件或模型提交，也不构成实验复现成功的证据。概念引导式输入归因属于后续扩展，本次未实现或验证。

## 服务器与环境

- SSH 别名：`autodl-cqa1-132`，重庆 A 区 / 132 机。
- 项目：`/root/autodl-tmp/feature-circuits`。
- 上游：`https://github.com/saprmarks/feature-circuits.git`。
- 基础提交：`7fbd82b895ae16294f4e6fc7bfc675d1d680d659`；另有本次入口修复，见 `核验记录/entrypoint-fixes.patch`。
- 环境：`/root/autodl-tmp/envs/feature-circuits`，uv 创建的独立 venv，不是 conda 环境；原 conda base 未修改。
- Python 3.10.18、torch 2.4.1+cu121、NumPy 1.26.4、nnsight 0.3.7、transformers 4.45.2、dictionary-learning 0.1.0。完整锁文件见此前的环境部署记录。

进入方式，仅激活环境，不启动 Python：

```bash
source /root/autodl-tmp/activate-feature-circuits.sh
```

激活文件设置 `HF_HOME`、`HF_HUB_CACHE` 到数据盘，并设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，使用已固定的本地缓存。今后若需要联网下载其他模型，可在对应终端执行 `unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE`。

## 第一步：修复运行入口

修改限于四个文件：

1. `scripts/get_circuit.sh`：参数数量检查、可靠定位项目目录、路径引用、创建输出目录、固定 seed/device，支持转发附加参数。
2. `scripts/evaluate_circuit.sh`：使参数与当前 `ablation.py` 一致，使用 `--examples 40`，移除不支持的 `--dict_id` 和 `--batch_size`；避免重复添加 `.json`，支持附加参数。
3. `ablation.py`：从实际提供函数的 `data_loading_utils` 导入 `load_examples`；规范数据路径；传入 seed；检查样本数；通过 `--complement` 暴露已有的补集评价选项。未改变已有归因算法。
4. `data_loading_utils.py`：文件结束时返回已经收集的样本，避免有效样本不足时隐式返回 `None`。

原文件备份：远程记录目录中的 `upstream-entrypoints.tar.gz`，本地也在 `核验记录/` 保存。脚本语法和 `git diff --check` 均通过。使用 Bash 替身捕获命令参数，验证发现入口、带空格的电路路径、带 `.json` 的数据参数、`--complement` 转发和缺失参数退出码 2；未启动 Python。

当前 `circuit.py` 会在结尾调用绘图，不能根据其 `--plot_circuit` 参数推断不开启该标志就不会绘图。已部署系统 Graphviz。

## 第二步：下载并固定资产

### 基础模型及分词器

- 仓库：`EleutherAI/pythia-70m-deduped`。
- 固定提交：`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`。
- 缓存目录：`/root/autodl-tmp/.cache/huggingface/hub/models--EleutherAI--pythia-70m-deduped/snapshots/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c/`。
- 文件：`config.json`、`special_tokens_map.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors`，全部 SHA256 检查通过。
- `model.safetensors`：166029852 字节，SHA256 `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`。
- 普通 JSON 文件另与官方 Git blob ID 核对；权重 SHA256 与官方 LFS 元数据核对。`refs/main` 指向上述提交，激活后的离线设置阻止自动拉取其他 main 版本。
- 基础模型的服务器续传通过 `hf-mirror.com` 完成，最终内容以官方记录的校验值为准。

### 作者 SAE

- 仓库：`saprmarks/pythia-70m-deduped-saes`。
- 固定提交：`50a434461d36ed78d1b0b901944e6edc829f1dce`。
- 压缩包：`/root/autodl-tmp/artifacts/sae/50a434461d36ed78d1b0b901944e6edc829f1dce/dictionaries_pythia-70m-deduped_10.zip`。
- 大小：2369891306 字节。
- SHA256：`e8e320f0d068b2edf6b43ae2b641c96aaf0b3e5631cf173576325d4ad75c7979`，与官方 LFS 元数据一致。
- 用户手动下载完成后，本次校验、检查压缩包路径、解压并部署。
- 安装目录：`/root/autodl-tmp/feature-circuits/dictionaries/pythia-70m-deduped/`。
- 已核对 19 个 `ae.pt` 和 19 个 `config.json`：embed 1 个，六层 attention、MLP、residual 各 6 个；路径均为各模块下的 `10_32768/`。
- 全部配置静态解析确认 `activation_dim=512`、`dictionary_size=32768`；解压检查未发现符号链接。未反序列化检查点。
- 解压文件逐项 SHA256 已保存于 `核验记录/sae-extracted-files.sha256`。

### 数据

沿用仓库自带 `data/rc_train.json`（105600 行）和 `data/rc_test.json`（26400 行），SHA256 见 `核验记录/data-files.sha256`。行数是原文件记录数，尚未执行分词和有效样本筛选，不等于实验实际样本数。

## 后续实验配置参考，尚未执行

按研究方案 §9.1、§9.2 和官方入口准备：发现使用 rc_train、100 个样本、batch size 10、seed 12、cuda:0、float32、IG 10 步、node threshold 0.1、edge threshold 0.01、aggregation none；评价使用 rc_test、40 个样本、seed 12、mean ablation、start layer 2、handle_errors default。补集评价可使用 `--complement`。

这些是下一步运行时应记录的配置；本次没有生成电路、指标或结论。运行时兼容性、显存需求、SAE 重建质量和 faithfulness/completeness 均待实际实验验证。用户授权运行前，继续保持不执行 Python 的范围。

## 审查材料

- 远程记录：`/root/autodl-tmp/deployment-records/m1-preparation-20261012/`。
- 本地记录：本目录的 `核验记录/`，包括补丁、原文件备份、命令参数检查、官方元数据、校验清单、19 个 SAE JSON 配置和激活脚本。
- `修复源码/` 保存静态审查用的源文件副本；实际部署与差异以远程项目和 `entrypoint-fixes.patch` 为准。
- 磁盘检查时数据盘约使用 18 GiB，剩余约 33 GiB；项目仓库未产生 `.pyc` 或 `.pyo`。

本次与方案的偏离仅为解决入口参数/导入错误、网络下载与软件兼容性；未更换任务、模型、SAE 或归因方法。
