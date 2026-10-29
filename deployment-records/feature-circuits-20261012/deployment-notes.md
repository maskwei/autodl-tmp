# AutoDL feature-circuits 环境部署记录

日期：2026-10-12（Asia/Shanghai）。

## 授权范围与方案对应

- 用户请求：在已连接的 AutoDL 重庆 A 区 / 132 机部署 `saprmarks/feature-circuits` 和依赖环境，不运行任何 `.py` 文件，仅部署环境。
- 参考固定研究方案第二章“建立论文可复现的实验基线”及第八章 §9.1“原始基线运行命令”。本次只完成代码与环境准备，不执行方案中的模型加载、权重下载、电路发现或评价步骤。
- 未改写固定研究方案；未修改上游项目代码；没有将环境部署视为论文复现成功。

## 服务器与目录

| 项目 | 配置 |
| --- | --- |
| SSH 别名 | `autodl-cqa1-132` |
| SSH 主机 / 端口 | `connect.cqa1.seetacloud.com:37453` |
| 容器主机名 | `autodl-container-265c4b96bf-ff07023d` |
| 操作系统 | Ubuntu 22.04.5 LTS，x86_64 |
| GPU | NVIDIA GeForce RTX 4090 D，24564 MiB |
| NVIDIA 驱动 | 580.76.05 |
| 仓库目录 | `/root/autodl-tmp/feature-circuits` |
| 独立环境 | `/root/autodl-tmp/envs/feature-circuits` |
| Python 安装目录 | `/root/autodl-tmp/.local/share/uv/python` |
| uv 程序 | `/root/autodl-tmp/.local/bin/uv` |
| 远程部署记录 | `/root/autodl-tmp/deployment-records/feature-circuits-20261012` |
| 激活辅助文件 | `/root/autodl-tmp/activate-feature-circuits.sh` |

SSH 密码、私钥及 Codex 登录凭据不写入本记录。

## 源代码版本

- 仓库：<https://github.com/saprmarks/feature-circuits>
- 提交：`7fbd82b895ae16294f4e6fc7bfc675d1d680d659`
- 提交说明：`add handling of device and dtype to IdentityDict`。
- 当前提交虽然保留 `.gitmodules`，但没有被 Git 跟踪的子模块项；`git submodule update --init --recursive` 没有克隆内容。`dictionary-learning` 按上游 `requirements.txt` 从 PyPI 安装，不另行替换成 GitHub 的最新开发版。

## 独立环境的原因与实际配置

预装基础环境为 Python 3.12.3、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 2.3.2。其自身包元数据一致性检查通过，但 NumPy 2.3.2 不满足上游 `numpy<2.0` 的明确要求，且缺少 nnsight、transformers、dictionary-learning 等项目依赖。

因此创建独立环境，避免降级和改变基础环境。Python 3.12 并未被证明不可用；作者要求的是 Python ≥3.10，选择 3.10 是本次兼容配置，不是作者强制要求。

| 依赖 | 本次固定版本 |
| --- | --- |
| Python | 3.10.18 |
| uv | 0.13.0 |
| torch | 2.4.1+cu121 |
| torchvision | 0.19.1+cu121 |
| nnsight | 0.3.7 |
| numpy | 1.26.4 |
| transformers | 4.45.2 |
| tokenizers | 0.20.3 |
| accelerate | 0.34.2 |
| diffusers | 0.30.3 |
| datasets | 2.21.0 |
| huggingface-hub | 0.25.2 |
| pydantic | 2.9.2 |
| dictionary-learning | 0.1.0 |
| 系统 Graphviz | Ubuntu 包 2.42.2-6ubuntu0.1，`dot -V` 显示 2.43.0 |
| 系统 libgomp1 | 12.3.0-1ubuntu1~22.04.3 |

完整依赖由上游 requirements 与本次约束共同解析，共 111 个包；加上独立环境的 pip、setuptools 和 wheel，共 114 个已安装包。最终版本见同目录 `2026-10-12_环境清单/requirements.lock.txt` 和 `installed.freeze.txt`。

部署约定：

1. 使用预编译 wheel，安装时指定 `--only-binary :all:`，不执行 `setup.py` 或源代码构建。
2. 完整锁文件包含 SHA256，安装时要求哈希校验。PyTorch 和 torchvision 使用官方索引指定的 Linux / CPython 3.10 / CUDA 12.1 wheel，只保留该具体 wheel 的官方哈希。
3. Python 下载从默认入口切换到官方 GitHub 发布源，以解决默认入口下载缓慢的问题。
4. 依赖版本和哈希从官方 PyPI / PyTorch 索引解析；普通 PyPI wheel 下载改用阿里云镜像 `https://mirrors.aliyun.com/pypi/simple`，解决服务器到官方文件站点下载较慢的问题。安装仍严格验证已有锁文件的 SHA256；torch 和 torchvision 直接使用官方 wheel 地址。
5. 系统依赖补装 Graphviz 与 OpenMP 运行库。
6. 环境激活后，将 Hugging Face、Torch 和 uv 缓存指向数据盘；本次不下载模型或 SAE。

这些版本固定和安装方式属于本次工程部署选择，不代表论文精确使用过同一组软件版本。

## 验证状态

- 已核对 Git 提交、系统信息、GPU 驱动、基础环境包元数据、Python 解释器版本和 Graphviz 可执行文件。
- 已完成全部依赖解析并生成锁文件。
- 全部依赖安装完成。`uv pip check` 检查 114 个已安装包，返回 `All installed packages are compatible`。
- 静态检查确认 `Dictionary`、`AutoEncoder`、`JumpReluAutoEncoder`、`IdentityDict` 和 `nnsight.envoy.Envoy` 等项目使用的依赖接口存在；没有执行这些模块。
- `ldd` 检查 `torch/lib/libtorch_cuda.so`，没有 `not found` 项；没有执行 CUDA 计算。
- 激活辅助文件能够选择独立环境的解释器并进入正确项目目录。
- 上游仓库 `git status --porcelain` 为空，仓库内未生成 `.pyc` / `.pyo`；基础环境 NumPy 仍为 2.3.2。
- 数据盘占用约 13 GiB，剩余约 38 GiB；独立环境约 5.8 GiB，uv 缓存约 6.6 GiB，仓库约 60 MiB。
- 不运行 Python 文件，不导入项目模块，不执行 CUDA 计算、不加载模型、不运行 notebook、训练、电路发现或评价脚本。
- 因未执行运行测试，本次验证范围限于安装与依赖元数据；不据此保证后续所有实验脚本及 CUDA 计算均已验证通过。

## 使用方式

在本机连接服务器：

```bash
ssh autodl-cqa1-132
```

进入环境和项目目录：

```bash
source /root/autodl-tmp/activate-feature-circuits.sh
```

辅助文件只激活环境、设置缓存目录并进入仓库，不启动项目代码。

## 尚未执行

- 模型和 SAE 权重下载。
- `.py` 文件、项目导入测试、notebook、CUDA 计算测试和论文复现实验。
- 新研究方法实现和实验结果评价。

后续实验继续遵循固定研究方案，并等待用户明确授权运行。

## 本地保存的复现材料

`部署记录/2026-10-12_环境清单/` 保存：

- `constraints.txt`：本次核心版本约束。
- `requirements.lock.txt`：全部项目依赖及 SHA256。
- `installed.freeze.txt`：实际安装版本清单，包括环境管理基础包。
- `deployment.manifest.txt`、`system-packages.tsv`：主机、提交、Python、GPU 和系统依赖版本。
- `pip-check.txt`、`static-verification.txt`：元数据一致性和静态检查结果。
- `torch-cuda-library-links.txt`：CUDA 共享库链接检查。
- `disk-usage.txt`、`artifact-checksums.txt`：磁盘用量与锁文件、安装清单的校验值。

本记录的副本也保存在远程部署记录目录的 `deployment-notes.md`。安装过程日志保存在同一远程目录。
