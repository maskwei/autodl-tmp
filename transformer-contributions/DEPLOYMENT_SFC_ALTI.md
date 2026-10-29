# ALTI 部署记录（服务器 132）

完成时间：2026-10-19T15:56:52+08:00

已完成部署，沿用现有 SFC uv 环境。原有 138 个 Python 包版本全部保留，新增 7 个辅助包；依赖检查通过。

1. ALTI 仓库：`/root/autodl-tmp/transformer-contributions`。
2. 官方来源：https://github.com/mt-upc/transformer-contributions ，提交：`4f89039821c95fe618fa0f63beb783ba72b49485`。浅克隆，51 个受版本管理文件已全部检出。
3. Python 环境：`/root/autodl-tmp/envs/feature-circuits`；解释器：`/root/autodl-tmp/envs/feature-circuits/bin/python`。
4. Jupyter 内核：`Python (feature-circuits uv)`，内部名称 `feature-circuits-uv`；原有 Jupyter 服务在 8888 端口运行，无需重新安装或启动。

| 检查项 | 当前版本 | 本次操作 |
|---|---|---|
| Python | 3.10.18 | 保持 |
| torch | 2.4.1+cu121 | 保持 |
| transformers | 4.45.2 | 保持 |
| datasets | 2.21.0 | 保持 |
| nnsight | 0.3.7 | 保持 |
| dictionary-learning | 0.1.0 | 保持 |
| numpy | 1.26.4 | 保持 |
| pandas | 2.3.3 | 保持 |
| captum | 0.9.0 | 新增 |

新增包完整清单：

| 软件包 | 版本 |
|---|---|
| captum | 0.9.0 |
| ipywidgets | 8.1.9 |
| jupyterlab-widgets | 3.0.17 |
| pyaml-env | 1.2.2 |
| python-dotenv | 1.2.4 |
| seaborn | 0.13.2 |
| widgetsnbextension | 4.0.16 |

SciPy 1.15.3、scikit-learn 1.7.2 已存在，未重装。

安装先使用全体已有包的精确版本约束执行 dry-run，再按预演结果固定新增包版本安装。记录保存在 `/root/autodl-tmp/alti-deploy-20261019-NTtK7k`。

验证结果：

- `uv pip check`：145 个包，全部依赖兼容。
- SFC 9 个核心模块，以及 torch、Transformers、nnsight、dictionary_learning、ALTI 等共 25 个模块：导入通过。
- SFC 29 个受版本管理文件 SHA-256 与安装前一致，原有工作区修改状态也完全一致。未覆盖 SAE、模型、电路或实验结果。
- ALTI 原有受版本管理源码无修改，无需兼容性补丁。仅新增 `smoke_bert_sfc.py`、`SFC_ALTI_start.ipynb` 和本记录。
- CPU 上随机初始化的 2 层微型 BERT（20,386 参数）：ALTI 贡献矩阵和 rollout 形状均为 `[2, 8, 8]`，有限、非负、每行和约为 1；最大行和误差 1.1920928955078125e-07。
- 包装器输出 logits 与模型直接前向一致，forward hooks 已清理，Captum Saliency 形状 `[1, 8, 32]`，结果有限且非零。
- 起步笔记本在原有 `feature-circuits-uv` 新建临时内核内，3 个代码单元全部执行通过；验证后已关闭该临时内核。
- BERT 测试使用随机权重，仅验证软件通路；未验证预训练模型归因质量，未下载模型、训练模型或重跑任何 SFC 实验，未执行 GPU 实验。

后续使用：

从 AutoDL 控制台打开服务器 132 已有的 JupyterLab，在文件浏览器中进入 `/root/autodl-tmp/transformer-contributions`，打开 `SFC_ALTI_start.ipynb`，选择 `Python (feature-circuits uv)` 并运行全部单元。笔记本内包含不自动执行的预训练 BERT 示例。ALTI 上游配置使用 `./src/config.yaml`，导入前应切换到 ALTI 仓库根目录，起步笔记本已处理。

SSH 终端可执行：

```bash
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" "$PY" /root/autodl-tmp/transformer-contributions/smoke_bert_sfc.py
/root/autodl-tmp/.local/bin/uv pip check --python "$PY"
```

如果需要通过本地浏览器访问，可在本地另开终端建立端口转发（沿用现有 Jupyter 登录凭据）：

```powershell
ssh -N -L 8890:127.0.0.1:8888 autodl-cqa1-132
```

浏览器访问：http://localhost:8890/lab/tree/autodl-tmp/transformer-contributions/SFC_ALTI_start.ipynb

原版 `Text_classification.ipynb` 的默认模型为 DistilBERT，会加载在线模型和数据。使用 BERT 时可改为 `model_name = "bert"`；预训练模型应处于 `eval()` 模式，并使用 `attn_implementation="eager"`。本次没有运行原论文全量实验或训练脚本。

融合准备状态：已具备在同一解释器中开展 SFC + ALTI 算法融合开发的环境条件。ALTI 官方实现针对 BERT / RoBERTa / DistilBERT 等编码器；SFC 已有 Pythia-70M 属于解码器，模块映射、LayerNorm / 残差与因果注意力贡献计算仍需后续适配。本次未实现融合算法。

快照与审计：

- 安装前包清单：`/root/autodl-tmp/sfc_before_alti.txt`。
- 安装后包清单：`/root/autodl-tmp/sfc_after_alti.txt`。
- 完整解析、安装和验证日志：`/root/autodl-tmp/alti-deploy-20261019-NTtK7k`。
- 数值与模块验证：`/root/autodl-tmp/alti-deploy-20261019-NTtK7k/validation.json`。
- Jupyter 执行验证：`/root/autodl-tmp/alti-deploy-20261019-NTtK7k/notebook.validation.json`。
