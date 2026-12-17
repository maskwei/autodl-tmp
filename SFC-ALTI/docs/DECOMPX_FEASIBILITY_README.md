# OP-SAE + DecompX 归因优化前期可行性实验说明

实验复用已训练的 BERT 和 12 层 TopK SAE，测量逐 token 贡献压缩、归因忠实度和计算成本。真实实验按现有 SST-2 manifest 固定模型 revision，并按层检查 SAE 架构、hook、维度、TopK、模型指纹和权重哈希。

---

## 1. 目录与文件结构

- 核心算法包：`sfc_alti/decompx_feasibility/`
  - `decompx_core.py` 实现官方 AbsDot、`norm` 和按非零贡献分配的 `equal`。固定算子反向等价性检查使用独立的 `none` 和全位置均分的 `uniform`。
  - `sae_subspace.py`：复用现有 `load_any_sae` 的权重加载、hook 位置校验、动态活跃子空间提取，以及全部 8 种对照算子（严格区分 `SAE-Orth` 与 `OP-SAE`）+ `Oracle-SVD`
  - `compression_analysis.py` 记录向量误差、活跃字典有效秩、普通梯度目标误差和单 hook 压缩后真实 DecompX 下游分数的变化。
  - `lowrank_propagation.py` 实现因子化 FFN 和分块稠密对照。端到端路径继续使用稠密 Attention 和逐来源输出张量。
  - `complexity_and_profiler.py` 分别记录合成 FFN 块、预构建子空间条件和真实输入到逐 token logit 的计时。CUDA 下记录首调用、中位数、IQR、峰值显存和 OOM。
  - `orth_diagnosis.py` 在 `none` 下测量所用的冻结线性传播栈。谱结果带迭代收敛信息，并配对比较各方法的贡献误差和归因忠实度。
  - `metrics_and_eval.py`：复用项目 `evaluate_comp_suff` 协议的 Comp / Suff / AOPC / Spearman / NAE / 配对 Bootstrap 非劣效性检验
- 配置文件：`configs/decompx_feasibility_v1.yaml`
- 独立运行脚本：`scripts/decompx_feasibility/`
  - `run_exp0_decompx_baseline.py`（`decompx_baseline_v1`）
  - `run_exp1_sae_projection.py`（`decompx_sae_projection_v1`）
  - `run_exp2_lowrank_efficiency.py`（`decompx_lowrank_efficiency_v1`）
  - `run_exp3_orth_diagnosis.py`（`decompx_orth_diagnosis_v1`）
- 实验 Notebook：`notebooks/bert_sst2_circuit/38_BERT_DecompX_OP_SAE_Feasibility.ipynb`
- 单元测试：`tests/test_decompx_feasibility.py`
- 结果目录为 `results/decompx_feasibility/{research,fixture}/<experiment_id>/<split>/<sae_set>/<run_id>/`。同一目标目录已存在时，入口会拒绝覆盖。

真实样本从冻结分区的内部 `validation` 角色取互斥的 sanity-10 和 dev-128。PCA 只在内部 `train` 角色拟合。结果保存各样本 ID、文本哈希和模型指纹。Comp/Suff 及原始 AOPC 使用 ALTI 物理删词口径。逐 token Spearman 和 NAE 使用与归因目标相同的 logit 或 margin 删除效应。

---

## 2. 现有 SAE Hook 位置说明

现有 12 层 TopK SAE（`topk_k64_x16` / `topk_k32_x16`，字典宽度 $M=12288$）挂载在：

`bert.encoder.layer[l].attention.output.LayerNorm` 输出

它**恰好是第 $l$ 层 FFN 的输入侧**，但**不是 FFN 的输出侧**。两个相邻 SAE hook 之间跨越了：
`FFN (W1 -> GeLU_ZO -> W2) -> Residual -> LN2 -> Next-Layer Attention (跨位置混合 P^(l+1)) -> Residual -> LN1`。
Exp 2 的低秩计算发生在 FFN 输入侧。连续两个 hook 间全程低维的传播只在成本模型中讨论。

---

## 3. 正式 GPU 实验运行顺序（在 AutoDL 服务器上执行）

先运行 CPU 测试和 Exp 0 sanity。核对守恒、等价性和基线出表后，再运行 dev。四个阶段可使用同一运行标识定位结果，每个阶段和 SAE 组有独立路径。

```bash
cd /root/autodl-tmp/SFC-ALTI
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
export PYTHONDONTWRITEBYTECODE=1
RUN_ID="decompx-$(date -u +%Y%m%dT%H%M%SZ)"

"$PY" -m unittest discover -s tests -p test_decompx_feasibility.py -v
"$PY" scripts/decompx_feasibility/run_exp0_decompx_baseline.py --split sanity --device cuda --run-id "$RUN_ID"
```

通过 sanity 后，使用同一个 `RUN_ID`。

```bash
"$PY" scripts/decompx_feasibility/run_exp0_decompx_baseline.py --split dev --device cuda --run-id "$RUN_ID"
"$PY" scripts/decompx_feasibility/run_exp1_sae_projection.py --split dev --sae-set topk_k64_x16 --device cuda --run-id "$RUN_ID"
"$PY" scripts/decompx_feasibility/run_exp1_sae_projection.py --split dev --sae-set topk_k32_x16 --device cuda --run-id "$RUN_ID"
"$PY" scripts/decompx_feasibility/run_exp2_lowrank_efficiency.py --split dev --sae-set topk_k64_x16 --device cuda --run-id "$RUN_ID"
"$PY" scripts/decompx_feasibility/run_exp2_lowrank_efficiency.py --split dev --sae-set topk_k32_x16 --device cuda --run-id "$RUN_ID"
"$PY" scripts/decompx_feasibility/run_exp3_orth_diagnosis.py --split dev --sae-set topk_k64_x16 --device cuda --run-id "$RUN_ID"
```

> 交互式运行与可视化汇总请打开 `notebooks/bert_sst2_circuit/38_BERT_DecompX_OP_SAE_Feasibility.ipynb`。本阶段禁止触碰 `test-1000` 和保留测试集。
