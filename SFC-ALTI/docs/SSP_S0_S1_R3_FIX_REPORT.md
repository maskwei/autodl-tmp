# SSP 第一阶段第三轮修复报告（R3 Fix Report）

生成日期：2026-12-13  
适用范围：`SFC-ALTI` 项目中 Sparse Shapley Propagation（SSP v1）Stage S0 & S1 工程与测试代码（Schema 升级至 `2.0`）。  
修复依据：`docs/SSP_S0_S1_STATIC_REVIEW_R2_20261213.md` 中的 R1、R2、R3、R4 及第 3 节补充统计说明。

> **重要声明**：本次工作严格遵守本地不执行 Python / unittest / Notebook / 模型推理 / GPU 实验的约束，未连接 AutoDL 服务器，未修改既有独立审核报告与原始研究方案，所有测试与 GPU 实测均待上传服务器后执行。

---

## 1. 本次修复范围

严格限定于 SSP 第一阶段 **S0（数学/前向/系统/预检门控）** 与 **S1（冻结 8 句、M=4 单种子成本与初步共同位置干预预试）**，不涉及 S2–S5、B2 跨层传播、12 层完整传播、PCA/OP-SAE 新方法或 test-1000。保持 `Dense_Full`、`SAE_Full`、`Dense_Top32`、`SAE_Top32`、双输入 `[MASK]` 参考、固定预测类别 margin、`attention_output_ln` Hook、残差与遗漏分离及全部默认预算参数（`M=4, seed=42, bs=128, 60s/句, 2 GPUh`）不变。

---

## 2. 第二轮审核问题逐项对应表

| 审核项 | 原始原因 | R3 实际修改方案 | 涉及文件与关键函数 | 对应回归测试 |
|---|---|---|---|---|
| **R1：跨环境续跑与任务来源校验** | `s1_execution_spec` 仅含 `device_type`；`require_s0_gate` 未核验执行设备与软件/确定性设置；`_load_committed_tasks` 未验 `run_id`/`execution_spec_sha256`/文件名/重复键/内外一致；测试 24 跨目录复制任务 | 引入 `collect_execution_environment`（区分 `binding` 与 `audit`，含 GPU 型号/算力/显存/UUID/Torch/CUDA/cuDNN/dtype/TF32/确定性/CUBLAS）；在 preflight、S0、`manifest.json` 和 `s1_execution_spec` 全链路绑定环境；`_validate_task_envelope` 严格校验来源与身份；重写测试 24 在目标目录内构造合法任务并新增负向拒绝测试 | `assets.py` (`collect_execution_environment`, `compare_execution_environments`), `runner.py` (`require_s0_gate`, `_validate_task_envelope`, `_load_committed_tasks`, `_initialize_or_verify_run_files`) | `test_24`, `test_25`, `test_26`, `test_27` |
| **R2：重试预算、异常计时、崩溃恢复与 64 任务统计** | 预算仅由 `tasks/` 当前文件反推，重试归档后丢失旧耗时；异常 `metric=None` 不计预算且被算成未运行；B1 未启动时不出现在汇总中；缺并发写锁 | 建立不可覆盖 `attempt_history/`（每个任务尝试与共享 B1 干预独立记录 `attempt_id` 与外层同步 `elapsed_sec`，含异常/`KeyboardInterrupt`）；`shared_interventions/` 缓存共享干预避免多方法或重启重复计费；`run_dir_write_lock` 阻止并发写；未闭合 `in_progress` 尝试阻断静默 0 秒恢复；汇总固定构建 `2×4×8=64` 逻辑矩阵，明确区分 `unexecuted_budget_exhausted`、`pending_not_requested` 与 `exception` | `runner.py` (`run_dir_write_lock`, `_load_attempt_history`, `run_s1_stage`, `_aggregate_method_slice_matrix`, `build_s1_summary`) | `test_28`, `test_29`, `test_30`, `test_31` |
| **R3：Notebook 查看覆盖实验记录与 S0 失效冲突** | Notebook Cell 10/11/12 调用 `summarize_s1_run` 重写 `summary.json`，抹除 `warmup`、`session_newly_executed`、`budget_exhausted`；S0 异常时旧 `decision.md` 仍残留通过字样 | 持久化每次会话至 `sessions/<session_id>.json`（保存 `warmup`、请求范围、新增/跳过/重试/失败数与耗时）；拆分纯只读 `build_s1_summary` / `load_s1_summary_readonly` 与显式写入 `summarize_s1_run`；Notebook 10/11/12 与 CLI `--stage view` 默认严格只读；S0 启动及异常时同步失效 `summary.json`/`decision.md` | `runner.py` (`_load_sessions`, `build_s1_summary`, `load_s1_summary_readonly`, `summarize_s1_run`, `run_s0_stage`), `39_BERT_SSP_Feasibility.ipynb` (Cells 10–12), `scripts/run_ssp_feasibility.py` | `test_31` |
| **R4：配置缓存、trial 参数一致性、独立测试门控与严格确定性探针** | `config_core_fingerprint` 漏掉 `runtime`/`shapley`/`interventions` 导致缓存旧 `fcfg`；`trial` 未传全干预参数与 CLI seed/timeout；Cell 4 单元测试未绑定门控；Check 22 仅记录确定性开关未断言为真 | 建立四级指纹（`asset_resource_fingerprint`, `config_core_fingerprint`, `config_resolved_fingerprint`, `ssp_code_fingerprint`+`ssp_test_fingerprint`）；统一 `resolve_effective_execution_params` 供 trial/S1/CLI/Notebook 共用；新增 `run_preflight_unit_tests` 与 `require_preflight_gate` 绑定 `preflight.json`（含零 skip 要求且无递归）；Check 22 显式断言严格确定性并探测 Dense scatter 路径 | `assets.py` (`configure_strict_determinism`, `asset_resource_fingerprint`, `config_resolved_fingerprint`, `resolve_effective_execution_params`, `ssp_test_fingerprint`), `sanity.py` (Check 22), `runner.py` (`run_preflight_unit_tests`, `require_preflight_gate`, `run_single_sample_trial`), `39_BERT_SSP_Feasibility.ipynb` (Cells 1–7) | `test_32`, `test_33`, `test_34` |
| **P1-计时重叠**：`aggregation_time` 混入 GPU 等待 | 在 `_sync_device` 前启动 `aggregation_time`，与 CUDA Event 重叠 | 新增第 4 个 CUDA Event `ev3` 独立记录 `gpu_aggregation_time`；单独记录 `sync_wait_time`；在 `_sync_device` 之后记录 `host_reduction_time`；`aggregation_time = gpu_aggregation_time + host_reduction_time`；显式标记 `stage_timings_additive=False` 且以 `total_wall_clock_time` 为唯一总耗时 | `shapley.py` (`permutation_shapley`), `profiler.py` (`MethodTimingRecord`), `runner.py` (`_run_one_method_on_sample`, `write_timing_csv`) | `test_22`, `test_35` |
| **P1-联盟与零玩家统计** | 首轮中途超时仍报唯一联盟精确等于 2；零玩家送入两行却记一行 | 零玩家分支仅向 `value_fn` 发送 1 行（逻辑唯一=1，物理行数=1）；`compute_exact_unique_coalitions` 纳入中断前缀 `aborted_perm_prefix_length`；区分 `theoretical_coalition_space_size/log2`、`completed_perms_unique_coalition_count`、`exact_unique_coalition_count`、`physical_forward_states` 与 `unique_coalition_scope`；千状态耗时零除保护返回 `None` | `shapley.py` (`PermutationShapleyResult`, `compute_exact_unique_coalitions`, `permutation_shapley`), `runner.py` | `test_35` |
| **P1-配对统计与结论强度** | 缺有效/排除配对原因与选择偏差提示 | 配对输出 `planned_pairs`、`valid_pairs`、`excluded_pairs`、`exclusion_reason_counts`、`per_sample_paired_speedups`、`selection_bias_warning`；0 配对时所有 speedup 为 `None`；`decision.md` 严控 S1 结论边界 | `runner.py` (`build_s1_summary`, `_render_decision_markdown`) | `test_31` |

---

## 3. 修改文件清单与关键函数位置

| 相对路径（相对于 `SFC-ALTI`） | 变更类型 | 关键新增/修改符号 |
|---|---|---|
| `configs/ssp_feasibility_v1.yaml` | 修改 | `schema_version: "2.0"` |
| `sfc_alti/ssp_feasibility/assets.py` | 修改 | `SSP_SCHEMA_VERSION`, `configure_strict_determinism`, `collect_execution_environment`, `compare_execution_environments`, `asset_resource_fingerprint`, `config_resolved_fingerprint`, `resolve_effective_execution_params`, `ssp_test_fingerprint` |
| `sfc_alti/ssp_feasibility/profiler.py` | 修改 | `MethodTimingRecord`（新增 `gpu_aggregation_time`, `host_reduction_time`, `sync_wait_time`） |
| `sfc_alti/ssp_feasibility/shapley.py` | 修改 | `PermutationShapleyResult`, `compute_exact_unique_coalitions`, `permutation_shapley`（4-event 拆分、零玩家单行、中断前缀精确唯一计数） |
| `sfc_alti/ssp_feasibility/sanity.py` | 修改 | `run_systems_and_negative_s0_checks` 中 Check 22 严格确定性断言 + Dense scatter 探针 |
| `sfc_alti/ssp_feasibility/runner.py` | 修改 | `run_dir_write_lock`, `run_preflight_unit_tests`, `require_preflight_gate`, `_validate_task_envelope`, `_load_attempt_history`, `run_s0_stage`, `run_single_sample_trial`, `run_s1_stage`, `build_s1_summary`, `load_s1_summary_readonly`, `summarize_s1_run` |
| `sfc_alti/ssp_feasibility/__init__.py` | 修改 | 导出上述 R3 新增公共接口 |
| `scripts/run_ssp_feasibility.py` | 修改 | 新增 `--stage preflight / view / rebuild-summary`、干预 CLI 覆盖参数与严格确定性初始化 |
| `tests/test_ssp_feasibility.py` | 修改 | 保留并升级原 24 项测试，新增 `test_25`–`test_35`（共 35 个测试方法覆盖全部 A–E 回归类别） |
| `notebooks/bert_sst2_circuit/39_BERT_SSP_Feasibility.ipynb` | 修改 | 12 单元完整适配预检门控、双层配置指纹缓存、统一参数解析与只读查看 Cell 10–12 |
| `docs/SSP_FEASIBILITY_README.md` | 修改 | 更新 Schema v2.0 运行机制、预算公式、兼容性与 AutoDL 运行顺序 |
| `docs/SSP_S0_S1_R3_FIX_REPORT.md` | 新增 | 本修复报告 |

---

## 4. 新增持久化数据字段及含义

- **`preflight.json`**：`schema_version`, `status`, `passed`, `code_sha256`, `test_sha256`, `environment`, `tests_run`, `passed_count`, `failed_count`, `error_count`, `skipped_count`。
- **`attempt_history/*.json`**：`attempt_id`, `attempt_number`, `session_id`, `is_shared_intervention`, `start_time_utc`, `end_time_utc`, `elapsed_sec`, `status`, `timeout_status`, `oom_status`, `exception_type`, `exception_message`, `execution_spec_sha256`, `environment_fingerprint_sha256`, `task_envelope`（崩溃恢复用）。
- **`sessions/<session_id>.json`**：`requested_slices`, `requested_methods`, `warmup`, `newly_executed`, `skipped_existing`, `retried_tasks`, `failed_tasks`, `session_task_elapsed_sec`, `session_shared_intervention_sec`, `cumulative_budget_elapsed_sec`, `budget_exhausted`, `status`。
- **`metrics.jsonl` / `timing.csv`**：`attempt_id`, `aborted_perm_prefix_length`, `theoretical_coalition_space_size`, `theoretical_coalition_space_log2`, `completed_perms_unique_coalition_count`, `unique_coalition_scope`, `physical_forward_states`, `gpu_aggregation_time`, `host_reduction_time`, `sync_wait_time`, `stage_timings_additive`。

---

## 5. 预算累计与断点恢复示例

假设同一 B1 样本 `s0` 执行如下：
1. 首次运行计算共享 B1 干预耗时 **5.0s**（落盘 `shared_interventions/B1__s0.json` 与 `attempt_history/shared_intervention__...`），随后方法第 1 次尝试超时耗时 **65.0s**（落盘 `attempt_history/task__...__att001` 与 `tasks/`）。此时总预算累计 = `65 + 5 = 70.0s`。
2. 启用 `--retry-failed` 重试：共享 B1 干预命中校验缓存（**0.0s 新增**），第 1 次任务指针归档至 `tasks_archive/`，第 2 次尝试成功耗时 **30.0s**（新增 `attempt_history/task__...__att002` 并原子更新 `tasks/`）。此时总预算累计 = `65 + 30 + 5 = 100.0s`，有效完成样本数仍为 `1`（绝不重复计样本）。
3. 第三次重复 `--resume`：跳过已完成任务，总预算仍为 **100.0s**。
4. 若进程在写入闭合 `attempt_history` 后、`tasks/` 更新前崩溃，重启时自动由 `attempt_history` 嵌入信封恢复指针，**不重跑、不重计**；若 `kill -9` 留下 `status="in_progress"`，则阻断静默 0 秒恢复。

---

## 6. S0、trial、S1 门控关系

```text
configure_strict_determinism
        │
        ▼
run_preflight_unit_tests ──▶ preflight.json (绑定 code/test/env, skip=0)
        │ (require_preflight_gate)
        ▼
run_s0_stage (22 项检查) ──▶ checks.json (绑定 code/env/model/SAE/samples)
        │ (require_s0_gate = require_preflight_gate + checks.json 校验)
        ├──▶ run_single_sample_trial (sanity_0, 独立文件, 不污染 tasks/)
        └──▶ run_s1_stage (8 句冻结 dev, 单目录单配置单环境锁 + 单写者锁)
```

---

## 7. 已完成静态检查、未运行测试与尚待 AutoDL 验证的风险

### 7.1 已完成的本地静态检查
- 逐文件源码审计与跨模块调用链核对（CLI、Notebook、Python API、测试）。
- `git status` 检查确认未修改任何无关项目文件、权重或既有审核文档。
- PowerShell JSON 解析验证 `39_BERT_SSP_Feasibility.ipynb` 结构合法且全部 `RUN_*` 默认 `False`。

### 7.2 尚未执行的测试（须在 AutoDL 服务器执行）
- `tests/test_ssp_feasibility.py` 全部 35 个测试方法（`test_01`–`test_35`，本地严禁运行 Python）。
- 真实 BERT-base + `topk_k64_x16` 的 Stage S0（22 项检查）、单句 trial 与 Stage S1（8 句 A & B1）。

### 7.3 尚待 AutoDL 验证的风险与已知局限
1. **CUDA 严格确定性兼容性**：不同 PyTorch/CUDA 镜像下 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `BERT` 局部前向/倍增前缀扫描的实际运行表现需在服务器 `--stage probe-gpu` 与 `--stage s0` 实测确认。
2. **GPU UUID 可获取性**：部分虚拟化/容器化 AutoDL 环境可能无法通过 `props.uuid` 或 `nvidia-smi` 获取物理 UUID，此时 `gpu_uuid_verified=False`，仅通过型号/算力/显存/SM 数绑定硬件。
3. **`kill -9` / 断电局限**：操作系统强制终止进程无法触发 Python 异常计时钩子，因此未闭合尝试的精确 GPU 耗时客观不可观测，本实现选择阻断静默恢复而非伪造耗时。
4. **M=4 统计局限**：S1 默认 `M=4` 仅用于工程成本摸底，不代表蒙特卡洛估计收敛或同误差加速比。
