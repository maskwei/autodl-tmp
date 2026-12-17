# SSP v1（S0 & S1）第一阶段可行性实验使用与架构说明（Schema v2.0 · R3 修复版）

本文档说明 `sfc_alti/ssp_feasibility/`、`scripts/run_ssp_feasibility.py`、`tests/test_ssp_feasibility.py` 与 `notebooks/bert_sst2_circuit/39_BERT_SSP_Feasibility.ipynb` 的工程架构、门控机制、预算账本、只读查看规范以及 AutoDL 服务器运行顺序。

- 研究方案依据：`docs/SSP_FEASIBILITY_PLAN_v1.md`
- 独立静态审核记录：`docs/SSP_S0_S1_STATIC_REVIEW_20261213.md`、`docs/SSP_S0_S1_STATIC_REVIEW_R2_20261213.md`
- 第三轮修复报告：`docs/SSP_S0_S1_R3_FIX_REPORT.md`

---

## 1. 核心机制与架构（Schema v2.0）

### 1.1 三级强门控（CLI / Notebook / Python API 一致）

正式执行必须按顺序通过三级门控，**任何入口均不提供生产旁路开关**：

1. **环境与严格确定性初始化**（`configure_strict_determinism`）：
   - CUDA 模式下要求 `CUBLAS_WORKSPACE_CONFIG` 为 `:4096:8` 或 `:16:8`。
   - 启用 `torch.use_deterministic_algorithms(True, warn_only=False)`、`cudnn.deterministic=True`、`cudnn.benchmark=False`，并关闭 `allow_tf32` 以保证 FP32 严格一致。
2. **Preflight 正式单元测试门控**（`preflight.json`）：
   - 由 `run_preflight_unit_tests` 运行全部 `tests/test_ssp_feasibility.py`，启动前立即将 `preflight.json` 置为 `running/passed=False`。
   - 要求 `tests_run >= 1`、`failed_count == 0`、`error_count == 0`、`skipped_count == 0`（必需测试被 skip 不得视为通过）。
   - 绑定 `run_id`、`run_dir_resolved`、`code_sha256`、`test_sha256` 以及完整执行环境指纹。
3. **S0 真实模型与系统门控**（`checks.json`）：
   - `run_s0_stage` 启动前强制调用 `require_preflight_gate`，并立即将 `checks.json` 置为 `running`、同步失效旧 `summary.json` / `decision.md`。
   - 通过全部 22 项检查（18 项数学/BERT 局部前向等价 + OOM 无重计 + 可控时钟边界 + 端点篡改负例 + 严格确定性前缀与 Dense scatter 探针）后写入 `passed` 并绑定执行环境指纹。

### 1.2 统一执行环境指纹（Binding vs Audit）

`collect_execution_environment` 严格区分两类字段：

- **必须一致的绑定字段（`binding`）**：`backend`、`device_type`、`gpu_name`、`gpu_compute_capability`、`gpu_total_memory_bytes`、`gpu_multi_processor_count`、`gpu_uuid`、`gpu_uuid_verified`、`torch_version`、`cuda_runtime_version`、`cudnn_version`、`compute_dtype`、`deterministic_algorithms_enabled`、`deterministic_algorithms_warn_only`、`cudnn_deterministic`、`cudnn_benchmark`、`cuda_matmul_allow_tf32`、`cudnn_allow_tf32`、`cublas_workspace_config`。
- **仅审计元数据（`audit`）**：`timestamp_utc`、`platform`、`python_version`、`device_str`、`device_index`、`pid`、`git_commit`、`git_dirty`（不破坏同机合法续跑）。
- **GPU UUID 缺失策略**：若运行环境无法查询物理 GPU UUID，记录 `gpu_uuid=None, gpu_uuid_verified=False, gpu_uuid_policy="uuid_unavailable_model_and_spec_bound_only"`，绝不声称已验证同一张物理卡；若已知 UUID 不同或一侧缺失一侧存在，直接拒绝续跑。
- **跨环境拒绝**：CPU S0 无法放行 CUDA S1，fixture S0 无法放行 hf S1，不同 GPU 型号、Torch/CUDA/cuDNN、dtype 或确定性设置均被拒绝。

### 1.3 trial 与 S1 统一参数解析

`resolve_effective_execution_params` 为 `run_single_sample_trial`、`run_s1_stage`、CLI 和 Notebook 39 的唯一参数解析入口，明确区分：
- `shapley_seed`（排列采样种子，默认 42）
- `data_seed`（分层抽样种子，默认 42）
- `intervention_seed`（B1 位置干预子集种子，默认 1042）

`trial` 仅运行 `sanity_0` 并落盘至 `trial_single_sample_<slice>.json`，绝不写入 `tasks/` 或 `attempt_history/`。

---

## 2. 尝试历史、预算公式、重试与崩溃恢复

### 2.1 不可覆盖尝试历史 vs 最终有效任务指针

- **`attempt_history/`**：每次实际执行（任务尝试或共享 B1 干预）分配唯一 `attempt_id`，启动前写入 `status="in_progress"`，结束或异常时（含 Python exception、OOM、`KeyboardInterrupt`）在同步外层计时保护下闭合为真实 `elapsed_sec`。重试永不删除或覆盖旧尝试记录。
- **`tasks/<slice>__<sample_id>__<method>.json`**：保存该任务的最新有效结果指针，包含完整来源字段（`schema_version`、`run_id`、`execution_spec_sha256`、`environment_fingerprint_sha256`、`sample_manifest_sha256`、`attempt_id`、`attempt_number`、`completion_status`）。加载前逐项校验文件名、内外身份、样本合法性与禁止重复键。
- **`shared_interventions/B1__<sample_id>.json`**：同一 B1 样本的真实位置干预结果持久化缓存，多方法及续跑复用时 **0 重复计费**。
- **单写者锁（`.run.lock`）**：同一 `run_dir` 禁止并发写入。

### 2.2 预算计算公式与口径

$$\text{TotalBudgetElapsed} = \sum_{a \in \text{ClosedTaskAttempts}} \text{elapsed\_sec}(a) + \sum_{s \in \text{ClosedSharedInterventions}} \text{elapsed\_sec}(s)$$

- 纳入总预算（默认 `2.0 GPU hours = 7200s`）：全部实际任务尝试（含 `completed_on_time`、`completed_over_budget`、`timeout_partial`、`over_budget_zero_perm`、`oom_failed`、`exception`、`interrupted` 及全部重试前失败耗时）+ 实际执行的共享 B1 干预耗时。
- 单独审计（不混入单句归因成本）：模型/SAE 加载与 `warmup`（持久化于 `sessions/<session_id>.json`）。
- 预算耗尽前自动停止启动新样本、新方法、新重试与新共享干预；未开始的切面（例如 A 耗尽预算后的 B1）在 64 任务矩阵中明确显示 `0/8` 且标记为 `unexecuted_budget_exhausted`。

### 2.3 中断恢复与 `kill -9` 局限

- 若尝试已闭合但 `tasks/` 指针或汇总表未更新，加载时可从 `attempt_history/` 嵌入信封无损恢复且不重复计费。
- 若发生 `kill -9` 或断电导致 `attempt_history/` 中存在 `status="in_progress"` 的未闭合尝试，系统**禁止静默按 0 秒恢复**，将明确阻断续跑并列出未闭合 `attempt_id`（无法精确观测被强杀进程的已消耗 GPU 时间，需人工排查或启用新 `run_id`）。

---

## 3. 只读查看与显式重建

- **默认只读查看**（Notebook Cell 10/11/12 与 CLI `--stage view` / `--stage summarize`）：调用 `load_s1_summary_readonly`，**绝不修改磁盘上任何正式文件**，保留 `warmup`、`latest_session`、`budget_accounting` 等全部记录，且支持在无 CUDA 机器上离线查看历史结果。若 `checks.json` 已失效（如 S0 重跑失败），只读视图会即时渲染 `BLOCKED_AT_S0`，绝不展示过期通过结论。
- **显式重建汇总**：仅在需要修复受损报表时运行 `python scripts/run_ssp_feasibility.py --stage rebuild-summary --run-id <run_id>`（或 `summarize_s1_run(..., write_artifacts=True)`），从 `attempt_history/`、`tasks/`、`sessions/` 重建，不会将 `warmup` 或会话统计重置为 `null`。

---

## 4. 新旧运行目录兼容性

- 本版持久化格式已升级至 **`schema_version: "2.0"`**（新增 `preflight.json`、`attempt_history/`、`sessions/`、`shared_interventions/` 与完整环境绑定指纹）。
- 旧 `schema_version: "1.0"` 运行目录不会被静默视为兼容，加载或续跑时会明确报错提示启用新 `run_id`，旧目录文件保持原样不被删除或覆盖。

---

## 5. AutoDL 服务器正确运行顺序

上传至 `/root/autodl-tmp/SFC-ALTI` 后，在全新运行目录（如 `ssp_v1_s0s1_k64_r3`）依次执行：

```bash
cd /root/autodl-tmp/SFC-ALTI

# 1. 静态检查模型、数据分区与 L10/L11 TopK SAE 资产
python scripts/run_ssp_feasibility.py --stage check-assets --run-id ssp_v1_s0s1_k64_r3

# 2. 目标 CUDA 设备严格确定性前缀与 Dense scatter 探针
python scripts/run_ssp_feasibility.py --stage probe-gpu --device cuda --run-id ssp_v1_s0s1_k64_r3

# 3. 正式单元测试预检（持久化绑定代码/测试/环境的 preflight.json）
python scripts/run_ssp_feasibility.py --stage preflight --device cuda --run-id ssp_v1_s0s1_k64_r3

# 4. 真实 BERT + SAE Stage S0（22 项检查，通过后生成 checks.json）
python scripts/run_ssp_feasibility.py --stage s0 --device cuda --run-id ssp_v1_s0s1_k64_r3 --resume

# 5. 单句 sanity_0 试跑 A 与 B1（与 S1 共用参数解析器，不污染 8 句任务账本）
python scripts/run_ssp_feasibility.py --stage trial --slices A B1 --device cuda --run-id ssp_v1_s0s1_k64_r3 --resume

# 6. 冻结 8 句分层开发集正式 S1（先 A 后 B1；同目录同配置同环境支持分阶段续跑）
python scripts/run_ssp_feasibility.py --stage s1 --slices A --device cuda --run-id ssp_v1_s0s1_k64_r3 --resume
python scripts/run_ssp_feasibility.py --stage s1 --slices B1 --device cuda --run-id ssp_v1_s0s1_k64_r3 --resume

# 7. 只读查看汇总（可随时离线执行，不修改任何文件）
python scripts/run_ssp_feasibility.py --stage view --run-id ssp_v1_s0s1_k64_r3
```

---

## 6. 主要输出字段与阶段研究结论边界

- **`timing.csv` / `metrics.jsonl` 关键新增字段**：`attempt_id`、`aborted_perm_prefix_length`、`theoretical_coalition_space_log2`、`completed_perms_unique_coalition_count`、`unique_coalition_scope`、`physical_forward_states`、`gpu_aggregation_time`、`host_reduction_time`、`sync_wait_time`、`stage_timings_additive=False`（强调 `total_wall_clock_time` 是唯一权威总耗时，CUDA Event 阶段耗时与 `sync_wait_time` 不可相加）。
- **本阶段允许得出的结论**：仅限 S0 局部博弈数学与前向等价性验证，以及 S1（8 句、M=4 单种子）在当前冻结硬件与预算下的初步工程计算成本、按时完成率与初步共同位置干预误差诊断。
- **本阶段禁止得出的结论**：不得宣称已证明 12 层完整 SSP 可行、已证明同估计误差下达到相同加速、已证明 SAE 特征具备单义性、已证明优于 OP-SAE/AttnLRP 或已完成因果电路验证；且严禁使用切面 A 干预误差为不同表示排忠实度名次。
