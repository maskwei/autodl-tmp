# SSP Phase 2 第三轮针对性修复报告（R3）

日期：2026-12-14  
范围：基于 `docs/SSP_PHASE2_STATIC_REVIEW_R2_20261214.md` 与 R3 修复任务要求，对 SSP Phase 2（`SSP-2: L10 → L11 → Output`）实施第三轮针对性源码修复、回归测试扩充、Notebook/CLI 联动更新及本地静态核查。  
说明：本轮严格遵守本地约束，未在本地运行 Python、unittest、pytest、Notebook 或 GPU 模型推理，未修改第一阶段历史实验数据、模型/SAE 权重及原始审核报告。

---

## 问题追踪表（R3-01 至 R3-11）

| 问题编号 | 问题描述 | 修改文件 | 具体函数 | 回归测试 | 当前状态 |
|---|---|---|---|---|---|
| R3-01 | 单元测试 07 与真实 TopK `>=` 并列激活语义冲突 | `tests/test_ssp_propagation.py` | `test_07_vector_residual_projection_orthogonal_and_zero_error`, `test_topk_tied_threshold_preserves_all_equal_maxima` | `test_07_*`, `test_topk_tied_threshold_preserves_all_equal_maxima` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-02 | 多运行完成率分母先过滤有效任务导致高估完成率、丢弃全失败方法 | `sfc_alti/ssp_propagation/reporting.py`, `sfc_alti/ssp_propagation/persistence.py` | `summarize_multi_run_stability`, `_classify_task_bucket`, `build_single_run_experiment_plan` | `test_27_multi_run_completion_rate_counterexample_8x3_and_missing_plan` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-03 | A 与 B2 中间层玩家逐项映射核验、三级独立守恒检查与数学失败阻断 | `sfc_alti/ssp_propagation/intermediate.py`, `sfc_alti/ssp_propagation/propagation.py`, `sfc_alti/ssp_propagation/runner.py` | `SAEIntermediateTarget.__init__`, `DenseIntermediateTarget.__init__`, `verify_task_math_validity`, `_build_top_summary_meta` | `test_24_b2_alignment_catches_corruption_and_allows_reordering`, `test_25_three_level_conservation_and_nonfinite_rejection` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-04 | P1 单句诊断只看 SAE-B2、多运行 H4 用 `not any_nonfinite` 替代守恒/恒等核验、H1 未对称拦截 SAE 选择性缺失 | `sfc_alti/ssp_propagation/reporting.py`, `sfc_alti/ssp_propagation/evaluation.py` | `build_single_run_snapshot`, `_audit_run_gates`, `evaluate_phase2_decision_criteria`, `summarize_multi_run_stability` | `test_27_*`, `test_28_mode_isolation_h4_gates_and_sae_missingness` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-05 | 顶层 A 局部失败终止整组对照实验；共享干预已封存后二次关闭掩盖原异常 | `sfc_alti/ssp_propagation/runner.py` | `TopLayerDependencyError`, `_is_unrecoverable_global_error`, `run_ssp2_stage` | `test_31_end_to_end_fixture_integration_top_failure_isolation_and_resume`, `test_32_shared_intervention_sealed_attempt_fault_injection` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-06 | 多种子统计共同种子配对、模式 A/B/C 隔离、跨运行兼容性、A 玩家空间身份与 CLI 参数生效 | `sfc_alti/ssp_propagation/reporting.py`, `sfc_alti/ssp_propagation/config.py`, `sfc_alti/ssp_propagation/runner.py`, `scripts/summarize_ssp_propagation.py` | `summarize_multi_run_stability`, `_select_independent_mode_c_pairs`, `resolve_player_space_info`, `main` | `test_27_*`, `test_28_*`, `test_21_*` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-07 | B2 完整冷启动硬预算模式与事后分类区分、顶层/内层完整遥测统一汇总与显存口径 | `sfc_alti/ssp_propagation/propagation.py`, `sfc_alti/ssp_propagation/runner.py`, `sfc_alti/ssp_propagation/config.py`, `sfc_alti/ssp_propagation/reporting.py` | `run_propagated_B2`, `resolve_ssp2_execution_params`, `_build_top_summary_meta`, `materialize_run_reports` | `test_20_*`, `test_29_hard_cold_budget_aborts_before_inner_and_cpu_stage_timing` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-08 | `intermediate.py` 使用 CPU `perf_counter` 包围异步 CUDA 操作 | `sfc_alti/ssp_propagation/intermediate.py`, `sfc_alti/ssp_propagation/propagation.py` | `_IntermediateStageTimer`, `SAEIntermediateTarget.evaluate_from_z`, `DenseIntermediateTarget.evaluate_from_z`, `IdentityIntermediateTarget.evaluate_from_z` | `test_29_hard_cold_budget_aborts_before_inner_and_cpu_stage_timing` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-09 | 顶层 A 缓存载荷与 attempt 严格防篡改、续跑 `planned_methods` 校验、预检失败失效旧 summary | `sfc_alti/ssp_propagation/persistence.py`, `sfc_alti/ssp_propagation/runner.py` | `save_top_layer_cache`, `load_top_layer_cache_strict`, `save_experiment_plan`, `run_preflight_p0`, `run_ssp2_stage` | `test_30_top_layer_cache_rejects_tamper_wrong_attempt_and_failed_attempt`, `test_31_*` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-10 | P0 小博弈 A/B1/B2 端点与精确守恒纳入硬门控；反向排列配对一致性与配对标准误 | `sfc_alti/ssp_propagation/exact.py`, `sfc_alti/ssp_propagation/local_games.py`, `sfc_alti/ssp_propagation/propagation.py`, `sfc_alti/ssp_propagation/runner.py` | `run_small_game_mc_calibration`, `_mc_permutation_shapley_small_game`, `run_streaming_permutation_shapley`, `compute_explicit_edge_matrix_propagation`, `run_p0_checks` | `test_26_small_game_a_endpoints_and_antithetic_edge_consistency` | 已实现；已完成静态检查；测试已编写，尚未运行；等待 AutoDL 验证 |
| R3-11 | Notebook 40 与 CLI/配置完整联通（含 P0→P1→P2→P3 门控、模式 A/B/C、跨预算与只读汇总） | `notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb`, `scripts/run_ssp_propagation.py`, `scripts/summarize_ssp_propagation.py`, `configs/ssp_propagation_v2.yaml` | Notebook Cell 1–10, `parse_args`, `main` | Notebook JSON 静态解析校验；CLI/配置参数静态核查 | 已实现；已完成静态检查；等待 AutoDL 验证 |

---

## 1. 本轮修改文件清单

本轮仅修改 Phase 2 相关文件，**未修改任何第一阶段公共代码（`sfc_alti/ssp_feasibility/*`、`sfc_alti/topk_sae.py` 等均保持原样）**：

1. `sfc_alti/ssp_propagation/config.py`
2. `sfc_alti/ssp_propagation/intermediate.py`
3. `sfc_alti/ssp_propagation/local_games.py`
4. `sfc_alti/ssp_propagation/exact.py`
5. `sfc_alti/ssp_propagation/propagation.py`
6. `sfc_alti/ssp_propagation/persistence.py`
7. `sfc_alti/ssp_propagation/runner.py`
8. `sfc_alti/ssp_propagation/evaluation.py`
9. `sfc_alti/ssp_propagation/reporting.py`
10. `configs/ssp_propagation_v2.yaml`
11. `scripts/run_ssp_propagation.py`
12. `scripts/summarize_ssp_propagation.py`
13. `notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb`
14. `tests/test_ssp_propagation.py`
15. `docs/SSP_PHASE2_R3_FIX_REPORT.md`（本报告）

---

## 2–4. 逐项原始原因、修复方式与准确位置

### R3-01：单元测试 07 数学预期错误
- **原始原因**：`test_07_vector_residual_projection_orthogonal_and_zero_error` 构造单位编解码 `k=1` TopKSAE 与输入 `z_mid = [3.0, 1.0, 3.0, 0.0]`。真实 `sfc_alti/topk_sae.py:48-56` 采用 `pre * (pre >= thr)`，并列最大值 `3.0` 会同时保留，使 `a(S)=[3,0,3,0]`、`e(S)=[0,1,0,0]`，正交残差范数为 `0.0`，而非原测试断言的 `3.0`。
- **修复方式**：不改动真实 `TopKSAE`，将 `test_07` 的 `z_mid` 改为 `[3.0, 1.0, 2.0, 0.0]`（此时 `a(S)=[3,0,0,0]`、`e(S)=[0,1,2,0]`、`b_e=0.5`、`g_mid=0.75`、正交残差范数 `2.0`），同步更新注释与断言；新增独立测试 `test_topk_tied_threshold_preserves_all_equal_maxima` 专门验证并列阈值保留及 `nnz > k` 时的动态玩家统计。同时静态核查确认 Phase 2 全模块均未假设 `nnz == K` 或固定 `K` 玩家数组。
- **修改位置**：`tests/test_ssp_propagation.py`（`test_07_vector_residual_projection_orthogonal_and_zero_error`、`test_topk_tied_threshold_preserves_all_equal_maxima`）。

### R3-02：多运行完成率分母错误
- **原始原因**：`reporting.py:summarize_multi_run_stability()` 先按 `_is_valid_on_time_task()` 过滤失败任务，再收集 `planned_samples_union`，并以 `len(sent_wall) / len(planned_samples_union)` 计算完成率，导致 8 句 × 3 种子中某方法每句丢 1 个种子仍显示 `100%`，且全失败方法直接从 `groups` 消失。
- **修复方式**：新增 `persistence.py:build_single_run_experiment_plan()` 落盘 `experiment_plan.json`；在 `summarize_multi_run_stability()` 中先于过滤建立完整计划网格（支持显式 `experiment_plan` 或从各 run 的 `experiment_plan.json`/`manifest.json`+`sample_ids.json` 构造，并标注 `plan_coverage_scope` 与 `missing_run_ids`），对每个计划任务归入互斥桶（`on_time_valid` / `math_failed` / `timeout` / `oom` / `dependency_failed` / `exception` / `budget_exhausted_unexecuted` / `missing_run` / `pending`），分别输出 `task_completion_rate`、`complete_seed_sample_rate` 与 `paired_completion_rate` 以及全部 14 项计数；全失败方法始终保留在 `groups` 中。
- **修改位置**：`sfc_alti/ssp_propagation/reporting.py`（`summarize_multi_run_stability`, `_classify_task_bucket`）、`sfc_alti/ssp_propagation/persistence.py`（`build_single_run_experiment_plan`, `save_experiment_plan`, `load_experiment_plan`）。

### R3-03：A 与 B2 中间层玩家映射及三级独立守恒核验
- **原始原因**：`SAEIntermediateTarget` / `DenseIntermediateTarget` 仅按 `top_layer_records` 索引读取分母，未校验缺失玩家、重复玩家、错误 `feature_id`/`position`、端点激活与差值篡改、残差向量不一致；`verify_task_math_validity()` 仅比较 `sum(phi_B2)+unassigned` 与内部推导的 `total_top_sum`，未独立核验真实 `delta_margin`。
- **修复方式**：在 `SAEIntermediateTarget.__init__` 与 `DenseIntermediateTarget.__init__` 中按唯一身份 `(player_type, position, feature_id)` 对齐（允许合法重排序），逐项核验 `original_activation`、`reference_activation`、`endpoint_delta`、`decoded_increment_norm`、重算活跃支持集合完整性、重复项与 SAE `expected_delta_e` 向量，产出 `alignment_report`；在 `propagation.py:verify_task_math_validity()` 中检查 `top_layer_alignment.alignment_ok`、全部关键数值显式有限性及三级独立守恒（`g(empty)≈0, g(full)≈sum(R_A)-unassigned`；`sum(phi_B2)+unassigned≈sum(R_A)`；独立锚定 `sum(phi_B2)+unassigned≈delta_margin`）。任一硬条件失败均设 `math_valid=False`，阻止缓存复用与进入主质量统计。
- **修改位置**：`sfc_alti/ssp_propagation/intermediate.py`（`SAEIntermediateTarget.__init__`, `DenseIntermediateTarget.__init__`）、`sfc_alti/ssp_propagation/propagation.py`（`verify_task_math_validity`, `run_propagated_B2`）、`sfc_alti/ssp_propagation/runner.py`（`_build_top_summary_meta`）。

### R3-04：H1/H4 研究判定与 P1 单句诊断门控
- **原始原因**：`reporting.py` 在多运行中用 `not gs["any_nonfinite"]` 替代守恒与恒等验证；P1 单句只检查 `B2_SAE_Full` 数学状态；`evaluation.py` 仅拦截 `dense_completion_rate < 1.0` 而未拦截 `sae_completion_rate < 1.0`。
- **修复方式**：
  - P1 在 `build_single_run_snapshot()` 中严格区分 `DIAGNOSTIC_OK` / `DIAGNOSTIC_INCOMPLETE` / `DIAGNOSTIC_FAILED`（永不输出正式 H1/H4 PASS），要求 preflight/P0 通过、全部计划方法按时完成且 `math_valid=True`、必需诊断齐全、且 B1 与 `B2_Identity` 在相同玩家哈希与排列前缀下数值等价。
  - 多运行在 `summarize_multi_run_stability()` 中对每个 run 重新核验 `preflight.json`、`checks.json`、`manifest.json`、`sample_ids.json`、`attempt_history/`、`tasks/`，将真实 `h4_p0_valid`、`h4_identity_passed`、`h4_math_valid`、`paired_completion_rate` 传入 `evaluate_phase2_decision_criteria()`；H1 对称拦截 Dense 或 SAE 任一方选择性缺失并标注 `completion_advantage_only`，明确区分 `DIAGNOSTIC_ONLY` / `PILOT` / `FULL`。
- **修改位置**：`sfc_alti/ssp_propagation/reporting.py`（`_audit_run_gates`, `build_single_run_snapshot`, `summarize_multi_run_stability`）、`sfc_alti/ssp_propagation/evaluation.py`（`evaluate_phase2_decision_criteria`）。

### R3-05：顶层 A 异常隔离与共享干预防二次关闭
- **原始原因**：`runner.py` 中 `_get_or_compute_top_layer()` 位于任务 `try` 外，Dense-A 局部失败直接中断整个 stage 跳过 SAE-B2；共享干预 `store.close_attempt()` 之后若 `save_shared_interventions()` 抛出异常会进入 `except` 再次调用 `close_attempt()`，掩盖原始错误。
- **修复方式**：新增 `TopLayerDependencyError` 与 `_is_unrecoverable_global_error()`，区分全局不可恢复错误（安全停止）与局部顶层失败（记录 `dependency_timeout` / `dependency_oom` / `dependency_math_failed` / `dependency_failed`，含 `dependency_method_id`、`dependency_attempt_id`、`dependency_elapsed_sec`、`inner_executed=False`、`inner_elapsed_sec=0.0`，以 0 秒 attempt 封存避免重复计费，然后继续后续独立方法与样本）；共享干预增加 `iv_attempt_sealed` 保护，绝不二次关闭已封存 attempt。
- **修改位置**：`sfc_alti/ssp_propagation/runner.py`（`TopLayerDependencyError`, `_is_unrecoverable_global_error`, `run_ssp2_stage`）。

### R3-06：多种子统计、共同种子配对、跨运行兼容性与玩家空间身份
- **原始原因**：跨运行均值直接对各自成功种子求平均；模式 C 混入模式 A/B 观察到的所有 seed pair；A 任务被标记 `source_layer=10` 导致玩家哈希与 L10 冲突；CLI `--seeds` 未生效。
- **修复方式**：
  - 保留 `(seed_A, seed_inner)` 双种子键；配对 MAE 仅在句内**共同有效种子集合**上求均值，同时报告 `sae_only_completed_seed_pairs`、`dense_only_completed_seed_pairs`、`missing_seed_pairs`、`coverage_warning` 以及 `complete_seeds_only` 与 `common_seeds` 两个口径。
  - 配对加速保留逐 `(sample, seed_pair)` 墙钟比中位数主口径（`per_sample_seed_speedup`），另独立报告句级聚合加速（`sentence_aggregated_speedup`）。
  - 新增 `_select_independent_mode_c_pairs()` 严格隔离模式 A/B/C，绝不将共享 `seed_A` 或 `seed_inner` 的组合混充模式 C。
  - 新增 `resolve_player_space_info()` 为每个任务记录 `player_layer`、`player_space`、`game_kind`，修正 A 任务 `source_layer=inter_l`，按 `(player_space, sample_id)` 核验 `player_manifest_hash` 及同 `(M, seed)` 排列前缀。
  - 跨运行合并校验 `algorithm_version`、`code_sha256`、`test_sha256`、`model_fingerprint`、`sae_checkpoint_hashes`、`sae_hook`、`compute_dtype`、`dataset/split`、样本元数据、共享干预哈希与设备指纹（跨设备禁止混合计算加速）。
  - CLI `--seeds`、`--seed-pairs`、`--stability-mode`、`--experiment-plan` 全部接入 `summarize_multi_run_stability()`。
- **修改位置**：`sfc_alti/ssp_propagation/reporting.py`、`sfc_alti/ssp_propagation/config.py`、`sfc_alti/ssp_propagation/runner.py`、`scripts/summarize_ssp_propagation.py`。

### R3-07：B2 完整冷启动预算与顶层/内层统一遥测
- **原始原因**：内层始终获得完整 `timeout_sec`，未区分硬冷启动预算与事后分类模式；顶层缓存的状态数/批次/显存未统一纳入 B2 冷启动总量。
- **修复方式**：新增 `budget_mode` 配置项（`post_hoc_cold_classification` 与 `hard_cold_budget`）：在 `hard_cold_budget` 模式下进入内层前计算 `remaining_budget = timeout_sec - T_A`，若 `<= 0` 直接跳过内层并记录 `inner_executed=False` 与 `over_budget_zero_perm`；同时在 `top_layer_cache` 保存完整 A 遥测并在 B2 输出 `cold_total_forward_states`、`cold_total_forward_batches`、`cold_total_wall_time`、`cached_inner_forward_states`、`cached_inner_forward_batches`、`cached_inner_wall_time` 及 `serial_stage_max_peak_memory_bytes = max(A_peak, inner_peak)`（绝不相加串行阶段峰值显存）。
- **修改位置**：`sfc_alti/ssp_propagation/propagation.py`、`sfc_alti/ssp_propagation/runner.py`、`sfc_alti/ssp_propagation/config.py`、`sfc_alti/ssp_propagation/reporting.py`。

### R3-08：GPU 分段计时正确性
- **原始原因**：`intermediate.py` 在 CUDA 上直接用 `time.perf_counter()` 包围异步 SAE encode/decode。
- **修复方式**：新增 `_IntermediateStageTimer`，CUDA 上记录 `torch.cuda.Event(enable_timing=True)` 并按 `flush_interval=64` 批量同步读取（单次 `sync_wait_time` 独立记录，避免逐操作同步和事件无限增长），CPU 上继续使用 `time.perf_counter()`；区分 `full_diagnostics` 与 `minimal_diagnostics`（后者仍保留核心非有限值安全检查），并显式输出 `timing_backend` 与 `timing_semantics`。
- **修改位置**：`sfc_alti/ssp_propagation/intermediate.py`、`sfc_alti/ssp_propagation/propagation.py`。

### R3-09：缓存、恢复与账本完整性
- **原始原因**：`load_top_layer_cache_strict()` 未校验全载荷摘要、attempt 的 `run_id/sample_id/method_id/execution_spec_sha256/completion_status`、`math_valid`、`M_A` 完成排列数及 `wall_time_sec` 有限性；续跑未核对 `planned_methods`；预检失败未标记旧 `summary.json` 失效。
- **修复方式**：顶层缓存新增全载荷 `payload_sha256` 并交叉核验 attempt 全部归属与完成状态；续跑校验 `req_methods ⊆ existing_man["planned_methods"]`（允许计划内子集续跑，拒绝混入未计划方法）；`run_preflight_p0` 失败时自动标记已有 `summary.json` 为失效。
- **修改位置**：`sfc_alti/ssp_propagation/persistence.py`、`sfc_alti/ssp_propagation/runner.py`。

### R3-10：P0 精确校准硬条件与反向排列配对
- **原始原因**：P0 未将 A 小博弈端点及 A/B1/B2 精确校准守恒与有限性纳入 `checks.json` 硬通过条件；`exact.py:_mc_permutation_shapley_small_game()` 固定 `antithetic=False` 与外部 `compute_explicit_edge_matrix_propagation()` 不一致，且 `local_games.py` 未按排列对计算反向排列标准误。
- **修复方式**：`run_small_game_mc_calibration()` 输出并校验 `reconstructed_empty_error`、`reconstructed_full_error`、`exact_v_empty`、`exact_v_full`、`exact_conservation_error`、`finite_check`、`hard_checks_passed`，`run_p0_checks()` 将 A/B1/B2 校准硬条件全部写入 `checks.json` 门控；`_mc_permutation_shapley_small_game()` 支持 `precomputed_perms` 与 `antithetic`，`run_streaming_permutation_shapley()` 在 `antithetic=True` 时拒绝奇数 `M` 并以相邻配对均值 `(2k, 2k+1)` 作为独立单元计算 Welford 方差与标准误（主实验默认仍为 `antithetic=False`）。
- **修改位置**：`sfc_alti/ssp_propagation/exact.py`、`sfc_alti/ssp_propagation/local_games.py`、`sfc_alti/ssp_propagation/propagation.py`、`sfc_alti/ssp_propagation/runner.py`。

### R3-11：Notebook 40 与 CLI/配置联通
- **修复方式**：更新 `40_BERT_SSP_Propagation.ipynb`（保留中文说明，所有昂贵开关默认 `False`，严格 Preflight → P0 → P1 落盘门控 → P2 冻结 8 句 → P3 模式 A/B/C 与 `M_inner∈{16,32,64}` 跨预算比较，只读汇总完全从磁盘重建），同步更新 `configs/ssp_propagation_v2.yaml`、`scripts/run_ssp_propagation.py` 与 `scripts/summarize_ssp_propagation.py`。

---

## 5. 数学公式与代码对应关系

- 真实固定目标差值：$\Delta m = m(x) - m(x^0)$ → `capture.delta_margin`（`local_games.py` / `propagation.py`）。
- 顶层 A 守恒：$\sum_j R_j^{11} \approx \Delta m$ → `verify_task_math_validity(kind="A")`。
- 直接 B1 守恒：$\sum_i \phi_i^{\text{B1}} \approx \Delta m$ → `verify_task_math_validity(kind="B1")`。
- 中间层标量化（无无条件 $\varepsilon$ 篡改分母）：
  - SAE：$a(S) = \text{Enc}_{11}(z(S))$，$e(S) = z(S) - \text{Dec}_{11}(a(S))$，$b_j(S) = (a_j(S) - a_j(0)) / \Delta a_j$，$b_e(S) = \langle e(S)-e(0), \Delta e \rangle / \|\Delta e\|_2^2$，$g(S) = \sum_j R_j^{11} b_j(S) + R_e^{11} b_e(S)$ → `SAEIntermediateTarget.evaluate_from_z()`。
  - Dense：$g_{\text{dense}}(S) = \sum_j R_j^{11} (z_j(S)-z_j(0)) / \Delta z_j$ → `DenseIntermediateTarget.evaluate_from_z()`。
- B2 三级独立守恒（`verify_task_math_validity(kind="B2")`）：
  1. $g(\emptyset) \approx 0$，$g(N) \approx \sum R_A - \text{unassigned\_signed\_mass}$；
  2. $\sum_i \phi_i^{\text{B2}} + \text{unassigned\_signed\_mass} \approx \sum R_A$；
  3. 独立核验 $\sum_i \phi_i^{\text{B2}} + \text{unassigned\_signed\_mass} \approx \Delta m$。
- 稳定性指标：$\text{relative\_l1}(x, y) = \frac{2\|x-y\|_1}{\|x\|_1 + \|y\|_1 + 10^{-8}}$（仅用于统计比较，绝不进入传播分母）→ `stability.py:symmetric_relative_l1()`。
- 误差阈值：$\delta = 0.05 \times s$（$s$ 为共同评价样本的真实联合干预效应均值）→ `evaluation.py:evaluate_phase2_decision_criteria()`。

---

## 6. 共享缓存与首次执行的预算口径

1. **算法独立冷启动口径（主完成率与公平速度比较）**：$T_{\text{cold}} = T_A + T_{\text{inner}}$（含首次玩家构造，不含共享干预评估）；前向状态与批次数同样输出 `cold_total_forward_states = A_states + inner_states` 与 `cold_total_forward_batches = A_batches + inner_batches`。
2. **算法顶层缓存复用口径（附加报告）**：$T_{\text{cached}} = T_{\text{inner}}$，配合 `cached_completion_status` 与 `cached_inner_forward_states/batches`。
3. **实验总预算账本（`budget_accounting`）**：按 `attempt_history/` 中所有已封存且互斥的 attempt 墙钟求和（`task_attempts_elapsed_sec + shared_intervention_elapsed_sec + top_layer_cache_elapsed_sec`），完整保留失败、重试、超时与 OOM 回退成本，绝不重复计费 A 顶层、B2 内层或共享干预。参考前向时间与预热时间单独记录，不混称端到端耗时。

---

## 7. 跨运行计划分母的实现

- 单运行创建时落盘 `experiment_plan.json`，记录每个计划任务唯一键 `(stage, sample_id, method_id, source_layer, intermediate_layer, M_A, M_inner, seed_A, seed_inner)`。
- 跨运行 `summarize_multi_run_stability()` 先从显式 `--experiment-plan`（若有）或各 run 的 `experiment_plan.json`/`manifest.json`+`sample_ids.json` 构建完整计划网格，再应用 `--seeds`/`--seed-pairs` 过滤，最后映射所有已提交任务（含失败记录）。
- 无显式跨运行计划时标记 `plan_coverage_scope = "observed_runs_only_unverified_grid"`，明确提示无法确认未传入目录的缺失情况；有显式计划时精确统计 `missing_run_ids` 与 `missing_run_task_count`。

---

## 8. 三类随机种子模式实现

- **模式 A（固定顶层）**：`seed_A=1043`, `seed_inner ∈ {42, 43, 44}` → `mode_A_fixed_top_varying_inner`。
- **模式 B（固定内层）**：`seed_inner=42`, `seed_A ∈ {1043, 1044, 1045}` → `mode_B_fixed_inner_varying_top`。
- **模式 C（独立端到端重复）**：`[(1043,42), (1044,43), (1045,44)]` → `mode_C_independent_seed_pairs`（通过 `_select_independent_mode_c_pairs()` 严格要求 `seed_A` 与 `seed_inner` 一一独立配对，绝不将模式 A 与模式 B 合并冒充模式 C）。
- 三模式共享同一物理 `(M_A, M_inner, seed_A, seed_inner)` 目录映射规则，避免重复计算和重复计费，跨运行重复提交同一物理键直接报错拒绝。

---

## 9. 新增测试与覆盖范围（共 32 个测试方法）

保留原有 22 个测试（修正 `test_07` 与 `test_20` 受控时钟），新增 10 个 R3 回归与集成测试：
- `test_topk_tied_threshold_preserves_all_equal_maxima`（R3-01 并列阈值与动态非固定 K 玩家）
- `test_24_b2_alignment_catches_corruption_and_allows_reordering`（R3-03 缺失/重复/错 ID/改激活/改差值/错残差向量/合法重排序）
- `test_25_three_level_conservation_and_nonfinite_rejection`（R3-03 守恒但偏离真实 margin、非有限误差拒绝）
- `test_26_small_game_a_endpoints_and_antithetic_edge_consistency`（R3-10 小博弈 A 端点硬检查、反向排列奇数 M 拒绝、配对 SE 及显式边一致性）
- `test_27_multi_run_completion_rate_counterexample_8x3_and_missing_plan`（R3-02/R3-06 8×3 反例 16/24 与 0/8、缺失种子惩罚、共同种子配对）
- `test_28_mode_isolation_h4_gates_and_sae_missingness`（R3-04/R3-06 模式 A+B 不污染模式 C、SAE 选择性缺失、过期 P0、缺失未分配份额）
- `test_29_hard_cold_budget_aborts_before_inner_and_cpu_stage_timing`（R3-07/R3-08 硬冷启动预算提前中止、CPU 分段计时与最小诊断模式）
- `test_30_top_layer_cache_rejects_tamper_wrong_attempt_and_failed_attempt`（R3-09 缓存防篡改、总和不变交换贡献拦截、跨样本/失败 attempt 拒绝）
- `test_31_end_to_end_fixture_integration_top_failure_isolation_and_resume`（R3-05/R3-09/15F 完整端到端链路、Dense-A 失败后 SAE-B2 继续、只读重建、合法子集续跑与非法方法拒绝）
- `test_32_shared_intervention_sealed_attempt_fault_injection`（R3-05.3 共享干预封存后写入失败不二次关闭、保留原异常）

---

## 10. 已保留的前两轮修复

以下 R1/R2 已确认修复均完整保留：
1. 第一阶段真实函数导入（`select_stratified_dev_samples` 等）。
2. `sae_sets` 配置适配与 `backend_override` 传递接口。
3. `_single_mask_reference()` 单样本 `pos_infos` 列表解包。
4. 第一阶段 `s1_timing_8` 冻结 8 句校验与复用。
5. `GroupedSmallGame` 跨位置完整端点补全与独立残差玩家。
6. 顶层 A 与 B2 内层互斥非重叠预算计费。
7. 真实 TopKSAE 编解码、双参考非零差值、完整动态活跃集合、显式边矩阵等价性、恒等中间层与所有既有容差。

---

## 11. 仍然存在的已知限制

1. CUDA Event 分段计时仅在真实 GPU（AutoDL）上触发，本地 CPU fixture 走 `cpu_perf_counter` 分支，需在 AutoDL 上实测确认零 CUDA 同步回归。
2. 硬冷启动预算模式（`hard_cold_budget`）在已提交 GPU batch 内无法抢占中断，实际中止发生在 batch/排列边界，超出时间通过 `total_wall_clock_time` 诚实记录。
3. 8 句 pilot 实验仍仅属于探索性工程判断（`PILOT`），无法替代更大规模独立验证集得出正式确认结论。
4. 尚未在 AutoDL 上执行本轮 32 个单元测试与真实 BERT/SAE P0–P3 运行。

---

## 12. 本地静态检查结果

已完成（未执行本地 Python）：
- 逐文件复读全部修改的 14 个源码/测试/脚本/配置/Notebook 文件，核对函数签名、关键字参数、返回类型与数据字段名一致性。
- 静态追踪发现并修复了两处潜在单测隐患：`test_20` 受控时钟在 4 chunk 下的调用次数溢出（改为上限封顶单调时钟精确测试 `10s + 55s = 65s > 60s`）；`test_31`/`test_32` 的 `base_cfg` 补充 `length_policy: "skip"` 以匹配 `sfc_alti/model_loader.py:68`。
- 使用 PowerShell `ConvertFrom-Json` 验证 `40_BERT_SSP_Propagation.ipynb` JSON 合法（共 20 个 cell，无旧输出残留）。
- 使用 PowerShell 正则扫描确认 `tests/test_ssp_propagation.py` 包含 32 个 `test_*` 方法，与 `run_preflight_p0` 的计数逻辑一致。

---

## 13. 尚未执行的服务器验证

以下验证均**尚未执行**，等待上传至 AutoDL 后运行：
1. `tests/test_ssp_propagation.py` 全部 32 项单元测试与集成测试。
2. CUDA Event 分段计时与真实 GPU 显存峰值记录。
3. 真实 BERT + L10/L11 TopK SAE（`topk_k64_x16`）的 `check-assets`、`preflight`、`P0`、`P1`、`P2`、`P3`。
4. Phase 1 `s1_timing_8` 冻结清单与服务器端 SST-2 validation 数据的实际匹配核验。

---

## 14. 上传 AutoDL 所需文件清单

将以下本地文件覆盖上传至 AutoDL 对应目录（`/root/autodl-tmp/SFC-ALTI/`）：

- `sfc_alti/ssp_propagation/config.py`
- `sfc_alti/ssp_propagation/intermediate.py`
- `sfc_alti/ssp_propagation/local_games.py`
- `sfc_alti/ssp_propagation/exact.py`
- `sfc_alti/ssp_propagation/propagation.py`
- `sfc_alti/ssp_propagation/persistence.py`
- `sfc_alti/ssp_propagation/runner.py`
- `sfc_alti/ssp_propagation/evaluation.py`
- `sfc_alti/ssp_propagation/reporting.py`
- `configs/ssp_propagation_v2.yaml`
- `scripts/run_ssp_propagation.py`
- `scripts/summarize_ssp_propagation.py`
- `notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb`
- `tests/test_ssp_propagation.py`
- `docs/SSP_PHASE2_R3_FIX_REPORT.md`

---

## 15. AutoDL 最小验证命令

```bash
cd /root/autodl-tmp/SFC-ALTI
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# 1. 资产完整性检查
python scripts/run_ssp_propagation.py --stage check-assets

# 2. 真实单元测试预检（32 项全部运行，0 skipped）
python scripts/run_ssp_propagation.py --stage preflight --run-id ssp_v2_p1_smoke_k64

# 3. P0 数学与 A/B1/B2 小博弈精确校准门控
python scripts/run_ssp_propagation.py --stage P0 --run-id ssp_v2_p1_smoke_k64

# 4. P1 单句全方法（8 种方法）诊断
python scripts/run_ssp_propagation.py --stage P1 --run-id ssp_v2_p1_smoke_k64

# 5. 只读查看 P1 诊断结果
python scripts/run_ssp_propagation.py --stage view --run-id ssp_v2_p1_smoke_k64
```

---

## 16–17. P0、P1、P2、P3 运行顺序与继续/停止条件

1. **Preflight → P0**：
   - **继续条件**：`preflight.json` 为 `passed`（32/32，0 skipped），且 `checks.json` 为 `passed`（全部合成校准、局部前向、恒等中间层、显式边矩阵及 A/B1/B2 小博弈端点与精确守恒通过）。
   - **停止条件**：任意单测或 P0 项失败，立即停止，禁止运行 P1。
2. **P1（单句 8 方法）**：
   - **继续条件**：`summary.json` 中 `decision.H4.status == "DIAGNOSTIC_OK"`（8 种方法全部按时完成、`math_valid=True`、无非有限值、A-B2 玩家对齐通过、B1 与 `B2_Identity` 等价）。
   - **停止条件**：出现 `DIAGNOSTIC_INCOMPLETE`、`DIAGNOSTIC_FAILED`、任意非有限值或对齐失败，立即停止排查，禁止运行 P2/P3。
3. **P2（固定 8 句，`M_A=64, M_inner=32, seed_A=1043, seed_inner=42`）**：
   - **继续条件**：账本无未封存 attempt，所有成功任务 `math_valid=True`，无非有限值，如出现 Dense 超时或顶层依赖失败已如实落盘且 SAE-B2 正常完成。
   - **停止条件**：出现未预期的数学守恒失败、缓存完整性异常或全局预算异常耗尽。
4. **P3（多预算 `M_inner∈{16,32,64}` × 模式 A / B / C）**：
   - 先跑模式 A（`seed_A=1043, seed_inner∈{42,43,44}`），再按需补跑模式 B（`seed_inner=42, seed_A∈{1043,1044,1045}`）与模式 C（`(1044,43), (1045,44)` 复用 `(1043,42)`）。
   - 使用 `scripts/summarize_ssp_propagation.py --run-dirs ... --stability-mode A/B/C --seed-pairs ...` 生成跨运行只读汇总。

---

## 18. 实验完成后的下载目录及必要文件

从 AutoDL 下载目录：`results/ssp_propagation_v2/research/<run_id>/`

必要文件清单：
- `manifest.json`
- `experiment_plan.json`
- `sample_ids.json`
- `config_resolved.yaml`
- `environment.json`
- `preflight.json`
- `checks.json`
- `exact_calibration.jsonl`
- `summary.json`
- `decision.md`
- `timing.csv`
- `paired_comparisons.csv`
- `metrics.jsonl`
- `interventions.jsonl`
- `propagation_diagnostics.jsonl`
- `failures.jsonl`
- `attempt_history/` 与 `tasks/`（用于本地独立复核账本与预算）
- `player_contributions/`（如需本地复算特征级稳定性与 B2-vs-B1 对齐）
