# SSP Phase 2 第四轮定向修复报告（R4 最终上线前修复）

日期：2026-12-14  
范围：严格针对第三轮独立静态审核指出的 **R4-01 至 R4-06** 六项问题实施最小必要修复、补充对应回归测试并完成静态自查。  
约束确认：未新增研究方法，未改动核心 Shapley 数学定义、动态稀疏玩家构造、残差投影公式、H1/H4 阈值或 `configs/ssp_propagation_v2.yaml`；未修改 Phase 1 历史结果、模型/SAE 权重、冻结样本或原始审核报告；未在本地运行 Python/unittest/Notebook。

---

## 1. 六项修复追踪表

| 编号 | 原问题 | 实际修改文件 | 修改函数 | 修复方式 | 回归测试 | 当前状态 |
|---|---|---|---|---|---|---|
| R4-01 | `test_31` 与 `test_32` 在采集模拟环境指纹前未调用 `configure_strict_determinism()`，独立子进程预检可能触发环境指纹不一致 | `tests/test_ssp_propagation.py` | `test_31_end_to_end_fixture_integration_top_failure_isolation_and_resume`, `test_32_shared_intervention_sealed_attempt_fault_injection` | 在构造模拟 `preflight.json`/`checks.json` 前按正式运行器相同 `seed`/`device`/`backend`/`compute_dtype` 调用 `configure_strict_determinism()`，并在 `finally` 中恢复 PyTorch 确定性全局状态 | `test_31_*`, `test_32_*` | 已实现；已完成静态检查；已编写回归测试；尚未运行；等待 AutoDL 验证 |
| R4-02 | `build_single_run_snapshot()` 的 P1 诊断仅检查 `planned_methods` 导致只跑部分方法也能拿到 `DIAGNOSTIC_OK`，且缺失任务易误判为 `DIAGNOSTIC_FAILED` | `sfc_alti/ssp_propagation/reporting.py` | `build_single_run_snapshot` | 强制核对完整 `P1_SMOKE_METHODS` 8 种方法（计划与实际落盘均须齐全）；缺失方法/任务或超时无明确数学错返回 `DIAGNOSTIC_INCOMPLETE`，明确数学失败或 Identity 不等价返回 `DIAGNOSTIC_FAILED`，8 方法全通过且 gate 有效才返回 `DIAGNOSTIC_OK`；核实 Notebook 40 `_assert_p1_diagnostic_ok_from_disk()` 直接复用该统一快照 | `test_33_p1_requires_all_eight_smoke_methods_for_diagnostic_ok` | 已实现；已完成静态检查；已编写回归测试；尚未运行；等待 AutoDL 验证 |
| R4-03 | `b2_vs_b1_paired_completion_rate` 未作为独立门控参与 H4 最终决策，B1 大量缺失时仍可能给出 H4 `PASS` | `sfc_alti/ssp_propagation/evaluation.py`, `sfc_alti/ssp_propagation/reporting.py` | `evaluate_phase2_decision_criteria`, `build_single_run_snapshot`, `summarize_multi_run_stability` | 在 `evaluate_phase2_decision_criteria()` 新增 `h4_paired_completion_rate: Optional[float] = None` 参数；单运行（P2/P3/P4）与多运行（同预算及跨预算各自对应的 SAE-B2 vs SAE-B1）均按原始计划分母计算并传入；缺失或 `< 1.0` 时（在明确数学失败优先级之后）返回 `INCONCLUSIVE` | `test_34_h4_paired_completion_rate_gate_24_vs_6_and_full_pass` | 已实现；已完成静态检查；已编写回归测试；尚未运行；等待 AutoDL 验证 |
| R4-04 | Identity 检查仅对存在键求 `all()` 导致单侧缺失误判通过；过期 P0 未同步阻断 H1 `PASS` | `sfc_alti/ssp_propagation/reporting.py`, `sfc_alti/ssp_propagation/evaluation.py` | `_audit_run_gates`, `build_single_run_snapshot`, `summarize_multi_run_stability`, `evaluate_phase2_decision_criteria` | 强制显式检查 `REQUIRED_IDENTITY_CHECK_KEYS = ("identity_intermediate_SAE", "identity_intermediate_Dense")` 严格布尔三态（`True`/`False`/`None`），禁止 `None is not False` 或 `all([])` 放行；新增 `run_gates_valid` 同步阻断过期/缺失/失败 Preflight 或 P0 下的 H1 与 H4 `PASS` | `test_35_identity_three_state_and_stale_p0_block_h1_and_h4` | 已实现；已完成静态检查；已编写回归测试；尚未运行；等待 AutoDL 验证 |
| R4-05 | 跨运行兼容性检查未覆盖 `budget_mode`、`batch_size`、`oom_fallback_batch_sizes`、`timeout_per_method_sample_sec`、`antithetic`、`collect_full_diagnostics`、`use_cls_query_opt`、`source_layer`、`intermediate_layer` 等实际影响公平性的参数，且缺失键被静默跳过 | `sfc_alti/ssp_propagation/reporting.py`, `tests/test_ssp_propagation.py` | `summarize_multi_run_stability`, `_make_full_compat_exec_spec` | 在 `reporting.py` 定义 `REQUIRED_EXEC_SPEC_COMPAT_KEYS` 与 `REQUIRED_EFFECTIVE_PARAM_COMPAT_KEYS` 严格核对 `manifest["execution_spec"]` 与 `effective_params` 全部必检字段（显式允许 `run_id`/`seed_A`/`seed_inner`/`M_A`/`M_inner`/`planned_methods` 合法变化），缺失或不匹配时抛出 `RuntimeError` 指明字段名、双方 `run_id` 与实际值；同步补齐 `test_21`/`test_27` 测试 fixture 完整配置 | `test_36_cross_run_config_compatibility_rejects_mismatched_budget_or_batch_size` | 已实现；已完成静态检查；已编写回归测试；尚未运行；等待 AutoDL 验证 |
| R4-06 | Preflight/P0 失效、运行中、失败或异常后，旧 `summary.json` 中的 `decision` 与 `decision.md` 仍可能残留历史 `PASS` 或 `DIAGNOSTIC_OK` | `sfc_alti/ssp_propagation/runner.py` | `_refresh_derived_reports_on_gate_change`, `run_preflight_p0`, `run_p0_checks` | 新增 `_refresh_derived_reports_on_gate_change()`，在 Preflight 失效旧 P0 / 失败 / 异常及 P0 启动运行 / 失败 / 异常时统一通过 `materialize_run_reports()`（及安全回退）同步刷新 `summary.json` 与 `decision.md`，保留 `session_meta` 与全部原始账本/任务文件，记录扁平 `gate_invalidation` 防无限嵌套 | `test_37_gate_invalidation_updates_summary_and_decision_md_preserving_ledger` | 已实现；已完成静态检查；已编写回归测试；尚未运行；等待 AutoDL 验证 |

---

## 2. 修改文件清单

### 2.1 本轮（R4）实际修改、必须上传至 AutoDL 的文件

1. `sfc_alti/ssp_propagation/evaluation.py`：新增 `h4_paired_completion_rate` 与 `run_gates_valid` 门控及严格三态 Identity 判定（R4-03、R4-04）。
2. `sfc_alti/ssp_propagation/reporting.py`：修复 P1 完整 8 方法门控（R4-02）、单/多运行 H4 独立配对完成率传递（R4-03）、Identity 严格三态与运行 gate 校验（R4-04）、跨运行全配置兼容性检查（R4-05）。
3. `sfc_alti/ssp_propagation/runner.py`：新增 `_refresh_derived_reports_on_gate_change()` 并在 `run_preflight_p0()` 与 `run_p0_checks()` 的失效/运行/失败/异常分支同步刷新 `summary.json` 与 `decision.md`（R4-06）。
4. `tests/test_ssp_propagation.py`：修复 `test_31`/`test_32` 确定性初始化（R4-01），补齐 `test_21`/`test_27` 完整 `execution_spec` fixture（R4-05），新增 `test_33`–`test_37` 覆盖 R4-02 至 R4-06。

### 2.2 本轮新增的修复报告

5. `docs/SSP_PHASE2_R4_FIX_REPORT.md`（本文件）

### 2.3 本轮未修改、无需因 R4 重复上传的文件

- `sfc_alti/ssp_propagation/config.py`、`persistence.py`、`propagation.py`、`intermediate.py`、`local_games.py`、`exact.py`、`stability.py`、`diagnostics.py`、`__init__.py`
- `configs/ssp_propagation_v2.yaml`
- `scripts/run_ssp_propagation.py`、`scripts/summarize_ssp_propagation.py`
- `notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb`（已核实 `_assert_p1_diagnostic_ok_from_disk()` 直接复用 `build_single_run_snapshot()`，无需重复修改）
- `sfc_alti/ssp_feasibility/*`、`sfc_alti/topk_sae.py`、`results/*`

### 2.4 若 AutoDL 尚未部署完整 Phase 2（首次部署完整清单）

除上述 2.1 中 4 个文件外，还需一并上传：
- `sfc_alti/ssp_propagation/` 目录全部文件（`__init__.py`, `config.py`, `diagnostics.py`, `evaluation.py`, `exact.py`, `intermediate.py`, `local_games.py`, `persistence.py`, `propagation.py`, `reporting.py`, `runner.py`, `stability.py`）
- `configs/ssp_propagation_v2.yaml`
- `scripts/run_ssp_propagation.py`
- `scripts/summarize_ssp_propagation.py`
- `notebooks/bert_sst2_circuit/40_BERT_SSP_Propagation.ipynb`
- `tests/test_ssp_propagation.py`

---

## 3. 回归测试清单

- **当前实际测试总数**：`37` 个唯一 `test_*` 方法（原 32 项全部保留 + 本轮新增 5 项，0 重复）。
- **本轮修改的测试**：
  - `test_21_multi_run_stability_separates_seed_A_and_rejects_duplicate_key`：补齐完整真实 `execution_spec` 以配合 R4-05 严格兼容性校验。
  - `test_27_multi_run_completion_rate_counterexample_8x3_and_missing_plan`：补齐完整真实 `execution_spec` 以配合 R4-05 严格兼容性校验。
  - `test_31_end_to_end_fixture_integration_top_failure_isolation_and_resume`：构造模拟 P0 环境前调用 `configure_strict_determinism()` 并恢复全局状态（R4-01）。
  - `test_32_shared_intervention_sealed_attempt_fault_injection`：构造模拟 P0 环境前调用 `configure_strict_determinism()` 并恢复全局状态（R4-01）。
- **本轮新增的测试及验证反例**：
  - `test_33_p1_requires_all_eight_smoke_methods_for_diagnostic_ok`（R4-02）：验证只跑 `B1_SAE_Full` 返回 `DIAGNOSTIC_INCOMPLETE`；8 种 `P1_SMOKE_METHODS` 全部通过返回 `DIAGNOSTIC_OK`；B1 与 `B2_Identity` 明确不等价返回 `DIAGNOSTIC_FAILED`。
  - `test_34_h4_paired_completion_rate_gate_24_vs_6_and_full_pass`（R4-03）：验证 8 句 × 3 种子中 `SAE-B2` 24/24、`SAE-B1` 6/24（25% 配对完成率）即使 MAE/CI/unassigned/math 全优仍返回 `H4 = INCONCLUSIVE`；24/24 完整配对且全部条件满足时允许 `H4 = PASS`。
  - `test_35_identity_three_state_and_stale_p0_block_h1_and_h4`（R4-04）：验证 `_audit_run_gates()` 对双 True、仅 SAE、仅 Dense、双缺失、任一 False 返回严格三态（`True`/`None`/`False`）；验证统计全优但 P0 过期时阻断 H1 与 H4 `PASS`；验证 Identity 证据缺失（`None`）时阻断 H4 `PASS`。
  - `test_36_cross_run_config_compatibility_rejects_mismatched_budget_or_batch_size`（R4-05）：验证不同 `budget_mode` 或不同 `batch_size` 跨运行汇总抛出 `RuntimeError` 并指出差异字段；正常变化 `M_inner` 与 `seed_inner` 允许正常汇总。
  - `test_37_gate_invalidation_updates_summary_and_decision_md_preserving_ledger`（R4-06）：验证 Preflight 失败后旧 P2 `PASS` 在 `summary.json` 与 `decision.md` 同步失效且保留 `session_meta` 与 `tasks/`、`attempt_history/`；验证新 Preflight 失效旧 P0 后 P1 旧 `DIAGNOSTIC_OK` 不再残留。

---

## 4. 所有静态自查结果

以下均为本轮静态核查结论（未在本地运行 Python/测试/GPU）：

1. **导入检查（已完成静态检查）**：`P1_SMOKE_METHODS` 正确自 `.config` 导入 `reporting.py`；`configure_strict_determinism` 正确自 `sfc_alti.ssp_propagation.config` 导入 `tests/test_ssp_propagation.py`；无循环导入与未定义变量。
2. **参数传递检查（已完成静态检查）**：使用 PowerShell 扫描全仓全部 `evaluate_phase2_decision_criteria` 调用点（`reporting.py:647`, `reporting.py:1593` 及 `test_ssp_propagation.py` 5 处），确认 `h4_paired_completion_rate` 与 `run_gates_valid` 在单运行汇总、多运行汇总及新测试均正确传入，且与现有旧测试向后兼容。
3. **状态判断检查（已完成静态检查）**：逐一追踪 `PASS`/`FAIL`/`INCONCLUSIVE` 与 `DIAGNOSTIC_OK`/`DIAGNOSTIC_FAILED`/`DIAGNOSTIC_INCOMPLETE`，确认不存在缺失证据自动通过、过期证据自动通过、部分 P1 方法自动通过、部分 B2/B1 配对自动通过或明确数学失败被普通缺失覆盖的问题。
4. **实验配置检查（已完成静态检查）**：`REQUIRED_EXEC_SPEC_COMPAT_KEYS` 与 `REQUIRED_EFFECTIVE_PARAM_COMPAT_KEYS` 全部一一对应 `config.py:build_ssp2_execution_spec()` 与 `resolve_ssp2_execution_params()` 中的真实键名。
5. **测试与 Notebook 检查（已完成静态检查）**：PowerShell 扫描确认 `tests/test_ssp_propagation.py` 共 37 个唯一 `test_*` 方法（0 重复），与 `runner.py:_count_test_methods_in_file()` 统计正则一致；`40_BERT_SSP_Propagation.ipynb` 通过 `ConvertFrom-Json` 校验（20 cells），`_assert_p1_diagnostic_ok_from_disk()` 直接复用统一 `build_single_run_snapshot()`。
6. **范围检查（已完成静态检查）**：严格限定在允许修改的 4 个代码/测试文件与本报告内，未触碰任何受限文件或 Phase 1 数据。
7. **当前真实状态**：**已实现；已完成静态检查；已编写回归测试；尚未运行；等待 AutoDL 验证。**

---

## 5. AutoDL 最小运行命令

已核对 `scripts/run_ssp_propagation.py` 全部 CLI 参数（`--stage`, `--run-id`），命令如下（仅输出，未执行）：

```bash
cd /root/autodl-tmp/SFC-ALTI

export CUBLAS_WORKSPACE_CONFIG=:4096:8

python scripts/run_ssp_propagation.py \
    --stage check-assets

python scripts/run_ssp_propagation.py \
    --stage preflight \
    --run-id ssp_v2_p1_smoke_k64_r4

python scripts/run_ssp_propagation.py \
    --stage P0 \
    --run-id ssp_v2_p1_smoke_k64_r4

python scripts/run_ssp_propagation.py \
    --stage P1 \
    --run-id ssp_v2_p1_smoke_k64_r4

python scripts/run_ssp_propagation.py \
    --stage view \
    --run-id ssp_v2_p1_smoke_k64_r4
```

---

## 6. 服务器运行停止条件

1. `check-assets` 返回非 0 或 `ok != true`：立即停止。
2. `preflight` 任意测试失败、报错或 `skipped > 0`（须 37/37 全部通过）：立即停止。
3. `P0` 任意数学/端点/恒等/显式边/小博弈校准检查失败（`status != "passed"`）：立即停止。
4. `P1` 缺失任意 `P1_SMOKE_METHODS`（8 种方法）、出现数学错误或未得到完整 `DIAGNOSTIC_OK`（出现 `DIAGNOSTIC_INCOMPLETE` 或 `DIAGNOSTIC_FAILED`）：立即停止。
5. `P1` 完整通过后，停止并下载 `results/ssp_propagation_v2/research/ssp_v2_p1_smoke_k64_r4/` 等待独立审核，**不要自动启动 P2 或 P3**。


---

## 7. R4 独立复核补充修复（3 项剩余问题）

| 编号 | 剩余问题 | 修改文件 | 修改函数 | 修复方式 | 回归测试 | 当前状态 |
|---|---|---|---|---|---|---|
| R4-F1 | P2/P3 默认四方法（`CORE_B1_B2_METHODS`）单运行汇总将未计划的 Identity 误判为失败并覆盖 P0 Identity 导致 H4 误报 `FAIL` | `sfc_alti/ssp_propagation/reporting.py` | `build_single_run_snapshot` | 仅在 `stage == "P1"`、显式计划 `METHOD_B2_ID_*` 或实际执行 Identity 时才构建对应 `identity_verification`；缺失任务标记三态 `passed=None`（计划但未完成 → `INCONCLUSIVE`，明确不等价 → `FAIL`，P2/P3 未计划 → 复用已验证 P0 Identity 证据） | `test_38_default_four_method_p2_uses_p0_identity_and_never_false_fails` | 已实现、已完成静态检查、已编写回归测试、尚未运行、等待 AutoDL 验证 |
| R4-F2 | 任务配对完整但部分种子/样本缺失 `joint_mae` 时，左右分别过滤导致跨种子错位配对，且任务完成率仍为 100% | `sfc_alti/ssp_propagation/reporting.py` | `_finite_float_or_none`, `build_single_run_snapshot`, `summarize_multi_run_stability` (`_common_seed_paired_comparison`) | 在同一 `(sample_id, seed_A, seed_inner)`（及单运行同一 `sample_id`）上同时要求双侧具备有效有限 `joint_mae`（`wall_cold` 同理）；新增 `paired_mae_completion_rate` / `valid_mae_pair_count` / `mae_exclusion_reasons`，并将 H4 门控绑定至 `paired_mae_completion_rate` | `test_39_h4_same_seed_finite_mae_pairing_and_missing_math_valid_unverified` | 已实现、已完成静态检查、已编写回归测试、尚未运行、等待 AutoDL 验证 |
| R4-F3 | `rec.get("math_valid", True)` 在缺失 `math_valid` 字段时默认视为有效 | `sfc_alti/ssp_propagation/reporting.py` | `_is_valid_on_time_task`, `_classify_task_bucket`, `build_single_run_snapshot`, `summarize_multi_run_stability` | 全部 6 处改为严格 `rec.get("math_valid") is True`；缺失 `math_valid` 的完成任务归类为 `math_unverified`（不计入 `on_time_valid`，H4 `math_valid` 记为 `None` → `INCONCLUSIVE`）；全局静态扫描 `math_valid",\s*True` 结果为 0 处 | `test_39_h4_same_seed_finite_mae_pairing_and_missing_math_valid_unverified` | 已实现、已完成静态检查、已编写回归测试、尚未运行、等待 AutoDL 验证 |

- **最新回归测试总数**：`tests/test_ssp_propagation.py` 现包含 **39** 个唯一 `test_*` 测试方法（已静态确认 0 重复，尚未在本地运行，等待 AutoDL `preflight` 执行验证）。
- **本补充轮仅修改文件**：`sfc_alti/ssp_propagation/reporting.py`、`tests/test_ssp_propagation.py`（及本报告）。
