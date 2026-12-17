# Note 45 · Fast SSP 审核交接（Review Handoff）

本文件供独立审核方（另一个 Codex 会话）按文件与行号定位审核。内容区分**已实现**、
**未执行**与**待服务器验证**三类，不把静态阅读描述为运行通过。

## 0. 交付结论（TL;DR）

- **已完成**：`sfc_alti/ssp_fast/` 七个新模块、`tests/test_ssp_fast.py`、Note 45 Notebook、
  `docs/SSP_45_AUTODL.md`、本文件。全部纯本地编写 + 静态编译检查（`py_compile` 通过）。
- **未执行**：任何 Python 实验、Notebook、测试、GPU/模型运行均**未**在本地执行。
- **待服务器验证**：preflight/exact/local/pilot/freeze/test1000/summary 全部阶段。
- **未改动**：Note 40–44 结果、公共模块、模型/SAE 权重、历史配置均未触碰。

## 1. 新增与修改文件清单

### 新增

| 路径 | 行数 | 职责 |
|---|---|---|
| `sfc_alti/ssp_fast/__init__.py` | 74 | 包导出 |
| `sfc_alti/ssp_fast/methods.py` | 87 | M0/M1/M2 方法注册、完整配置名校验 |
| `sfc_alti/ssp_fast/config.py` | 129 | 冻结 `FastConfig`、资产加载、代码/上游指纹 |
| `sfc_alti/ssp_fast/estimators.py` | 192 | 可核查 Shapley 算术（q、端点、残差、M2 公式） |
| `sfc_alti/ssp_fast/sampling.py` | 360 | M2 共享联盟 GPU 采样内核 + M1 梯度代理 |
| `sfc_alti/ssp_fast/local.py` | 192 | 单层估计器执行器（M0/M1/M2 统一入口） |
| `sfc_alti/ssp_fast/stages.py` | 277 | 七阶段编排 + 三重开关硬拦截 |
| `tests/test_ssp_fast.py` | 271 | 纯 CPU 独立测试 |
| `notebooks/bert_sst2_circuit/45_BERT_Fast_SSP_Test1000.ipynb` | 18 cell | 运行入口 |
| `scripts/generate_note45_notebook.py` | - | Notebook 生成器 |
| `docs/SSP_45_AUTODL.md` | - | AutoDL 运行说明 |
| `docs/SSP_45_REVIEW_HANDOFF.md` | - | 本文件 |

### 修改

无。所有历史文件保持原样。

## 2. 核心公式 → 代码行映射

任务书第 3 节「可核查的 M2 公式」与代码的对应关系：

| 公式 | 代码位置 |
|---|---|
| `r(S) = v(S) − v(∅) − Σ_{i∈S} cᵢ` | `estimators.py:100-105`（`residual_correction`）；`sampling.py` 内 `r_S = values - v_empty - Σ c` |
| `b = r(N) / M` | `estimators.py:106`；`sampling.py` 内 `b = r_full / m` |
| `e(S) = r(S) − |S|·b` | `estimators.py:107`；`sampling.py` 内 `e_S = r_S - sizes_np*b` |
| `q(k) ∝ 1/√(k(M−k))`，离散归一化 | `estimators.py:24-33`（`size_distribution`）；`sampling.py:57-63`（`size_distribution_tensor`） |
| `Xᵢ(S) = e(S)[1{i∈S}/k − 1{i∉S}/(M−k)] / q(k)` | `estimators.py:113-119`（`subset_term`）；`sampling.py` 内逐联盟 `X[j] = e_S[j]*(members/k − (1−members)/(M−k))/qk` |
| `φ̂ᵢ = cᵢ + b + mean(Xᵢ)` | `estimators.py:150`（`exact_m2`）；`sampling.py` 内 `phi = c + b + residual_mean` |
| 互补模式 `[X(S)+X(N\S)]/2` | `sampling.py` 内 `unit[u] = 0.5*(X[2u] + X[2u+1])`；`estimators.py:122-135`（`exact_subset_expectation` 对含/不含分别取期望） |
| M=0 检查端点、M=1 直接取差 | `estimators.py:80-90`（`exact_shapley`）、`estimators.py:147-148`（`exact_m2` 的 M=1 分支） |

### 可核查性要点（任务书第 3 节）

- **e 两端为零**：`estimators.py:108-109` 显式断言 `e[0]≈e[N]≈0`，否则 `FloatingPointError`。
- **固定 k 下含/不含分别取期望**：`estimators.py:122-135` 按 `q(k-1)/C(m,k)` 加权累加
  `subset_term`，等价残差 Shapley。
- **每次 X 和为零**（守恒本身不说明排名准确）：`estimators.py:119` 的 `members/k − (1−members)/(M−k)`
  对 i 求和恒为零；`sampling.py` 的 `residual_conservation_error` 记录残差和。
- **无偏性仅针对固定代理、固定预算、固定局部博弈**：`sampling.py` 的 docstring 明确声明；
  `run_m2` 的 `proxy_c` 为冻结输入，`seed` 只绑定 `(layer, budget, sampling)` 不绑定 proxy 类型
  （`local.py` 中 `seed = seed_base + layer + budget*1000003 + (complement?1:0)`）。

## 3. 各估计器实现逻辑

### M0（原始 32 排列 + 低预算 P=1/2/4 + 正反配对）

- 复用 Note 43 的 `run_streaming_permutation_shapley`（`local.py:79-106`），该内核已原生支持
  `num_permutations` 与 `antithetic`（`ssp_propagation/local_games.py:441-938`）。
- 正反排列构造：`sampling.py:36-51`（`permutation_orders`）——P=2 配对为一条随机排列 + 其逆序，
  P=4 为两对。逆序排列与 M2 互补子集是**不同估计器**（`methods.py:49-50` 注释已区分）。
- `methods.py:23-32` 校验：M0 仅允许 P∈{1,2,4,32}；正反配对仅允许 P∈{2,4}；P=32 原始参照为独立。

### M1（局部梯度 / IG4 直接赋值）

- 梯度代理 `cᵢ = ⟨∇_h m(h*), δhᵢ⟩`：`sampling.py:275-360`（`grad_proxy`），用真实反向
  `torch.autograd.grad` 对冻结局部价值函数求 Jacobian，再与玩家增量点积。
- IG4：路径平均梯度（4 步中点），`sampling.py:343-356`。
- **M1 直接赋值，不做残差校正**，原始守恒缺口单列（`local.py:117-118` 的 `raw_conservation_gap`）。
  文档与 docstring 均声明 M1 属近似消融，**不称已估准 Shapley**。

### M2（主候选：梯度控制变量 + 共享联盟残差）

- 冻结代理 `c`（开/关由 `spec.proxy` 决定，关闭时 `c=0`，`local.py:133-138`）。
- 共享联盟采样：`sampling.py:189-273`（`run_m2`）——按 `q(k)` 抽大小 k → 均匀无放回选 k 玩家
  → `reconstruct_hidden_from_coalition` 构造联盟态 → 批量前向 → 累加 X。
- 端点 `v(∅)`、`v(N)` 只评一次并共享（`sampling.py:217-226`）。
- 互补模式：每个独立单元 = 一对 (S, N\S)，两次评价都计预算，方差以独立对为单位
  （`sampling.py:247-250`、`estimators.py:122-135`）。
- 预算档 B=128/512/2048（`methods.py:37-38`），首轮主比较 B=512（`methods.py:70-76` 的 `M2_PRIMARY`）。

## 4. 计算复杂度与显存优化

- **避免逐玩家跑模型**：联盟按大小批量前向，`reconstruct_hidden_from_coalition` 一次构造
  `[chunk, T, d]` 批，`value_fn` 一次前向（`sampling.py:236-264`）。
- **避免构造全量 `[T, M, D]`**：玩家增量用 `PlayerSet.gather_increments` 按需 gather
  （`dense_coord_pure`/`dense_vectors` 两种后端，见 `representations.py:202-243`）。
- **避免反演 M×M 矩阵**：M2 是子集公式的采样估计，无矩阵求逆；`estimators.py:61-77`
  （`shapley_from_values`）仅用于 exact 阶段小博弈（M≤20）的枚举真值。
- **OOM 回退**：`sampling.py` 与 `run_streaming_permutation_shapley` 均带
  `(128,64,32,16,8,4,2,1)` 回退链，逐半降批并记录 `oom_retry_count`。
- **流式累加**：M0 复用 Note 43 的流式 Welford（`local_games.py:634-826`），在线均值/方差，
  不滞留中间态。

## 5. 静态自查结果与未验证风险

### 已做静态检查

- `python -m py_compile` 全部 7 个 `ssp_fast` 模块 + 测试文件通过。
- Notebook JSON 解析通过（18 cell，nbformat 4）。
- 手工核对：`ssp_scalability/config.py` 的 `OLD/ROOT/digest/environment/freeze/read` 接口存在；
  `runner.py` 重导出 `load_ssp_assets/build_phase1_compatible_fcfg/configure_strict_determinism`；
  Note 43 checkpoint `depth_p0_128_s0_SAE/layer{6,7,9,10}.pt` 存在；`plan.json` 存在。

### 未验证风险（需服务器验证）

1. **采样种子独立性**：`sampling.py` 用 `np.random.default_rng(seed ^ 0x5F3759DF)` 生成联盟掩码，
   声称与 proxy 无关；但 `sample_size_sequence` 与 `build_coalition_masks` 的种子派生需服务器
   上实测「开/关梯度时联盟流一致」。
2. **互补模式计数**：`budget` 含义是总评价数（含 2 端点），`num_sampled = budget - 2`，
   互补时 `num_units = num_sampled // 2`；需核对任务书「512 次独立 vs 256 对」的预算语义是否
   与 `methods.py` 的 B=512 一致。
3. **`run_exact` 中 `exact_shapley` 被调用两次**（`stages.py`）：`_, values = exact_shapley(game, m)`
   与 `true_phi = exact_shapley(game, m)[0]` 重复枚举，纯效率问题，不影响正确性，可合并。
4. **pilot→freeze→test1000 端到端链路**：`stages.py` 中 pilot/freeze/test1000/summary 为薄封装
   （`run_pilot`/`run_summary` 抛 `NotImplementedError`），实际编排在 Notebook 里引用 Note 44 的
   `ssp_input.runner` 与 `ssp_input.report`。任务书要求「先打通从单句到真实 Comp/Suff、计时、
   保存及恢复的整条路径」，此链路在 Notebook 中已给出入口但**未在本轮本地打通**（因禁止执行）。

## 6. AutoDL 上传清单

见 `docs/SSP_45_AUTODL.md` §1。核心：`sfc_alti/ssp_fast/` 全部、Note 45 Notebook、
`tests/test_ssp_fast.py`、两份 docs。

## 7. 各阶段运行参数与停止条件

见 `docs/SSP_45_AUTODL.md` §3（表 + 停止条件）。

## 8. 实验结束后需下载的文件

见 `docs/SSP_45_AUTODL.md` §4。

## 9. 与任务书存在差异的实现决策（含已知未完成项）

1. **`run_local` 下游代理语义（已修正）**：按任务书第 4.3 节，下游代理用 **layer10.pt 的 phi**
   + **L10 的 bundle** 构造 `scalarizer`（固定 L9→L10→输出映射），参照用 **layer9.pt 的 32 排列
   phi**；两层激活分别捕获、分别构造 bundle。与 Note 43 `measurement.py:282` 的
   `downstream = scalarizer(bundle, phi, sae)` 语义一致。
2. **`@torch.inference_mode()` 与 `enable_grad` 冲突（已修复）**：已移除 `run_local_methods` 顶层的
   `inference_mode` 装饰；M0/M2 采样部分由 `run_streaming_permutation_shapley`（内部 `inference_mode`）
   与 `run_m2`（`@torch.inference_mode()`）自身保护，M1/M2 的 `grad_proxy` 用 `torch.enable_grad()`
   显式开启反向。已重新编译通过。
3. **pilot/freeze/test1000/summary 阶段**：`stages.py` 中这四个阶段为薄封装/占位
   （`run_pilot`/`run_summary` 抛 `NotImplementedError`），实际编排在 Notebook 里引用 Note 44 的
   `ssp_input.runner` 与 `ssp_input.report`。任务书要求「先打通从单句到真实 Comp/Suff、计时、
   保存及恢复的整条路径」，此链路在 Notebook 中已给出入口但**未在本轮本地打通**（因禁止执行）。
   这是最大的**未完成项**，需在服务器首轮优先补齐。
4. **`run_exact` 中 `exact_shapley` 被调用两次**（`stages.py`）：`_, values = exact_shapley(game, m)`
   与 `true_phi = exact_shapley(game, m)[0]` 重复枚举，纯效率问题，不影响正确性，可合并。
5. **冻结开关默认值**：`FastConfig` 的 `RUN/CONFIRM_FULL` 不在 `FastConfig` 内，而在
   `StageRunner(run=..., confirm_full=...)` 与 Notebook 顶层变量——与任务书「默认 RUN=False、
   CONFIRM_FULL=False」一致，但实现位置在编排层而非配置层。

## 10. 待服务器验证的假设与阻塞（汇总）

- 采样种子独立性实测（风险 1）。
- 互补采样预算语义与 B=512 对齐（风险 2）。
- pilot→freeze→test1000 完整链路的端到端打通（差异 3）。

**结论：核心数学（estimators/sampling 的 M0/M1/M2 算术）已完成并可静态核对；`run_local` 的
下游代理语义与 `inference_mode` 冲突两处已修复并重新编译通过。剩余主要未完成项是
pilot→freeze→test1000 的端到端工程接线，需在服务器首轮补齐并验证。** 完成后即交独立审核。
