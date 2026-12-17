# SSP Phase 2 Design: Two-Layer Dynamic Sparse Shapley Propagation (`SSP-2`)

## 1. Research Objective

Core thesis: **Use the input-dependent dynamic sparsity of TopK SAEs (`topk_k64_x16`, `dict_size=12288`, hook `attention_output_ln`) to make internal layer-wise Shapley game propagation tractable where dense hidden-dimension games suffer from combinatorial/sampling blowup.**

Phase 2 implements true two-layer composition (`L10 -> L11 -> Output`) while preserving all Phase 1 code and results untouched.

## 2. Exact Mathematical Specification

### 2.1 Dual-Input Unified Reference
- Original sequence `x` and `[MASK]` reference `x^0` (preserving `[CLS]`, `[SEP]`, `attention_mask`, `token_type_ids`, valid length, and padding).
- Classification target is fixed to the original input's predicted class logit margin: `m(x) = z_y(x) - z_{1-y}(x)`.

### 2.2 Dynamic Active Players
- **L10** (source layer): all valid positions (`[CLS]`, content tokens, `[SEP]`, excluding padding).
- **L11** (intermediate layer): `[CLS]` position only (verified mathematically equivalent for BERT pooler/classifier tail).
- **SAE Full**:
  - `a_l = Encoder_l(h_l)`, `e_l = h_l - Decoder_l(a_l)` (unfolded checkpoint semantics with `input_scale` and `b_dec` preserved).
  - `Delta_a_l = a_l - a_l^0`, `Delta_e_l = e_l - e_l^0`.
  - Active feature players: `{(t, f) : Delta_a_l[t, f] != 0}` (exact non-zero difference; exact zeros omitted losslessly by Dummy Player axiom).
  - Independent vector error player `Delta_e_l[t]` per position with non-zero residual diff.
- **Dense Full**:
  - Active coordinate players: `{(t, d) : h_l[t, d] - h_l^0[t, d] != 0}`. No SAE residual players.

### 2.3 Three Core Slices
1. **A (`L11 [CLS] -> Output`)**: `v_A(S) = q(h_11(S))` -> `R_j^11 = Shapley_j(v_A)`.
2. **B1 (`L10 -> Output`, direct reference)**: `v_B1(S) = q(F(h_10(S)))` -> `R_i^B1 = Shapley_i(v_B1)`.
3. **B2 (`L10 -> L11 -> Output`, two-layer scalarized propagation)**:
   - **SAE-B2**: For every L10 coalition `S`, compute real `z(S) = F(h_10(S))`, real `a(S) = Encoder_11(z(S))` (NO frozen TopK support!), real `e(S) = z(S) - Decoder_11(a(S))`, exact `b_j(S) = (a_j(S) - a_j(0)) / Delta_a_j`, residual projection `b_e(S) = <e(S) - e(0), Delta_e> / ||Delta_e||^2`, and FP64 scalarized target:
     `g(S) = sum_j R_j^11 * b_j(S) + R_e^11 * b_e(S)`.
   - **Dense-B2**: Exact Dense -> Dense propagation using `A_Dense_Full` top-layer contributions and `b_j(S) = (z_j(S) - z_j(0)) / Delta_z_j`, `g_dense(S) = sum_j R_j^11 * b_j(S)`.
   - **Identity Intermediate (`B2_Identity_Dense`, `B2_Identity_SAE`)**: `g_identity(S) = q(F(h_10(S))) - q(F(h_10(0)))`, verifying `Shapley(g_identity) == Shapley(v_B1)` on identical L10 players and permutations.

### 2.4 Explicit Edge Matrix Equivalence
By Shapley linearity, `Shapley_i(g) == sum_j Phi_ij * (R_j^11 / Delta_a_j) + Phi_{i,e} * R_e^11`. Scalarization reduces storage from `O(n_10 * n_11)` to `O(n_10 + n_11)` without removing coalition forward passes.

## 3. Numerical Risk & Modeling Limitations
- **Small denominators**: No unconditional epsilon, clamping, silent dropping, or `nan_to_num` masking. Exact zeros with non-zero top-layer mass are tracked as `unassigned_signed_mass` / `unassigned_absolute_mass` and trigger `zero_delta_dummy_violation`.
- **Transient activations**: Intermediate coalitions can activate L11 SAE features outside `supp(a(N)) U supp(a(0))`. They are included in `Decoder_11(a(S))` when computing `e(S)` and diagnosed via `TransientActivationDiagnostics`.
- **Vector residual projection**: `b_e(S)` projects the 768-dim residual trajectory onto `Delta_e`; orthogonal excursions `r_orth(S)` are tracked in `ResidualProjectionDiagnostics` (and an optional `error_mode="coordinate_split"` control is provided).
- **Local composition != global exact Shapley**: B2-vs-B1 differences combine composition approximation, residual projection, and finite-M sampling variance.
