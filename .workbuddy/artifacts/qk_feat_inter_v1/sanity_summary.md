# Two-Stage QK Feature Interactions (Kamath et al., 2025): sanity checks

Rows: 10 development rows.

| check | observed | limit | passed |
|---|---|---|---|
| Stage 1 M6_orth forward vs real BERT (max abs) | 5.96e-06 | 0.001 | yes |
| Stage 2 x_l = sum(v_tilde) + e_tilde + b_eff (max rel) | 7.36e-07 | 0.0001 | yes |
| Stage 2 raw s_h(q,k) decomp err (max abs) | 9.57e-07 | 0.0001 | yes |
| Stage 2 row-centered s_tilde decomp err (max abs) | 8.45e-07 | 0.0001 | yes |
| Stage 2 sum(C_ij) == ff err (max abs) | 7.11e-15 | 0.0001 | yes |
| Stage 3 zero-delta vs real BERT (max abs) | 0.00e+00 | 1e-05 | yes |
| Stage 3 non-target (h,q) rows untouched (max abs) | 0.00e+00 | 1e-06 | yes |
| finite | True | True | yes |

**Sanity passed: True**

Time per row: 2.98 s.

STOP: review before running --stage evaluate.
