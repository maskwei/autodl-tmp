# Computational definitions

This is an experimental node-guided attribution system. It does not discover complete SFC edges, prove causal paths, or implement Concept IG.

## Original ALTI and hook alignment

Let C_l[p,j] be the normalized original ALTI token-to-token matrix and R_l=C_l...C_0, with R_-1=I. Baseline input score is R_last[CLS,:]. Official code is imported under a scoped working directory because its YAML path is relative. Its output is left unchanged.

At the selected BERT `attention.output.LayerNorm` hook, write z_p=sum_j A_pj V_j W_O + residual_p + b_O. With the actual sample variance, sigma_p=sqrt(var(z_p)+epsilon),

T_pj=gamma*(v_pj-mean(v_pj))/sigma_p,
b_p=gamma*(b_O-mean(b_O))/sigma_p+beta,
y_p=sum_j T_pj+b_p.

The upstream transformed-vector implementation divides by std(z+epsilon), instead of sqrt(var(z)+epsilon). Only the NEW D2 adapter corrects its vector scale by the ratio of these denominators, records the maximum change and asserts reconstruction of the actual hook tensor. Original C/R/scores remain exactly the upstream baseline. This per-sample additive identity holds at fixed attention and LN statistics; its summands do not describe counterfactual changes in attention or LN variance.

## SAE and SFC-style nodes

f=ReLU(E(y-b_dec)+b_enc), y_hat=D f+b_dec, error=y-y_hat. E rows are encoder covectors; D columns are decoder intervention directions. These objects are not interchangeable.

The target m is the clean model predicted-class logit minus the other class logit. Gradient approximation for margin drop is (f-reference)*dm/df. SFC patch-minus-clean IE is its negative. True measured delta=m_clean-m_intervened, with one latent coordinate replaced and error held constant. Target class never changes during interventions or faithfulness evaluation.

Feature selection is validation-only. Random and activation/frequency matched sets have equal cardinality within each layer. A declaration of the candidate universe is part of the scientific protocol. Aggregates are sums of separately tested nodes, without assuming additivity of simultaneous interventions.

## D1: SFC-Gated ALTI

For selected nodes let a_lp=sum_f |delta_lpf| and A=sum_lp a_lp. Define

G_i=sum_lp (a_lp/A)*R_l[p,i],
D1_i=(1-alpha)*R_last[CLS,i]+alpha*G_i.

Support and suppression streams retain positive and negative delta separately. This gates the intermediate readout, not rows which would cancel under row normalization. Layer/position weights sum to one globally. alpha is fixed by config/validation. If A=0, the recorded fallback is Original ALTI. Token ranking changes are measured, never assumed.

## D2: Feature-Conditioned ALTI

For one node (l,p,f), define q_fj=E_f T_pj and b_f=E_f(b_p-b_dec)+b_enc_f. Then a_f=sum_j q_fj+b_f and f=ReLU(a_f). The local scalar ReLU secant is

r_f=(ReLU(a_f)-ReLU(b_f))/(a_f-b_f),
u_fj=r_f*q_fj.

When the denominator is zero use the local active/inactive limiting slope; at the kink use zero. Each node obeys sum_j u_fj+ReLU(b_f)=f. The code asserts this identity. Negative q/u are retained.

For measured ablation to reference t_f, set w_f=delta_f/(f-t_f), with near-zero differences skipped and recorded. Token-level local signed allocation is w_f*u_fj; its separate bias/reference bucket is w_f*(ReLU(b_f)-t_f). Their sum equals delta_f. Mean-reference interventions use this same identity; there is no artificial input-token assignment of the reference term.

Propagate each local source j to input i by R_(l-1)[j,i]. Sum allocations over selected nodes/layers and normalize by sum_nodes |delta|. Save signed input evidence and the separate bias/reference mass. Ranking uses |net signed input evidence|, normalized to sum one. If no attributable mass exists, return an explicit Original-ALTI fallback. Finite values, effect-allocation completeness and scale invariance are tested.

The encoder projection is a mathematically checked LOCAL allocation. Actual causal delta is measured, but assigning it using a scalar secant and earlier ALTI propagation is an approximation. Nonlinear downstream effects, interactions, redundant features and cancellation preclude a strict causal-path interpretation.

## Controls and fair evaluation

All/Random/Activation-Matched/Selected feature sets feed the identical D2 computation. D1 is separately named. The original model weights remain frozen throughout and ALL SAE hooks are removed during Comp/Suff. The evaluator fixes sample IDs, original prediction class, boundary tokens, counts, length policy, envelopes and aggregation for every method. Actual upstream AUPC bins curves are tested, including rounding and duplicate counts. There is no claimed superiority requirement.
