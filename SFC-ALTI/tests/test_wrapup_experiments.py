"""Unit tests for the 5 wrap-up experiments (wrapup_experiments.py, qk_feature_interactions shuffle, and scripts)."""
import copy
import unittest
import numpy as np
import torch

from sfc_alti import integrated_feature_path as IFP
from sfc_alti import orth_sae_attribution as OS
from sfc_alti import qk_feature_interactions as QFI
from sfc_alti import wrapup_experiments as WE
from scripts import run_test1000_orth as E1
from scripts import run_composite_spectrum as E2
from scripts import run_pa_ablation as E3
from scripts import run_qk_shuffled_pairs as E4
from scripts import run_qk_case_study as E5
from . import test_qk_path as _tq


class TestWrapupExperiments(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    # ------------------------------------------------------------------ P_A mathematical properties
    def test_pa_mathematical_properties_all_layers(self):
        """Assert ||P_A - P_A^T||_F < 1e-5, ||P_A^2 - P_A||_F < 1e-5, sigma_max(P_A) <= 1 + 1e-5."""
        fb, _ = self.double()
        lam = 1e-8
        for l in range(fb.L):
            D_a, _ = OS._active_da_wa(fb, l, fb.h[l])
            for pos in range(fb.T):
                D64 = D_a[pos].double().cpu()
                K64 = OS.orth_solve_projection_matrix(D64, lam=lam)
                P = D64 @ K64
                sym_err = float((P - P.T).norm())
                idem_err = float((P @ P - P).norm())
                smax = float(torch.linalg.svdvals(P)[0])
                self.assertLess(sym_err, 1e-5, f'layer {l} pos {pos} symmetry')
                self.assertLess(idem_err, 1e-5, f'layer {l} pos {pos} idempotence')
                self.assertLessEqual(smax, 1.0 + 1e-5, f'layer {l} pos {pos} spectral norm')

    # ------------------------------------------------------------------ Exp 1
    def test_exp1_row_scores_and_summary(self):
        fb, fb_m = self.fb, self.fb_m
        sc, chk = E1.compute_test1000_row_scores(fb, fb_m, self.tok, lam=1e-6)
        self.assertTrue(chk['finite'])
        self.assertLess(chk['max_fwd_err'], 1e-3)
        self.assertEqual(set(sc.keys()), set(E1.NEW_KEYS))
        for k, v in sc.items():
            self.assertEqual(float(v[0]), 0.0, k)
            self.assertEqual(float(v[-1]), 0.0, k)

        # Summary & markdown smoke test
        recs, evs, cached = [], [], {}
        for i in range(12):
            sid = f'sst2:official_test:{i}'
            recs.append(dict(sample_id=sid, scores={k: [0., 0.5, 0.2, 0.] for k in E1.NEW_KEYS},
                             checks=dict(max_fwd_err=1e-5, finite=True)))
            evs.append(dict(sample_id=sid, evaluation=dict(metrics={
                'M6_orth_zero__concept': dict(comp=0.40 + 0.001 * (i % 3), suff=0.02 + 0.001 * (i % 2)),
                'AttnLRP_full_mask__concept': dict(comp=0.37 + 0.001 * (i % 3), suff=0.03 + 0.001 * (i % 2)),
                'AsymAttnLRP_orth_stream_mask__concept': dict(comp=0.36, suff=0.03),
                'M6_orth_zero__margin': dict(comp=0.39, suff=0.025),
            })))
            cached[sid] = {
                'ALTI__concept': dict(comp=0.28, suff=0.05),
                'SFC_Concept_IG__concept': dict(comp=0.33, suff=0.033),
                'M6__concept': dict(comp=0.35 + 0.001 * (i % 3), suff=0.04 + 0.001 * (i % 2)),
            }
        res = E1.sanity_checks(recs, evs, cached)
        self.assertTrue(res['passed'])
        S = E1.summarize(recs, evs, cached)
        S['rows'] = 12
        md = E1.evaluate_markdown(S)
        self.assertIn('SST-2 test-1000', md)
        h1 = next(h for h in S['hypotheses'] if h['id'] == 'H1')
        self.assertEqual(h1['verdict'], 'win')

    # ------------------------------------------------------------------ Exp 2
    def test_exp2_power_iteration_matches_dense_jacobian_svd(self):
        fb, _ = self.double()
        G = IFP.PointGates(fb, fb.x0[None])
        for mode in ('Real_Frozen', 'M6', 'M6_orth'):
            for cls_only in (False, True):
                def f_flat(x_flat):
                    X = x_flat.view(1, fb.T, fb.d)
                    hs = WE._forward_frozen_layers(fb, G, X, mode=mode, lam=1e-6)
                    y = hs[-1][:, 0:1, :] if cls_only else hs[-1]
                    return y.reshape(-1)

                J = torch.autograd.functional.jacobian(f_flat, fb.x0.reshape(-1))
                true_smax = float(torch.linalg.svdvals(J)[0])
                # The doubled toy Jacobian has a near-degenerate top spectrum
                # (sigma2/sigma1 ~= 0.9964 full-sequence, 0.9981 [CLS]-only), so plain power
                # iteration needs many more than 35 iterations to reach 1e-3 relative accuracy
                # (35 -> 1.6e-2, 100 -> 1.0e-3, 300 -> 1.7e-5). Convergence is monotone from below,
                # i.e. the estimator is correct but the tolerance demands more iterations here.
                est = WE.composite_spectral_norm_power_iter(
                    fb, G, mode=mode, n_iters=250, cls_only=cls_only, lam=1e-6, seed=123
                )
                rel_err = abs(est['sigma_max'] - true_smax) / max(1e-12, true_smax)
                self.assertLess(rel_err, 1e-3, f'mode={mode} cls_only={cls_only} est={est["sigma_max"]} true={true_smax}')

    def test_exp2_layerwise_grad_propagation(self):
        fb, _ = self.double()
        G = IFP.PointGates(fb, fb.x0[None])
        gp = WE.layerwise_grad_propagation(fb, G, root='concept', lam=1e-6)
        self.assertLess(gp['max_fwd_err'], 1e-8)
        self.assertEqual(len(gp['layers']), fb.L)
        for lay in gp['layers']:
            self.assertAlmostEqual(lay['Real_Frozen_cos_all'], 1.0, places=10)
            self.assertGreater(lay['M6_orth_cls_l2'], 0.0)

    # ------------------------------------------------------------------ Exp 3
    def test_exp3_specnorm_and_pca_ablation(self):
        fb, _ = self.double()
        h_in = fb.h[0][0:1].detach().clone()

        # 1. specnorm_splice: forward exact & ||J_tilde||_2 == 1
        def single_spec(v):
            h_full = fb.h[0].detach().clone()
            h_full[0] = v
            return WE.specnorm_splice(fb, 0, h_full[None])[0, 0]

        out_s = single_spec(h_in[0])
        self.assertLess(float((out_s - h_in[0]).abs().max()), 1e-12)
        jac_s = torch.autograd.functional.jacobian(single_spec, h_in[0])
        sv_s = float(torch.linalg.svdvals(jac_s)[0])
        self.assertAlmostEqual(sv_s, 1.0, places=6)

        # 2. fit_layer_pca_bases & pca_splice: forward exact & Jacobian == U U^T
        acts = {l: [fb.h[l], fb.h[l] + 0.1 * torch.randn_like(fb.h[l])] for l in range(fb.L)}
        rank = min(4, fb.d)
        bases, stats = WE.fit_layer_pca_bases(acts, rank=rank)
        for l in range(fb.L):
            self.assertEqual(stats[l]['rank'], rank)
            self.assertLess(stats[l]['ortho_err'], 1e-5)

        U0 = bases[0].double()
        def single_pca(v):
            h_full = fb.h[0].detach().clone()
            h_full[0] = v
            return WE.pca_splice(U0, h_full[None])[0, 0]

        out_p = single_pca(h_in[0])
        self.assertLess(float((out_p - h_in[0]).abs().max()), 1e-12)
        jac_p = torch.autograd.functional.jacobian(single_pca, h_in[0])
        P_pca = U0 @ U0.T
        self.assertLess(float((jac_p.cpu() - P_pca).norm()), 1e-10)
        self.assertLess(float((P_pca @ P_pca - P_pca).norm()), 1e-5)

        # 3. Full row_scores smoke test
        sc, diag, chk = WE.pa_ablation_row_scores(self.fb, bases, lam=1e-6)
        self.assertTrue(chk['finite'])
        self.assertLess(chk['max_fwd_err'], 1e-3)
        self.assertEqual(set(sc.keys()), {f'{m}__concept' for m in E3.METHODS})

    # ------------------------------------------------------------------ Exp 4
    def test_exp4_shuffled_pairs_and_summary(self):
        # Verify _sample_shuffled_pair_sum uses exact same multisets and avoids original pairs when possible
        C = torch.zeros(10, 10, dtype=torch.float64)
        for idx in range(10):
            C[idx, idx] = 5.0  # strong diagonal
        top_pairs = [dict(i=idx, j=idx, c_ij=5.0) for idx in range(10)]
        rng = np.random.default_rng(42)
        s_shuf, overlap = QFI._sample_shuffled_pair_sum(C, top_pairs, rng)
        self.assertEqual(overlap, 0.0)
        self.assertAlmostEqual(s_shuf, 0.0, places=10)

        # End-to-end row_analysis_shuffled on tiny stub
        res = QFI.row_analysis_shuffled(
            self.fb, root='concept', lam=1e-6, top_edges=3, top_heads=2,
            top_pairs=4, ks=(1, 3), n_shuffle=2, n_rand=2, pad_token_id=0, seed=7,
        )
        self.assertTrue(res['checks']['finite'])
        self.assertLess(res['checks']['stage3_zero_delta_err'], 1e-5)
        self.assertLess(res['checks']['stage3_non_target_row_err'], 1e-6)
        self.assertIn('1', res['stage3']['cumulative'])
        c1 = res['stage3']['cumulative']['1']
        self.assertIn('top', c1)
        self.assertIn('shuffled', c1)
        self.assertIn('rand', c1)
        self.assertIn('mean_delta_s', c1['top'])

        # Runner summarize + markdown smoke test
        recs = []
        for i in range(10):
            cum = {}
            for K in E4.KS:
                cum[str(K)] = dict(
                    top=dict(mean_delta_s=-3.0, mean_delta_p=-0.4, mean_row_tv=0.4,
                             delta_concept=-0.2 * K, abs_delta_concept=0.2 * K, delta_margin=-0.2 * K, pred_flip=0.0),
                    shuffled=dict(mean_delta_s=-0.2, mean_delta_p=-0.02, mean_row_tv=0.02,
                                  delta_concept=-0.01 * K, abs_delta_concept=0.01 * K, delta_margin=-0.01 * K,
                                  pred_flip=0.0, overlap_rate=0.05),
                    rand=dict(mean_delta_s=-0.01, mean_delta_p=-0.001, mean_row_tv=0.002,
                              delta_concept=-0.001, abs_delta_concept=0.001, delta_margin=-0.001, pred_flip=0.0),
                )
            recs.append(dict(skipped_no_concepts=False, stage3=dict(cumulative=cum)))
        S = E4.summarize(recs)
        S['rows'] = 10
        S['sample_seed'] = 20261201
        md = E4.evaluate_markdown(S)
        self.assertIn('Top-k Shuffled', md)
        self.assertEqual(S['contrasts']['K=1__Original_vs_Shuffled']['verdict'], 'significant (Original > ctrl)')

    # ------------------------------------------------------------------ Exp 5
    def test_exp5_case_study_selection_and_markdown(self):
        sample_recs = [
            dict(
                sample_id='sst2:token_dev:1',
                text='the film is visually stunning but ultimately hollow',
                tokens=['[CLS]', 'the', 'film', 'is', 'visually', 'stunning', 'but', 'ultimately', 'hollow', '[SEP]'],
                skipped_no_concepts=False,
                stage1=dict(top_edges=[dict(layer=1, head=0, q_pos=0, k_pos=8, loading=0.5, attn_weight=0.4)]),
                stage2=dict(edges=[dict(
                    s_clean=2.0, s_centered_clean=1.5,
                    centered_shares=dict(ff_abs_share=0.6),
                    top_pairs=[
                        dict(q_feat=10, k_feat=20, q_act=1.2, k_act=2.3, c_ij=0.5),
                        dict(q_feat=11, k_feat=21, q_act=1.0, k_act=1.8, c_ij=0.3),
                        dict(q_feat=12, k_feat=22, q_act=0.9, k_act=1.5, c_ij=0.2),
                    ],
                )]),
                stage3=dict(
                    ref_pred=0, ref_concept=-1.2, ref_margin=-1.5,
                    cumulative={'1': dict(top=dict(mean_delta_p=-0.3, delta_concept=0.2, delta_margin=0.25))},
                ),
            )
        ]
        picked = E5.select_candidate_cases(sample_recs, n_cases=3)
        self.assertEqual(len(picked), 1)
        self.assertIn('contrast', picked[0]['tags'])
        snip = E5.format_snippet(sample_recs[0]['tokens'], 6, 3.14)
        self.assertIn('**but** (`3.14`)', snip)


if __name__ == '__main__':
    unittest.main()
