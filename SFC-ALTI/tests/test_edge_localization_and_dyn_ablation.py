"""Unit tests for Supplementary Exp A (Edge Localization Benchmark) and Exp B (Dynamic Non-SAE Ablation)."""
import copy
import unittest
import numpy as np
import torch

from sfc_alti import gate_restoration as GR
from sfc_alti import integrated_feature_path as IFP
from sfc_alti import literature_qk as LQ
from sfc_alti import edge_localization_and_dyn_ablation as EL
from scripts import run_edge_localization_benchmark as EA
from scripts import run_dyn_orth_ablation as EB
from . import test_qk_path as _tq


class TestEdgeLocalizationAndDynAblation(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    # ------------------------------------------------------------------ Exp B: Dynamic projection operator properties
    def test_dynamic_projections_rank64_math_properties(self):
        """Verify Top64-Neuron and RandOrth64 on d=768, k=64: symmetry, idempotence, sigma_max <= 1, rank == 64."""
        d, k, T = 768, 64, 5
        gen = torch.Generator(device='cpu').manual_seed(12345)
        h = torch.randn(1, T, d, generator=gen, dtype=torch.float64)

        # 1. Top64-Neuron diagonal projection
        mask = EL.topk_neuron_mask(h, rank=k)[0]  # [T, d]
        for pos in range(T):
            P_top = torch.diag(mask[pos])
            self.assertLess(float((P_top - P_top.T).norm()), 1e-5)
            self.assertLess(float((P_top @ P_top - P_top).norm()), 1e-5)
            sv = torch.linalg.svdvals(P_top)
            self.assertLessEqual(float(sv[0]), 1.0 + 1e-5)
            self.assertEqual(int((sv > 0.5).sum()), k)

        # 2. RandOrth64 batched QR projection (no Python loop)
        Q = EL.rand_orth_basis((1, T), d, rank=k, seed=777, device='cpu', dtype=torch.float64)[0]  # [T, d, k]
        for pos in range(T):
            P_rand = Q[pos] @ Q[pos].T
            self.assertLess(float((P_rand - P_rand.T).norm()), 1e-5)
            self.assertLess(float((P_rand @ P_rand - P_rand).norm()), 1e-5)
            sv = torch.linalg.svdvals(P_rand)
            self.assertLessEqual(float(sv[0]), 1.0 + 1e-5)
            self.assertEqual(int((sv > 0.5).sum()), k)

    def test_dynamic_projections_forward_exact_and_jacobian(self):
        """Verify full-network forward error < 1e-5 and exact backward Jacobian under deterministic mode."""
        fb, _ = self.double()
        k = min(4, fb.d)
        G = IFP.PointGates(fb, fb.x0[None])
        with torch.no_grad():
            real_c = float(GR.real_values(fb, fb.x0[None])['concept'][0])

        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            r_top = float(EL.m6_top_neuron_chain_root(fb, G, fb.x0[None], rank=k, root='concept')[0])
            r_rnd = float(EL.m6_rand_orth_chain_root(fb, G, fb.x0[None], rank=k, base_seed=99, root='concept')[0])
            self.assertLess(abs(r_top - real_c), 1e-5)
            self.assertLess(abs(r_rnd - real_c), 1e-5)

            # Verify exact backward Jacobian of topk_neuron_splice and rand_orth_splice on one token
            h_in = fb.h[0][0:1].detach().clone()

            def single_top(v):
                hf = fb.h[0].detach().clone()
                hf[0] = v
                return EL.topk_neuron_splice(hf[None], rank=k)[0, 0]

            jac_top = torch.autograd.functional.jacobian(single_top, h_in[0])
            m_ref = EL.topk_neuron_mask(fb.h[0][None], rank=k)[0, 0]
            self.assertLess(float((jac_top - torch.diag(m_ref)).norm()), 1e-10)

            def single_rnd(v):
                hf = fb.h[0].detach().clone()
                hf[0] = v
                return EL.rand_orth_splice(hf[None], rank=k, seed=555)[0, 0]

            jac_rnd = torch.autograd.functional.jacobian(single_rnd, h_in[0])
            Q_ref = EL.rand_orth_basis((1, fb.T), fb.d, rank=k, seed=555, device=fb.h[0].device, dtype=fb.h[0].dtype)[0, 0]
            self.assertLess(float((jac_rnd - Q_ref @ Q_ref.T).norm()), 1e-10)

            sc, diag, chk = EL.dyn_ablation_row_scores(self.fb, rank=k, base_seed=42)
            self.assertTrue(chk['finite'])
            self.assertLess(chk['max_fwd_err'], 1e-5)
            self.assertEqual(set(sc.keys()), {'Top64_Neuron__concept', 'RandOrth64__concept'})
        finally:
            torch.use_deterministic_algorithms(prev)

    # ------------------------------------------------------------------ Exp A: Edge Knockout NaN protection & fidelity
    def test_edge_knockout_zero_exhausted_and_head_isolation(self):
        fb, _ = self.double()
        with torch.no_grad():
            real_ref = GR.real_values(fb, fb.x0[None])

        # 1. K=0 knockout matches real BERT (< 1e-5)
        ko0 = EL.run_with_edge_knockout(fb, [], record_layers=[0])
        self.assertLess(abs(ko0['concept'] - float(real_ref['concept'][0])), 1e-5)
        self.assertLess(abs(ko0['margin'] - float(real_ref['margin'][0])), 1e-5)
        self.assertEqual(ko0['row_exhausted_count'], 0)

        # 2. Extreme case: knock out ALL valid keys of row (l=0, h=0, q=0) -> zero NaN/Inf, P row == 0, count == 1
        all_keys_row0 = [(0, 0, 0, k_pos) for k_pos in range(fb.T)]
        ko_ex = EL.run_with_edge_knockout(fb, all_keys_row0, record_layers=[0])
        self.assertTrue(np.isfinite(ko_ex['concept']))
        self.assertTrue(np.isfinite(ko_ex['margin']))
        self.assertTrue(bool(torch.isfinite(ko_ex['patterns'][0]).all()))
        self.assertEqual(ko_ex['row_exhausted_count'], 1)
        self.assertEqual(float(ko_ex['patterns'][0][0, 0].abs().max()), 0.0)

        # 3. Head & row isolation: knocking out (l=0, h=0, q=0, k=1) only alters (h=0, q=0) at layer 0
        ko1 = EL.run_with_edge_knockout(fb, [(0, 0, 0, 1)], record_layers=[0])
        self.assertEqual(ko1['row_exhausted_count'], 0)
        self.assertEqual(float(ko1['patterns'][0][0, 0, 1]), 0.0)
        diff = (ko1['patterns'][0] - ko0['patterns'][0]).abs()
        diff[0, 0] = 0.0
        self.assertEqual(float(diff.max()), 0.0)

    # ------------------------------------------------------------------ Exp A: All 5 edge localization methods
    def test_all_5_edge_methods_shape_pad_mask_and_attnlrp_parity(self):
        fb, _ = self.double()

        # Verify AttnLRP_NoSAE P.retain_grad() does not disturb X.grad of LQ.attnlrp_chain_root(gamma=1.)
        G1 = IFP.PointGates(fb, fb.x0[None])
        X_ref = fb.x0[None].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            R_ref = LQ.attnlrp_chain_root(fb, G1, X_ref, gamma=1., root='concept')
            g_ref = torch.autograd.grad(R_ref.sum(), X_ref)[0]

        G2 = IFP.PointGates(fb, fb.x0[None])
        X_hook = fb.x0[None].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            _, _, r_hook = EL._attnlrp_full_edge_grads(fb, G2, X_hook, root='concept')
        self.assertLess(abs(r_hook - float(R_ref[0])), 1e-10)
        self.assertLess(float((X_hook.grad - g_ref).abs().max()), 1e-10)

        # Verify shapes, finiteness, and [PAD] masking across all 5 methods
        fake_pad_id = int(fb.batch['input_ids'][0, -1])
        scores, info = EL.compute_all_edge_scores(fb, root='concept', lam=1e-6, pad_token_id=fake_pad_id)
        self.assertEqual(set(scores.keys()), set(EL.EDGE_METHODS))
        self.assertLess(info['max_fwd_err'], 1e-5)
        for m, mat in scores.items():
            self.assertEqual(tuple(mat.shape), (fb.L, fb.H, fb.T, fb.T), m)
            self.assertTrue(bool(torch.isfinite(mat).all()), m)
            # Last token treated as [PAD] must be strictly 0 on both query and key axes
            self.assertEqual(float(mat[:, :, -1, :].abs().max()), 0.0, f'{m} pad query')
            self.assertEqual(float(mat[:, :, :, -1].abs().max()), 0.0, f'{m} pad key')

        # End-to-end row evaluation smoke test
        res = EL.evaluate_edge_localization_row(self.fb, ks=(1, 3), lam=1e-6, pad_token_id=0)
        self.assertTrue(res['checks']['finite'])
        self.assertLess(res['checks']['zero_ko_err'], 1e-5)
        self.assertIn('all_layers', res['results'])
        self.assertIn('l1_plus', res['results'])

    # ------------------------------------------------------------------ Runner summarize & markdown smoke tests
    def test_exp_a_and_b_summarize_markdown(self):
        # Exp A summarize
        recs_a = []
        for i in range(10):
            all_l = {}
            for m in EA.METHODS:
                scale = 0.25 if m == 'OP_SAE_OV' else 0.05
                all_l[m] = {
                    str(K): dict(
                        n_edges=K, delta_concept=-scale * K, abs_delta_concept=scale * K,
                        delta_margin=-scale * K, abs_delta_margin=scale * K, pred_flip=0,
                        row_exhausted_count=0,
                        pos_stats=dict(n=K, q_cls=0.3, q_sep=0.0, q_content=0.7, k_cls=0.0, k_sep=0.0, k_content=1.0),
                    )
                    for K in EA.KS
                }
            recs_a.append(dict(skipped_no_concepts=False, results=dict(all_layers=all_l, l1_plus=all_l)))
        Sa = EA.summarize(recs_a)
        Sa['rows'] = 10
        mda = EA.evaluate_markdown(Sa)
        self.assertIn('OP_SAE_OV', mda)
        self.assertEqual(Sa['scopes']['all_layers']['contrasts']['K=1__OP_SAE_OV_vs_SAE_Vanilla']['verdict'],
                         'OP_SAE_OV > SAE_Vanilla (sig)')

        # Exp B summarize
        recs_b, evs_b, c_recs, c_evs = [], [], {}, {}
        for i in range(10):
            sid = f's{i}'
            eff = {'del': [0., 0.5, 0.2, 0.], 'mask': [0., 0.5, 0.2, 0.]}
            recs_b.append(dict(
                sample_id=sid,
                scores={'Top64_Neuron__concept': [0., 0.3, 0.1, 0.], 'RandOrth64__concept': [0., 0.2, 0.1, 0.]},
                grad_l2={'Top64_Neuron': 0.2, 'RandOrth64': 0.1},
                offline=dict(concept=dict(root_value=1.0, effects=eff)),
                checks=dict(max_fwd_err=1e-5, finite=True),
            ))
            evs_b.append(dict(sample_id=sid, evaluation=dict(metrics={
                'Top64_Neuron__concept': dict(comp=0.30 + 0.001 * (i % 2), suff=0.06),
                'RandOrth64__concept': dict(comp=0.29 + 0.001 * (i % 2), suff=0.065),
            })))
            c_recs[sid] = dict(
                sample_id=sid,
                scores={f'{m}__concept': [0., 0.5, 0.2, 0.] for m in EB.CACHED_METHODS},
                grad_l2={m: 0.15 for m in EB.CACHED_METHODS},
            )
            c_evs[sid] = dict(sample_id=sid, evaluation=dict(metrics={
                'M6__concept': dict(comp=0.35, suff=0.04),
                'M6_specnorm__concept': dict(comp=0.31, suff=0.06),
                'M6_pca64__concept': dict(comp=0.28, suff=0.057),
                'M6_orth__concept': dict(comp=0.37 + 0.001 * (i % 2), suff=0.034),
            }))
        chk_b = EB.sanity_checks(recs_b, evs_b, c_recs, c_evs)
        self.assertTrue(chk_b['passed'])
        Sb = EB.summarize(recs_b, evs_b, c_recs, c_evs)
        Sb['rows'] = 10
        mdb = EB.evaluate_markdown(Sb)
        self.assertIn('Top64-Neuron', mdb)
        self.assertIn('RandOrth64', mdb)
        h1 = next(h for h in Sb['hypotheses'] if h['id'] == 'H1')
        self.assertEqual(h1['verdict'], 'win')


if __name__ == '__main__':
    unittest.main()
