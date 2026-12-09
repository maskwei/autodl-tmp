"""Unit tests for Two-Stage QK Feature Interactions (sfc_alti/qk_feature_interactions.py, scripts/run_qk_feature_interactions.py)."""
import copy
import unittest
import torch

from sfc_alti import gate_restoration as GR
from sfc_alti import qk_feature_interactions as QFI
from scripts import run_qk_feature_interactions as RQ
from . import test_qk_path as _tq


class TestQKFeatureInteractions(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    def test_mlp_ln2_linear_is_strictly_linear_and_zero_bias(self):
        fb, _ = self.double()
        prev = fb.model.bert.encoder.layer[0]
        g_p = fb.gate[0][1]
        s2_p = fb.s2[0][1]
        z0 = torch.zeros(fb.d, dtype=torch.float64)
        self.assertLess(float(QFI._mlp_ln2_linear(prev, g_p, s2_p, z0).abs().max()), 1e-14)
        torch.manual_seed(7)
        u = torch.randn(fb.d, dtype=torch.float64)
        v = torch.randn(fb.d, dtype=torch.float64)
        lhs = QFI._mlp_ln2_linear(prev, g_p, s2_p, 2.3 * u - 1.7 * v)
        rhs = 2.3 * QFI._mlp_ln2_linear(prev, g_p, s2_p, u) - 1.7 * QFI._mlp_ln2_linear(prev, g_p, s2_p, v)
        self.assertLess(float((lhs - rhs).abs().max()), 1e-12)

        xd = QFI._layer_x_decomposition(fb, layer=1)
        self.assertLess(xd['x_recon_err'], 1e-12)

    def test_stage1_edge_loadings_and_pad_filter(self):
        fb, _ = self.double()
        s1 = QFI.m6_orth_edge_loadings(fb, root='concept', top_k_edges=6, top_k_heads=3, min_layer=1)
        self.assertLess(s1['fwd_err'], 1e-6)
        self.assertGreater(len(s1['top_edges']), 0)
        for e in s1['top_edges']:
            self.assertGreater(e['loading'], 0.)
            self.assertGreaterEqual(e['layer'], 1)
        ps = s1['pos_stats']
        self.assertAlmostEqual(ps['q_cls'] + ps['q_sep'] + ps['q_content'], 1.0, places=6)
        self.assertAlmostEqual(ps['k_cls'] + ps['k_sep'] + ps['k_content'], 1.0, places=6)

        # Verify pad_token_id filtering zeroes out masked positions
        fake_pad = int(fb.batch['input_ids'][0, 1])
        s1_pad = QFI.m6_orth_edge_loadings(fb, root='concept', top_k_edges=6, pad_token_id=fake_pad, min_layer=1)
        self.assertFalse(bool(s1_pad['valid_mask'][1]))
        self.assertEqual(float(s1_pad['loadings'][:, :, 1, :].abs().max()), 0.)
        self.assertEqual(float(s1_pad['loadings'][:, :, :, 1].abs().max()), 0.)

    def test_stage2_raw_and_centered_bilinear_exactness(self):
        fb, _ = self.double()
        s1 = QFI.m6_orth_edge_loadings(fb, root='concept', top_k_edges=3, min_layer=1)
        e0 = s1['top_edges'][0]
        dc = QFI.decompose_qk_score_pairs(fb, e0['layer'], e0['head'], e0['q_pos'], e0['k_pos'], top_pairs=5)
        self.assertLess(dc['checks']['x_recon_err'], 1e-12)
        self.assertLess(dc['checks']['raw_decomp_err'], 1e-10)
        self.assertLess(dc['checks']['centered_decomp_err'], 1e-10)
        self.assertLess(dc['checks']['c_sum_err'], 1e-10)
        self.assertAlmostEqual(
            dc['raw_shares']['ff_abs_share']
            + dc['raw_shares']['fe_ef_abs_share']
            + dc['raw_shares']['fb_abs_share']
            + dc['raw_shares']['ee_res_abs_share'],
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            dc['centered_shares']['ff_abs_share']
            + dc['centered_shares']['fe_ef_abs_share']
            + dc['centered_shares']['fb_abs_share']
            + dc['centered_shares']['ee_res_abs_share'],
            1.0,
            places=6,
        )

    def test_stage3_qk_only_intervention_and_determinism(self):
        fb, _ = self.double()
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            res = QFI.row_analysis(fb, root='concept', top_edges=5, top_pairs=4, ks=(1, 3, 5), n_rand=3, seed=11)
            chk = res['checks']
            self.assertTrue(chk['finite'])
            self.assertLess(chk['stage1_fwd_err'], 1e-5)
            self.assertLess(chk['stage2_x_recon_err'], 1e-10)
            self.assertLess(chk['stage2_raw_decomp_err'], 1e-10)
            self.assertLess(chk['stage2_centered_decomp_err'], 1e-10)
            self.assertLess(chk['stage3_zero_delta_err'], 1e-10)
            self.assertEqual(chk['stage3_non_target_row_err'], 0.)
            self.assertIn('1', res['stage3']['cumulative'])
            self.assertIn('3', res['stage3']['cumulative'])
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_runner_sanity_and_summarize_markdown(self):
        fb, _ = self.double()
        base = QFI.row_analysis(fb, root='concept', top_edges=5, top_pairs=4, ks=(1, 5, 10), n_rand=2, seed=5)
        recs = []
        for i in range(6):
            r = copy.deepcopy(base)
            r['sample_id'] = f's{i}'
            r['skipped_no_concepts'] = False
            r['seconds'] = dict(analysis=0.5)
            recs.append(r)
        s_chk = RQ.sanity_checks(recs)
        self.assertTrue(s_chk['passed'])
        S = RQ.summarize(recs)
        S['rows'] = len(recs)
        md = RQ.evaluate_markdown(S)
        self.assertIn('Stage 2: Exact Bilinear QK Decomposition', md)
        self.assertIn('Stage 3: Cumulative QK-only Causal Intervention', md)


if __name__ == '__main__':
    unittest.main()
