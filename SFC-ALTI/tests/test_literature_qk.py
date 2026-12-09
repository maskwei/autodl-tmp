"""Unit tests for literature-grounded QK attribution methods (sfc_alti/literature_qk.py, scripts/run_literature_qk.py)."""
import copy
import unittest
import torch

from sfc_alti import integrated_feature_path as IFP
from sfc_alti import gate_restoration as GR
from sfc_alti import attention_edge as AE
from sfc_alti import literature_qk as LQ
from scripts import run_literature_qk as RL
from . import test_qk_path as _tq


def _rel(a, b):
    return float((a - b).abs().max()) / max(1e-12, float(b.abs().max()))


class TestLiteratureQK(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    def test_half_rule_forward_and_half_gradient(self):
        a = torch.randn(3, 4, requires_grad=True, dtype=torch.float64)
        b = torch.randn(4, 5, requires_grad=True, dtype=torch.float64)
        z_ref = a @ b
        z_half = LQ.half_rule(a @ b)
        self.assertLess(float((z_half - z_ref).abs().max()), 1e-14)
        w = torch.randn_like(z_ref)
        ga_ref, gb_ref = torch.autograd.grad((z_ref * w).sum(), (a, b))
        ga_half, gb_half = torch.autograd.grad((z_half * w).sum(), (a, b))
        self.assertLess(float((ga_half - 0.5 * ga_ref).abs().max()), 1e-14)
        self.assertLess(float((gb_half - 0.5 * gb_ref).abs().max()), 1e-14)

    def test_attnlrp_forward_matches_real_model(self):
        fb, fb_m = self.double()
        with torch.no_grad():
            ref = GR.real_values(fb, fb.x0[None])
        G_c = IFP.PointGates(fb, fb.x0[None])
        G_m = IFP.PointGates(fb_m, fb_m.x0[None])
        for gamma in (0., 1.):
            for r, f, G in (('concept', fb, G_c), ('margin', fb_m, G_m)):
                R = LQ.attnlrp_chain_root(f, G, f.x0[None], gamma=gamma, root=r, check_tol=1e-6)
                self.assertLess(abs(float(R[0]) - float(ref[r][0])), 1e-5, msg=(gamma, r))

    def test_attnlrp_ig_scores_finite_and_zero_special(self):
        fb, fb_m = self.cls_fb() if hasattr(self, 'cls_fb') else (self.fb, self.fb_m)
        sc = LQ.attnlrp_ig_scores(fb, fb_m, self.tok, m=3)
        for k, v in sc.items():
            self.assertTrue(bool(torch.isfinite(v).all()), k)
            self.assertEqual(float(v[0]), 0., k)
            self.assertEqual(float(v[-1]), 0., k)

    def test_decompx_bilinear_atpstar_identities(self):
        fb, fb_m = self.double()
        Greal, _ = AE.real_grads(fb)
        Gfrozen = {'concept': AE.chain_grads(fb, 1., 'concept')[0], 'margin': AE.chain_grads(fb_m, 1., 'margin')[0]}
        Gfeat = {'concept': AE.chain_grads(fb, 0., 'concept')[0], 'margin': AE.chain_grads(fb_m, 0., 'margin')[0]}
        for mode in ('full', 'feat'):
            res = LQ.decompx_bilinear_atpstar(fb, Greal, Gfrozen, Gfeat, subvec_mode=mode, return_details=True)
            chk = res['checks']
            self.assertLess(chk['add_err'], 1e-5, mode)
            self.assertLess(chk['bilinear_id_err'], 1e-5, mode)
            self.assertLess(chk['layer0_ds_max'], 1e-12, mode)
            self.assertLess(chk['softmax_rowsum_err'], 1e-12, mode)
            self.assertEqual(chk['softmax_masked_col_max'], 0., mode)
            self.assertLess(chk['zero_ds_renorm_err'], 1e-12, mode)
            self.assertLess(float(res['dS_layers'][0].abs().max()), 1e-12, mode)

    def test_hop1_and_row_scores_deterministic(self):
        fb, fb_m = self.fb, self.fb_m
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            m6 = {
                'concept': torch.randn(fb.T, dtype=torch.float64),
                'margin': torch.randn(fb.T, dtype=torch.float64),
            }
            sc, sp, chk = LQ.row_scores(fb, fb_m, self.tok, m6, ig_m=2)
            self.assertTrue(chk['finite'])
            self.assertLess(chk['attnlrp_fwd_err'], 1e-3)
            self.assertLess(chk['decompx_add_err_full'], 1e-4)
            self.assertLess(chk['decompx_add_err_feat'], 1e-4)
            self.assertLess(chk['bilinear_id_err'], 1e-4)
            for v in sc.values():
                self.assertEqual(float(v[0]), 0.)
                self.assertEqual(float(v[-1]), 0.)
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_summarize_and_hypotheses(self):
        recs, evs = [], []
        methods = [f'{m}__{r}' for m in RL.NEW_METHODS + RL.REF_METHODS for r in RL.ROOTS]
        for i in range(12):
            T = 6
            eff = {
                'cut': [0., 0.3, 0.2, 0.1, 0.05, 0.],
                'ren': [0., 0.4, 0.25, 0.12, 0.06, 0.],
                'mask': [0., 0.5, 0.3, 0.15, 0.07, 0.],
                'del': [0., 0.55, 0.32, 0.16, 0.08, 0.],
            }
            sc = {m: [0., 0.5, 0.3, 0.15, 0.07, 0.] for m in methods}
            sp = {
                'score_decompx_full': [0., 0.1, 0.05, 0.03, 0.01, 0.],
                'score_decompx_feat': [0., 0.08, 0.04, 0.02, 0.01, 0.],
                'score_hop1': [0., 0.09, 0.05, 0.03, 0.01, 0.],
            }
            recs.append(
                dict(
                    sample_id=f's{i}',
                    scores=sc,
                    offline={
                        r: dict(
                            root_value=1.0,
                            effects=eff,
                            oracle_score_lin_clean=[0., 0.1, 0.05, 0.03, 0.01, 0.],
                            score_preds=sp,
                        )
                        for r in RL.ROOTS
                    },
                    checks=dict(
                        attnlrp_fwd_err=1e-5,
                        decompx_add_err_full=1e-6,
                        decompx_add_err_feat=1e-6,
                        bilinear_id_err=1e-6,
                        layer0_ds_max=0.,
                        softmax_rowsum_err=0.,
                        softmax_masked_col_max=0.,
                        zero_ds_renorm_err=0.,
                        finite=True,
                    ),
                )
            )
            metrics = {}
            for m in methods:
                if m.startswith('M6__'):
                    metrics[m] = dict(comp=0.35 + 0.001 * (i % 3), suff=0.04 + 0.001 * (i % 2))
                elif m.startswith('AtPStar_Bilinear_frozen__'):
                    metrics[m] = dict(comp=0.45 + 0.001 * (i % 3), suff=0.01 + 0.001 * (i % 2))
                else:
                    metrics[m] = dict(comp=0.35 + 0.001 * (i % 3), suff=0.04 + 0.001 * (i % 2))
            evs.append(dict(sample_id=f's{i}', evaluation=dict(metrics=metrics)))
        res = RL.sanity_checks(recs, evs)
        self.assertTrue(res['passed'])
        S = RL.summarize(recs, evs)
        S['rows'] = 12
        md = RL.evaluate_markdown(S)
        self.assertIn('Pre-registered hypotheses', md)
        h2 = next(h for h in S['hypotheses'] if h['id'] == 'H2')
        self.assertEqual(h2['verdict'], 'win')


if __name__ == '__main__':
    unittest.main()
