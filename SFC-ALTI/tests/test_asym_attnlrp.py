"""Unit tests for AsymAttnLRP (sfc_alti/asym_attnlrp.py, scripts/run_asym_attnlrp.py)."""
import copy
import unittest
import torch

from sfc_alti import integrated_feature_path as IFP
from sfc_alti import gate_restoration as GR
from sfc_alti import literature_qk as LQ
from sfc_alti import asym_attnlrp as AA
from scripts import run_asym_attnlrp as RA
from . import test_qk_path as _tq


def _rel(a, b):
    return float((a - b).abs().max()) / max(1e-12, float(b.abs().max()))


class TestAsymAttnLRP(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    def test_forward_and_reduction_identities(self):
        fb, fb_m = self.double()
        with torch.no_grad():
            ref = GR.real_values(fb, fb.x0[None])
        G_c = IFP.PointGates(fb, fb.x0[None])
        G_m = IFP.PointGates(fb_m, fb_m.x0[None])
        for gamma in (0., 1.):
            for r, f, G in (('concept', fb, G_c), ('margin', fb_m, G_m)):
                X_ref = f.x0[None].detach().clone().requires_grad_(True)
                R_ref = LQ.attnlrp_chain_root(f, G, X_ref, gamma=gamma, root=r, check_tol=1e-6)
                g_ref = torch.autograd.grad(R_ref.sum(), X_ref)[0]
                self.assertLess(abs(float(R_ref[0]) - float(ref[r][0])), 1e-5, (gamma, r))

                for fn in (AA.asym_local_chain_root, AA.asym_stream_chain_root):
                    X = f.x0[None].detach().clone().requires_grad_(True)
                    R = fn(f, G, X, gamma_ov=gamma, gamma_qk=gamma, root=r, check_tol=1e-6, share_equal=False)
                    g = torch.autograd.grad(R.sum(), X)[0]
                    self.assertLess(abs(float(R[0]) - float(ref[r][0])), 1e-5, (fn.__name__, gamma, r))
                    self.assertLess(_rel(g, g_ref), 1e-6, (fn.__name__, gamma, r))

    def test_asymmetric_variants_are_distinct(self):
        fb, fb_m = self.double()
        G_c = IFP.PointGates(fb, fb.x0[None])
        X0 = fb.x0[None].detach()

        def grad_of(fn, g_ov, g_qk):
            X = X0.clone().requires_grad_(True)
            R = fn(fb, G_c, X, gamma_ov=g_ov, gamma_qk=g_qk, root='concept', check_tol=1e-6)
            return torch.autograd.grad(R.sum(), X)[0]

        g_feat = grad_of(AA.asym_stream_chain_root, 0., 0.)
        g_full = grad_of(AA.asym_stream_chain_root, 1., 1.)
        g_loc = grad_of(AA.asym_local_chain_root, 0., 1.)
        g_str = grad_of(AA.asym_stream_chain_root, 0., 1.)

        self.assertGreater(_rel(g_str, g_feat), 1e-6)
        self.assertGreater(_rel(g_str, g_full), 1e-6)
        self.assertGreater(_rel(g_loc, g_feat), 1e-6)
        if fb.L >= 3:
            self.assertGreater(_rel(g_str, g_loc), 1e-7)
        else:
            self.assertLess(_rel(g_str, g_loc), 1e-12)

        from transformers import BertForSequenceClassification
        from sfc_alti.topk_sae import TopKSAE
        torch.manual_seed(29)
        cfg3 = copy.deepcopy(self.model.config)
        cfg3.num_hidden_layers = 3
        m3 = BertForSequenceClassification(cfg3).eval().double()
        d3 = cfg3.hidden_size
        saes3 = {l: TopKSAE(d3, 96, 6).eval().double().requires_grad_(False) for l in range(3)}
        for s in saes3.values():
            with torch.no_grad():
                s.b_dec.normal_(0, .05)
                s.encoder.bias.normal_(0, .05)
        fb3, _ = _tq._build(m3, saes3, self.batch)
        G3 = IFP.PointGates(fb3, fb3.x0[None])
        X3 = fb3.x0[None].detach()

        def grad3(fn):
            X = X3.clone().requires_grad_(True)
            R = fn(fb3, G3, X, gamma_ov=0., gamma_qk=1., root='concept', check_tol=1e-6)
            return torch.autograd.grad(R.sum(), X)[0]

        self.assertGreater(_rel(grad3(AA.asym_stream_chain_root), grad3(AA.asym_local_chain_root)), 1e-8)

    def test_row_scores_deterministic_and_special_tokens_zero(self):
        fb, fb_m = self.fb, self.fb_m
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            sc, chk = AA.row_scores(fb, fb_m, self.tok, ig_m=2)
            self.assertTrue(chk['finite'])
            self.assertLess(chk['max_fwd_err'], 1e-3)
            self.assertLess(chk['local_reduces_to_attnlrp'], 1e-4)
            self.assertLess(chk['stream_reduces_to_attnlrp'], 1e-4)
            self.assertEqual(len(sc), 20)
            for k, v in sc.items():
                self.assertEqual(float(v[0]), 0., k)
                self.assertEqual(float(v[-1]), 0., k)
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_summarize_and_hypotheses(self):
        recs, evs = [], []
        methods = [f'{m}__{r}' for m in RA.NEW_METHODS + RA.REF_METHODS for r in RA.ROOTS]
        for i in range(12):
            eff = {
                'cut': [0., 0.3, 0.2, 0.1, 0.05, 0.],
                'ren': [0., 0.4, 0.25, 0.12, 0.06, 0.],
                'mask': [0., 0.5, 0.3, 0.15, 0.07, 0.],
                'del': [0., 0.55, 0.32, 0.16, 0.08, 0.],
            }
            sc = {m: [0., 0.5, 0.3, 0.15, 0.07, 0.] for m in methods}
            recs.append(
                dict(
                    sample_id=f's{i}',
                    scores=sc,
                    offline={r: dict(root_value=1.0, effects=eff) for r in RA.ROOTS},
                    checks=dict(
                        max_fwd_err=1e-5,
                        local_reduces_to_attnlrp=1e-6,
                        stream_reduces_to_attnlrp=1e-6,
                        finite=True,
                    ),
                )
            )
            metrics = {}
            for m in methods:
                if m.startswith('AsymAttnLRP_stream_mask__'):
                    metrics[m] = dict(comp=0.45 + 0.001 * (i % 3), suff=0.01 + 0.001 * (i % 2))
                else:
                    metrics[m] = dict(comp=0.35 + 0.001 * (i % 3), suff=0.04 + 0.001 * (i % 2))
            evs.append(dict(sample_id=f's{i}', evaluation=dict(metrics=metrics)))
        res = RA.sanity_checks(recs, evs)
        self.assertTrue(res['passed'])
        S = RA.summarize(recs, evs)
        S['rows'] = 12
        md = RA.evaluate_markdown(S)
        self.assertIn('Pre-registered hypotheses', md)
        h2 = next(h for h in S['hypotheses'] if h['id'] == 'H2')
        self.assertEqual(h2['verdict'], 'win')


if __name__ == '__main__':
    unittest.main()
