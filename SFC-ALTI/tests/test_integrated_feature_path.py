"""Integrated Feature-Path attribution (sfc_alti/integrated_feature_path.py): software tests on the 2-layer
fixture BERT with random TopK SAEs (CPU).  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_integrated_feature_path -v
"""
import unittest
import torch
from sfc_alti.topk_sae import TopKSAE
from sfc_alti import attribution_graph as A
from sfc_alti import token_sources as TS
from sfc_alti import integrated_feature_path as IFP
from .helpers import fixture


class TestIntegratedFeaturePath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config, model, tok, meta, row, batch, _ = fixture()
        torch.manual_seed(13)
        d = model.config.hidden_size
        saes = {l: TopKSAE(d, 96, 6).eval().requires_grad_(False) for l in range(model.config.num_hidden_layers)}
        for s in saes.values():
            with torch.no_grad():
                s.b_dec.normal_(0, .05); s.encoder.bias.normal_(0, .05)
        fb = A.FrozenBert(model, saes, batch)
        L = fb.L
        active = fb.feats[L - 1][1][fb.feats[L - 1][0] == 0].tolist()
        cls.tok, cls.model, cls.saes, cls.batch = tok, model, saes, batch
        cls.fb = A.FrozenBert(model, saes, batch, [(active[0], .7), (active[1], -.4)])
        cls.fb_m = A.FrozenBert(model, saes, batch, None)
        cls.zero = IFP.baseline_x0(cls.fb, tok, 'zero')

    def test_alphas(self):
        for r in IFP.RULES:
            self.assertEqual(IFP.alphas(1, r), [1.0])            # m = 1 is the current method (alpha = 1), never 0.5
        self.assertEqual(IFP.alphas(4, 'midpoint'), [.125, .375, .625, .875])
        self.assertEqual(IFP.alphas(4, 'left_riemann'), [0., .25, .5, .75])
        self.assertEqual(IFP.alphas(4, 'right_riemann'), [.25, .5, .75, 1.])

    def test_baselines(self):
        fb = self.fb
        for k in IFP.BASELINES:
            b = IFP.baseline_x0(fb, self.tok, k)
            self.assertTrue(torch.equal(b[0], fb.x0[0]) and torch.equal(b[-1], fb.x0[-1]), k)
        self.assertEqual(float(self.zero[1:-1].abs().max()), 0.)
        self.assertLess(float((IFP.baseline_x0(fb, self.tok, 'mask') - TS.baseline_x0(fb, self.tok)).abs().max()), 1e-6)
        self.assertTrue(torch.equal(IFP.path_points(fb.x0, self.zero, [1.])[0], fb.x0))

    def test_m1_reproduces_m6_m5(self):
        for fb in (self.fb, self.fb_m):
            root = 'concept' if fb.concepts else 'margin'
            b = IFP.baseline_x0(fb, self.tok, 'zero')
            for g, ref in ((0., A.replacement_token_scores(fb)), (1., A.total_frozen_token_scores(fb))):
                s, _ = IFP.ifp_scores(fb, b, 1, g, 'midpoint', root)
                self.assertLess(float((s[1:-1] - ref[1:-1]).abs().max()), 1e-5, (root, g))
                self.assertEqual(float(s[0]), 0.); self.assertEqual(float(s[-1]), 0.)

    def test_value_equals_h_at_every_point_any_gamma(self):
        for fb, root in ((self.fb, 'concept'), (self.fb_m, 'margin')):
            for g in (0., .3, 1.):
                _, info = IFP.ifp_scores(fb, self.zero, 6, g, 'midpoint', root, chunk=4, check_tol=1e-4)   # asserts inside
                self.assertLess(info['max_value_error'], 1e-3)

    def test_gates_recomputed(self):
        fb = self.fb
        G = IFP.PointGates(fb, IFP.path_points(fb.x0, self.zero, [.25, 1.]))
        self.assertGreater(max(float((G.P[l][0] - G.P[l][1]).abs().max()) for l in range(fb.L)), 1e-4)
        self.assertLess(max(float((G.P[l][1] - fb.P[l]).abs().max()) for l in range(fb.L)), 1e-5)
        self.assertLess(max(float((G.e[l][1] - fb.e[l]).abs().max()) for l in range(fb.L)), 1e-5)
        sets = lambda l, i: {(int(p), int(f)) for t, p, f in zip(*G.active[l]) if int(t) == i}
        self.assertTrue(any(sets(l, 0) != sets(l, 1) for l in range(fb.L)))

    def test_chunking_and_finite_difference(self):
        fb = self.fb
        a, _ = IFP.ifp_scores(fb, self.zero, 5, 0., 'midpoint', 'concept', chunk=1)
        b, _ = IFP.ifp_scores(fb, self.zero, 5, 0., 'midpoint', 'concept', chunk=8)
        self.assertLess(float((a - b).abs().max()), 1e-5)
        X = IFP.path_points(fb.x0, self.zero, [.5])
        G = IFP.PointGates(fb, X)
        torch.manual_seed(3)
        v = torch.zeros_like(X); v[:, 1:-1] = torch.randn_like(X[:, 1:-1])
        for g in (0., 1.):
            Xg = X.clone().requires_grad_(True)
            ad = float((torch.autograd.grad(IFP.frozen_root(fb, G, Xg, g).sum(), Xg)[0] * v).sum())
            with torch.no_grad():
                fd = float(IFP.frozen_root(fb, G, X + .1 * v, g) - IFP.frozen_root(fb, G, X - .1 * v, g)) / .2
            self.assertLess(abs(ad - fd) / max(abs(ad), 1e-8), 1e-3)

    def test_secant_matches_existing_c8(self):
        fb = self.fb
        base = TS.baseline_x0(fb, self.tok)
        F = TS.secant_frozen(fb, base)
        old = (TS.gradient(fb, frozen=F, mode='linear') * (fb.x0 - base)).sum(-1)
        new = IFP.secant_scores(fb, base, 'concept')
        self.assertLess(float((old.cpu() - new).abs().max()), 1e-5)
        self.assertEqual(IFP.secant_scores(self.fb_m, base, 'margin').shape[0], fb.T)

    def test_live_root_is_real_model_and_ig_completeness(self):
        fb = self.fb
        with torch.no_grad():
            self.assertAlmostEqual(float(IFP.live_root(fb, fb.x0[None], 'concept')), float(fb.root), places=4)
            self.assertAlmostEqual(float(IFP.live_root(self.fb_m, fb.x0[None], 'margin')), self.fb_m.margin, places=4)
            ref = float(TS.chain_root(fb, self.zero, attn=True, gates=True, ln='live'))
            self.assertAlmostEqual(float(IFP.live_root(fb, self.zero[None], 'concept')), ref, places=4)
        rr = IFP.real_roots(fb, self.zero, 'concept')
        s, _ = IFP.ig_scores(fb, self.zero, 256, 'midpoint', 'concept')
        dR = rr['preact'][0] - rr['preact'][1]
        self.assertLess(abs(float(s.sum()) - dR), 2e-2 * max(1., abs(dR)))


if __name__ == '__main__':
    unittest.main()
