"""OV / QK path-specific SAE-error routing (sfc_alti/path_error_routing.py): software tests on the 2-layer fixture
BERT with random TopK SAEs (CPU).  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_path_error_routing -v
"""
import itertools
import unittest
import torch
from sfc_alti import integrated_feature_path as IFP
from sfc_alti import qk_path_attribution as Q
from sfc_alti import gate_restoration as GR
from sfc_alti import path_error_routing as PR
from . import test_qk_path as _tq
from . import test_gate_restoration as _tg

_grad, _rel = _tg._grad, _tg._rel

CONFIGS = list(itertools.product((0., 1.), (0., 1.)))


class TestPathErrorRouting(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']
    double = _tg.TestGateRestoration.__dict__['double']

    def gx(self, fn, fb):
        return (_grad(fn, fb.x0[None])[0] * fb.x0).sum(-1)

    def test_forward_value(self):
        for fb, root in self.cases:
            X = IFP.path_points(fb.x0, IFP.baseline_x0(fb, self.tok, 'zero'), [.4, 1.])
            G = IFP.PointGates(fb, X)
            for go, gq in CONFIGS:
                for share in (True, False):
                    # the value depends on gamma_ov only (patterns keep their frozen value): exactly chain(gamma_ov)
                    self.assertTrue(torch.equal(PR.routed_root(fb, G, X, go, gq, root, share_equal=share),
                                                GR.chain_root(fb, G, X, go, root, ('qk',))), (root, go, gq, share))
            a, b = PR.routed_root(fb, G, X, 0., 1., root), PR.routed_root(fb, G, X, 1., 0., root)
            self.assertLess(float((a - b).abs().max()), 1e-4)       # splice value = h up to the reconstruction rounding

    def test_reductions(self):
        for fb, root in self.cases:
            G = IFP.PointGates(fb, fb.x0[None])
            for g in (0., 1.):
                ref = self.gx(lambda Z: GR.chain_root(fb, G, Z, g, root, ('qk',)), fb)          # M6+QK / M5+QK
                self.assertTrue(torch.equal(self.gx(lambda Z: PR.routed_root(fb, G, Z, g, g, root), fb), ref), (root, g))
                two = self.gx(lambda Z: PR.routed_root(fb, G, Z, g, g, root, share_equal=False), fb)
                self.assertLess(_rel(two, ref), 1e-5, (root, g))
            for go, gq in CONFIGS:                                   # no QK factor: OV(gamma_ov) = M6 / M5
                ref = self.gx(lambda Z: GR.chain_root(fb, G, Z, go, root, ()), fb)
                self.assertTrue(torch.equal(self.gx(lambda Z: PR.routed_root(fb, G, Z, go, gq, root, ()), fb), ref), (root, go, gq))

    def test_global_reductions(self):
        ov = {0.: torch.tensor([1., 2.]), 1.: torch.tensor([3., 5.])}
        tot = {0.: torch.tensor([2., 1.]), 1.: torch.tensor([7., 4.])}
        for g in (0., 1.):
            t, o, q = PR.global_scores(ov, tot, g, g)
            self.assertTrue(torch.equal(t, tot[g])); self.assertTrue(torch.equal(o, ov[g]))
        t, o, q = PR.global_scores(ov, tot, 0., 1.)
        self.assertTrue(torch.equal(t, ov[0.] + tot[1.] - ov[1.]))

    def test_path_class_identities_two_layers(self):
        """Concept root, L = 2: one splice (layer 0), consumed by layer 1.  With T_S(g) = scores with patterns live at the
        layers in S (error weight g), the exact path classes (Moebius) give
            E(go, gq) = T_{0}(go) + [T_{01}(gq) - T_{0}(gq)]   (gate by the edge that consumes splice 0)
            G(go, gq) = T_{}(go)  + [T_{01}(gq) - T_{}(gq)]    (gate by the whole path)."""
        fb = self.fb
        if fb.L != 2:
            self.skipTest('fixture is not 2-layer')
        G = IFP.PointGates(fb, fb.x0[None])
        Tq = lambda S, g: self.gx(lambda Z: Q.chain_root(fb, G, Z, 0, g, 'concept', list(S)), fb)
        for go, gq in CONFIGS:
            e = self.gx(lambda Z: PR.routed_root(fb, G, Z, go, gq, 'concept', share_equal=False), fb)
            want = Tq([0], go) + Tq([0, 1], gq) - Tq([0], gq)
            self.assertLess(_rel(e, want), 1e-5, (go, gq))
            ov = {g: Tq([], g) for g in (0., 1.)}
            tot = {g: Tq([0, 1], g) for g in (0., 1.)}
            gl, _, _ = PR.global_scores(ov, tot, go, gq)
            self.assertLess(_rel(gl, Tq([], go) + Tq([0, 1], gq) - Tq([], gq)), 1e-6, (go, gq))

    def test_surrogate_finite_difference(self):
        for fb, root in zip(self.double(), ('concept', 'margin')):
            X = fb.x0[None]
            G = IFP.PointGates(fb, X)
            torch.manual_seed(4)
            v = torch.zeros_like(X); v[:, 1:-1] = torch.randn_like(X[:, 1:-1])
            for go, gq in CONFIGS:
                a = _grad(lambda Z: PR.routed_root(fb, G, Z, go, gq, root, share_equal=False), X)
                sur = lambda Z: PR.routed_root(fb, G, Z, go, gq, root, value='live', share_equal=False)
                b = _grad(sur, X)
                self.assertLess(_rel(a, b), 1e-9, (root, go, gq))
                ad = float((b * v).sum())
                with torch.no_grad():
                    best = min(abs((float(sur(X + e * v).sum()) - float(sur(X - e * v).sum())) / (2 * e) - ad) / max(abs(ad), 1e-12)
                               for e in (1e-3, 1e-4, 1e-5))
                self.assertLess(best, 1e-5, (root, go, gq))

    def test_splice_conservation(self):
        for fb, root in self.cases:
            X = fb.x0[None]
            G = IFP.PointGates(fb, X)
            taps = []
            Xg = X.clone().requires_grad_(True)
            with torch.enable_grad():
                R = GR.chain_root(fb, G, Xg, 1., root, ('qk',), taps=taps)
                grads = torch.autograd.grad(R.sum(), taps)
            for l, (h, g) in enumerate(zip(taps, grads)):
                err = float(PR.splice_conservation(fb, G, l, h.detach(), g).max())
                self.assertLess(err, 1e-4 * max(1., float((g * h).abs().sum())), (root, l))


if __name__ == '__main__':
    unittest.main()
