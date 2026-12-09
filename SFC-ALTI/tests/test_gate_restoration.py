"""Restorable-gate chain, real-model OV / OV+QK gradients, finite-perturbation effects
(sfc_alti/gate_restoration.py): software tests on the 2-layer fixture BERT with random TopK SAEs (CPU).
NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_gate_restoration -v
"""
import copy
import itertools
import unittest
import torch
from sfc_alti import attribution_graph as A
from sfc_alti import integrated_feature_path as IFP
from sfc_alti import qk_path_attribution as Q
from sfc_alti import gate_restoration as GR
from . import test_qk_path as _tq

_build = _tq._build

SUBSETS = [tuple(c) for k in range(len(GR.FACTORS) + 1) for c in itertools.combinations(GR.FACTORS, k)]


def _grad(fn, X):
    Xg = X.clone().requires_grad_(True)
    with torch.enable_grad():
        return torch.autograd.grad(fn(Xg).sum(), Xg)[0]


def _rel(a, b):
    return float((a - b).abs().max()) / max(1e-12, float(b.abs().max()))


class TestGateRestoration(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _build(model, saes, cls.batch)
        return cls._d

    def points(self, fb):
        return IFP.path_points(fb.x0, IFP.baseline_x0(fb, self.tok, 'zero'), [.3, 1.])

    # ---------------------------------------------------------------- forward value
    def test_forward_identity_every_subset(self):
        for fb, root in self.cases:
            X = self.points(fb)
            G = IFP.PointGates(fb, X)
            for g in (0., 1.):
                ref = IFP.frozen_root(fb, G, X, g, root)
                for s in SUBSETS:
                    self.assertTrue(torch.equal(GR.chain_root(fb, G, X, g, root, s), ref), (root, g, s))

    def test_qk_only_reproduces_qk_module(self):
        for fb, root in self.cases:
            X = self.points(fb)
            G = IFP.PointGates(fb, X)
            for g in (0., 1.):
                a = _grad(lambda Z: GR.chain_root(fb, G, Z, g, root, ('qk',)), X)
                b = _grad(lambda Z: Q.chain_root(fb, G, Z, 0, g, root, 'all'), X)
                self.assertTrue(torch.equal(a, b), (root, g))

    # ---------------------------------------------------------------- real model
    def test_real_root_values(self):
        for fb, root in self.cases:
            X = self.points(fb)
            live = IFP.live_root(fb, X, root)
            self.assertLess(float((GR.real_root(fb, X, root) - live).abs().max()), 1e-5)
            self.assertLess(float((GR.real_root(fb, X, root, True) - live).abs().max()), 1e-5)
            self.assertLess(float((GR.real_values(self.fb, X)[root] - live).abs().max()), 1e-5)

    def test_restore_all_equals_real_gradient(self):
        for fb, root in self.cases:
            X = self.points(fb)
            G = IFP.PointGates(fb, X)
            full = _grad(lambda Z: GR.chain_root(fb, G, Z, 1., root, GR.FACTORS), X)
            ov = _grad(lambda Z: GR.chain_root(fb, G, Z, 1., root, ('ln', 'gelu', 'tanh')), X)
            self.assertLess(_rel(full, _grad(lambda Z: GR.real_root(fb, Z, root), X)), 1e-4, root)
            self.assertLess(_rel(ov, _grad(lambda Z: GR.real_root(fb, Z, root, True), X)), 1e-4, root)

    # ---------------------------------------------------------------- scores
    def test_path_scores_reproduce_existing(self):
        for fb, root in self.cases:
            z = torch.zeros_like(fb.x0)
            specs = {'m6': GR.chain_spec(0.), 'm5': GR.chain_spec(1.), 'm6qk': GR.chain_spec(0., ('qk',))}
            sc = GR.path_scores(fb, z, specs, 1, 'midpoint', root)['scores']
            self.assertLess(float((sc['m6'] - A.replacement_token_scores(fb).double()).abs().max()), 1e-5, root)
            self.assertLess(float((sc['m5'] - A.total_frozen_token_scores(fb).double()).abs().max()), 1e-5, root)
            q = Q.path_scores(fb, z, 1, 0., 'midpoint', root)['scores']['total']
            self.assertLess(float((sc['m6qk'] - q).abs().max()), 1e-6, root)
            b = IFP.baseline_x0(fb, self.tok, 'zero')
            s, _ = IFP.ifp_scores(fb, b, 4, 0., 'midpoint', root, chunk=3)
            r = GR.path_scores(fb, b, {'ifp': GR.chain_spec(0.)}, 4, 'midpoint', root, chunk=3, per_alpha=True,
                               sae_norms=('ifp',), gate_stats=True)
            self.assertLess(float((r['scores']['ifp'] - s.double()).abs().max()), 1e-6, root)
            self.assertEqual(len(r['info']['integrand']['ifp']), 4)
            self.assertEqual(len(r['info']['gates']), 4)
            self.assertEqual(len(r['info']['sae_norms']['ifp']), 4)

    def test_real_ig_quadrature_converges(self):
        for fb, root in self.cases:
            b = IFP.baseline_x0(fb, self.tok, 'zero')
            rv = GR.real_values(self.fb, torch.stack([fb.x0, b]))[root]
            dR = float(rv[0] - rv[1])
            gaps = []
            # Near the zero baseline, LayerNorm makes the integrand vary sharply.
            # Even float64 has a ~1.2e-3 gap at 32 nodes on this fixture; use
            # enough quadrature nodes to converge without relaxing the tolerance.
            for m in (2, 128):
                s = GR.path_scores(fb, b, {'ig': GR.real_spec()}, m, 'gauss_legendre', root)['scores']['ig']
                gaps.append(abs(float(s.sum()) - dR))
            self.assertLess(gaps[1], max(gaps[0], 1e-6) + 1e-6, root)
            self.assertLess(gaps[1], 1e-3 * max(1., abs(dR)), root)

    def test_grad_check_bookkeeping(self):
        fb = self.fb
        z = torch.zeros_like(fb.x0)
        r = GR.path_scores(fb, z, {'ra': GR.chain_spec(1., GR.FACTORS), 'real': GR.real_spec()}, 1, 'midpoint', 'concept',
                           grad_checks=(('ra', 'real'),))
        self.assertLess(r['info']['grad_checks']['ra|real']['max'], 1e-4)

    # ---------------------------------------------------------------- surrogate / finite differences (float64)
    def test_surrogate_gradient_and_finite_difference(self):
        for fb, root in zip(self.double(), ('concept', 'margin')):
            X = fb.x0[None]
            G = IFP.PointGates(fb, X)
            torch.manual_seed(9)
            v = torch.zeros_like(X); v[:, 1:-1] = torch.randn_like(X[:, 1:-1])
            for g in (0., 1.):
                for s in (('qk',), ('ln',), ('gelu',), GR.FACTORS):
                    a = _grad(lambda Z: GR.chain_root(fb, G, Z, g, root, s), X)
                    sur = lambda Z: GR.chain_root(fb, G, Z, g, root, s, value='live')
                    b = _grad(sur, X)
                    self.assertLess(_rel(a, b), 1e-9, (root, g, s))
                    ad = float((b * v).sum())
                    with torch.no_grad():
                        best = min(abs((float(sur(X + e * v).sum()) - float(sur(X - e * v).sum())) / (2 * e) - ad) / max(abs(ad), 1e-12)
                                   for e in (1e-3, 1e-4, 1e-5))
                    self.assertLess(best, 1e-5, (root, g, s))

    # ---------------------------------------------------------------- perturbations
    def test_small_alpha_converges_to_real_scores(self):
        fb, _ = self.double()
        z = torch.zeros_like(fb.x0)
        for root in ('concept', 'margin'):
            sc = GR.path_scores(fb, z, {'ov': GR.real_spec(True), 'tot': GR.real_spec()}, 1, 'midpoint', root)['scores']
            qk = sc['tot'] - sc['ov']
            al = [1e-2, 1e-3, 1e-4]
            E = GR.perturbation_effects(fb, al)['effects'][root]
            errs = {k: [] for k in ('live', 'pin', 'qk_pin', 'qk_pat')}
            c = slice(1, -1)              # content tokens only: [CLS] / [SEP] are never perturbed (E = 0 there)
            for i, a in enumerate(al):
                errs['live'].append(_rel(E['live'][i][c] / a, sc['tot'][c]))
                errs['pin'].append(_rel(E['pin'][i][c] / a, sc['ov'][c]))
                errs['qk_pin'].append(_rel((E['live'][i][c] - E['pin'][i][c]) / a, qk[c]))
                errs['qk_pat'].append(_rel(E['pat'][i][c] / a, qk[c]))
            for k, e in errs.items():
                self.assertLess(e[-1], e[0] + 1e-12, (root, k, e))
                self.assertLess(e[-1], 1e-2, (root, k, e))

    def test_perturbation_bookkeeping_and_deletion(self):
        import json
        from scripts.run_qk_diagnostic import tolist

        fb = self.fb
        r = GR.perturbation_effects(fb, [0., 1.], chunk=2)
        saved = json.loads(json.dumps({root: tolist(effects) for root, effects in r['effects'].items()}))
        for root in ('concept', 'margin'):
            E = r['effects'][root]
            for k, effects in E.items():
                self.assertTrue(torch.equal(torch.tensor(saved[root][k], dtype=effects.dtype), effects), (root, k))
            # alpha = 0: no perturbation; batched vs single forward (and clean patterns from FrozenBert) round differently
            scale = max(1., abs(r['root_values'][root]))
            for k in ('live', 'pin', 'pat'):
                self.assertLess(float(E[k][0].abs().max()), 1e-5 * scale, (root, k))
            self.assertEqual(float(E['live'][1, 0]), 0.); self.assertEqual(float(E['live'][1, -1]), 0.)
        d = GR.deletion_effects(fb, chunk=2)
        saved_deletion = json.loads(json.dumps(tolist(d)))
        for root, effects in d.items():
            self.assertTrue(torch.equal(torch.tensor(saved_deletion[root], dtype=effects.dtype), effects), root)
        self.assertEqual(tuple(d['margin'].shape), (fb.T,))
        self.assertGreater(float(d['margin'].abs().max()), 0.)

    def test_agreement_guards(self):
        import numpy as np
        p = np.array([0., 1., 2., 3., 0.]); e = np.array([0., 1., 2.5, 2., 0.])
        r = GR.agreement(p, e, floor=0.)
        self.assertIsNotNone(r['nae']); self.assertIsNotNone(r['spearman'])
        r = GR.agreement(p, e, floor=1e6)
        self.assertIsNone(r['nae']); self.assertIsNone(r['mag']); self.assertIsNone(r['sign'])


if __name__ == '__main__':
    unittest.main()
