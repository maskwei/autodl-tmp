"""Deletion split (sfc_alti/deletion_split.py, scripts/run_deletion_split.py): software tests on the fixture BERT with
random TopK SAEs (CPU) and on synthetic cached records.  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_deletion_split -v
"""
import copy
import unittest
import numpy as np
import torch
from sfc_alti import deletion_split as DS
from sfc_alti import gate_restoration as GR
from scripts import run_deletion_split as RS
from . import test_qk_path as _tq

_build = _tq._build


class TestDeletionSplit(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _build(model, saes, cls.batch)[0]
        return cls._d

    def test_live_run_is_the_real_model(self):
        fb = self.fb
        with torch.no_grad():
            a = DS.run(fb, fb.x0[None], [DS.LIVE] * fb.L)
        b = GR.real_values(fb, fb.x0[None])
        for r in ('concept', 'margin'):
            self.assertTrue(torch.equal(a[r], b[r]), r)

    def test_pinned_clean_patterns_reproduce_the_model(self):
        fb = self.fb
        with torch.no_grad():
            a = DS.run(fb, fb.x0[None], [p[None] for p in fb.P])
            b = DS.run(fb, fb.x0[None], [DS.LIVE] * fb.L)
        for r in ('concept', 'margin'):
            self.assertLess(float((a[r] - b[r]).abs().max()), 1e-5, r)

    def test_cut_and_renorm_patterns(self):
        P = torch.softmax(torch.randn(3, 2, 5, 5), -1)
        keys = torch.tensor([1, 2, 3])
        C, Rn = DS.cut_pattern(P, keys), DS.renorm_pattern(P, keys)
        for i, t in enumerate(keys.tolist()):
            self.assertTrue(torch.equal(C[i, :, :, t], torch.zeros(2, 5)))
            self.assertTrue(torch.equal(Rn[i, :, :, t], torch.zeros(2, 5)))
            other = [j for j in range(5) if j != t]
            self.assertTrue(torch.equal(C[i][..., other], P[i][..., other]))
        self.assertLess(float((Rn.sum(-1) - 1).abs().max()), 1e-6)

    def test_masked_softmax_is_renormalised_softmax_at_layer_0(self):
        fb = self.fb
        T = fb.T
        keys = torch.arange(1, T - 1)
        X = fb.x0[None].expand(len(keys), -1, -1)
        with torch.no_grad():
            Pm = DS.masked_probs(fb.model.bert.encoder.layer[0], X, keys)
        Rn = DS.renorm_pattern(fb.P[0][None].expand(len(keys), -1, -1, -1), keys)
        self.assertLess(float((Pm - Rn).abs().max()), 1e-6)
        self.assertTrue(torch.equal(Pm[torch.arange(len(keys)), :, :, keys], torch.zeros(len(keys), fb.H, T)))

    def test_masked_position_is_unread(self):
        for t in range(1, self.fb.T - 1):
            self.assertLessEqual(DS.unread_check(self.fb, t, seed=t), 1e-6, t)

    def test_split_identities(self):
        fb = self.double()
        res = DS.deletion_split(fb, chunk=3)
        self.assertTrue(res['checks']['finite'])
        self.assertLess(res['checks']['layer0_pattern'], 1e-12)
        self.assertLess(res['checks']['layer0_score'], 1e-10)
        dele = GR.deletion_effects(fb)
        for r in ('concept', 'margin'):
            e, p = res['effects'][r], res['parts'][r]
            self.assertTrue(torch.allclose(sum(p.values()), dele[r], atol=1e-12, rtol=0), r)
            self.assertTrue(torch.allclose(p['score'], res['layer'][r].sum(0) + res['interaction'][r], atol=1e-12, rtol=0), r)
            for k in DS.EFFECTS:
                self.assertEqual(float(e[k][0]), 0.)
                self.assertEqual(float(e[k][-1]), 0.)
        # the chunk size must not change any number
        res1 = DS.deletion_split(fb, chunk=1)
        for r in ('concept', 'margin'):
            for k in DS.EFFECTS:
                self.assertTrue(torch.allclose(res['effects'][r][k], res1['effects'][r][k], atol=1e-10, rtol=0), (r, k))
            for k in DS.PREDS:
                self.assertTrue(torch.allclose(res['preds'][r][k], res1['preds'][r][k], atol=1e-10, rtol=0), (r, k))

    def test_pattern_gradient_finite_differences(self):
        fb = self.double()
        for t in range(1, fb.T - 1):
            for r, v in DS.readout_fd_check(fb, t).items():
                self.assertLess(v['rel_error'], 1e-5, (t, r, v))

    def test_cut_lin_is_first_order_in_the_pattern(self):
        """cut_lin = <G(clean), P - C>: equal to (R(P) - R(P - s (P - C))) / s as s -> 0."""
        fb = self.double()
        t = 1
        keys = torch.tensor([t])
        X = fb.x0[None]
        clean = [p[None] for p in fb.P]
        C = [DS.cut_pattern(p, keys) for p in clean]
        G = DS.pattern_grads(fb, X, clean)
        s = 1e-6
        with torch.no_grad():
            a = DS.run(fb, X, clean)
            b = DS.run(fb, X, [p - s * (p - c) for p, c in zip(clean, C)])
        for r in ('concept', 'margin'):
            lin = float(DS._dot(G[r], [p - c for p, c in zip(clean, C)])[0])
            fd = float(a[r][0] - b[r][0]) / s
            self.assertLess(abs(fd - lin) / max(1e-9, abs(lin)), 1e-4, r)


def _synthetic_record(seed):
    rng = np.random.default_rng(seed)
    T, L = 8, 2
    z = lambda v: [0.] + list(v) + [0.]
    cut = rng.normal(0, .1, T - 2)
    ren_part = rng.normal(0, 2., T - 2)
    score = rng.normal(0, .1, T - 2)
    pos = rng.normal(0, .01, T - 2)
    e = dict(cut=z(cut), ren=z(cut + ren_part), mask=z(cut + ren_part + score), **{'del': z(cut + ren_part + score + pos)})
    layer = [z(score * .6), z(score * .4)]
    roots = {}
    for r in RS.ROOTS:
        roots[r] = dict(effects=e, layer=layer, interaction=[0.] * T,
                        preds=dict(cut_lin=z(cut), ren_lin=z(ren_part), score_lin_clean=z(rng.normal(0, 1, T - 2)),
                                   score_lin_ren=z(score)),
                        methods={'M6': z(cut + ren_part)})
    return dict(T=T, roots=roots, root_values={r: 1. for r in RS.ROOTS})


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.S = RS.summarize([_synthetic_record(s) for s in range(12)])

    def test_shares_sum_to_one(self):
        for r in RS.ROOTS:
            total = sum(self.S[r]['shares'][k]['mean'] for k in DS.PARTS)
            self.assertAlmostEqual(total, 1., places=9)

    def test_layer_shares(self):
        for r in RS.ROOTS:
            ls = [b['mean'] for b in self.S[r]['layer_share']]
            self.assertAlmostEqual(ls[0], .6, places=9)
            self.assertAlmostEqual(ls[1], .4, places=9)
            self.assertAlmostEqual(self.S[r]['interaction_share']['mean'], 0., places=12)

    def test_oracles_and_methods(self):
        for r in RS.ROOTS:
            o = self.S[r]['oracle']
            self.assertAlmostEqual(o['ren_lin|renorm']['spearman']['mean'], 1.)
            self.assertAlmostEqual(o['score_lin_ren|score']['spearman']['mean'], 1.)
            self.assertAlmostEqual(o['cut_lin+ren_lin|ren']['nae']['mean'], 0.)
            self.assertAlmostEqual(self.S[r]['methods']['M6']['ren']['mean'], 1.)

    def test_decisions(self):
        d = RS.decide(self.S)
        self.assertEqual(d['route'], 'renorm')
        self.assertTrue(d['proxy'])
        self.assertTrue(d['oracle_renorm'])
        self.assertFalse(d['oracle_score'])
        self.assertTrue(any('renormalisation' in x for x in d['next']))
        self.assertTrue(any('descriptive' in x for x in d['next']))
        RS.split_markdown(dict(self.S, decisions=d))           # renders


if __name__ == '__main__':
    unittest.main()
