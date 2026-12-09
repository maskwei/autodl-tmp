"""QK-path token attribution (sfc_alti/qk_path_attribution.py): software tests on the fixture BERT with random TopK
SAEs (CPU).  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_qk_path -v
"""
import copy
import unittest
import torch
from sfc_alti.topk_sae import TopKSAE
from sfc_alti import attribution_graph as A
from sfc_alti import integrated_feature_path as IFP
from sfc_alti import qk_path_attribution as Q
from .helpers import fixture


def _build(model, saes, batch):
    fb0 = A.FrozenBert(model, saes, batch)
    L = fb0.L
    active = fb0.feats[L - 1][1][fb0.feats[L - 1][0] == 0].tolist()
    return A.FrozenBert(model, saes, batch, [(active[0], .7), (active[1], -.4)]), A.FrozenBert(model, saes, batch, None)


class TestQKPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config, model, tok, meta, row, batch, _ = fixture()
        torch.manual_seed(13)
        d = model.config.hidden_size
        saes = {l: TopKSAE(d, 96, 6).eval().requires_grad_(False) for l in range(model.config.num_hidden_layers)}
        for s in saes.values():
            with torch.no_grad():
                s.b_dec.normal_(0, .05); s.encoder.bias.normal_(0, .05)
        cls.tok, cls.model, cls.saes, cls.batch = tok, model, saes, batch
        cls.fb, cls.fb_m = _build(model, saes, batch)
        cls.cases = ((cls.fb, 'concept'), (cls.fb_m, 'margin'))

    # ---------------------------------------------------------------- forward value
    def test_chain_reproduces_frozen_root_and_live_value_is_frozen(self):
        for fb, root in self.cases:
            X = IFP.path_points(fb.x0, IFP.baseline_x0(fb, self.tok, 'zero'), [.3, 1.])
            G = IFP.PointGates(fb, X)
            for g in (0., 1.):
                ref = IFP.frozen_root(fb, G, X, g, root)
                self.assertTrue(torch.equal(Q.chain_root(fb, G, X, 0, g, root, None), ref), (root, g))
                self.assertTrue(torch.equal(Q.chain_root(fb, G, X, 0, g, root, 'all'), ref), (root, g))
                self.assertTrue(torch.equal(Q.chain_root(fb, G, X, 0, g, root, 'all', 'query'), ref), (root, g))

    def test_start_layer_reproduces_full_chain(self):
        for fb, root in self.cases:
            G = IFP.PointGates(fb, fb.x0[None])
            full = Q.chain_root(fb, G, fb.x0[None], 0, 1., root)
            for m in range(1, fb.L):
                part = Q.chain_root(fb, G, fb.h[m - 1][None], m, 1., root)
                self.assertLess(float((part - full).abs().max()), 1e-4, (root, m))

    # ---------------------------------------------------------------- reproduction of the existing methods
    def test_ov_reproduces_m6_m5_and_ifp(self):
        for fb, root in self.cases:
            zeros = torch.zeros_like(fb.x0)
            for g, ref in ((0., A.replacement_token_scores(fb)), (1., A.total_frozen_token_scores(fb))):
                r = Q.path_scores(fb, zeros, 1, g, 'midpoint', root)
                self.assertLess(float((r['scores']['ov'] - ref.double().cpu()).abs().max()), 1e-5, (root, g))
                self.assertEqual(r['info']['max_live_value_diff'], 0.)
            b = IFP.baseline_x0(fb, self.tok, 'zero')
            s, _ = IFP.ifp_scores(fb, b, 4, 0., 'midpoint', root, chunk=3)
            r = Q.path_scores(fb, b, 4, 0., 'midpoint', root, chunk=3)
            self.assertLess(float((r['scores']['ov'] - s.double()).abs().max()), 1e-6, root)
            self.assertEqual(float(r['scores']['total'][0]), 0.); self.assertEqual(float(r['scores']['total'][-1]), 0.)

    def test_qk_is_nonzero_and_decomposes(self):
        for fb, root in self.cases:
            r = Q.path_scores(fb, torch.zeros_like(fb.x0), 1, 0., 'midpoint', root, variants=Q.layer_variants(fb.L))
            sc = r['scores']
            self.assertGreater(float(sc['qk'].abs().max()), 1e-6, root)
            self.assertLess(float((sc['total'] - sc['ov'] - sc['qk']).abs().max()), 1e-9)
            # single-layer marginals + interaction = qk (the interaction is reported, not assumed 0)
            inter = sc['qk'] - sum(sc[f'qk_layer{l}'] for l in range(fb.L))
            self.assertTrue(torch.isfinite(inter).all())

    def test_single_layer_sides_and_heads_are_additive(self):
        for fb, root in self.cases:
            l = fb.L - 1
            var = {'both': dict(live=[l]), 'q': dict(live=[l], side='query'), 'k': dict(live=[l], side='key')}
            var.update(Q.head_variants(fb.L, fb.H, fb.x0.device, layers=[l]))
            sc = Q.path_scores(fb, torch.zeros_like(fb.x0), 1, 0., 'midpoint', root, variants=var)['scores']
            scale = max(1e-6, float(sc['total'].abs().max()))          # float32 differences: error scales with the scores
            self.assertLess(float((sc['qk_q'] + sc['qk_k'] - sc['qk_both']).abs().max()) / scale, 1e-4, root)
            heads = sum(sc[f'qk_L{l}H{k}'] for k in range(fb.H))
            self.assertLess(float((heads - sc['qk_both']).abs().max()) / scale, 1e-4, root)

    # ---------------------------------------------------------------- independent routes
    def test_pattern_gradient_route(self):
        for fb, root in self.cases:
            GP = A.pattern_gradients(fb)
            sc = Q.path_scores(fb, torch.zeros_like(fb.x0), 1, 1., 'midpoint', root, variants=Q.layer_variants(fb.L))['scores']
            for l in range(fb.L):
                ref = Q.qk_layer_via_pattern_gradient(fb, l, root, GP)
                scale = max(1e-6, float(sc['ov'].abs().max()), float(ref.abs().max()))
                self.assertLess(float((sc[f'qk_layer{l}'] - ref).abs().max()) / scale, 1e-4, (root, l))

    def test_trick_gradient_equals_live_softmax_and_finite_difference(self):
        model = copy.deepcopy(self.model).double()
        saes = {l: copy.deepcopy(s).double() for l, s in self.saes.items()}
        fb, fb_m = _build(model, saes, self.batch)
        for fb, root in ((fb, 'concept'), (fb_m, 'margin')):
            G = IFP.PointGates(fb, fb.x0[None])
            X = fb.x0[None]
            torch.manual_seed(5)
            v = torch.zeros_like(X); v[:, 1:-1] = torch.randn_like(X[:, 1:-1])
            for g in (0., 1.):
                grads = {}
                for val in ('frozen', 'live'):
                    Xg = X.clone().requires_grad_(True)
                    grads[val] = torch.autograd.grad(Q.chain_root(fb, G, Xg, 0, g, root, 'all', value=val).sum(), Xg)[0]
                self.assertLess(float((grads['frozen'] - grads['live']).abs().max()), 1e-9, (root, g))
                ad = float((grads['live'] * v).sum())
                f = lambda Z: float(Q.chain_root(fb, G, Z, 0, g, root, 'all', value='live').sum())
                best = min(abs((f(X + e * v) - f(X - e * v)) / (2 * e) - ad) / max(abs(ad), 1e-12) for e in (1e-3, 1e-4, 1e-5))
                self.assertLess(best, 1e-4, (root, g))

    # ---------------------------------------------------------------- feature level
    def test_feature_scores_conserve(self):
        for fb, root in self.cases:
            toks = self.tok.convert_ids_to_tokens(self.batch['input_ids'][0].tolist())
            for m in range(1, fb.L):
                r = Q.qk_feature_scores(fb, m, root, 0., tokens=toks)
                self.assertLess(r['conservation_abs_error'], 1e-4 * max(1., abs(r['total'])), (root, m))
                self.assertLessEqual(len(r['top']), 10)

    # ---------------------------------------------------------------- real model
    def test_real_forward_and_removal(self):
        fb = self.fb
        live = Q.real_forward(fb, fb.x0[None])
        self.assertAlmostEqual(float(live['concept'][0]), float(IFP.live_root(fb, fb.x0[None], 'concept')), places=5)
        self.assertAlmostEqual(float(live['margin'][0]), float(IFP.live_root(fb, fb.x0[None], 'margin')), places=5)
        pin = Q.real_forward(fb, fb.x0[None], None)
        self.assertAlmostEqual(float(pin['margin'][0]), float(live['margin'][0]), places=5)
        r = Q.real_removal_effects(fb, chunk=3)
        for root in ('concept', 'margin'):
            e = r['effects'][root]
            self.assertEqual(float(e['live'][0]), 0.); self.assertEqual(float(e['live'][-1]), 0.)
            self.assertLess(float((e['qk'] - (e['live'] - e['pinned'])).abs().max()), 1e-12)
            self.assertEqual(tuple(e['layer'].shape), (fb.L, fb.T))
            self.assertLess(r['pin_consistency'][root], 1e-4)
        self.assertEqual(tuple(r['tv'].shape), (fb.T, fb.L, fb.H))
        self.assertGreater(float(r['tv'].max()), 0.)


if __name__ == '__main__':
    unittest.main()
