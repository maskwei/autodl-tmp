"""Concept-rooted attribution graphs: software tests on the 2-layer fixture BERT with random
TopK SAEs (CPU).  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_attribution_graph -v
"""
import unittest
import torch
from sfc_alti.topk_sae import TopKSAE
from sfc_alti import attribution_graph as A
from .helpers import fixture


def replacement_root(fb, delta=None):
    """Graph-linear replacement chain (features linear in their pre-activation, errors fixed);
    delta = (layer, index, value) adds `value` to one active feature's coefficient."""
    with torch.no_grad():
        h = fb.attn_block(0, fb.x0)
        for l in range(fb.L):
            if l > 0:
                h = fb.next_h(l - 1, h)
            pos, feat, _ = fb.feats[l]
            a = fb.preact(l, h)[pos, feat].clone()
            if delta is not None and delta[0] == l:
                a[delta[1]] += delta[2]
            if l == fb.L - 1 and fb.concepts is not None:
                w = dict(fb.concepts)
                return float(sum(w.get(int(f), 0.) * float(v) for p, f, v in zip(pos.tolist(), feat.tolist(), a) if int(p) == 0))
            Z = torch.zeros(fb.T, fb.z[l].shape[1]); Z[pos, feat] = a
            h = Z @ fb.parts[l]['D'].T + fb.parts[l]['c'] + fb.e[l]
        return float(fb.margin_from_h(h))


class TestAttributionGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config, model, tok, meta, row, batch, _ = fixture()
        torch.manual_seed(13)
        d = model.config.hidden_size
        cls.model, cls.batch, cls.tok = model, batch, tok
        cls.saes = {l: TopKSAE(d, 96, 6).eval().requires_grad_(False) for l in range(model.config.num_hidden_layers)}
        for s in cls.saes.values():
            with torch.no_grad():
                s.b_dec.normal_(0, .05); s.encoder.bias.normal_(0, .05)
        fb = A.FrozenBert(model, cls.saes, batch)
        L = fb.L
        active = fb.feats[L - 1][1][fb.feats[L - 1][0] == 0].tolist()
        inactive = [f for f in range(96) if f not in active][:2]
        cls.concepts = [(active[0], .7), (active[1], -.4), (inactive[0], .5)]
        cls.fb_m = fb
        cls.fb_c = A.FrozenBert(model, cls.saes, batch, cls.concepts)
        cls.g_m = A.build_graph(cls.fb_m, batch=7)
        cls.g_c = A.build_graph(cls.fb_c, batch=7)

    def test_frozen_model_is_exact(self):
        for fb in (self.fb_m, self.fb_c):
            self.assertLess(fb.exactness()['max'], 1e-4)
        self.assertEqual(len(self.fb_c.concepts), 2)            # inactive concept dropped from the root

    def test_span_layers(self):
        """Concept root: the read-out layer L-1 is never in a cross-layer span; margin root: s..L-1."""
        L = self.fb_c.L
        self.assertEqual(A.span_layers(self.fb_c, 0), list(range(L - 1)))
        self.assertEqual(A.span_layers(self.fb_m, 0), list(range(L)))
        self.assertEqual(A.span_layers(self.fb_m, L - 1), [L - 1])
        with self.assertRaises(ValueError):
            A.span_layers(self.fb_c, L - 1)
        with self.assertRaises(ValueError):
            A.span_layers(self.fb_m, L)

    def test_edges_complete(self):
        for g in (self.g_m, self.g_c):
            self.assertLess(max(g.residual), 1e-4)
            self.assertLess(g.out_residual, 1e-4)

    def test_edges_match_brute_force(self):
        fb, g = self.fb_m, self.g_m
        pos, feat, act = fb.feats[1]
        t = 3
        with torch.no_grad():
            base = fb.preact(1, fb.next_h(0, fb.h[0]))[pos[t], feat[t]]
            for s in (0, 5, len(fb.feats[0][0]) - 1):
                p, f, a = fb.feats[0][0][s], fb.feats[0][1][s], fb.feats[0][2][s]
                h = fb.h[0].clone(); h[p] -= a * fb.parts[0]['D'][:, f]
                new = fb.preact(1, fb.next_h(0, h))[pos[t], feat[t]]
                self.assertAlmostEqual(float(base - new), float(g.W[1][t, s]), places=4)
            m = len(fb.feats[0][0])
            h = fb.h[0].clone(); h[2] -= fb.e[0][2]
            new = fb.preact(1, fb.next_h(0, h))[pos[t], feat[t]]
            self.assertAlmostEqual(float(base - new), float(g.W[1][t, m + 2]), places=4)
            p0, f0 = fb.feats[0][0][t], fb.feats[0][1][t]
            base0 = fb.preact(0, fb.attn_block(0, fb.x0))[p0, f0]
            x = fb.x0.clone(); x[1] = 0
            self.assertAlmostEqual(float(base0 - fb.preact(0, fb.attn_block(0, x))[p0, f0]), float(g.W[0][t, 1]), places=4)

    def test_routes_sum_to_edges(self):
        for fb, g in ((self.fb_m, self.g_m), (self.fb_c, self.g_c)):
            keep, kept = A.prune(g, A.influence(g), .9, .9)
            routes = A.route_decomposition(fb, g, kept, batch=5)
            self.assertEqual(len(routes), len(kept))
            for i, (_, l, t, s, w) in enumerate(kept):
                self.assertAlmostEqual(sum(routes[i].values()), w, places=4)
            A.route_summary(kept, routes)

    def test_influence_conservation_and_pruning(self):
        for g in (self.g_m, self.g_c):
            infl = A.influence(g)
            tot = float(infl['embedding'].sum()) + sum(float(e.sum()) for e in infl['error'])
            self.assertAlmostEqual(tot, 1., places=5)
            flat = torch.cat(infl['feature'])
            for nt in (.5, .8):
                keep, kept = A.prune(g, infl, nt, .98)
                kmask = torch.cat(keep)
                self.assertGreaterEqual(float(flat[kmask].sum()) + 1e-9, nt * float(flat.sum()))
                smallest = float(flat[kmask].min())
                self.assertLess(float(flat[kmask].sum()) - smallest, nt * float(flat.sum()))       # minimal
                ik = A.influence(g, keep)
                st = A.structural_scores(g, ik, keep)
                self.assertAlmostEqual(st['token_mass'] + st['error_mass'] + st['pruned_feature_mass'], 1., places=5)
                self.assertTrue(0 <= st['replacement_share'] <= 1)

    def test_graph_effects_equal_linear_replacement(self):
        for fb, g in ((self.fb_m, self.g_m), (self.fb_c, self.g_c)):
            eff = A.graph_effects(g, fb)
            base = replacement_root(fb)
            self.assertAlmostEqual(base, float(fb.root), places=4)
            for l in range(fb.L):
                for i in (0, 4, len(fb.feats[l][0]) - 1):
                    new = replacement_root(fb, (l, i, -float(fb.feats[l][2][i])))
                    self.assertAlmostEqual(new - base, float(eff['feature'][l][i]), places=4)
            self.assertLess(float((A.replacement_token_scores(fb) + eff['embedding']).abs().max()), 1e-4)
            keep, _ = A.prune(g, A.influence(g), .7)
            ek = A.graph_effects(g, fb, keep)
            self.assertLess(float((A.replacement_token_scores(fb, keep) + ek['embedding']).abs().max()), 1e-4)
            tot = A.total_frozen_token_scores(fb)
            self.assertEqual(tot.shape, (fb.T,))

    def test_interventions_run(self):
        for fb in (self.fb_m, self.fb_c):
            l, i = 0, 2
            p, f = int(fb.feats[l][0][i]), int(fb.feats[l][1][i])
            for v in (A.local_ablation(fb, l, p, f), A.real_ablation(fb, l, p, f)):
                self.assertTrue(abs(v) < 1e6)
            # a concept itself: the local replacement removes exactly its weighted activation
            if fb.concepts:
                c, w = fb.concepts[0]
                self.assertAlmostEqual(A.local_ablation(fb, fb.L - 1, 0, c), -w * float(fb.z[-1][0, c]), places=4)

    def test_masked_root(self):
        fb = self.fb_c
        layers = list(range(fb.L))
        torch.manual_seed(0)
        refs = {l: (torch.rand_like(fb.z[l]), torch.randn_like(fb.e[l])) for l in layers}
        allf = {l: torch.ones_like(fb.z[l], dtype=torch.bool) for l in layers}
        alle = {l: torch.ones(fb.T, dtype=torch.bool) for l in layers}
        v = A.masked_root(fb, layers, allf, alle, refs, True)
        self.assertAlmostEqual(v['margin'], fb.margin, places=4)
        self.assertAlmostEqual(v['concept'], float(fb.root), places=4)
        clean = {l: (fb.z[l], fb.e[l]) for l in layers}
        nof = {l: ~allf[l] for l in layers}; noe = {l: ~alle[l] for l in layers}
        self.assertAlmostEqual(A.masked_root(fb, [0], nof, noe, clean, True)['margin'], fb.margin, places=4)
        cond = A.circuit_conditions(fb, layers, {1: [(0, fb.concepts[0][0])], 0: [3]}, refs, 'default')
        self.assertEqual(set(cond), {'full', 'empty', 'circuit', 'complement'})
        sc = A.sfc_scores([cond, cond], 'concept')
        self.assertEqual(sc['n'], 2)
        m = A.feature_mask(fb, [0], {0: [3, (1, 5)]})[0]
        self.assertTrue(bool(m[:, 3].all()) and bool(m[1, 5]) and int(m.sum()) == fb.T + 1)
        M = fb.T + 2
        refs2 = A.references_for(fb, {'layers': {l: {'z': torch.rand(M + 1, 96), 'error': torch.randn(M + 1, fb.d)} for l in layers}},
                                 self.tok, M, layers)
        self.assertEqual(refs2[0][0].shape, fb.z[0].shape)

    def test_qk_and_inactive(self):
        fb = self.fb_c
        hp = A.head_pattern_importance(fb)
        self.assertEqual(tuple(hp.shape), (fb.L, fb.H))
        real = A.real_head_pattern_importance(fb, [(0, 1), (1, 0)])
        self.assertEqual(len(real), 2)
        for m in (0, 1):
            q = A.qk_feature_attribution(fb, m, 1, 5)
            self.assertLessEqual(len(q['top']), 5)
        ina = A.inactive_explanations(fb, [c for c, _ in fb.all_concepts])
        self.assertEqual(len(ina), 1)
        self.assertLess(ina[0]['residual'], 1e-4)
        self.assertGreaterEqual(ina[0]['gap_to_fire'], 0.)

    def test_export(self):
        fb, g = self.fb_c, self.g_c
        infl = A.influence(g)
        keep, kept = A.prune(g, infl, .8)
        toks = self.tok.convert_ids_to_tokens(self.batch['input_ids'][0].tolist())
        nodes = A.node_table(g, fb, infl, keep, toks, A.graph_effects(g, fb, keep))
        edges = A.edge_table(g, fb, kept)
        ids = {n['id'] for n in nodes}
        self.assertTrue(all(e['target'] in ids and e['source'] in ids for e in edges))


if __name__ == '__main__':
    unittest.main()
