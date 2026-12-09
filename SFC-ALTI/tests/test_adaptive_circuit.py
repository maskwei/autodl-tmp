"""Challenge 1 (module-aware adaptive circuits): software tests on the 2-layer fixture BERT with
random TopK SAEs (CPU).  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_adaptive_circuit -v

Checks: module node values reproduce the frozen forward; the exhaustive trace equals v0's
graph-linear effects (structural consistency); module node scores equal brute-force zero-ablation
in the graph-linear chain; exact mass accounting; every edge type equals a brute-force direct
recomputation; intrinsic biases computed two ways agree; flow is conserved; the first step of a
feature-only trace equals the one-shot attribution; prefix sets are nested; live-all chain = real
model (with and without node edits); real-model hooks = chain edits; first-order QK term = finite
difference; module masks of masked_root; F/C conditions, baselines, recall, gap and coverage run;
concept-root spans exclude the read-out layer L-1.
v1_diag: chain_partial without the new arguments is bit-identical to the previous implementation;
first-order LN = finite difference of the real LN; every new predictor is 0 without edits; real
sigma + real patterns + live gates = real model; replay of saved circuits / picks / groups; joint
mode reduces to feature-only / modules-only, every node kept = clean, hook order, closure.
"""
import math
import random
import unittest
import torch
import torch.nn.functional as Fn
from sfc_alti.topk_sae import TopKSAE
from sfc_alti import attribution_graph as A
from sfc_alti import adaptive_circuit as C
from .helpers import fixture

TOL = 2e-4


def glin_root(fb, edits=None):
    """Graph-linear chain (active features linear in their pre-activation, errors fixed, frozen
    attention / LN / gates) with module edits: ('head', m): [(k, q)] output zeroed, ('mlp', l): [p]."""
    edits = edits or {}
    with torch.no_grad():
        x = fb.x0
        h = None
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            ctx = fb.P[l] @ fb._split(a, a.value(x))
            for k, q in edits.get(('head', l), ()):
                ctx = ctx.clone(); ctx[k, q] = 0.
            h_in = fb._ln(x + layer.attention.output.dense(ctx.permute(1, 0, 2).reshape(fb.T, -1)), fb.s1[l],
                          layer.attention.output.LayerNorm)
            pos, feat, _ = fb.feats[l]
            act = fb.preact(l, h_in)[pos, feat]
            if l == fb.L - 1 and fb.concepts is not None:
                w = dict(fb.concepts)
                return float(sum(w.get(int(f), 0.) * float(v) for p, f, v in zip(pos.tolist(), feat.tolist(), act) if int(p) == 0))
            Z = torch.zeros(fb.T, fb.z[l].shape[1]); Z[pos, feat] = act
            h = Z @ fb.parts[l]['D'].T + fb.parts[l]['c'] + fb.e[l]
            if l == fb.L - 1:
                break
            mlp = layer.output.dense(layer.intermediate.dense(h) * fb.gate[l])
            for p in edits.get(('mlp', l), ()):
                mlp = mlp.clone(); mlp[p] = 0.
            x = fb._ln(h + mlp, fb.s2[l], layer.output.LayerNorm)
        return float(fb.margin_from_h(h))


def chain_partial_v1(fb, live=(), edits=None, splice=False, P_override=None):
    """Verbatim copy of attribution_graph.chain_partial BEFORE the LN diagnostics were added
    (regression reference: the default path must stay bit-identical)."""
    live = set(live)
    edits = edits or {}
    model, L, T = fb.model, fb.L, fb.T
    with torch.no_grad():
        x = fb.x0
        h_last = z_last = None
        for l in range(L):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            if 'attn' in live:
                P = fb._probs(layer, x)
            elif P_override is not None and l in P_override:
                P = P_override[l]
            else:
                P = fb.P[l]
            ctx = P @ fb._split(a, a.value(x))
            heads = edits.get(('head', l), ())
            if heads:
                ctx = ctx.clone()
                for k, q in heads:
                    ctx[int(k), int(q)] = 0.
            r1 = x + layer.attention.output.dense(ctx.permute(1, 0, 2).reshape(T, -1))
            ln1 = layer.attention.output.LayerNorm
            h = ln1(r1) if 'ln' in live else fb._ln(r1, fb.s1[l], ln1)
            feats = edits.get(('feature', l), ())
            z = None
            if splice:
                z = fb.saes[l].encode(h)
                if feats:
                    z = z.clone()
                    for p, f in feats:
                        z[int(p), int(f)] = 0.
                h = fb.saes[l].decode(z) + fb.e[l]
            elif feats:
                zz = fb.saes[l].encode(h)
                D = fb.parts[l]['D']
                h = h.clone()
                for p, f in feats:
                    h[int(p)] = h[int(p)] - zz[int(p), int(f)] * D[:, int(f)]
            if l == L - 1:
                h_last = h
                z_last = z if z is not None else fb.saes[l].encode(h)
            u = layer.intermediate.dense(h)
            gate = 0.5 * (1 + torch.erf(u / math.sqrt(2))) if 'gates' in live else fb.gate[l]
            mlp = layer.output.dense(u * gate)
            rows = edits.get(('mlp', l), ())
            if rows:
                mlp = mlp.clone()
                for p in rows:
                    mlp[int(p)] = 0.
            ln2 = layer.output.LayerNorm
            x = ln2(h + mlp) if 'ln' in live else fb._ln(h + mlp, fb.s2[l], ln2)
        v = model.bert.pooler.dense(x[0])
        logits = model.classifier(torch.tanh(v) if 'gates' in live else v * fb.tgate)
        out = {'margin': float(logits[fb.target] - logits[1 - fb.target])}
        if fb.concepts is not None:
            pre = fb.preact(L - 1, h_last)[0]
            out['concept_pre'] = sum(w * float(pre[c]) for c, w in fb.concepts)
            out['concept'] = sum(w * float(z_last[0, c]) for c, w in fb.concepts)
    return out


class TestAdaptiveCircuit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config, model, tok, meta, row, batch, _ = fixture()
        torch.manual_seed(13)
        d = model.config.hidden_size
        cls.config, cls.model, cls.batch, cls.tok = config, model, batch, tok
        cls.saes = {l: TopKSAE(d, 96, 6).eval().requires_grad_(False) for l in range(model.config.num_hidden_layers)}
        for s in cls.saes.values():
            with torch.no_grad():
                s.b_dec.normal_(0, .05); s.encoder.bias.normal_(0, .05)
        fb = A.FrozenBert(model, cls.saes, batch)
        L = fb.L
        active = fb.feats[L - 1][1][fb.feats[L - 1][0] == 0].tolist()
        cls.concepts = [(active[0], .7), (active[1], -.4)]
        cls.fb_m = fb
        cls.fb_c = A.FrozenBert(model, cls.saes, batch, cls.concepts)
        cls.gold = {k: C.trace(f, C.Config.gold()) for k, f in (('m', cls.fb_m), ('c', cls.fb_c))}
        cls.cfg = C.Config(name='t', tau_feat=.6, tau_head=.5, tau_mlp=.6)
        cls.ad = {k: C.trace(f, cls.cfg) for k, f in (('m', cls.fb_m), ('c', cls.fb_c))}

    def fbs(self):
        return (('m', self.fb_m), ('c', self.fb_c))

    def test_module_outputs_reproduce_forward(self):
        for _, fb in self.fbs():
            mods = A.module_outputs(fb)
            for m in range(fb.L):
                layer = fb.model.bert.encoder.layer[m]
                attn = fb._attn_out(layer, mods['X'][m], fb.P[m])
                self.assertLess(float((mods['O'][m].sum(0) + layer.attention.output.dense.bias - attn).abs().max()), 1e-5)
                h = fb.attn_block(m, mods['X'][m])
                self.assertLess(float((h - fb.h[m]).abs().max()), 1e-4)

    def test_exhaustive_equals_v0(self):
        """Structural consistency: same node space, frozen rules, no pruning, no QK."""
        for k, fb in self.fbs():
            g = A.build_graph(fb, batch=7)
            eff = A.graph_effects(g, fb)
            gold = self.gold[k]
            for l in range(fb.L):
                self.assertLess(float((gold['feat'][l]['score'] + eff['feature'][l]).abs().max()), TOL, f'layer {l}')
            self.assertLess(float((gold['token'] + eff['embedding']).abs().max()), TOL)
            self.assertLess(float((gold['token'] - A.replacement_token_scores(fb)).abs().max()), TOL)

    def test_module_scores_equal_bruteforce_graph_linear_ablation(self):
        for k, fb in self.fbs():
            gold = self.gold[k]
            base = glin_root(fb)
            self.assertAlmostEqual(base, float(fb.root), places=4)
            for m in range(fb.L):
                for h, q in ((0, 0), (1, fb.T - 1), (fb.H - 1, 2)):
                    new = glin_root(fb, {('head', m): [(h, q)]})
                    self.assertAlmostEqual(new - base, -float(gold['head'][m]['score'][h, q]), places=4)
            for p in (0, 1, fb.T - 1):
                new = glin_root(fb, {('mlp', 0): [p]})
                self.assertAlmostEqual(new - base, -float(gold['mlp'][0]['score'][p]), places=4)

    def test_accounting_exact(self):
        for k, fb in self.fbs():
            for tr in (self.gold[k], self.ad[k]):
                sm = C.summary(fb, tr)
                self.assertLess(sm['accounting_max_abs_residual'], TOL * max(1., abs(tr['root_value'])), sm['accounting'])

    def test_edge_checks(self):
        for k, fb in self.fbs():
            for tr in (self.gold[k], self.ad[k]):
                st = C.circuit_edges(fb, tr, emit=False, batch=5)['stats']
                self.assertLess(st['bias_gap_abs'], TOL)
                self.assertLess(st['outflow_gap_abs'], TOL)
                st2 = C.circuit_edges(fb, tr, emit=True, batch=5)['stats']
                self.assertEqual(st['edges'], st2['edges'])
                self.assertLess(abs(st['outflow_gap_abs'] - st2['outflow_gap_abs']), 1e-9)

    def test_edges_equal_bruteforce(self):
        fb, tr = self.fb_c, self.gold['c']
        out = C.circuit_edges(fb, tr, emit=True, batch=3)
        E = {(s, t): (lo, fl) for s, t, lo, fl in out['edges']}
        mods = A.module_outputs(fb)
        l, m = 0, 1
        lay0, lay1 = fb.model.bert.encoder.layer[0], fb.model.bert.encoder.layer[1]
        ln1, ln2 = lay1.attention.output.LayerNorm, lay0.output.LayerNorm
        pos1, feat1, _ = fb.feats[1]
        pos0, feat0, act0 = fb.feats[0]
        D0 = fb.parts[0]['D']

        def pre_from(h0=None, mlp=None, heads=None):
            h0 = fb.h[0] if h0 is None else h0
            mlp = mods['MLP'][0] if mlp is None else mlp
            heads = mods['O'][1] if heads is None else heads
            r = fb._ln(h0 + mlp, fb.s2[0], ln2)
            return fb.preact(1, fb._ln(r + heads.sum(0) + lay1.attention.output.dense.bias, fb.s1[1], ln1))

        Wo, Wv, bV = C._head_weights(fb, 1)

        def head_out(h0, k, q):
            r = fb._ln(h0 + mods['MLP'][0], fb.s2[0], ln2)
            return (fb.P[1][k][q] @ (r @ Wv[k].T + bV[k])) @ Wo[:, k, :].T

        with torch.no_grad():
            base = pre_from()
            t = int(tr['feat'][1]['idx'][0])                   # a seed (concept) target at CLS
            q, f = int(pos1[t]), int(feat1[t])
            tid = f'F1_{q}_{f}'
            G_t = float(tr['feat'][1]['G'][t])
            for s in (pos0 == q).nonzero().squeeze(1).tolist()[:3]:      # feature -> feature (direct)
                h0 = fb.h[0].clone(); h0[q] -= act0[s] * D0[:, feat0[s]]
                v = float(base[q, f] - pre_from(h0=h0)[q, f])
                lo, fl = E[(f'F0_{q}_{int(feat0[s])}', tid)]
                self.assertAlmostEqual(lo, v, places=4); self.assertAlmostEqual(fl, G_t * v, places=4)
            mlp = mods['MLP'][0].clone(); mlp[q] = 0.                     # MLP -> feature
            self.assertAlmostEqual(E[(f'M0_{q}', tid)][0], float(base[q, f] - pre_from(mlp=mlp)[q, f]), places=4)
            for k in range(fb.H):                                          # head -> feature
                hs = mods['O'][1].clone(); hs[k, q] = 0.
                self.assertAlmostEqual(E[(f'A1_{k}_{q}', tid)][0], float(base[q, f] - pre_from(heads=hs)[q, f]), places=4)
            h0 = fb.h[0].clone(); h0[q] -= fb.e[0][q]                     # error -> feature
            self.assertAlmostEqual(E[(f'R0_{q}', tid)][0], float(base[q, f] - pre_from(h0=h0)[q, f]), places=4)
            k, qq = 1, 0                                                   # feature -> head (skip path), along value / flow
            o = mods['O'][1][k, qq]
            vhat = o / o.norm()
            Gh = tr['head'][1]['G'][qq]
            s = int((pos0 == fb.T - 1).nonzero()[0])
            p = int(pos0[s])
            h0 = fb.h[0].clone(); h0[p] -= act0[s] * D0[:, feat0[s]]
            dO = o - head_out(h0, k, qq)
            lo, fl = E[(f'F0_{p}_{int(feat0[s])}', f'A1_{k}_{qq}')]
            self.assertAlmostEqual(lo, float(vhat @ dO), places=4); self.assertAlmostEqual(fl, float(Gh @ dO), places=4)
            pm = 2                                                         # feature -> MLP
            s = int((pos0 == pm).nonzero()[0])
            h0 = fb.h[0].clone(); h0[pm] -= act0[s] * D0[:, feat0[s]]
            new = lay0.output.dense(lay0.intermediate.dense(h0) * fb.gate[0])[pm]
            dM = mods['MLP'][0][pm] - new
            lo, fl = E[(f'F0_{pm}_{int(feat0[s])}', f'M0_{pm}')]
            self.assertAlmostEqual(lo, float(mods['MLP'][0][pm] / mods['MLP'][0][pm].norm() @ dM), places=4)
            self.assertAlmostEqual(fl, float(tr['mlp'][0]['G'][pm] @ dM), places=4)
        rows = out['targets']
        self.assertTrue(rows and all(abs(r.get('bias', r.get('bias_flow')) - r.get('intrinsic_bias', r.get('intrinsic_bias_flow'))) < TOL
                                     for r in rows))

    def test_first_step_equals_oneshot_without_module_nodes(self):
        """With modules not selectable, the first transition below the root uses the unrestricted
        gradient: the scores one layer below the seeds equal the exhaustive (one-shot) scores."""
        fb = self.fb_c
        tr = C.trace(fb, C.Config(name='f', tau_feat=.5, module_nodes=False))
        self.assertLess(float((tr['feat'][fb.L - 2]['score'] - self.gold['c']['feat'][fb.L - 2]['score']).abs().max()), 1e-6)
        ad = self.ad['c']                                       # with head pruning the scores below change
        pruned = self.gold['c']['head'][fb.L - 1]['score'][~ad['head'][fb.L - 1]['keep']].abs()
        if pruned.numel() and float(pruned.max()) > 1e-5:
            self.assertGreater(float((ad['feat'][fb.L - 2]['score'] - self.gold['c']['feat'][fb.L - 2]['score']).abs().max()), 1e-7)

    def test_budgets_and_prefix_nested(self):
        fb = self.fb_c
        big = C.trace(fb, C.Config(name='b', tau_feat=.95, tau_head=.95, tau_mlp=.95))
        a, b = C.prefix_sets(fb, big, .5), C.prefix_sets(fb, big, .8)
        full = C.sets_of(big)
        for l in a['feat']:
            self.assertTrue(set(a['feat'][l].tolist()) <= set(b['feat'][l].tolist()) <= set(full['feat'][l].tolist()))
        for m in a['head']:
            self.assertFalse(bool((a['head'][m] & ~b['head'][m]).any()) or bool((b['head'][m] & ~full['head'][m]).any()))
        capped = C.trace(fb, C.Config(name='c', tau_feat=1., k_feat_layer=3, k_feat_pos=1, k_head=2, k_mlp=1))
        for l, idx in C.sets_of(capped)['feat'].items():
            if l < fb.L - 1:
                self.assertLessEqual(len(idx), 3)
                self.assertEqual(len(set(fb.feats[l][0][idx].tolist())), len(idx))
        self.assertTrue(all(int(k.sum()) <= 2 for k in C.sets_of(capped)['head'].values()))
        self.assertLess(C.summary(fb, capped)['accounting_max_abs_residual'], TOL)

    def test_chain_partial_and_real_edits(self):
        for _, fb in self.fbs():
            real = A.real_edits(fb, {})
            for kw in ({}, {'splice': True}, {'live': A.LIVE_FACTORS}):
                v = A.chain_partial(fb, **kw)
                self.assertAlmostEqual(v['margin'], fb.margin, places=4)
                if fb.concepts is not None:
                    self.assertAlmostEqual(v['concept'], real['concept'], places=4)
                    self.assertAlmostEqual(v['concept_pre'], float(fb.root), places=4)
            p, f = int(fb.feats[0][0][2]), int(fb.feats[0][1][2])
            for edits in ({('feature', 0): [(p, f)]}, {('mlp', 0): [1, 2]}, {('head', 1): [(0, 0), (1, fb.T - 1)]}, {('head', 0): [(2, 1)]}):
                live = A.chain_partial(fb, live=A.LIVE_FACTORS, edits=edits)
                r = A.real_edits(fb, edits, attentions=True)
                self.assertAlmostEqual(live['margin'], r['margin'], places=4)
                if fb.concepts is not None:
                    self.assertAlmostEqual(live['concept'], r['concept'], places=4)
                self.assertEqual(len(r['P']), fb.L)
            self.assertAlmostEqual(A.real_edits(fb, {('feature', 0): [(p, f)]})[('concept' if fb.concepts else 'margin')] -
                                   real[('concept' if fb.concepts else 'margin')], A.real_ablation(fb, 0, p, f), places=4)
            self.assertAlmostEqual(A.chain_partial(fb, splice=True, edits={('feature', 0): [(p, f)]})[('concept' if fb.concepts else 'margin')]
                                   - (float(fb.root)), A.spliced_ablation(fb, 0, p, f), places=4)

    def test_qk_first_order_matches_finite_difference(self):
        fb = self.fb_c
        GP = A.pattern_gradients(fb)
        torch.manual_seed(5)
        eps = 1e-3
        for m in range(fb.L):
            dP = torch.randn_like(fb.P[m]); dP -= dP.mean(-1, keepdim=True)
            up = A.chain_partial(fb, P_override={m: fb.P[m] + eps * dP})
            dn = A.chain_partial(fb, P_override={m: fb.P[m] - eps * dP})
            for key, rk in (('concept', 'concept_pre'), ('margin', 'margin')):
                fd = (up[rk] - dn[rk]) / (2 * eps)
                self.assertAlmostEqual(fd, float((GP[key][m] * dP).sum()), delta=1e-2 * max(1., abs(fd)))

    def test_masked_root_module_masks_and_fc(self):
        fb = self.fb_c
        model = fb.model
        store = {}
        hs = [model.bert.encoder.layer[l].attention.self.register_forward_hook(
            lambda mod, i, o, l=l: store.__setitem__(('ctx', l), o[0][0].detach())) for l in range(fb.L)]
        hs += [model.bert.encoder.layer[l].output.dense.register_forward_hook(
            lambda mod, i, o, l=l: store.__setitem__(('mlp', l), o[0].detach())) for l in range(fb.L)]
        with torch.no_grad():
            model(**fb.batch)
        for h in hs:
            h.remove()
        clean = {'ctx': {l: store[('ctx', l)] for l in range(fb.L)}, 'mlp': {l: store[('mlp', l)] for l in range(fb.L)}}
        noth = {'head': {m: (torch.zeros(fb.H, fb.T, dtype=torch.bool), clean['ctx'][m]) for m in range(fb.L)},
                'mlp': {l: (torch.zeros(fb.T, dtype=torch.bool), clean['mlp'][l]) for l in range(fb.L)}}
        v = A.masked_root(fb, [], {}, {}, {}, True, noth)            # refs = clean values: nothing changes
        self.assertAlmostEqual(v['margin'], fb.margin, places=4)
        rnd = {'ctx': {l: torch.randn_like(clean['ctx'][l]) for l in range(fb.L)}, 'mlp': {l: torch.randn_like(clean['mlp'][l]) for l in range(fb.L)}}
        allk = {'head': {m: (torch.ones(fb.H, fb.T, dtype=torch.bool), rnd['ctx'][m]) for m in range(fb.L)},
                'mlp': {l: (torch.ones(fb.T, dtype=torch.bool), rnd['mlp'][l]) for l in range(fb.L)}}
        self.assertAlmostEqual(A.masked_root(fb, [], {}, {}, {}, True, allk)['concept'], float(fb.root), places=4)
        refs = {l: (torch.rand_like(fb.z[l]), torch.randn_like(fb.e[l])) for l in range(fb.L)}
        sets = C.sets_of(self.ad['c'])
        for mode in ('features', 'modules', 'joint'):
            for em in ('default', 'keep'):
                cond = C.fc_conditions(fb, 0, sets, refs, rnd, mode, em)
                self.assertEqual(set(cond), {'full', 'empty', 'circuit', 'complement'})
                again = C.fc_conditions(fb, 0, sets, refs, rnd, mode, em, empty=cond['empty'])
                self.assertAlmostEqual(again['circuit']['margin'], cond['circuit']['margin'], places=5)
        a = C.fc_conditions(fb, 0, sets, refs, rnd, 'features', 'default')
        b = A.circuit_conditions(fb, A.span_layers(fb, 0), {l: C.pairs(fb, l, i) for l, i in sets['feat'].items()}, refs, 'default')
        for c in ('empty', 'circuit', 'complement'):
            self.assertAlmostEqual(a[c]['margin'], b[c]['margin'], places=5)
            self.assertAlmostEqual(a[c]['concept'], b[c]['concept'], places=5)

    def test_span_excludes_readout_layer_for_concept_root(self):
        """Concept root: spans stop at L-2, so the L-1 concepts are recomputed by the real model in
        every condition (masking L-1 too would read mean concepts and make F/C trivial)."""
        fb_c, fb_m = self.fb_c, self.fb_m
        L = fb_c.L
        self.assertEqual(A.span_layers(fb_c, 0), list(range(L - 1)))
        self.assertEqual(A.span_layers(fb_m, 0), list(range(L)))
        with self.assertRaises(ValueError):
            A.span_layers(fb_c, L - 1)
        with self.assertRaises(ValueError):
            A.span_layers(fb_m, L)
        torch.manual_seed(3)
        refs = {l: (torch.rand_like(fb_c.z[l]), torch.randn_like(fb_c.e[l])) for l in range(L)}
        mrefs = {'ctx': {l: torch.randn(fb_c.T, fb_c.model.config.hidden_size) for l in range(L)},
                 'mlp': {l: torch.randn(fb_c.T, fb_c.model.config.hidden_size) for l in range(L)}}
        sets = C.sets_of(self.ad['c'])
        empty = C.fc_conditions(fb_c, 0, sets, refs, mrefs, 'features')['empty']['concept']
        layers = A.span_layers(fb_c, 0)
        nof = {l: torch.zeros_like(fb_c.z[l], dtype=torch.bool) for l in range(L)}
        noe = {l: torch.zeros(fb_c.T, dtype=torch.bool) for l in range(L)}
        self.assertAlmostEqual(empty, A.masked_root(fb_c, layers, nof, noe, refs, True)['concept'], places=5)
        with_readout = A.masked_root(fb_c, list(range(L)), nof, noe, refs, True)['concept']
        self.assertGreater(abs(empty - with_readout), 1e-4)
        heads_c, mlps_c = C.span_module_layers(fb_c, 0)
        self.assertNotIn(L - 1, heads_c)
        self.assertTrue(all(l < L - 2 for l in mlps_c))
        self.assertIn(L - 1, C.span_module_layers(fb_m, 0)[0])

    def test_baselines_recall_gap_coverage(self):
        fb, tr, gold = self.fb_c, self.ad['c'], self.gold['c']
        rng = random.Random(0)
        sets = C.sets_of(tr)
        g = A.build_graph(fb, batch=7)
        infl = A.influence(g)
        base = C.baseline_sets(fb, gold, sets, rng, infl)
        for name, s in base.items():
            self.assertEqual(C.set_sizes(s), C.set_sizes(sets), name)
        rec = C.node_recall(fb, tr, gold)
        self.assertTrue(all(v is None or 0 <= v <= 1 + 1e-9 for v in rec['family_weighted'].values()))
        self.assertTrue(all(abs(v - 1) < 1e-9 for v in C.node_recall(fb, gold, gold)['family_weighted'].values() if v is not None))
        st = C.circuit_edges(fb, gold, emit=False, recall_sets=[C.sets_of(gold), sets], batch=4)['stats']
        self.assertAlmostEqual(st['edge_flow_recall'][0], 1., places=6)
        self.assertTrue(0 <= st['edge_flow_recall'][1] <= 1 + 1e-9)
        keep, _ = A.prune(g, infl, .8)
        self.assertEqual(set(C.v0_overlap(fb, sets, keep, infl)), {str(l) for l in range(fb.L - 1)})
        GP = A.pattern_gradients(fb)
        b0 = C.gap_baseline(fb)
        self.assertAlmostEqual(b0['live_all']['margin'], b0['real']['margin'], places=4)
        for n in C.gap_picks(fb, tr, gold, rng, 2, 2, 2):
            r = C.gap_measure(fb, C.edits_of([n]), b0, GP)
            self.assertAlmostEqual(r['live_all']['margin'], r['real']['margin'], places=4)
            if n['kind'] == 'feature':
                self.assertAlmostEqual(r['spliced']['concept'], A.spliced_ablation(fb, n['layer'], n['position'], n['feature_id']), places=4)
        for grp in C.gap_groups(fb, tr, gold, rng, [1]):
            C.gap_measure(fb, C.edits_of(grp['nodes']), b0, GP)
        cov = C.token_coverage(fb, tr, gold)
        self.assertTrue(0 <= cov['abs_token_share'] <= 1)
        nodes = C.kept_nodes(fb, tr, gold)
        self.assertTrue(all(n['id'][0] in 'FAM' for n in nodes))

    # ------------------------------------------------------------------ v1_diag: LayerNorm
    def edit_sets(self, fb):
        p, f = int(fb.feats[0][0][2]), int(fb.feats[0][1][2])
        return ({('feature', 0): [(p, f)]}, {('mlp', 0): [1, 2]}, {('head', 1): [(0, 0), (1, fb.T - 1)]}, {('head', 0): [(2, 1)]})

    def test_chain_partial_default_is_bit_identical(self):
        for _, fb in self.fbs():
            P = {1: torch.softmax(torch.randn_like(fb.P[1]), -1)}
            for kw in ({}, {'live': ('attn',)}, {'live': ('ln',)}, {'live': ('gates',)}, {'live': A.LIVE_FACTORS},
                       {'splice': True}, {'P_override': P}):
                for edits in (None,) + self.edit_sets(fb):
                    self.assertEqual(A.chain_partial(fb, edits=edits, **kw), chain_partial_v1(fb, edits=edits, **kw), (kw, edits))

    def test_ln_first_order_matches_finite_difference(self):
        fb = self.fb_c
        torch.manual_seed(11)
        for site, ln in ((('ln1', 0), fb.model.bert.encoder.layer[0].attention.output.LayerNorm),
                         (('ln2', 1), fb.model.bert.encoder.layer[1].output.LayerNorm)):
            x = A.clean_ln_inputs(fb)[site].double()
            dx = torch.randn_like(x)
            sigma = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + ln.eps)
            pred = A.ln_delta(x, dx, ln, sigma)
            f = lambda v: Fn.layer_norm(v, (v.shape[-1],), ln.weight.double(), ln.bias.double(), ln.eps)
            h = 1e-5
            fd = (f(x + h * dx) - f(x - h * dx)) / (2 * h)
            self.assertLess(float((fd - pred).norm() / pred.norm()), 1e-3, site)
            # scale invariance: the full Jacobian maps the clean activation itself to ~0 (why it is never used for edges)
            self.assertLess(float(A.ln_delta(x, x, ln, sigma).norm() / f(x).norm()), 1e-3)

    def test_new_predictors_zero_without_edits(self):
        for _, fb in self.fbs():
            GP = A.pattern_gradients(fb)
            base, bd = C.gap_baseline(fb), C.gap_baseline_diag(fb, [0, 1])
            r = C.gap_measure_diag(fb, {}, base, bd, GP, [0, 1])
            exact = list(C.ln_variants(fb, [0, 1])) + ['ln_real_sigma', 'ln_real_sigma_patterns', 'ln_real_sigma_patterns_gates',
                                                        'interaction_ln_attn', 'interaction_ln_gates']
            for k in exact:
                for v in r[k].values():
                    self.assertEqual(v, 0., k)
            for v in r['ln_first_order+qk_first_order'].values():
                self.assertAlmostEqual(v, 0., places=5)

    def test_ln_real_sigma_with_real_patterns_and_gates_equals_real(self):
        for _, fb in self.fbs():
            for edits in ({},) + self.edit_sets(fb):
                real = A.real_edits(fb, edits, attentions=True, ln_stats=True)
                v = A.chain_partial(fb, edits=edits, **C._real_plugins(real)['ln_real_sigma_patterns_gates'])
                for k in ('margin',) + (('concept',) if fb.concepts is not None else ()):
                    self.assertLess(abs(v[k] - real[k]), 1e-5, (edits, k))

    def test_ln_first_order_diag_runs_on_edits(self):
        fb = self.fb_c
        GP = A.pattern_gradients(fb)
        base, bd = C.gap_baseline(fb), C.gap_baseline_diag(fb, [0, 1])
        for edits in self.edit_sets(fb):
            r = C.gap_measure_diag(fb, edits, base, bd, GP, [0, 1])
            self.assertLess(r['real_rerun_gap'], 1e-6)
            self.assertAlmostEqual(r['ln_real_sigma_patterns_gates']['concept'], r['real']['concept'], places=4)
            self.assertTrue({'live_ln_L0', 'live_ln_L1', 'live_ln1', 'live_ln2', 'ln_first_order+qk_first_order'} <= set(r))
            # LN live at both sites of both layers = LN live everywhere
            both = A.chain_partial(fb, edits=edits, live_ln=[(s, l) for s in A.LN_SITES for l in range(fb.L)])
            self.assertEqual(both, A.chain_partial(fb, edits=edits, live=('ln',)))

    # ------------------------------------------------------------------ v1_diag: replay of saved circuits
    def test_replay_from_saved_nodes(self):
        fb, tr, gold = self.fb_c, self.ad['c'], self.gold['c']
        kept = C.kept_nodes(fb, tr, gold)
        L1 = fb.L - 1
        seeds = [dict(kind='feature', seed=True, layer=L1, position=int(fb.feats[L1][0][i]), feature_id=int(fb.feats[L1][1][i]),
                      id=f'seed{i}') for i in tr['feat'][L1]['idx'].tolist()]
        S = C.sets_from_nodes(fb, kept + seeds)
        self.assertEqual(C.set_sizes(S), C.set_sizes(C.sets_of(tr)))
        a = C.gap_picks(fb, tr, gold, random.Random(3), 2, 2, 2)
        r2 = random.Random(3)
        b = C.picks_from_nodes(kept, r2, 2, 2, 2)
        self.assertEqual([n['id'] for n in a], [n['id'] for n in b])
        r1 = random.Random(3)
        C.gap_picks(fb, tr, gold, r1, 2, 2, 2)
        g1 = C.gap_groups(fb, tr, gold, r1, [0, 1])
        g2 = C.group_members(fb, S, r2, [0, 1])
        self.assertEqual([(g['group'], [C.node_id(n) for n in g['nodes']]) for g in g1],
                         [(g['group'], [C.node_id(n) for n in g['nodes']]) for g in g2])

    # ------------------------------------------------------------------ v1_diag: joint mode (implementation checks)
    def joint_fixture(self):
        fb = self.fb_m                                   # margin root: span 0..1, heads of layer 1, MLP of layer 0
        torch.manual_seed(21)
        refs = {l: (torch.rand_like(fb.z[l]), torch.randn_like(fb.e[l])) for l in range(fb.L)}
        d = fb.model.config.hidden_size
        mrefs = {'ctx': {l: torch.randn(fb.T, d) for l in range(fb.L)}, 'mlp': {l: torch.randn(fb.T, d) for l in range(fb.L)}}
        sets = C.sets_of(self.ad['m'])
        self.assertTrue(C.span_module_layers(fb, 0)[0] and C.span_module_layers(fb, 0)[1])
        return fb, refs, mrefs, sets

    def test_joint_reduces_to_features_and_modules(self):
        fb, refs, mrefs, sets = self.joint_fixture()
        all_mod = {'feat': sets['feat'], 'head': {m: torch.ones_like(k) for m, k in sets['head'].items()},
                   'mlp': {l: torch.ones_like(k) for l, k in sets['mlp'].items()}}
        all_feat = {'feat': {l: torch.arange(len(fb.feats[l][0])) for l in range(fb.L)}, 'head': sets['head'], 'mlp': sets['mlp']}
        all_nodes = {'feat': all_feat['feat'], 'head': all_mod['head'], 'mlp': all_mod['mlp']}
        for em in ('default', 'keep'):                   # module complement empty -> feature-only (errors handled identically)
            j = C.fc_conditions(fb, 0, all_mod, refs, mrefs, 'joint', em)
            f = C.fc_conditions(fb, 0, sets, refs, mrefs, 'features', em)
            self.assertAlmostEqual(j['circuit']['margin'], f['circuit']['margin'], places=5)
        # "every active feature kept": inactive TopK coordinates are 0 and take their reference; a zero code reference
        # keeps them at 0, so the SAE sites pass h through unchanged (errors kept in 'keep' mode)
        refs0 = {l: (torch.zeros_like(z), e) for l, (z, e) in refs.items()}
        j = C.fc_conditions(fb, 0, all_feat, refs0, mrefs, 'joint', 'keep')['circuit']     # feature complement empty -> modules only
        m = C.fc_conditions(fb, 0, sets, refs0, mrefs, 'modules', 'default')['circuit']
        self.assertAlmostEqual(j['margin'], m['margin'], places=4)
        j = C.fc_conditions(fb, 0, all_nodes, refs0, mrefs, 'joint', 'keep')['circuit']    # every node (errors kept) -> clean
        self.assertAlmostEqual(j['margin'], fb.margin, places=4)
        f = C.fc_conditions(fb, 0, all_nodes, refs0, mrefs, 'features', 'keep')['circuit']
        self.assertAlmostEqual(f['margin'], fb.margin, places=4)

    def test_joint_hook_order_and_spec(self):
        fb, refs, mrefs, sets = self.joint_fixture()
        for mode in ('features', 'modules', 'joint'):
            for em in (('default', 'keep') if mode != 'modules' else ('default',)):
                cond = C.fc_conditions(fb, 0, sets, refs, mrefs, mode, em)
                for which in ('empty', 'circuit', 'complement'):
                    v = A.masked_root(fb, *C.circuit_spec(fb, 0, sets, mrefs, mode, em, which)[:3], refs, True,
                                      C.circuit_spec(fb, 0, sets, mrefs, mode, em, which)[3])
                    self.assertAlmostEqual(v['margin'], cond[which]['margin'], places=6, msg=(mode, em, which))
        # module ablation acts before the SAE of the same layer reads h: ablating every head of layer 1
        # changes the codes the layer-1 SAE reads, while the recorder sees the raw (pre-replacement) context
        mods = {'head': {1: (torch.zeros(fb.H, fb.T, dtype=torch.bool), mrefs['ctx'][1])}, 'mlp': {}}
        _, clean = C.condition_states(fb, [], {}, {}, refs, None)
        _, st = C.condition_states(fb, [], {}, {}, refs, mods)
        self.assertLess(float((clean['z'][1] - fb.z[1]).abs().max()), 1e-4)
        self.assertLess(float((st['ctx'][1] - clean['ctx'][1]).abs().max()), 1e-6)
        self.assertGreater(float((st['z'][1] - clean['z'][1]).abs().max()), 1e-3)

    def test_closure_and_joint_diag(self):
        fb, refs, mrefs, sets = self.joint_fixture()
        closed, added = C.closure_sets(fb, 0, sets, .9)
        for m, k in sets['head'].items():
            self.assertFalse(bool((k & ~closed['head'][m]).any()))
        for l, k in sets['mlp'].items():
            self.assertFalse(bool((k & ~closed['mlp'][l]).any()))
        self.assertEqual(added['head'], sum(int(closed['head'][m].sum() - sets['head'][m].sum()) for m in sets['head']))
        self.assertEqual(added['mlp'], sum(int(closed['mlp'][l].sum() - sets['mlp'][l].sum()) for l in sets['mlp']))
        self.assertEqual(int(closed['head'][0].sum()), int(sets['head'][0].sum()))       # heads of layer 0 are outside the span
        full, _ = C.closure_sets(fb, 0, sets, 1.)
        self.assertGreaterEqual(int(full['head'][1].sum()), int(closed['head'][1].sum()))
        jd = C.joint_diag(fb, 0, sets, refs, mrefs)
        self.assertEqual(set(jd['conditions']), {'features|default', 'features|keep', 'modules|default', 'joint|default', 'joint|keep',
                                                 'joint_closure|default', 'joint_closure|keep', 'upper_features|default',
                                                 'upper_modules|default', 'upper_joint|default'})
        self.assertEqual(jd['conditions']['joint|default']['empty'], jd['conditions']['features|default']['empty'])
        self.assertTrue(all(d['rel_l2'] is None or d['rel_l2'] >= 0 for v in jd['drift'].values() for d in v))
        # upper bound: every module kept = clean model; joint upper = feature upper (all modules kept)
        up = jd['conditions']
        self.assertAlmostEqual(up['upper_modules|default']['circuit']['margin'], fb.margin, places=5)
        self.assertAlmostEqual(up['upper_joint|default']['circuit']['margin'], up['upper_features|default']['circuit']['margin'], places=5)
        self.assertEqual(sum(1 for n in jd['closure_nodes'] if n['kind'] == 'head'), sum(int(k.sum()) for k in closed['head'].values()))

    def test_span_end_modules_not_ablated_for_concept_root(self):
        """Modules between the span's last SAE layer and the read-out (concept root: MLP of L-2 and
        heads of L-1; e.g. L10 MLP and L11 heads for span L9-10) are outside every ablation, so
        m(empty) is the same for features and joint.  If they were ablated, m(empty) would differ."""
        fb = self.fb_c
        L = fb.L
        for s in range(L - 1):
            end = A.span_layers(fb, s)[-1]
            heads, mlps = C.span_module_layers(fb, s)
            self.assertEqual(end, L - 2)
            self.assertTrue(all(m <= end for m in heads) and all(l <= end - 1 for l in mlps))
            self.assertNotIn(L - 1, heads); self.assertNotIn(L - 2, mlps)
        self.assertEqual(C.span_module_layers(self.fb_m, 0), ([1], [0]))       # margin root: span ends at L-1
        torch.manual_seed(5)
        d = fb.model.config.hidden_size
        refs = {l: (torch.rand_like(fb.z[l]), torch.randn_like(fb.e[l])) for l in range(L)}
        mrefs = {'ctx': {l: torch.randn(fb.T, d) for l in range(L)}, 'mlp': {l: torch.randn(fb.T, d) for l in range(L)}}
        sets = C.sets_of(self.ad['c'])
        fj = C.fc_conditions(fb, 0, sets, refs, mrefs, 'joint', 'default')
        ff = C.fc_conditions(fb, 0, sets, refs, mrefs, 'features', 'default')
        self.assertEqual(fj['empty'], ff['empty'])
        lay, kf, ke, _ = C.circuit_spec(fb, 0, sets, mrefs, 'joint', 'default', 'empty')
        beyond = {'head': {L - 1: (torch.zeros(fb.H, fb.T, dtype=torch.bool), mrefs['ctx'][L - 1])},
                  'mlp': {L - 2: (torch.zeros(fb.T, dtype=torch.bool), mrefs['mlp'][L - 2])}}
        v = A.masked_root(fb, lay, kf, ke, refs, True, beyond)
        self.assertGreater(abs(v['concept'] - fj['empty']['concept']), 1e-4)

    # ------------------------------------------------------------------ v1_diag2: module-selection rules
    def test_selection_rules_full_budget_equals_all_modules(self):
        fb, refs, mrefs, sets = self.joint_fixture()                       # margin root, modules inside the span
        tr = self.ad['m']
        scores = C.module_scores(fb, tr, mrefs, sets)
        for m in tr['head']:
            self.assertLess(float((scores['head'][m]['flow'] - tr['head'][m]['score']).abs().max()), 1e-5)   # A's own score
        for l in tr['mlp']:
            self.assertLess(float((scores['mlp'][l]['flow'] - tr['mlp'][l]['score']).abs().max()), 1e-5)
        full = {'head': {m: fb.H * fb.T for m in sets['head']}, 'mlp': {l: fb.T for l in sets['mlp']}}
        all_mod = {'feat': sets['feat'], 'head': {m: torch.ones_like(k) for m, k in sets['head'].items()},
                   'mlp': {l: torch.ones_like(k) for l, k in sets['mlp'].items()}}
        ref = {mode: C.fc_conditions(fb, 0, all_mod, refs, mrefs, mode, 'default') for mode in ('joint', 'modules')}
        for rule in ('meanref', 'supply', 'norm', 'random'):
            Sx = C.select_modules(sets, scores, rule, full, random.Random(0))
            self.assertTrue(all(bool(k.all()) for k in Sx['head'].values()) and all(bool(k.all()) for k in Sx['mlp'].values()), rule)
            for mode in ('joint', 'modules'):
                v = C.fc_conditions(fb, 0, Sx, refs, mrefs, mode, 'default')
                self.assertEqual(v['circuit'], ref[mode]['circuit'], (rule, mode))
        bud = C.site_budget(sets)                                           # K_A budget reproduces A's per-site counts
        for rule in ('meanref', 'supply', 'norm', 'random'):
            self.assertEqual(C.site_budget(C.select_modules(sets, scores, rule, bud, random.Random(1))), bud)
        sd = C.selection_diag(fb, 0, sets, scores, refs, mrefs, random.Random(2))
        self.assertEqual(set(sd), {'A', 'B'} | {f'{x}@{t}' for x in 'CDEF' for t in ('KA', 'KB')})
        self.assertGreaterEqual(sd['B']['heads'] + sd['B']['mlps'], sd['A']['heads'] + sd['A']['mlps'])
        for x in 'CDEF':
            self.assertEqual((sd[f'{x}@KA']['heads'], sd[f'{x}@KA']['mlps']), (sd['A']['heads'], sd['A']['mlps']))
            self.assertEqual((sd[f'{x}@KB']['heads'], sd[f'{x}@KB']['mlps']), (sd['B']['heads'], sd['B']['mlps']))

    # ------------------------------------------------------------------ v1_diag2: graph-level predictors
    def test_graph_linear_reproduces_gold_scores(self):
        fb, gold = self.fb_c, self.gold['c']
        base = C.graph_chain(fb)
        self.assertAlmostEqual(base['concept'], float(fb.root), places=4)
        self.assertAlmostEqual(base['margin'], fb.margin, places=4)
        sc = gold['feat'][0]['score']
        for i in sc.abs().argsort(descending=True)[:3].tolist():
            p, f = int(fb.feats[0][0][i]), int(fb.feats[0][1][i])
            v = C.graph_chain(fb, {('feature', 0): [(p, f)]})
            self.assertAlmostEqual(v['concept'] - base['concept'], -float(sc[i]), places=4)
        v = C.graph_chain(fb, {('head', 1): [(0, 0)]})
        self.assertAlmostEqual(v['concept'] - base['concept'], -float(gold['head'][1]['score'][0, 0]), places=4)

    def test_graph_linear_ln_first_order_matches_finite_difference(self):
        import copy
        model = copy.deepcopy(self.model).double()
        saes = {l: copy.deepcopy(s).double() for l, s in self.saes.items()}
        fb = A.FrozenBert(model, saes, self.batch, self.concepts)
        i = int(fb.feats[0][2].argmax())
        p, f = int(fb.feats[0][0][i]), int(fb.feats[0][1][i])
        fo0 = C.graph_chain(fb, ln='first_order')
        fo = C.graph_chain(fb, {('feature', 0): [(p, f)]}, ln='first_order')          # linear in the activation scale
        h = 1e-4
        up = C.graph_chain(fb, {('feature_scale', 0): [(p, f, 1 - h)]}, ln='live')
        dn = C.graph_chain(fb, {('feature_scale', 0): [(p, f, 1 + h)]}, ln='live')
        for k in ('margin', 'concept'):
            fd = (up[k] - dn[k]) / (2 * h)
            pred = fo[k] - fo0[k]
            self.assertLess(abs(fd - pred), 1e-3 * max(abs(pred), 1e-6), k)

    def test_spliced_live_all_equals_real_spliced(self):
        for _, fb in self.fbs():
            base = C.graph_baseline(fb)
            zero = C.graph_measure(fb, {}, base)
            self.assertTrue(all(v == 0. for d in zero.values() for v in d.values()))
            for edits in ({},) + self.edit_sets(fb):
                rs = C.real_spliced(fb, edits)
                g = C.graph_chain(fb, edits, mode='spliced', ln='live', live=('attn', 'gates'))
                cp = A.chain_partial(fb, edits=edits, splice=True, live=A.LIVE_FACTORS)
                for k in ('margin',) + (('concept',) if fb.concepts is not None else ()):
                    self.assertAlmostEqual(g[k], rs[k], places=4, msg=(edits, k))
                    self.assertAlmostEqual(g[k], cp[k], places=5, msg=(edits, k))
            g = C.graph_chain(fb, self.edit_sets(fb)[1], mode='spliced')                  # frozen LN: = chain_partial(splice=True)
            cp = A.chain_partial(fb, edits=self.edit_sets(fb)[1], splice=True)
            for k in g:
                self.assertAlmostEqual(g[k], cp[k], places=6, msg=k)

    def test_nodes_of_sets_roundtrip(self):
        fb = self.fb_c
        S = C.sets_of(self.ad['c'])
        nodes = C.nodes_of_sets(fb, S)
        self.assertEqual(C.set_sizes(C.sets_from_nodes(fb, nodes)), C.set_sizes(S))
        self.assertEqual(C.id_jaccard(fb, S, C.sets_from_nodes(fb, nodes)), 1.)
        P = C.prefix_sets(fb, self.ad['c'], .5)
        self.assertLessEqual(C.id_jaccard(fb, S, P), 1.)


if __name__ == '__main__':
    unittest.main()
