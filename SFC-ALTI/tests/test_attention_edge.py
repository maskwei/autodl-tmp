"""Attention-edge token scores (sfc_alti/attention_edge.py, scripts/run_attention_edge.py): software tests on the
fixture BERT with random TopK SAEs (CPU) and on synthetic metrics.  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_attention_edge -v
"""
import copy
import unittest
import numpy as np
import torch
from sfc_alti import attention_edge as AE
from sfc_alti import deletion_split as DS
from sfc_alti import gate_restoration as GR
from sfc_alti import integrated_feature_path as IFP
from scripts import run_attention_edge as RA
from . import test_qk_path as _tq


def _rel(a, b):
    return float((a - b).abs().max()) / max(1e-12, float(b.abs().max()))


class TestAttentionEdge(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    def test_closed_forms_equal_the_deletion_split_readouts(self):
        fb, _ = self.double()
        res = DS.deletion_split(fb, chunk=4, per_layer=False)
        G, P = AE.real_grads(fb)
        for r in ('concept', 'margin'):
            s = AE.edge_scores(G[r], P)
            pr = res['preds'][r]
            self.assertLess(_rel(s['cut'][1:-1], pr['cut_lin'][1:-1]), 1e-10, r)
            self.assertLess(_rel(s['cutren'][1:-1], (pr['cut_lin'] + pr['ren_lin'])[1:-1]), 1e-10, r)

    def test_exclusive_sums(self):
        x = torch.randn(3, 4, 7, dtype=torch.float64)
        ref = x.sum(-1, keepdim=True) - x
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            self.assertLess(float((AE._excl(x) - ref).abs().max()), 1e-12)
            if torch.cuda.is_available():
                xc = x.cuda()
                self.assertLess(float((AE._excl(xc).cpu() - ref).abs().max()), 1e-12)
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_closed_form_is_stable_for_concentrated_float32_attention(self):
        """Real BERT heads put p ~ 1 - 1e-6 on one key: float32 '1 - p' loses every digit; the closed form must still
        equal the explicit float64 construction."""
        torch.manual_seed(5)
        T, H = 9, 3
        logits = torch.randn(1, H, T, T)
        logits[0, 0, :, 4] += 16.                          # head 0: every query on key 4 (p ~ 1 - 1e-6)
        logits[0, 1, 2, 6] += 14.
        P = [torch.softmax(logits, -1).float()]
        G = [torch.randn(1, H, T, T)]
        self.assertGreater(float(P[0][0, 0, :, 4].min()), 1 - 1e-5)
        closed, ref = AE.renorm_scores(G, P), AE.renorm_scores_explicit(G, P)
        self.assertLess(_rel(closed, ref), 1e-8)
        c = AE.concentration(P, T)
        self.assertGreater(c['max_p_content'], 1 - 1e-5)
        self.assertLess(c['min_remainder_content'], 1e-5)

    def test_restored_chain_has_the_real_pattern_gradient(self):
        fb, fb_m = self.double()
        G, _ = AE.real_grads(fb)
        for r, f in (('concept', fb), ('margin', fb_m)):
            Gc, _, _ = AE.chain_grads(f, 1., r, ('ln', 'gelu', 'tanh'))
            self.assertLess(max(_rel(a, b) for a, b in zip(Gc, G[r])), 1e-9, r)

    def test_chain_value_is_the_model_at_the_clean_point(self):
        fb, fb_m = self.double()
        with torch.no_grad():
            ref = DS.run(fb, fb.x0[None], [DS.LIVE] * fb.L)
        for r, f in (('concept', fb), ('margin', fb_m)):
            for gamma in (0., 1.):
                _, _, R = AE.chain_grads(f, gamma, r)
                self.assertAlmostEqual(R, float(ref[r][0]), places=6, msg=(r, gamma))

    def test_feature_chain_gradient_by_finite_differences(self):
        fb, fb_m = self.double()
        torch.manual_seed(3)
        for r, f in (('concept', fb), ('margin', fb_m)):
            G, P, _ = AE.chain_grads(f, 0., r)
            D = [torch.randn_like(p) * 1e-2 for p in P]
            lin = float(sum((g * d).sum() for g, d in zip(G, D)))
            gates = IFP.PointGates(f, f.x0[None])
            vals = []
            for s in (0., 1e-6):
                gates.P = [p + s * d for p, d in zip(P, D)]
                with torch.no_grad():
                    vals.append(float(GR.chain_root(f, gates, f.x0[None], 0., r)[0]))
            fd = (vals[1] - vals[0]) / 1e-6
            self.assertLess(abs(fd - lin) / max(1e-9, abs(lin)), 1e-4, r)

    def test_attattr_completeness_converges(self):
        fb, _ = self.double()
        _, comp = AE.attattr_scores(fb, m=200)
        for r, lst in comp.items():
            for c in lst:
                self.assertLess(abs(c['sum'] - c['delta']), 1e-3 * max(1., abs(c['delta'])), (r, c))

    def test_row_scores(self):
        fb, fb_m = self.double()
        sc, checks = AE.row_scores(fb, fb_m, attattr_m=4)
        self.assertTrue(checks['finite'])
        self.assertLess(checks['restored_chain_vs_real_grad'], 1e-9)
        expected = {f'{m}__{r}' for m in RA.NEW for r in RA.ROOTS}
        self.assertEqual(set(sc), expected)
        for v in sc.values():
            self.assertEqual(v.shape, (fb.T,))


def _evs(n, deltas, seed=0):
    """Synthetic official metrics: method -> (comp shift, suff shift) relative to M6.  Shifts are exact (no noise), so a
    zero shift gives bootstrap p = 1 in both directions and the verdicts are deterministic."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base_c, base_s = rng.uniform(.2, .5), rng.uniform(.01, .1)
        m = {}
        for root in RA.ROOTS:
            m[f'M6__{root}'] = dict(comp=base_c, suff=base_s)
            m[f'M5__{root}'] = dict(comp=base_c, suff=base_s)
            for k in RA.NEW:
                dc, ds = deltas.get(k, (0., 0.))
                m[f'{k}__{root}'] = dict(comp=base_c + dc, suff=base_s + ds)
        out.append(dict(sample_id=f's{i}', evaluation=dict(metrics=m)))
    return out


class TestHypotheses(unittest.TestCase):
    def verdicts(self, deltas):
        S = RA.summarize(_evs(64, deltas))
        RA.evaluate_markdown(dict(S, rows=64))                  # renders
        return {h['id']: h['verdict'] for h in S['hypotheses']}, S

    def test_clear_win(self):
        v, S = self.verdicts({'AttnCut_real': (.05, -.02), 'AttnCut_feat': (.05, -.02)})
        self.assertEqual(v['H1'], 'win')
        self.assertEqual(v['H2'], 'win')
        self.assertEqual(v['H3'], 'win')                       # AttAttr = M6 here
        self.assertTrue(any('confirm' in x for x in S['next']))

    def test_shared_with_attattr(self):
        v, S = self.verdicts({'AttnCut_real': (.05, -.02), 'AttAttr': (.05, -.02)})
        self.assertEqual(v['H1'], 'win')
        self.assertEqual(v['H2'], 'no difference')
        self.assertEqual(v['H3'], 'no difference')
        self.assertTrue(any('Self-Attention Attribution' in x for x in S['next']))

    def test_worse_and_partial(self):
        v, _ = self.verdicts({'AttnCut_real': (.05, .0), 'AttnCut_feat': (-.05, -.02)})
        self.assertEqual(v['H1'], 'Comp only')
        self.assertTrue(v['H2'].startswith('worse'))

    def test_negative_result(self):
        v, S = self.verdicts({})
        self.assertEqual(set(v.values()), {'no difference'})
        self.assertTrue(any('negative result' in x for x in S['next']))


if __name__ == '__main__':
    unittest.main()
