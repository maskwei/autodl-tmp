"""Token-attribution sources (scripts/run_token_sources.py): software tests on the 2-layer fixture
BERT with random TopK SAEs (CPU).  NOT research results.

Run from SFC-ALTI/:  python -m unittest tests.test_token_sources -v

Checks: the frozen residual chain reproduces Stage A's all-paths scores and the frozen graph-linear
chain its feature-path scores; the fully live chain is the real model; the deletion-effect
predictions with frozen or first-order LN equal gradient x (input - baseline) (affine chain) and the
first-order gradient equals the live-LN gradient at the clean point; IG completeness; the real
[MASK]-replacement effect equals the live chain with one baseline row; specials get 0.
"""
import unittest
import torch
from sfc_alti.topk_sae import TopKSAE
from sfc_alti import attribution_graph as A
from sfc_alti import token_sources as TS
from .helpers import fixture


class TestTokenSources(unittest.TestCase):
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
        cls.tok = tok
        cls.fb = A.FrozenBert(model, saes, batch, [(active[0], .7), (active[1], -.4)])
        cls.base = TS.baseline_x0(cls.fb, tok)

    def test_frozen_chains_reproduce_stage_a(self):
        fb = self.fb
        with torch.no_grad():
            self.assertAlmostEqual(float(TS.chain_root(fb, fb.x0)), float(fb.root), places=4)
            self.assertAlmostEqual(float(TS.chain_root(fb, fb.x0, mode='linear')), float(fb.root), places=4)
        self.assertLess(float((TS.gxi(fb) - A.total_frozen_token_scores(fb)).abs().max()), 1e-5)
        self.assertLess(float((TS.gxi(fb, mode='linear') - A.replacement_token_scores(fb)).abs().max()), 1e-5)

    def test_live_chain_is_real_model(self):
        fb = self.fb
        with torch.no_grad():
            v = float(TS.chain_root(fb, fb.x0, attn=True, gates=True, ln='live'))
        self.assertAlmostEqual(v, float(fb.root), places=4)
        self.assertAlmostEqual(TS.real_root(fb, fb.batch['input_ids'][0].tolist()), float(fb.root), places=4)

    def test_deletion_predictions_are_gradient_times_delta(self):
        fb, base = self.fb, self.base
        for mode in ('linear', 'residual'):
            for ln in ('first_order', 'frozen'):
                pred = TS.replacement_predictions(fb, base, ln=ln, mode=mode)
                lin = TS.gxi(fb, base, ln=ln, mode=mode)
                self.assertLess(float((pred[1:-1] - lin[1:-1]).abs().max()), 1e-4, (mode, ln))
                self.assertEqual(float(pred[0]), 0.); self.assertEqual(float(pred[-1]), 0.)
            # the first-order LN gradient at the clean point is the live-LN gradient
            self.assertLess(float((TS.gradient(fb, ln='first_order', mode=mode) - TS.gradient(fb, ln='live', mode=mode)).abs().max()), 1e-5)

    def test_baseline_and_real_effects(self):
        fb, base = self.fb, self.base
        self.assertLess(float((base[0] - fb.x0[0]).abs().max()), 1e-6)
        self.assertLess(float((base[-1] - fb.x0[-1]).abs().max()), 1e-6)
        eff = TS.real_effects(fb, self.tok)
        self.assertEqual(len(eff['mask']), fb.T)
        self.assertEqual(eff['mask'][0], 0.); self.assertEqual(eff['delete'][-1], 0.)
        q = 1
        x = fb.x0.clone(); x[q] = base[q]
        with torch.no_grad():
            live = float(TS.chain_root(fb, fb.x0, attn=True, gates=True, ln='live') - TS.chain_root(fb, x, attn=True, gates=True, ln='live'))
        self.assertAlmostEqual(eff['mask'][q], live, places=4)

    def test_integrated_gradients_completeness(self):
        fb, base = self.fb, self.base
        s, err = TS.integrated_gradients(fb, base, 32, attn=True, gates=True, ln='live')
        self.assertEqual(s.shape[0], fb.T)
        self.assertLess(err, 1e-3 * max(1., abs(float(fb.root))))
        self.assertLess(abs(float(s[0])) + abs(float(s[-1])), 1e-6)            # CLS / SEP are unchanged

    # ------------------------------------------------------------------ round 1
    def test_a1_with_gates_frozen_is_method6(self):
        fb = self.fb
        self.assertLess(float((TS.gxi(fb, attn=False, gates=False, ln='frozen') - A.total_frozen_token_scores(fb)).abs().max()), 1e-5)
        self.assertGreater(float((TS.gxi(fb, attn=False, gates=True, ln='frozen') - A.total_frozen_token_scores(fb)).abs().max()), 1e-7)

    def test_secant_limit_base_equals_input(self):
        """base = x0: patterns / LN denominators = clean values (as method 6); GELU multipliers -> the GELU
        derivative, i.e. the linearisation becomes A1 (method 6 freezes GELU as Phi(u), the secant from 0)."""
        fb = self.fb
        F = TS.secant_frozen(fb, fb.x0)
        for l in range(fb.L):
            self.assertLess(float((F['P'][l] - fb.P[l]).abs().max()), 1e-6)
            self.assertLess(float((F['s1'][l] - fb.s1[l]).abs().max()), 1e-5)
            self.assertLess(float((F['s2'][l] - fb.s2[l]).abs().max()), 1e-5)
        for mode in ('residual', 'linear'):
            g = TS.gradient(fb, frozen=F, mode=mode)
            self.assertLess(float((g - TS.gradient(fb, attn=False, gates=True, ln='frozen', mode=mode)).abs().max()), 1e-4, mode)
        Fphi = TS.secant_frozen(fb, fb.x0)
        Fphi['gate'] = fb.gate                                                  # secant from u_b = 0 = Phi(u): method 6
        self.assertLess(float(((TS.gradient(fb, frozen=Fphi) * fb.x0).sum(-1) - A.total_frozen_token_scores(fb)).abs().max()), 1e-4)

    def test_secant_general_base(self):
        fb, base = self.fb, self.base
        F = TS.secant_frozen(fb, base)
        s = (TS.gradient(fb, frozen=F) * (fb.x0 - base)).sum(-1)
        with torch.no_grad():
            own = float(TS.chain_root(fb, fb.x0, frozen=F) - TS.chain_root(fb, base, frozen=F))
        self.assertAlmostEqual(float(s.sum()), own, places=4)                 # exact for its own affine chain
        self.assertLess(abs(float(s[0])) + abs(float(s[-1])), 1e-6)

    def test_ln_detached_ig(self):
        fb, base = self.fb, self.base
        with torch.no_grad():
            self.assertAlmostEqual(float(TS.chain_root(fb, fb.x0, attn=True, gates=True, ln='detach')),
                                   float(TS.chain_root(fb, fb.x0, attn=True, gates=True, ln='live')), places=5)
        live, _ = TS.integrated_gradients(fb, base, 16, attn=True, gates=True, ln='live')          # D without detaching = method 5
        m5, _ = TS.integrated_gradients(fb, base, 16, attn=True, gates=True, ln='live', mode='residual')
        self.assertEqual(live.tolist(), m5.tolist())
        det, _ = TS.integrated_gradients(fb, base, 16, attn=True, gates=True, ln='detach')
        self.assertGreater(float((det - live).abs().max()), 1e-7)
        detf, _ = TS.integrated_gradients(fb, base, 8, attn=True, gates=True, ln='detach', mode='linear')
        self.assertEqual(detf.shape[0], fb.T)

    def test_trace_override_reproduces_selection(self):
        from sfc_alti import adaptive_circuit as C
        fb = self.fb
        cfg = C.Config(name='fo', tau_feat=.8, module_nodes=False)
        tr = C.trace(fb, cfg)
        same = C.trace(fb, cfg, {l: tr['feat'][l]['idx'] for l in range(fb.L - 1)})
        self.assertEqual(same['token'].tolist(), tr['token'].tolist())
        other = C.trace(fb, cfg, {0: torch.arange(min(2, len(fb.feats[0][0])))})
        self.assertEqual(len(other['feat'][0]['idx']), min(2, len(fb.feats[0][0])))

    def test_error_readout(self):
        fb = self.fb
        beta = {c: 2. * w for c, w in fb.concepts}
        mg = TS.margin_gradient_last(fb)
        ro = TS.error_readout(fb, beta, mg)
        h = fb.h[-1]
        L = fb.L
        pos, feat, _ = fb.feats[L - 1]
        f0 = feat[pos == 0]
        pre = fb.preact(L - 1, h)[0]
        recon = (pre[f0][None, :] * fb.parts[L - 1]['D'][:, f0]).sum(-1) + fb.parts[L - 1]['c']
        want = sum(beta[c] * float(pre[c]) for c, _ in fb.concepts) + float((mg * (h[0] - recon)).sum())
        with torch.no_grad():
            self.assertAlmostEqual(float(TS.chain_root(fb, fb.x0, readout=ro)), want, places=4)
        self.assertEqual(TS.gxi(fb, readout=ro).shape[0], fb.T)

    # ------------------------------------------------------------------ conservative secant linearisation
    def test_ln_exact_delta_is_exact(self):
        torch.manual_seed(2)
        ln = self.fb.model.bert.encoder.layer[0].attention.output.LayerNorm
        r, rb = torch.randn(5, ln.weight.shape[0]) * 3, torch.randn(5, ln.weight.shape[0])
        with torch.no_grad():
            self.assertLess(float((TS.ln_exact_delta(r, rb, r - rb, ln) - (ln(r) - ln(rb))).abs().max()), 1e-5)

    def test_softmax_average_jacobian(self):
        torch.manual_seed(3)
        S, Sb = torch.randn(2, 4, 4) * 2, torch.randn(2, 4, 4)
        dP = TS.softmax_avg_jvp(TS.softmax_path(S, Sb, 32), S - Sb)
        self.assertLess(float((dP - (torch.softmax(S, -1) - torch.softmax(Sb, -1))).abs().max()), 1e-5)

    def test_conservative_scores_are_complete(self):
        fb, base = self.fb, self.base
        s, info = TS.conservative_scores(fb, base, 'residual', 32)
        tol = 1e-3 * max(1., abs(info['delta_R']))
        self.assertLess(info['completeness_tokens'], tol)                        # all paths: Σ scores = ΔR
        self.assertAlmostEqual(float(s.sum()), info['chain'], places=4)
        self.assertLess(abs(float(s[0])) + abs(float(s[-1])), 1e-6)
        s2, info2 = TS.conservative_scores(fb, base, 'linear', 32)
        self.assertLess(info2['completeness_with_errors'], tol)                  # feature paths + error bucket = ΔR
        self.assertAlmostEqual(float(s2.sum()) + info2['error_bucket'], info2['chain'], places=4)
        self.assertEqual(s2.shape[0], fb.T)

    def test_spearman_content(self):
        self.assertAlmostEqual(TS.spearman_content([9, 1, 2, 3, 9], [0, 1, 2, 3, 0]), 1.)


if __name__ == '__main__':
    unittest.main()
