"""Unit tests for Baseline-Anchored Bilinear Shapley + Orthogonal-Projection SAE (P_A)."""
import copy
import unittest
import torch

from sfc_alti import bilinear_shapley_orth as BS
from sfc_alti import integrated_feature_path as IFP
from sfc_alti import orth_sae_attribution as OS
from scripts import run_bilinear_shapley_orth as RB
from . import test_qk_path as _tq


class TestBilinearShapleyOrth(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    def test_bilinear_shapley_local_conservation_exact(self):
        torch.manual_seed(0)
        a = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
        b = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
        a0 = torch.randn(2, 5, 4, dtype=torch.float64)
        b0 = torch.randn(2, 5, 4, dtype=torch.float64)
        op = lambda x, y: (x @ y.transpose(-1, -2)) / 2.0

        z = BS.bilinear_shapley_op(a, b, a0, b0, op)
        # Forward must be exact bit-for-bit
        self.assertLess(float((z - op(a, b)).abs().max()), 1e-13)

        # Weighted scalar objective with random upstream weights w
        w = torch.randn_like(z)
        obj = (w * z).sum()
        ga, gb = torch.autograd.grad(obj, (a, b))
        lhs = float(((a - a0) * ga).sum() + ((b - b0) * gb).sum())
        rhs = float((w * (op(a, b) - op(a0, b0))).sum())
        self.assertLess(abs(lhs - rhs), 1e-11)

    def test_zero_baseline_reduces_exactly_to_attnlrp_orth(self):
        fb, fb_m = self.double()
        lam = 1e-6
        G_m = IFP.PointGates(fb_m, fb_m.x0[None])
        zcache = BS.zero_baseline_cache(fb_m, fb_m.x0[None])

        X1 = fb_m.x0[None].detach().clone().requires_grad_(True)
        R1 = OS.attnlrp_orth_chain_root(fb_m, G_m, X1, root='margin', lam=lam)
        g1 = torch.autograd.grad(R1.sum(), X1)[0]

        X2 = fb_m.x0[None].detach().clone().requires_grad_(True)
        R2 = BS.bilinear_shapley_orth_chain_root(
            fb_m, G_m, X2, zcache, qk_mode='shapley', pv_mode='shapley', act_secant='zero', root='margin', lam=lam
        )
        g2 = torch.autograd.grad(R2.sum(), X2)[0]

        self.assertLess(abs(float(R1[0]) - float(R2[0])), 1e-11)
        self.assertLess(float((g1 - g2).abs().max()), 1e-10)

    def test_secant_gate_forward_exact_and_singular_safe(self):
        x = torch.tensor([-2.0, -1e-9, 0.0, 1e-9, 1.5], dtype=torch.float64, requires_grad=True)
        x0 = torch.tensor([-0.5, -1e-9, 0.0, 0.0, -0.2], dtype=torch.float64)
        fx = IFP._gelu(x)
        fx0 = IFP._gelu(x0)
        y = BS.secant_gate_apply(x, fx, x0, fx0, BS._gelu_deriv)
        self.assertLess(float((y - fx).abs().max()), 1e-13)
        g = torch.autograd.grad(y.sum(), x)[0]
        self.assertTrue(bool(torch.isfinite(g).all()))
        # At x == x0 (index 1, 2), slope must match exact GELU derivative
        ref_d = BS._gelu_deriv(x.detach())
        self.assertAlmostEqual(float(g[1]), float(ref_d[1]), places=10)
        self.assertAlmostEqual(float(g[2]), float(ref_d[2]), places=10)
        # Away from singularity (index 0, 4), slope must match secant (f(x)-f(x0))/(x-x0)
        for idx in (0, 4):
            sec = float((fx[idx] - fx0[idx]) / (x[idx] - x0[idx]))
            self.assertAlmostEqual(float(g[idx]), sec, places=10)

    def test_all_variants_forward_exact_and_diagnostics(self):
        fb, fb_m = self.fb, self.fb_m
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            sc, diag, chk = BS.row_scores(fb, fb_m, self.tok, lam=1e-6)
            self.assertTrue(chk['finite'])
            self.assertLess(chk['max_fwd_err'], 1e-3)
            self.assertLess(chk['zero_reduction_err'], 1e-5)
            self.assertLess(chk['orth_idempotence_err'], 1e-4)
            self.assertEqual(len(sc), len(BS.VARIANTS) * 2)
            self.assertEqual(len(diag['baseline_health']), fb.L)
            self.assertIn('V3p_FullAligned__concept', diag['conservation_rel_err'])
            self.assertIn('V3p_FullAligned__concept', diag['rank_vs_control'])
            for k, v in sc.items():
                self.assertEqual(float(v[0]), 0.0, k)
                self.assertEqual(float(v[-1]), 0.0, k)
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_runner_summarize_and_markdown(self):
        recs, evs = [], []
        methods = [f'{m}__{r}' for m in RB.NEW_METHODS + RB.REF_METHODS for r in RB.ROOTS]
        health = [
            dict(
                layer=l,
                cos_q=0.5,
                neg_cos_q_frac=0.1,
                norm_ratio_q=0.8,
                cos_k=0.4,
                neg_cos_k_frac=0.15,
                norm_ratio_k=0.85,
                cos_v=0.6,
                neg_cos_v_frac=0.05,
                norm_ratio_v=0.75,
                p_tv_dist=0.35,
            )
            for l in range(12)
        ]
        for i in range(12):
            eff = {
                'cut': [0., 0.3, 0.2, 0.1, 0.05, 0.],
                'ren': [0., 0.4, 0.25, 0.12, 0.06, 0.],
                'mask': [0., 0.5, 0.3, 0.15, 0.07, 0.],
                'del': [0., 0.55, 0.32, 0.16, 0.08, 0.],
            }
            sc = {m: [0., 0.5, 0.3, 0.15, 0.07, 0.] for m in methods}
            g_l2 = {f'{m}__{r}': 1.1 for m in RB.NEW_METHODS for r in RB.ROOTS}
            cons = {f'{m}__{r}': 0.15 for m in RB.NEW_METHODS for r in RB.ROOTS}
            rdiv = {
                f'{m}__{r}': dict(spearman=0.85, top20_jaccard=0.75)
                for m in RB.NEW_METHODS if m != 'Control_AttnLRP_orth'
                for r in RB.ROOTS
            }
            recs.append(
                dict(
                    sample_id=f's{i}',
                    scores=sc,
                    grad_l2=g_l2,
                    conservation_rel_err=cons,
                    rank_vs_control=rdiv,
                    baseline_health=health,
                    offline={r: dict(root_value=1.0, effects=eff) for r in RB.ROOTS},
                    checks=dict(
                        max_fwd_err=1e-5,
                        zero_reduction_err=1e-7,
                        orth_idempotence_err=1e-6,
                        finite=True,
                    ),
                    seconds=dict(scores=0.2),
                )
            )
            evs.append(
                dict(
                    sample_id=f's{i}',
                    evaluation=dict(
                        metrics={
                            m: dict(comp=0.35 + (0.04 if 'V3p' in m else 0.0), suff=0.10 - (0.02 if 'V3p' in m else 0.0))
                            for m in methods
                        }
                    ),
                    evaluation_seconds=0.1,
                )
            )
        san = RB.sanity_checks(recs, evs)
        self.assertTrue(san['passed'])
        S = RB.summarize(recs, evs)
        S.update(rows=len(evs))
        md = RB.evaluate_markdown(S)
        self.assertIn('Baseline-Anchored Bilinear Shapley', md)
        self.assertIn('Per-Layer [MASK] Baseline Health Diagnostics', md)
        self.assertIn('Conservation Relative Error', md)


if __name__ == '__main__':
    unittest.main()
