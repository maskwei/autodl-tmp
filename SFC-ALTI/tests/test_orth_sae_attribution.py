"""Unit tests for Orthogonal-Projection SAE Attribution (sfc_alti/orth_sae_attribution.py, scripts/run_orth_sae_attribution.py)."""
import copy
import unittest
import torch

from sfc_alti import gate_restoration as GR
from sfc_alti import orth_sae_attribution as OS
from scripts import run_orth_sae_attribution as RO
from . import test_qk_path as _tq


class TestOrthSAEAttribution(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    def test_orth_splice_forward_exact_and_jacobian_is_orthogonal_projection(self):
        fb, _ = self.double()
        lam = 1e-8
        h_in = fb.h[0][0:1].detach().clone()

        def single_tok(v):
            h_full = fb.h[0].detach().clone()
            h_full[0] = v
            out = OS.orth_splice(fb, 0, h_full[None], lam=lam)
            return out[0, 0]

        out0 = single_tok(h_in[0])
        self.assertLess(float((out0 - h_in[0]).abs().max()), 1e-12)

        jac = torch.autograd.functional.jacobian(single_tok, h_in[0])
        D_a, _ = OS._active_da_wa(fb, 0, h_in)
        D64 = D_a[0].double().cpu()
        K64 = OS.orth_solve_projection_matrix(D64, lam=lam)
        P_ref = D64 @ K64
        self.assertLess(float((jac.cpu() - P_ref).abs().max()), 1e-10)
        # Explicit P_A mathematical property asserts (Frobenius symmetry, idempotence, spectral norm)
        self.assertLess(float((P_ref - P_ref.T).norm()), 1e-5)
        self.assertLess(float((P_ref @ P_ref - P_ref).norm()), 1e-5)
        self.assertLess(OS.orth_projection_idempotence_err(fb, l=0, pos=0, lam=lam), 1e-5)
        sv_max = float(torch.linalg.svdvals(P_ref)[0])
        self.assertLessEqual(sv_max, 1.0 + 1e-5)

    def test_qr_spectrum_matches_dense_svd(self):
        fb, _ = self.double()
        spec = OS.sae_jacobian_spectrum(fb, lam=1e-6)
        self.assertEqual(len(spec['layers']), fb.L)
        for l in range(fb.L):
            D_a, W_a = OS._active_da_wa(fb, l, fb.h[l])
            dense_smax = float(torch.linalg.svdvals(D_a[0] @ W_a[0])[0])
            self.assertAlmostEqual(spec['layers'][l]['smax_cls'], dense_smax, places=10)
        self.assertLessEqual(spec['orth_smax_max'], 1.0 + 1e-8)

    def test_chains_forward_exact_and_deterministic(self):
        fb, fb_m = self.fb, self.fb_m
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            sc, diag, chk = OS.row_scores(fb, fb_m, self.tok, lam=1e-6)
            self.assertTrue(chk['finite'])
            self.assertLess(chk['max_fwd_err'], 1e-3)
            self.assertLessEqual(chk['orth_smax_max'], 1.0 + 1e-6)
            self.assertLess(chk['orth_idempotence_err'], 1e-4)
            self.assertEqual(len(sc), 16)
            self.assertIn('M6__concept', diag['grad_l2'])
            for k, v in sc.items():
                self.assertEqual(float(v[0]), 0., k)
                self.assertEqual(float(v[-1]), 0., k)
            if torch.cuda.is_available():
                D_cuda = OS._active_da_wa(fb, 0, fb.h[0])[0].cuda()
                K_cuda = OS.orth_solve_projection_matrix(D_cuda, lam=1e-6)
                self.assertTrue(K_cuda.is_cuda)
                self.assertTrue(bool(torch.isfinite(K_cuda).all()))
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_summarize_and_markdown(self):
        recs, evs = [], []
        methods = [f'{m}__{r}' for m in RO.NEW_METHODS + RO.REF_METHODS for r in RO.ROOTS]
        layers = [
            dict(
                layer=l,
                smax_cls=1.3,
                smax_content_mean=1.4,
                smax_content_max=1.6,
                s1_s2_ratio_mean=1.2,
                gram_max_mean=3.5,
                orth_smax_max=0.999999,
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
            recs.append(
                dict(
                    sample_id=f's{i}',
                    scores=sc,
                    spectrum=dict(
                        layers=layers,
                        prod_smax_cls=20.0,
                        prod_smax_content_mean=35.0,
                        mean_token_prod_smax_content=36.0,
                        orth_smax_max=0.999999,
                    ),
                    grad_l2={'M6__concept': 10.0, 'M6_orth__concept': 1.2},
                    offline={r: dict(root_value=1.0, effects=eff) for r in RO.ROOTS},
                    checks=dict(
                        max_fwd_err=1e-5,
                        orth_smax_max=0.999999,
                        orth_idempotence_err=1e-6,
                        finite=True,
                    ),
                )
            )
            metrics = {}
            for m in methods:
                if m.startswith('AttnLRP_orth_mask__'):
                    metrics[m] = dict(comp=0.45 + 0.001 * (i % 3), suff=0.01 + 0.001 * (i % 2))
                else:
                    metrics[m] = dict(comp=0.35 + 0.001 * (i % 3), suff=0.04 + 0.001 * (i % 2))
            evs.append(dict(sample_id=f's{i}', evaluation=dict(metrics=metrics)))
        res = RO.sanity_checks(recs, evs)
        self.assertTrue(res['passed'])
        S = RO.summarize(recs, evs)
        S['rows'] = 12
        md = RO.evaluate_markdown(S)
        self.assertIn('12-Layer TopK SAE Backward Jacobian Spectrum', md)
        h1 = next(h for h in S['hypotheses'] if h['id'] == 'H1')
        self.assertEqual(h1['verdict'], 'win')


if __name__ == '__main__':
    unittest.main()
