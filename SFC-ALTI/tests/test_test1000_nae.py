"""Unit tests for scripts/run_test1000_nae.py using the 2-layer synthetic BERT+TopK-SAE fixture."""
import copy
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from . import test_qk_path as _tq
from sfc_alti import deletion_split as DS
from sfc_alti import integrated_feature_path as IFP
from sfc_alti import orth_sae_attribution as OS
import run_test1000_nae as RTN


class DummyTokenizer:
    mask_token_id = 3
    pad_token_id = 0


class TestTest1000NAE(unittest.TestCase):
    setUpClass = _tq.TestQKPath.__dict__['setUpClass']

    @classmethod
    def double(cls):
        """float64 copy of the synthetic fixture (the 1e-5 exactness checks need it)."""
        if not hasattr(cls, '_d'):
            model = copy.deepcopy(cls.model).double()
            saes = {l: copy.deepcopy(s).double() for l, s in cls.saes.items()}
            cls._d = _tq._build(model, saes, cls.batch)
        return cls._d

    def setUp(self):
        self.tok = DummyTokenizer()

    def test_mask_deletion_matches_deletion_split(self):
        fb, _ = self.double()
        e_mask, root_vals = RTN.compute_mask_deletion_effects(fb, chunk=2)
        sp = DS.deletion_split(fb, chunk=2, per_layer=False)
        for root in ('concept', 'margin'):
            self.assertIn(root, e_mask)
            self.assertAlmostEqual(root_vals[root], sp['root_values'][root], places=5)
            ref = sp['effects'][root]['mask']
            err = float((e_mask[root] - ref).abs().max())
            self.assertLess(err, 1e-5, f'E_mask mismatch on {root}: {err}')

    def test_cached_orth_splice_matches_uncached_exact(self):
        fb, _ = self.double()
        G = IFP.PointGates(fb, fb.x0[None])
        R_ref, g_ref = OS._grad_x(
            lambda ff, GG, XX, root: OS.m6_orth_chain_root(ff, GG, XX, root=root, lam=1e-6),
            fb, G, fb.x0[None], 'concept',
        )
        with RTN.cached_orth_splice(fb, lam=1e-6, use_gpu=True):
            R_fast, g_fast = OS._grad_x(
                lambda ff, GG, XX, root: OS.m6_orth_chain_root(ff, GG, XX, root=root, lam=1e-6),
                fb, G, fb.x0[None], 'concept',
            )
        self.assertLess(float((R_ref - R_fast).abs().max()), 1e-5)
        self.assertLess(float((g_ref - g_fast).abs().max()), 1e-5)

    def test_compute_row_and_summary(self):
        fb, fb_m = self.double()
        rec = RTN.compute_test1000_nae_row(fb, fb_m, self.tok, lam=1e-6, check_tol=1e-4, chunk=2)
        self.assertTrue(rec['checks']['finite'])
        self.assertTrue(rec['checks']['e_del_finite'])
        self.assertTrue(rec['checks']['e_mask_finite'])
        self.assertLess(rec['checks']['max_fwd_err'], 1e-4)

        for root in ('concept', 'margin'):
            self.assertIn(root, rec['metrics'])
            self.assertEqual(set(rec['metrics'][root].keys()), set(RTN.METHOD_ORDER))

        rec.update(sample_id='s0', T=fb.T, has_concepts=True, seconds=dict(nae=0.1))
        # Also test graceful handling of a row without active concepts
        rec_noc = dict(rec)
        rec_noc['sample_id'] = 's1'
        rec_noc['has_concepts'] = False
        rec_noc['metrics'] = {'margin': rec['metrics']['margin']}

        sc = RTN.sanity_checks([rec, rec_noc])
        self.assertTrue(sc['passed'])
        S = RTN.summarize([rec, rec_noc])
        S.update(rows=2, seconds_per_row=0.1)
        md = RTN.evaluate_markdown(S)
        self.assertIn('M6_orth_zero', md)
        self.assertIn('AsymAttnLRP_orth_stream_mask', md)
        self.assertIn('NAE vs E_del', md)


if __name__ == '__main__':
    unittest.main()
