"""Unit tests for bert_imdb OP-SAE generalization compatibility, implicit P_A, and safety guards."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from sfc_alti import dataset_profile as P
from sfc_alti import imdb_compat as IC
from sfc_alti import orth_sae_attribution as OS
from sfc_alti import qk_feature_interactions as QFI
from sfc_alti import edge_localization_and_dyn_ablation as EL
from tests.helpers import fixture


class TestIMDBPipelineCompat(unittest.TestCase):
    def test_parameterized_paths_isolated_sst2_vs_imdb(self):
        sst2_root = P.topk_root('sst2', ROOT)
        imdb_root = P.topk_root('imdb', ROOT)
        self.assertNotEqual(sst2_root, imdb_root)
        self.assertTrue(str(sst2_root).endswith('bert_sst2'))
        self.assertTrue(str(imdb_root).endswith('bert_imdb'))
        # No-op for sst2 must not mutate dataset_adapter.STATE
        IC.activate_dataset('sst2')

    def test_sample_id_length_filter_and_dev_test_disjoint(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Create synthetic frozen eval_rows_official.json (all <= 200)
            eval_inc = [
                dict(sample_id=f'imdb:official_test:{i}', original_index=i, text=f'test review {i}',
                     text_hash=P.text_hash(f'test review {i}'), label=0, token_count=50 + i, role='test', source='imdb:test')
                for i in range(10)
            ]
            (base / 'eval_rows_official.json').write_text(json.dumps(dict(
                considered=20, n_included=10, n_skipped=10, included=eval_inc, skipped=[]
            )))
            # Create synthetic dev_pool.json strictly disjoint from test
            tok_dev = [
                dict(sample_id=f'imdb:token_dev:{i}', original_index=100 + i, text=f'dev text {i}',
                     text_hash=P.text_hash(f'dev text {i}'), label=i % 2, source='imdb:train')
                for i in range(64)
            ]
            conf = [
                dict(sample_id=f'imdb:confirmation:{i}', original_index=500 + i, text=f'conf text {i}',
                     text_hash=P.text_hash(f'conf text {i}'), label=i % 2, source='imdb:train')
                for i in range(128)
            ]
            (base / 'dev_pool.json').write_text(json.dumps(dict(token_dev=tok_dev, confirmation=conf, dev=[])))

            out_p, payload = IC.ensure_imdb_dev128(base, sae_set='topk_k64_x16', dev_run='imdb_dev128', n_rows=128)
            self.assertTrue(out_p.exists())
            self.assertEqual(len(payload['rows']), 128)
            dev_hashes = {r['text_hash'] for r in payload['rows']}
            test_hashes = {r['text_hash'] for r in eval_inc}
            self.assertEqual(len(dev_hashes & test_hashes), 0)

            align = IC.check_valid_alignment('imdb', base, eval_inc)
            self.assertTrue(align['aligned'])
            self.assertEqual(align['filtered_valid_size'], 10)
            self.assertEqual(align['excluded_over_length_count'], 10)

            # Over-length row must raise
            bad_inc = list(eval_inc)
            bad_inc[0] = dict(bad_inc[0], token_count=201)
            (base / 'eval_rows_official.json').write_text(json.dumps(dict(
                considered=20, n_included=10, n_skipped=10, included=bad_inc, skipped=[]
            )))
            with self.assertRaises(ValueError):
                IC.check_valid_alignment('imdb', base, bad_inc)

    def test_implicit_pa_matches_explicit_and_long_seq_512(self):
        torch.manual_seed(42)
        B, T, d, k = 1, 16, 64, 16
        D_a = torch.randn(B, T, d, k, dtype=torch.float32)
        v = torch.randn(B, T, d, dtype=torch.float32, requires_grad=True)
        lam = 1e-4

        # Explicit P_A @ v in float64 reference
        D64 = D_a.double()
        gram = D64.transpose(-1, -2) @ D64 + lam * torch.eye(k, dtype=torch.float64)
        P_exp = D64 @ torch.linalg.solve(gram, D64.transpose(-1, -2))
        ref = (P_exp @ v.detach().double().unsqueeze(-1)).squeeze(-1).float()

        got = OS.orth_project_implicit(D_a, v, lam=lam)
        err = float((got.detach() - ref).abs().max())
        self.assertLess(err, 1e-5)

        # Gradient w.r.t. v must equal P_A^T u = P_A u
        u = torch.randn_like(got)
        grad_v = torch.autograd.grad((got * u).sum(), v)[0]
        ref_grad = (P_exp @ u.double().unsqueeze(-1)).squeeze(-1).float()
        self.assertLess(float((grad_v - ref_grad).abs().max()), 1e-5)

        # Long sequence T=512, d=768, k=64 memory & finite test (never materializes [1, 512, 768, 768])
        D_long = torch.randn(1, 512, 768, 64, dtype=torch.float32)
        v_long = torch.randn(1, 512, 768, dtype=torch.float32)
        out_long = OS.orth_project_implicit(D_long, v_long, lam=1e-6)
        self.assertEqual(tuple(out_long.shape), (1, 512, 768))
        self.assertTrue(bool(torch.isfinite(out_long).all()))

    def test_edge_knockout_nan_protection_and_zero_exhausted(self):
        fb, _ = fixture()
        # Single edge knockout: row_exhausted_count == 0, finite outputs
        out1 = EL.run_with_edge_knockout(fb, [dict(layer=0, head=0, q_pos=0, k_pos=1)])
        self.assertEqual(out1['row_exhausted_count'], 0)
        self.assertTrue(torch.isfinite(torch.tensor(out1['margin'])))

        # Exhaust entire row (0, 0, q=0, all k): must NOT produce NaN and must increment row_exhausted_count
        all_k = [dict(layer=0, head=0, q_pos=0, k_pos=k) for k in range(fb.T)]
        out_exh = EL.run_with_edge_knockout(fb, all_k)
        self.assertEqual(out_exh['row_exhausted_count'], 1)
        self.assertTrue(torch.isfinite(torch.tensor(out_exh['margin'])))

    def test_qk_bilinear_and_shuffled_multiset_invariant(self):
        fb, _ = fixture()
        res = QFI.row_analysis_shuffled(fb, root='concept', lam=1e-6, top_edges=3, top_heads=2, top_pairs=4, ks=(1,), n_shuffle=3, n_rand=2, seed=42)
        self.assertTrue(res['checks']['finite'])
        self.assertLess(res['checks']['stage2_c_sum_err'], 1e-12)
        self.assertEqual(res['checks']['stage3_zero_delta_err'], 0.0)
        self.assertEqual(res['checks']['stage3_non_target_row_err'], 0.0)
        # Verify shuffled pairs preserve exact query & key multisets
        e0 = res['stage2']['edges'][0]
        top_p = e0['top_pairs'][:4]
        q_orig = sorted(int(p['q_idx']) for p in top_p)
        k_orig = sorted(int(p['k_idx']) for p in top_p)
        shuf = QFI._shuffled_pairs_from_top(top_p, seed=123)
        self.assertEqual(sorted(q for q, _ in shuf), q_orig)
        self.assertEqual(sorted(k for _, k in shuf), k_orig)


if __name__ == '__main__':
    unittest.main()
