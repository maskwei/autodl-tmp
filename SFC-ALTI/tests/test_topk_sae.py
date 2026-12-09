"""TopK SAE: interface, exact L0, scale folding, save/load, and that training learns
synthetic sparse data.  CPU only, no BERT.  Run from SFC-ALTI/:
    python -m unittest tests.test_topk_sae -v
"""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path
import torch
from sfc_alti.topk_sae import TopKSAE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class TestTopKSAE(unittest.TestCase):
    def test_interface_and_l0(self):
        torch.manual_seed(0)
        sae = TopKSAE(16, 64, 5)
        sae.input_scale.fill_(3.)
        x = torch.randn(2, 7, 16)
        z = sae.encode(x)
        self.assertEqual(z.shape, (2, 7, 64))
        self.assertTrue(bool(((z > 0).sum(-1) <= 5).all()))
        self.assertTrue(bool((z >= 0).all()))
        r, f = sae(x, output_features=True)
        self.assertTrue(torch.equal(f, z))
        self.assertTrue(torch.allclose(r, sae.decode(z)))
        self.assertTrue(torch.allclose(sae.decode(z) * 3., sae.decode_scaled(z), atol=1e-6))
        self.assertTrue(torch.allclose(sae.decoder.weight.norm(dim=0), torch.ones(64), atol=1e-5))

    def test_fold_scale_is_exact_and_raw_space(self):
        torch.manual_seed(3)
        sae = TopKSAE(16, 64, 6); sae.input_scale.fill_(2.7)
        with torch.no_grad():
            sae.b_dec.normal_(); sae.encoder.bias.normal_(0, .1)
        x = torch.randn(9, 16) * 3
        z0, r0 = sae.encode(x), sae(x)
        sae.fold_scale()
        self.assertEqual(float(sae.input_scale), 1.)
        self.assertTrue(torch.allclose(sae.encode(x), z0, atol=1e-5))
        self.assertTrue(torch.allclose(sae(x), r0, atol=1e-5))
        z = sae.encode(x)
        self.assertTrue(torch.allclose(sae.decode(z), sae.decoder(z) + sae.b_dec, atol=1e-6))

    def test_radial_grad_removal_records_no_graph(self):
        torch.manual_seed(4)
        sae = TopKSAE(8, 32, 3)
        x = torch.randn(16, 8)
        (sae(x) - x).square().sum().backward()
        sae.remove_parallel_decoder_grad()
        g, w = sae.decoder.weight.grad, sae.decoder.weight
        self.assertIsNone(g.grad_fn)
        self.assertFalse(g.requires_grad)
        self.assertTrue(torch.allclose((g * w).sum(0), torch.zeros(32), atol=1e-5))

    def test_gradient_flows_through_selected(self):
        sae = TopKSAE(8, 32, 3).requires_grad_(False)
        x = torch.randn(1, 4, 8, requires_grad=True)
        sae.encode(x).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum()), 0.)

    def test_payload_roundtrip(self):
        torch.manual_seed(1)
        sae = TopKSAE(8, 32, 3); sae.input_scale.fill_(2.5)
        with tempfile.TemporaryDirectory() as d:
            torch.save(sae.payload(), Path(d) / 'sae.pt')
            p = torch.load(Path(d) / 'sae.pt', weights_only=True)
        again = TopKSAE(p['activation_dim'], p['dict_size'], p['k']); again.load_state_dict(p['state_dict'])
        x = torch.randn(5, 8)
        self.assertTrue(torch.equal(sae(x), again(x)))
        self.assertEqual(int(again.k), 3); self.assertAlmostEqual(float(again.input_scale), 2.5)

    def test_training_learns_sparse_data(self):
        from train_topk_sae import train_one
        torch.manual_seed(2)
        d, atoms, n = 24, 48, 6000
        D = torch.randn(atoms, d); D /= D.norm(dim=1, keepdim=True)
        idx = torch.stack([torch.randperm(atoms)[:3] for _ in range(n)])
        coef = torch.rand(n, 3) * 2 + .5
        X = (coef[..., None] * D[idx]).sum(1) * 4 + 1.
        args = argparse.Namespace(seed=0, lr=3e-3, epochs=15, batch_size=256, warmup=20, aux_k=0, aux_alpha=1 / 32,
                                  dead_tokens=20000, alive_tokens=6000, log_every=100)
        sae, logs, info = train_one(X[:5000].half(), X[5000:], 0, 4, 96, args, 'cpu', lambda *_: None)
        self.assertGreater(logs[-1]['val_ve'], logs[0]['val_ve'])
        self.assertGreater(logs[-1]['val_ve'], .5)
        self.assertLessEqual(logs[-1]['val_l0'], 4 + 1e-6)
        self.assertGreater(info['input_scale'], 0)


if __name__ == '__main__':
    unittest.main()
