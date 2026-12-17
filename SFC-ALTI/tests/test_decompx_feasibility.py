"""Unit tests for the OP-SAE + DecompX feasibility study package (CPU synthetic fixture).

Verifies:
  1. DecompX exact layerwise & final-logit additive conservation across all bias modes.
  2. Exact mathematical equivalence between forward DecompX and Equivalent Backward
     under bias_decomp_type in ('none', 'equal'), and divergence under 'absdot'.
  3. Strict distinction between SAE-Orth (P_A = U U^T) and OP-SAE (P_A^lam) and
     Oracle-SVD optimality (Oracle E_vector <= any rank-k subspace).
  4. Exact mathematical parity between Scheme A factored low-rank FFN propagation
     and dense FFN on projected contributions (no pseudo-acceleration).
  5. Theoretical complexity & breakeven length monotonicity and positive FLOPs.
  6. Matrix-free power iteration for composite spectral norm vs explicit tiny Jacobian SVD.
  7. Reserved FiniteDiffOVQKInterface exact identity Delta O == P_bar Delta V + Delta P V_bar.
"""
from __future__ import annotations

import unittest

import torch

from sfc_alti.config import load_config, setup_environment
from sfc_alti.data_loader import fixture_data
from sfc_alti.model_loader import encode, load_model
from sfc_alti.topk_sae import TopKSAE
from sfc_alti.decompx_feasibility.complexity_and_profiler import (
    compute_theoretical_complexity,
    estimate_breakeven_length,
)
from sfc_alti.decompx_feasibility.compression_analysis import evaluate_layer_compression
from sfc_alti.decompx_feasibility.decompx_core import (
    DecompXConfig,
    allocate_bias_vectors,
    decompx_equivalent_backward,
    FiniteDiffOVQKInterface,
    check_backward_equivalence,
    decompx_forward,
)
from sfc_alti.decompx_feasibility.lowrank_propagation import (
    analyze_hook_to_hook_complexity,
    dense_ffn_decomp_step,
    lowrank_input_ffn_decomp_step,
    verify_lowrank_ffn_equivalence,
)
from sfc_alti.decompx_feasibility.metrics_and_eval import (
    compute_aopc,
    compute_comp_suff_single,
    compute_nae,
    compute_spearman,
    paired_noninferiority_ci,
)
from sfc_alti.decompx_feasibility.orth_diagnosis import (
    _apply_linear_stack,
    _collect_frozen_clean_gates,
    composite_spectral_norm_power_iter,
    diagnose_multilayer_propagation,
)
from sfc_alti.decompx_feasibility.sae_subspace import (
    _orthonormal_basis_qr,
    build_subspace_operator,
    verify_sae_hook_alignment,
)


def _tiny_fixture():
    setup_environment()
    torch.set_num_threads(2)
    cfg = load_config(overrides={"device": "cpu"})
    model, tokenizer, metadata = load_model(cfg)
    row = fixture_data(cfg)["validation"][0]
    batch = encode(tokenizer, row["text"], cfg, "cpu")
    d = model.config.hidden_size
    L = model.config.num_hidden_layers
    saes = {}
    for l in range(L):
        torch.manual_seed(100 + l)
        sae = TopKSAE(activation_dim=d, dict_size=d * 4, k=8).eval().requires_grad_(False)
        sae.fold_scale()
        saes[l] = sae
    return cfg, model, tokenizer, metadata, batch, saes


class TestDecompXFeasibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.model, cls.tokenizer, cls.metadata, cls.batch, cls.saes = _tiny_fixture()

    def test_01_decompx_conservation_all_bias_modes(self):
        for mode in ("absdot", "norm", "equal", "none"):
            res = decompx_forward(self.model, self.batch, DecompXConfig(bias_decomp_type=mode))
            self.assertLess(res.final_logit_recon_error, 1e-4, f"mode={mode}")
            for l, err in res.layer_recon_errors.items():
                self.assertLess(err, 1e-4, f"mode={mode} layer={l}")
            for l, err in res.hook_recon_errors.items():
                self.assertLess(err, 1e-4, f"mode={mode} hook={l}")

    def test_02_backward_equivalence_audit(self):
        audit = check_backward_equivalence(self.model, self.batch, root="margin", atol=1e-4)
        self.assertTrue(audit["modes"]["none"]["exact_equivalent"])
        self.assertTrue(audit["modes"]["uniform"]["exact_equivalent"])
        self.assertFalse(audit["modes"]["absdot_vs_backward_none"]["exact_equivalent"])

    def test_03_hook_alignment_verification(self):
        info = verify_sae_hook_alignment(self.model)
        self.assertTrue(info["is_ffn_input"])
        self.assertFalse(info["is_ffn_output"])
        self.assertEqual(len(info["hook_module_paths"]), self.model.config.num_hidden_layers)

    def test_04_compression_and_oracle_lower_bound(self):
        dx = decompx_forward(
            self.model, self.batch,
            DecompXConfig(bias_decomp_type="absdot", record_layers=(0,), record_hook_contributions=True),
        )
        C0 = dx.hook_contributions[0]
        h0 = dx.hook_hiddens[0]
        d = h0.shape[-1]
        g_fake = torch.randn_like(h0)
        pca_basis = torch.eye(d)[:, :8]
        res = evaluate_layer_compression(
            layer_idx=0, C=C0, h_clean=h0, sae=self.saes[0], rank=8,
            g_target=g_fake, pca_basis=pca_basis, lam=1e-2,
            input_ids=self.batch["input_ids"][0].tolist(), tokenizer=self.tokenizer,
        )
        # Dense has zero error; Oracle-SVD has <= error of every orthogonal rank-8 subspace
        self.assertLess(res["Dense"]["E_vector"], 1e-6)
        oracle_err = res["Oracle-SVD"]["E_vector"]
        for m in ("PCA", "RandomOrth", "TopK-Neuron", "SAE-Orth", "OP-SAE"):
            self.assertLessEqual(oracle_err, res[m]["E_vector"] + 1e-5, f"Oracle beaten by {m}")
        # With lam=1e-2, OP-SAE regularized shrinkage differs measurably from strict SAE-Orth
        self.assertNotAlmostEqual(res["SAE-Orth"]["E_vector"], res["OP-SAE"]["E_vector"], places=5)

    def test_05_scheme_a_lowrank_ffn_exact_parity(self):
        dx = decompx_forward(
            self.model, self.batch,
            DecompXConfig(bias_decomp_type="none", record_layers=(0,), record_hook_contributions=True),
        )
        layer0 = self.model.bert.encoder.layer[0]
        op = build_subspace_operator("OP-SAE", dx.hook_hiddens[0], rank=8, sae=self.saes[0], lam=1e-6)
        for bt in ("none", "uniform", "equal", "absdot", "norm"):
            chk = verify_lowrank_ffn_equivalence(
                layer0, dx.hook_contributions[0], dx.hook_biases[0], dx.hook_hiddens[0],
                op, bias_decomp_type=bt, atol=1e-4,
            )
            self.assertTrue(chk["passed"], f"Scheme A parity failed for {bt}: {chk}")

    def test_06_complexity_and_breakeven_formulas(self):
        c64 = compute_theoretical_complexity(T=20, d=768, m=3072, k=64, M_sae=12288)
        c512 = compute_theoretical_complexity(T=512, d=768, m=3072, k=64, M_sae=12288)
        self.assertGreater(
            c512["theoretical_speedups"]["ffn_only_op_sae_full_overhead"],
            c64["theoretical_speedups"]["ffn_only_op_sae_full_overhead"],
        )
        be = estimate_breakeven_length(d=768, m=3072, k=64, M_sae=12288)
        self.assertIsNotNone(be["breakeven_T_ffn_only"])
        sb = analyze_hook_to_hook_complexity(T=128, d=768, m=3072, k=64)
        self.assertGreater(sb["dense_full_layer_flops"], 0)

    def test_07_multilayer_orth_diagnosis_and_power_iter(self):
        diag = diagnose_multilayer_propagation(
            model=self.model, batch=self.batch, saes=self.saes, rank=8, lam=1e-6,
            depths=(1, 2), methods=("Dense-DecompX", "SAE-DecompX", "SAE-Orth-DecompX", "OP-SAE-DecompX"),
            power_iters=8,
        )
        self.assertIn("OP-SAE-DecompX", diag["methods"])
        smax = diag["methods"]["OP-SAE-DecompX"]["spectral_by_depth"][2]["sigma_max"]
        self.assertGreater(smax, 0.0)
        self.assertLess(diag["methods"]["Dense-DecompX"]["final_margin_rel_error"], 1e-6)

    def test_08_metrics_and_reserved_ovqk_interface(self):
        ids = self.batch["input_ids"][0].tolist()
        dx = decompx_forward(self.model, self.batch)
        cs = compute_comp_suff_single(
            self.model, ids, dx.margin_scores.tolist(), dx.target_class
        )
        self.assertIn("comp", cs["metrics"])
        self.assertIn("suff", cs["metrics"])
        self.assertIn("aopc", cs["metrics"])
        self.assertAlmostEqual(compute_spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(compute_nae([1.0, 2.0], [1.0, 2.0]), 0.0, places=6)
        ni = paired_noninferiority_ci([0.5, 0.51, 0.49], [0.5, 0.5, 0.5], margin=0.02, higher_is_better=True)
        self.assertTrue(ni["non_inferiority_passed"])

        # Finite-difference OV+QK identity check
        P = torch.softmax(torch.randn(2, 4, 4), dim=-1)
        P2 = torch.softmax(torch.randn(2, 4, 4), dim=-1)
        V = torch.randn(2, 4, 8)
        V2 = torch.randn(2, 4, 8)
        fd = FiniteDiffOVQKInterface.decompose_attention_delta(P, P2, V, V2)
        self.assertLess(float(fd["identity_err"].item()), 1e-5)


    def test_official_bias_allocation_and_fixed_uniform_are_distinct(self):
        C = torch.tensor([[[1., 0.], [0., 0.]]], dtype=torch.float64)
        b = torch.tensor([0., 1.], dtype=C.dtype)
        rem = torch.zeros(1, 2, dtype=C.dtype)
        absdot, _ = allocate_bias_vectors(C, b, rem, "absdot")
        equal, _ = allocate_bias_vectors(C, b, rem, "equal")
        uniform, _ = allocate_bias_vectors(C, b, rem, "uniform")
        torch.testing.assert_close(absdot, C, atol=0, rtol=0)
        torch.testing.assert_close(equal[0, 1], C[0, 1], atol=0, rtol=0)
        torch.testing.assert_close(equal[0, 0], C[0, 0] + b, atol=2e-12, rtol=0)
        torch.testing.assert_close(uniform, C + b / 2, atol=0, rtol=0)

    def test_no_bias_scalar_and_batch_contract(self):
        for fn in (decompx_forward, decompx_equivalent_backward):
            padded = {key: value.clone() for key, value in self.batch.items()}
            padded["attention_mask"][0, -1] = 0
            with self.assertRaises(ValueError):
                fn(self.model, padded)
            with self.assertRaises(ValueError):
                fn(self.model, {key: value.repeat(2, 1) for key, value in self.batch.items()})
        with torch.no_grad():
            bias = self.model.classifier.bias
            saved = bias.clone()
            bias.copy_(torch.tensor([0.9, 0.3]))
        try:
            base = decompx_forward(self.model, self.batch, DecompXConfig(bias_decomp_type="none", include_biases=False))
            bwd = decompx_equivalent_backward(self.model, self.batch, include_biases=False, root="logit")
            self.assertAlmostEqual(bwd["scalar_out"], float(base.logits_reconstructed[base.target_class]), places=6)
            torch.testing.assert_close(bwd["scores"], base.logit_scores, atol=1e-6, rtol=0)
        finally:
            with torch.no_grad():
                bias.copy_(saved)

    def test_deficient_strict_projection_and_rank_guard(self):
        D = torch.tensor([[[1., 1.], [2., 2.], [0., 0.]]], dtype=torch.float64)
        U = _orthonormal_basis_qr(D)
        P = U @ U.mT
        torch.testing.assert_close(P, D @ torch.linalg.pinv(D), atol=1e-12, rtol=0)
        torch.testing.assert_close(P @ P, P, atol=1e-12, rtol=0)
        x = torch.randn(3, self.model.config.hidden_size)
        with self.assertRaisesRegex(ValueError, "TopK"):
            build_subspace_operator("OP-SAE", x, rank=4, sae=self.saes[0])

    def test_tiled_dense_and_lowrank_keep_correct_aggregate(self):
        dx = decompx_forward(self.model, self.batch, DecompXConfig(record_layers=(0,)))
        h, b, contributions = dx.hook_hiddens[0], dx.hook_biases[0], dx.hook_contributions[0]
        layer = self.model.bert.encoder.layer[0]
        ds = [dense_ffn_decomp_step(layer, contributions, b, h, "absdot", source_chunk=chunk)
              for chunk in (None, 2)]
        torch.testing.assert_close(ds[0][0], ds[1][0], atol=1e-6, rtol=1e-6)
        op = build_subspace_operator("OP-SAE", h, rank=8, sae=self.saes[0])
        c_out, b_out, expected, _ = lowrank_input_ffn_decomp_step(layer, contributions, b, h, op, "absdot")
        torch.testing.assert_close(c_out.sum(1) + b_out, expected, atol=1e-6, rtol=1e-6)

    def test_composite_spectrum_against_explicit_svd(self):
        batch = {k: v[:, :3] for k, v in self.batch.items()}
        with torch.no_grad():
            x0 = self.model.bert.embeddings(input_ids=batch["input_ids"])[0]
            clean = _collect_frozen_clean_gates(self.model, x0, 2)
            ops = {l: build_subspace_operator("OP-SAE", clean["h"][l], 8, self.saes[l]) for l in range(2)}
            eye = torch.eye(x0.numel())
            explicit = torch.stack([_apply_linear_stack(self.model, e.reshape_as(x0), clean, ops, 2).flatten()
                                    for e in eye], dim=1)
            exact = float(torch.linalg.svdvals(explicit)[0])
        iterative = composite_spectral_norm_power_iter(self.model, batch, ops, 2, n_iters=100)
        self.assertAlmostEqual(iterative["sigma_max"], exact, places=4)

    def test_metrics_reject_nonfinite_and_undefined_nae(self):
        with self.assertRaises(ValueError):
            compute_spearman([1.0, float("nan"), 2.0], [1.0, 3.0, 2.0])
        self.assertIsNone(compute_nae([1.0, 0.0], [0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
