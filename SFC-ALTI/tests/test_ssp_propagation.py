"""Comprehensive automated unit & regression test suite for SSP Phase 2 (Section 23, Categories A–F).

All tests use isolated temporary directories or synthetic/fixture models and never touch
`results/ssp_feasibility_v1/` or `results/ssp_propagation_v2/research/`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from sfc_alti.ssp_feasibility.representations import (
    FEATURE_ID_ERROR,
    PLAYER_TYPE_ERROR,
    PLAYER_TYPE_FEATURE,
    PlayerSet,
)
from sfc_alti.ssp_propagation.config import (
    METHOD_A_DENSE,
    METHOD_A_SAE,
    METHOD_B1_DENSE,
    METHOD_B1_SAE,
    METHOD_B2_DENSE,
    METHOD_B2_ID_DENSE,
    METHOD_B2_ID_SAE,
    METHOD_B2_SAE,
    SSP2_SCHEMA_VERSION,
    load_ssp2_config,
    resolve_ssp2_execution_params,
    sanitize_json_strict,
)
from sfc_alti.ssp_propagation.evaluation import (
    compare_b2_vs_b1_same_space,
    evaluate_phase2_decision_criteria,
)
from sfc_alti.ssp_propagation.exact import (
    build_real_small_game_players,
    exact_shapley_scalar,
    exact_shapley_vector,
    run_small_game_mc_calibration,
    run_synthetic_exact_calibration_suite,
)
from sfc_alti.ssp_propagation.intermediate import (
    DenseIntermediateTarget,
    IdentityIntermediateTarget,
    SAEIntermediateTarget,
)
from sfc_alti.ssp_propagation.local_games import (
    build_ssp2_player_bundle,
    build_top_layer_player_records,
    compute_fixed_class_margin,
    forward_l10_to_l11_cls,
    forward_tail_from_last_hook_cls,
    get_bert_extended_attention_mask,
    run_streaming_permutation_shapley,
)
from sfc_alti.ssp_propagation.persistence import (
    SSP2RunStore,
    new_attempt_id,
    read_json_strict,
    run_directory_lock,
    safe_task_key,
    write_json_atomic_strict,
)
from sfc_alti.ssp_propagation.propagation import (
    compute_explicit_edge_matrix_propagation,
    run_direct_B1,
    run_propagated_B2,
    run_top_layer_A,
)
from sfc_alti.ssp_propagation.reporting import build_single_run_snapshot
from sfc_alti.ssp_propagation.stability import (
    compute_cross_seed_stability,
    paired_sentence_bootstrap,
    paired_speedup_summary,
    safe_cosine,
    safe_spearman,
    safe_topk_overlap,
    symmetric_relative_l1,
)
from sfc_alti.topk_sae import TopKSAE


def _make_identity_sae(d: int) -> TopKSAE:
    """Construct an exact identity TopKSAE (k=d, dict_size=d, W_enc=W_dec=I, b=0, scale=1) for non-negative inputs."""
    sae = TopKSAE(activation_dim=d, dict_size=d, k=d)
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.eye(d))
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(torch.eye(d))
        sae.b_dec.zero_()
        sae.input_scale.fill_(1.0)
    return sae.eval().requires_grad_(False)


def _make_full_compat_exec_spec(
    *,
    seed_A: int = 1043,
    seed_inner: int = 42,
    M_A: int = 64,
    M_inner: int = 32,
    budget_mode: str = "post_hoc_cold_classification",
    batch_size: int = 128,
    model_fingerprint: str = "mf1",
    env_fp: str = "env1",
) -> dict:
    """Build a complete execution_spec matching `build_ssp2_execution_spec()` for strict R4-05 compatibility tests."""
    return {
        "algorithm_version": "ssp2_scalarized_v1",
        "code_sha256": "c1",
        "test_sha256": "t1",
        "model_fingerprint": model_fingerprint,
        "sae_checkpoint_hashes": {"10": "h10", "11": "h11"},
        "environment_fingerprint_sha256": env_fp,
        "tolerances": {"synthetic_fp64_atol": 1e-8, "synthetic_fp64_rtol": 1e-8, "real_fp32_atol": 1e-4, "real_fp32_rtol": 1e-4},
        "effective_params": {
            "sae_set": "topk_k64_x16",
            "sae_hook": "attention_output_ln",
            "source_layer": 10,
            "intermediate_layer": 11,
            "compute_dtype": "float32",
            "use_cls_query_opt": False,
            "reference_strategy": "mask",
            "antithetic": False,
            "near_zero_denominator_threshold": 1e-5,
            "dummy_player_tol": 1e-6,
            "zero_delta_approx_threshold": None,
            "batch_size": int(batch_size),
            "oom_fallback_batch_sizes": [128, 64, 32, 16, 8, 4, 2, 1],
            "timeout_per_method_sample_sec": 60.0,
            "budget_mode": str(budget_mode),
            "first_perm_hard_abort_multiplier": 3.0,
            "collect_full_diagnostics": True,
            "interventions_config": {"seed": 1042, "max_subsets_per_sample": 32, "max_singletons": 8, "joint_target_ratios": [0.1, 0.25, 0.5]},
            "M_A": int(M_A),
            "M_inner": int(M_inner),
            "seed_A": int(seed_A),
            "seed_inner": int(seed_inner),
        },
    }


def _make_fixture_bert(num_layers: int = 3, hidden_size: int = 16, num_heads: int = 2):
    """Build a tiny deterministic HuggingFace-compatible BERT classifier on CPU for fast unit testing."""
    from transformers import BertConfig, BertForSequenceClassification

    torch.manual_seed(1234)
    cfg = BertConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=32,
        type_vocab_size=2,
        num_labels=2,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = BertForSequenceClassification(cfg).eval().requires_grad_(False)
    return model


class TestSSPPropagationPhase2(unittest.TestCase):
    # =========================================================================
    # Category A: Mathematical Correctness
    # =========================================================================

    def test_01_synthetic_exact_10_cases_fp64(self):
        res = run_synthetic_exact_calibration_suite(atol=1e-8, rtol=1e-8)
        self.assertEqual(res["num_cases"], 10)
        self.assertTrue(res["all_passed"], f"Failed synthetic cases: {res['cases']}")

    def test_02_nested_permutation_prefixes_and_telescoping(self):
        torch.manual_seed(7)
        h_ref = torch.zeros((1, 6), dtype=torch.float64)
        h_orig = torch.tensor([[1.0, -2.0, 0.5, 3.0, -1.5, 2.0]], dtype=torch.float64)
        bundle = build_ssp2_player_bundle("Dense", layer=0, cls_only=True, h_orig=h_orig, h_ref=h_ref, target_positions=[0])

        def _val(h_b: torch.Tensor) -> torch.Tensor:
            x = h_b[:, 0, :]
            return 2.0 * x[:, 0] + x[:, 1] * x[:, 2] - 0.5 * (x[:, 3] ** 2) + x[:, 4] + 0.3 * x[:, 5]

        r4 = run_streaming_permutation_shapley(bundle.player_set, _val, num_permutations=4, seed=42, batch_size=3, timeout_sec=None)
        r8 = run_streaming_permutation_shapley(bundle.player_set, _val, num_permutations=8, seed=42, batch_size=3, timeout_sec=None)
        self.assertEqual(r4.completed_permutations, 4)
        self.assertEqual(r8.completed_permutations, 8)
        self.assertLessEqual(r4.max_perm_telescoping_error, 1e-10)
        self.assertLessEqual(r8.max_perm_telescoping_error, 1e-10)
        self.assertAlmostEqual(r4.conservation_error, 0.0, places=10)
        # First 4 permutation sums in r8 must match r4 exactly (nested prefixes)
        np.testing.assert_allclose(r4.per_permutation_sums, r8.per_permutation_sums[:4], atol=1e-12)

    def test_03_explicit_edge_matrix_equals_scalarized_exact_and_mc(self):
        torch.manual_seed(11)
        d = 6
        sae11 = TopKSAE(activation_dim=d, dict_size=12, k=4).eval().requires_grad_(False)
        with torch.no_grad():
            sae11.input_scale.fill_(1.5)
            sae11.b_dec.uniform_(-0.1, 0.1)

        h_ref = torch.zeros((1, d), dtype=torch.float64)
        h_orig = torch.tensor([[0.6, -0.4, 0.9, 0.2, -0.7, 0.5]], dtype=torch.float64)
        bundle = build_ssp2_player_bundle("Dense", layer=10, cls_only=True, h_orig=h_orig, h_ref=h_ref, target_positions=[0])
        W = torch.randn((d, d), dtype=torch.float64)

        def _fwd_z(h_b: torch.Tensor) -> torch.Tensor:
            return torch.tanh(h_b[:, 0, :] @ W).to(torch.float32)

        z_ref = _fwd_z(h_ref.unsqueeze(0))[0]
        z_orig = _fwd_z(h_orig.unsqueeze(0))[0]
        top_bundle = build_ssp2_player_bundle("SAE", layer=11, cls_only=True, h_orig=z_orig.unsqueeze(0), h_ref=z_ref.unsqueeze(0), target_positions=[0], sae=sae11)
        n_top = top_bundle.player_set.num_players
        rng = np.random.default_rng(99)
        fake_phi = torch.from_numpy(rng.normal(size=n_top))
        top_recs = build_top_layer_player_records(top_bundle, fake_phi, None, None)

        target = SAEIntermediateTarget(sae11, z_orig, z_ref, top_recs, collect_full_diagnostics=False)
        eq_exact = compute_explicit_edge_matrix_propagation(bundle.player_set, _fwd_z, target, mode="exact", max_exact_players=8)
        self.assertLessEqual(eq_exact["max_abs_error"], 1e-8)

        eq_mc = compute_explicit_edge_matrix_propagation(bundle.player_set, _fwd_z, target, mode="mc", num_permutations=6, seed=42)
        self.assertLessEqual(eq_mc["max_abs_error"], 1e-8)

    def test_04_identity_intermediate_matches_b1_exact(self):
        model = _make_fixture_bert(num_layers=3, hidden_size=12, num_heads=2)
        input_ids = torch.tensor([[1, 5, 8, 12, 2]], dtype=torch.long)
        ref_ids = torch.tensor([[1, 3, 3, 3, 2]], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        from sfc_alti.ssp_propagation.local_games import capture_dual_layer_activations

        cap = capture_dual_layer_activations(model, {"input_ids": input_ids, "attention_mask": mask}, {"input_ids": ref_ids, "attention_mask": mask}, layers=[1, 2])
        b1 = run_direct_B1(
            method_id=METHOD_B1_DENSE,
            model=model,
            capture=cap,
            valid_positions=[0, 1, 2, 3, 4],
            cls_position=0,
            sep_position=4,
            sae_source=None,
            source_layer=1,
            intermediate_layer=2,
            M_inner=4,
            seed_inner=42,
            batch_size=16,
            timeout_sec=None,
        )
        b2_id = run_propagated_B2(
            method_id=METHOD_B2_ID_DENSE,
            model=model,
            capture=cap,
            valid_positions=[0, 1, 2, 3, 4],
            cls_position=0,
            sep_position=4,
            sae_source=None,
            sae_intermediate=None,
            source_layer=1,
            intermediate_layer=2,
            M_inner=4,
            seed_inner=42,
            batch_size=16,
            timeout_sec=None,
            precomputed_bundle=b1.bundle,
        )
        self.assertIsNotNone(b1.shapley.phi)
        self.assertIsNotNone(b2_id.shapley.phi)
        max_diff = float((b1.shapley.phi - b2_id.shapley.phi).abs().max().item())
        self.assertLessEqual(max_diff, 1e-5)

    # =========================================================================
    # Category B: SAE & Propagation Edge Cases
    # =========================================================================

    def test_05_sae_dual_support_overlap_and_exact_zero_delta(self):
        d = 6
        sae = _make_identity_sae(d)
        # Feature 0: equal nonzero at orig & ref => Delta_a == 0 (excluded as Dummy Player)
        # Feature 1: active only at orig; Feature 2: active only at ref; Features 3..5: both 0
        h_orig = torch.tensor([[2.0, 3.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        h_ref = torch.tensor([[2.0, 0.0, 1.5, 0.0, 0.0, 0.0]], dtype=torch.float32)
        bundle = build_ssp2_player_bundle("SAE", layer=10, cls_only=True, h_orig=h_orig, h_ref=h_ref, target_positions=[0], sae=sae)
        fids = bundle.player_set.feature_ids.tolist()
        self.assertEqual(sorted(fids), [1, 2])
        self.assertEqual(bundle.support_stats["number_of_feature_players"], 2)
        self.assertEqual(bundle.support_stats["number_of_error_players"], 0)

    def test_06_transient_activation_and_endpoint_equal_interior_change(self):
        d = 4
        sae = _make_identity_sae(d)
        # Endpoints: feat 0 changes (0 -> 2), feat 1 equal nonzero (1 -> 1), feat 2 inactive (0 -> 0)
        z_ref = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        z_orig = torch.tensor([2.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        top_recs = [{"player_type": PLAYER_TYPE_FEATURE, "feature_id": 0, "shapley_value": 1.5}]
        target = SAEIntermediateTarget(sae, z_orig, z_ref, top_recs, collect_full_diagnostics=True)

        # Interior coalition activates transient feat 2=3.0 AND perturbs endpoint-equal feat 1=4.0
        z_mid = torch.tensor([[1.0, 4.0, 3.0, 0.0]], dtype=torch.float32)
        g_val = target.evaluate_from_z(z_mid)
        self.assertAlmostEqual(float(g_val[0].item()), 0.75, places=6)
        td = target.get_diagnostics()["transient_activations"]
        self.assertEqual(td["states_with_transient"], 1)
        self.assertEqual(td["transient_feature_count_max"], 1)
        self.assertGreater(td["transient_activation_l1_max"], 2.9)
        self.assertEqual(td["endpoint_equal_but_interior_changed_count_max"], 1)

    def test_07_vector_residual_projection_orthogonal_and_zero_error(self):
        d = 4
        sae = TopKSAE(activation_dim=d, dict_size=4, k=1).eval().requires_grad_(False)
        with torch.no_grad():
            sae.encoder.weight.copy_(torch.eye(d))
            sae.encoder.bias.zero_()
            sae.decoder.weight.copy_(torch.eye(d))
            sae.b_dec.zero_()
            sae.input_scale.fill_(1.0)

        # TopK k=1 keeps dim 0; dims 1..3 go into reconstruction residual e
        z_ref = torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        z_orig = torch.tensor([4.0, 2.0, 0.0, 0.0], dtype=torch.float32)  # Delta_e = [0, 2, 0, 0]
        top_recs = [
            {"player_type": PLAYER_TYPE_FEATURE, "feature_id": 0, "shapley_value": 1.0},
            {"player_type": PLAYER_TYPE_ERROR, "feature_id": FEATURE_ID_ERROR, "shapley_value": 0.5},
        ]
        target = SAEIntermediateTarget(sae, z_orig, z_ref, top_recs, collect_full_diagnostics=True)
        # Interior state z_mid = [3.0, 1.0, 2.0, 0.0] with k=1:
        # a(S) = [3, 0, 0, 0], e(S) = [0, 1, 2, 0]
        # => b_0 = (3 - 2) / 2 = 0.5, b_e = <[0,1,2,0], [0,2,0,0]> / 4 = 0.5
        # => g_mid = 0.5 * 1.0 + 0.5 * 0.5 = 0.75
        # => orthogonal remainder r_orth = [0,1,2,0] - 0.5*[0,2,0,0] = [0,0,2,0], norm = 2.0
        z_mid = torch.tensor([[3.0, 1.0, 2.0, 0.0]], dtype=torch.float32)
        g_mid = target.evaluate_from_z(z_mid)
        self.assertAlmostEqual(float(g_mid[0].item()), 0.5 * 1.0 + 0.5 * 0.5, places=6)
        rd = target.get_diagnostics()["residual_projection"]
        self.assertAlmostEqual(rd["delta_e_norm"], 2.0, places=6)
        self.assertAlmostEqual(rd["orthogonal_residual_norm_max"], 2.0, places=5)

        # Zero residual vector case with nonzero error R => recorded in unassigned_mass, NOT NaN
        z_orig_zero_e = torch.tensor([4.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        target_ze = SAEIntermediateTarget(sae, z_orig_zero_e, z_ref, top_recs, collect_full_diagnostics=True)
        sd = target_ze.get_diagnostics()["small_denominator"]
        self.assertTrue(sd["zero_delta_dummy_violation"])
        self.assertAlmostEqual(sd["unassigned_absolute_mass"], 0.5, places=6)

    def test_08_small_denominator_cancellation_and_empty_player_set(self):
        z_ref = torch.tensor([0.0, 0.0], dtype=torch.float32)
        z_orig = torch.tensor([1e-6, 1.0], dtype=torch.float32)
        top_recs = [
            {"player_type": PLAYER_TYPE_FEATURE, "feature_id": 0, "shapley_value": 10.0},
            {"player_type": PLAYER_TYPE_FEATURE, "feature_id": 1, "shapley_value": -9.9},
        ]
        target = DenseIntermediateTarget(z_orig, z_ref, top_recs, near_zero_threshold=1e-5, collect_full_diagnostics=True)
        g = target.evaluate_from_z(torch.stack([z_ref, z_orig], dim=0))
        self.assertAlmostEqual(float(g[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(g[1].item()), 0.1, places=5)
        sd = target.get_diagnostics()["small_denominator"]
        self.assertEqual(sd["near_zero_denominator_count"], 1)
        self.assertGreater(sd["cancellation_ratio"], 10.0)

        # Empty player set (h_orig == h_ref)
        b_empty = build_ssp2_player_bundle("Dense", layer=10, cls_only=True, h_orig=z_ref.unsqueeze(0), h_ref=z_ref.unsqueeze(0), target_positions=[0])
        self.assertEqual(b_empty.player_set.num_players, 0)
        res_empty = run_streaming_permutation_shapley(b_empty.player_set, lambda hb: hb[:, 0, 0], num_permutations=4, seed=42, timeout_sec=None)
        self.assertEqual(res_empty.shapley_sum, 0.0)
        self.assertEqual(res_empty.conservation_error, 0.0)

    # =========================================================================
    # Category C: Dense vs SAE Consistency & Isolation
    # =========================================================================

    def test_09_identity_sae_matches_dense_and_forbids_cross_space_feature_compare(self):
        d = 6
        sae = _make_identity_sae(d)
        z_ref = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
        z_orig = torch.tensor([1.5, 2.0, 0.8, 1.2, 2.5, 1.0], dtype=torch.float32)
        top_recs = [{"player_type": PLAYER_TYPE_FEATURE, "feature_id": i, "shapley_value": 0.2 * (i + 1)} for i in range(d)]

        t_dense = DenseIntermediateTarget(z_orig, z_ref, top_recs, collect_full_diagnostics=False)
        t_sae = SAEIntermediateTarget(sae, z_orig, z_ref, top_recs, collect_full_diagnostics=False)
        z_test = torch.rand((8, d), dtype=torch.float32) + 0.1
        np.testing.assert_allclose(t_dense.evaluate_from_z(z_test).numpy(), t_sae.evaluate_from_z(z_test).numpy(), atol=1e-6)

        # Cross-space feature comparison must raise ValueError
        dummy_eval = {
            "joint_metrics": {"mae": 0.1},
            "single_metrics": {"mae": 0.1},
            "per_position_contributions": {"total": [0.1, 0.2]},
        }
        with self.assertRaises(ValueError):
            compare_b2_vs_b1_same_space(
                b1_eval=dummy_eval,
                b2_eval=dummy_eval,
                b1_phi=np.ones(4),
                b2_phi=np.ones(4),
                b1_representation="Dense",
                b2_representation="SAE",
                b1_player_manifest_hash="h1",
                b2_player_manifest_hash="h1",
            )

    # =========================================================================
    # Category D: Real Model Forward, CLS Fastpath, Masking & Padding
    # =========================================================================

    def test_10_cls_query_opt_and_padding_mask_equivalence(self):
        model = _make_fixture_bert(num_layers=3, hidden_size=16, num_heads=2)
        # Sequence with trailing padding tokens (mask=0 at positions 4, 5)
        input_ids = torch.tensor([[1, 7, 11, 2, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
        ext_mask = get_bert_extended_attention_mask(model, mask, dtype=torch.float32)

        torch.manual_seed(55)
        h_l1 = torch.randn((4, 6, 16), dtype=torch.float32)
        z_full = forward_l10_to_l11_cls(model, h_l1, ext_mask, source_layer=1, intermediate_layer=2, use_cls_query_opt=False)
        z_opt = forward_l10_to_l11_cls(model, h_l1, ext_mask, source_layer=1, intermediate_layer=2, use_cls_query_opt=True)
        self.assertLessEqual(float((z_full - z_opt).abs().max().item()), 1e-5)

        # Mutating padded positions (4, 5) must NOT change [CLS] output at layer 2!
        h_l1_mut = h_l1.clone()
        h_l1_mut[:, 4:, :] = 999.0
        z_mut = forward_l10_to_l11_cls(model, h_l1_mut, ext_mask, source_layer=1, intermediate_layer=2, use_cls_query_opt=True)
        self.assertLessEqual(float((z_opt - z_mut).abs().max().item()), 1e-5)

        # Fixed target class margin does not flip when argmax flips
        logits = torch.tensor([[2.0, 0.5], [-1.0, 3.0]], dtype=torch.float32)
        m0 = compute_fixed_class_margin(logits, target_class=0)
        np.testing.assert_allclose(m0.numpy(), [1.5, -4.0], atol=1e-6)

    # =========================================================================
    # Category E: Persistence, Caching, Locking, OOM/Timeout & Ledger Integrity
    # =========================================================================

    def test_11_strict_json_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            sanitize_json_strict({"x": float("nan")})
        with self.assertRaises(ValueError):
            sanitize_json_strict({"x": float("inf")})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            with self.assertRaises(ValueError):
                write_json_atomic_strict(p, {"v": float("nan")})

    def test_12_attempt_history_immutability_budget_and_ledger_cross_checks(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_ledger"
            store = SSP2RunStore(run_dir, read_only=False)
            tkey = safe_task_key("s1", METHOD_B2_SAE, 1043, 42, 64, 32)

            # Attempt 1: timeout 65s
            a1 = new_attempt_id("sess1", 1)
            store.open_attempt(run_id="run_ledger", session_id="sess1", task_key=tkey, attempt_id=a1, attempt_number=1, execution_spec_sha256="spec1", stage="P2", sample_id="s1", method_id=METHOD_B2_SAE)
            store.close_attempt(a1, elapsed_sec=65.0, completion_status="timeout_partial", timeout_status=True)

            # Attempt 1 cannot be overwritten once closed
            with self.assertRaises(RuntimeError):
                store.close_attempt(a1, elapsed_sec=1.0, completion_status="exception")

            # Attempt 2: success 30s
            a2 = new_attempt_id("sess2", 2)
            store.open_attempt(run_id="run_ledger", session_id="sess2", task_key=tkey, attempt_id=a2, attempt_number=2, execution_spec_sha256="spec1", stage="P2", sample_id="s1", method_id=METHOD_B2_SAE)
            store.close_attempt(a2, elapsed_sec=30.0, completion_status="completed_on_time")

            # Shared intervention: 5s
            a_iv = new_attempt_id("sess1", 3)
            store.open_attempt(run_id="run_ledger", session_id="sess1", task_key="shared_iv__s1", attempt_id=a_iv, attempt_number=1, execution_spec_sha256="spec1", stage="P2", sample_id="s1", method_id="shared_b1_interventions", is_shared_intervention=True)
            store.close_attempt(a_iv, elapsed_sec=5.0, completion_status="completed_on_time")

            store.commit_task_record(tkey, {
                "schema_version": SSP2_SCHEMA_VERSION,
                "run_id": "run_ledger",
                "execution_spec_sha256": "spec1",
                "task_key": tkey,
                "sample_id": "s1",
                "method_id": METHOD_B2_SAE,
                "attempt_id": a2,
                "status": "completed_on_time",
            })

            ledger = store.load_and_verify_ledger(expected_run_id="run_ledger", expected_execution_spec_sha256="spec1")
            # 65 + 30 + 5 = 100s exact!
            self.assertAlmostEqual(ledger["budget_accounting"]["total_budget_elapsed_sec"], 100.0, places=6)

            # Deleting attempt_history for committed task MUST fail verification
            (store.attempt_history_dir / f"{a2}.json").unlink()
            with self.assertRaises(RuntimeError):
                store.load_and_verify_ledger(expected_run_id="run_ledger")

    def test_13_top_layer_and_shared_intervention_cache_reject_cross_sample_swap(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_cache"
            store = SSP2RunStore(run_dir, read_only=False)
            a_iv = new_attempt_id("s1", 1)
            store.open_attempt(run_id="run_cache", session_id="s1", task_key="shared_iv__sA", attempt_id=a_iv, attempt_number=1, execution_spec_sha256="sp", stage="P2", sample_id="sA", method_id="shared", is_shared_intervention=True)
            att_c = store.close_attempt(a_iv, elapsed_sec=1.0, completion_status="completed_on_time")

            store.save_shared_interventions(
                run_id="run_cache", sample_id="sA", attempt_id=a_iv,
                input_ids_sha256="inA", ref_ids_sha256="refA", target_class=1,
                original_margin=2.0, source_layer=10, model_fingerprint="mf",
                execution_spec_sha256="sp", interventions_config={"seed": 1042},
                true_interventions=[{"positions": [1], "true_effect": 0.5}], elapsed_sec=1.0,
            )
            # Swapping file to sB must be rejected!
            src = store.shared_interventions_dir / "sA.json"
            dst = store.shared_interventions_dir / "sB.json"
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                store.load_shared_interventions_strict(
                    run_id="run_cache", sample_id="sB", input_ids_sha256="inB", ref_ids_sha256="refB",
                    target_class=1, source_layer=10, model_fingerprint="mf",
                    execution_spec_sha256="sp", interventions_config={"seed": 1042},
                    attempt_by_id={a_iv: att_c},
                )

    def test_14_readonly_view_never_creates_missing_dir_and_npz_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist"
            with self.assertRaises(FileNotFoundError):
                build_single_run_snapshot(missing)
            self.assertFalse(missing.exists())

            run_dir = Path(td) / "npz_run"
            store = SSP2RunStore(run_dir, read_only=False)
            rel = store.save_player_contributions_npz(
                "tk1", "att1",
                positions=np.array([0, 1]), feature_ids=np.array([3, 7]), type_codes=np.array([0, 1]),
                phi=np.array([0.4, -0.1]), marginal_variance=np.array([0.01, 0.02]),
                standard_error=np.array([0.05, 0.07]), endpoint_delta=np.array([1.2, 0.3]),
                orig_act=np.array([1.5, 0.4]), ref_act=np.array([0.3, 0.1]),
                decoded_increment_norm=np.array([1.2, 0.3]),
            )
            loaded = store.load_player_contributions_npz(rel)
            np.testing.assert_allclose(loaded["phi"], [0.4, -0.1])

    def test_15_oom_fallback_and_timeout_budget_classification(self):
        h_ref = torch.zeros((1, 8), dtype=torch.float32)
        h_orig = torch.ones((1, 8), dtype=torch.float32)
        bundle = build_ssp2_player_bundle("Dense", layer=10, cls_only=True, h_orig=h_orig, h_ref=h_ref, target_positions=[0])

        calls = {"oom_triggered": False}

        def _oom_once_fn(h_b: torch.Tensor) -> torch.Tensor:
            if h_b.shape[0] > 2 and not calls["oom_triggered"]:
                calls["oom_triggered"] = True
                raise RuntimeError("CUDA out of memory simulated")
            return h_b[:, 0, :].sum(dim=-1)

        res = run_streaming_permutation_shapley(
            bundle.player_set, _oom_once_fn, num_permutations=3, seed=42, batch_size=4,
            oom_fallback_batch_sizes=[4, 2, 1], timeout_sec=None,
        )
        self.assertTrue(res.oom_status)
        self.assertEqual(res.oom_retry_count, 1)
        self.assertEqual(res.effective_batch_size, 2)
        self.assertGreater(res.failed_oom_forward_states, 0)
        self.assertEqual(res.completion_status, "completed_on_time")
        self.assertAlmostEqual(res.conservation_error, 0.0, places=5)

        # Fake clock exceeding 60s on last perm => completed_over_budget, NOT completed_on_time
        t_box = {"t": 0.0}

        def _clock():
            t_box["t"] += 15.0
            return t_box["t"]

        res_to = run_streaming_permutation_shapley(
            bundle.player_set, lambda hb: hb[:, 0, :].sum(dim=-1),
            num_permutations=2, seed=42, batch_size=4, timeout_sec=60.0, clock_fn=_clock,
        )
        self.assertFalse(res_to.within_time_budget)
        self.assertTrue(res_to.timeout_status)
        self.assertNotEqual(res_to.completion_status, "completed_on_time")

    # =========================================================================
    # Category F: Stability, Bootstrap & Paired Speedup Statistics
    # =========================================================================

    def test_16_stability_bootstrap_and_speedup_edge_cases(self):
        # Zero / constant vectors
        self.assertAlmostEqual(symmetric_relative_l1([0.0, 0.0], [0.0, 0.0]), 0.0)
        self.assertIsNone(safe_cosine([0.0, 0.0], [1.0, 2.0]))
        self.assertIsNone(safe_spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
        self.assertAlmostEqual(safe_topk_overlap([3.0, -2.0, 0.5], [2.5, -1.8, 0.1], k=2), 1.0)

        # Cross-seed within-sentence median then cross-sentence median
        vecs = {
            "s1": {42: np.array([1.0, 0.0]), 43: np.array([1.0, 0.0]), 44: np.array([1.0, 0.0])},
            "s2": {42: np.array([1.0, 1.0]), 43: np.array([1.0, 1.0]), 44: np.array([1.0, 1.0])},
        }
        st = compute_cross_seed_stability(vecs, seeds=[42, 43, 44], topk=2)
        self.assertEqual(st["valid_sample_count"], 2)
        self.assertAlmostEqual(st["median_relative_l1"], 0.0, places=8)

        # Bootstrap reproducibility
        lhs = {"s1": 0.40, "s2": 0.35, "s3": 0.50, "s4": 0.42}
        rhs = {"s1": 0.45, "s2": 0.40, "s3": 0.52, "s4": 0.46}
        b1 = paired_sentence_bootstrap(lhs, rhs, repetitions=2000, seed=42)
        b2 = paired_sentence_bootstrap(lhs, rhs, repetitions=2000, seed=42)
        self.assertEqual(b1["confidence_interval"], b2["confidence_interval"])
        self.assertEqual(b1["win_count"], 4)

        # Non-positive timing MUST be rejected from speedup calculation
        sp = paired_speedup_summary({"s1": 0.0, "s2": 2.0}, {"s1": 5.0, "s2": 10.0})
        self.assertEqual(sp["valid_pair_count"], 1)
        self.assertEqual(sp["excluded_pair_count"], 1)
        self.assertAlmostEqual(sp["paired_speedup"], 5.0, places=6)

        # Incomplete Dense => H1 cannot claim equal quality
        dec = evaluate_phase2_decision_criteria(
            mean_abs_true_joint_effect_by_sample={"s1": 0.8},
            h1_speedup_summary={"paired_speedup": 5.0},
            h1_mae_diff_bootstrap={"confidence_interval": [-0.02, 0.01]},
            dense_stability_rel_l1=0.04,
            sae_stability_rel_l1=0.04,
            dense_completion_rate=0.5,
            sae_completion_rate=1.0,
            h4_b2_minus_b1_bootstrap={"confidence_interval": [-0.01, 0.01]},
            h4_unassigned_abs_share_median=0.001,
            h4_any_nonfinite=False,
            h4_conservation_and_identity_passed=True,
            cfg_decision={},
        )
        self.assertEqual(dec["H1"]["status"], "INCONCLUSIVE")
        self.assertTrue(dec["H1"]["completion_advantage_only"])
        self.assertEqual(dec["H4"]["status"], "INCONCLUSIVE")  # n=1 sample must NEVER emit H4 PASS!

    # =========================================================================
    # Category G: R1 Static Review Regression & Integration Tests (Tests 17-22)
    # =========================================================================

    def test_17_package_import_config_adapter_and_single_mask_reference(self):
        import sfc_alti.ssp_propagation as ssp2
        from sfc_alti.ssp_propagation.config import build_phase1_compatible_fcfg
        from sfc_alti.ssp_propagation.runner import _single_mask_reference

        self.assertTrue(hasattr(ssp2, "run_ssp2_stage"))
        cfg = load_ssp2_config()
        fcfg = build_phase1_compatible_fcfg(cfg)
        self.assertIn("sae_sets", fcfg["model"])
        self.assertIn(fcfg["model"]["default_sae_set"], fcfg["model"]["sae_sets"].values())

        class _DummyTok:
            cls_token_id = 101
            sep_token_id = 102
            mask_token_id = 103
            pad_token_id = 0

        batch = {
            "input_ids": torch.tensor([[101, 200, 201, 102]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
        }
        ref_b, pos_info = _single_mask_reference(batch, _DummyTok())
        self.assertIsInstance(pos_info, dict)
        self.assertEqual(pos_info["valid_positions"], [0, 1, 2, 3])
        self.assertEqual(ref_b["input_ids"][0].tolist(), [101, 103, 103, 102])

    def test_18_small_game_over_10_positions_preserves_exact_full_endpoint(self):
        torch.manual_seed(2026)
        T, d = 16, 8
        sae = TopKSAE(activation_dim=d, dict_size=16, k=4).eval().requires_grad_(False)
        h_ref = torch.randn((T, d), dtype=torch.float32) * 0.2
        h_orig = torch.randn((T, d), dtype=torch.float32) * 0.5
        bundle = build_ssp2_player_bundle(
            "SAE", layer=10, cls_only=False, h_orig=h_orig, h_ref=h_ref, target_positions=list(range(T)), sae=sae
        )
        small_info = build_real_small_game_players(bundle, target_n=10)
        game = small_info["player_set"]
        self.assertLessEqual(game.num_players, 10)
        self.assertTrue(small_info["preserves_full_original_endpoint"])
        self.assertLessEqual(small_info["endpoint_full_err"], 1e-5)

        ex = exact_shapley_scalar(game, lambda hb: hb.sum(dim=(1, 2)), max_players=10, batch_size=64)
        self.assertLessEqual(ex["conservation_error"], 1e-5)

    def test_19_math_validity_gate_blocks_broken_endpoint_and_conservation(self):
        from sfc_alti.ssp_propagation.local_games import StreamingShapleyResult
        from sfc_alti.ssp_propagation.propagation import verify_task_math_validity

        fake_shap = StreamingShapleyResult(
            phi=torch.tensor([1.0, 2.0], dtype=torch.float64),
            marginal_variance=torch.zeros(2, dtype=torch.float64),
            standard_error=torch.zeros(2, dtype=torch.float64),
            v_empty=0.0, v_full=3.0, num_players=2, requested_permutations=4, completed_permutations=4,
            completed_permutations_within_budget=4, aborted_perm_prefix_length=0,
            is_complete_estimate=True, within_time_budget=True, is_on_time_complete=True,
            completion_status="completed_on_time", timeout_status=False, oom_status=False,
            oom_retry_count=0, failed_oom_forward_states=0, failed_oom_batches=0,
            initial_batch_size=8, effective_batch_size=8, theoretical_coalition_space_size=4,
            theoretical_coalition_space_log2=2.0, coalition_state_count=12,
            shared_endpoint_coalition_upper_bound=6, unique_coalition_count=4,
            unique_coalition_is_exact=True, physical_forward_states=6, actual_forward_batches=2,
            shapley_sum=3.0, conservation_error=0.5, max_perm_telescoping_error=0.5,
            per_permutation_sums=[3.0], permutation_prefix_sha256="abc",
            permutation_generation_time=0.0, coalition_construction_time=0.0,
            local_forward_time=0.0, gpu_aggregation_time=0.0, host_reduction_time=0.0,
            aggregation_time=0.0, sync_wait_time=0.0, nonfinite_value_count=0,
        )
        ok, reasons = verify_task_math_validity(
            kind="B2", shapley=fake_shap, endpoint_check={"endpoint_ok": False},
            expected_margin_diff=3.0, diagnostics={"total_top_sum": 3.0, "small_denominator": {"unassigned_signed_mass": 0.0}},
            tol_atol=1e-4,
        )
        self.assertFalse(ok)
        self.assertGreaterEqual(len(reasons), 2)

    def test_20_cold_b2_timeout_10s_plus_55s_and_single_sample_h4_inconclusive(self):
        model = _make_fixture_bert(num_layers=3, hidden_size=12, num_heads=2)
        input_ids = torch.tensor([[1, 5, 8, 12, 2]], dtype=torch.long)
        ref_ids = torch.tensor([[1, 3, 3, 3, 2]], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        from sfc_alti.ssp_propagation.local_games import capture_dual_layer_activations

        cap = capture_dual_layer_activations(model, {"input_ids": input_ids, "attention_mask": mask}, {"input_ids": ref_ids, "attention_mask": mask}, layers=[1, 2])
        a_out = run_top_layer_A(
            method_id=METHOD_A_DENSE, model=model, capture=cap, sae_intermediate=None,
            intermediate_layer=2, M_A=2, seed_A=1043, batch_size=16, timeout_sec=60.0,
        )
        # Deterministic controlled clock: t_pre0=0.0, stays <= 55.0 during inner, final t_inner=55.0s
        # Combined with A=10.0s and timeout=60.0s => cached=55s (on-time), cold=65s (over-budget)
        clk = {"calls": 0}

        def _controlled_clock() -> float:
            val = min(55.0, float(clk["calls"]) * 5.0)
            clk["calls"] += 1
            return val

        b2_out = run_propagated_B2(
            method_id=METHOD_B2_DENSE, model=model, capture=cap,
            valid_positions=[0, 1, 2, 3, 4], cls_position=0, sep_position=4,
            sae_source=None, sae_intermediate=None, top_layer_records=a_out.player_records,
            top_layer_wall_time=10.0, top_layer_cache_hit=True,
            source_layer=1, intermediate_layer=2, M_inner=1, seed_inner=42, batch_size=64, timeout_sec=60.0,
            budget_mode="post_hoc_cold_classification", clock_fn=_controlled_clock,
        )
        self.assertAlmostEqual(b2_out.timings["B2_total_wall_time_cached"], 55.0, places=5)
        self.assertAlmostEqual(b2_out.timings["B2_total_wall_time_cold"], 65.0, places=5)
        self.assertTrue(b2_out.cached_within_budget)
        self.assertFalse(b2_out.cold_within_budget)
        self.assertEqual(b2_out.cached_completion_status, "completed_on_time")
        self.assertEqual(b2_out.cold_completion_status, "completed_over_budget")

        # Single-sample bootstrap MUST return [None, None]
        b1_ci = paired_sentence_bootstrap({"s1": 0.4}, {"s1": 0.5}, repetitions=500, seed=42)
        self.assertEqual(b1_ci["confidence_interval"], [None, None])

    def test_21_multi_run_stability_separates_seed_A_and_rejects_duplicate_key(self):
        from sfc_alti.ssp_propagation.reporting import summarize_multi_run_stability

        def _make_fake_run(root: Path, run_id: str, seed_A: int, seed_inner: int, val: float) -> Path:
            rd = root / run_id
            store = SSP2RunStore(rd, read_only=False)
            write_json_atomic_strict(rd / "manifest.json", {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "stage": "P3",
                "execution_spec_sha256": f"spec_{seed_A}_{seed_inner}",
                "execution_spec": _make_full_compat_exec_spec(seed_A=seed_A, seed_inner=seed_inner, M_A=64, M_inner=16),
            })
            tkey = safe_task_key("s1", METHOD_B2_SAE, seed_A, seed_inner, 64, 16)
            aid = new_attempt_id("sess", 1)
            store.open_attempt(run_id=run_id, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256=f"spec_{seed_A}_{seed_inner}", stage="P3", sample_id="s1", method_id=METHOD_B2_SAE)
            store.close_attempt(aid, elapsed_sec=1.0, completion_status="completed_on_time")
            npz_ref = store.save_player_contributions_npz(
                tkey, aid, positions=np.array([0, 1]), feature_ids=np.array([1, 2]), type_codes=np.array([0, 0]),
                phi=np.array([val, 1.0 - val]), marginal_variance=np.zeros(2), standard_error=np.zeros(2),
                endpoint_delta=np.ones(2), orig_act=np.ones(2), ref_act=np.zeros(2), decoded_increment_norm=np.ones(2),
            )
            store.commit_task_record(tkey, {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "execution_spec_sha256": f"spec_{seed_A}_{seed_inner}",
                "task_key": tkey, "sample_id": "s1", "method_id": METHOD_B2_SAE, "attempt_id": aid,
                "source_layer": 10, "representation": "SAE", "M_A": 64, "M_inner": 16, "seed_A": seed_A, "seed_inner": seed_inner,
                "player_manifest_hash": "pm1", "math_valid": True, "status": "completed_on_time",
                "timing": {"total_wall_clock_time": 1.0}, "player_contributions_ref": npz_ref,
                "intervention_eval": {"sample_id": "s1", "attempt_id": aid, "joint_metrics": {"mae": 0.4, "mean_abs_true_effect": 0.8}, "per_position_contributions": {"total": [val, 1.0 - val]}},
                "diagnostics": {"small_denominator": {"unassigned_abs_share": 0.0, "nonfinite_count": 0}},
                "conservation": {"nonfinite_value_count": 0},
            })
            return rd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r1 = _make_fake_run(root, "r_sA1043", 1043, 42, 0.4)
            r2 = _make_fake_run(root, "r_sA1044", 1044, 42, 0.6)
            summ = summarize_multi_run_stability([r1, r2])
            grp = summ["groups"][f"{METHOD_B2_SAE}__MA64__Mi16"]
            self.assertEqual(grp["distinct_seed_A"], [1043, 1044])
            self.assertIn("seed_inner_42", grp["mode_B_fixed_inner_varying_top"])

            # Duplicate (seed_A, seed_inner) across runs MUST raise RuntimeError
            r3_dup = _make_fake_run(root, "r_sA1043_dup", 1043, 42, 0.5)
            with self.assertRaises(RuntimeError):
                summarize_multi_run_stability([r1, r3_dup])

    def test_22_strict_execution_spec_ledger_rejects_mismatched_task_spec(self):
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "spec_run"
            store = SSP2RunStore(rd, read_only=False)
            tkey = safe_task_key("s1", METHOD_B2_SAE, 1043, 42, 64, 16)
            aid = new_attempt_id("sess", 1)
            store.open_attempt(run_id="spec_run", session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256="spec_old", stage="P2", sample_id="s1", method_id=METHOD_B2_SAE)
            store.close_attempt(aid, elapsed_sec=1.0, completion_status="completed_on_time")
            store.commit_task_record(tkey, {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": "spec_run", "execution_spec_sha256": "spec_old",
                "task_key": tkey, "sample_id": "s1", "method_id": METHOD_B2_SAE, "attempt_id": aid,
                "status": "completed_on_time",
            })
            with self.assertRaises(RuntimeError):
                store.load_and_verify_ledger(expected_run_id="spec_run", expected_execution_spec_sha256="spec_new")

    # =========================================================================
    # Category H: R3 Targeted Fix Regression & Integration Tests
    # =========================================================================

    def test_topk_tied_threshold_preserves_all_equal_maxima(self):
        """R3-01: TopKSAE keeps all entries >= kth threshold; active count may exceed nominal k."""
        d = 4
        sae = TopKSAE(activation_dim=d, dict_size=d, k=1).eval().requires_grad_(False)
        with torch.no_grad():
            sae.encoder.weight.copy_(torch.eye(d))
            sae.encoder.bias.zero_()
            sae.decoder.weight.copy_(torch.eye(d))
            sae.b_dec.zero_()
            sae.input_scale.fill_(1.0)

        h_ref = torch.zeros((1, d), dtype=torch.float32)
        h_orig = torch.tensor([[3.0, 1.0, 3.0, 0.0]], dtype=torch.float32)
        a_orig = sae.encode(h_orig)
        # Both tied maxima (dims 0 and 2) are preserved => nnz = 2 > k=1
        np.testing.assert_allclose(a_orig[0].numpy(), [3.0, 0.0, 3.0, 0.0], atol=1e-6)
        self.assertEqual(int((a_orig[0] != 0.0).sum().item()), 2)

        bundle = build_ssp2_player_bundle(
            "SAE", layer=11, cls_only=True, h_orig=h_orig, h_ref=h_ref, target_positions=[0], sae=sae
        )
        # 2 feature players (> k=1) + 1 reconstruction error player (for dim 1 = 1.0)
        self.assertEqual(bundle.support_stats["number_of_feature_players"], 2)
        self.assertEqual(bundle.support_stats["number_of_error_players"], 1)
        self.assertEqual(bundle.player_set.num_players, 3)

    def test_24_b2_alignment_catches_corruption_and_allows_reordering(self):
        """R3-03: Strict A-to-B2 per-player alignment catches missing, duplicate, bad id, delta/act/residual tamper, and supports legal reordering."""
        d = 4
        sae = TopKSAE(activation_dim=d, dict_size=d, k=1).eval().requires_grad_(False)
        with torch.no_grad():
            sae.encoder.weight.copy_(torch.eye(d))
            sae.encoder.bias.zero_()
            sae.decoder.weight.copy_(torch.eye(d))
            sae.b_dec.zero_()
            sae.input_scale.fill_(1.0)

        z_ref = torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        z_orig = torch.tensor([4.0, 2.0, 0.0, 0.0], dtype=torch.float32)
        top_bundle = build_ssp2_player_bundle(
            "SAE", layer=11, cls_only=True, h_orig=z_orig.unsqueeze(0), h_ref=z_ref.unsqueeze(0), target_positions=[0], sae=sae
        )
        phi_top = torch.tensor([1.0, 0.5], dtype=torch.float64)
        valid_recs = build_top_layer_player_records(top_bundle, phi_top, None, None)

        # 1. Valid records pass alignment
        t_ok = SAEIntermediateTarget(sae, z_orig, z_ref, valid_recs, require_full_metadata=True, expected_delta_e=[0.0, 2.0, 0.0, 0.0])
        self.assertTrue(t_ok.alignment_report["alignment_ok"])
        self.assertFalse(t_ok.alignment_report["reordered"])

        # 2. Legal reordering still passes alignment and produces identical g(S)
        t_reord = SAEIntermediateTarget(sae, z_orig, z_ref, list(reversed(valid_recs)), require_full_metadata=True)
        self.assertTrue(t_reord.alignment_report["alignment_ok"])
        self.assertTrue(t_reord.alignment_report["reordered"])
        z_probe = torch.tensor([[3.0, 1.0, 2.0, 0.0]], dtype=torch.float32)
        np.testing.assert_allclose(t_ok.evaluate_from_z(z_probe).numpy(), t_reord.evaluate_from_z(z_probe).numpy(), atol=1e-8)

        # 3. Missing active feature => alignment_ok=False
        t_miss = SAEIntermediateTarget(sae, z_orig, z_ref, [valid_recs[1]], require_full_metadata=True)
        self.assertFalse(t_miss.alignment_report["alignment_ok"])
        self.assertGreater(len(t_miss.alignment_report["missing_active_players"]), 0)

        # 4. Duplicate feature => alignment_ok=False
        t_dup = SAEIntermediateTarget(sae, z_orig, z_ref, valid_recs + [valid_recs[0]], require_full_metadata=True)
        self.assertFalse(t_dup.alignment_report["alignment_ok"])
        self.assertGreater(len(t_dup.alignment_report["duplicate_players"]), 0)

        # 5. Wrong feature_id => alignment_ok=False
        bad_fid = [dict(valid_recs[0], feature_id=3), valid_recs[1]]
        t_bad_fid = SAEIntermediateTarget(sae, z_orig, z_ref, bad_fid, require_full_metadata=True)
        self.assertFalse(t_bad_fid.alignment_report["alignment_ok"])

        # 6. Modified original_activation & endpoint_delta => alignment_ok=False
        bad_act = [dict(valid_recs[0], original_activation=9.0), valid_recs[1]]
        self.assertFalse(SAEIntermediateTarget(sae, z_orig, z_ref, bad_act, require_full_metadata=True).alignment_report["alignment_ok"])
        bad_delta = [dict(valid_recs[0], endpoint_delta=9.0), valid_recs[1]]
        self.assertFalse(SAEIntermediateTarget(sae, z_orig, z_ref, bad_delta, require_full_metadata=True).alignment_report["alignment_ok"])

        # 7. Wrong expected_delta_e vector => alignment_ok=False
        t_bad_de = SAEIntermediateTarget(sae, z_orig, z_ref, valid_recs, require_full_metadata=True, expected_delta_e=[0.0, 5.0, 0.0, 0.0])
        self.assertFalse(t_bad_de.alignment_report["alignment_ok"])

    def test_25_three_level_conservation_and_nonfinite_rejection(self):
        """R3-03: B2 must independently match real delta_margin AND reject nonfinite values."""
        from sfc_alti.ssp_propagation.local_games import StreamingShapleyResult
        from sfc_alti.ssp_propagation.propagation import verify_task_math_validity

        def _mk_shap(s_sum: float, cons_err: float) -> StreamingShapleyResult:
            return StreamingShapleyResult(
                phi=torch.tensor([s_sum], dtype=torch.float64),
                marginal_variance=torch.zeros(1, dtype=torch.float64),
                standard_error=torch.zeros(1, dtype=torch.float64),
                v_empty=0.0, v_full=s_sum, num_players=1, requested_permutations=2, completed_permutations=2,
                completed_permutations_within_budget=2, aborted_perm_prefix_length=0,
                is_complete_estimate=True, within_time_budget=True, is_on_time_complete=True,
                completion_status="completed_on_time", timeout_status=False, oom_status=False,
                oom_retry_count=0, failed_oom_forward_states=0, failed_oom_batches=0,
                initial_batch_size=8, effective_batch_size=8, theoretical_coalition_space_size=2,
                theoretical_coalition_space_log2=1.0, coalition_state_count=4,
                shared_endpoint_coalition_upper_bound=2, unique_coalition_count=2,
                unique_coalition_is_exact=True, physical_forward_states=2, actual_forward_batches=1,
                shapley_sum=s_sum, conservation_error=cons_err, max_perm_telescoping_error=0.0,
                per_permutation_sums=[s_sum], permutation_prefix_sha256="abc",
                permutation_generation_time=0.0, coalition_construction_time=0.0,
                local_forward_time=0.0, gpu_aggregation_time=0.0, host_reduction_time=0.0,
                aggregation_time=0.0, sync_wait_time=0.0, nonfinite_value_count=0,
            )

        ep_ok = {"endpoint_ok": True, "h_empty_max_abs_err": 0.0, "h_full_max_abs_err": 0.0, "v_empty_abs_err": 0.0, "v_full_abs_err": 0.0}
        diag_ok = {
            "expected_propagated_sum": 2.0,
            "total_top_sum": 2.0,
            "top_layer_alignment": {"alignment_ok": True, "alignment_errors": []},
            "small_denominator": {"unassigned_signed_mass": 0.0, "nonfinite_count": 0, "zero_delta_dummy_violation": False},
        }
        # Matches top_sum (2.0), but disagrees with real delta_margin (3.5) => MUST fail!
        ok1, reasons1 = verify_task_math_validity(
            kind="B2", shapley=_mk_shap(2.0, 0.0), endpoint_check=ep_ok, expected_margin_diff=3.5, diagnostics=diag_ok, tol_atol=1e-4
        )
        self.assertFalse(ok1)
        self.assertTrue(any("b2_plus_unassigned_vs_margin_mismatch" in r for r in reasons1))

        # Nonfinite conservation_error => MUST fail!
        ok2, _ = verify_task_math_validity(
            kind="B2", shapley=_mk_shap(2.0, float("nan")), endpoint_check=ep_ok, expected_margin_diff=2.0, diagnostics=diag_ok, tol_atol=1e-4
        )
        self.assertFalse(ok2)

    def test_26_small_game_a_endpoints_and_antithetic_edge_consistency(self):
        """R3-10: Small-game calibration hard-checks endpoints & antithetic pairing matches on both paths."""
        torch.manual_seed(31)
        d = 6
        h_ref = torch.zeros((1, d), dtype=torch.float64)
        h_orig = torch.tensor([[0.5, -0.3, 0.8, 0.2, -0.6, 0.4]], dtype=torch.float64)
        bundle = build_ssp2_player_bundle("Dense", layer=11, cls_only=True, h_orig=h_orig, h_ref=h_ref, target_positions=[0])
        small_a = build_real_small_game_players(bundle, target_n=6)
        val_fn = lambda hb: hb[:, 0, :].sum(dim=-1)

        # Correct expected endpoints pass; wrong expected full endpoint fails hard_checks_passed
        cal_ok = run_small_game_mc_calibration(
            small_a["player_set"], val_fn, M_grid=[4], seeds=[42], expected_v_empty=0.0, expected_v_full=float(h_orig.sum().item())
        )
        self.assertTrue(cal_ok["hard_checks_passed"])
        cal_bad = run_small_game_mc_calibration(
            small_a["player_set"], val_fn, M_grid=[4], seeds=[42], expected_v_empty=0.0, expected_v_full=99.0
        )
        self.assertFalse(cal_bad["hard_checks_passed"])

        # Odd M with antithetic=True must be rejected
        with self.assertRaises(ValueError):
            run_streaming_permutation_shapley(bundle.player_set, val_fn, num_permutations=3, seed=42, antithetic=True, timeout_sec=None)

        # Even M with antithetic=True works, computes paired SE (se_unit_count == M // 2), and matches explicit edge path on GroupedSmallGame
        res_anti = run_streaming_permutation_shapley(bundle.player_set, val_fn, num_permutations=6, seed=42, antithetic=True, timeout_sec=None)
        self.assertEqual(res_anti.se_unit_count, 3)

        top_recs = build_top_layer_player_records(bundle, torch.ones(d, dtype=torch.float64), None, None)
        target = DenseIntermediateTarget(h_orig[0], h_ref[0], top_recs, collect_full_diagnostics=False)
        eq_anti = compute_explicit_edge_matrix_propagation(
            small_a["player_set"], lambda hb: hb[:, 0, :], target, mode="mc", num_permutations=6, seed=42, antithetic=True
        )
        self.assertLessEqual(eq_anti["max_abs_error"], 1e-8)

    def test_27_multi_run_completion_rate_counterexample_8x3_and_missing_plan(self):
        """R3-02 & R3-06: 8 sentences x 3 seeds counterexample (Dense 16/24, complete_seed 0/8; SAE 24/24, 8/8)."""
        from sfc_alti.ssp_propagation.persistence import build_single_run_experiment_plan
        from sfc_alti.ssp_propagation.reporting import summarize_multi_run_stability

        sids = [f"s{i}" for i in range(8)]
        methods = [METHOD_B2_DENSE, METHOD_B2_SAE, METHOD_B1_SAE]

        def _mk_run(root: Path, run_id: str, seed_in: int, dense_timeout: bool) -> Path:
            rd = root / run_id
            store = SSP2RunStore(rd, read_only=False)
            spec = _make_full_compat_exec_spec(seed_A=1043, seed_inner=seed_in, M_A=64, M_inner=32)
            spec_sha = f"sp_{seed_in}"
            write_json_atomic_strict(rd / "preflight.json", {"preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1"})
            write_json_atomic_strict(rd / "checks.json", {
                "preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1", "model_fingerprint": "mf1",
                "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
            })
            write_json_atomic_strict(rd / "sample_ids.json", {
                "dataset": "sst2", "split": "validation",
                "samples": [{"sample_id": s, "label": 1, "valid_token_length": 10, "text_sha256": f"th_{s}"} for s in sids],
            })
            write_json_atomic_strict(rd / "manifest.json", {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "stage": "P3",
                "planned_methods": methods, "preflight_id": "pf1",
                "execution_spec_sha256": spec_sha, "execution_spec": spec,
            })
            store.save_experiment_plan(build_single_run_experiment_plan(
                run_id=run_id, stage="P3", planned_methods=methods, planned_sample_ids=sids,
                source_layer=10, intermediate_layer=11, M_A=64, M_inner=32, seed_A=1043, seed_inner=seed_in,
                execution_spec_sha256=spec_sha,
            ))
            for idx_s, sid in enumerate(sids):
                for mid in methods:
                    tkey = safe_task_key(sid, mid, 1043, seed_in, 64, 32)
                    aid = new_attempt_id("sess", idx_s * 10 + methods.index(mid) + 1)
                    is_to = dense_timeout and mid == METHOD_B2_DENSE
                    st = "timeout_partial" if is_to else "completed_on_time"
                    store.open_attempt(run_id=run_id, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256=spec_sha, stage="P3", sample_id=sid, method_id=mid)
                    store.close_attempt(aid, elapsed_sec=60.0 if is_to else (10.0 if "Dense" in mid else 2.0), completion_status=st, timeout_status=is_to)
                    rep = "Dense" if "Dense" in mid else "SAE"
                    npz_ref = None
                    if not is_to:
                        npz_ref = store.save_player_contributions_npz(
                            tkey, aid, positions=np.array([0, 1]), feature_ids=np.array([1, 2]), type_codes=np.array([0, 0]),
                            phi=np.array([0.4, 0.6]), marginal_variance=np.zeros(2), standard_error=np.zeros(2),
                            endpoint_delta=np.ones(2), orig_act=np.ones(2), ref_act=np.zeros(2), decoded_increment_norm=np.ones(2),
                        )
                    store.commit_task_record(tkey, {
                        "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "execution_spec_sha256": spec_sha,
                        "task_key": tkey, "sample_id": sid, "method_id": mid, "attempt_id": aid,
                        "source_layer": 10, "intermediate_layer": 11, "player_layer": 10, "player_space": f"{rep}:L10:all_valid",
                        "representation": rep, "M_A": 64, "M_inner": 32, "seed_A": 1043, "seed_inner": seed_in,
                        "player_manifest_hash": f"pm_{rep}_{sid}", "math_valid": not is_to, "status": st,
                        "timing": {"total_wall_clock_time": 60.0 if is_to else (10.0 if "Dense" in mid else 2.0)},
                        "player_contributions_ref": npz_ref,
                        "intervention_eval": None if is_to else {
                            "sample_id": sid, "attempt_id": aid,
                            "joint_metrics": {"mae": 0.2, "mean_abs_true_effect": 1.0},
                            "per_position_contributions": {"total": [0.4, 0.6]},
                        },
                        "diagnostics": {"small_denominator": {"unassigned_abs_share": 0.0, "nonfinite_count": 0}},
                        "conservation": {"nonfinite_value_count": 0},
                    })
            return rd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r42 = _mk_run(root, "r42", 42, dense_timeout=False)
            r43 = _mk_run(root, "r43", 43, dense_timeout=False)
            r44 = _mk_run(root, "r44", 44, dense_timeout=True)
            summ = summarize_multi_run_stability([r42, r43, r44], seeds=[42, 43, 44])
            gd = summ["groups"][f"{METHOD_B2_DENSE}__MA64__Mi32"]
            gs = summ["groups"][f"{METHOD_B2_SAE}__MA64__Mi32"]

            self.assertAlmostEqual(gd["task_completion_rate"], 16.0 / 24.0, places=6)
            self.assertAlmostEqual(gd["complete_seed_sample_rate"], 0.0, places=6)
            self.assertEqual(gd["timeout_task_count"], 8)
            self.assertAlmostEqual(gs["task_completion_rate"], 1.0, places=6)
            self.assertAlmostEqual(gs["complete_seed_sample_rate"], 1.0, places=6)

            dec_pair = summ["multi_seed_decisions"]["SAE_Mi32_vs_Dense_Mi32_MA64"]
            self.assertAlmostEqual(dec_pair["paired_completion_rate"], 16.0 / 24.0, places=6)
            self.assertEqual(len(dec_pair["sae_only_completed_seed_pairs"]), 8)
            self.assertEqual(dec_pair["decision"]["H1"]["status"], "INCONCLUSIVE")
            self.assertTrue(dec_pair["decision"]["H1"]["completion_advantage_only"])

            # Missing seed directory penalized when --seeds=[42, 43, 44] is passed on only [r42, r43]
            summ_miss = summarize_multi_run_stability([r42, r43], seeds=[42, 43, 44])
            self.assertAlmostEqual(summ_miss["groups"][f"{METHOD_B2_SAE}__MA64__Mi32"]["task_completion_rate"], 16.0 / 24.0, places=6)

    def test_28_mode_isolation_h4_gates_and_sae_missingness(self):
        """R3-04 & R3-06: Mode A+B never pollute Mode C; math_valid=False or SAE missingness blocks PASS."""
        from sfc_alti.ssp_propagation.reporting import _select_independent_mode_c_pairs

        # Mode A + Mode B combined pairs share seed_A=1043 and seed_inner=42 => NOT valid Mode C!
        ab_pairs = [(1043, 42), (1043, 43), (1043, 44), (1044, 42), (1045, 42)]
        self.assertEqual(_select_independent_mode_c_pairs(ab_pairs, None), [])
        # Genuinely independent Mode C pairs => accepted
        c_pairs = [(1043, 42), (1044, 43), (1045, 44)]
        self.assertEqual(_select_independent_mode_c_pairs(c_pairs, None), c_pairs)

        # SAE selective missingness (< 1.0) MUST block H1 PASS even when Dense == 1.0!
        dec_sae_miss = evaluate_phase2_decision_criteria(
            mean_abs_true_joint_effect_by_sample={"s1": 1.0, "s2": 1.0},
            h1_speedup_summary={"paired_speedup": 5.0},
            h1_mae_diff_bootstrap={"confidence_interval": [-0.01, 0.01], "valid_pair_count": 2},
            dense_stability_rel_l1=0.05,
            sae_stability_rel_l1=0.04,
            dense_completion_rate=1.0,
            sae_completion_rate=0.75,
            h4_b2_minus_b1_bootstrap={"confidence_interval": [-0.01, 0.01], "valid_pair_count": 2},
            h4_unassigned_abs_share_median=0.001,
            h4_any_nonfinite=False,
            h4_conservation_and_identity_passed=True,
            h4_p0_valid=False,  # stale/missing P0 => H4 INCONCLUSIVE
            h4_identity_passed=True,
            h4_math_valid=True,
            cfg_decision={},
        )
        self.assertEqual(dec_sae_miss["H1"]["status"], "INCONCLUSIVE")
        self.assertFalse(dec_sae_miss["H1"]["completion_advantage_only"])
        self.assertEqual(dec_sae_miss["H4"]["status"], "INCONCLUSIVE")

        # Missing unassigned_abs_share => H4 INCONCLUSIVE; math_valid=False => H4 FAIL
        dec_no_un = evaluate_phase2_decision_criteria(
            mean_abs_true_joint_effect_by_sample={"s1": 1.0, "s2": 1.0},
            h1_speedup_summary=None, h1_mae_diff_bootstrap=None,
            dense_stability_rel_l1=None, sae_stability_rel_l1=None,
            dense_completion_rate=1.0, sae_completion_rate=1.0,
            h4_b2_minus_b1_bootstrap={"confidence_interval": [-0.01, 0.01], "valid_pair_count": 2},
            h4_unassigned_abs_share_median=None, h4_any_nonfinite=False,
            h4_conservation_and_identity_passed=True, h4_p0_valid=True, h4_identity_passed=True, h4_math_valid=True,
            cfg_decision={},
        )
        self.assertEqual(dec_no_un["H4"]["status"], "INCONCLUSIVE")

    def test_29_hard_cold_budget_aborts_before_inner_and_cpu_stage_timing(self):
        """R3-07 & R3-08: Hard cold budget stops before inner when remaining <= 0; CPU stage timing works cleanly."""
        model = _make_fixture_bert(num_layers=3, hidden_size=12, num_heads=2)
        input_ids = torch.tensor([[1, 5, 8, 12, 2]], dtype=torch.long)
        ref_ids = torch.tensor([[1, 3, 3, 3, 2]], dtype=torch.long)
        mask = torch.ones_like(input_ids)
        from sfc_alti.ssp_propagation.local_games import capture_dual_layer_activations

        cap = capture_dual_layer_activations(model, {"input_ids": input_ids, "attention_mask": mask}, {"input_ids": ref_ids, "attention_mask": mask}, layers=[1, 2])
        a_out = run_top_layer_A(
            method_id=METHOD_A_DENSE, model=model, capture=cap, sae_intermediate=None,
            intermediate_layer=2, M_A=2, seed_A=1043, batch_size=16, timeout_sec=60.0,
        )
        # Hard cold budget: A already consumed 65s > 60s => inner MUST NOT execute!
        b2_hard = run_propagated_B2(
            method_id=METHOD_B2_DENSE, model=model, capture=cap,
            valid_positions=[0, 1, 2, 3, 4], cls_position=0, sep_position=4,
            sae_source=None, sae_intermediate=None, top_layer_records=a_out.player_records,
            top_layer_wall_time=65.0, top_layer_cache_hit=False,
            source_layer=1, intermediate_layer=2, M_inner=4, seed_inner=42, batch_size=16, timeout_sec=60.0,
            budget_mode="hard_cold_budget", collect_full_diagnostics=False,
        )
        self.assertFalse(b2_hard.inner_executed)
        self.assertEqual(b2_hard.shapley.completed_permutations, 0)
        self.assertEqual(b2_hard.cold_completion_status, "over_budget_zero_perm")
        self.assertEqual(b2_hard.diagnostics["timing_backend"], "cpu_perf_counter")
        self.assertEqual(b2_hard.diagnostics["diagnostics_mode"], "minimal_diagnostics")

    def test_30_top_layer_cache_rejects_tamper_wrong_attempt_and_failed_attempt(self):
        """R3-09.1: Strict top-layer cache rejects cross-sample/failed/wrong-method attempts and metadata/cost/record tampering."""
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "cache_strict"
            store = SSP2RunStore(rd, read_only=False)
            binding = {
                "sample_id": "s1", "method_id": METHOD_A_SAE, "M_A": 4, "seed_A": 1043,
                "execution_spec_sha256": "sp1",
            }
            a_ok = new_attempt_id("s1", 1)
            store.open_attempt(run_id="cache_strict", session_id="s1", task_key="tc1", attempt_id=a_ok, attempt_number=1, execution_spec_sha256="sp1", stage="P2", sample_id="s1", method_id=METHOD_A_SAE, is_top_layer_cache_build=True)
            att_ok = store.close_attempt(a_ok, elapsed_sec=2.0, completion_status="completed_on_time")

            recs = [
                {"player_type": PLAYER_TYPE_FEATURE, "position": 0, "feature_id": 1, "shapley_value": 0.7},
                {"player_type": PLAYER_TYPE_FEATURE, "position": 0, "feature_id": 2, "shapley_value": 0.3},
            ]
            smeta = {"completion_status": "completed_on_time", "math_valid": True, "completed_permutations": 4}
            cpath = store.save_top_layer_cache(
                binding=binding, attempt_id=a_ok, wall_time_sec=2.0, player_manifest_hash="pm1",
                player_records=recs, summary_meta=smeta,
            )
            # Valid load succeeds
            loaded = store.load_top_layer_cache_strict(expected_binding=binding, attempt_by_id={a_ok: att_ok}, expected_run_id="cache_strict")
            self.assertIsNotNone(loaded)

            # 1. Tamper wall_time_sec => rejected by payload_sha256
            raw = read_json_strict(cpath)
            raw_wt = dict(raw, wall_time_sec=0.01)
            write_json_atomic_strict(cpath, raw_wt)
            with self.assertRaises(RuntimeError):
                store.load_top_layer_cache_strict(expected_binding=binding, attempt_by_id={a_ok: att_ok}, expected_run_id="cache_strict")

            # 2. Tamper sum-preserving contribution swap between two features => rejected by content_sha256 & payload_sha256
            swapped = dict(raw, player_records=[dict(recs[0], shapley_value=0.3), dict(recs[1], shapley_value=0.7)])
            write_json_atomic_strict(cpath, swapped)
            with self.assertRaises(RuntimeError):
                store.load_top_layer_cache_strict(expected_binding=binding, attempt_by_id={a_ok: att_ok}, expected_run_id="cache_strict")

            # Restore valid file, then test wrong-sample / failed attempt reference
            write_json_atomic_strict(cpath, raw)
            bad_att = dict(att_ok, sample_id="s_OTHER")
            with self.assertRaises(RuntimeError):
                store.load_top_layer_cache_strict(expected_binding=binding, attempt_by_id={a_ok: bad_att}, expected_run_id="cache_strict")
            fail_att = dict(att_ok, completion_status="timeout_partial")
            with self.assertRaises(RuntimeError):
                store.load_top_layer_cache_strict(expected_binding=binding, attempt_by_id={a_ok: fail_att}, expected_run_id="cache_strict")

    def test_31_end_to_end_fixture_integration_top_failure_isolation_and_resume(self):
        """R3-05, R3-09 & Section 15F: Full pipeline integration with A_Dense failure isolation, sealed-attempt protection, read-only rebuild, and subset resume."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from sfc_alti.ssp_propagation.config import (
            collect_ssp2_environment,
            configure_strict_determinism,
            ssp2_code_fingerprint,
            ssp2_test_fingerprint,
        )
        from sfc_alti.ssp_propagation.reporting import materialize_run_reports
        from sfc_alti.ssp_propagation.runner import _p0_config_binding, run_ssp2_stage

        model = _make_fixture_bert(num_layers=3, hidden_size=12, num_heads=2)
        sae1 = TopKSAE(activation_dim=12, dict_size=24, k=4).eval().requires_grad_(False)
        sae2 = TopKSAE(activation_dim=12, dict_size=24, k=4).eval().requires_grad_(False)

        class _FixTok:
            cls_token_id = 1
            sep_token_id = 2
            mask_token_id = 3
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = True):
                toks = [4 + (ord(c) % 20) for c in text[:4]]
                return ([1] + toks + [2]) if add_special_tokens else toks

            def __call__(self, text, *args, **kwargs):
                if isinstance(text, (list, tuple)):
                    text = text[0]
                ids = self.encode(text, add_special_tokens=True)
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                    "token_type_ids": torch.zeros((1, len(ids)), dtype=torch.long),
                }

        cfg = load_ssp2_config()
        cfg["model"]["source_layer"] = 1
        cfg["model"]["intermediate_layer"] = 2
        cfg["model"]["expected_num_layers"] = 3
        cfg["model"]["expected_hidden_size"] = 12
        cfg["model"]["dict_size"] = 24
        cfg["model"]["k"] = 4
        cfg["data"]["pilot_sample_count"] = 2
        cfg["runtime"]["warmup_batches"] = 0

        rows = [
            {"sample_id": "val_0", "role": "validation", "label": 1, "text": "good film"},
            {"sample_id": "val_1", "role": "validation", "label": 0, "text": "bad film"},
        ]
        assets = SimpleNamespace(
            model=model,
            tokenizer=_FixTok(),
            saes={1: sae1, 2: sae2},
            device=torch.device("cpu"),
            base_cfg={"backend": "fixture", "max_length": 32, "length_policy": "skip"},
            model_metadata={"model_fingerprint": "fix_mf_1"},
            sae_checkpoint_hashes={1: "sae_h1", 2: "sae_h2"},
            sanity_rows=rows[:1],
            dev_rows=rows,
            hook_verification={"verified": True},
        )

        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = (
            torch.is_deterministic_algorithms_warn_only_enabled()
            if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
            else False
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                cfg["runtime"]["results_root"] = str(Path(td) / "ssp2_out")
                run_id = "e2e_fix_run"
                run_dir = Path(td) / "ssp2_out" / "research" / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                # R4-01: Call formal `configure_strict_determinism` BEFORE collecting environment fingerprint!
                device = torch.device("cpu")
                configure_strict_determinism(seed=int(cfg["data"]["seed"]), device=device)
                env_info = collect_ssp2_environment(
                    device, backend="fixture", compute_dtype=str(cfg["model"].get("dtype", "float32"))
                )
                from sfc_alti.io_utils import canonical_hash
                # Stage valid preflight & P0 gate records inside isolated temp dir (no recursive unittest subprocess)
                write_json_atomic_strict(run_dir / "preflight.json", {
                    "preflight_id": "pf_e2e", "status": "passed",
                    "code_sha256": ssp2_code_fingerprint(), "test_sha256": ssp2_test_fingerprint(),
                    "environment": env_info,
                })
                write_json_atomic_strict(run_dir / "checks.json", {
                    "preflight_id": "pf_e2e", "status": "passed",
                    "code_sha256": ssp2_code_fingerprint(), "test_sha256": ssp2_test_fingerprint(),
                    "p0_config_sha256": canonical_hash(_p0_config_binding(cfg)),
                    "model_fingerprint": "fix_mf_1",
                    "sae_checkpoint_hashes": {"1": "sae_h1", "2": "sae_h2"},
                    "environment": env_info,
                    "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
                })

                # Inject local failure ONLY for A_Dense_Full => B2_Dense_Full gets dependency_failed, while B1 & B2_SAE MUST STILL SUCCEED!
                real_run_a = run_top_layer_A

                def _flaky_top_a(**kwargs):
                    if kwargs.get("method_id") == METHOD_A_DENSE:
                        raise RuntimeError("Simulated local top-layer A_Dense failure")
                    return real_run_a(**kwargs)

                with patch("sfc_alti.ssp_propagation.runner.run_top_layer_A", side_effect=_flaky_top_a):
                    snap = run_ssp2_stage(
                        cfg, assets, run_id=run_id, stage="P2",
                        methods=[METHOD_B1_DENSE, METHOD_B1_SAE, METHOD_B2_DENSE, METHOD_B2_SAE],
                        effective_overrides={"M_A": 2, "M_inner": 2, "batch_size": 16, "balance_method_order": False},
                    )

                self.assertEqual(snap["method_aggregates"][METHOD_B2_DENSE]["dependency_failed_samples"], 2)
                self.assertEqual(snap["method_aggregates"][METHOD_B2_SAE]["on_time_completed_samples"], 2)
                self.assertEqual(snap["method_aggregates"][METHOD_B1_DENSE]["on_time_completed_samples"], 2)
                self.assertEqual(snap["method_aggregates"][METHOD_B1_SAE]["on_time_completed_samples"], 2)
                self.assertTrue((run_dir / "experiment_plan.json").is_file())

                # Read-only snapshot & report rebuild succeed without errors
                snap_ro = build_single_run_snapshot(run_dir, cfg_decision=cfg["decision"])
                self.assertEqual(snap_ro["committed_task_count"], 8)
                materialize_run_reports(run_dir, cfg_decision=cfg["decision"])

                # Legal subset resume skips already-completed B2_SAE without executing new tasks
                snap_resume = run_ssp2_stage(
                    cfg, assets, run_id=run_id, stage="P2",
                    methods=[METHOD_B2_SAE],
                    effective_overrides={"M_A": 2, "M_inner": 2, "batch_size": 16, "balance_method_order": False},
                )
                self.assertEqual(snap_resume["session_meta"]["newly_executed"], 0)
                self.assertEqual(snap_resume["session_meta"]["skipped_existing"], 2)

                # Unplanned method on resume MUST raise RuntimeError
                with self.assertRaises(RuntimeError):
                    run_ssp2_stage(
                        cfg, assets, run_id=run_id, stage="P2",
                        methods=[METHOD_A_SAE],
                        effective_overrides={"M_A": 2, "M_inner": 2, "batch_size": 16, "balance_method_order": False},
                    )
        finally:
            torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

    def test_32_shared_intervention_sealed_attempt_fault_injection(self):
        """R3-05.3 & R4-01: If save_shared_interventions fails AFTER close_attempt, never double-close and preserve original error."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from sfc_alti.io_utils import canonical_hash
        from sfc_alti.ssp_propagation.config import (
            collect_ssp2_environment,
            configure_strict_determinism,
            ssp2_code_fingerprint,
            ssp2_test_fingerprint,
        )
        from sfc_alti.ssp_propagation.runner import _p0_config_binding, run_ssp2_stage

        model = _make_fixture_bert(num_layers=3, hidden_size=12, num_heads=2)
        sae1 = TopKSAE(activation_dim=12, dict_size=24, k=4).eval().requires_grad_(False)
        sae2 = TopKSAE(activation_dim=12, dict_size=24, k=4).eval().requires_grad_(False)

        class _FixTok2:
            cls_token_id = 1
            sep_token_id = 2
            mask_token_id = 3
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = True):
                toks = [4 + (ord(c) % 20) for c in text[:4]]
                return ([1] + toks + [2]) if add_special_tokens else toks

            def __call__(self, text, *args, **kwargs):
                if isinstance(text, (list, tuple)):
                    text = text[0]
                ids = self.encode(text, add_special_tokens=True)
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                    "token_type_ids": torch.zeros((1, len(ids)), dtype=torch.long),
                }

        cfg = load_ssp2_config()
        cfg["model"]["source_layer"] = 1
        cfg["model"]["intermediate_layer"] = 2
        cfg["model"]["expected_num_layers"] = 3
        cfg["model"]["expected_hidden_size"] = 12
        cfg["model"]["dict_size"] = 24
        cfg["model"]["k"] = 4
        cfg["data"]["smoke_sample_count"] = 1
        cfg["runtime"]["warmup_batches"] = 0

        rows = [{"sample_id": "val_0", "role": "validation", "label": 1, "text": "good film"}]
        assets = SimpleNamespace(
            model=model, tokenizer=_FixTok2(), saes={1: sae1, 2: sae2}, device=torch.device("cpu"),
            base_cfg={"backend": "fixture", "max_length": 32, "length_policy": "skip"},
            model_metadata={"model_fingerprint": "fix_mf_2"},
            sae_checkpoint_hashes={1: "sae_h1", 2: "sae_h2"},
            sanity_rows=rows, dev_rows=rows, hook_verification={"verified": True},
        )
        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = (
            torch.is_deterministic_algorithms_warn_only_enabled()
            if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
            else False
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                cfg["runtime"]["results_root"] = str(Path(td) / "ssp2_fi")
                run_id = "fi_sealed_run"
                run_dir = Path(td) / "ssp2_fi" / "research" / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                # R4-01: Call formal `configure_strict_determinism` BEFORE collecting environment fingerprint!
                device = torch.device("cpu")
                configure_strict_determinism(seed=int(cfg["data"]["seed"]), device=device)
                env_info = collect_ssp2_environment(
                    device, backend="fixture", compute_dtype=str(cfg["model"].get("dtype", "float32"))
                )
                write_json_atomic_strict(run_dir / "preflight.json", {
                    "preflight_id": "pf_fi", "status": "passed",
                    "code_sha256": ssp2_code_fingerprint(), "test_sha256": ssp2_test_fingerprint(),
                    "environment": env_info,
                })
                write_json_atomic_strict(run_dir / "checks.json", {
                    "preflight_id": "pf_fi", "status": "passed",
                    "code_sha256": ssp2_code_fingerprint(), "test_sha256": ssp2_test_fingerprint(),
                    "p0_config_sha256": canonical_hash(_p0_config_binding(cfg)),
                    "model_fingerprint": "fix_mf_2",
                    "sae_checkpoint_hashes": {"1": "sae_h1", "2": "sae_h2"},
                    "environment": env_info,
                    "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
                })

                with patch.object(SSP2RunStore, "save_shared_interventions", side_effect=OSError("disk full injected")):
                    with self.assertRaises(OSError) as ctx:
                        run_ssp2_stage(cfg, assets, run_id=run_id, stage="P1", methods=[METHOD_B1_SAE])
                # Original OSError preserved (NOT masked by RuntimeError("Refusing to overwrite already-closed immutable attempt"))!
                self.assertIn("disk full injected", str(ctx.exception))
                store = SSP2RunStore(run_dir, read_only=True)
                atts = store.load_all_attempts(expected_run_id=run_id)
                self.assertEqual(len(atts), 1)
                self.assertTrue(atts[0]["closed"])
                self.assertEqual(atts[0]["completion_status"], "completed_on_time")
        finally:
            torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

    # =========================================================================
    # Category I: R4 Targeted Final Fix Regression Tests (Tests 33-37)
    # =========================================================================

    def test_33_p1_requires_all_eight_smoke_methods_for_diagnostic_ok(self):
        """R4-02: Partial P1 must return DIAGNOSTIC_INCOMPLETE; all 8 P1_SMOKE_METHODS return DIAGNOSTIC_OK; identity mismatch returns DIAGNOSTIC_FAILED."""
        from sfc_alti.ssp_propagation.config import P1_SMOKE_METHODS

        def _populate_p1_run(root: Path, run_id: str, methods_to_commit, *, mismatch_identity: bool = False) -> Path:
            rd = root / run_id
            store = SSP2RunStore(rd, read_only=False)
            spec = _make_full_compat_exec_spec(M_A=16, M_inner=4, seed_A=1043, seed_inner=42)
            write_json_atomic_strict(rd / "preflight.json", {"preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1"})
            write_json_atomic_strict(rd / "checks.json", {
                "preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1", "model_fingerprint": "mf1",
                "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
            })
            write_json_atomic_strict(rd / "sample_ids.json", {
                "dataset": "sst2", "split": "validation",
                "samples": [{"sample_id": "s0", "label": 1, "valid_token_length": 6, "text_sha256": "th0"}],
            })
            write_json_atomic_strict(rd / "manifest.json", {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "stage": "P1",
                "planned_methods": list(methods_to_commit), "preflight_id": "pf1",
                "execution_spec_sha256": "sp_p1", "execution_spec": spec,
            })
            for idx, mid in enumerate(methods_to_commit):
                rep = "Dense" if "Dense" in mid else "SAE"
                tkey = safe_task_key("s0", mid, 1043, 42, 16, 4)
                aid = new_attempt_id("sess", idx + 1)
                store.open_attempt(run_id=run_id, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256="sp_p1", stage="P1", sample_id="s0", method_id=mid)
                store.close_attempt(aid, elapsed_sec=1.0, completion_status="completed_on_time")
                phi_vals = np.array([0.9, 0.1]) if (mismatch_identity and mid == METHOD_B2_ID_SAE) else np.array([0.4, 0.6])
                npz_ref = store.save_player_contributions_npz(
                    tkey, aid, positions=np.array([0, 1]), feature_ids=np.array([1, 2]), type_codes=np.array([0, 0]),
                    phi=phi_vals, marginal_variance=np.zeros(2), standard_error=np.zeros(2),
                    endpoint_delta=np.ones(2), orig_act=np.ones(2), ref_act=np.zeros(2), decoded_increment_norm=np.ones(2),
                )
                diag = {"small_denominator": {"unassigned_abs_share": 0.0, "nonfinite_count": 0}}
                if mid == METHOD_B2_SAE:
                    diag["residual_projection"] = {"nonfinite_count": 0}
                    diag["transient_activations"] = {"evaluated_states": 4}
                store.commit_task_record(tkey, {
                    "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "execution_spec_sha256": "sp_p1",
                    "task_key": tkey, "sample_id": "s0", "method_id": mid, "attempt_id": aid,
                    "source_layer": 11 if mid.startswith("A_") else 10, "intermediate_layer": 11,
                    "representation": rep, "M_A": 16, "M_inner": 4, "seed_A": 1043, "seed_inner": 42,
                    "actual_completed_permutations": 16 if mid.startswith("A_") else 4,
                    "player_count": 2, "player_manifest_hash": f"pm_{rep}_s0", "permutation_prefix_sha256": f"perm_{rep}",
                    "math_valid": True, "status": "completed_on_time",
                    "timing": {"total_wall_clock_time": 1.0, "inner_total_wall_time": 1.0},
                    "player_contributions_ref": npz_ref,
                    "conservation": {"conservation_error": 0.0, "nonfinite_value_count": 0},
                    "diagnostics": diag,
                })
            return rd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Only B1_SAE_Full => DIAGNOSTIC_INCOMPLETE (NOT DIAGNOSTIC_OK!)
            rd_one = _populate_p1_run(root, "p1_only_b1_sae", [METHOD_B1_SAE])
            snap_one = build_single_run_snapshot(rd_one)
            self.assertEqual(snap_one["decision"]["H4"]["status"], "DIAGNOSTIC_INCOMPLETE")

            # 2. All 8 P1_SMOKE_METHODS valid => DIAGNOSTIC_OK
            rd_full = _populate_p1_run(root, "p1_all_8", list(P1_SMOKE_METHODS))
            snap_full = build_single_run_snapshot(rd_full)
            self.assertEqual(snap_full["decision"]["H4"]["status"], "DIAGNOSTIC_OK")

            # 3. Explicit Identity non-equivalence => DIAGNOSTIC_FAILED
            rd_bad_id = _populate_p1_run(root, "p1_bad_id", list(P1_SMOKE_METHODS), mismatch_identity=True)
            snap_bad = build_single_run_snapshot(rd_bad_id)
            self.assertEqual(snap_bad["decision"]["H4"]["status"], "DIAGNOSTIC_FAILED")

    def test_34_h4_paired_completion_rate_gate_24_vs_6_and_full_pass(self):
        """R4-03: 8 samples x 3 seeds: SAE-B2 24/24, SAE-B1 6/24 => H4 MUST be INCONCLUSIVE with 25% paired rate; 24/24 allows PASS."""
        from sfc_alti.ssp_propagation.persistence import build_single_run_experiment_plan
        from sfc_alti.ssp_propagation.reporting import summarize_multi_run_stability

        sids = [f"s{i}" for i in range(8)]
        methods = [METHOD_B1_SAE, METHOD_B2_SAE, METHOD_B2_DENSE]

        def _mk_h4_run(root: Path, run_id: str, seed_in: int, b1_ok_count: int) -> Path:
            rd = root / run_id
            store = SSP2RunStore(rd, read_only=False)
            spec = _make_full_compat_exec_spec(seed_A=1043, seed_inner=seed_in, M_A=64, M_inner=32)
            spec_sha = f"sp_{run_id}"
            write_json_atomic_strict(rd / "preflight.json", {"preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1"})
            write_json_atomic_strict(rd / "checks.json", {
                "preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1", "model_fingerprint": "mf1",
                "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
            })
            write_json_atomic_strict(rd / "sample_ids.json", {
                "dataset": "sst2", "split": "validation",
                "samples": [{"sample_id": s, "label": 1, "valid_token_length": 10, "text_sha256": f"th_{s}"} for s in sids],
            })
            write_json_atomic_strict(rd / "manifest.json", {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "stage": "P3",
                "planned_methods": methods, "preflight_id": "pf1",
                "execution_spec_sha256": spec_sha, "execution_spec": spec,
            })
            store.save_experiment_plan(build_single_run_experiment_plan(
                run_id=run_id, stage="P3", planned_methods=methods, planned_sample_ids=sids,
                source_layer=10, intermediate_layer=11, M_A=64, M_inner=32, seed_A=1043, seed_inner=seed_in,
                execution_spec_sha256=spec_sha,
            ))
            for idx_s, sid in enumerate(sids):
                for m_idx, mid in enumerate(methods):
                    tkey = safe_task_key(sid, mid, 1043, seed_in, 64, 32)
                    aid = new_attempt_id("sess", idx_s * 10 + m_idx + 1)
                    is_to = (mid == METHOD_B1_SAE and idx_s >= b1_ok_count)
                    st = "timeout_partial" if is_to else "completed_on_time"
                    store.open_attempt(run_id=run_id, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256=spec_sha, stage="P3", sample_id=sid, method_id=mid)
                    store.close_attempt(aid, elapsed_sec=60.0 if is_to else 2.0, completion_status=st, timeout_status=is_to)
                    rep = "Dense" if "Dense" in mid else "SAE"
                    npz_ref = None
                    if not is_to:
                        npz_ref = store.save_player_contributions_npz(
                            tkey, aid, positions=np.array([0, 1]), feature_ids=np.array([1, 2]), type_codes=np.array([0, 0]),
                            phi=np.array([0.4, 0.6]), marginal_variance=np.zeros(2), standard_error=np.zeros(2),
                            endpoint_delta=np.ones(2), orig_act=np.ones(2), ref_act=np.zeros(2), decoded_increment_norm=np.ones(2),
                        )
                    store.commit_task_record(tkey, {
                        "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "execution_spec_sha256": spec_sha,
                        "task_key": tkey, "sample_id": sid, "method_id": mid, "attempt_id": aid,
                        "source_layer": 10, "intermediate_layer": 11, "player_layer": 10, "player_space": f"{rep}:L10:all_valid",
                        "representation": rep, "M_A": 64, "M_inner": 32, "seed_A": 1043, "seed_inner": seed_in,
                        "player_manifest_hash": f"pm_{rep}_{sid}", "math_valid": True, "status": st,
                        "timing": {"total_wall_clock_time": 60.0 if is_to else 2.0},
                        "player_contributions_ref": npz_ref,
                        "intervention_eval": None if is_to else {
                            "sample_id": sid, "attempt_id": aid,
                            "joint_metrics": {"mae": 0.10, "mean_abs_true_effect": 1.0},
                            "per_position_contributions": {"total": [0.4, 0.6]},
                        },
                        "diagnostics": {"small_denominator": {"unassigned_abs_share": 0.0, "nonfinite_count": 0}},
                        "conservation": {"nonfinite_value_count": 0},
                    })
            return rd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Partial B1: 2 ok per seed x 3 seeds = 6/24 (25%) vs B2 24/24 => H4 MUST be INCONCLUSIVE!
            r_part = [_mk_h4_run(root, f"part_s{s}", s, b1_ok_count=2) for s in (42, 43, 44)]
            summ_part = summarize_multi_run_stability(r_part, seeds=[42, 43, 44])
            d_part = summ_part["multi_seed_decisions"]["SAE_Mi32_vs_Dense_Mi32_MA64"]
            self.assertAlmostEqual(d_part["b2_vs_b1_paired_completion_rate"], 6.0 / 24.0, places=6)
            self.assertEqual(d_part["decision"]["H4"]["status"], "INCONCLUSIVE")

            # 2. Full B1 & B2 (24/24) with all conditions met => H4 PASS!
            r_full = [_mk_h4_run(root, f"full_s{s}", s, b1_ok_count=8) for s in (42, 43, 44)]
            summ_full = summarize_multi_run_stability(r_full, seeds=[42, 43, 44])
            d_full = summ_full["multi_seed_decisions"]["SAE_Mi32_vs_Dense_Mi32_MA64"]
            self.assertAlmostEqual(d_full["b2_vs_b1_paired_completion_rate"], 1.0, places=6)
            self.assertEqual(d_full["decision"]["H4"]["status"], "PASS")

    def test_35_identity_three_state_and_stale_p0_block_h1_and_h4(self):
        """R4-04: Missing SAE or Dense Identity evidence returns None (never True), blocking H4 PASS; stale P0 blocks BOTH H1 and H4 PASS."""
        from sfc_alti.ssp_propagation.reporting import _audit_run_gates

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, chk_dict, exp_id, exp_gates in (
                ("both_true", {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}}, True, True),
                ("only_sae", {"identity_intermediate_SAE": {"passed": True}}, None, False),
                ("only_dense", {"identity_intermediate_Dense": {"passed": True}}, None, False),
                ("both_missing", {}, None, False),
                ("dense_false", {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": False}}, False, False),
            ):
                rd = root / name
                rd.mkdir(parents=True, exist_ok=True)
                write_json_atomic_strict(rd / "preflight.json", {"preflight_id": "pf1", "status": "passed"})
                write_json_atomic_strict(rd / "checks.json", {"preflight_id": "pf1", "status": "passed", "checks": chk_dict})
                aud = _audit_run_gates(rd, {"preflight_id": "pf1"}, [])
                self.assertIs(aud["p0_identity_passed"], exp_id, f"Failed identity 3-state for {name}")
                self.assertEqual(aud["gates_ok"], exp_gates, f"Failed gates_ok for {name}")

        # H1 passing all stats BUT stale/expired P0 (`run_gates_valid=False`) => H1 INCONCLUSIVE!
        dec_stale = evaluate_phase2_decision_criteria(
            mean_abs_true_joint_effect_by_sample={"s1": 1.0, "s2": 1.0},
            h1_speedup_summary={"paired_speedup": 5.0},
            h1_mae_diff_bootstrap={"confidence_interval": [-0.01, 0.01], "valid_pair_count": 2},
            dense_stability_rel_l1=0.05, sae_stability_rel_l1=0.04,
            dense_completion_rate=1.0, sae_completion_rate=1.0, paired_completion_rate=1.0,
            h4_paired_completion_rate=1.0, run_gates_valid=False,
            h4_b2_minus_b1_bootstrap={"confidence_interval": [-0.01, 0.01], "valid_pair_count": 2},
            h4_unassigned_abs_share_median=0.001, h4_any_nonfinite=False,
            h4_conservation_and_identity_passed=True, h4_p0_valid=False, h4_identity_passed=True, h4_math_valid=True,
            cfg_decision={},
        )
        self.assertEqual(dec_stale["H1"]["status"], "INCONCLUSIVE")
        self.assertEqual(dec_stale["H4"]["status"], "INCONCLUSIVE")

        # H4 passing all stats BUT missing Identity evidence (`h4_identity_passed=None`) => H4 INCONCLUSIVE!
        dec_miss_id = evaluate_phase2_decision_criteria(
            mean_abs_true_joint_effect_by_sample={"s1": 1.0, "s2": 1.0},
            h1_speedup_summary=None, h1_mae_diff_bootstrap=None,
            dense_stability_rel_l1=None, sae_stability_rel_l1=None,
            dense_completion_rate=1.0, sae_completion_rate=1.0,
            h4_paired_completion_rate=1.0, run_gates_valid=True,
            h4_b2_minus_b1_bootstrap={"confidence_interval": [-0.01, 0.01], "valid_pair_count": 2},
            h4_unassigned_abs_share_median=0.001, h4_any_nonfinite=False,
            h4_conservation_and_identity_passed=True, h4_p0_valid=True, h4_identity_passed=None, h4_math_valid=True,
            cfg_decision={},
        )
        self.assertEqual(dec_miss_id["H4"]["status"], "INCONCLUSIVE")

    def test_36_cross_run_config_compatibility_rejects_mismatched_budget_or_batch_size(self):
        """R4-05: Different budget_mode or batch_size across runs MUST raise RuntimeError; normal M/seed grid is allowed."""
        from sfc_alti.ssp_propagation.reporting import summarize_multi_run_stability

        def _mk_cfg_run(root: Path, run_id: str, *, seed_in: int, M_in: int, budget_mode: str, batch_size: int) -> Path:
            rd = root / run_id
            store = SSP2RunStore(rd, read_only=False)
            spec = _make_full_compat_exec_spec(
                seed_A=1043, seed_inner=seed_in, M_A=64, M_inner=M_in, budget_mode=budget_mode, batch_size=batch_size
            )
            write_json_atomic_strict(rd / "manifest.json", {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "stage": "P3",
                "execution_spec_sha256": f"sp_{run_id}", "execution_spec": spec,
            })
            tkey = safe_task_key("s1", METHOD_B2_SAE, 1043, seed_in, 64, M_in)
            aid = new_attempt_id("sess", 1)
            store.open_attempt(run_id=run_id, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256=f"sp_{run_id}", stage="P3", sample_id="s1", method_id=METHOD_B2_SAE)
            store.close_attempt(aid, elapsed_sec=1.0, completion_status="completed_on_time")
            store.commit_task_record(tkey, {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "execution_spec_sha256": f"sp_{run_id}",
                "task_key": tkey, "sample_id": "s1", "method_id": METHOD_B2_SAE, "attempt_id": aid,
                "source_layer": 10, "intermediate_layer": 11, "representation": "SAE",
                "M_A": 64, "M_inner": M_in, "seed_A": 1043, "seed_inner": seed_in,
                "player_manifest_hash": "pm1", "math_valid": True, "status": "completed_on_time",
                "timing": {"total_wall_clock_time": 1.0}, "conservation": {"nonfinite_value_count": 0},
            })
            return rd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r_base = _mk_cfg_run(root, "r_base", seed_in=42, M_in=16, budget_mode="post_hoc_cold_classification", batch_size=128)
            r_ok_m = _mk_cfg_run(root, "r_ok_m", seed_in=43, M_in=32, budget_mode="post_hoc_cold_classification", batch_size=128)
            r_bad_bm = _mk_cfg_run(root, "r_bad_bm", seed_in=43, M_in=16, budget_mode="hard_cold_budget", batch_size=128)
            r_bad_bs = _mk_cfg_run(root, "r_bad_bs", seed_in=43, M_in=16, budget_mode="post_hoc_cold_classification", batch_size=32)

            # Normal varying M_inner and seed_inner => allowed
            summ_ok = summarize_multi_run_stability([r_base, r_ok_m])
            self.assertIn(f"{METHOD_B2_SAE}__MA64__Mi16", summ_ok["groups"])
            self.assertIn(f"{METHOD_B2_SAE}__MA64__Mi32", summ_ok["groups"])

            # Different budget_mode => rejected with clear field name
            with self.assertRaises(RuntimeError) as c_bm:
                summarize_multi_run_stability([r_base, r_bad_bm])
            self.assertIn("budget_mode", str(c_bm.exception))

            # Different batch_size => rejected with clear field name
            with self.assertRaises(RuntimeError) as c_bs:
                summarize_multi_run_stability([r_base, r_bad_bs])
            self.assertIn("batch_size", str(c_bs.exception))

    def test_37_gate_invalidation_updates_summary_and_decision_md_preserving_ledger(self):
        """R4-06: Preflight/P0 invalidation updates BOTH summary.json and decision.md (no stale PASS / DIAGNOSTIC_OK) while preserving raw ledger & session_meta."""
        from sfc_alti.ssp_propagation.runner import _refresh_derived_reports_on_gate_change

        cfg = load_ssp2_config()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Case 1: Formal P2 run with stale PASS in summary.json & decision.md
            rd_p2 = root / "p2_stale"
            store = SSP2RunStore(rd_p2, read_only=False)
            spec = _make_full_compat_exec_spec()
            write_json_atomic_strict(rd_p2 / "preflight.json", {"preflight_id": "pf1", "status": "failed"})
            write_json_atomic_strict(rd_p2 / "checks.json", {"preflight_id": "pf1", "status": "invalidated_by_new_preflight"})
            write_json_atomic_strict(rd_p2 / "sample_ids.json", {
                "dataset": "sst2", "split": "validation",
                "samples": [{"sample_id": "s1", "label": 1, "valid_token_length": 6, "text_sha256": "th1"}],
            })
            write_json_atomic_strict(rd_p2 / "manifest.json", {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": "p2_stale", "stage": "P2",
                "planned_methods": [METHOD_B2_SAE], "preflight_id": "pf1",
                "execution_spec_sha256": "sp_p2", "execution_spec": spec,
            })
            tkey = safe_task_key("s1", METHOD_B2_SAE, 1043, 42, 64, 32)
            aid = new_attempt_id("sess", 1)
            store.open_attempt(run_id="p2_stale", session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256="sp_p2", stage="P2", sample_id="s1", method_id=METHOD_B2_SAE)
            store.close_attempt(aid, elapsed_sec=1.5, completion_status="completed_on_time")
            store.commit_task_record(tkey, {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": "p2_stale", "execution_spec_sha256": "sp_p2",
                "task_key": tkey, "sample_id": "s1", "method_id": METHOD_B2_SAE, "attempt_id": aid,
                "source_layer": 10, "intermediate_layer": 11, "representation": "SAE",
                "M_A": 64, "M_inner": 32, "seed_A": 1043, "seed_inner": 42,
                "actual_completed_permutations": 32, "player_count": 2, "player_manifest_hash": "pm1",
                "math_valid": True, "status": "completed_on_time",
                "timing": {"total_wall_clock_time": 1.5, "inner_total_wall_time": 1.5},
                "conservation": {"conservation_error": 0.0, "nonfinite_value_count": 0},
            })
            # Pre-seed stale PASS summary.json and decision.md
            write_json_atomic_strict(rd_p2 / "summary.json", {
                "run_id": "p2_stale", "stage": "P2",
                "decision": {"H1": {"status": "PASS"}, "H4": {"status": "PASS"}},
                "session_meta": {"session_id": "sess_orig", "newly_executed": 1},
            })
            (rd_p2 / "decision.md").write_text("- **H1**: `PASS` | **H4**: `PASS`\n", encoding="utf-8")

            _refresh_derived_reports_on_gate_change(rd_p2, cfg, reason="preflight_failed")
            new_sum = read_json_strict(rd_p2 / "summary.json")
            new_md = (rd_p2 / "decision.md").read_text(encoding="utf-8")
            self.assertNotEqual(new_sum["decision"]["H1"]["status"], "PASS")
            self.assertNotEqual(new_sum["decision"]["H4"]["status"], "PASS")
            self.assertNotIn("`PASS`", new_md)
            # Raw ledger & session_meta strictly preserved
            self.assertEqual(new_sum["session_meta"]["session_id"], "sess_orig")
            self.assertTrue((rd_p2 / "tasks" / f"{tkey}.json").is_file())
            self.assertTrue((rd_p2 / "attempt_history" / f"{aid}.json").is_file())

            # Case 2: P1 run with stale DIAGNOSTIC_OK invalidated by new preflight => never retains DIAGNOSTIC_OK!
            rd_p1 = root / "p1_stale"
            rd_p1.mkdir(parents=True, exist_ok=True)
            write_json_atomic_strict(rd_p1 / "summary.json", {
                "run_id": "p1_stale", "stage": "P1",
                "decision": {"H1": {"status": "DIAGNOSTIC_ONLY"}, "H4": {"status": "DIAGNOSTIC_OK"}},
            })
            (rd_p1 / "decision.md").write_text("- **H4**: `DIAGNOSTIC_OK`\n", encoding="utf-8")
            _refresh_derived_reports_on_gate_change(rd_p1, cfg, reason="checks_invalidated_by_new_preflight")
            new_p1_sum = read_json_strict(rd_p1 / "summary.json")
            new_p1_md = (rd_p1 / "decision.md").read_text(encoding="utf-8")
            self.assertNotEqual(new_p1_sum["decision"]["H4"]["status"], "DIAGNOSTIC_OK")
            self.assertNotIn("DIAGNOSTIC_OK", new_p1_md)

    def test_38_default_four_method_p2_uses_p0_identity_and_never_false_fails(self):
        """R4-follow-up Issue 1: Default 4-method P2 (CORE_B1_B2_METHODS) relies on valid P0 Identity (H4=PASS); planned-but-missing Identity => INCONCLUSIVE; explicit mismatch => FAIL."""
        from sfc_alti.ssp_propagation.config import CORE_B1_B2_METHODS

        def _make_p2_run(
            root: Path,
            run_id: str,
            planned_methods,
            commit_methods,
            *,
            mismatch_identity: bool = False,
        ) -> Path:
            rd = root / run_id
            store = SSP2RunStore(rd, read_only=False)
            spec = _make_full_compat_exec_spec(M_A=64, M_inner=32, seed_A=1043, seed_inner=42)
            sids = [f"s{i}" for i in range(4)]
            write_json_atomic_strict(rd / "preflight.json", {"preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1"})
            write_json_atomic_strict(rd / "checks.json", {
                "preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1", "model_fingerprint": "mf1",
                "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
            })
            write_json_atomic_strict(rd / "sample_ids.json", {
                "dataset": "sst2", "split": "validation",
                "samples": [{"sample_id": s, "label": 1, "valid_token_length": 10, "text_sha256": f"th_{s}"} for s in sids],
            })
            write_json_atomic_strict(rd / "manifest.json", {
                "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "stage": "P2",
                "planned_methods": list(planned_methods), "preflight_id": "pf1",
                "execution_spec_sha256": f"sp_{run_id}", "execution_spec": spec,
            })
            seq = 0
            for sid in sids:
                for mid in commit_methods:
                    seq += 1
                    rep = "Dense" if "Dense" in mid else "SAE"
                    tkey = safe_task_key(sid, mid, 1043, 42, 64, 32)
                    aid = new_attempt_id("sess", seq)
                    store.open_attempt(
                        run_id=run_id, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1,
                        execution_spec_sha256=f"sp_{run_id}", stage="P2", sample_id=sid, method_id=mid,
                    )
                    store.close_attempt(aid, elapsed_sec=2.0, completion_status="completed_on_time")
                    phi_vals = np.array([0.9, 0.1]) if (mismatch_identity and mid == METHOD_B2_ID_SAE) else np.array([0.4, 0.6])
                    npz_ref = store.save_player_contributions_npz(
                        tkey, aid, positions=np.array([0, 1]), feature_ids=np.array([1, 2]), type_codes=np.array([0, 0]),
                        phi=phi_vals, marginal_variance=np.zeros(2), standard_error=np.zeros(2),
                        endpoint_delta=np.ones(2), orig_act=np.ones(2), ref_act=np.zeros(2), decoded_increment_norm=np.ones(2),
                    )
                    store.commit_task_record(tkey, {
                        "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "execution_spec_sha256": f"sp_{run_id}",
                        "task_key": tkey, "sample_id": sid, "method_id": mid, "attempt_id": aid,
                        "source_layer": 10, "intermediate_layer": 11, "representation": rep,
                        "M_A": 64, "M_inner": 32, "seed_A": 1043, "seed_inner": 42,
                        "actual_completed_permutations": 32, "player_count": 2,
                        "player_manifest_hash": f"pm_{rep}_{sid}", "permutation_prefix_sha256": f"perm_{rep}",
                        "math_valid": True, "status": "completed_on_time",
                        "timing": {"total_wall_clock_time": 2.0, "inner_total_wall_time": 1.5},
                        "player_contributions_ref": npz_ref,
                        "intervention_eval": {
                            "sample_id": sid, "attempt_id": aid,
                            "joint_metrics": {"mae": 0.10, "mean_abs_true_effect": 1.0},
                            "single_metrics": {"mae": 0.08, "mean_abs_true_effect": 1.0},
                            "per_position_contributions": {"total": [0.4, 0.6]},
                        },
                        "diagnostics": {"small_denominator": {"unassigned_abs_share": 0.0, "nonfinite_count": 0}},
                        "conservation": {"conservation_error": 0.0, "nonfinite_value_count": 0},
                    })
            return rd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Default 4-method P2 (no Identity planned) + valid P0 => H4 MUST be PASS (never false FAIL!)
            rd_core = _make_p2_run(root, "p2_core4", list(CORE_B1_B2_METHODS), list(CORE_B1_B2_METHODS))
            snap_core = build_single_run_snapshot(rd_core, bootstrap_repetitions=200)
            self.assertEqual(snap_core["identity_verification"], {})
            self.assertEqual(snap_core["decision"]["H4"]["status"], "PASS")

            # 2. Explicitly planned Identity_SAE but not completed => INCONCLUSIVE (not PASS, not FAIL)
            rd_plan_miss = _make_p2_run(
                root, "p2_plan_id_miss", list(CORE_B1_B2_METHODS) + [METHOD_B2_ID_SAE], list(CORE_B1_B2_METHODS)
            )
            snap_miss = build_single_run_snapshot(rd_plan_miss, bootstrap_repetitions=200)
            self.assertIsNone(snap_miss["identity_verification"]["SAE"]["all_passed"])
            self.assertEqual(snap_miss["decision"]["H4"]["status"], "INCONCLUSIVE")

            # 3. Explicitly executed Identity_SAE with non-equivalent phi => FAIL
            rd_bad = _make_p2_run(
                root,
                "p2_plan_id_bad",
                list(CORE_B1_B2_METHODS) + [METHOD_B2_ID_SAE],
                list(CORE_B1_B2_METHODS) + [METHOD_B2_ID_SAE],
                mismatch_identity=True,
            )
            snap_bad = build_single_run_snapshot(rd_bad, bootstrap_repetitions=200)
            self.assertIs(snap_bad["identity_verification"]["SAE"]["all_passed"], False)
            self.assertEqual(snap_bad["decision"]["H4"]["status"], "FAIL")

    def test_39_h4_same_seed_finite_mae_pairing_and_missing_math_valid_unverified(self):
        """R4-follow-up Issues 2 & 3: Cross-seed misaligned missing MAE must NOT pair across different seeds or pass H4; missing math_valid must NOT default to valid."""
        from sfc_alti.ssp_propagation.config import CORE_B1_B2_METHODS
        from sfc_alti.ssp_propagation.persistence import build_single_run_experiment_plan
        from sfc_alti.ssp_propagation.reporting import (
            _classify_task_bucket,
            _is_valid_on_time_task,
            summarize_multi_run_stability,
        )

        # Part C (direct unit check): missing math_valid is NEVER treated as valid
        rec_missing_mv = {"status": "completed_on_time"}
        self.assertFalse(_is_valid_on_time_task(rec_missing_mv))
        self.assertEqual(_classify_task_bucket(rec_missing_mv), "math_unverified")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Part A: Multi-run misaligned MAE counterexample (seed 42: B2=0.20, B1=None; seed 43: B2=None, B1=0.15; seed 44: B2=0.10, B1=0.12)
            mae_table = {
                (42, METHOD_B2_SAE): 0.20,
                (42, METHOD_B1_SAE): None,
                (43, METHOD_B2_SAE): None,
                (43, METHOD_B1_SAE): 0.15,
                (44, METHOD_B2_SAE): 0.10,
                (44, METHOD_B1_SAE): 0.12,
            }
            methods = [METHOD_B1_SAE, METHOD_B2_SAE, METHOD_B2_DENSE]
            run_dirs = []
            for seed_in in (42, 43, 44):
                run_id = f"misalign_s{seed_in}"
                rd = root / run_id
                store = SSP2RunStore(rd, read_only=False)
                spec = _make_full_compat_exec_spec(seed_A=1043, seed_inner=seed_in, M_A=64, M_inner=32)
                spec_sha = f"sp_{run_id}"
                write_json_atomic_strict(rd / "preflight.json", {"preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1"})
                write_json_atomic_strict(rd / "checks.json", {
                    "preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1", "model_fingerprint": "mf1",
                    "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
                })
                write_json_atomic_strict(rd / "sample_ids.json", {
                    "dataset": "sst2", "split": "validation",
                    "samples": [{"sample_id": "s0", "label": 1, "valid_token_length": 10, "text_sha256": "th_s0"}],
                })
                write_json_atomic_strict(rd / "manifest.json", {
                    "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "stage": "P3",
                    "planned_methods": methods, "preflight_id": "pf1",
                    "execution_spec_sha256": spec_sha, "execution_spec": spec,
                })
                store.save_experiment_plan(build_single_run_experiment_plan(
                    run_id=run_id, stage="P3", planned_methods=methods, planned_sample_ids=["s0"],
                    source_layer=10, intermediate_layer=11, M_A=64, M_inner=32, seed_A=1043, seed_inner=seed_in,
                    execution_spec_sha256=spec_sha,
                ))
                for m_idx, mid in enumerate(methods):
                    rep = "Dense" if "Dense" in mid else "SAE"
                    tkey = safe_task_key("s0", mid, 1043, seed_in, 64, 32)
                    aid = new_attempt_id("sess", m_idx + 1)
                    store.open_attempt(run_id=run_id, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256=spec_sha, stage="P3", sample_id="s0", method_id=mid)
                    store.close_attempt(aid, elapsed_sec=2.0, completion_status="completed_on_time")
                    npz_ref = store.save_player_contributions_npz(
                        tkey, aid, positions=np.array([0, 1]), feature_ids=np.array([1, 2]), type_codes=np.array([0, 0]),
                        phi=np.array([0.4, 0.6]), marginal_variance=np.zeros(2), standard_error=np.zeros(2),
                        endpoint_delta=np.ones(2), orig_act=np.ones(2), ref_act=np.zeros(2), decoded_increment_norm=np.ones(2),
                    )
                    mae_val = mae_table.get((seed_in, mid), 0.10)
                    store.commit_task_record(tkey, {
                        "schema_version": SSP2_SCHEMA_VERSION, "run_id": run_id, "execution_spec_sha256": spec_sha,
                        "task_key": tkey, "sample_id": "s0", "method_id": mid, "attempt_id": aid,
                        "source_layer": 10, "intermediate_layer": 11, "player_layer": 10, "player_space": f"{rep}:L10:all_valid",
                        "representation": rep, "M_A": 64, "M_inner": 32, "seed_A": 1043, "seed_inner": seed_in,
                        "player_manifest_hash": f"pm_{rep}_s0", "math_valid": True, "status": "completed_on_time",
                        "timing": {"total_wall_clock_time": 2.0}, "player_contributions_ref": npz_ref,
                        "intervention_eval": {
                            "sample_id": "s0", "attempt_id": aid,
                            "joint_metrics": {"mae": mae_val, "mean_abs_true_effect": 1.0},
                            "per_position_contributions": {"total": [0.4, 0.6]},
                        },
                        "diagnostics": {"small_denominator": {"unassigned_abs_share": 0.0, "nonfinite_count": 0}},
                        "conservation": {"nonfinite_value_count": 0},
                    })
                run_dirs.append(rd)

            summ = summarize_multi_run_stability(run_dirs, seeds=[42, 43, 44], bootstrap_repetitions=200)
            pk = "SAE_Mi32_vs_Dense_Mi32_MA64"
            dec_entry = summ["multi_seed_decisions"][pk]
            # Task-level pairing is 3/3 (100%), but valid finite MAE pairing is ONLY seed 44 (1/3)!
            self.assertAlmostEqual(dec_entry["b2_vs_b1_task_paired_completion_rate"], 1.0, places=6)
            self.assertAlmostEqual(dec_entry["b2_vs_b1_paired_completion_rate"], 1.0 / 3.0, places=6)
            self.assertEqual(dec_entry["decision"]["H4"]["status"], "INCONCLUSIVE")
            # Observed MAE diff MUST be seed 44 only (0.10 - 0.12 = -0.02), NEVER cross-seed (+0.015)!
            self.assertAlmostEqual(dec_entry["mae_diff_b2_minus_b1"]["mean"], -0.02, places=6)

            # Part B & C (single-run): missing MAE on B1_SAE OR missing math_valid field on B2_SAE => INCONCLUSIVE
            for case_name, drop_mae, drop_math_valid in (
                ("single_missing_mae", True, False),
                ("single_missing_mv", False, True),
            ):
                rd_s = root / case_name
                st_s = SSP2RunStore(rd_s, read_only=False)
                spec_s = _make_full_compat_exec_spec(M_A=64, M_inner=32, seed_A=1043, seed_inner=42)
                write_json_atomic_strict(rd_s / "preflight.json", {"preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1"})
                write_json_atomic_strict(rd_s / "checks.json", {
                    "preflight_id": "pf1", "status": "passed", "code_sha256": "c1", "test_sha256": "t1", "model_fingerprint": "mf1",
                    "checks": {"identity_intermediate_SAE": {"passed": True}, "identity_intermediate_Dense": {"passed": True}},
                })
                write_json_atomic_strict(rd_s / "sample_ids.json", {
                    "dataset": "sst2", "split": "validation",
                    "samples": [{"sample_id": "s0", "label": 1, "valid_token_length": 10, "text_sha256": "th_s0"}],
                })
                write_json_atomic_strict(rd_s / "manifest.json", {
                    "schema_version": SSP2_SCHEMA_VERSION, "run_id": case_name, "stage": "P2",
                    "planned_methods": list(CORE_B1_B2_METHODS), "preflight_id": "pf1",
                    "execution_spec_sha256": f"sp_{case_name}", "execution_spec": spec_s,
                })
                for idx_m, mid in enumerate(CORE_B1_B2_METHODS):
                    rep = "Dense" if "Dense" in mid else "SAE"
                    tkey = safe_task_key("s0", mid, 1043, 42, 64, 32)
                    aid = new_attempt_id("sess", idx_m + 1)
                    st_s.open_attempt(run_id=case_name, session_id="sess", task_key=tkey, attempt_id=aid, attempt_number=1, execution_spec_sha256=f"sp_{case_name}", stage="P2", sample_id="s0", method_id=mid)
                    st_s.close_attempt(aid, elapsed_sec=2.0, completion_status="completed_on_time")
                    rec_payload = {
                        "schema_version": SSP2_SCHEMA_VERSION, "run_id": case_name, "execution_spec_sha256": f"sp_{case_name}",
                        "task_key": tkey, "sample_id": "s0", "method_id": mid, "attempt_id": aid,
                        "source_layer": 10, "intermediate_layer": 11, "representation": rep,
                        "M_A": 64, "M_inner": 32, "seed_A": 1043, "seed_inner": 42,
                        "actual_completed_permutations": 32, "player_count": 2,
                        "player_manifest_hash": f"pm_{rep}_s0", "status": "completed_on_time",
                        "timing": {"total_wall_clock_time": 2.0, "inner_total_wall_time": 1.5},
                        "intervention_eval": {
                            "sample_id": "s0", "attempt_id": aid,
                            "joint_metrics": {
                                "mae": None if (drop_mae and mid == METHOD_B1_SAE) else 0.10,
                                "mean_abs_true_effect": 1.0,
                            },
                            "single_metrics": {"mae": 0.08, "mean_abs_true_effect": 1.0},
                            "per_position_contributions": {"total": [0.4, 0.6]},
                        },
                        "diagnostics": {"small_denominator": {"unassigned_abs_share": 0.0, "nonfinite_count": 0}},
                        "conservation": {"conservation_error": 0.0, "nonfinite_value_count": 0},
                    }
                    if not (drop_math_valid and mid == METHOD_B2_SAE):
                        rec_payload["math_valid"] = True
                    st_s.commit_task_record(tkey, rec_payload)
                snap_s = build_single_run_snapshot(rd_s, bootstrap_repetitions=200)
                self.assertEqual(snap_s["decision"]["H4"]["status"], "INCONCLUSIVE")
                if drop_mae:
                    self.assertAlmostEqual(snap_s["paired_comparisons"]["B2_SAE_vs_B1_SAE"]["paired_mae_completion_rate"], 0.0, places=6)
                if drop_math_valid:
                    self.assertEqual(snap_s["method_aggregates"][METHOD_B2_SAE]["on_time_completed_samples"], 0)
                    self.assertEqual(snap_s["method_aggregates"][METHOD_B2_SAE]["math_unverified_samples"], 1)


if __name__ == "__main__":
    unittest.main()
