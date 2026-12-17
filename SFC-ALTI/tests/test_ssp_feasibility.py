"""Unit and integration test suite for SSP v1 Stage S0 & S1 (`sfc_alti/ssp_feasibility`, schema v2.0).

Covers all 18 mandatory Stage S0 mathematical & BERT-segment equivalence checks plus
full verification of R1, R2, R3, R4, and P1 acceptance & regression requirements:
  - Tests 01–18: Mathematical FP64 (1e-8) and BERT/SAE FP32 (1e-4) equivalence checks.
  - Tests 19–22: OOM retry no-double-counting, controllable clock boundaries, endpoint tamper
                 detection, and strict deterministic prefix + Dense scatter parity.
  - Tests 23–24: S0 gate hardening, single-config lock, atomic recovery, fixed 8-sample denominator.
  - Tests 25–28 (Cat A): Execution environment binding (CPU vs CUDA, GPU/Torch/dtype/determinism),
                 foreign/corrupt/mismatched/duplicate task rejection, valid staged A->B1 resume.
  - Tests 29–32 (Cat B): Exact 65s + 30s + 5s = 100s cumulative budget, exception & shared-intervention
                 failure billing, crash recovery, unresolved in-progress block, concurrent write lock.
  - Tests 33–35 (Cat C): Full 64-task accounting (B1 budget-exhausted 0/8 vs pending, exception as
                 attempted/failed), read-only viewing immutability (warmup/session preservation),
                 S0 crash decision invalidation, and zero-valid-pair null speedup.
  - Tests 36–38 (Cat D): Complete config fingerprint invalidation, unified trial/S1 parameter
                 resolution, formal preflight gate rejections (missing/failed/skipped/stale),
                 and strict determinism probe failure when determinism is disabled.
  - Tests 39–40 (Cat E): Zero-player logical=physical=1, 1-player, duplicate perms, mid-perm
                 aborted prefix unique count, large-n upper-bound fallback, and zero-division guard.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import unittest
from unittest import mock
from uuid import uuid4

import torch

from sfc_alti.config import setup_environment
from sfc_alti.io_utils import canonical_hash, write_json
from sfc_alti.ssp_feasibility.assets import (
    SSP_SCHEMA_VERSION,
    collect_execution_environment,
    config_resolved_fingerprint,
    configure_strict_determinism,
    load_ssp_assets,
    load_ssp_config,
    resolve_effective_execution_params,
)
from sfc_alti.ssp_feasibility.representations import (
    build_player_set,
    reconstruct_hidden_from_coalition,
)
from sfc_alti.ssp_feasibility.runner import (
    load_s1_summary_readonly,
    materialize_run_tables_from_tasks,
    require_preflight_gate,
    require_s0_gate,
    resolve_ssp_run_dir,
    run_dir_write_lock,
    run_preflight_unit_tests,
    run_s0_stage,
    run_s1_stage,
    run_single_sample_trial,
    summarize_s1_run,
)
from sfc_alti.ssp_feasibility.sanity import (
    EndpointVerificationError,
    run_model_s0_checks,
    run_synthetic_math_s0_checks,
    run_systems_and_negative_s0_checks,
    verify_sample_endpoints_and_conservation,
)
from sfc_alti.ssp_feasibility.shapley import (
    generate_nested_permutations,
    permutation_shapley,
)


def _seed_valid_preflight(run_dir: Path, fcfg: dict, device: torch.device, backend: str = "fixture") -> dict:
    """Persist a legitimate preflight record without spawning recursive unittest subprocesses."""
    return run_preflight_unit_tests(
        run_dir=run_dir,
        fcfg=fcfg,
        device=device,
        backend=backend,
        test_runner_fn=lambda: {
            "tests_run": 40,
            "passed_count": 40,
            "failed_count": 0,
            "error_count": 0,
            "skipped_count": 0,
            "returncode": 0,
            "test_names": ["test_01_linear_function_exact_shapley"],
        },
    )


class TestSSPFeasibilityS0AndSystems(unittest.TestCase):
    """Comprehensive S0 mathematical + BERT fixture + R1/R2/R3/R4/P1 regression tests."""

    @classmethod
    def setUpClass(cls) -> None:
        setup_environment()
        torch.set_num_threads(2)
        configure_strict_determinism(seed=42, device="cpu")
        cls.fcfg = load_ssp_config()
        cls.assets = load_ssp_assets(
            fcfg=cls.fcfg,
            device="cpu",
            sae_set="topk_k64_x16",
            layers=[0, 1],
            backend_override="fixture",
        )
        cls.synth_results = run_synthetic_math_s0_checks(atol=1e-8, rtol=1e-8)
        cls.model_results = run_model_s0_checks(cls.assets, atol=1e-4, rtol=1e-4, num_sanity_rows=3)
        cls.sys_results = run_systems_and_negative_s0_checks(device=cls.assets.device)

    def test_01_linear_function_exact_shapley(self) -> None:
        res = self.synth_results["01_linear_exact_shapley"]
        self.assertTrue(res["passed"], msg=str(res))
        self.assertLessEqual(res["max_abs_error"], 1e-8)

    def test_02_bilinear_function_interaction_shapley(self) -> None:
        res = self.synth_results["02_bilinear_interaction_shapley"]
        self.assertTrue(res["passed"], msg=str(res))
        self.assertLessEqual(res["max_abs_error"], 1e-8)

    def test_03_dummy_player_zero_and_active_invariance(self) -> None:
        res = self.synth_results["03_dummy_player_zero_and_invariance"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_04_empty_coalition_recovers_reference(self) -> None:
        self.assertTrue(self.synth_results["04_empty_coalition_recovers_reference_fp64"]["passed"])
        self.assertTrue(self.model_results["04_05_real_model_endpoint_reconstruction"]["passed"])

    def test_05_full_coalition_recovers_original(self) -> None:
        self.assertTrue(self.synth_results["05_full_coalition_recovers_original_fp64"]["passed"])
        self.assertTrue(self.model_results["04_05_real_model_endpoint_reconstruction"]["passed"])

    def test_06_dense_full_increment_reconstruction(self) -> None:
        res = self.synth_results["06_dense_full_increment_reconstruction"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_07_sae_full_increment_reconstruction(self) -> None:
        res = self.synth_results["07_sae_full_increment_reconstruction"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_08_top_m_and_separate_completion_reconstruction(self) -> None:
        res = self.synth_results["08_top_m_and_completion_reconstruction"]
        self.assertTrue(res["passed"], msg=str(res))
        self.assertTrue(res["separate_error_and_remainder"])

    def test_09_sae_input_scale_and_decoder_bias_handling(self) -> None:
        res = self.synth_results["09_sae_input_scale_and_bias_handling"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_10_exact_vs_all_permutations_consistency(self) -> None:
        res = self.synth_results["10_exact_vs_full_permutation_shapley"]
        self.assertTrue(res["passed"], msg=str(res))
        self.assertLessEqual(res["max_abs_error"], 1e-8)

    def test_11_same_permutation_batch_size_invariance(self) -> None:
        self.assertTrue(self.synth_results["11_batch_size_invariance_fp64"]["passed"])
        self.assertTrue(self.model_results["11_real_bert_batch_size_invariance_fp32"]["passed"])

    def test_12_weighted_scalarization_vs_explicit_matrix(self) -> None:
        res = self.synth_results["12_weighted_scalarization_linearity"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_13_cancellation_and_zero_difference(self) -> None:
        res = self.synth_results["13_cancellation_and_zero_difference"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_14_bert_top_layer_local_forward_equivalence(self) -> None:
        res = self.model_results["14_bert_l11_local_forward_equivalence"]
        self.assertTrue(res["passed"], msg=str(res))
        self.assertLessEqual(res["max_abs_error_cls_only"], 1e-4)

    def test_15_bert_cross_layer_local_forward_equivalence(self) -> None:
        res = self.model_results["15_bert_l10_local_forward_equivalence"]
        self.assertTrue(res["passed"], msg=str(res))
        self.assertLessEqual(res["max_abs_error_logits"], 1e-4)

    def test_16_multi_sample_padding_and_attention_mask(self) -> None:
        res = self.model_results["16_padded_batch_and_attention_mask_equivalence"]
        self.assertTrue(res["passed"], msg=str(res))
        self.assertTrue(res["mask_reference_preserves_cls_sep_pad"])

    def test_17_seed_reproducibility_and_nested_prefixes(self) -> None:
        res = self.synth_results["17_seed_reproducibility_and_nested_prefixes"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_18_position_grouping_and_common_intervention_equivalence(self) -> None:
        self.assertTrue(self.synth_results["18_position_grouping_and_intervention_equivalence_fp64"]["passed"])
        self.assertTrue(self.model_results["18_real_model_position_intervention_state_equivalence"]["passed"])
        self.assertTrue(self.model_results["18_real_bert_intervention_pipeline_sanity"]["passed"])

    def test_19_oom_retry_never_double_counts_marginals(self) -> None:
        res = self.sys_results["19_oom_retry_no_double_counting"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_20_controllable_clock_budget_boundaries_and_exact_unique_count(self) -> None:
        res = self.sys_results["20_controllable_clock_and_unique_coalition_boundaries"]
        self.assertTrue(res["passed"], msg=str(res))

    def test_21_endpoint_tamper_negative_detection(self) -> None:
        res = self.sys_results["21_endpoint_tamper_negative_detection"]
        self.assertTrue(res["passed"], msg=str(res))
        with self.assertRaises(EndpointVerificationError):
            verify_sample_endpoints_and_conservation(0.0, 1.0, 1.0, reference_margin=0.05, original_margin=1.0, atol=1e-4)

    def test_22_deterministic_prefix_probe_and_dense_pure_scatter_parity(self) -> None:
        res = self.sys_results["22_device_deterministic_prefix_probe"]
        self.assertTrue(res["passed"], msg=str(res))

        gen = torch.Generator(device="cpu").manual_seed(2222)
        h0 = torch.randn((4, 12), generator=gen, dtype=torch.float64)
        h1 = torch.randn((4, 12), generator=gen, dtype=torch.float64)
        W = torch.randn((4, 12), generator=gen, dtype=torch.float64)
        ps = build_player_set("Dense_Full", layer=0, h_orig=h1, h_ref=h0, target_positions=(0, 1, 2, 3))
        self.assertEqual(ps.storage_mode, "dense_coord_pure")

        def vfn(bh: torch.Tensor) -> torch.Tensor:
            z = (bh * W.unsqueeze(0)).sum(dim=-1)
            return torch.tanh(z[:, 0] + z[:, 1]) * torch.cos(z[:, 2] - z[:, 3])

        perms = generate_nested_permutations(ps.num_players, 3, seed=77)
        fast_out = permutation_shapley(
            ps, vfn, num_permutations=3, batch_size=7, per_sample_timeout_sec=None,
            telescoping_atol=1e-10, permutations_override=perms,
        )
        assert fast_out.phi is not None

        naive_sum = torch.zeros(ps.num_players, dtype=torch.float64)
        for p_row in perms.tolist():
            cur_coal: list[int] = []
            prev_v = float(vfn(reconstruct_hidden_from_coalition(ps, []).unsqueeze(0)).item())
            for pid in p_row:
                cur_coal.append(pid)
                cur_v = float(vfn(reconstruct_hidden_from_coalition(ps, cur_coal).unsqueeze(0)).item())
                naive_sum[pid] += cur_v - prev_v
                prev_v = cur_v
        naive_phi = naive_sum / 3.0
        self.assertLessEqual(float((fast_out.phi - naive_phi).abs().max().item()), 1e-10)

    def test_23_s0_gate_hardening_all_rejection_modes(self) -> None:
        rid_a = f"unittest_gate_a_{uuid4().hex[:8]}"
        rid_b = f"unittest_gate_b_{uuid4().hex[:8]}"
        dir_a = resolve_ssp_run_dir(self.fcfg, run_id=rid_a, fixture=True, allow_existing=False)
        dir_b = resolve_ssp_run_dir(self.fcfg, run_id=rid_b, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(dir_a, self.fcfg, self.assets.device, backend="fixture")
            s0_out = run_s0_stage(self.assets, dir_a)
            self.assertTrue(s0_out["s0_passed"])
            require_s0_gate(dir_a, self.assets)
            trial_res = run_single_sample_trial(
                self.assets, dir_a, slice_name="A", methods=("Dense_Top32",), num_permutations=2, batch_size=8
            )
            self.assertEqual(len(trial_res["results"]), 1)

            with mock.patch("sfc_alti.ssp_feasibility.runner.ssp_code_fingerprint", return_value="modified_code_sha"):
                with self.assertRaises(RuntimeError):
                    require_s0_gate(dir_a, self.assets)
                with self.assertRaises(RuntimeError):
                    run_single_sample_trial(self.assets, dir_a, slice_name="A", methods=("Dense_Top32",))

            shutil.copy2(dir_a / "preflight.json", dir_b / "preflight.json")
            shutil.copy2(dir_a / "checks.json", dir_b / "checks.json")
            shutil.copy2(dir_a / "manifest.json", dir_b / "manifest.json")
            with self.assertRaises(RuntimeError):
                require_s0_gate(dir_b, self.assets)

            mutated_assets = copy.copy(self.assets)
            mutated_dev = [dict(r) for r in self.assets.dev_rows]
            mutated_dev[0]["text"] = mutated_dev[0]["text"] + " tampered suffix"
            mutated_assets.dev_rows = mutated_dev
            with self.assertRaises(RuntimeError):
                require_s0_gate(dir_a, mutated_assets)

            switched_sae_assets = copy.copy(self.assets)
            switched_sae_assets.sae_checkpoint_hashes = {0: "new_hash_0", 1: "new_hash_1"}
            with self.assertRaises(RuntimeError):
                require_s0_gate(dir_a, switched_sae_assets)

            orig_checks = json.loads((dir_a / "checks.json").read_text(encoding="utf-8"))
            write_json(dir_a / "checks.json", {**orig_checks, "systems_checks_passed": False})
            with self.assertRaises(RuntimeError):
                require_s0_gate(dir_a, self.assets)
            write_json(dir_a / "checks.json", orig_checks)
            require_s0_gate(dir_a, self.assets)

            with mock.patch("sfc_alti.ssp_feasibility.runner.run_all_s0_checks", side_effect=RuntimeError("mid-S0 boom")):
                with self.assertRaises(RuntimeError):
                    run_s0_stage(self.assets, dir_a)
            after_crash = json.loads((dir_a / "checks.json").read_text(encoding="utf-8"))
            self.assertEqual(after_crash["status"], "error")
            self.assertFalse(after_crash["s0_passed"])
            with self.assertRaises(RuntimeError):
                require_s0_gate(dir_a, self.assets)
        finally:
            shutil.rmtree(dir_a, ignore_errors=True)
            shutil.rmtree(dir_b, ignore_errors=True)

    def test_24_single_config_lock_atomic_recovery_and_fixed_8_denominator(self) -> None:
        rid_main = f"unittest_resume_{uuid4().hex[:8]}"
        rid_bud = f"unittest_budget_{uuid4().hex[:8]}"
        dir_main = resolve_ssp_run_dir(self.fcfg, run_id=rid_main, fixture=True, allow_existing=False)
        dir_bud = resolve_ssp_run_dir(self.fcfg, run_id=rid_bud, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(dir_main, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, dir_main)

            s1_first = run_s1_stage(
                self.assets, dir_main, slices=("B1",), methods=("Dense_Top32", "SAE_Top32"),
                num_permutations=2, seed=42, batch_size=16,
            )
            self.assertEqual(s1_first["planned_s1_samples"], 8)
            self.assertEqual(s1_first["session_newly_executed"], 16)
            s1_repeat = run_s1_stage(
                self.assets, dir_main, slices=("B1",), methods=("Dense_Top32", "SAE_Top32"),
                num_permutations=2, seed=42, batch_size=16,
            )
            self.assertEqual(s1_repeat["session_newly_executed"], 0)
            self.assertEqual(s1_repeat["session_skipped_existing"], 16)

            with self.assertRaises(RuntimeError):
                run_s1_stage(
                    self.assets, dir_main, slices=("B1",), methods=("SAE_Top32",),
                    num_permutations=4, seed=42, batch_size=16,
                )

            (dir_main / "tasks" / "stray.json.tmp-9999").write_text("{corrupt", encoding="utf-8")
            (dir_main / "interventions.jsonl").write_text("", encoding="utf-8")
            m_rows, i_rows, _ = materialize_run_tables_from_tasks(dir_main)
            self.assertEqual(len(m_rows), 16)
            self.assertEqual(len(i_rows), 16)

            # Budget exhaustion test built legitimately INSIDE dir_bud (zero foreign file copies!)
            _seed_valid_preflight(dir_bud, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, dir_bud)
            fcfg_tight = copy.deepcopy(self.fcfg)
            # Budget = 100s; use controllable clock advancing 55s per task -> 2 tasks = 110s >= 100s -> stops!
            fcfg_tight["runtime"]["s1_total_budget_gpu_hours"] = 100.0 / 3600.0
            assets_tight = copy.copy(self.assets)
            assets_tight.fcfg = fcfg_tight

            fake_t = [0.0]

            def _clk() -> float:
                return fake_t[0]

            orig_run_one = __import__("sfc_alti.ssp_feasibility.runner", fromlist=["_run_one_method_on_sample"])._run_one_method_on_sample

            def _timed_run_one(*args, **kwargs):
                m_rec, i_rec, f_rec = orig_run_one(*args, **kwargs)
                fake_t[0] += 55.0
                m_rec["total_wall_clock_time"] = 55.0
                return m_rec, i_rec, f_rec

            with mock.patch("sfc_alti.ssp_feasibility.runner._run_one_method_on_sample", side_effect=_timed_run_one):
                sum_bud = run_s1_stage(
                    assets_tight, dir_bud, slices=("A",), methods=("Dense_Top32",),
                    num_permutations=2, seed=42, batch_size=16, clock_fn=_clk,
                )
            self.assertTrue(sum_bud["budget_exhausted"])
            agg_d = sum_bud["s1_aggregates"]["A"]["Dense_Top32"]
            self.assertEqual(agg_d["planned_samples"], 8)
            self.assertEqual(agg_d["on_time_completed_samples"], 2)
            self.assertEqual(agg_d["unexecuted_budget_exhausted_samples"], 6)
            self.assertAlmostEqual(agg_d["on_time_completion_rate"], 2.0 / 8.0, places=8)
        finally:
            shutil.rmtree(dir_main, ignore_errors=True)
            shutil.rmtree(dir_bud, ignore_errors=True)

    # =========================================================================
    # Category A: Execution Environment Binding & Task Provenance Integrity
    # =========================================================================

    def test_25_environment_binding_rejects_cpu_cuda_gpu_torch_dtype_determinism_mismatch(self) -> None:
        rid = f"unittest_env_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, rdir)

            base_env = collect_execution_environment(self.assets.device, backend="fixture", compute_dtype="float32")
            mutations = [
                ("device_type", "cuda"),
                ("gpu_name", "NVIDIA A100-SXM4-80GB"),
                ("torch_version", "2.99.0+cu128"),
                ("compute_dtype", "float16"),
                ("deterministic_algorithms_enabled", False),
            ]
            for field, bad_val in mutations:
                mut_env = copy.deepcopy(base_env)
                mut_env["binding"][field] = bad_val
                mut_env["environment_fingerprint_sha256"] = canonical_hash(mut_env["binding"])
                with mock.patch("sfc_alti.ssp_feasibility.runner.collect_execution_environment", return_value=mut_env):
                    with self.assertRaises(RuntimeError, msg=f"Expected rejection for mutated {field}"):
                        require_s0_gate(rdir, self.assets)
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    def test_26_task_provenance_rejects_foreign_spec_corrupt_duplicate_bad_sample_and_mismatch(self) -> None:
        rid_a = f"unittest_prov_a_{uuid4().hex[:8]}"
        rid_b = f"unittest_prov_b_{uuid4().hex[:8]}"
        dir_a = resolve_ssp_run_dir(self.fcfg, run_id=rid_a, fixture=True, allow_existing=False)
        dir_b = resolve_ssp_run_dir(self.fcfg, run_id=rid_b, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(dir_a, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, dir_a)
            run_s1_stage(self.assets, dir_a, slices=("A",), methods=("Dense_Top32",), num_permutations=2, batch_size=16)

            _seed_valid_preflight(dir_b, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, dir_b)

            tf_src = sorted((dir_a / "tasks").glob("A__*__Dense_Top32.json"))[0]
            orig_payload = json.loads(tf_src.read_text(encoding="utf-8"))

            # 1. Foreign task copied from dir_a to dir_b -> REJECTED!
            shutil.copy2(tf_src, dir_b / "tasks" / tf_src.name)
            with self.assertRaises(RuntimeError):
                materialize_run_tables_from_tasks(dir_b)
            (dir_b / "tasks" / tf_src.name).unlink()

            # 2. Wrong execution_spec_sha256 -> REJECTED!
            write_json(tf_src, {**orig_payload, "execution_spec_sha256": "deadbeef"})
            with self.assertRaises(RuntimeError):
                materialize_run_tables_from_tasks(dir_a)

            # 3. Invalid sample_id -> REJECTED!
            bad_sid_file = dir_a / "tasks" / "A__nonexistent_999__Dense_Top32.json"
            write_json(tf_src, orig_payload)
            bad_sid_payload = copy.deepcopy(orig_payload)
            bad_sid_payload["sample_id"] = "nonexistent_999"
            bad_sid_payload["metric"]["sample_id"] = "nonexistent_999"
            write_json(bad_sid_file, bad_sid_payload)
            with self.assertRaises(RuntimeError):
                materialize_run_tables_from_tasks(dir_a)
            bad_sid_file.unlink()

            # 4. Inner metric identity mismatch -> REJECTED!
            bad_inner = copy.deepcopy(orig_payload)
            bad_inner["metric"]["method"] = "SAE_Top32"
            write_json(tf_src, bad_inner)
            with self.assertRaises(RuntimeError):
                materialize_run_tables_from_tasks(dir_a)

            # 5. Renamed duplicate task file -> REJECTED!
            write_json(tf_src, orig_payload)
            dup_file = dir_a / "tasks" / ("dup_" + tf_src.name)
            shutil.copy2(tf_src, dup_file)
            with self.assertRaises(RuntimeError):
                materialize_run_tables_from_tasks(dir_a)
            dup_file.unlink()

            # 6. Corrupted JSON -> REJECTED!
            tf_src.write_text("{truncated json", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                materialize_run_tables_from_tasks(dir_a)
        finally:
            shutil.rmtree(dir_a, ignore_errors=True)
            shutil.rmtree(dir_b, ignore_errors=True)

    def test_27_valid_same_environment_staged_a_then_b1_resume(self) -> None:
        rid = f"unittest_staged_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, rdir)

            sum_a = run_s1_stage(
                self.assets, rdir, slices=("A",), methods=("Dense_Top32",), num_permutations=2, seed=42, batch_size=16
            )
            self.assertEqual(sum_a["s1_aggregates"]["A"]["Dense_Top32"]["on_time_completed_samples"], 8)
            self.assertEqual(sum_a["s1_aggregates"]["B1"]["Dense_Top32"]["pending_not_requested_samples"], 8)

            sum_b1 = run_s1_stage(
                self.assets, rdir, slices=("B1",), methods=("Dense_Top32",), num_permutations=2, seed=42, batch_size=16
            )
            self.assertEqual(sum_b1["s1_aggregates"]["A"]["Dense_Top32"]["on_time_completed_samples"], 8)
            self.assertEqual(sum_b1["s1_aggregates"]["B1"]["Dense_Top32"]["on_time_completed_samples"], 8)
            self.assertEqual(sum_b1["session_count"], 2)
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    # =========================================================================
    # Category B: Cumulative Budget, Exceptions, Crash Recovery & Write Lock
    # =========================================================================

    def test_28_retry_cumulative_budget_65s_plus_30s_plus_5s_shared_equals_100s(self) -> None:
        rid = f"unittest_95_100_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, rdir)

            # Use 1-sample dev slice by running only first sample via budget control, or simulate 65s fail + 30s pass + 5s shared
            fake_t = [0.0]

            def _clk() -> float:
                return fake_t[0]

            orig_int = __import__("sfc_alti.ssp_feasibility.runner", fromlist=["compute_true_position_intervention_effects"]).compute_true_position_intervention_effects
            orig_run_one = __import__("sfc_alti.ssp_feasibility.runner", fromlist=["_run_one_method_on_sample"])._run_one_method_on_sample

            def _int_5s(*args, **kwargs):
                res = orig_int(*args, **kwargs)
                fake_t[0] += 5.0
                return res

            call_idx = [0]

            def _att1_65s_timeout(*args, **kwargs):
                m_rec, i_rec, _ = orig_run_one(*args, **kwargs)
                call_idx[0] += 1
                fake_t[0] += 65.0
                m_rec["total_wall_clock_time"] = 65.0
                m_rec["within_time_budget"] = False
                m_rec["is_on_time_complete"] = False
                m_rec["timeout_status"] = True
                m_rec["completion_status"] = "completed_over_budget"
                f_rec = {
                    "schema_version": SSP_SCHEMA_VERSION,
                    "experiment_slice": m_rec["experiment_slice"],
                    "sample_id": m_rec["sample_id"],
                    "method": m_rec["method"],
                    "attempt_number": m_rec["attempt_number"],
                    "completion_status": "completed_over_budget",
                    "total_wall_clock_time": 65.0,
                }
                return m_rec, None, f_rec

            def _att2_30s_success(*args, **kwargs):
                m_rec, i_rec, _ = orig_run_one(*args, **kwargs)
                fake_t[0] += 30.0
                m_rec["total_wall_clock_time"] = 30.0
                m_rec["within_time_budget"] = True
                m_rec["is_on_time_complete"] = True
                m_rec["timeout_status"] = False
                m_rec["completion_status"] = "completed_on_time"
                return m_rec, i_rec, None

            # Restrict to 1 sample in s1_timing via stratification override
            fcfg_1 = copy.deepcopy(self.fcfg)
            fcfg_1["data"]["stratification"]["num_quartiles"] = 1
            fcfg_1["data"]["stratification"]["dev_pool_per_quartile"] = 1
            fcfg_1["data"]["stratification"]["s1_timing_per_quartile"] = 1
            assets_1 = copy.copy(self.assets)
            assets_1.fcfg = fcfg_1

            rdir_1 = resolve_ssp_run_dir(fcfg_1, run_id=f"unittest_100s_{uuid4().hex[:8]}", fixture=True, allow_existing=False)
            try:
                _seed_valid_preflight(rdir_1, fcfg_1, assets_1.device, backend="fixture")
                run_s0_stage(assets_1, rdir_1)

                with mock.patch("sfc_alti.ssp_feasibility.runner.compute_true_position_intervention_effects", side_effect=_int_5s):
                    with mock.patch("sfc_alti.ssp_feasibility.runner._run_one_method_on_sample", side_effect=_att1_65s_timeout):
                        s_first = run_s1_stage(
                            assets_1, rdir_1, slices=("B1",), methods=("Dense_Top32",),
                            num_permutations=2, seed=42, batch_size=16, clock_fn=_clk,
                        )
                self.assertAlmostEqual(s_first["budget_accounting"]["shared_intervention_elapsed_sec"], 5.0, places=5)
                self.assertAlmostEqual(s_first["budget_accounting"]["task_attempts_elapsed_sec"], 65.0, places=5)
                self.assertAlmostEqual(s_first["budget_accounting"]["total_budget_elapsed_sec"], 70.0, places=5)

                # Retry: shared B1 intervention is cached (0s extra!), attempt 2 takes 30s -> total = 65 + 30 + 5 = 100s!
                with mock.patch("sfc_alti.ssp_feasibility.runner._run_one_method_on_sample", side_effect=_att2_30s_success):
                    s_retry = run_s1_stage(
                        assets_1, rdir_1, slices=("B1",), methods=("Dense_Top32",),
                        num_permutations=2, seed=42, batch_size=16, retry_failed=True, clock_fn=_clk,
                    )
                self.assertAlmostEqual(s_retry["budget_accounting"]["task_attempts_elapsed_sec"], 95.0, places=5)
                self.assertAlmostEqual(s_retry["budget_accounting"]["shared_intervention_elapsed_sec"], 5.0, places=5)
                self.assertAlmostEqual(s_retry["budget_accounting"]["total_budget_elapsed_sec"], 100.0, places=5)
                # Completed sample count must stay 1 (not 2!)
                self.assertEqual(s_retry["s1_aggregates"]["B1"]["Dense_Top32"]["on_time_completed_samples"], 1)

                # Repeated resume must NOT double-bill!
                s_again = run_s1_stage(
                    assets_1, rdir_1, slices=("B1",), methods=("Dense_Top32",),
                    num_permutations=2, seed=42, batch_size=16, clock_fn=_clk,
                )
                self.assertAlmostEqual(s_again["budget_accounting"]["total_budget_elapsed_sec"], 100.0, places=5)
                self.assertEqual(s_again["session_newly_executed"], 0)
            finally:
                shutil.rmtree(rdir_1, ignore_errors=True)
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    def test_29_exception_and_shared_intervention_failure_time_billed_and_counted_as_attempted(self) -> None:
        rid = f"unittest_exc_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, rdir)

            fake_t = [0.0]

            def _clk() -> float:
                return fake_t[0]

            def _boom(*args, **kwargs):
                fake_t[0] += 12.5
                raise RuntimeError("synthetic GPU kernel exception")

            with mock.patch("sfc_alti.ssp_feasibility.runner._run_one_method_on_sample", side_effect=_boom):
                with self.assertRaises(RuntimeError):
                    run_s1_stage(
                        self.assets, rdir, slices=("A",), methods=("Dense_Top32",),
                        num_permutations=2, seed=42, batch_size=16, clock_fn=_clk,
                    )

            sum_exc, _ = load_s1_summary_readonly(rdir, self.fcfg)
            self.assertAlmostEqual(sum_exc["budget_accounting"]["task_attempts_elapsed_sec"], 12.5, places=5)
            agg_a = sum_exc["s1_aggregates"]["A"]["Dense_Top32"]
            self.assertEqual(agg_a["attempted_samples"], 1)
            self.assertEqual(agg_a["exception_samples"], 1)
            self.assertEqual(agg_a["failed_samples"], 1)
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    def test_30_crash_recovery_unresolved_attempt_block_and_write_lock(self) -> None:
        rid = f"unittest_crash_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, rdir)
            run_s1_stage(
                self.assets, rdir, slices=("A",), methods=("Dense_Top32",),
                num_permutations=2, seed=42, batch_size=16,
            )

            # 1. Simulate crash after attempt_history closed but BEFORE task pointer updated
            tf = sorted((rdir / "tasks").glob("A__*__Dense_Top32.json"))[0]
            tf.unlink()
            m_rows, _, _ = materialize_run_tables_from_tasks(rdir)
            self.assertEqual(len(m_rows), 8)
            self.assertTrue(tf.is_file())

            # 2. Simulate kill -9 leaving an unresolved `in_progress` attempt -> MUST block resume!
            ah_file = sorted((rdir / "attempt_history").glob("task__*.json"))[0]
            ah_data = json.loads(ah_file.read_text(encoding="utf-8"))
            unclosed = copy.deepcopy(ah_data)
            unclosed["attempt_id"] = "crashed_att_001"
            unclosed["status"] = "in_progress"
            unclosed["elapsed_sec"] = None
            unclosed["end_time_utc"] = None
            unclosed_path = rdir / "attempt_history" / "task__A__crash__Dense_Top32__crashed_att_001.json"
            write_json(unclosed_path, unclosed)

            with self.assertRaises(RuntimeError):
                run_s1_stage(
                    self.assets, rdir, slices=("A",), methods=("Dense_Top32",),
                    num_permutations=2, seed=42, batch_size=16,
                )
            unclosed_path.unlink()

            # 3. Concurrent write lock on same run_dir is rejected
            with run_dir_write_lock(rdir):
                with self.assertRaises(RuntimeError):
                    with run_dir_write_lock(rdir):
                        pass
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    # =========================================================================
    # Category C: 64-Task Accounting, Read-Only Viewing & Zero-Pair Guard
    # =========================================================================

    def test_31_b1_shows_zero_of_eight_when_a_exhausts_budget_and_readonly_view_never_mutates(self) -> None:
        rid = f"unittest_ro_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, rdir)

            fcfg_tight = copy.deepcopy(self.fcfg)
            fcfg_tight["runtime"]["s1_total_budget_gpu_hours"] = 10.0 / 3600.0
            assets_tight = copy.copy(self.assets)
            assets_tight.fcfg = fcfg_tight

            fake_t = [0.0]

            def _clk() -> float:
                return fake_t[0]

            orig_run_one = __import__("sfc_alti.ssp_feasibility.runner", fromlist=["_run_one_method_on_sample"])._run_one_method_on_sample

            def _timed(*args, **kwargs):
                m_rec, i_rec, f_rec = orig_run_one(*args, **kwargs)
                fake_t[0] += 15.0
                m_rec["total_wall_clock_time"] = 15.0
                return m_rec, i_rec, f_rec

            with mock.patch("sfc_alti.ssp_feasibility.runner._run_one_method_on_sample", side_effect=_timed):
                s_out = run_s1_stage(
                    assets_tight, rdir, slices=("A",), methods=("Dense_Top32",),
                    num_permutations=2, seed=42, batch_size=16, clock_fn=_clk,
                )

            # Budget exhausted during A -> all 4 B1 methods must show 0/8 unexecuted_budget_exhausted!
            self.assertTrue(s_out["budget_exhausted"])
            for m_name in ("Dense_Full", "SAE_Full", "Dense_Top32", "SAE_Top32"):
                b1_agg = s_out["s1_aggregates"]["B1"][m_name]
                self.assertEqual(b1_agg["on_time_completed_samples"], 0)
                self.assertEqual(b1_agg["planned_samples"], 8)
                self.assertEqual(b1_agg["unexecuted_budget_exhausted_samples"], 8)

            # Zero valid pairs on B1 -> speedup MUST be None (never fabricated!)
            pair_full = s_out["b1_paired_comparisons"]["SAE_Full_vs_Dense_Full"]
            self.assertEqual(pair_full["valid_pairs"], 0)
            self.assertIsNone(pair_full["median_total_wall_speedup_ratio"])

            # Read-only viewing twice leaves summary.json & decision.md byte-for-byte identical!
            sum_bytes_before = (rdir / "summary.json").read_bytes()
            dec_bytes_before = (rdir / "decision.md").read_bytes()
            ro1, md1 = load_s1_summary_readonly(rdir, fcfg_tight)
            ro2, md2 = load_s1_summary_readonly(rdir, fcfg_tight)
            self.assertEqual((rdir / "summary.json").read_bytes(), sum_bytes_before)
            self.assertEqual((rdir / "decision.md").read_bytes(), dec_bytes_before)
            self.assertIsNotNone(ro1["warmup"])
            self.assertIsNotNone(ro1["latest_session"])
            self.assertEqual(ro1["warmup"], ro2["warmup"])
            self.assertEqual(md1, md2)

            # S0 crash invalidates old passed conclusion in read-only view!
            with mock.patch("sfc_alti.ssp_feasibility.runner.run_all_s0_checks", side_effect=RuntimeError("S0 crash")):
                with self.assertRaises(RuntimeError):
                    run_s0_stage(assets_tight, rdir)
            ro_after, md_after = load_s1_summary_readonly(rdir, fcfg_tight)
            self.assertFalse(ro_after["s0_passed"])
            self.assertIn("BLOCKED_AT_S0", md_after)
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    # =========================================================================
    # Category D: Config Fingerprints, Unified Trial/S1 Resolver & Preflight Gate
    # =========================================================================

    def test_32_config_resolved_fingerprint_invalidates_on_runtime_shapley_interventions_changes(self) -> None:
        base_fp = config_resolved_fingerprint(self.fcfg, "topk_k64_x16", "hf")
        for section, key, new_val in (
            ("runtime", "per_method_sample_timeout_sec", 45.0),
            ("shapley", "default_permutations", 8),
            ("interventions", "joint_target_ratios", [0.15, 0.30]),
        ):
            mod = copy.deepcopy(self.fcfg)
            mod[section][key] = new_val
            self.assertNotEqual(
                config_resolved_fingerprint(mod, "topk_k64_x16", "hf"),
                base_fp,
                msg=f"Changing {section}.{key} must invalidate resolved config fingerprint",
            )

    def test_33_trial_and_s1_use_identical_resolved_parameters(self) -> None:
        rid = f"unittest_trial_eq_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            run_s0_stage(self.assets, rdir)
            trial_out = run_single_sample_trial(
                self.assets,
                rdir,
                slice_name="B1",
                methods=("Dense_Top32",),
                num_permutations=2,
                seed=77,
                batch_size=16,
                per_sample_timeout_sec=45.0,
                intervention_seed=2025,
                max_subsets_per_sample=12,
                max_singletons=4,
                joint_target_ratios=(0.20, 0.40),
            )
            expected = resolve_effective_execution_params(
                self.fcfg,
                num_permutations=2,
                seed=77,
                batch_size=16,
                per_sample_timeout_sec=45.0,
                intervention_seed=2025,
                max_subsets_per_sample=12,
                max_singletons=4,
                joint_target_ratios=(0.20, 0.40),
            )
            self.assertEqual(trial_out["effective_execution_params"], expected)
            self.assertEqual(trial_out["results"][0]["seed"], 77)
            self.assertEqual(trial_out["results"][0]["per_sample_timeout_sec"], 45.0)
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    def test_34_preflight_gate_blocks_missing_failed_skipped_stale_and_determinism_off(self) -> None:
        rid = f"unittest_pf_{uuid4().hex[:8]}"
        rdir = resolve_ssp_run_dir(self.fcfg, run_id=rid, fixture=True, allow_existing=False)
        try:
            # 1. Missing preflight -> run_s0_stage blocked!
            with self.assertRaises(RuntimeError):
                run_s0_stage(self.assets, rdir)

            # 2. Failed preflight -> blocked!
            run_preflight_unit_tests(
                rdir, self.fcfg, self.assets.device, backend="fixture",
                test_runner_fn=lambda: {"tests_run": 10, "passed_count": 9, "failed_count": 1, "error_count": 0, "skipped_count": 0, "returncode": 1},
            )
            with self.assertRaises(RuntimeError):
                require_preflight_gate(rdir, self.assets.device, backend="fixture")

            # 3. Skipped required test -> NOT treated as pass!
            run_preflight_unit_tests(
                rdir, self.fcfg, self.assets.device, backend="fixture",
                test_runner_fn=lambda: {"tests_run": 10, "passed_count": 9, "failed_count": 0, "error_count": 0, "skipped_count": 1, "returncode": 0},
            )
            with self.assertRaises(RuntimeError):
                require_preflight_gate(rdir, self.assets.device, backend="fixture")

            # 4. Valid preflight -> stale test_sha256 rejected!
            _seed_valid_preflight(rdir, self.fcfg, self.assets.device, backend="fixture")
            require_preflight_gate(rdir, self.assets.device, backend="fixture")
            with mock.patch("sfc_alti.ssp_feasibility.runner.ssp_test_fingerprint", return_value="stale_test_sha"):
                with self.assertRaises(RuntimeError):
                    require_preflight_gate(rdir, self.assets.device, backend="fixture")

            # 5. Disabling deterministic algorithms causes Check 22 probe to FAIL explicitly!
            try:
                torch.use_deterministic_algorithms(False)
                sys_off = run_systems_and_negative_s0_checks(device=torch.device("cpu"))
                self.assertFalse(sys_off["22_device_deterministic_prefix_probe"]["passed"])
            finally:
                configure_strict_determinism(seed=42, device="cpu")
        finally:
            shutil.rmtree(rdir, ignore_errors=True)

    # =========================================================================
    # Category E: Coalition Accounting, Zero-Player, Aborted Prefix & Timing
    # =========================================================================

    def test_35_coalition_accounting_zero_one_two_aborted_prefix_and_large_n_upper_bound(self) -> None:
        h0 = torch.zeros((2, 6), dtype=torch.float64)
        # 1. Zero players: logical unique == 1 AND physical forward rows == 1!
        ps0 = build_player_set("Dense_Full", layer=0, h_orig=h0, h_ref=h0, target_positions=(0, 1))
        phys_rows_seen = []

        def _count_vfn(bh: torch.Tensor) -> torch.Tensor:
            phys_rows_seen.append(int(bh.shape[0]))
            return bh.sum(dim=(-1, -2))

        r0 = permutation_shapley(ps0, _count_vfn, num_permutations=4, per_sample_timeout_sec=None)
        self.assertEqual(r0.num_players, 0)
        self.assertEqual(r0.theoretical_coalition_space_size, 1)
        self.assertEqual(r0.exact_unique_coalition_count, 1)
        self.assertEqual(r0.unique_coalition_count, 1)
        self.assertEqual(r0.physical_forward_states, 1)
        self.assertEqual(sum(phys_rows_seen), 1)

        # 2. One player: logical unique == 2, physical == 2
        h1 = h0.clone()
        h1[0, 0] = 2.0
        ps1 = build_player_set("Dense_Full", layer=0, h_orig=h1, h_ref=h0, target_positions=(0,))
        r1 = permutation_shapley(ps1, lambda bh: bh.sum(dim=(-1, -2)), num_permutations=4, per_sample_timeout_sec=None)
        self.assertEqual(r1.exact_unique_coalition_count, 2)
        self.assertEqual(r1.physical_forward_states, 2)

        # 3. Mid-first-permutation abort after 4 interior states -> exact_unique == 2 + 4 = 6 (NOT 2!)
        h10 = torch.ones((2, 5), dtype=torch.float64)
        ps10 = build_player_set("Dense_Full", layer=0, h_orig=h10, h_ref=torch.zeros_like(h10), target_positions=(0, 1))
        clk = [0.0]

        def _abort_vfn(bh: torch.Tensor) -> torch.Tensor:
            clk[0] += 2.0 if bh.shape[0] == 2 else 65.0
            return bh.sum(dim=(-1, -2))

        r_ab = permutation_shapley(
            ps10, _abort_vfn, num_permutations=4, seed=42, batch_size=4,
            per_sample_timeout_sec=60.0, wall_start_time=0.0, clock_fn=lambda: clk[0],
        )
        self.assertEqual(r_ab.completed_permutations, 0)
        self.assertEqual(r_ab.aborted_perm_prefix_length, 4)
        self.assertEqual(r_ab.exact_unique_coalition_count, 6)
        self.assertEqual(r_ab.physical_forward_states, 6)
        self.assertEqual(r_ab.completion_status, "over_budget_zero_perm")

        # 4. Large-n fallback to upper bound when n > max_exact_unique_players
        r_ub = permutation_shapley(
            ps10, lambda bh: bh.sum(dim=(-1, -2)), num_permutations=2, seed=42, batch_size=16,
            per_sample_timeout_sec=None, max_exact_unique_players=4,
        )
        self.assertIsNone(r_ub.exact_unique_coalition_count)
        self.assertFalse(r_ub.unique_coalition_is_exact)
        self.assertEqual(r_ub.unique_coalition_count, 2 + 2 * (10 - 1))


if __name__ == "__main__":
    unittest.main()
