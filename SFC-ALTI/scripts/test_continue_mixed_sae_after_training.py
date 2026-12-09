"""CPU-only checks of the handoff's failure and sequencing boundaries."""
import contextlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("handoff", Path(__file__).with_name("continue_mixed_sae_after_training.py"))
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


class HandoffChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".handoff_test_", dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.out = self.root / "results" / ('bert' if str(handoff.NAME).startswith('bert_') else '.') / handoff.NAME
        self.run = self.out / "post_training" / "test"
        self.run.mkdir(parents=True)
        handoff.write_json(self.run / "manifest.json", {"training_process": None, "source_sha256": {}})
        self.supervisor = handoff.Supervisor(self.root, self.run, 30)

    def test_incomplete_stopped_training_never_starts_notebook(self):
        with patch.object(handoff, "worker_identity", return_value=None), \
             patch.object(handoff, "lock_is_held", return_value=False), \
             patch.object(handoff, "execute_notebook") as execute:
            with self.assertRaisesRegex(RuntimeError, "before all 12"):
                self.supervisor.wait_training()
            execute.assert_not_called()

    def test_trainer_lock_blocks_handoff_even_when_all_markers_exist(self):
        progress = [{"layer": n, "complete": True, "saved_steps": 100000} for n in range(12)]
        with patch.object(handoff, "worker_identity", return_value=None), \
             patch.object(handoff, "training_progress", return_value=progress), \
             patch.object(handoff, "lock_is_held", return_value=True), \
             patch.object(handoff.time, "sleep", side_effect=InterruptedError("test ends wait")), \
             patch.object(handoff, "execute_notebook") as execute:
            with self.assertRaises(InterruptedError):
                self.supervisor.wait_training()
            self.assertEqual(self.supervisor.status["state"], "waiting_for_training")
            execute.assert_not_called()

    def test_complete_training_launches_actual_07_in_full_mode(self):
        handoff.write_json(self.out / "status.json", {"state": "stage_complete", "stage": "train"})
        progress = [{"layer": n, "complete": True, "saved_steps": 100000} for n in range(12)]

        def launch(root, target, report_only):
            self.assertFalse(report_only)
            self.assertTrue(target.name.endswith(".launch.ipynb"))
            handoff.write_json(self.out / "status.json", {"state": "complete", "requested_stage": "all"})

        with patch.object(handoff, "worker_identity", return_value=None), \
             patch.object(handoff, "training_progress", return_value=progress), \
             patch.object(handoff, "lock_is_held", return_value=False), \
             patch.object(handoff, "verify_training", return_value=[]), \
             patch.object(handoff, "renderers_running", return_value=False), \
             patch.object(handoff.subprocess, "check_output", return_value=""), \
             patch.object(handoff, "execute_notebook", side_effect=launch) as execute:
            self.supervisor.wait_training()
            execute.assert_called_once()

    def test_corrupt_checkpoint_blocks_handoff(self):
        handoff.write_json(self.out / "manifest.json", {"model": {"model_fingerprint": "bert"}})
        checksums = {}
        for layer in range(12):
            folder = self.out / "checkpoints" / f"layer_{layer:02d}_attention_output_ln"
            folder.mkdir(parents=True)
            checkpoint = folder / "best.pt"
            checkpoint.write_bytes(b"test-checkpoint")
            digest = handoff.sha256(checkpoint)
            checksums[str(layer)] = digest
            handoff.write_json(folder / "complete.json", {"layer": layer, "model_fingerprint": "bert",
                               "fixture": False, "trainer_config": {"steps": 100000},
                               "best_checkpoint": str(checkpoint.relative_to(self.root)), "checkpoint_sha256": digest})
            handoff.write_json(folder / "resume_status.json", {"completed_steps": 100000})
        handoff.write_json(self.out / "training_summary.json", {"complete": True, "layers": 12,
                           "per_layer_steps": 100000, "sae_checkpoints": checksums})
        self.assertEqual(len(handoff.verify_training(self.root, self.out)), 12)
        (self.out / "checkpoints/layer_11_attention_output_ln/best.pt").write_bytes(b"corruption")
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            handoff.verify_training(self.root, self.out)

    def test_partial_comp_suff_is_not_reported_as_success(self):
        handoff.write_json(self.out / "analysis_summary.json", {"complete": True, "errors": []})
        (self.out / "all_comp_suff_comparisons.csv").write_text(
            "scope,domain,method,N,comp,suff\nsst2,sst2,sfc_concept_ig,1000,0.2,0.1\n", encoding="utf-8")
        result = handoff.verify_results(self.out)
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["missing_scope_domains"]), 6)

    def test_failed_formal_gate_stays_failed_even_if_csv_is_complete(self):
        pairs = [("sst2", "sst2"), ("historical_clean_sst2", "sst2"), ("shared_A_to_sst2", "sst2"),
                 ("shared_A_to_imdb", "imdb"), ("shared_A_to_yelp", "yelp"),
                 ("domain_B_imdb", "imdb"), ("domain_B_yelp", "yelp")]
        path = self.out / "all_comp_suff_comparisons.csv"
        path.write_text("scope,domain,method,N,comp,suff\n" + "".join(
            f"{scope},{domain},sfc_concept_ig,1000,0.2,0.1\n" for scope, domain in pairs), encoding="utf-8")
        handoff.write_json(self.out / "analysis_summary.json", {"complete": False, "errors": [{"message": "gate failed"}]})
        self.assertFalse(handoff.verify_results(self.out)["complete"])
        handoff.write_json(self.out / "analysis_summary.json", {"complete": True, "errors": []})
        self.assertTrue(handoff.verify_results(self.out)["complete"])


if __name__ == "__main__":
    with contextlib.redirect_stdout(__import__("sys").stderr):
        unittest.main(verbosity=2)
