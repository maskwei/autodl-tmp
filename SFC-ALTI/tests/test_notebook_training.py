import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.notebook_training import TrainingNotebook, atomic_json, process_matches, training_figure, comparison_figure
from scripts.notebook_progress import ProgressWriter, install_progress_hooks

FIXTURE = ROOT / "results/synthetic-random-tiny-bert-d40e6a8f4e/sst2/smoke-778ddd4e6d5ded"

class MemoryWriter:
    def __init__(self):
        self.state = {"active_stage": "train", "completed_layers": {}, "completed_stages": []}
        self.events = []
    def emit(self, kind, **values):
        self.state.update(values)
        self.events.append((kind, values))

class TestNotebookTraining(unittest.TestCase):
    def controller(self):
        return TrainingNotebook({"preset": "pilot", "allow_training": False, "confirm_final": False})

    def test_cli_and_notebook_share_config_identity(self):
        from sfc_alti.io_utils import canonical_hash
        from sfc_alti.config import load_config
        obj = self.controller()
        expected = canonical_hash(load_config(ROOT/"configs/bert_sst2_pilot_run.yaml"))[:16]
        self.assertEqual(obj.source_key, expected)
        self.assertFalse(obj.options["allow_training"])

    def test_no_gpu_never_starts_job(self):
        obj = self.controller()
        with patch("torch.cuda.is_available", return_value=False):
            with patch("scripts.notebook_training.subprocess.Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, "CUDA"):
                    obj.start("prepare")
                popen.assert_not_called()

    def test_final_test_needs_explicit_protocol_flag(self):
        with self.assertRaisesRegex(RuntimeError, "confirm_final"):
            self.controller().start("test")

    def test_interrupted_job_is_detected_on_reconnect(self):
        obj = self.controller()
        with tempfile.TemporaryDirectory(dir=ROOT/"logs") as tmp:
            state = Path(tmp)
            job_file = state/"job.json"
            atomic_json(job_file, {"job_file": str(job_file), "job_dir": str(state), "pid": 99999999, "status": "running"})
            atomic_json(state/"latest_job.json", {"job_file": str(job_file)})
            obj.state_dir = state
            self.assertEqual(obj.snapshot()["status"], "interrupted")
        self.assertFalse(process_matches(99999999, "/nonexistent"))

    def test_progress_file_and_terminal_status(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"logs") as tmp:
            job = {"job_dir": tmp, "job_file": str(Path(tmp)/"job.json")}
            writer = ProgressWriter(job)
            writer.emit("test", training={"layer": 0, "completed_updates": 3, "total_updates": 8})
            writer.finish("completed", exit_code=0)
            data = json.loads((Path(tmp)/"progress.json").read_text())
            self.assertEqual(data["status"], "completed")
            self.assertEqual(data["training"]["completed_updates"], 3)
            self.assertGreaterEqual(len((Path(tmp)/"events.jsonl").read_text().splitlines()), 3)

    def test_progress_hook_preserves_exact_optimizer_updates(self):
        from dictionary_learning.trainers.standard import StandardTrainer
        import sfc_alti.train_sae as training
        from sfc_alti.config import load_config
        params = dict(steps=8, activation_dim=8, dict_size=16, layer=0, lm_name="test",
            lr=1e-4, l1_penalty=.1, warmup_steps=2, sparsity_warmup_steps=3,
            resample_steps=4, seed=42, device="cpu", submodule_name="test")
        batches = torch.randn(8, 6, 8, generator=torch.Generator().manual_seed(71))
        expected = StandardTrainer(**params)
        for step, batch in enumerate(batches):
            expected.update(step, batch.clone())
        writer = MemoryWriter()
        original = training.StandardTrainer
        restore = install_progress_hooks(writer, load_config())
        try:
            actual = training.StandardTrainer(**params)
            for step, batch in enumerate(batches):
                actual.update(step, batch.clone())
            self.assertEqual(actual.config, expected.config)
            for name, value in expected.ae.state_dict().items():
                torch.testing.assert_close(actual.ae.state_dict()[name], value, rtol=0, atol=0)
            self.assertEqual(writer.state["training"]["completed_updates"], 8)
        finally:
            restore()
        self.assertIs(training.StandardTrainer, original)

    def test_real_saved_logs_map_to_training_chart_values(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        obj = self.controller()
        obj.run_dir = lambda: FIXTURE
        logs = obj.training_logs()
        self.assertIn(0, logs)
        rows = logs[0]["rows"]
        fig = training_figure(rows, 0, fixture=True)
        self.assertEqual(list(fig.axes[1].lines[0].get_ydata()), [r["validation_mse"] for r in rows])
        self.assertEqual(list(fig.axes[0].lines[0].get_xdata()), [r["step"]+1 for r in rows])
        plt.close(fig)

    def test_comp_suff_chart_uses_actual_saved_curves(self):
        import matplotlib.pyplot as plt
        summary = json.loads((FIXTURE/"comp_suff_summary_test.json").read_text())
        fig = comparison_figure(summary)
        method = next(iter(summary["methods"]))
        self.assertEqual(list(fig.axes[0].lines[0].get_ydata()),
                         [100*v for v in summary["methods"][method]["comp_mean_curve"]])
        self.assertEqual(len(fig.axes[0].lines), len(summary["methods"]))
        plt.close(fig)

    def test_background_detach_reconnect_duplicate_guard_and_stop(self):
        obj = self.controller()
        real_popen = subprocess.Popen
        children = []
        def fake_worker(argv, **kwargs):
            child = real_popen([argv[0], "-c", "import time; time.sleep(30)",
                                argv[3], argv[4], argv[5]], **kwargs)
            children.append(child)
            return child
        with tempfile.TemporaryDirectory(dir=ROOT/"logs/notebook_training") as tmp:
            obj.state_dir = Path(tmp)
            try:
                with patch("torch.cuda.is_available", return_value=True), \
                     patch("scripts.notebook_training.subprocess.Popen", side_effect=fake_worker):
                    started = obj.start("prepare")
                    child = children[0]
                    import os
                    self.assertEqual(os.getpgid(child.pid), child.pid)
                    restored = self.controller()
                    restored.state_dir = obj.state_dir
                    self.assertEqual(restored.snapshot()["pid"], started["pid"])
                    with self.assertRaisesRegex(RuntimeError, "已有任务"):
                        restored.start("prepare")
                    self.assertIn("停止", restored.stop())
                    child.wait(timeout=10)
                    self.assertEqual(restored.snapshot()["status"], "interrupted")
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=10)

    @unittest.skipIf(torch.cuda.is_available(), "No-GPU failure-path test only")
    def test_detached_worker_reports_no_gpu_failure_without_model_download(self):
        obj = self.controller()
        with tempfile.TemporaryDirectory(dir=ROOT/"logs/notebook_training") as tmp:
            path = Path(tmp)
            cfg = path/"source.json"
            atomic_json(cfg, obj.config)
            job_file = path/"job.json"
            atomic_json(job_file, {"job_dir": str(path), "job_file": str(job_file), "config_path": str(cfg),
                                  "action": "prepare", "allow_training": False, "confirm_final": False})
            result = subprocess.run([str(sys.executable), "-B", str(ROOT/"scripts/notebook_worker.py"),
                                     "--job", str(job_file)], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            progress = json.loads((path/"progress.json").read_text())
            self.assertEqual(progress["status"], "failed")
            self.assertIn("No CUDA", progress["message"])
            self.assertEqual(progress["completed_layers"], {})

if __name__ == "__main__":
    unittest.main()
