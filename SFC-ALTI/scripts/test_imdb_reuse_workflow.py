"""Checks of cross-classifier reuse provenance, immutability and no-training scope."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import ast
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('imdb_reuse', Path(__file__).with_name('imdb_reuse_mixed_sae_workflow.py'))
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class SourceReuseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.reuse_test_', dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'results/source'
        self.source.mkdir(parents=True)
        self.weights = self.source / 'layer_11/best.pt'
        self.weights.parent.mkdir()
        self.weights.write_bytes(b'original SAE bytes')
        self.completion = {'model_fingerprint': 'source-sst2', 'hook': 'attention.output.LayerNorm',
                           'fixture': False, 'trainer_config': {'activation_dim': 768},
                           'best_checkpoint': str(self.weights.relative_to(self.root)),
                           'checkpoint_sha256': workflow.sha256(self.weights)}
        self.source_metadata = {'model_fingerprint': 'source-sst2', 'vocabulary_sha256': 'vocab'}
        self.target_metadata = {'model_fingerprint': 'target-imdb', 'vocabulary_sha256': 'vocab',
                                'layers': 12, 'hidden_size': 768}
        self.patches = [patch.object(workflow, 'ROOT', self.root), patch.object(workflow, 'SOURCE', self.source)]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def check(self):
        workflow.verify_source_completion(self.completion, self.source_metadata, self.target_metadata)

    def test_cross_checkpoint_reuse_preserves_original_identity_and_weights(self):
        completion = copy.deepcopy(self.completion)
        original_bytes = self.weights.read_bytes()
        self.check()
        self.assertEqual(self.completion, completion)
        self.assertEqual(self.weights.read_bytes(), original_bytes)
        self.assertEqual(self.completion['model_fingerprint'], 'source-sst2')

    def test_wrong_source_model_is_rejected(self):
        self.completion['model_fingerprint'] = 'another-classifier'
        with self.assertRaisesRegex(ValueError, 'recorded source classifier'):
            self.check()

    def test_target_width_mismatch_is_rejected(self):
        self.target_metadata['hidden_size'] = 1024
        with self.assertRaisesRegex(ValueError, 'activation width'):
            self.check()

    def test_corrupted_original_checkpoint_is_rejected(self):
        self.weights.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.check()

    def test_checkpoint_outside_frozen_source_is_rejected(self):
        outside = self.root / 'outside.pt'
        outside.write_bytes(self.weights.read_bytes())
        self.completion['best_checkpoint'] = str(outside.relative_to(self.root))
        with self.assertRaisesRegex(ValueError, 'location'):
            self.check()

    def test_progress_comes_from_new_output_directory(self):
        output = self.root / 'results/new-imdb'
        workflow.write_json(output / 'status.json', {'state': 'running', 'stage': 'formal_concept_ig'})
        workflow.write_json(output / 'sfc/imdb/analysis/progress_imdb.json', {'completed': 7, 'expected': 371})
        with patch.object(workflow, 'OUT', output):
            status = workflow.read_status()
        self.assertEqual(status['formal_progress']['completed'], 7)
        self.assertFalse(status['sae_training_enabled'])
        self.assertEqual(self.weights.read_bytes(), b'original SAE bytes')

    def test_new_runner_has_no_training_or_optimizer_calls(self):
        tree = ast.parse(Path(workflow.__file__).read_text(encoding='utf-8'))
        forbidden = {'train_or_load', 'StandardTrainer', 'backward', 'Adam', 'AdamW', 'SGD', 'step', 'train'}
        calls = {node.func.id if isinstance(node.func, ast.Name) else node.func.attr
                 for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))}
        self.assertFalse(calls & forbidden, calls & forbidden)


class NotebookConfigurationTests(unittest.TestCase):
    def setUp(self):
        notebook = Path(__file__).with_name('09_BERT_IMDB_Reuse_Mixed_SAE.ipynb')
        if not notebook.exists():
            notebook = Path(__file__).resolve().parents[1] / 'notebooks/bert_imdb/09_BERT_IMDB_Reuse_Mixed_SAE.ipynb'
        data = _bert_paths().loads_result_json(notebook.read_text(encoding='utf-8'))
        self.bootstrap = None
        for cell in data['cells']:
            if cell['cell_type'] == 'code':
                for node in ast.walk(ast.parse(''.join(cell['source']))):
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'bootstrap' for t in node.targets):
                        self.bootstrap = ast.literal_eval(node.value)
        self.assertIsNotNone(self.bootstrap)
        self.temporary = tempfile.TemporaryDirectory(prefix='.notebook_config_test_', dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        scripts = self.root / 'scripts'
        scripts.mkdir()
        (scripts / '__init__.py').write_text('')
        (scripts / 'imdb_reuse_mixed_sae_workflow.py').write_text(
            'import json\nfrom pathlib import Path\n'
            'def worker(stage):\n'
            '    Path(OUT).mkdir(parents=True, exist_ok=True)\n'
            '    payload=dict(project=str(ROOT), output=str(OUT), source=str(SOURCE), experiment=NAME, checkpoint=CHECKPOINT, revision=REVISION, stage=stage)\n'
            '    (Path(OUT)/"received.json").write_text(json.dumps(payload))\n')
        self.options = dict(project=str(self.root), output=str(self.root / 'results/custom-run'),
                            source=str(self.root / 'results/original-sae'), experiment='custom-run',
                            checkpoint='custom/classifier', revision='fixed-custom-revision',
                            stage='quality', sae_training_enabled=False)

    def run_bootstrap(self):
        config = self.root / 'config.json'
        config.write_text(json.dumps(self.options))
        return subprocess.run([sys.executable, '-c', self.bootstrap, str(config)], capture_output=True, text=True)

    def test_jupyter_variables_reach_background_worker(self):
        result = self.run_bootstrap()
        self.assertEqual(result.returncode, 0, result.stderr)
        received = _bert_paths().loads_result_json((Path(self.options['output']) / 'received.json').read_text())
        self.assertEqual(received, {k: v for k, v in self.options.items() if k != 'sae_training_enabled'})

    def test_notebook_cannot_enable_sae_training(self):
        self.options['sae_training_enabled'] = True
        result = self.run_bootstrap()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((Path(self.options['output']) / 'received.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
