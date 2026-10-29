"""Check configuration isolation, legacy-result protection and SAE provenance."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('shared_workflow', Path(__file__).with_name('sae_concept_workflow.py'))
wf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wf)


class ConfiguredWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.shared_test_', dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / 'results/source'
        self.source.mkdir(parents=True)
        self.output = self.root / 'results/new'
        self.profile = self.source / 'method_frozen.json'
        self.parts = self.source / 'data_partitions.json'
        self.profile.write_text('{}')
        self.parts.write_text('{}')
        self.config = dict(project=str(self.root), source=str(self.source), output=str(self.output),
                           profile_path=str(self.profile), partitions_path=str(self.parts),
                           dataset='imdb', checkpoint='model/imdb', revision='fixed',
                           notebook=str(self.root / 'example.ipynb'))

    def test_notebook_handles_keep_dataset_output_and_progress_separate(self):
        imdb = wf.Workflow(self.config)
        other = copy.deepcopy(self.config)
        other.update(dataset='sst2', output=str(self.root / 'results/other'), checkpoint='model/sst2')
        sst2 = wf.Workflow(other)
        wf.write_json(self.output / 'status.json', {'state':'running'})
        wf.write_json(self.output / 'sfc/imdb/analysis/progress_imdb.json', {'completed':7,'expected':371})
        self.assertEqual(imdb.status()['formal_progress']['completed'], 7)
        self.assertEqual(sst2.status()['state'], 'not_started')
        self.assertNotIn('formal_progress', sst2.status())
        self.assertEqual(imdb.config['checkpoint'], 'model/imdb')

    def test_configuration_copy_is_detached_from_notebook_variables(self):
        self.config['parameters'] = {'top_k':16}
        session = wf.Workflow(self.config)
        self.config['parameters']['top_k'] = 8
        self.assertEqual(session.config['parameters']['top_k'], 16)

    def test_sae_training_cannot_be_enabled(self):
        self.config['sae_training_enabled'] = True
        with self.assertRaisesRegex(ValueError, 'cannot be enabled'):
            wf.Workflow(self.config)

    def test_output_cannot_alias_source_or_escape_results(self):
        for output in (self.source, self.root / 'elsewhere', self.output / 'nested'):
            self.config['output'] = str(output)
            with self.assertRaisesRegex(ValueError, 'separate direct child'):
                wf.Workflow(self.config)

    def test_changed_method_requires_fresh_output(self):
        original = wf.normalize_config(self.config)
        wf.write_json(self.output / 'workflow_config.json', original)
        for change in ({'parameters':{'top_k':16}}, {'dataset':'sst2'}, {'checkpoint':'other/model'}):
            changed = {**self.config, **change}
            with self.assertRaisesRegex(ValueError, 'new output'):
                wf.Workflow(changed).check_existing_configuration()
        # Requesting a later stage does not change the frozen method.
        wf.Workflow({**self.config, 'stage':'analyze'}).check_existing_configuration()

    def test_notebook_values_reach_serialized_worker_configuration(self):
        self.config.update(parameters={'top_k':16,'formal_limit':5}, stage='quality')
        session = wf.Workflow(self.config)
        lock = SimpleNamespace(LOCK_EX=1, flock=lambda *args:None)
        with patch.dict(sys.modules, {'fcntl':lock}), patch.object(wf,'live_worker',return_value=False), \
             patch.object(wf.subprocess,'check_output',return_value=''), \
             patch.object(wf.subprocess,'Popen',return_value=SimpleNamespace(pid=424242)) as launch:
            status = session.start()
        argv = launch.call_args.args[0]
        self.assertEqual(Path(argv[2]).name,'sae_concept_workflow.py')
        config_path = Path(argv[argv.index('--config')+1])
        saved = wf.read_json(config_path)
        self.assertEqual(saved,session.config)
        self.assertEqual(saved['parameters']['top_k'],16)
        self.assertEqual(saved['parameters']['formal_limit'],5)
        self.assertEqual(saved['stage'],'quality')
        self.assertEqual(status['pid'],424242)

    def test_completed_legacy_gate_failure_is_readable_but_new_profile_is_rejected(self):
        wf.write_json(self.output / 'manifest.json', {'model':{'checkpoint':'model/imdb','resolved_revision':'fixed'},
                     'config':{'dataset':'imdb'}, 'source_sae_directory':str(self.source)})
        wf.write_json(self.output / 'protected_sources.json', {str(p):wf.sha256(p) for p in (self.parts,self.profile)})
        session = wf.Workflow(self.config)
        session.check_existing_configuration()
        before = (self.output / 'manifest.json').read_bytes()
        self.profile.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            session.check_existing_configuration()
        self.assertEqual((self.output / 'manifest.json').read_bytes(), before)

    def test_real_stopped_run_reports_low_f_not_runtime_crash(self):
        evidence = Path(__file__).resolve().parents[1] / 'imdb_experiment/refactor_snapshot_20261024'
        if not evidence.exists():
            self.skipTest('Local read-only evidence snapshot not shipped with server script')
        analysis = self.output / 'sfc/imdb/analysis'
        analysis.mkdir(parents=True)
        for name in ('stage_a_gate.json','layer11_validation.csv'):
            shutil.copyfile(evidence / name, analysis / name)
        shutil.copyfile(evidence / 'status.json', self.output / 'status.json')
        state = wf.Workflow(self.config).status()
        self.assertEqual(state['stop_details']['kind'], 'scientific_gate')
        overall = next(r for r in state['stop_details']['observed'] if r['group']=='overall')
        self.assertAlmostEqual(overall['faithfulness'], .5394830555086656)
        self.assertEqual(overall['required_f'], .8)
        self.assertEqual(state['stage_status']['concept_ig'], 'blocked')

    def test_all_twelve_completed_layers_are_counted(self):
        wf.write_json(self.output / 'status.json', {'state':'complete','completed_layers':11})
        for layer in range(12):
            wf.write_json(self.output / f'sae_transfer_quality/layer_{layer:02d}.json', {'layer':layer})
        self.assertEqual(wf.Workflow(self.config).status()['completed_layers'], 12)

    def test_no_training_or_duplicate_official_evaluation_implementation(self):
        tree = ast.parse(Path(wf.__file__).read_text(encoding='utf-8'))
        calls = {n.func.id if isinstance(n.func,ast.Name) else n.func.attr for n in ast.walk(tree)
                 if isinstance(n,ast.Call) and isinstance(n.func,(ast.Name,ast.Attribute))}
        self.assertFalse(calls & {'train_or_load','StandardTrainer','backward','Adam','AdamW','SGD','step','train'})
        self.assertNotIn('official_imdb_evaluate', {n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)})


class SourceProvenanceTests(unittest.TestCase):
    def setUp(self):
        ConfiguredWorkflowTests.setUp(self)
        self.weights = self.source / 'layer_11/best.pt'
        self.weights.parent.mkdir()
        self.weights.write_bytes(b'original SAE bytes')
        self.completion = {'model_fingerprint':'source-sst2','hook':'attention.output.LayerNorm','fixture':False,
                           'trainer_config':{'activation_dim':768},'best_checkpoint':str(self.weights.relative_to(self.root)),
                           'checkpoint_sha256':wf.sha256(self.weights)}
        self.source_metadata = {'model_fingerprint':'source-sst2','vocabulary_sha256':'vocab'}
        self.target_metadata = {'model_fingerprint':'target-imdb','vocabulary_sha256':'vocab','layers':12,'hidden_size':768}
        for name,value in (('ROOT',self.root),('SOURCE',self.source)):
            context = patch.object(wf,name,value)
            context.start()
            self.addCleanup(context.stop)

    def check(self):
        wf.verify_source_completion(self.completion,self.source_metadata,self.target_metadata)

    def test_same_and_cross_classifier_reuse_keep_original_identity(self):
        original = copy.deepcopy(self.completion)
        self.check()
        self.target_metadata['model_fingerprint'] = 'source-sst2'
        self.check()
        self.assertEqual(self.completion, original)
        self.assertEqual(self.weights.read_bytes(), b'original SAE bytes')

    def test_source_identity_width_vocabulary_and_checksum_are_enforced(self):
        for key,value in (('model_fingerprint','wrong'),('checkpoint_sha256','wrong')):
            original = copy.deepcopy(self.completion)
            self.completion[key] = value
            with self.assertRaises(ValueError): self.check()
            self.completion = original
        for key,value in (('hidden_size',1024),('vocabulary_sha256','different')):
            original = copy.deepcopy(self.target_metadata)
            self.target_metadata[key] = value
            with self.assertRaises(ValueError): self.check()
            self.target_metadata = original


if __name__ == '__main__':
    unittest.main(verbosity=2)
