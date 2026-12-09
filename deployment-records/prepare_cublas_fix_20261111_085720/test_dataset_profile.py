"""CPU-only contracts of the dataset-transfer layer (no torch / numpy / models needed)."""
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


P = module('dataset_profile', PROJECT / 'sfc_alti' / 'dataset_profile.py')
paths = module('result_paths', PROJECT / 'sfc_alti' / 'result_paths.py')
NEW_FILES = ['sfc_alti/dataset_profile.py', 'scripts/dataset_adapter.py', 'scripts/prepare_dataset_base.py',
             'scripts/official_alti_dataset.py', 'scripts/run_dataset_eval.py', 'scripts/dataset_full_pipeline.py', 'scripts/run_seven_methods.py',
             'tests/test_dataset_profile.py', 'notebooks/bert_imdb_circuit/24_BERT_IMDB_Full_Pipeline.ipynb']


class LayoutTest(unittest.TestCase):
    def test_paths(self):
        root = Path('/root/autodl-tmp/SFC-ALTI')
        self.assertEqual(P.base_dir('imdb', root), root / 'results' / 'bert' / 'bert_imdb')
        self.assertEqual(P.topk_root('imdb', root), root / 'results' / 'bert_topk' / 'bert_imdb')
        self.assertEqual(P.alti_dir('imdb', 'official', root),
                         root / 'results' / 'bert' / 'bert_imdb' / 'official_protocol' / 'first_1000_test' / 'original_alti')

    def test_result_paths_never_rewrite_dataset_outputs(self):
        root = '/root/autodl-tmp/SFC-ALTI'
        for p in (P.topk_root('imdb', Path(root)) / 'topk_k64_x16' / 'concept_pipeline' / 'v1' / 'x.json',
                  P.base_dir('imdb', Path(root)) / 'manifest.json', P.alti_dir('imdb', 'balanced', Path(root)) / 'summary.json'):
            for text in (p.as_posix(), str(p).replace('/', '\\')):
                self.assertEqual(paths.relocate_path_text(text), text)
        self.assertEqual(paths.relocate_path_text('results' + '/bert_topk/bert_imdb/topk_k64_x16'), 'results' + '/bert_topk/bert_imdb/topk_k64_x16')

    def test_new_files_have_no_migration_sensitive_literal(self):
        # scripts/migrate_bert_results.py rewrites the slash-joined literal (also for bert_topk); new code builds paths from parts
        for f in NEW_FILES:
            text = (PROJECT / f).read_text(encoding='utf-8')
            if Path(f).suffix == '.ipynb':
                # Saved output and metadata may contain paths printed at runtime.
                notebook = json.loads(text)
                text = '\n'.join(''.join(cell.get('source', [])) for cell in notebook['cells'])
            self.assertNotIn('results' + '/bert_', text, f)
            self.assertNotIn('results' + '\\\\bert_', text, f)

    def test_notebook_guard_ignores_saved_outputs_and_metadata(self):
        printed_path = 'results' + '/bert_topk/bert_imdb'
        notebook = {
            'cells': [{'cell_type': 'code', 'source': ['print(path)\n'],
                       'outputs': [{'output_type': 'stream', 'name': 'stdout', 'text': [printed_path]}]}],
            'metadata': {'saved_path': printed_path},
        }
        with tempfile.TemporaryDirectory(prefix='.layout_test_', dir=PROJECT / 'tests') as temporary:
            root = Path(temporary)
            (root / 'sample.ipynb').write_text(json.dumps(notebook), encoding='utf-8')
            with patch.dict(globals(), PROJECT=root, NEW_FILES=['sample.ipynb']):
                self.test_new_files_have_no_migration_sensitive_literal()

    def test_notebook_guard_rejects_source_literals(self):
        literals = ['results' + '/bert_example', 'results' + '\\\\bert_example']
        with tempfile.TemporaryDirectory(prefix='.layout_test_', dir=PROJECT / 'tests') as temporary:
            root = Path(temporary)
            for cell_type in ('code', 'markdown'):
                for literal in literals:
                    with self.subTest(cell_type=cell_type, literal=literal):
                        notebook = {'cells': [{'cell_type': cell_type, 'source': ['# ' + literal]}]}
                        (root / 'sample.ipynb').write_text(json.dumps(notebook), encoding='utf-8')
                        with patch.dict(globals(), PROJECT=root, NEW_FILES=['sample.ipynb']):
                            with self.assertRaises(AssertionError):
                                self.test_new_files_have_no_migration_sensitive_literal()


class PreparationTest(unittest.TestCase):
    def test_entrypoints_set_deterministic_cuda_environment(self):
        for name in ('prepare_dataset_base', 'dataset_full_pipeline'):
            with self.subTest(entrypoint=name), patch.dict(os.environ):
                os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
                module(name, PROJECT / 'scripts' / (name + '.py'))
                self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')

    def test_entrypoints_preserve_explicit_cuda_environment(self):
        for name in ('prepare_dataset_base', 'dataset_full_pipeline'):
            with self.subTest(entrypoint=name), patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':16:8'):
                module(name, PROJECT / 'scripts' / (name + '.py'))
                self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'], ':16:8')

    def test_model_check_display_handles_missing_output(self):
        notebook = json.loads((PROJECT / 'notebooks' / 'bert_imdb_circuit' /
                               '24_BERT_IMDB_Full_Pipeline.ipynb').read_text(encoding='utf-8'))
        source = next(''.join(cell['source']) for cell in notebook['cells']
                      if cell['cell_type'] == 'code' and "jload(BASE / 'model_check.json')" in ''.join(cell['source']))
        display_node = ast.parse(source).body[-1]
        with tempfile.TemporaryDirectory(prefix='.model_check_test_', dir=PROJECT / 'tests') as temporary:
            base = Path(temporary)
            messages = []

            def jload(path):
                return json.loads(path.read_text(encoding='utf-8'))

            namespace = {'BASE': base, 'LOGS': base / 'logs', 'jload': jload,
                         'print': lambda *args: messages.append(' '.join(map(str, args)))}
            exec(compile(ast.Module(body=[display_node], type_ignores=[]), '<model-check-display>', 'exec'), namespace)
            self.assertTrue(any('model_check.json' in message for message in messages))


class EvalRowsTest(unittest.TestCase):
    def test_official_protocol(self):
        es = P.EVAL_SETS['official']
        self.assertEqual(es['indices'], tuple(range(1000)))
        texts = {i: f'review {i}' for i in range(25000)}
        n = lambda t: 150 if int(t.split()[1]) % 3 else 250            # every third row too long
        inc, skip = P.select_eval_rows('imdb', 'official', texts.__getitem__, lambda i: 0, n)
        self.assertEqual([r['original_index'] for r in inc], [i for i in range(1000) if i % 3])
        self.assertEqual([s['dataset_index'] for s in skip], [i for i in range(1000) if not i % 3])
        self.assertTrue(all(r['sample_id'] == f"imdb:official_test:{r['original_index']}" for r in inc))
        self.assertTrue(all(r['token_count'] <= P.MAX_LENGTH for r in inc))

    def test_boundary_is_inclusive(self):
        inc, skip = P.select_eval_rows('imdb', 'official', lambda i: 'x', lambda i: 0, lambda t: 200)
        self.assertEqual((len(inc), len(skip)), (1000, 0))
        inc, skip = P.select_eval_rows('imdb', 'official', lambda i: 'x', lambda i: 0, lambda t: 201)
        self.assertEqual((len(inc), len(skip)), (0, 1000))

    def test_balanced_appendix(self):
        idx = P.EVAL_SETS['balanced']['indices']
        self.assertEqual(idx, tuple(range(500)) + tuple(range(12500, 13000)))
        lab = lambda i: 0 if i < 12500 else 1
        inc, _ = P.select_eval_rows('imdb', 'balanced', lambda i: f't{i}', lab, lambda t: 10)
        self.assertEqual(sum(r['label'] for r in inc), 500)
        self.assertEqual(len(set(r['sample_id'] for r in inc)), 1000)

    def test_alignment_layout(self):
        inc, skip = P.select_eval_rows('imdb', 'official', lambda i: f't{i}', lambda i: 0, lambda t: 300 if t == 't5' else 9)
        a = P.alignment(1000, inc, skip)
        self.assertEqual(a['considered'], 1000)
        self.assertEqual(a['skipped'], [dict(dataset_index=5, token_count=300)])
        self.assertEqual(set(a['included'][0]), {'dataset_index', 'sample_id', 'token_count'})


class DevPoolTest(unittest.TestCase):
    def pool(self, n=1500, seed=0):
        rng = random.Random(seed)
        rows = [dict(sample_id=f'imdb:official_train:{i}', original_index=i, text=f'text {i}', text_hash=P.text_hash(f'text {i}'),
                     label=rng.randint(0, 1), source='imdb:None:train') for i in range(n)]
        return P.pool_order(rows, 'imdb')

    def test_split(self):
        s = P.dev_pool_split(self.pool(), 'imdb')
        self.assertEqual((len(s['dev']), len(s['confirmation']), len(s['token_dev'])), (256, 256, 64))
        hashes = [{r['text_hash'] for r in s[k]} for k in ('dev', 'confirmation', 'token_dev')]
        self.assertFalse(hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2])
        self.assertEqual(sum(r['label'] for r in s['confirmation']), 128)
        self.assertTrue(all(r['sample_id'].startswith('imdb:concept_dev:') for r in s['dev']))
        self.assertTrue(all('label' in r for r in s['confirmation'] + s['token_dev']))

    def test_deterministic_and_order_independent(self):
        a = P.dev_pool_split(self.pool(), 'imdb')
        rows = self.pool()
        random.Random(1).shuffle(rows)
        b = P.dev_pool_split(P.pool_order(rows, 'imdb'), 'imdb')
        self.assertEqual(a, b)

    def test_too_small(self):
        with self.assertRaises(RuntimeError):
            P.dev_pool_split(self.pool(300), 'imdb')


class StepBudgetTest(unittest.TestCase):
    def test_sst2_budget(self):
        # SST-2 TopK corpus: 2,929,632 tokens, 20 epochs, batch 4096 -> 14,305 steps
        self.assertEqual(math.ceil(20 * 2929632 / 4096), 14305)
        for n in (2929632, 5_612_345, 7_000_001, 4096 * 14305):
            e = P.epochs_for_steps(14305, n, 4096)
            self.assertEqual(max(1, math.ceil(e * n / 4096)), 14305)


class SevenMethodsTest(unittest.TestCase):
    def test_definitions(self):
        S = module('run_seven_methods', PROJECT / 'scripts' / 'run_seven_methods.py')
        self.assertEqual(list(S.M.values()), [f'M{i}' for i in range(1, 8)])
        self.assertEqual(S.CIG, ['sfc_concept_ig', 'sfc_concept_ig_unweighted', 'matched_feature_concept_ig'])   # concept_integrated_gradients.METHODS
        self.assertEqual(S.GRAPH, ['graph_total', 'graph_feature_paths', 'graph_circuit'])                      # run_circuit_graph.TOKEN_METHODS
        self.assertEqual(set(S.SST2_EXPECTED), set(S.M))
        self.assertEqual(S.REPS, 10000)
        names = [c[0] for c in S.CHECKS]
        self.assertEqual(names, ['V1', 'V2a', 'V2b', 'V3a', 'V3b', 'V3c', 'V4', 'V5a', 'V5b', 'V5c'])
        for _, a, b, kind, _ in S.CHECKS:
            self.assertIn(a, S.M); self.assertIn(b, S.M); self.assertIn(kind, ('both', 'suff', 'describe'))
        self.assertTrue(all(k == 'describe' for n, _, _, k, _ in S.CHECKS if n.startswith('V5')))
        self.assertEqual(next(c for c in S.CHECKS if c[0] == 'V4')[3], 'suff')

    def test_pipeline_phase(self):
        D = module('dataset_full_pipeline', PROJECT / 'scripts' / 'dataset_full_pipeline.py')
        self.assertEqual(D.ORDERS['seven'], ['step0', 'step1', 'step2', 'step3', 'step4', 'step5', 'step6'])
        pl = D.Pipeline('imdb', phase='seven')
        steps = pl.steps()
        flat = ' '.join(' '.join(map(str, c)) for s in steps.values() for c in s if not isinstance(c, tuple))
        for absent in ('fo_smoke', 'run_dataset_eval', 'test1000 --v0-counts', 'appendix'):
            self.assertNotIn(absent, flat)
        self.assertFalse(pl.nonstop)            # default: stop at the first failure
        self.assertIn('gate_seven_report', [c[1].__name__ for c in steps['step6'] if isinstance(c, tuple)])


class AdapterTest(unittest.TestCase):
    def test_sst2_is_untouched(self):
        sys.path[:0] = [str(PROJECT), str(PROJECT / 'scripts')]
        try:
            import dataset_adapter
        except ImportError as exc:          # pragma: no cover
            self.skipTest(str(exc))
        dataset_adapter.activate('sst2')
        self.assertNotIn('train_topk_sae', sys.modules)
        self.assertNotIn('topk_concept_pipeline', sys.modules)
        self.assertEqual(dataset_adapter.STATE, {})

    def test_text_hash_matches_data_loader(self):
        try:
            sys.path.insert(0, str(PROJECT))
            from sfc_alti.data_loader import text_hash
        except Exception as exc:            # pragma: no cover  (needs the project environment)
            self.skipTest(f'data_loader not importable here: {exc!r}')
        for t in ('A  b\nC ', 'Great movie!<br /><br />Loved it', ''):
            self.assertEqual(P.text_hash(t), text_hash(t))


if __name__ == '__main__':
    unittest.main()
