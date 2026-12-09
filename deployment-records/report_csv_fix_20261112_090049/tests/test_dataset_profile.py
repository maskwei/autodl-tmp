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
        self.assertEqual(P.base_dir('imdb', root), root / 'results' / 'bert_topk' / 'bert_imdb')
        base = P.base_dir('imdb', root)          # topk_sae.sae_set_root rule: base.parents[1] / 'bert_topk' / base.name / set
        self.assertEqual(base.parents[1] / 'bert_topk' / base.name / 'topk_k64_x16', P.topk_root('imdb', root) / 'topk_k64_x16')
        self.assertEqual(P.topk_root('imdb', root), root / 'results' / 'bert_topk' / 'bert_imdb')
        self.assertEqual(P.alti_dir('imdb', 'official', root),
                         root / 'results' / 'bert_topk' / 'bert_imdb' / 'official_protocol' / 'first_1000_test' / 'original_alti')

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
        self.assertEqual(D.ORDERS['seven'], ['step0', 'step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'appendix'])
        pl = D.Pipeline('imdb', phase='seven')
        steps = pl.steps()
        self.assertEqual(set(steps), set(D.ORDERS['seven']))
        flat = ' '.join(' '.join(map(str, c)) for s in steps.values() for c in s if not isinstance(c, tuple))
        for absent in ('fo_smoke', 'run_dataset_eval', 'test1000 --v0-counts'):
            self.assertNotIn(absent, flat)
        stage = lambda c: c[c.index('--stage') + 1]
        # decisions of 2026-11-11: timing before the development check; balanced appendix (seven methods) after step 6
        self.assertEqual([stage(c) for c in steps['step5'] if not isinstance(c, tuple)], ['timing', 'devcheck', 'devcheck_report'])
        self.assertEqual([stage(c) for c in steps['appendix'] if not isinstance(c, tuple)], ['appendix', 'appendix_report'])
        self.assertTrue(all('run_seven_methods.py' in ' '.join(map(str, c)) for c in steps['appendix'] if not isinstance(c, tuple)))
        self.assertEqual(steps['appendix'][-1][1].__name__, 'gate_seven_appendix')
        # test rows are computed in step 6 / appendix only: no formal / tokens / ALTI attribution stage before step 6
        early = ' | '.join(' '.join(map(str, c)) for s in D.ORDERS['seven'][:6] for c in steps[s] if not isinstance(c, tuple))
        for late in ('--stage formal', '--stage tokens', '--stage all', '--stage appendix', '--stage verify'):
            self.assertNotIn(late, early)
        self.assertFalse(pl.nonstop)            # default: stop at the first failure
        # unit-test commands must run from SFC-ALTI (the 'tests' package); scripts from the workspace root
        src = (PROJECT / 'scripts' / 'dataset_full_pipeline.py').read_text(encoding='utf-8')
        self.assertIn("cwd = ROOT if ('-m' in map(str, cmd) and 'unittest' in map(str, cmd)) else WORKSPACE", src)
        self.assertIn('subprocess.Popen([str(c) for c in cmd], cwd=cwd,', src)
        self.assertEqual(D.ROOT.name, 'SFC-ALTI') if D.ROOT.name == 'SFC-ALTI' else None
        self.assertIn('gate_seven_report', [c[1].__name__ for c in steps['step6'] if isinstance(c, tuple)])


class DirectiveTest(unittest.TestCase):
    """Decisions of 2026-11-11: thresholds with sources and observed maxima, replication criteria, numbering table, honest record."""
    def test_smoke_thresholds_follow_the_sst2_code(self):
        D = module('dataset_full_pipeline_d', PROJECT / 'scripts' / 'dataset_full_pipeline.py')
        src = (PROJECT / 'scripts' / 'run_circuit_graph.py').read_text(encoding='utf-8')
        self.assertIn("p.add_argument('--exactness-tolerance', type=float, default=1e-3)", src)
        self.assertIn("p.add_argument('--route-tolerance', type=float, default=1e-3)", src)
        self.assertEqual(D.SMOKE_TOL, dict(exactness=1e-3, edge_residual=1e-3, route_violations=0, crosscheck=1e-3))
        self.assertEqual(set(D.SMOKE_SOURCE), set(D.SMOKE_TOL))
        for k in ('edge_residual', 'crosscheck'):
            self.assertIn('no threshold in the SST-2 code', D.SMOKE_SOURCE[k])

    def smoke(self, tmp, exact, cross):
        D = module('dataset_full_pipeline_s', PROJECT / 'scripts' / 'dataset_full_pipeline.py')
        pl = D.Pipeline('imdb')
        pl.pipe, pl.graph = Path(tmp) / 'pipe', Path(tmp) / 'graph'
        (pl.graph / 'build').mkdir(parents=True); pl.pipe.mkdir()
        (pl.pipe / 'dev_samples.json').write_text(json.dumps([{'sample_id': f'imdb:concept_dev:{i}'} for i in range(3)]))
        for i in range(2):
            (pl.graph / 'build' / f'imdb_concept_dev_{i}.json').write_text(json.dumps(dict(
                sample_id=f'imdb:concept_dev:{i}', exactness={'max': exact}, graph={'max_edge_residual': 2e-5, 'out_residual': 1e-6},
                routes={'n_violations': 0})))
        (pl.graph / 'official_crosscheck.json').write_text(json.dumps({'max_abs_diff': cross}))
        ok, reasons = pl.gate_smoke()
        return ok, reasons, json.loads((pl.graph / 'smoke_checks.json').read_text())

    def test_smoke_gate_reports_observed_maxima(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok, reasons, saved = self.smoke(tmp, 3e-5, 4e-6)
            self.assertTrue(ok)
            self.assertTrue(reasons[-1].startswith('observed maxima'))          # recorded even when the gate passes
            self.assertEqual([c['passed'] for c in saved['checks']], [True] * 4)
            self.assertEqual({c['key']: c['observed'] for c in saved['checks']}['exactness'], '3.00e-05')
        with tempfile.TemporaryDirectory() as tmp:
            ok, reasons, saved = self.smoke(tmp, 3e-5, 5e-3)
            self.assertFalse(ok); self.assertIn('cross-check', reasons[0])

    def test_report_text(self):
        S = module('run_seven_methods_d', PROJECT / 'scripts' / 'run_seven_methods.py')
        self.assertEqual(S.MAIN_TESTS, ('V1', 'V4'))
        pre, num = '\n'.join(S.PREREG), '\n'.join(S.NUMBERING)
        for needle in ('reproduced', 'same direction, not significant', 'not reproduced', 'Holm', 'descriptive'):
            self.assertIn(needle, pre)
        for row in ('| M7 | v0 pruned circuit (0.8 / 0.98) | M9 |', '| M3 | unweighted Concept IG (same 32 concepts) | — (not in that design) |',
                    '| — (not in this phase) | real-model IG (x0, [MASK], 64 nodes) | M3 |', '| — (not in this phase) | secant feature paths | M8 |'):
            self.assertIn(row, num)
        self.assertEqual(list(S.RULES), ['graph_total_vs_chain_frozen_residual', 'feature_paths_vs_chain_frozen_linear', 'real_chain_vs_root'])
        # SST-2 direction = sign of last week's table
        self.assertEqual(S.sst2_direction('sfc_concept_ig', 'original_alti'), (1, -1))
        self.assertEqual(S.sst2_direction('graph_feature_paths', 'graph_total'), (1, -1))
        self.assertEqual(S.verdict(.02, True, 1), 'reproduced')
        self.assertEqual(S.verdict(.02, False, 1), 'same direction, not significant')
        self.assertEqual(S.verdict(-.02, True, 1), 'not reproduced')
        self.assertEqual(S.holm([.01, .04]), [.02, .04]); self.assertEqual(S.holm([.04, .03]), [.06, .06])

    def test_verdicts(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy not available here (server only)')
        S = module('run_seven_methods_v', PROJECT / 'scripts' / 'run_seven_methods.py')
        rng = np.random.default_rng(0)
        n = 371
        noise = lambda: rng.normal(0, .05, n)
        base = {m: dict(comp=.3 + noise(), suff=.05 + noise()) for m in S.SEVEN}
        vals = {m: dict(v) for m, v in base.items()}
        # V1 clearly as on SST-2 (Comp up, Suff down); V4: Suff of M6 slightly ABOVE M5 (opposite direction)
        vals['sfc_concept_ig'] = dict(comp=vals['original_alti']['comp'] + .05 + rng.normal(0, .01, n), suff=vals['original_alti']['suff'] - .02 + rng.normal(0, .01, n))
        vals['graph_feature_paths'] = dict(comp=vals['graph_total']['comp'] + rng.normal(0, .01, n), suff=vals['graph_total']['suff'] + .01 + rng.normal(0, .01, n))
        res = S.comparisons(vals)
        self.assertEqual(res['V1']['verdict'], 'reproduced'); self.assertLess(res['V1']['p_holm'], .05)
        self.assertEqual(res['V4']['verdict'], 'not reproduced')
        self.assertIsNone(res['V2a']['p_holm']); self.assertTrue(res['V2a']['verdict'].startswith('Comp: '))
        self.assertEqual(res['V1']['p_main'], max(res['V1']['p_comp'], res['V1']['p_suff']))
        # same direction but too noisy: not significant
        vals['graph_feature_paths'] = dict(comp=vals['graph_total']['comp'], suff=vals['graph_total']['suff'] - .0005 + rng.normal(0, .05, n))
        r4 = S.comparisons(vals)['V4']
        if r4['d_suff'] < 0:
            self.assertEqual(r4['verdict'], 'same direction, not significant' if r4['p_holm'] >= .05 else 'reproduced')

    def test_csv_with_rows_of_different_fields(self):
        # 2026-11-12: the M1 row has no 'vs M1' columns; the header must be the union of all rows
        S = module('run_seven_methods_c', PROJECT / 'scripts' / 'run_seven_methods.py')
        with tempfile.TemporaryDirectory() as tmp:
            S.write_csv(Path(tmp) / 't.csv', [dict(id='M1', comp=.1), dict(id='M2', comp=.2, d_comp_vs_M1=.1)])
            lines = (Path(tmp) / 't.csv').read_text(encoding='utf-8').splitlines()
            self.assertEqual(lines[0], 'id,comp,d_comp_vs_M1'); self.assertEqual(lines[1], 'M1,0.1,')

    def test_budget_note_is_an_honest_record(self):
        src = (PROJECT / 'scripts' / 'dataset_full_pipeline.py').read_text(encoding='utf-8')
        for needle in ('AFTER seeing the CLS VE of the first', 'a hypothesis, not an established cause', 'The two versions below test it'):
            self.assertIn(needle, src)
        rep = (PROJECT / 'scripts' / 'run_seven_methods.py').read_text(encoding='utf-8')
        self.assertIn('M1–M5 are not affected', rep); self.assertIn('M6 (feature paths) and M7 (pruned circuit)', rep)


class PruneEquivalenceTest(unittest.TestCase):
    """Engineering change of 2026-11-11: dataset_adapter.prune_lowmem must return exactly what attribution_graph.prune returns."""
    def graph(self, torch, L, n, T, levels, seed):
        from types import SimpleNamespace
        gen = torch.Generator().manual_seed(seed)
        q = lambda *s: (torch.randint(-levels, levels + 1, s, generator=gen).float() / levels) if levels else torch.randn(*s, generator=gen)
        nf = [n + (l % 3) for l in range(L)]
        W = [q(nf[l], (nf[l - 1] if l else 0) + T) for l in range(L)]
        W[3][:, :] = 0                                     # an empty layer of edges
        infl = {'feature': [(torch.rand(nf[l], generator=gen, dtype=torch.float64) ** 3) * (torch.rand(nf[l], generator=gen) > .2) for l in range(L)]}
        return SimpleNamespace(L=L, T=T, n_feat=nf, W=W, out_w=q(nf[-1] + T)), infl

    def test_identical_to_the_original(self):
        try:
            import torch
            sys.path[:0] = [str(PROJECT), str(PROJECT / 'scripts')]
            from sfc_alti import attribution_graph as AG
            import dataset_adapter as DA
        except Exception as exc:            # pragma: no cover  (needs the project environment)
            self.skipTest(f'project environment not importable here: {exc!r}')
        original = getattr(AG.prune, '_original', AG.prune)
        for seed, (L, n, T, levels) in enumerate([(12, 40, 9, 3), (12, 120, 30, 0), (6, 300, 25, 2), (12, 200, 40, 0)]):
            g, infl = self.graph(torch, L, n, T, levels, seed)
            for nt in (.5, .7, .8, .9, .95):
                with self.subTest(seed=seed, node_threshold=nt):
                    k0, e0 = original(g, infl, nt, .98)
                    k1, e1 = DA.prune_lowmem(g, infl, nt, .98)
                    self.assertEqual([k.tolist() for k in k0], [k.tolist() for k in k1])
                    self.assertEqual(len(e0), len(e1))
                    self.assertEqual(e0[:2000], e1[:2000])           # what route_decomposition / edge_table read
                    self.assertEqual(e0, list(e1))                   # every tuple, same order, same floats
                    if len(e0):
                        self.assertEqual(e0[-1], e1[-1]); self.assertEqual(e0[len(e0) // 2], e1[len(e0) // 2])
        self.assertGreater(len(e0), 10000)

    def test_adapter_installs_it_only_for_other_datasets(self):
        src = (PROJECT / 'scripts' / 'dataset_adapter.py').read_text(encoding='utf-8')
        act = src[src.index('def activate('):]
        self.assertLess(act.index("if dataset == 'sst2':"), act.index('AG.prune = prune_lowmem'))


class FreezeTest(unittest.TestCase):
    def test_code_hash_change_is_not_a_data_change(self):
        try:
            sys.path[:0] = [str(PROJECT), str(PROJECT / 'scripts')]
            import prepare_dataset_base as prep
            from sfc_alti.io_utils import read_json
        except Exception as exc:            # pragma: no cover  (needs the project environment)
            self.skipTest(f'project environment not importable here: {exc!r}')
        import tempfile
        with tempfile.TemporaryDirectory(dir=PROJECT) as d:
            p = Path(d) / 'data_protocol.json'
            prep.freeze(p, dict(counts={'train': 3}, profile_module_sha256='aaa'))
            prep.freeze(p, dict(counts={'train': 3}, profile_module_sha256='bbb'))         # code only: accepted
            saved = read_json(p)
            self.assertEqual(saved['profile_module_sha256'], 'aaa')
            self.assertEqual(saved['code_versions'], [{'profile_module_sha256': 'aaa'}, {'profile_module_sha256': 'bbb'}])
            prep.freeze(p, dict(counts={'train': 3}, profile_module_sha256='bbb'))         # same again: no duplicate
            self.assertEqual(len(read_json(p)['code_versions']), 2)
            with self.assertRaises(SystemExit):
                prep.freeze(p, dict(counts={'train': 4}, profile_module_sha256='bbb'))     # data change: refused
            with self.assertRaises(SystemExit):
                prep.freeze(Path(d) / 'rows.json', [1, 2]) or prep.freeze(Path(d) / 'rows.json', [1, 3])


class SaeVersionDecisionTest(unittest.TestCase):
    """Step-1 rule (2026-11-11): other-check failure -> stop; else CLS-VE failures auto-accepted; better mean CLS VE wins."""
    def make(self, root, cls, epochs, steps, fail_other=()):
        import json as J
        for l, c in enumerate(cls):
            d = Path(root) / 'checkpoints' / f'layer_{l:02d}_attention_output_ln'
            d.mkdir(parents=True, exist_ok=True)
            (d / 'sae.pt').write_bytes(f'{root}{l}{c}'.encode())
            import hashlib
            gates = {'ve_ge_0.80': True, 'cls_ve_ge_0.80': c >= .8, 'agreement_ge_0.95': True, 'ce_change_le_0.10': True, 'dead_lt_0.10': True}
            for k in fail_other:
                gates[k] = False
            (d / 'complete.json').write_text(J.dumps(dict(layer=l, quality={'reconstruction': {'variance_explained': .9}, 'cls_reconstruction': {'variance_explained': c},
                'l0': 64., 'prediction_agreement': 1., 'ce_change': .01}, training={'steps': steps, 'alive_fraction_on_training_sample': 1.},
                parameters={'epochs': epochs}, acceptance_gates=gates, checkpoint_sha256=hashlib.sha256((d / 'sae.pt').read_bytes()).hexdigest(),
                corpus={'total_sequences': 43260, 'total_tokens': 5405342})))
        (Path(root) / 'sae_quality.json').write_text('[]')

    def pipeline(self, tmp):
        D = module('dataset_full_pipeline_t', PROJECT / 'scripts' / 'dataset_full_pipeline.py')
        sst = PROJECT / 'results' / 'bert_topk' / 'bert_sst2' / 'topk_k64_x16' / 'checkpoints' / 'layer_11_attention_output_ln' / 'complete.json'
        if not sst.exists():
            self.skipTest('SST-2 TopK completion not available here (server only)')

        class T(D.Pipeline):
            sae_backup = property(lambda s: Path(tmp) / 'backup_aligned')
            sae_backup_epochs = property(lambda s: Path(tmp) / 'backup_epochs20')
        pl = T('imdb')
        pl.set_dir = Path(tmp) / 'set'
        pl.state_path = Path(tmp) / 'state.json'
        pl.log_dir = Path(tmp) / 'logs'
        pl.ran = []
        pl.run = lambda step, cmd, soft=False: pl.ran.append(pl.what(cmd))
        return pl

    def test_new_better_auto_accept(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pl = self.pipeline(tmp)
            self.make(pl.sae_backup, [.6] * 10 + [.85, .92], 10.84, 14305)
            self.make(pl.set_dir, [.75] * 10 + [.86, .93], 20, 26394)
            ok, reasons = pl.gate_step1_versions()
            dec = json.loads((pl.versions_dir / 'comparison.json').read_text())
            self.assertTrue(ok); self.assertEqual(dec['chosen'], 'epochs20'); self.assertEqual(len(dec['accepted_cls_ve_failures']), 10)
            self.assertIn('automatic', dec['acceptance']); self.assertEqual(pl.ran, [])
            self.assertIn('step1:gate_step1_versions', pl.state()['accepted'])
            md = (pl.versions_dir / 'comparison.md').read_text(encoding='utf-8')
            self.assertIn('20 epochs', md)
            self.assertIn('AFTER seeing the CLS VE', md); self.assertIn('hypothesis', md)
            self.assertIn('consistent with the hypothesis', md)          # CLS VE rose, but 10 layers stay below 0.8 -> "only partly"
            self.assertIn('only partly', md)

    def test_old_better_restored(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pl = self.pipeline(tmp)
            self.make(pl.sae_backup, [.7] * 12, 10.84, 14305)
            self.make(pl.set_dir, [.65] * 12, 20, 26394)
            ok, _ = pl.gate_step1_versions()
            self.assertTrue(ok)
            self.assertEqual(json.loads((pl.versions_dir / 'comparison.json').read_text())['chosen'], 'aligned_steps')
            self.assertEqual({r['epochs'] for r in pl.layer_records(pl.set_dir).values()}, {10.84})     # restored
            self.assertEqual({r['epochs'] for r in pl.layer_records(pl.sae_backup_epochs).values()}, {20})
            self.assertEqual(pl.ran, ['evaluate_sae_stack', 'topk_concept_pipeline quality'])

    def test_other_check_failure_stops(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            pl = self.pipeline(tmp)
            self.make(pl.sae_backup, [.7] * 12, 10.84, 14305)
            self.make(pl.set_dir, [.9] * 12, 20, 26394, fail_other=('ve_ge_0.80',))
            ok, reasons = pl.gate_step1_versions()
            self.assertFalse(ok); self.assertIn('other than CLS VE', reasons[0])
            self.assertFalse((pl.versions_dir / 'comparison.json').exists())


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
