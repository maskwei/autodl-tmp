"""CPU-only layout contracts; no torch, models or real checkpoints."""
import importlib.util
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


paths = module('result_paths', PROJECT/'sfc_alti/result_paths.py')
migration = module('migration', PROJECT/'scripts/migrate_bert_results.py')


class ResultPathsTest(unittest.TestCase):
    def test_old_absolute_relative_and_windows_paths(self):
        for before, after in (
            ('results/bert_sst2/x', 'results/bert/bert_sst2/x'),
            ('/root/autodl-tmp/SFC-ALTI/results/bert_imdb/x', '/root/autodl-tmp/SFC-ALTI/results/bert/bert_imdb/x'),
            (r'F:\Code\autodl-tmp\SFC-ALTI\results\bert_sst2\x', r'F:\Code\autodl-tmp\SFC-ALTI\results\bert\bert_sst2\x'),
            ('results/circuit/bert_sst2/x', 'results/circuit/bert_sst2/x'),
            ('results/bert/bert_sst2/x', 'results/bert/bert_sst2/x'),
            ('results/bert_topk/bert_sst2/topk_k32_x16/x', 'results/bert_topk/bert_sst2/topk_k32_x16/x'),
        ):
            self.assertEqual(paths.relocate_path_text(before), after)
            self.assertEqual(paths.relocate_path_text(after), after)

    def test_saved_metadata_is_not_modified(self):
        value = {'best_checkpoint':'results/bert_sst2/checkpoints/best.pt',
                 'identity':'frozen', 'code_sha256':{'results/bert_sst2/old':'abc'}}
        raw = json.dumps(value)
        loaded = paths.loads_result_json(raw)
        self.assertEqual(loaded['best_checkpoint'], 'results/bert/bert_sst2/checkpoints/best.pt')
        self.assertEqual(loaded['identity'], value['identity'])
        self.assertEqual(loaded['code_sha256'], value['code_sha256'])
        self.assertEqual(json.loads(raw), value)

    def test_dynamic_output_keeps_other_models_separate(self):
        for name in ('bert_sst2', 'synthetic-bert_sst2', 'pythia_test'):
            source = 'out = root / "results" / NAME\n'
            rewritten = migration.rewrite_python(source)
            namespace = {'root':Path('/workspace'), 'NAME':name}
            exec(rewritten,namespace)
            expected = Path('/workspace/results')/('bert' if name.startswith('bert_') else '.')/name
            self.assertEqual(namespace['out'], expected)
            self.assertEqual(migration.rewrite_python(rewritten), rewritten)

    def test_read_and_checkpoint_rewrite_is_idempotent(self):
        source = 'import json\nfrom pathlib import Path\ndef read(p):return json.loads(Path(p).read_text())\ndef ck(c):return ROOT/c["best_checkpoint"]\n'
        rewritten = migration.rewrite_python(source)
        self.assertIn('_bert_paths().loads_result_json', rewritten)
        self.assertIn('_bert_paths().result_path', rewritten)
        self.assertEqual(migration.rewrite_python(rewritten), rewritten)

    def test_notebook_keeps_outputs(self):
        notebook = {'cells':[{'cell_type':'code','source':["out=PROJECT/'results'/EXPERIMENT\n"],
                              'execution_count':7,'outputs':[{'output_type':'stream','name':'stdout','text':'historical output'}]}]}
        raw=json.dumps(notebook).encode()
        edited=json.loads(migration.transform(Path('test.ipynb'),raw))
        self.assertIn("'bert'", ''.join(edited['cells'][0]['source']))
        self.assertEqual(edited['cells'][0]['outputs'],notebook['cells'][0]['outputs'])
        self.assertEqual(edited['cells'][0]['execution_count'],7)

    def test_migration_moves_and_verifies_without_changing_results(self):
        with tempfile.TemporaryDirectory(prefix='.layout_test_',dir=PROJECT/'tests') as temporary:
            project=Path(temporary)
            (project/'sfc_alti').mkdir()
            (project/'scripts').mkdir()
            (project/'notebooks').mkdir()
            old=project/'results/bert_sst2'
            old.mkdir(parents=True)
            data=b'unchanged checkpoint bytes\x00\xff'
            (old/'best.pt').write_bytes(data)
            raw=json.dumps({'best_checkpoint':'results/bert_sst2/best.pt','identity':'frozen'}).encode()
            (old/'complete.json').write_bytes(raw)
            circuit=project/'results/circuit/bert_sst2'
            circuit.mkdir(parents=True)
            (circuit/'keep.json').write_bytes(b'{"status":"complete"}')
            source=project/'scripts/view.py'
            source.write_text("OUT=ROOT/'results'/'bert_sst2'\n")
            command=[sys.executable,str(PROJECT/'scripts/migrate_bert_results.py'),'--project',str(project)]
            applied=subprocess.run(command+['--apply'],capture_output=True,text=True)
            self.assertEqual(applied.returncode,0,applied.stderr+'\n'+applied.stdout)
            self.assertFalse(old.exists())
            self.assertEqual((project/'results/bert/bert_sst2/best.pt').read_bytes(),data)
            self.assertEqual((project/'results/bert/bert_sst2/complete.json').read_bytes(),raw)
            self.assertEqual((circuit/'keep.json').read_bytes(),b'{"status":"complete"}')
            again=subprocess.run(command,check=True,capture_output=True,text=True)
            plan=json.loads(again.stdout)
            self.assertEqual(plan['directories'],[])
            self.assertEqual(plan['edits'],[])
            backups=list((project/'exports').glob('bert_layout_*/before/scripts/view.py'))
            self.assertEqual(len(backups),1)
            self.assertEqual(backups[0].read_text(),"OUT=ROOT/'results'/'bert_sst2'\n")


if __name__ == '__main__':
    unittest.main()
