"""Regression for extracted controls and leakage protection in the new search."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('workflow', ROOT/'scripts/sae_concept_workflow.py')
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)


def shared_selection():
    tree = ast.parse((ROOT/'sfc_alti/causal_feature_selection.py').read_text(encoding='utf-8'))
    namespace = {'np':np}
    for name in ('candidate_universe','select_feature_sets'):
        node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<shared>','exec'),namespace)
    return namespace


class SelectionRegressionTests(unittest.TestCase):
    def test_original_multi_layer_controls_and_matching_are_exactly_preserved(self):
        original = ROOT/'imdb_experiment/upstream_snapshot/sfc_alti/causal_feature_selection.py'
        if not original.exists(): self.skipTest('Local archived source required')
        tree = ast.parse(original.read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_candidates')
        loop = next(n for n in function.body if isinstance(n,ast.For))
        start = next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='eligible')
        block = [n for n in loop.body[start:] if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                 and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='feature_table')]
        wrapper = ast.parse('''def legacy(feature_table,discovery,config):
    sets={name:{} for name in ['selected','random','activation_matched','all']}
    rng=np.random.default_rng(config['seed'])
    for layer in dict.fromkeys(r['layer'] for r in feature_table):
        layer_table=[r for r in feature_table if r['layer']==layer]
        stats=discovery['layers'][str(layer)];universe=stats['universe']
    return sets
''')
        wrapper.body[0].body[2].body.extend(block)
        namespace={'np':np}
        exec(compile(ast.fix_missing_locations(wrapper),'<archived>','exec'),namespace)
        rng=np.random.default_rng(17)
        discovery={'layers':{}}
        effects=[]
        for layer in (0,11):
            discovery['layers'][str(layer)]={'universe':list(range(32)),
                'firing_frequency':rng.uniform(.01,.8,32).tolist(),'mean_when_active':rng.uniform(0,3,32).tolist()}
            effects.extend({'layer':layer,'feature_id':i,'firing_frequency':.2,'mean_effect':(-1)**i*(i%11+.01)} for i in range(32))
        current=shared_selection()['select_feature_sets']
        for k in (4,8,16):
            cfg={'seed':42,'selected_features_per_layer':k,'causal_min_abs_effect':0}
            a,b=copy.deepcopy(discovery),copy.deepcopy(discovery)
            self.assertEqual(namespace['legacy'](effects,a,cfg),current(effects,b,cfg))
            self.assertEqual(a,b)

    def test_candidate_expansion_uses_the_original_full_score_order_and_ties(self):
        rank=shared_selection()['candidate_universe']
        scores=[1.,0.,2.,2.,.5]
        self.assertEqual(rank(scores,3),[2,3,0])
        self.assertEqual(rank(scores,5)[:3],rank(scores,3))
        self.assertEqual(rank(scores,None),list(range(5)))

    def test_confirmation_never_selects_a_different_k(self):
        self.assertEqual(wf.choose_search_k({32:{'passed':False},128:{'passed':True},64:{'passed':True}}),64)
        self.assertIsNone(wf.choose_search_k({32:{'passed':False},64:{'passed':False}}))


class ConfirmationDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.confirmation_test_',dir=ROOT/'scripts')
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.output=self.root/'results/new'
        self.output.mkdir(parents=True)
        self.pool=self.root/'source.parquet'
        self.pool.write_bytes(b'fixed source fixture')
        self.settings=dict(confirmation_pool=str(self.pool),confirmation_pool_sha256=wf.sha256(self.pool),
                           formal_prefix=2,confirmation_start=2,confirmation_samples=4)
        self.rows=pd.DataFrame({'text':['formal negative','formal positive',' LEAKED  text ',
                              'eligible negative A','eligible positive A','eligible negative B','eligible positive B',
                              'formal negative','long sample'], 'label':[0,1,0,0,1,0,1,0,0]})
        module=ModuleType('sfc_alti.data_loader')
        module.text_hash=lambda text:hashlib.sha256(re.sub(r'\s+',' ',text.strip().lower()).encode()).hexdigest()
        def validate(parts):
            rows=[r for group in parts.values() for r in group]
            if len({module.text_hash(r['text']) for r in rows})!=len(rows):raise ValueError('Leakage')
        module.validate_disjoint=validate
        parts={'train':[dict(sample_id='old',role='train',text='leaked text',label=0,text_hash=module.text_hash('leaked text'))]}
        wf.write_json(self.root/'results/previous/data_partitions.json',parts)
        self.experiment=SimpleNamespace(parts=parts,cfg={'max_length':200},
            tokenizer=lambda text:{'input_ids':[0]*(201 if text.startswith('long') else 10)})
        for p in (patch.object(wf,'ROOT',self.root),patch.object(wf,'OUT',self.output),patch.object(wf,'DATASET','fixture'),
                  patch.dict(sys.modules,{'sfc_alti.data_loader':module}),patch.object(pd,'read_parquet',return_value=self.rows)):
            p.start();self.addCleanup(p.stop)

    def test_confirmation_excludes_existing_partitions_prefix_duplicates_and_long_rows(self):
        rows=wf.prepare_confirmation(self.experiment,self.settings)
        self.assertEqual({r['original_index'] for r in rows},{3,4,5,6})
        self.assertEqual(sum(r['label']==0 for r in rows),2)
        self.assertEqual(sum(r['label']==1 for r in rows),2)
        self.assertTrue(all(r['role']=='confirmation' for r in rows))
        self.assertEqual(wf.prepare_confirmation(self.experiment,self.settings),rows)

    def test_changed_source_or_frozen_confirmation_is_rejected(self):
        self.settings['confirmation_pool_sha256']='wrong'
        with self.assertRaisesRegex(ValueError,'source checksum'):wf.prepare_confirmation(self.experiment,self.settings)
        self.settings['confirmation_pool_sha256']=wf.sha256(self.pool)
        wf.prepare_confirmation(self.experiment,self.settings)
        path=self.output/'search/confirmation_samples.json'
        rows=wf.read_json(path);rows[0]['text']='tampered'
        wf.write_json(path,rows)
        with self.assertRaisesRegex(ValueError,'identity changed'):wf.prepare_confirmation(self.experiment,self.settings)


if __name__=='__main__':unittest.main(verbosity=2)
