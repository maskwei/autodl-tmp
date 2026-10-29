"""Protocol/IO regression only; no pretrained-model experiments or SAE training."""
from pathlib import Path
from types import SimpleNamespace
import ast,copy,json,sys,tempfile,unittest
from unittest.mock import patch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).parent)]
import sae_concept_workflow as shared
post=shared.post_sae

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.c=dict(project=str(self.root),source_run=str(self.root/'results/train'),output=str(self.root/'results/post'),
            profile_path=str(self.root/'profile.json'),training_notebook=str(self.root/'train.ipynb'),
            diagnostic_samples=16,confirmation_samples=256,resume_training=True,stage='inspect')

    def test_old_controller_prevents_duplicate_training(self):
        c=post.configure(self.c)
        with patch.object(shared,'_post_inspect',return_value={'conflicting_old_dispatchers':[123],'completed_layers':0}),patch.object(shared.subprocess,'run') as run:
            self.assertFalse(post.ensure_training(c));run.assert_not_called()
        self.assertEqual(post.read(Path(c['output'])/'status.json')['state'],'handoff_required')

    def test_confirmation_candidate_cannot_be_replaced(self):
        c=post.configure(self.c);out=post.freeze(c)
        r=post.Runtime.__new__(post.Runtime);r.c=c;r.out=out;r.scopes={'layer_03':[3],'layer_11':[11]}
        r.confirmation=[{'sample_id':str(i)} for i in range(256)]
        d=dict(complete=True,table_sha256='table',selection_sha256='features')
        post.write(out/'diagnostic_complete.json',d)
        choice=dict(scope='layer_03',reason='class and complement evidence reviewed',reviewed_from_diagnostic=True,
            table_sha256='table',selection_sha256='features')
        post.write(c['decision_path'],choice)
        self.assertEqual(r.freeze_candidate()['layers'],[3])
        choice['scope']='layer_11';post.write(c['decision_path'],choice)
        with self.assertRaisesRegex(ValueError,'cannot change'):r.freeze_candidate()

    def test_no_automatic_last_layer_choice(self):
        c=post.configure(self.c);r=post.Runtime.__new__(post.Runtime);r.c=c;r.out=post.freeze(c)
        self.assertIsNone(r.freeze_candidate())
        self.assertEqual(post.read(r.out/'status.json')['state'],'layer_review_required')

    def test_unsupported_selected_layer_does_not_fall_back(self):
        import sfc_concept_ig_workflow as wf
        c=post.configure(self.c);r=post.Runtime.__new__(post.Runtime);r.c=c
        with patch.object(wf,'stage_weights') as weights:
            r.formal(SimpleNamespace(),{'layers':[3]})
            weights.assert_not_called()
        self.assertEqual(post.read(Path(c['output'])/'status.json')['selected_layers'],[3])

class NumericalRoutingTests(unittest.TestCase):
    def test_explicit_length_policy_matches_direct_tokenizer_and_encode(self):
        from sfc_alti.config import load_config
        from sfc_alti.model_loader import load_model,encode,LengthLimitedTokenizer
        cfg=load_config(dict(mode='smoke',device='cpu',max_length=512,length_policy='truncate'))
        model,tokenizer,metadata=load_model(cfg)
        wrapped=LengthLimitedTokenizer(tokenizer,512)
        short='this movie is good .'
        long=' '.join([short]*150)
        for text in [short,long]:
            expected=tokenizer(text,truncation=True,max_length=512)['input_ids']
            self.assertEqual(wrapped(text)['input_ids'],expected)
            self.assertEqual(wrapped.encode(text),expected)
            self.assertEqual(encode(wrapped,text,cfg,'cpu')['input_ids'][0].tolist(),expected)
            self.assertEqual(expected[0],tokenizer.cls_token_id)
            self.assertEqual(expected[-1],tokenizer.sep_token_id)
        self.assertEqual(wrapped(short)['input_ids'],tokenizer(short)['input_ids'])
        self.assertEqual(len(wrapped(long)['input_ids']),512)
        self.assertGreater(len(tokenizer(long)['input_ids']),512)

    def test_original_random_sequence_is_global_across_layers(self):
        import numpy as np
        from sfc_alti.causal_feature_selection import select_feature_sets
        table=[dict(layer=l,feature_id=f,firing_frequency=.5,mean_effect=32-f) for l in range(3) for f in range(32)]
        found={'layers':{str(l):dict(universe=list(range(32)),firing_frequency=[.5]*32,
            mean_when_active=list(range(1,33))) for l in range(3)}}
        cfg=dict(seed=42,selected_features_per_layer=4,causal_min_abs_effect=0)
        actual=select_feature_sets(table,copy.deepcopy(found),cfg)
        rng=np.random.default_rng(42)
        expected={str(l):rng.choice(list(range(4,32)),4,replace=False).tolist() for l in range(3)}
        self.assertEqual(actual['random'],expected)

    def test_default_and_imdb_nine_method_aggregation_match_original(self):
        import numpy as np
        import sfc_concept_ig_workflow as wf
        root=Path(__file__).resolve().parents[1]
        backup=root/'exports/post_sae_20261025_v2/backup/scripts/sfc_concept_ig_workflow.py'
        old_ast=ast.parse(backup.read_text())
        node=next(n for n in old_ast.body if isinstance(n,ast.FunctionDef) and n.name=='collect_comparison')
        with tempfile.TemporaryDirectory(dir=root/'exports') as tmp:
            tmp=Path(tmp);legacy=tmp/'baselines';rows=[dict(sample_id=f'case{i}',original_index=i) for i in range(3)]
            metrics={};curves={k:{} for k in ('comp','suff')}
            for j,m in enumerate(wf.LEGACY):
                key='ours' if m=='original_alti' else m
                metrics[key]={k:{'per_sample':[.1+i*.01+j*.02 for i in range(3)]} for k in curves}
                for k in curves:curves[k][key]=[[.9,.8,.7,.6,.5,.4] for i in range(3)]
            post.write(legacy/'per_sample_metrics.json',metrics)
            for domain in ('sst2','imdb'):
                for k in curves:post.write(legacy/'data/AUPC'/f'bert_{domain}_{k}_bins.json',curves[k])
            for row in rows:
                post.write(legacy/'attributions'/f"sample_{row['original_index']:05d}.json",dict(target_class=row['original_index']%2,
                    methods={m:dict(scores=[0,.1+j*.01,.4,.2,0],runtime_seconds=.2) for j,m in enumerate(wf.LEGACY)}))
            def run(folder,original=False,domain=None,baseline_methods=None):
                for row in rows:
                    case=folder/'formal'/f"sample_{row['original_index']:05d}"
                    evaluation=dict(metrics={m:{k:.2+row['original_index']*.01 for k in curves} for m in wf.METHODS},
                        curves={m:{k:[.9,.8,.7,.6,.5,.4] for k in curves} for m in wf.METHODS})
                    post.write(case/'official_metrics.json',dict(evaluation=evaluation,checksum=wf.canonical_hash(evaluation)))
                    for j,m in enumerate(wf.METHODS):
                        result=dict(scores=[0,.3+j*.01,.2,.1,0],runtime_seconds=.1,peak_gpu_memory_bytes=0,ig_steps=100,
                            completeness_delta=.0001,completeness_abs_error=.0001,completeness_tolerance=.005,all_zero_attribution=False)
                        post.write(case/(m+'.json'),dict(result=result,checksum=wf.canonical_hash(result)))
                ctx=SimpleNamespace(out=folder,test=rows,old_alignment={'included':rows})
                if baseline_methods is not None:ctx.baseline_methods=baseline_methods
                if domain:ctx.evaluation_dataset=domain;ctx.baseline_dir=legacy
                if original:
                    namespace=vars(wf).copy();namespace['OLD']=legacy
                    exec(compile(ast.Module(body=[node],type_ignores=[]),str(backup),'exec'),namespace)
                    return namespace['collect_comparison'](ctx)
                with patch.object(wf,'OLD',legacy):return wf.collect_comparison(ctx)
            old=run(tmp/'old',True)
            self.assertEqual(old,run(tmp/'new_default'))
            self.assertEqual(old,run(tmp/'new_imdb',domain='imdb'))
            # Four-method aggregation must reproduce the retained methods'
            # original statistics, even without any of the five extra caches.
            for row in rows:
                p=legacy/'attributions'/f"sample_{row['original_index']:05d}.json"
                record=post.read(p);record['methods']={'original_alti':record['methods']['original_alti']}
                post.write(p,record)
            post.write(legacy/'per_sample_metrics.json',{'ours':metrics['ours']})
            for kind in curves:
                post.write(legacy/'data/AUPC'/f'bert_imdb_{kind}_bins.json',{'ours':curves[kind]['ours']})
            four=run(tmp/'four',domain='imdb',baseline_methods=('original_alti',))
            self.assertTrue(four['complete']);self.assertEqual(four['N'],old['N'])
            self.assertEqual([x['method'] for x in four['methods']],['original_alti',*wf.METHODS])
            originals={x['method']:x for x in old['methods']}
            for row in four['methods']:
                for key,value in row.items():self.assertEqual(value,originals[row['method']][key])
            self.assertEqual(len(four['contrasts']),4)

    def test_official_probability_curves_identical_for_dataset_routing(self):
        import sfc_concept_ig_workflow as wf
        from sfc_alti.config import load_config
        from sfc_alti.model_loader import load_model
        root=Path(__file__).resolve().parents[1]
        cfg=load_config(dict(mode='smoke',device='cpu'))
        model,tokenizer,meta=load_model(cfg)
        row=dict(sample_id='fixture',text='this movie is good .')
        count=len(tokenizer(row['text'])['input_ids'])
        methods={m:dict(scores=[float((i+j)%count) for i in range(count)]) for j,m in enumerate(wf.LEGACY+wf.METHODS)}
        ctx=SimpleNamespace(model=model,tokenizer=tokenizer,cfg=cfg)
        with tempfile.TemporaryDirectory(dir=root/'exports') as tmp:
            a=wf.official_evaluate(ctx,row,methods,Path(tmp)/'sst2')
            ctx.evaluation_dataset='imdb'
            b=wf.official_evaluate(ctx,row,methods,Path(tmp)/'imdb')
        self.assertEqual(a,b)

if __name__=='__main__':unittest.main(verbosity=2)
