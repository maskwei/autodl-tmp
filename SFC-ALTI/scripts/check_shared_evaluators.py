"""Compare shared evaluator changes with archived originals, without training."""
import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def extract(path, function, namespace):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[function]


def formal_regression(original, current, output):
    """Run the full aggregation and ranking function on deterministic cached inputs."""
    methods = ('sfc_concept_ig','sfc_concept_ig_unweighted','matched_feature_concept_ig')
    baseline_names = ('original_alti','historical__sfc_concept_ig','D2')
    rows = [{'sample_id':f'fixture_{i}', 'original_index':i} for i in range(3)]
    def bootstrap(values, seed, repetitions):
        a = np.asarray(values, dtype=float)
        draw = np.random.default_rng(seed).integers(0,len(a),(repetitions,len(a)))
        means = a[draw].mean(axis=1)
        lo,hi = np.quantile(means,[.025,.975])
        return {'mean':float(a.mean()),'ci_low':float(lo),'ci_high':float(hi)}
    def metric(i, j):
        return {'comp':.1 + i*.01 + j*.02, 'suff':.03 + i*.001 + j*.002}
    def curves(i, j):
        return {'comp':[.9,.8,.7,.6,.5,.4], 'suff':[.9,.9,.85,.8,.75,.7]}
    def baseline(context,domain,row):
        i=row['original_index']
        names=baseline_names if domain=='sst2' and not getattr(context,'only_alti',False) else baseline_names[:1]
        return dict(input_ids=[101,3,4,5,102], target_class=i%2, original_probability=.9,
                    methods={m:dict(scores=[0,.1+j*.01,.4,.2,0],metrics=metric(i,j),curves=curves(i,j)) for j,m in enumerate(names)})
    def attribute(context,path,row,ids,target,method,engine):
        j=methods.index(method)
        return dict(scores=[0,.3+j*.01,.2,.1,0],runtime_seconds=.1,peak_gpu_memory_bytes=0,ig_steps=100,
                    completeness_delta=.0001,all_zero_attribution=False)
    def evaluate(context,row,payload,directory):
        i=row['original_index']
        return dict(metrics={m:metric(i,4+j) for j,m in enumerate(payload)},
                    curves={m:curves(i,4+j) for j,m in enumerate(payload)})
    module=ModuleType('sfc_alti.concept_integrated_gradients')
    module.official_order=lambda scores:sorted(range(1,len(scores)-1),key=lambda i:-scores[i])
    # Function-level extraction avoids importing any training orchestration.
    def run(file, folder, explicit=False):
        folder.mkdir(parents=True)
        (folder/'frozen_causal_weights.json').write_text('{}')
        context=SimpleNamespace(out=folder,key='fixed',scope=Path('fixture'),metadata={'model_fingerprint':'fixed'},
                                engine=lambda:None, only_alti=explicit)
        store=SimpleNamespace(load=baseline,save=lambda *args:None)
        helper=SimpleNamespace(require_gate=lambda path:None,cached_attribute=attribute,official_evaluate=evaluate)
        namespace=dict(np=np, METHODS=methods, existing_workflow=lambda:helper, read_json=read_json,
                       write_json=write_json,csv_write=lambda *args:None,canonical_hash=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest(),
                       sha256=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(),bootstrap_ci=bootstrap,say=lambda text:None)
        function=extract(file,'evaluate_formal',namespace)
        with patch.dict(sys.modules,{'sfc_alti.concept_integrated_gradients':module}):
            return function(context,'sst2',rows,store,Path('preflight_gate.json'),**({'references':['original_alti']} if explicit else {}))
    old=run(original,output/'formal_old')
    new=run(current,output/'formal_shared')
    for result in (old,new):
        result.pop('source_preflight',None)
    if old != new:
        raise AssertionError('Legacy SST2 aggregation, ranking, contrasts or comparator order changed')
    configured=run(current,output/'formal_configured',True)
    if len(configured['methods']) != 4:
        raise AssertionError('Explicit original_alti comparison failed on SST2 fixture')
    return {'legacy_sst2_exact_equal':True,'sst2_explicit_alti_only_passed':True,'fixture_samples':len(rows)}


def gpu_regression(archive, project, config, output):
    """One saved IMDB example; compare both legacy filename routes exactly."""
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_XET='1')
    sys.path[:0]=[str(project),str(project/'scripts')]
    from sfc_alti.config import setup_environment
    setup_environment()
    import torch
    torch.set_num_threads(2)
    from sfc_alti.model_loader import load_model
    from official_comp_suff import upstream_evaluator,notebook_metrics,working_directory
    run=Path(config['output'])
    cfg=read_json(run/'manifest.json')['config']
    model,tokenizer,metadata=load_model(cfg)
    row=read_json(run/'data_partitions.json')['test'][0]
    base=read_json(run/'baselines'/config['dataset']/f"sample_{row['original_index']:05d}.json")['result']
    payload={'original_alti':copy.deepcopy(base['methods']['original_alti']),
             'protocol_regression':copy.deepcopy(base['methods']['original_alti'])}
    namespace=dict(np=np,os=os,contextlib=contextlib,io=io,SimpleNamespace=SimpleNamespace,
                   read_json=read_json,upstream_evaluator=upstream_evaluator,notebook_metrics=notebook_metrics,working_directory=working_directory)
    current=extract(project/'scripts/sfc_concept_ig_workflow.py','official_evaluate',dict(namespace))
    old_imdb=extract(archive/'scripts/imdb_reuse_mixed_sae_workflow.py','official_imdb_evaluate',dict(namespace))
    old_sst2=extract(archive/'scripts/sfc_concept_ig_workflow.py','official_evaluate',dict(namespace))
    context=SimpleNamespace(cfg=cfg,model=model,tokenizer=tokenizer,evaluation_dataset='imdb')
    a=old_imdb(context,row,payload,output/'imdb_old')
    b=current(context,row,payload,output/'imdb_shared')
    if a!=b: raise AssertionError('IMDB real probability curves changed')
    del context.evaluation_dataset
    c=old_sst2(context,row,payload,output/'sst2_old')
    d=current(context,row,payload,output/'sst2_shared')
    if c!=d or b!=d: raise AssertionError('Legacy SST2 route changed real probability curves')
    if b['metrics']['original_alti']!=b['metrics']['protocol_regression']:
        raise AssertionError('Method renaming changed scores')
    return dict(real_gpu_examples=1, sample_id=row['sample_id'],target_checkpoint=metadata['checkpoint'],
                imdb_exact_equal=True,legacy_sst2_route_exact_equal=True,renamed_scores_exact_equal=True,
                metrics=b['metrics'],scope='single-example routing regression, not a new formal experiment')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--config',type=Path)
    args=parser.parse_args()
    if args.output.exists(): raise ValueError('Regression output must be a fresh directory')
    args.output.mkdir(parents=True)
    result={'formal':formal_regression(args.archive/'scripts/mixed_sae_workflow.py',args.project/'scripts/mixed_sae_workflow.py',args.output)}
    if args.config:
        result['gpu']=gpu_regression(args.archive,args.project,read_json(args.config),args.output)
    write_json(args.output/'regression.json',result)
    print(json.dumps(result,indent=2))
