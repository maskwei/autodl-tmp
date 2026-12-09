#!/usr/bin/env python3
"""Shared mixed-corpus SAE experiment. Existing trainer/SFC/IG/evaluator are reused."""
import argparse
import contextlib
import copy
import fcntl
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ['HF_HUB_DISABLE_XET']='1'
from sfc_alti.config import setup_environment
setup_environment()
import numpy as np
import torch
from sfc_alti.io_utils import read_json,write_json,canonical_hash,bootstrap_ci
from scripts.sae_state import sha256,execution_identity
from sfc_alti.mixed_sae_data import NAME,DOMAINS,TRAIN_DOMAINS,prepare_partitions

OUT=ROOT/'results'/('bert' if str(NAME).startswith('bert_') else '.') / NAME
OLD=ROOT/'results/bert/bert_sst2'
HIST=OLD/'concept_ig/bert_sst2_layer11_cls_top32_369e1520d7d541dc'
OLD_OFFICIAL=OLD/'official_protocol/first_1000_test/all'
NOTEBOOK=ROOT/'notebooks/bert_sst2/07_BERT_Mixed_SAE_SFC_Concept_IG.ipynb'
METHODS=('sfc_concept_ig','sfc_concept_ig_unweighted','matched_feature_concept_ig')


def say(message):print(message,flush=True)


def csv_write(path,rows):
    import csv
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def update_status(**values):
    path=OUT/'status.json';old=read_json(path) if path.exists() else {}
    old.update(values);old['updated_unix']=time.time();write_json(path,old)


def read_status():
    status=read_json(OUT/'status.json') if (OUT/'status.json').exists() else {'state':'not_started'}
    states=[]
    for p in sorted((OUT/'checkpoints').glob('layer_*')):
        complete=p/'complete.json';resume=p/'resume_status.json'
        if complete.exists():
            c=read_json(complete);states.append(dict(layer=c['layer'],state='complete',steps=100000,
                elapsed_seconds=c['elapsed_seconds'],quality_pass=c['quality']['quality_gate_passed']))
        elif resume.exists():
            r=read_json(resume);states.append(dict(layer=r['layer'],state=r['status'],steps=r['completed_steps']))
    return dict(**status,sae_layers=states,report=str(OUT/'MIXED_SAE_SFC_CONCEPT_IG_REPORT.md'))


def live_pid(pid):
    try:
        args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
        return str(ROOT/'scripts/mixed_sae_workflow.py').encode() in args and b'--worker' in args
    except OSError:return False


def ensure_job(stage='all'):
    """Notebook starts or attaches to one fixed experiment, never duplicates a worker."""
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'launch.lock').open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        status=read_status()
        if live_pid(status.get('pid',-1)):return dict(action='attached',**status)
        if stage=='all' and status.get('state') in ('complete','completed_with_failed_gates'):
            return dict(action='reused_complete',**status)
        logfile=OUT/'workflow.log'
        with logfile.open('a',buffering=1) as stream:
            process=subprocess.Popen(['/root/autodl-tmp/envs/feature-circuits/bin/python','-u',str(Path(__file__)),
                '--worker','--stage',stage],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        update_status(state='starting',pid=process.pid,requested_stage=stage,logfile=str(logfile))
        return dict(action='started',**read_status())


class Experiment:
    def __init__(self):
        from sfc_alti.model_loader import load_model
        OUT.mkdir(parents=True,exist_ok=True)
        self.family='mixed'
        self.old_manifest=read_json(OLD/'manifest.json')
        self.cfg=copy.deepcopy(self.old_manifest['config'])
        self.cfg['revision']=self.old_manifest['model']['resolved_revision']
        self.cfg['activation_floor']=float(self.cfg['activation_floor'])
        self.cfg.update(experiment_id=NAME,general_corpus=None,general_corpus_path=None)
        self.model,self.tokenizer,self.metadata=load_model(self.cfg)
        if self.metadata['model_fingerprint']!=self.old_manifest['model']['model_fingerprint']:
            raise ValueError('Frozen BERT/model/tokenizer fingerprint changed')
        self.historical=read_json(HIST/'formal_summary.json')
        if not self.historical['complete'] or self.historical['N']!=1000:
            raise ValueError('Historical Concept IG benchmark is incomplete')
        self.profile=read_json(HIST/'method_frozen.json')['config']
        self.parts,self.data_protocol=prepare_partitions(ROOT,OUT,self.tokenizer,self.cfg,HIST)
        self.train=[r for d in TRAIN_DOMAINS for r in self.parts[d]['train']]
        self.validation=self.parts['sst2']['validation'][:self.cfg['sae_validation_samples']]
        # Source code and sampler semantics are part of full-state resume identity.
        self.cfg['mixed_data_protocol_sha256']=sha256(OUT/'data_protocol.json')
        self.cfg['mixed_sampler_sha256']=sha256(ROOT/'sfc_alti/mixed_sae_buffer.py')
        self.cfg['mixed_sampler_definition']='four domain queues, total32768, half-refresh, batch1024, exactly256 positions per source per batch'
        self.sources={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),
            ROOT/'sfc_alti/mixed_sae_data.py',ROOT/'sfc_alti/mixed_sae_buffer.py',
            ROOT/'scripts/sae_resume.py',ROOT/'scripts/sae_state.py',ROOT/'sfc_alti/train_sae.py',
            ROOT/'sfc_alti/causal_feature_selection.py',ROOT/'sfc_alti/concept_integrated_gradients.py',
            ROOT/'scripts/sfc_concept_ig_workflow.py',ROOT/'scripts/bert_figure3_validation.py',ROOT/'scripts/official_comp_suff.py']}
        training_sources={k:v for k,v in self.sources.items() if k in ['sfc_alti/mixed_sae_data.py',
            'sfc_alti/mixed_sae_buffer.py','scripts/sae_resume.py','scripts/sae_state.py','sfc_alti/train_sae.py']}
        identity=dict(name=NAME,model=self.metadata['model_fingerprint'],config=self.cfg,
            data_sha256=sha256(OUT/'data_partitions.json'),historical_profile_sha256=sha256(HIST/'method_frozen.json'),
            training_sources=training_sources,execution=execution_identity())
        location=OUT/'identity.json'
        if location.exists() and read_json(location)!=identity:
            raise ValueError('Mixed experiment model/data/code/precision identity conflict; existing progress protected')
        write_json(location,identity);self.identity=identity
        write_json(OUT/'source_revisions'/(canonical_hash(self.sources)[:16]+'.json'),self.sources)
        write_json(OUT/'manifest.json',dict(config=self.cfg,model=self.metadata,data_protocol=self.data_protocol,
            historical_baseline=str(HIST),historical_corpus='SST2 train10000 + WikiText2 train4730',
            new_corpus='SST2 + IMDB + Yelp Polarity + WikiText2 train',same_bert_all_domains=True,sources=self.sources))
        import yaml
        configfile=ROOT/'configs'/f'{NAME}.yaml'
        resolved=yaml.safe_dump(self.cfg,sort_keys=False)
        if configfile.exists() and configfile.read_text()!=resolved:raise ValueError('Existing mixed config differs')
        configfile.write_text(resolved)
        self.completions={}

    def protect_old(self):
        path=OUT/'protected_historical_files.json'
        if path.exists():return
        originals=[]
        originals.extend(p for p in OLD.rglob('*') if p.is_file() and not p.name.endswith('.lock'))
        for folder in ('sfc_alti','scripts','configs','notebooks/bert_sst2'):
            originals.extend(p for p in (ROOT/folder).iterdir() if p.is_file()
                and p.suffix in ('.py','.yaml','.ipynb') and 'mixed_sae' not in p.name.lower() and not p.name.startswith('07_'))
        for p in [Path(self.cfg['sfc_root'])/'ablation.py',Path(self.cfg['sfc_root'])/'experiments/faithfulness.ipynb',
                  Path(self.cfg['alti_root'])/'aupc.py',Path(self.cfg['alti_root'])/'src/contributions.py']:
            originals.append(p)
        write_json(path,{str(p):sha256(p) for p in sorted(set(originals))})
        say(f'PROTECTED_HISTORICAL_FILES={len(set(originals))}')

    def load_completions(self):
        self.completions={l:read_json(OUT/'checkpoints'/f'layer_{l:02d}_{self.cfg["sae_hook"]}'/'complete.json') for l in range(12)}
        return self.completions

    def train_all(self):
        from scripts import sae_resume
        from sfc_alti.mixed_sae_buffer import BalancedActivationBuffer,SharedForwardShards,verify_sampler
        self.protect_old()
        broker=SharedForwardShards(self.model,self.metadata,self.identity['data_sha256'])
        BalancedActivationBuffer.broker=broker
        sae_resume.BertActivationBuffer=BalancedActivationBuffer
        check=OUT/'sampler_correctness.json'
        if not check.exists():write_json(check,verify_sampler(self.model,self.tokenizer,self.metadata,self.train,self.cfg,broker))
        if not read_json(check)['passed']:raise RuntimeError('Sampler calibration did not pass')
        BalancedActivationBuffer.instances.clear()
        for layer in range(12):
            import shutil
            completed=(OUT/'checkpoints'/f'layer_{layer:02d}_{self.cfg["sae_hook"]}'/'complete.json').exists()
            if not completed and shutil.disk_usage(ROOT).free<5*1024**3:
                raise RuntimeError('Less than5GiB free for a crash-safe full-state checkpoint; no legacy files deleted')
            update_status(stage='train',current_layer=layer)
            say(f'MIXED_SAE_TRAIN_LAYER={layer}')
            sae,completion,reused=sae_resume.train_or_load(self.model,self.tokenizer,self.metadata,layer,
                self.train,self.validation,self.cfg,allow_training=True)
            self.completions[layer]=completion
            if not reused:
                buffer=BalancedActivationBuffer.instances.pop(layer)
                if buffer.consumed!=self.data_protocol['optimizer_positions_per_domain']:
                    raise AssertionError('Actual completed optimizer position counts differ from fixed source quotas')
                write_json(OUT/'checkpoints'/f'layer_{layer:02d}_{self.cfg["sae_hook"]}'/'sampling_statistics.json',
                    dict(actual_optimizer_positions=buffer.consumed,bias_initialization_positions=buffer.bias_consumed,
                         per_source_contexts_seen={d:q.contexts_seen for d,q in buffer.queues.items()},
                         full_state_resume_preserves_counts=True))
                del buffer
            # The original trainer owns optimizer/scheduler/buffer/RNG snapshots and best-MSE selection.
            write_json(OUT/'shared_forward_cache.json',broker.statistics())
            del sae;gc.collect();torch.cuda.empty_cache()
        write_json(OUT/'training_summary.json',dict(complete=True,layers=12,per_layer_steps=self.cfg['sae_steps'],
            actual_training_seconds=sum(c['elapsed_seconds'] for c in self.completions.values()),
            position_budget=self.data_protocol['optimizer_positions_per_domain'],
            cache=broker.statistics(),sae_checkpoints={str(l):c['checkpoint_sha256'] for l,c in self.completions.items()}))
        BalancedActivationBuffer.broker=None
        del broker;gc.collect();torch.cuda.empty_cache()

    def quality(self):
        from sfc_alti.train_sae import load_sae
        from sfc_alti.evaluate_sae import evaluate_sae
        from sfc_alti.model_loader import encode
        from sfc_alti.sae_hooks import attention_module,capture,output_hook
        from sfc_alti.feature_ablation import validate_noop
        self.load_completions();all_rows=[]
        for family in ('historical','mixed'):
            for layer in range(12):
                completion=self.completions[layer] if family=='mixed' else read_json(OLD/'checkpoints'/f'layer_{layer:02d}_{self.cfg["sae_hook"]}'/'complete.json')
                needed=[d for d in DOMAINS if not (OUT/'quality'/family/d/f'layer_{layer:02d}.json').exists()]
                if needed:sae=load_sae(completion,self.metadata,self.cfg['device'])
                for domain in DOMAINS:
                    folder=OUT/'quality'/family/domain;path=folder/f'layer_{layer:02d}.json'
                    if path.exists():result=read_json(path)
                    else:
                        began=time.perf_counter();torch.cuda.reset_peak_memory_stats()
                        rows=self.parts[domain]['validation']
                        result=evaluate_sae(self.model,self.tokenizer,sae,layer,rows,self.cfg,{0:0,1:1})
                        counts=torch.zeros(sae.dict_size);positions=0
                        with torch.no_grad():
                            for row in rows:
                                batch=encode(self.tokenizer,row['text'],self.cfg,self.cfg['device'],training=True)
                                _,hidden=capture(self.model,batch,layer);z=sae.encode(hidden)[batch['attention_mask'].bool()]
                                counts+=(z>0).sum(0).cpu();positions+=len(z)
                            batch=encode(self.tokenizer,rows[0]['text'],self.cfg,self.cfg['device'],training=True)
                            clean=self.model(**batch).logits
                            def noop(hidden):
                                z=sae.encode(hidden);rec=sae.decode(z);return rec+(hidden-rec)
                            with output_hook(attention_module(self.model,layer),noop):changed=self.model(**batch).logits
                            error=float((clean-changed).abs().max())
                        if error>3e-5:raise RuntimeError('Full SAE reconstruction+error no-op failed')
                        result.update(family=family,domain=domain,checkpoint_sha256=completion['checkpoint_sha256'],
                            dead_feature_ratio=float((counts==0).float().mean()),no_op_max_logit_error=error,
                            singleton_no_op=validate_noop(self.model,batch,sae,layer),
                            elapsed_seconds=time.perf_counter()-began,peak_gpu_memory_bytes=torch.cuda.max_memory_allocated())
                        folder.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(folder/f'layer_{layer:02d}_feature_frequency.npz',frequency=(counts/positions).numpy())
                        write_json(path,result)
                    all_rows.append(dict(family=family,domain=domain,layer=layer,mse=result['reconstruction']['mse'],
                        explained_variance=result['reconstruction']['variance_explained'],l0=result['l0'],
                        prediction_agreement=result['prediction_agreement'],dead_feature_ratio=result['dead_feature_ratio'],
                        no_op_max_logit_error=result['no_op_max_logit_error'],quality_passed=result['quality_gate_passed'],
                        original_accuracy=result.get('original_accuracy'),reconstructed_accuracy=result.get('reconstructed_accuracy')))
                    say(f'SAE_QUALITY {family} {domain} layer{layer}')
                if needed:del sae;gc.collect();torch.cuda.empty_cache()
        csv_write(OUT/'sae_quality_comparison.csv',all_rows)
        write_json(OUT/'sae_quality_summary.json',dict(complete=True,rows=all_rows,
            all_mixed_passed=all(r['quality_passed'] for r in all_rows if r['family']=='mixed')))


def balanced_rows(parts,role,count):
    result=[]
    for i in range(count):
        domain=DOMAINS[i%3];r=parts[domain][role][i//3]
        result.append(dict(r,role=role,source_original_index=r.get('original_index'),original_index=i))
    return result


def existing_workflow():
    import sfc_concept_ig_workflow as wf
    # Adapter is isolated to this worker; original files stay byte-identical. Mixed
    # dictionaries must NEVER reuse historical feature IDs, reference means or weights.
    wf.reuse_development_phase=lambda *args,**kwargs:False
    return wf


def prepare_selection(experiment,scope,parts):
    """Use actual existing discovery/causal-validation routines with SAE11 only."""
    from sfc_alti.train_sae import load_sae
    from sfc_alti import causal_feature_selection as selection
    scope.mkdir(parents=True,exist_ok=True)
    selected=scope/'causal_selection.json'
    if selected.exists():return read_json(selected)
    completion=experiment.completions[11]
    sae=load_sae(completion,experiment.metadata,experiment.cfg['device'])
    discovery_path=scope/'candidate_discovery.json'
    if discovery_path.exists():discovery=read_json(discovery_path)
    else:
        discovery=selection.discover_features(experiment.model,experiment.tokenizer,{11:sae},parts['discovery'],experiment.cfg)
        write_json(discovery_path,discovery)
    original=selection.active_nodes
    # Standard BERT final FFN/head reads CLS only. All non-CLS single-node effects
    # are identically zero; do not spend intervention replicas on those positions.
    selection.active_nodes=lambda features,universe,cfg,mean_reference=None:[n for n in original(features,universe,cfg,mean_reference) if n[0]==0]
    try:
        result=selection.validate_candidates(experiment.model,experiment.tokenizer,{11:sae},parts['causal_validation'],discovery,experiment.cfg)
    finally:selection.active_nodes=original
    result.update(sae_checkpoint_sha256=completion['checkpoint_sha256'],intervention_position_scope='Layer11/CLS; nonCLS classifier independence checked before training',
                  candidate_budget=experiment.cfg['candidate_universe_size'],old_feature_ids_or_weights_reused=False)
    write_json(selected,result)
    csv_write(scope/'feature_effects.csv',result['feature_effects'])
    del sae;gc.collect();torch.cuda.empty_cache()
    return result


class AnalysisContext:
    def __init__(self,experiment,scope,parts):
        from sfc_alti.train_sae import load_sae
        import bert_figure3_validation as figure3
        self.parent=experiment;self.cfg=experiment.cfg;self.model=experiment.model;self.tokenizer=experiment.tokenizer
        self.metadata=experiment.metadata;self.parts=parts;self.scope=scope;self.out=scope/'analysis';self.out.mkdir(parents=True,exist_ok=True)
        self.dev=parts['concept_development'];self.test=parts['test'];self.completions=experiment.completions
        self.sae=load_sae(self.completions[11],self.metadata,self.cfg['device'])
        selected=read_json(scope/'causal_selection.json');self.sets=selected['feature_sets']
        self.selected=self.sets['selected']['11'];self.matched=self.sets['activation_matched']['11']
        if len(self.selected)!=32 or len(self.matched)!=32:raise RuntimeError('New SAE did not yield the fixed32-feature design')
        self.reference_path=scope/'reference.pt'
        if not self.reference_path.exists():
            reference=figure3.make_reference(self.model,self.tokenizer,{11:self.sae},parts['reference'],self.cfg,8)
            temporary=self.reference_path.with_suffix('.pt.tmp');torch.save(reference,temporary);temporary.replace(self.reference_path)
        self.official=figure3.official_functions(Path(self.cfg['sfc_root']))
        self.config=copy.deepcopy(experiment.profile)
        self.config.update(selected=self.selected,matched=self.matched,dev_samples=len(self.dev),sae_family=experiment.family,
                           selection_scope=scope.name,training_data_protocol_sha256=sha256(OUT/'data_protocol.json'))
        self.numerics=self.config['numerics']
        self.identity=dict(config=self.config,model=self.metadata['model_fingerprint'],
            sae_hashes={str(l):c['checkpoint_sha256'] for l,c in self.completions.items()},
            selection_sha256=sha256(scope/'causal_selection.json'),reference_sha256=sha256(self.reference_path),
            dev_hashes=[r['text_hash'] for r in self.dev],sources=experiment.sources)
        self.key=canonical_hash(self.identity)[:16]
        if (self.out/'identity.json').exists() and read_json(self.out/'identity.json')!=self.identity:
            raise ValueError('Analysis identity conflict')
        write_json(self.out/'identity.json',self.identity)
        write_json(self.out/'fixed_samples.json',dict(development=self.dev,formal=self.test,reference=parts['reference'],
            independent_development_available=len(self.dev),formal_previously_inspected=scope.name=='sst2'))

    def native_again(self):
        from sfc_alti.model_loader import load_model
        self.model,self.tokenizer,metadata=load_model(self.cfg)
        if metadata['model_fingerprint']!=self.metadata['model_fingerprint']:raise ValueError('Classifier changed')
        self.parent.model=self.model;self.parent.tokenizer=self.tokenizer

    def engine(self):
        from sfc_alti.concept_integrated_gradients import ConceptIG
        return ConceptIG(self.model,self.tokenizer,self.sae,self.selected,self.matched,
                         read_json(self.out/'frozen_causal_weights.json'),self.numerics)


def preflight(experiment,scope,parts):
    wf=existing_workflow();wf.RUN=scope
    prepare_selection(experiment,scope,parts)
    context=AnalysisContext(experiment,scope,parts)
    try:
        wf.stage_preflight(context)
    finally:
        wf.figures(context)
    return context


class BaselineStore:
    def __init__(self,experiment):
        self.experiment=experiment
        self.old_metrics=read_json(OLD_OFFICIAL/'per_sample_metrics.json')
        self.old_curves={k:read_json(OLD_OFFICIAL/'data/AUPC'/f'bert_sst2_{k}_bins.json') for k in ('comp','suff')}
        alignment=read_json(OLD_OFFICIAL/'sample_alignment.json')['included']
        self.positions={r['sample_id']:i for i,r in enumerate(alignment)}

    def path(self,domain,row):return OUT/'baselines'/domain/f"sample_{row['original_index']:05d}.json"

    def load(self,context,domain,row):
        from sfc_alti.model_loader import encode
        wf=existing_workflow();path=self.path(domain,row)
        identity=dict(sample_id=row['sample_id'],text_hash=row['text_hash'],model=context.metadata['model_fingerprint'])
        if path.exists():
            saved=read_json(path)
            if saved['identity']!=identity or saved['checksum']!=canonical_hash(saved['result']):raise ValueError('Baseline cache changed')
            return saved['result']
        ids=context.tokenizer(row['text'])['input_ids']
        if domain=='sst2':
            old=read_json(OLD_OFFICIAL/'attributions'/f"sample_{row['original_index']:05d}.json")
            if old['input_ids']!=ids or old['sample_id']!=row['sample_id'] or old['text_hash']!=row['text_hash'] or old['model_fingerprint']!=context.metadata['model_fingerprint']:
                raise ValueError('SST2 fixed benchmark alignment changed')
            result={k:old[k] for k in ('input_ids','target_class','original_probability')};result['methods']={}
            j=self.positions[row['sample_id']]
            for name,key in [('original_alti','ours'),('D2','feature_conditioned_alti')]:
                source='original_alti' if name=='original_alti' else 'feature_conditioned_alti'
                result['methods'][name]=dict(scores=old['methods'][source]['scores'],
                    metrics={k:self.old_metrics[key][k]['per_sample'][j] for k in ('comp','suff')},
                    curves={k:self.old_curves[k][key][j] for k in ('comp','suff')})
            case=HIST/'formal'/f"sample_{row['original_index']:05d}"
            evaluation=read_json(case/'official_metrics.json')['evaluation']
            for method in METHODS:
                saved=read_json(case/(method+'.json'))
                if saved['checksum']!=canonical_hash(saved['result']):raise ValueError('Historical IG cache integrity failure')
                result['methods']['historical__'+method]=dict(scores=saved['result']['scores'],metrics=evaluation['metrics'][method],
                    curves=evaluation['curves'][method],runtime_seconds=saved['result']['runtime_seconds'])
        else:
            batch=encode(context.tokenizer,row['text'],context.cfg,context.cfg['device'])
            began=time.perf_counter();scores,logits=wf.official_scores(context.model,batch,context.cfg['alti_root'])
            target=int(logits.argmax(-1));prob=float(logits.softmax(-1)[0,target])
            result=dict(input_ids=ids,target_class=target,original_probability=prob,
                methods={'original_alti':dict(scores=scores.tolist(),runtime_seconds=time.perf_counter()-began)})
        self.save(domain,row,result)
        return result

    def save(self,domain,row,result):
        identity=dict(sample_id=row['sample_id'],text_hash=row['text_hash'],model=self.experiment.metadata['model_fingerprint'])
        write_json(self.path(domain,row),dict(identity=identity,result=result,checksum=canonical_hash(result)))


def evaluate_formal(context,domain,rows,baseline_store,source_gate,methods=METHODS,references=None):
    wf=existing_workflow();wf.require_gate(source_gate)
    # The original SST2 entry retains exactly its legacy comparator order.
    # A different classifier declares its own available comparators explicitly.
    if references is None:references=['original_alti']+(['historical__sfc_concept_ig','D2'] if domain=='sst2' else [])
    references=list(references)
    engine=context.engine();weight_hash=sha256(context.out/'frozen_causal_weights.json')
    folder=context.out/'formal'/domain;all_metrics=[];ranking=[];costs=[]
    from sfc_alti.concept_integrated_gradients import official_order
    from scipy.stats import spearmanr
    for count,row in enumerate(rows,1):
        base=baseline_store.load(context,domain,row);case=folder/f"sample_{row['original_index']:05d}"
        identity=dict(run_key=context.key,domain=domain,sample_id=row['sample_id'],weights_sha256=weight_hash,
                      model=context.metadata['model_fingerprint'],target=base['target_class'])
        path=case/'official_metrics.json'
        values={m:wf.cached_attribute(context,case/(m+'.json'),row,base['input_ids'],base['target_class'],m,engine) for m in methods}
        if path.exists():
            saved=read_json(path)
            if saved['identity']!=identity or saved['checksum']!=canonical_hash(saved['evaluation']):raise ValueError('Formal cache identity/integrity failure')
            evaluated=saved['evaluation']
        else:
            payload=dict(values)
            if 'metrics' not in base['methods']['original_alti']:payload['original_alti']=base['methods']['original_alti']
            evaluated=wf.official_evaluate(context,row,payload,case/'official')
            for name,curves in evaluated['curves'].items():
                if abs(curves['comp'][0]-base['original_probability'])>1e-5:raise ValueError('Official original probability differs')
            if 'original_alti' in evaluated['metrics']:
                base['methods']['original_alti'].update(metrics=evaluated['metrics']['original_alti'],curves=evaluated['curves']['original_alti'])
                baseline_store.save(domain,row,base)
            write_json(path,dict(identity=identity,evaluation=evaluated,checksum=canonical_hash(evaluated)))
        row_metrics={m:dict(metrics=evaluated['metrics'][m],scores=values[m]['scores'],curves=evaluated['curves'][m]) for m in methods}
        row_metrics.update(base['methods'])
        missing=set(references)-set(row_metrics)
        if missing:raise ValueError('Configured comparison baselines are unavailable: '+str(sorted(missing)))
        for method,value in row_metrics.items():
            all_metrics.append(dict(sample_id=row['sample_id'],method=method,target_class=base['target_class'],**value['metrics']))
        for method,value in values.items():
            costs.append(dict(sample_id=row['sample_id'],method=method,runtime_seconds=value['runtime_seconds'],
                peak_gpu_memory_bytes=value['peak_gpu_memory_bytes'],ig_nodes=value['ig_steps'],
                ig_completeness_delta=value['completeness_delta'],all_zero_attribution=value['all_zero_attribution']))
            for reference in references:
                a=np.asarray(value['scores'])[1:-1];b=np.asarray(base['methods'][reference]['scores'])[1:-1]
                constant=len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0
                ranks_a=official_order(value['scores']);ranks_b=official_order(base['methods'][reference]['scores'])
                record=dict(sample_id=row['sample_id'],method=method,reference=reference,
                    spearman=None if constant else float(spearmanr(a,b).statistic),constant_scores=constant)
                for k in (5,10):
                    n=min(k,len(ranks_a));aa=set(ranks_a[:n]);bb=set(ranks_b[:n]);both=len(aa&bb)
                    record[f'top{k}_overlap']=both/max(n,1);record[f'top{k}_jaccard']=both/max(len(aa|bb),1)
                ranking.append(record)
        write_json(context.out/f'progress_{domain}.json',dict(completed=count,expected=len(rows),domain=domain,scope=context.scope.name))
        if count==1 or count%10==0:say(f'FORMAL {context.scope.name} {domain} {count}/{len(rows)}')
        if sha256(context.out/'frozen_causal_weights.json')!=weight_hash:raise ValueError('Frozen causal weights changed during final evaluation')
    # All methods below use exactly the same completed sample sequence, with paired draws.
    tables=[];curves={};contrasts=[]
    names=list(dict.fromkeys(r['method'] for r in all_metrics))
    arrays={m:{k:np.asarray([r[k] for r in all_metrics if r['method']==m]) for k in ('comp','suff')} for m in names}
    for method in names:
        own=dict(scope=context.scope.name,domain=domain,method=method,N=len(rows))
        for metric in ('comp','suff'):
            ci=bootstrap_ci(arrays[method][metric],42,1000)
            own.update({metric:ci['mean'],metric+'_ci_low':ci['ci_low'],metric+'_ci_high':ci['ci_high']})
            for reference in references:
                ci=bootstrap_ci(arrays[method][metric]-arrays[reference][metric],42,1000)
                own.update({f'delta_{metric}_vs_{reference}':ci['mean'],f'delta_{metric}_vs_{reference}_ci_low':ci['ci_low'],f'delta_{metric}_vs_{reference}_ci_high':ci['ci_high']})
        tables.append(own)
    for a,b,label in [('sfc_concept_ig','sfc_concept_ig_unweighted','causal_weighting'),
                      ('sfc_concept_ig_unweighted','matched_feature_concept_ig','feature_selection_unweighted')]:
        if a not in arrays or b not in arrays:continue
        for metric in ('comp','suff'):
            contrasts.append(dict(comparison=label,metric=metric,**bootstrap_ci(arrays[a][metric]-arrays[b][metric],42,1000)))
    for method in names:
        records=[]
        for row in rows:
            base=baseline_store.load(context,domain,row)
            if method in base['methods']:records.append(base['methods'][method]['curves'])
            else:
                case=folder/f"sample_{row['original_index']:05d}"
                records.append(read_json(case/'official_metrics.json')['evaluation']['curves'][method])
        curves[method]={k:np.mean([r[k] for r in records],axis=0).tolist() for k in ('comp','suff')}
    costs_summary=[]
    for method in methods:
        own=[r for r in costs if r['method']==method]
        costs_summary.append(dict(method=method,mean_attribution_seconds=float(np.mean([r['runtime_seconds'] for r in own])),
            peak_gpu_memory_bytes=max(r['peak_gpu_memory_bytes'] for r in own),max_ig_abs_delta=max(abs(r['ig_completeness_delta']) for r in own),
            all_zero_count=sum(r['all_zero_attribution'] for r in own)))
    summary=dict(complete=True,scope=context.scope.name,domain=domain,N=len(rows),sample_ids=[r['sample_id'] for r in rows],
        methods=tables,contrasts=contrasts,mean_curves=curves,costs=costs_summary,source_preflight=str(source_gate),
        source_weights_sha256=weight_hash,shared_model=context.metadata['model_fingerprint'],
        aggregation='actual upstream aupc + existing notebook_metrics: five nonzero probability drops /6')
    if getattr(context,'config',{}).get('node_gate_policy')=='record_only':
        summary['evaluation_policy']='exploratory'
        summary['node_validation_passed']=read_json(context.out/'stage_a_gate.json')['passed']
        for row in tables:
            row.update(evaluation_policy='exploratory',node_validation_passed=summary['node_validation_passed'])
    csv_write(context.out/f'comparison_{domain}.csv',tables);csv_write(context.out/f'paired_contrasts_{domain}.csv',contrasts)
    csv_write(context.out/f'per_sample_metrics_{domain}.csv',all_metrics);csv_write(context.out/f'token_ranking_{domain}.csv',ranking)
    csv_write(context.out/f'cost_and_ig_delta_{domain}.csv',costs)
    write_json(context.out/f'formal_summary_{domain}.json',summary)
    return summary


def classifier_context(experiment,store):
    """Original BERT context metrics, independent of SAE reconstruction distortion."""
    rows=[]
    for domain in DOMAINS:
        results=[]
        for row in experiment.parts[domain]['test']:
            base=store.load(SimpleNamespace(model=experiment.model,tokenizer=experiment.tokenizer,cfg=experiment.cfg,
                                          metadata=experiment.metadata),domain,row)
            results.append((row,base))
        labeled=[(r,b) for r,b in results if r['label'] in (0,1)]
        rows.append(dict(domain=domain,split='fixed official test prefix, eligible lengths',N=len(results),
            labeled_N=len(labeled),accuracy=float(np.mean([r['label']==b['target_class'] for r,b in labeled])) if labeled else None,
            positive_prediction_fraction=float(np.mean([b['target_class']==1 for r,b in results])),
            mean_original_class_probability=float(np.mean([b['original_probability'] for r,b in results])),
            accuracy_note='GLUE test labels unavailable' if not labeled else 'same fixed SST2 classifier on this domain'))
    # Labeled SST2 validation offers background accuracy; it is NOT test accuracy.
    from sfc_alti.model_loader import encode
    correct=0
    for row in experiment.parts['sst2']['validation']:
        batch=encode(experiment.tokenizer,row['text'],experiment.cfg,experiment.cfg['device'],training=True)
        with torch.no_grad():correct+=int(experiment.model(**batch).logits.argmax(-1))==row['label']
    rows.append(dict(domain='sst2',split='historical labeled SAE validation, background only',N=128,labeled_N=128,
                     accuracy=correct/128,accuracy_note='distinct from unlabeled official1000 test benchmark'))
    csv_write(OUT/'classifier_domain_context.csv',rows)
    write_json(OUT/'classifier_domain_context.json',rows)


def transfer_context(experiment,source,domain):
    """Freeze shared feature IDs/weights; destination reference is TRAIN-side only."""
    import shutil
    folder=OUT/'sfc'/('shared_A_to_'+domain);folder.mkdir(parents=True,exist_ok=True)
    for name in ('causal_selection.json','feature_effects.csv'):
        target=folder/name
        if target.exists() and sha256(target)!=sha256(source.scope/name):raise ValueError('Shared source changed')
        if not target.exists():shutil.copyfile(source.scope/name,target)
    ctx=AnalysisContext(experiment,folder,experiment.parts[domain])
    for name in ('frozen_causal_weights.json','method_frozen.json'):
        target=ctx.out/name
        if target.exists() and sha256(target)!=sha256(source.out/name):raise ValueError('Shared transfer weights changed')
        if not target.exists():shutil.copyfile(source.out/name,target)
    write_json(ctx.out/'transfer_protocol.json',dict(experiment='A: shared SAE + shared SFC IDs and class-conditional weights',
        source=str(source.scope),destination=domain,weights_sha256=sha256(source.out/'frozen_causal_weights.json'),
        reference='destination fixed training-side reference128; only intervention baseline, no feature/weight refitting',
        destination_faithfulness_is_diagnostic=True,
        frozen_source_gate_controls_formal=True,destination_no_retuning=True))
    wf=existing_workflow();wf.RUN=folder
    try:wf.stage_a(ctx)
    except wf.GateFailure as exc:
        write_json(ctx.out/'destination_transfer_gate_failed.json',dict(message=str(exc),
            interpretation='Measured transfer degradation; source method is frozen. Destination metrics remain reportable without retuning.'))
    wf.figures(ctx)
    return ctx


def experiments(experiment):
    experiment.load_completions();store=BaselineStore(experiment)
    cases=[];errors=[]
    jobs=[('sst2',experiment.parts['sst2'])]
    # One historical causal-validation text overlaps a final test text. A fair
    # corpus-only comparison therefore ALSO recomputes historical-SAEs' selection
    # and weights on the exact same clean128 rows; no SAE is retrained.
    historical_view=copy.copy(experiment);historical_view.family='historical_clean'
    historical_view.completions={l:read_json(OLD/'checkpoints'/f'layer_{l:02d}_{experiment.cfg["sae_hook"]}'/'complete.json') for l in range(12)}
    jobs.append(('historical_clean_sst2',experiment.parts['sst2']))
    shared={role:balanced_rows(experiment.parts,role,256 if role=='concept_development' else 128)
            for role in ('discovery','causal_validation','reference','concept_development')}
    shared.update(test=[],train=[],validation=[])
    jobs.append(('shared_A_source',shared))
    shared_context=None
    for name,parts in jobs:
        update_status(stage='sfc_concept_ig',analysis_scope=name)
        scope=OUT/'sfc'/name
        try:
            owner=historical_view if name=='historical_clean_sst2' else experiment
            context=preflight(owner,scope,parts)
            if name in ('sst2','historical_clean_sst2'):
                selected_methods=('sfc_concept_ig',) if name=='historical_clean_sst2' else METHODS
                cases.append(evaluate_formal(context,'sst2',experiment.parts['sst2']['test'],store,context.out/'preflight_gate.json',selected_methods))
                del context;gc.collect();torch.cuda.empty_cache()
            else:shared_context=context
        except Exception as exc:
            evidence=dict(scope=name,type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
            write_json(scope/'failure.json',evidence);errors.append(evidence);say('ANALYSIS_STOP '+name+' '+str(exc))
    del historical_view;gc.collect();torch.cuda.empty_cache()
    if shared_context is not None:
        for domain in DOMAINS:
            update_status(stage='shared_transfer_A',analysis_scope=domain)
            try:
                ctx=transfer_context(experiment,shared_context,domain)
                cases.append(evaluate_formal(ctx,domain,experiment.parts[domain]['test'],store,shared_context.out/'preflight_gate.json'))
                del ctx;gc.collect();torch.cuda.empty_cache()
            except Exception as exc:
                evidence=dict(scope='shared_A_to_'+domain,type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
                write_json(OUT/'sfc'/('shared_A_to_'+domain)/'failure.json',evidence);errors.append(evidence)
        del shared_context;gc.collect();torch.cuda.empty_cache()
    for domain in ('imdb','yelp'):
        update_status(stage='domain_specific_B',analysis_scope=domain)
        scope=OUT/'sfc'/('domain_B_'+domain)
        try:
            ctx=preflight(experiment,scope,experiment.parts[domain])
            cases.append(evaluate_formal(ctx,domain,experiment.parts[domain]['test'],store,ctx.out/'preflight_gate.json'))
            del ctx;gc.collect();torch.cuda.empty_cache()
        except Exception as exc:
            evidence=dict(scope='domain_B_'+domain,type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
            write_json(scope/'failure.json',evidence);errors.append(evidence)
    classifier_context(experiment,store)
    # SST2 domain-specific feature discovery is the main experiment, reused as B/SST2.
    summary=dict(complete=not errors,analyses=[dict(scope=c['scope'],domain=c['domain'],N=c['N']) for c in cases],
                 errors=errors,shared_vs_specific='A freezes mixed-domain IDs/weights; B fits training-side domain IDs/weights; same12 SAEs',
                 historical_cross_domain_ig='not run; historical SAE reconstruction transfer IS measured in all12 layers',
                 optional_controls='no existing compatible output-IG/permuted-weight helper; primary experiment prioritized')
    write_json(OUT/'analysis_summary.json',summary)
    return summary


def report_and_figures():
    """Report measured artifacts only; every unexecuted result remains pending."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    figures=OUT/'figures';figures.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),dpi=170,bbox_inches='tight')
        fig.savefig(figures/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    summaries=[]
    for p in sorted((OUT/'sfc').glob('*/analysis/formal_summary_*.json')):summaries.append(read_json(p))
    comparisons=[r for s in summaries for r in s['methods']]
    csv_write(OUT/'all_comp_suff_comparisons.csv',comparisons)
    # Paired A-vs-B contrasts distinguish feature transfer from SAE representation transfer.
    cross_scope=[];scope_rank=[]
    from scipy.stats import spearmanr
    from sfc_alti.concept_integrated_gradients import official_order
    for domain,specific in [('sst2','sst2'),('imdb','domain_B_imdb'),('yelp','domain_B_yelp')]:
        a=OUT/'sfc'/('shared_A_to_'+domain)/'analysis';b=OUT/'sfc'/specific/'analysis'
        pa=a/f'per_sample_metrics_{domain}.csv';pb=b/f'per_sample_metrics_{domain}.csv'
        if not pa.exists() or not pb.exists():continue
        aa=pd.read_csv(pa);bb=pd.read_csv(pb)
        merged=aa.merge(bb,on=['sample_id','method'],suffixes=('_shared','_specific'),validate='one_to_one')
        for method in METHODS:
            own=merged[merged.method==method]
            if len(own)!=len(aa[aa.method==method]) or len(own)!=len(bb[bb.method==method]):
                raise ValueError('A/B destination sample IDs do not match')
            for metric in ('comp','suff'):
                cross_scope.append(dict(domain=domain,method=method,metric=metric,
                    comparison='domain-specific B minus shared A',**bootstrap_ci(own[metric+'_specific']-own[metric+'_shared'],42,1000)))
        for case in sorted((a/'formal'/domain).glob('sample_*')):
            other=b/'formal'/domain/case.name
            if not (other/'sfc_concept_ig.json').exists():continue
            av=read_json(case/'sfc_concept_ig.json')['result']['scores'];bv=read_json(other/'sfc_concept_ig.json')['result']['scores']
            if len(av)!=len(bv):raise ValueError('A/B token lengths differ')
            constant=len(av)<4 or np.ptp(av[1:-1])==0 or np.ptp(bv[1:-1])==0
            record=dict(domain=domain,sample=case.name,spearman=None if constant else float(spearmanr(av[1:-1],bv[1:-1]).statistic))
            ar=official_order(av);br=official_order(bv)
            for k in (5,10):
                n=min(k,len(ar));record[f'top{k}_overlap']=len(set(ar[:n])&set(br[:n]))/max(n,1)
            scope_rank.append(record)
    csv_write(OUT/'shared_A_vs_specific_B_paired.csv',cross_scope)
    csv_write(OUT/'shared_A_vs_specific_B_token_ranking.csv',scope_rank)
    corrected=OUT/'sfc/historical_clean_sst2/analysis';mixed=OUT/'sfc/sst2/analysis'
    fair=[];fair_ranks=[]
    if (corrected/'per_sample_metrics_sst2.csv').exists() and (mixed/'per_sample_metrics_sst2.csv').exists():
        a=pd.read_csv(corrected/'per_sample_metrics_sst2.csv');b=pd.read_csv(mixed/'per_sample_metrics_sst2.csv')
        a=a[a.method=='sfc_concept_ig'];b=b[b.method=='sfc_concept_ig']
        joined=a.merge(b,on='sample_id',suffixes=('_historical','_mixed'),validate='one_to_one')
        if len(joined)!=len(a) or len(joined)!=len(b):raise ValueError('Corrected historical/mixed sample IDs differ')
        for metric in ('comp','suff'):
            fair.append(dict(metric=metric,comparison='mixed minus historical SAE; SAME clean discovery/causal validation',
                **bootstrap_ci(joined[metric+'_mixed']-joined[metric+'_historical'],42,1000)))
        for case in sorted((mixed/'formal/sst2').glob('sample_*')):
            other=corrected/'formal/sst2'/case.name
            if not (other/'sfc_concept_ig.json').exists():continue
            av=read_json(case/'sfc_concept_ig.json')['result']['scores'];bv=read_json(other/'sfc_concept_ig.json')['result']['scores']
            constant=len(av)<4 or np.ptp(av[1:-1])==0 or np.ptp(bv[1:-1])==0
            ar=official_order(av);br=official_order(bv)
            record=dict(sample=case.name,spearman=None if constant else float(spearmanr(av[1:-1],bv[1:-1]).statistic))
            for k in (5,10):record[f'top{k}_overlap']=len(set(ar[:k])&set(br[:k]))/max(min(k,len(ar)),1)
            fair_ranks.append(record)
    csv_write(OUT/'fair_historical_vs_mixed_paired.csv',fair)
    csv_write(OUT/'fair_historical_vs_mixed_token_ranking.csv',fair_ranks)
    scopes={p.parent.parent.name:read_json(p)['feature_ids'] for p in (OUT/'sfc').glob('*/analysis/frozen_causal_weights.json')
            if read_json(p.parent/'identity.json')['config']['sae_family']=='mixed'}
    stability=[]
    import itertools
    for (name,ids),(other,other_ids) in itertools.combinations(scopes.items(),2):
        # All entries refer to the SAME new SAE. Old/new dictionary IDs are never equated.
        first=set(ids);second=set(other_ids)
        stability.append(dict(scope=name,reference=other,overlap=len(first&second),jaccard=len(first&second)/max(len(first|second),1)))
    csv_write(OUT/'same_dictionary_feature_set_stability.csv',stability)
    effect_sources=[]
    for family,path in [('historical_legacy',HIST/'cls_feature_effects_and_weights.csv'),
                        ('historical_clean',OUT/'sfc/historical_clean_sst2/analysis/cls_feature_effects_and_weights.csv'),
                        ('mixed',OUT/'sfc/sst2/analysis/cls_feature_effects_and_weights.csv')]:
        if path.exists():
            frame=pd.read_csv(path);frame['sae_family']=family;effect_sources.extend(frame.to_dict('records'))
    csv_write(OUT/'selected_feature_effects_historical_vs_mixed.csv',effect_sources)
    if (OUT/'sae_quality_comparison.csv').exists():
        frame=pd.read_csv(OUT/'sae_quality_comparison.csv')
        fig,axes=plt.subplots(3,3,figsize=(14,10))
        for row,metric in enumerate(('mse','explained_variance','prediction_agreement')):
            for col,domain in enumerate(DOMAINS):
                ax=axes[row,col]
                for family,color,marker in [('historical','#526A8A','o'),('mixed','#C86C2E','s')]:
                    v=frame[(frame.family==family)&(frame.domain==domain)].sort_values('layer')
                    ax.plot(v.layer,v[metric],color=color,marker=marker,label=family)
                ax.set(title=domain+' | '+metric,xlabel='SAE layer',ylabel=metric);ax.grid(alpha=.2)
        axes[0,0].legend();fig.suptitle('Same frozen BERT | independent validation128 per domain | all12 layers')
        fig.tight_layout();save(fig,'sae_quality_all12_three_domains')
    faith=[]
    for p in sorted((OUT/'sfc').glob('*/analysis/layer11_validation.csv')):
        f=pd.read_csv(p);f['scope']=p.parents[1].name;faith.extend(f.to_dict('records'))
    csv_write(OUT/'all_faithfulness_completeness.csv',faith)
    if faith:
        f=pd.DataFrame(faith);f=f[(f.method=='selected')&(f.error_mode=='default')]
        fig,axes=plt.subplots(1,2,figsize=(15,5));scopes=list(f.scope.unique())
        for ax,metric in zip(axes,('faithfulness','completeness')):
            for index,(group,color,marker) in enumerate([('overall','#526A8A','o'),('negative','#C86C2E','s'),('positive','#4B8A75','^')]):
                v=f[f.group==group].set_index('scope').reindex(scopes)
                ax.plot(np.arange(len(scopes)),v[metric],marker=marker,color=color,label=group)
            ax.set_xticks(range(len(scopes)),scopes,rotation=35,ha='right');ax.set_ylabel(metric);ax.grid(alpha=.2)
        axes[0].legend();fig.tight_layout();save(fig,'cross_domain_faithfulness_completeness')
    if comparisons:
        f=pd.DataFrame(comparisons);selected=f[f.method=='sfc_concept_ig']
        fig,axes=plt.subplots(1,2,figsize=(14,6))
        for ax,metric in zip(axes,('comp','suff')):
            values=selected[metric].to_numpy();lo=selected[metric+'_ci_low'].to_numpy();hi=selected[metric+'_ci_high'].to_numpy()
            ax.errorbar(values,range(len(selected)),xerr=[values-lo,hi-values],fmt='o',capsize=3,color='#C86C2E')
            ax.set_yticks(range(len(selected)),[r.scope+' / '+r.domain for r in selected.itertuples()]);ax.set_xlabel(metric+' | sample bootstrap95%CI');ax.grid(axis='x',alpha=.2)
        fig.tight_layout();save(fig,'mixed_concept_ig_cross_domain')
        for summary in summaries:
            fig,axes=plt.subplots(1,2,figsize=(13,5))
            for method,curves in summary['mean_curves'].items():
                if method not in METHODS and method not in ('original_alti','historical__sfc_concept_ig','D2'):continue
                for ax,metric in zip(axes,('comp','suff')):
                    ax.plot([0,.01,.05,.1,.2,.5],np.asarray(curves['comp'][0])-np.asarray(curves[metric]),marker='.',label=method)
            for ax,metric in zip(axes,('comp','suff')):ax.set(xlabel='Content WordPiece fraction',ylabel='Original-class probability drop',title=metric);ax.grid(alpha=.2)
            axes[1].legend(fontsize=7,bbox_to_anchor=(1.02,1));fig.suptitle(summary['scope']+' / '+summary['domain']+f" | same N={summary['N']}")
            fig.tight_layout();save(fig,'official_curves_'+summary['scope']+'_'+summary['domain'])
        costs=[dict(scope=s['scope'],domain=s['domain'],**r) for s in summaries for r in s['costs']]
        csv_write(OUT/'attribution_cost_summary.csv',costs)
        if costs:
            fig,axes=plt.subplots(1,2,figsize=(15,max(5,len(costs)*.3)))
            labels=[r['scope']+'/'+r['domain']+'/'+r['method'].replace('sfc_concept_ig','SFC-IG').replace('matched_feature_concept_ig','Matched-IG') for r in costs]
            for ax,field,scale,title in [(axes[0],'mean_attribution_seconds',1.,'Mean attribution seconds per text'),
                                         (axes[1],'peak_gpu_memory_bytes',1024**3,'Peak allocated GPU GiB')]:
                ax.barh(range(len(costs)),[r[field]/scale for r in costs],color='#526A8A')
                ax.set_yticks(range(len(costs)),labels,fontsize=8);ax.set_xlabel(title);ax.grid(axis='x',alpha=.2)
            fig.tight_layout();save(fig,'attribution_runtime_gpu_memory')
    train=[]
    for p in sorted((OUT/'checkpoints').glob('layer_*/training_log.json')):
        logs=read_json(p)
        if logs:
            train.append(dict(layer=int(p.parent.name.split('_')[1]),completed_steps=logs[-1]['step']+1,
                              elapsed_seconds=logs[-1]['elapsed_seconds'],last_validation_mse=logs[-1]['validation_mse']))
    csv_write(OUT/'training_cost.csv',train)
    if train:
        fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].bar([r['layer'] for r in train],[r['elapsed_seconds']/3600 for r in train],color='#526A8A')
        axes[0].set(xlabel='SAE layer',ylabel='Actual elapsed training hours')
        for p in sorted((OUT/'checkpoints').glob('layer_*/training_log.json')):
            logs=read_json(p)
            if logs:axes[1].plot([r['step'] for r in logs],[r['validation_mse'] for r in logs],label=p.parent.name.split('_')[1])
        axes[1].set(xlabel='Optimizer step',ylabel='Original SST2-validation MSE');axes[1].legend(ncol=3,fontsize=7)
        fig.tight_layout();save(fig,'actual_training_cost_and_validation')
    status=read_status();quality=read_json(OUT/'sae_quality_summary.json') if (OUT/'sae_quality_summary.json').exists() else None
    analysis=read_json(OUT/'analysis_summary.json') if (OUT/'analysis_summary.json').exists() else None
    main=next((s for s in summaries if s['scope']=='sst2' and s['domain']=='sst2'),None)
    oldchanged=[]
    if (OUT/'protected_historical_files.json').exists() and status.get('state') not in ('running','starting'):
        oldchanged=[p for p,h in read_json(OUT/'protected_historical_files.json').items() if not Path(p).exists() or sha256(p)!=h]
        write_json(OUT/'historical_integrity_check.json',dict(passed=not oldchanged,changed=oldchanged))
    table='\n'.join(f"| {r['scope']} | {r['domain']} | {r['method']} | {r['comp']:.6f} | {r['suff']:.6f} | {r['N']} |" for r in comparisons)
    delta='Pending SST2 final evaluation.'
    if main:
        row=next(r for r in main['methods'] if r['method']=='sfc_concept_ig')
        parts=[]
        for metric in ('comp','suff'):
            k=f'delta_{metric}_vs_historical__sfc_concept_ig'
            parts.append(f"Δ{metric}={row[k]:+.6f}, paired95%CI [{row[k+'_ci_low']:+.6f}, {row[k+'_ci_high']:+.6f}]")
        delta='; '.join(parts)+'. Joint improvement requires positive Comp CI and negative Suff CI.'
    if fair:
        delta='SAME clean SFC discovery/causal data: '+ '; '.join(f"Δ{r['metric']}={r['mean']:+.6f}, paired95%CI [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}]" for r in fair)+'. Historical cached numbers are separate legacy references.'
    answers=[
        f"Training: {sum(r.get('state')=='complete' for r in status['sae_layers'])}/12 completed. All mixed layer/domain quality gates: "+(str(quality['all_mixed_passed']) if quality else 'PENDING')+'.',
        'Exactly one new checkpoint per original hook layer; every domain loads the identical12 checkpoint hashes. No domain-specific BERT or additional SAE training.',
        'Historical vs mixed reconstruction: '+('actual72 layer/family/domain rows in sae_quality_comparison.csv, frequency arrays and no-op evidence in quality/.' if quality else 'PENDING all12 training and evaluation.')+' Historical corpus includes WikiText2; it is not purely SST2-only.',
        'New feature→output effects: per-scope feature_effects.csv, causal_selection.json and signed cls_feature_effects_and_weights.csv. No old IDs or weights transferred to the new SAE.',
        'Joint node validation: '+('all_faithfulness_completeness.csv records raw margins, original-class strata, both error modes, retention and collapse checks.' if faith else 'PENDING')+' Shared-transfer destination failures are retained, not tuned away.',
        'SST2 comparison: '+delta,
        'IMDB/Yelp final Comp/Suff: '+('; '.join(f"{s['scope']}/{s['domain']} N={s['N']}" for s in summaries if s['domain']!='sst2') or 'PENDING')+'. Exact values and paired CIs appear only after actual completion.',
        'Shared feature transfer A freezes mixed-training-side feature IDs and per-original-class signed weights. Destination references are fixed training-side means; destination labels/test activations never refit the method. Compare A destination metrics, including failures.',
        'Domain-specific B uses training-side per-domain discovery/validation with the same SAE. A vs B comparisons are paired on destination sample IDs; observed differences do not justify a universal necessity claim.',
        'Costs: actual per-layer training_log.json and training_cost.csv; per-method attribution time/GPU memory and IG deltas in analysis/cost_and_ig_delta_*.csv. No separately trained three-domain run was executed. A three-times-training cost is only a hypothetical equal-budget scenario, not a measurement.'
    ]
    text=f"""# MIXED_SAE_SFC_CONCEPT_IG_REPORT

Status: **{status.get('state','pending')}**, stage **{status.get('stage','pending')}**. This report never fills pending results with historical values.

## Fixed design and actual provenance

- Project `{ROOT}`; fixed experiment `{NAME}`; Notebook `{NOTEBOOK}`.
- Same `textattack/bert-base-uncased-SST-2`, recorded revision and weight/tokenizer fingerprint from original manifest, all domains. BERT is frozen.
- Same12 ReLU/L1 SAEs, attention.output.LayerNorm, expansion64/dictionary49152, original optimizer/LR/regularization/warmups/resampling/FP32/100000 steps/batch1024. No AMP or hidden normalization.
- Only training corpus changes to SST2+IMDB+Yelp Polarity+WikiText2 TRAIN (the fourth source was explicitly requested). Historical "SST2-only" actually used SST2 train10000 + WikiText2 train4730; all claims use this true baseline.
- Equal source contribution is measured in optimizer positions: exactly256 positions from EACH of four sources per batch1024; total102400000 per layer is preserved,25600000 per source. Bias initialization1024 positions is recorded separately. Padding excluded, CLS/SEP included. Total buffer32768 is split among four indexed half-refresh queues. Sentiment evaluation remains SST2/IMDB/Yelp; WikiText2 has no sentiment labels and supplies training text only.
- Public source commits, local SHA256, deduplication, text/token counts and all disjoint roles: dataset_sources.json, data_protocol.json, data_partitions.json. Original SST2 SAE-validation128 still selects best-MSE checkpoint at the original cadence. New global test-text exclusion removes one old training-pool text and one old causal-validation text, refilling the causal role to128 under the original hash split rule. The historical checkpoint's training exposure cannot be undone; its clean-data SFC/weight/IG baseline is recomputed separately without retraining. Original cached results remain legacy references, and no perfectly isolated causal claim about corpus alone is made from them.
- Bounded12GiB FP32 activation shards in tmpfs reuse a single native BERT forward across layers when resident; misses stream normally. One actual batch per domain checks exact equality on layers0/11. Full-state resume includes each queue, RNG, optimizer, scheduler, trainer state and bias/optimizer quota counters.
- New SFC dictionaries require NEW discovery/validation and NEW weights. Existing candidate256/Top32 rules and real ablate_nodes are reused. Final-layer nonCLS single-node effects are zero for standard CLS classification; redundant replicas are omitted, and architecture isolation is checked.
- Same historical Concept IG profile: word-embedding MASK baseline, fixed special words/position/type handling, signed scores, class route and L1-normalized signed causal secant weights frozen along the path. Same adaptive quadrature/node budget/tolerances; all32 linearity checks repeat for the new dictionary.
- Actual existing official ALTI evaluator is reused. Internal adapter uses its bert_sst2 I/O name with injected destination texts and the SAME classifier; real domain/sample identity is saved outside this file name. Ranking, ceil, deletion/retention, envelopes and five drops/6 are untouched.
- SST2 fixed first1000 is the previously inspected benchmark, not a new blind test. All domains take their first1000 official test rows, skip >200 tokens without refill, and align every method within domain. GLUE test labels are unavailable; no test accuracy is invented. Classifier-domain accuracy/confidence is reported separately from SAE distortion.
- Main SST2 and domain-specific B require the established source feature/IG gates. A destination degradation is a transfer OUTCOME: its frozen-source method is evaluated without destination retuning, and failed destination F gates are disclosed. A and B never share fitted domain-specific IDs/weights.

## Ten required answers

{chr(10).join(str(i)+'. '+a for i,a in enumerate(answers,1))}

## Actual same-sample Comp/Suff

| Scope | Dataset | Method | Comp ↑ | Suff ↓ | N |
|---|---|---|---:|---:|---:|
{table or '| pending | pending | mixed methods | pending | pending | 0 |'}

Paired bootstrap1000 repetitions/seed42; comparison CSVs contain full CIs and changes vs Original ALTI, historical Concept IG and D2 where those SAME-model/SAME-sample results exist. Historical D2 is not misused as an IMDB/Yelp baseline.
Shared A vs domain-specific B paired metric/ranking contrasts: shared_A_vs_specific_B_*.csv. Same-dictionary feature overlap: same_dictionary_feature_set_stability.csv. Old/new finite-ablation effects are compared by separate SAE-family tables, never by treating old/new Feature IDs as corresponding coordinates.
Fair corrected historical-vs-mixed paired differences and token ranking: fair_historical_vs_mixed_*.csv. Scope historical_clean_sst2 reuses the old12 checkpoint files but repeats ONLY feature/weight/IG evaluation with clean matched SFC data. No additional SAE is trained.

## Files, execution and limitations

New modules: `sfc_alti/mixed_sae_data.py`, `sfc_alti/mixed_sae_buffer.py`, `scripts/mixed_sae_workflow.py`; training/attribution logic remains outside Notebook. Existing StandardTrainer, IndexedActivationBuffer state helpers, exact-resume trainer, evaluate_sae, SFC discovery/ablation, Figure3 bridge, signed weight estimator, ConceptIG, official ALTI evaluator and bootstrap are reused.

```bash
cd {ROOT}
/root/autodl-tmp/envs/feature-circuits/bin/python -u scripts/mixed_sae_workflow.py --start --stage all
/root/autodl-tmp/envs/feature-circuits/bin/python scripts/mixed_sae_workflow.py --status
/root/miniconda3/bin/python scripts/execute_mixed_sae_notebook.py --report-only
```

Main log: workflow.log. Per-layer checkpoints/logs: checkpoints/. SFC IDs/effects/raw margins/IG/matrices/ranks: sfc/. Paper plots PNG/PDF: figures/ and per-scope analysis/figures/. Finished layers and sample caches resume rather than restart; incompatible identities are rejected.

SAE dictionaries and individual finite-ablation effects, differentiable token→concept IG, and input deletion scores are separate claims. No full12-layer edge circuit or jointly validated complete token→concept→output causal path is claimed. Optional historical-SAE cross-domain token attribution is not run; historical reconstruction transfer is measured, so cross-domain attribution superiority over that old SAE remains unestablished without that additional baseline.

Analysis stage failures: `{json.dumps(analysis.get('errors',[]) if analysis else [],ensure_ascii=False)}`.
Historical protected-file changes: `{oldchanged}` (final check runs after active computation).
"""
    (OUT/'MIXED_SAE_SFC_CONCEPT_IG_REPORT.md').write_text(text,encoding='utf-8')


def worker(stage):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'worker.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Mixed experiment already active; attach instead')
        torch.set_num_threads(2);began=time.time()
        update_status(state='running',pid=os.getpid(),stage='prepare',started_unix=began)
        try:
            experiment=Experiment();experiment.protect_old()
            if stage in ('train','all'):experiment.train_all()
            if stage in ('quality','all'):update_status(stage='quality');experiment.quality()
            if stage in ('analyze','all'):
                update_status(stage='sfc_concept_ig');summary=experiments(experiment)
                state='complete' if summary['complete'] else 'completed_with_failed_gates'
            else:state='stage_complete'
            update_status(state=state,stage=stage,finished_unix=time.time(),elapsed_seconds=time.time()-began)
        except BaseException as exc:
            update_status(state='failed',stage=read_status().get('stage'),error_type=type(exc).__name__,
                          error=str(exc),traceback=traceback.format_exc(),finished_unix=time.time())
            traceback.print_exc();raise
        finally:
            report_and_figures()
            renderer=ROOT/'scripts/execute_mixed_sae_notebook.py'
            if renderer.exists():
                with (OUT/'notebook_render.log').open('a') as stream:
                    subprocess.Popen(['/root/miniconda3/bin/python','-u',str(renderer),'--report-only'],
                        cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','train','quality','analyze','all','report'),default='all')
    parser.add_argument('--start',action='store_true');parser.add_argument('--worker',action='store_true')
    parser.add_argument('--status',action='store_true');args=parser.parse_args()
    if args.status:say(json.dumps(read_status(),indent=2));return
    if args.stage=='report':report_and_figures();return
    if args.start:say(json.dumps(ensure_job(args.stage),indent=2));return
    worker(args.stage)


if __name__=='__main__':main()
