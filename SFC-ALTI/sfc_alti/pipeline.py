import importlib.metadata as md
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import torch
from .config import load_config,setup_environment
from .io_utils import ROOT,canonical_hash,code_hash,model_hash,read_json,write_json,file_lock

from functools import wraps

def synchronized_stage(function):
    @wraps(function)
    def wrapped(self,*args,**kwargs):
        self.prepare()
        if self._lock_depth:
            return function(self,*args,**kwargs)
        with file_lock(self.run_dir/'run.lock'):
            self._lock_depth+=1
            try:
                self.manifest=read_json(self.run_dir/'manifest.json')
                return function(self,*args,**kwargs)
            finally:
                self._lock_depth-=1
    return wrapped

class Experiment:
    def __init__(self,config=None):
        setup_environment()
        from scripts.sae_resume import install
        install()
        self.config=load_config(config)
        torch.set_num_threads(2)
        self.model=None;self.tokenizer=None;self.metadata=None;self.partitions=None
        self.saes={};self.completions={};self.run_dir=None;self.manifest=None;self._lock_depth=0
    def environment(self):
        versions={}
        for name in ['torch','transformers','datasets','nnsight','dictionary-learning','captum','numpy','pandas','scipy']:
            try:versions[name]=md.version(name)
            except md.PackageNotFoundError:versions[name]=None
        return {'python':platform.python_version(),'executable':sys.executable,'packages':versions,
                'cuda_available':torch.cuda.is_available(),'gpu_count':torch.cuda.device_count(),
                'gpu_names':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                'fixture_mode':self.config['backend']=='fixture',
                'package_version_changes_since_start':self._package_changes()}
    def _package_changes(self):
        baseline=read_json(ROOT/'logs/protected_before.json')['packages']
        now={d.metadata['Name']:d.version for d in md.distributions() if d.metadata.get('Name')}
        return {k:[baseline.get(k),now.get(k)] for k in set(baseline)|set(now) if baseline.get(k)!=now.get(k)}
    def prepare(self):
        if self.model is not None:return self.manifest
        from .model_loader import load_model,eligible_rows,encode
        from .data_loader import load_data,add_general_corpus,data_fingerprint,validate_disjoint
        self.model,self.tokenizer,self.metadata=load_model(self.config)
        partitions,source=load_data(self.config)
        partitions,corpus=add_general_corpus(partitions,self.config)
        skipped={}
        for role in ['validation','discovery','causal_validation','test']:
            partitions[role],skipped[role]=eligible_rows(partitions[role],self.tokenizer,self.config)
        self.partitions=partitions
        counts=validate_disjoint(partitions)
        identity={k:v for k,v in self.config.items() if not k.startswith('run_') and k!='experiment_id'}
        signature=canonical_hash({'config':identity,'data':data_fingerprint(partitions),
                                  'model':self.metadata['model_fingerprint'],'code':code_hash()})
        from scripts.sae_resume import bind_fixed_run
        self.run_dir=bind_fixed_run(self,signature)
        self.run_dir.mkdir(parents=True,exist_ok=True)
        manifest_path=self.run_dir/'manifest.json'
        if manifest_path.exists():
            self.manifest=read_json(manifest_path)
            if self.manifest['signature']!=signature:raise ValueError('Existing experiment ID has incompatible inputs; choose a new ID')
        else:
            self.manifest={'signature':signature,'config':self.config,'model':self.metadata,
                'data_source':source,'training_corpus':corpus,'split_counts':counts,'skipped_for_length':skipped,
                'requested_test_samples':self.config['num_samples'],'research_results':self.config['backend']=='hf',
                'source_commits':{name:subprocess.check_output(['git','-C',self.config[key],'rev-parse','HEAD']).decode().strip()
                    for name,key in [('ALTI','alti_root'),('SFC','sfc_root')]},'environment':self.environment(),
                'code_hash':code_hash(),'stages':{}}
            write_json(manifest_path,self.manifest)
            write_json(self.run_dir/'data_partitions.json',self.partitions)
        # Validation accuracy is available before tuning; held-out test accuracy is produced only at evaluation.
        if 'original_validation_accuracy' not in self.manifest:
            correct=0;count=0;mapping={int(k):v for k,v in self.metadata['class_to_dataset_label'].items()}
            for row in self.partitions['validation']:
                if row['label'] not in (0,1):continue
                batch=encode(self.tokenizer,row['text'],self.config,next(self.model.parameters()).device)
                with torch.no_grad():pred=int(self.model(**batch).logits.argmax(-1).item())
                correct+=mapping[pred]==row['label'];count+=1
            self.manifest['original_validation_accuracy']={'accuracy':correct/count if count else None,'n':count}
            write_json(manifest_path,self.manifest)
        return self.manifest
    def _mark(self,stage,artifact):
        self.manifest['stages'][stage]={'status':'complete','artifact':str(Path(artifact).relative_to(ROOT))}
        write_json(self.run_dir/'manifest.json',self.manifest)
    @synchronized_stage
    def train(self,allow_training=None):
        self.prepare()
        from .train_sae import train_or_load
        from .feature_ablation import validate_noop
        from .model_loader import encode
        allow=self.config['run_training'] if allow_training is None else allow_training
        reports=[]
        for layer in self.config['sae_layers']:
            # Layer boundary only: optimizer/progress-hook cycles are no longer needed.
            import gc
            for completed_layer,completed_sae in self.saes.items():
                if completed_layer!=layer:completed_sae.to('cpu')
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            if layer not in self.saes:
                sae,completion,reused=train_or_load(self.model,self.tokenizer,self.metadata,layer,
                    self.partitions['train'],self.partitions['validation'],self.config,allow)
                self.saes[layer]=sae;self.completions[layer]=completion
            else:completion=self.completions[layer];reused=True
            self.saes[layer].to(next(self.model.parameters()).device)
            row=self.partitions['validation'][0]
            batch=encode(self.tokenizer,row['text'],self.config,next(self.model.parameters()).device)
            report={'layer':layer,'reused_checkpoint':reused,'quality':completion['quality'],
                    'best_checkpoint':completion['best_checkpoint'],'noop':validate_noop(self.model,batch,self.saes[layer],layer)}
            reports.append(report)
        # Restore the existing downstream attribution interface after training.
        import gc
        gc.collect()
        for completed_sae in self.saes.values():completed_sae.to(next(self.model.parameters()).device)
        path=self.run_dir/'sae_quality.json'
        if not path.exists():write_json(path,reports)
        self._mark('sae',path)
        return reports
    def quality(self):
        self.prepare()
        if not self.saes:self.train(False)
        reports=[{'layer':l,'quality':c['quality']} for l,c in self.completions.items()]
        if self.config['require_sae_quality'] and not all(r['quality']['quality_gate_passed'] for r in reports):
            raise RuntimeError('SAE quality gate failed. Improve SAE using validation data before feature selection; test results are not used to tune it.')
        return reports
    @synchronized_stage
    def discover(self,allow_selection=None):
        self.prepare()
        path=self.run_dir/'candidate_discovery.json'
        if path.exists():return read_json(path)
        allow=self.config['run_feature_selection'] if allow_selection is None else allow_selection
        if not allow:raise FileNotFoundError('Candidate discovery is missing; set run_feature_selection=true')
        if not self.saes:self.train(False)
        self.quality()
        from .causal_feature_selection import discover_features
        result=discover_features(self.model,self.tokenizer,self.saes,self.partitions['discovery'],self.config)
        write_json(path,result);self._mark('discovery',path)
        return result
    @synchronized_stage
    def select(self,allow_selection=None):
        self.prepare()
        path=self.run_dir/'causal_selection.json'
        if path.exists():return read_json(path)
        allow=self.config['run_feature_selection'] if allow_selection is None else allow_selection
        if not allow:raise FileNotFoundError('Causal validation is missing; set run_feature_selection=true')
        discovery=self.discover(allow)
        if not self.saes:self.train(False)
        from .causal_feature_selection import validate_candidates
        result=validate_candidates(self.model,self.tokenizer,self.saes,self.partitions['causal_validation'],discovery,self.config)
        write_json(path,result);self._mark('causal_selection',path)
        import pandas as pd
        pd.DataFrame(result['feature_effects']).to_csv(self.run_dir/'feature_effects.csv',index=False)
        return result
    @synchronized_stage
    def attribute(self,role='test'):
        self.prepare()
        if role not in ('validation','test'):raise ValueError('Only validation/test attribution is supported')
        from .compute_attributions import compute_sample
        guided=self.config['method']!='original_alti'
        if guided:
            if not self.saes:self.train(False)
            self.quality();discovery=self.discover();selection=self.select()
        else:discovery=None;selection=None
        rows=[]
        for index,row in enumerate(self.partitions[role]):
            path=self.run_dir/'attributions'/role/(canonical_hash(row['sample_id'])[:16]+'.json')
            if path.exists():result=read_json(path)
            else:
                result=compute_sample(self.model,self.tokenizer,row,self.saes,selection,discovery,self.config,self.metadata)
                write_json(path,result)
                print(f'Attribution {index+1}/{len(self.partitions[role])}: {row["sample_id"]}',flush=True)
            if result['sample_id']!=row['sample_id'] or result['model_fingerprint']!=self.metadata['model_fingerprint']:
                raise ValueError('Stale attribution artifact')
            rows.append(result)
        index=self.run_dir/f'attribution_index_{role}.json'
        if not index.exists():write_json(index,[r['sample_id'] for r in rows])
        self._mark('attribution_'+role,index)
        return rows
    @synchronized_stage
    def evaluate(self,role='test'):
        self.prepare()
        summary_path=self.run_dir/f'comp_suff_summary_{role}.json'
        if summary_path.exists():return read_json(summary_path)
        from .evaluate_comp_suff import evaluate_sample,summarize
        from .plotting import export_summary
        records=self.attribute(role);results=[]
        for record in records:
            path=self.run_dir/'evaluation'/role/(canonical_hash(record['sample_id'])[:16]+'.json')
            if path.exists():result=read_json(path)
            else:
                result=evaluate_sample(self.model,record,self.tokenizer,self.config,self.metadata['weights_sha256'])
                write_json(path,result)
            results.append(result)
        summary=summarize(results,self.config)
        mapping={int(k):v for k,v in self.metadata['class_to_dataset_label'].items()}
        labeled=[r for r in records if r['label'] in (0,1)]
        summary['original_classifier_accuracy']={'accuracy':sum(mapping[r['target_class']]==r['label'] for r in labeled)/len(labeled) if labeled else None,'n':len(labeled)}
        summary['ranking_diagnostics']={name:{'changed_samples':sum(r['methods'][name]['ranking_changed'] for r in records),
             'total_samples':len(records),'fallback_samples':sum('fallback' in r['methods'][name] for r in records)} for name in records[0]['methods']}
        if model_hash(self.model)!=self.metadata['weights_sha256']:raise AssertionError('Classifier weights changed')
        export_summary(summary,self.run_dir/('figures_'+role))
        write_json(summary_path,summary);self._mark('evaluation_'+role,summary_path)
        return summary
    @synchronized_stage
    def run(self):
        self.prepare()
        if self.config['run_training']:self.train(True)
        if self.config['run_feature_selection']:self.discover(True);self.select(True)
        result={'run_dir':str(self.run_dir),'fixture_only':self.config['backend']=='fixture'}
        if self.config['run_attribution']:result['attribution_samples']=len(self.attribute())
        if self.config['run_evaluation']:result['summary']=self.evaluate()
        result['stages']=self.manifest['stages']
        if not (self.run_dir/'run_completion.json').exists():write_json(self.run_dir/'run_completion.json',result)
        return result
    def notebook_stage(self,stage):
        try:
            if stage=='environment':return self.environment()
            if stage=='prepare':return self.prepare()
            if stage=='sae':return self.train()
            if stage=='quality':return self.quality()
            if stage=='discovery':return self.discover()
            if stage=='causal_validation':return self.select()
            if stage=='attribution':
                if not self.config['run_attribution']:return {'status':'disabled','stage':stage}
                rows=self.attribute()
                return {'samples':len(rows),'methods':list(rows[0]['methods']),'run_dir':str(self.run_dir)}
            if stage=='evaluation':
                if not self.config['run_evaluation']:return {'status':'disabled','stage':stage}
                return self.evaluate()
            if stage=='results':
                self.prepare();path=self.run_dir/'comp_suff_summary_test.json'
                if not path.exists():return {'status':'pending','reason':'No evaluation artifact; enable run_evaluation after attribution'}
                from .plotting import result_table
                return result_table(read_json(path))
            raise ValueError(stage)
        except FileNotFoundError as error:
            return {'status':'pending','stage':stage,'reason':str(error),'training_started_automatically':False}
