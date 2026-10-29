#!/usr/bin/env python3
"""Real BERT-SST2 runner. Never falls back to fixture/CPU, and never trains without opt-in."""
import argparse
import datetime
import gc
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--stage',choices=['prepare','validate','test','report'],required=True)
    parser.add_argument('--allow-training',action='store_true')
    parser.add_argument('--confirm-final',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--min-validation-accuracy',type=float,default=.75)
    parser.add_argument('--resume',choices=['auto','required','off'],default='auto')
    args=parser.parse_args()
    import os
    os.environ['SFC_ALTI_RESUME']=args.resume
    import yaml
    from sfc_alti.config import load_config,setup_environment
    setup_environment()
    from sfc_alti.io_utils import canonical_hash,read_json,write_json,file_lock
    source=yaml.safe_load(args.config.read_text())
    config=load_config(source)
    if config['model']!='bert' or config['dataset']!='sst2' or config['backend']!='hf':
        raise ValueError('This runner requires real BERT-SST2 with backend=hf')
    if config['mode'] not in ('pilot','full') or not str(config['device']).startswith('cuda'):
        raise ValueError('Use pilot/full and an explicit CUDA device')
    if not config['require_sae_quality']:
        raise ValueError('Formal execution requires the SAE quality gate')
    if config['method']!='all':raise ValueError('Formal comparison requires method=all')
    source_key=canonical_hash(config)
    state_dir=PROJECT/'logs/bert_sst2_runs'/source_key[:16]
    pinned_path=state_dir/'pinned_config.json'
    plan={'config':str(args.config.resolve()),'stage':args.stage,'mode':config['mode'],
          'checkpoint':config['checkpoint'],'sae_layers':config['sae_layers'],
          'sae_steps_per_layer':config['sae_steps'],'expansion':config['sae_expansion'],
          'requested_final_samples':config['num_samples'],'candidate_universe_per_layer':config['candidate_universe_size'],
          'training_requested':args.allow_training,'final_test_confirmed':args.confirm_final,
          'sae_quality_required':True,'gpu_required':True,'state_directory':str(state_dir)}
    if args.dry_run:
        print(json.dumps(plan,indent=2));return
    if args.stage=='test' and not args.confirm_final:
        parser.error('Final test is separate: pass --confirm-final only after validation and protocol selection are complete')
    import torch
    if args.stage!='report' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU is visible. Start the AutoDL instance with a GPU, then rerun. No training or model download was started.')
    if args.stage=='report':
        latest=state_dir/'latest_run.json'
        if not latest.exists():raise FileNotFoundError('No prepared real run is indexed for this configuration')
        info=read_json(latest);run=Path(info['run_dir'])
        role='test' if (run/'comp_suff_summary_test.json').exists() else 'validation'
        emit_report(run,role)
        return
    state_dir.mkdir(parents=True,exist_ok=True)
    with file_lock(state_dir/'runner.lock'):
        if pinned_path.exists():
            pinned=read_json(pinned_path)
            if pinned['source_config_hash']!=source_key:raise ValueError('Pinned configuration mismatch')
            effective=pinned['effective_config']
        else:
            from transformers import AutoConfig
            effective=dict(config)
            if not Path(config['checkpoint']).exists():
                hf_config=AutoConfig.from_pretrained(config['checkpoint'],revision=config['revision'],
                    cache_dir=str(PROJECT/'cache/huggingface/hub'))
                revision=getattr(hf_config,'_commit_hash',None)
                if not revision:raise RuntimeError('Could not resolve the real checkpoint revision; refusing an unpinned formal run')
                effective['revision']=revision
            write_json(pinned_path,{'source_config_hash':source_key,'effective_config':effective,
                                    'note':'Resolved before the first model load; reused for every stage.'})
        stamp='request_'+str(len(list(state_dir.glob('request_*_request.json')))+1).zfill(6)
        write_json(state_dir/(stamp+'_'+args.stage+'_request.json'),plan)
        from sfc_alti.pipeline import Experiment
        experiment=Experiment(effective)
        manifest=experiment.prepare();run=experiment.run_dir
        write_json(state_dir/'latest_run.json',{'run_dir':str(run),'pinned_config':str(pinned_path),
            'source_config':str(args.config.resolve()),'source_config_hash':source_key})
        print('RUN_DIR='+str(run),flush=True)
        print('PINNED_CONFIG='+str(pinned_path),flush=True)
        baseline=manifest['original_validation_accuracy']
        print('ORIGINAL_VALIDATION_ACCURACY='+json.dumps(baseline),flush=True)
        if baseline['accuracy'] is None or baseline['accuracy']<args.min_validation_accuracy:
            raise RuntimeError('Classifier accuracy is below the sanity threshold. Check checkpoint/labels before SAE training.')
        if args.stage=='prepare':
            from sfc_alti.alti_baseline import compute_alti
            from sfc_alti.model_loader import encode
            row=experiment.partitions['validation'][0]
            batch=encode(experiment.tokenizer,row['text'],effective,next(experiment.model.parameters()).device)
            first=compute_alti(experiment.model,batch,effective['alti_root'])
            second=compute_alti(experiment.model,batch,effective['alti_root'])
            torch.testing.assert_close(first.scores,second.scores,atol=1e-7,rtol=1e-5)
            result={'passed':True,'sample_id':row['sample_id'],'role':'validation',
                'token_count':len(first.scores),'decomposition_max_error':first.decomposition_max_error,
                'repeat_score_max_error':float((first.scores-second.scores).abs().max()),
                'real_checkpoint':experiment.metadata['checkpoint'],'revision':experiment.metadata['resolved_revision'],
                'device':experiment.metadata['device'],'fixture':False}
            preflight=run/'real_gpu_alti_preflight.json'
            if not preflight.exists():write_json(preflight,result)
            print(json.dumps(result,indent=2));return
        if not (run/'real_gpu_alti_preflight.json').exists():
            raise FileNotFoundError('Run the prepare stage first to check real GPU ALTI before training')
        if args.stage=='validate':
            experiment.train(args.allow_training)
            quality=experiment.quality()
            print('SAE_QUALITY_GATE=passed',flush=True)
            experiment.discover(True);experiment.select(True)
            experiment.attribute('validation');summary=experiment.evaluate('validation')
            emit_report(run,'validation')
            done={'passed':True,'stage':'validation','run_dir':str(run),'samples':summary['sample_count'],
                  'sae_quality_passed':True,'final_test_evaluated':False}
            write_json(state_dir/(stamp+'_validation_complete.json'),done)
            print(json.dumps(done,indent=2))
        else:
            if not (run/'comp_suff_summary_validation.json').exists():
                raise FileNotFoundError('Complete validation first, then freeze the protocol before final test')
            experiment.train(False);experiment.quality()
            experiment.discover(False);experiment.select(False)
            experiment.attribute('test');summary=experiment.evaluate('test')
            emit_report(run,'test')
            done={'passed':True,'stage':'test','run_dir':str(run),'samples':summary['sample_count'],
                  'training_started':False,'protocol_confirmed':True}
            write_json(state_dir/(stamp+'_test_complete.json'),done)
            print(json.dumps(done,indent=2))

def emit_report(run,role):
    import subprocess
    subprocess.run([sys.executable,str(PROJECT/'scripts/summarize_results.py'),
                    '--run-dir',str(run),'--role',role],check=True,cwd=str(PROJECT))

if __name__=='__main__':main()
