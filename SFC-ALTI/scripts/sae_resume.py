"""Compatible runtime extension: fixed experiment identity, exact resume, legacy SAE reuse.

The historical train_sae.py is intentionally left byte-identical: running legacy
workers compute its hash between layers. New processes install this adapter.
"""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import hashlib, inspect, json, os, re, shutil, time
from pathlib import Path
import torch
from sfc_alti import train_sae as legacy
from sfc_alti.io_utils import ROOT,canonical_hash,write_json,read_json,file_lock
from scripts.sae_state import (IndexedActivationBuffer, snapshot, restore, load_latest,
                              save_latest, atomic_torch, sha256)
from sfc_alti.sae_hooks import assert_frozen
from sfc_alti.evaluate_sae import evaluate_sae
LEGACY_LOCATION=legacy.checkpoint_location
load_sae=legacy.load_sae
BertActivationBuffer=IndexedActivationBuffer
_INSTALLED=False
def StandardTrainer(*args,**kwargs):
    return legacy.StandardTrainer(*args,**kwargs)

def resume_mode():
    mode=os.environ.get("SFC_ALTI_RESUME","auto")
    if mode not in ("auto","required","off"):raise ValueError("RESUME must be auto/required/off")
    return mode

def experiment_name(config):
    # General-English auxiliary corpus is recorded in identity, not mislabeled as an evaluation task.
    model="synthetic-bert" if config["backend"]=="fixture" else config["model"]
    name=model+"_"+config["dataset"]
    explicit=config.get("experiment_id")
    if explicit and explicit!=name:
        if not explicit.startswith(name+"_") or not re.fullmatch(r"[A-Za-z0-9_-]+",explicit):
            raise ValueError("Explicit identity must start with "+name+"_ and describe a non-conflicting experiment")
        name=explicit
    return name

def config_identity(config):
    return {k:v for k,v in config.items() if not k.startswith("run_") and k!="experiment_id"}

def checkpoint_location(metadata,layer,rows,config,valid_rows=None):
    return ROOT/"results" / ('bert' if experiment_name(config).startswith('bert_') else '.') / experiment_name(config)/"checkpoints"/f"layer_{layer:02d}_{config['sae_hook']}"

def training_identity(metadata,layer,rows,valid_rows,config):
    from dictionary_learning.trainers.standard import StandardTrainer as Trainer
    from dictionary_learning.trainers.trainer import ConstrainedAdam
    return {"model":metadata["model_fingerprint"],"weights":metadata["weights_sha256"],
        "config":config_identity(config),"layer":layer,
        "training_order":[(r["sample_id"],r["text_hash"]) for r in rows],
        "validation_order":[(r["sample_id"],r["text_hash"],r["label"]) for r in valid_rows],
        "legacy_sae_key":legacy.sae_key(metadata,layer,rows,config,valid_rows),
        "trainer_source":hashlib.sha256((inspect.getsource(Trainer)+inspect.getsource(ConstrainedAdam)).encode()).hexdigest()}

def ensure_identity(path,identity):
    path=Path(path)
    if path.exists():
        if read_json(path)!=json.loads(json.dumps(identity)):
            raise ValueError(f"Configuration/model/data identity conflict at {path}; no files overwritten")
    else:write_json(path,identity)

def reject_active_legacy():
    # Never start a competing run or migrate live output from an old notebook worker.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:args=proc.joinpath("cmdline").read_bytes().split(b"\0")
        except OSError:continue
        if str(ROOT/"scripts/notebook_worker.py").encode() in args:
            if b"--job" not in args:continue
            job=Path(os.fsdecode(args[args.index(b"--job")+1]))
            if job.exists():
                info=read_json(job)
                if not info.get("resume_runtime"):
                    raise RuntimeError(f"Legacy training PID {proc.name} is still running. Do not stop it: it has no full-state checkpoint. Retry after it finishes.")

def bind_fixed_run(experiment,signature):
    """Validate full inputs, then copy old result metadata; never rename/delete legacy directories."""
    from sfc_alti.data_loader import data_fingerprint
    reject_active_legacy()
    config=experiment.config
    directory=ROOT/"results" / ('bert' if experiment_name(config).startswith('bert_') else '.') / experiment_name(config)
    identity={"config":config_identity(config),"model":experiment.metadata["model_fingerprint"],
              "data":data_fingerprint(experiment.partitions)}
    directory.mkdir(parents=True,exist_ok=True)
    with file_lock(directory/"identity.lock"):
        ensure_identity(directory/"identity.json",identity)
        current=directory/"manifest.json"
        if not current.exists():
            candidates=[]
            # Only the legacy hierarchy for this dataset; no unrelated repository scan.
            for path in (ROOT/"results").glob(f"*/{config['dataset']}/*/manifest.json"):
                old=read_json(path)
                partitions=path.parent/"data_partitions.json"
                if (config_identity(old["config"])==identity["config"] and
                    old["model"]["model_fingerprint"]==identity["model"] and partitions.exists() and
                    data_fingerprint(read_json(partitions))==identity["data"]):
                    candidates.append(path)
            if len(candidates)>1:raise RuntimeError("Ambiguous legacy experiments: "+str(candidates))
            if candidates:
                old=candidates[0]
                shutil.copytree(old.parent,directory,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.lock","identity.json","checkpoints","logs"))
                manifest=read_json(current);manifest["legacy_signature"]=manifest["signature"]
                manifest["signature"]=signature;write_json(current,manifest)
                write_json(directory/"migration.json",{"source":str(old.parent),
                    "action":"copied result metadata/artifacts; original files retained",
                    "identity_verified":True,"legacy_code_hash":manifest.get("code_hash")})
        elif read_json(current)["signature"]!=signature:
            # Exact configuration/data/model already checked. Algorithm source changes are not silently accepted.
            raise ValueError("Fixed experiment code signature changed; inspect compatibility before reuse")
    return directory

def prepare_layer(location,metadata,layer,rows,valid_rows,config):
    identity=training_identity(metadata,layer,rows,valid_rows,config)
    ensure_identity(location/"identity.json",identity)
    old=LEGACY_LOCATION(metadata,layer,rows,config,valid_rows)
    marker=location/"complete.json"
    if not marker.exists() and (old/"complete.json").exists():
        completed=read_json(old/"complete.json")
        if completed["layer"]!=layer or completed["sae_key"]!=identity["legacy_sae_key"]:
            raise ValueError("Legacy layer identity conflict")
        if sha256(_bert_paths().result_path(ROOT/completed["best_checkpoint"]))!=completed["checkpoint_sha256"]:
            raise ValueError("Corrupt completed legacy SAE")
        if completed["model_fingerprint"]!=metadata["model_fingerprint"]:raise ValueError("Legacy model mismatch")
        write_json(marker,completed)
        write_json(location/"migration.json",{"source":str(old),"action":"reuse original completed SAE by verified reference",
            "weights_copied":False,"identity_verified":True})
    if not marker.exists() and not (location/"latest.pt").exists() and not (location/"previous.pt").exists():
        partials=list(old.glob("attempt-*/best.pt"))
        if partials:
            authorization=location/"legacy_restart_authorization.json"
            if not authorization.exists():
                raise RuntimeError("Legacy incomplete SAE has weights only, no optimizer/buffer/RNG state; refusing restart or fabricated resume: "+str(partials))
            approved=read_json(authorization)
            expected={str(p.relative_to(ROOT)):sha256(p) for p in partials}
            recorded={x["path"]:x["sha256"] for x in approved.get("old_checkpoints",[])}
            if (approved.get("action")!="restart_incomplete_legacy_layer_from_step_zero" or
                approved.get("user_requested_new_training") is not True or
                approved.get("identity_hash")!=canonical_hash(identity) or
                approved.get("legacy_source")!=str(old.resolve()) or expected!=recorded):
                raise ValueError("Legacy restart authorization does not match model/configuration/old checkpoint hashes")
            print(f"Legacy layer {layer}: explicit restart from step 0; old weights/logs retained, no exact-resume claim",flush=True)
    return identity

def prune_completed_training_state(location,metadata):
    """User-authorized retention: keep best weights and audit records; prune completed training-only states."""
    location=Path(location)
    if not location.resolve().is_relative_to((ROOT/"results").resolve()):
        raise ValueError("Cleanup is restricted to fixed experiment checkpoints")
    marker=location/"complete.json"
    if not marker.exists():return []
    completed=read_json(marker)
    if completed["model_fingerprint"]!=metadata["model_fingerprint"]:
        raise ValueError("Cleanup model identity mismatch")
    best=_bert_paths().result_path(ROOT/completed["best_checkpoint"])
    if not best.resolve().is_relative_to(ROOT.resolve()) or not best.is_file():
        raise ValueError("Completed best checkpoint is missing or outside project")
    if sha256(best)!=completed["checkpoint_sha256"]:
        raise ValueError("Best checkpoint corrupt; retaining all resume states")
    if not completed["quality"]["quality_gate_passed"]:
        return []  # Keep failed-quality training states available for diagnosis.
    removed=[]
    for name in ("latest.pt","latest.pt.sha256","previous.pt","previous.pt.sha256","pending.pt"):
        path=location/name
        if path.is_symlink():raise ValueError("Refusing checkpoint cleanup through symlink")
        if path.exists():
            if path.resolve().parent!=location.resolve():raise ValueError("Invalid cleanup target")
            path.unlink();removed.append(name)
    if removed:
        write_json(location/"training_state_cleanup.json",{
            "reason":"completed layer, validated best weights and passed quality gate",
            "removed":removed,"retained_best":completed["best_checkpoint"],
            "training_state_retained":False,"completed_layer_still_loadable":True})
        status=location/"resume_status.json"
        if status.exists():
            value=read_json(status);value.update(checkpoint=None,status="complete",training_state_pruned=True)
            write_json(status,value)
        print(f"SAE layer {completed['layer']}: completed training states removed; best weights/logs retained",flush=True)
    return removed


def install():
    global _INSTALLED
    if _INSTALLED:return
    legacy.train_or_load=train_or_load
    legacy.checkpoint_location=checkpoint_location
    from scripts.config_compat import install as install_numeric_config
    install_numeric_config()
    _INSTALLED=True

def train_or_load(model,tokenizer,metadata,layer,train_rows,valid_rows,config,allow_training):
    assert_frozen(model)
    reject_active_legacy()
    mode=resume_mode()
    if any(row['role']!='validation' for row in valid_rows):raise ValueError('SAE quality must use validation rows')
    location=checkpoint_location(metadata,layer,train_rows,config,valid_rows)
    location.mkdir(parents=True,exist_ok=True)
    with file_lock(location/'training.lock'):
        identity=prepare_layer(location,metadata,layer,train_rows,valid_rows,config)
        marker=location/'complete.json'
        if marker.exists():
            if mode=='off':raise FileExistsError('RESUME=off cannot overwrite completed SAE')
            completion=read_json(marker)
            sae=load_sae(completion,metadata,next(model.parameters()).device)
            prune_completed_training_state(location,metadata)
            return sae,completion,True
        if not allow_training:
            raise FileNotFoundError(f'No compatible SAE at {location}; set run_training=true or run train CLI. No training was started.')
        payload,resume_path=load_latest(location)
        if mode=='required' and payload is None:raise FileNotFoundError('RESUME=required: checkpoint missing')
        if mode=='off' and payload is not None:raise FileExistsError('RESUME=off: existing checkpoint protected')
        attempt=location
        trainer=StandardTrainer(steps=config['sae_steps'],activation_dim=model.config.hidden_size,
            dict_size=model.config.hidden_size*config['sae_expansion'],layer=layer,lm_name=metadata['checkpoint'],
            lr=config['sae_lr'],l1_penalty=config['sae_l1'],warmup_steps=config['warmup_steps'],
            sparsity_warmup_steps=config['sparsity_warmup_steps'],resample_steps=config['resample_steps'],
            seed=config['seed']+layer,device=str(next(model.parameters()).device),
            submodule_name=f'bert.encoder.layer.{layer}.attention.output.LayerNorm')
        buffer=BertActivationBuffer(model,tokenizer,train_rows,layer,config)
        logs=[];best=float('inf');best_metrics=None;resamples=[];best_weights=None;start_step=0;elapsed=0.
        if payload is not None:
            start_step,saved=restore(payload,trainer,buffer,identity)
            logs=saved['logs'];best=saved['best'];best_metrics=saved['best_metrics']
            resamples=saved['resamples'];best_weights=saved['best_weights'];elapsed=saved['elapsed']
            write_json(attempt/'training_log.json',logs)
            if best_weights is not None:
                atomic_torch(attempt/'best.pt',best_weights)
            del payload
        else:
            with torch.no_grad():
                init=next(buffer).to(trainer.device)
                trainer.ae.bias.copy_(init.mean(0))
        print(f"Experiment: {experiment_name(config)}\nCheckpoint found: {'YES' if resume_path else 'NO'}\nResume step: {start_step}\nTotal steps: {config['sae_steps']}\nRemaining steps: {config['sae_steps']-start_step}\nResume status: {'SUCCESS' if resume_path else 'NEW'}",flush=True)
        started=time.perf_counter()-elapsed
        for step in range(start_step,config['sae_steps']):
            batch=next(buffer).to(trainer.device)
            dead_before=int((trainer.steps_since_active>config['resample_steps']/2).sum()) if trainer.steps_since_active is not None and config['resample_steps'] and step%config['resample_steps']==0 else 0
            trainer.update(step,batch)
            if config['resample_steps'] and step%config['resample_steps']==0 and dead_before:
                resamples.append({'step':step,'eligible_dead_features_before_update':dead_before})
            if step%config['validation_interval']==0 or step==config['sae_steps']-1:
                trainer.ae.eval()
                quality=evaluate_sae(model,tokenizer,trainer.ae,layer,valid_rows,config,
                                     {int(k):v for k,v in metadata['class_to_dataset_label'].items()})
                with torch.no_grad():
                    reconstruction,f=trainer.ae(batch,output_features=True)
                    reconstruction_loss=(batch-reconstruction).square().sum(-1).mean().item()
                    sparsity=f.abs().sum(-1).mean().item()
                    decoder_norms=trainer.ae.decoder.weight.norm(dim=0)
                log={'step':step,'reconstruction_sum_dim_loss':reconstruction_loss,'l1_sum_features':sparsity,
                     'effective_l1':config['sae_l1']*trainer.sparsity_warmup_fn(step),
                     'validation_mse':quality['reconstruction']['mse'],'l0':quality['l0'],
                     'alive_features':quality['alive_features'],'decoder_norm_min':decoder_norms.min().item(),
                     'decoder_norm_max':decoder_norms.max().item(),'elapsed_seconds':time.perf_counter()-started}
                logs.append(log);print(f'SAE layer {layer} step {step}: mse={log["validation_mse"]:.6g}, L0={quality["l0"]:.2f}',flush=True)
                write_json(attempt/'training_log.json',logs)
                if quality['reconstruction']['mse']<best:
                    best=quality['reconstruction']['mse'];best_metrics=quality
                    best_weights={'state_dict':{k:v.detach().cpu().clone() for k,v in trainer.ae.state_dict().items()},
                        'activation_dim':trainer.ae.activation_dim,'dict_size':trainer.ae.dict_size}
                    atomic_torch(attempt/'best.pt',best_weights)
                trainer.ae.train()
                state=snapshot(trainer,buffer,step+1,identity,{'logs':logs,'best':best,'best_metrics':best_metrics,
                    'resamples':resamples,'best_weights':best_weights,'elapsed':time.perf_counter()-started})
                save_latest(location,state)
                del state
                write_json(location/'resume_status.json',{'completed_steps':step+1,'total_steps':config['sae_steps'],
                    'layer':layer,'checkpoint':'latest.pt','status':'complete' if step+1==config['sae_steps'] else 'training',
                    'saved_at_unix':time.time()})
        completion={'model_fingerprint':metadata['model_fingerprint'],'model_weights_sha256':metadata['weights_sha256'],
            'layer':layer,'sae_key':identity['legacy_sae_key'],'hook':'attention.output.LayerNorm','trainer':'dictionary_learning.trainers.standard.StandardTrainer',
            'optimizer':'dictionary_learning.trainers.trainer.ConstrainedAdam','trainer_config':trainer.config,
            'loss_normalization':'mean_tokens(sum_hidden((x-reconstruction)^2)) + lambda*mean_tokens(sum_features(abs(f)))',
            'activation_scaling':'none; raw post-LayerNorm activations','best_checkpoint':str((attempt/'best.pt').relative_to(ROOT)),
            'checkpoint_sha256':hashlib.sha256((attempt/'best.pt').read_bytes()).hexdigest(),
            'quality':best_metrics,'training_rows':len(train_rows),'training_roles':['train'],
            'buffer':{'capacity_tokens':buffer.capacity,'refreshes':buffer.refreshes,'contexts_seen':buffer.contexts_seen,
                      'padding_excluded':True,'cls_sep_included':True},'resampling_events':resamples,
            'elapsed_seconds':time.perf_counter()-started,'fixture':metadata['fixture']}
        write_json(attempt/'metadata.json',completion)
        write_json(marker,completion)
        sae=load_sae(completion,metadata,next(model.parameters()).device)
        prune_completed_training_state(location,metadata)
        return sae,completion,False
