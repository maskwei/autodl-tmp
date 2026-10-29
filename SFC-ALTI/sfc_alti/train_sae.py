import hashlib
import json
from pathlib import Path
import time
import uuid
import torch
from dictionary_learning.dictionary import AutoEncoder
from dictionary_learning.trainers.standard import StandardTrainer
from .io_utils import ROOT,canonical_hash,write_json,read_json,file_lock,code_hash
from .model_loader import encode
from .sae_hooks import capture,assert_frozen
from .evaluate_sae import evaluate_sae

class BertActivationBuffer:
    """Eager-BERT adapter for dictionary_learning's half-refresh activation-buffer design.

    Uses only explicitly supplied training rows. Padding is excluded; CLS/SEP are included.
    A private RNG samples unread tokens without replacement and refreshes below half capacity.
    """
    def __init__(self,model,tokenizer,rows,layer,config):
        if not rows or any(row['role']!='train' for row in rows):raise ValueError('Activation buffer accepts training rows only')
        self.model=model;self.tokenizer=tokenizer;self.rows=rows;self.layer=layer;self.config=config
        self.capacity=config['buffer_tokens'];self.batch_size=config['sae_batch_size']
        self.generator=torch.Generator().manual_seed(config['seed']+layer+123)
        self.position=0;self.contexts_seen=0;self.refreshes=0
        self.activations=torch.empty(0,model.config.hidden_size)
    def _refresh(self):
        chunks=[self.activations]
        count=len(self.activations)
        while count<self.capacity:
            rows=[]
            for _ in range(self.config['model_batch_size']):
                rows.append(self.rows[self.position%len(self.rows)])
                self.position+=1
            batch=encode(self.tokenizer,[r['text'] for r in rows],self.config,next(self.model.parameters()).device,training=True)
            _,x=capture(self.model,batch,self.layer)
            x=x[batch['attention_mask'].bool()].detach().cpu()
            if not len(x):raise ValueError('Empty activation batch')
            chunks.append(x[:self.capacity-count]);count+=len(chunks[-1]);self.contexts_seen+=len(rows)
        self.activations=torch.cat(chunks)
        self.refreshes+=1
    def __iter__(self):return self
    def __next__(self):
        if len(self.activations)<self.capacity//2:self._refresh()
        order=torch.randperm(len(self.activations),generator=self.generator)
        n=min(self.batch_size,len(order))
        batch=self.activations[order[:n]].clone()
        self.activations=self.activations[order[n:]]
        return batch

def sae_key(model_metadata,layer,rows,config,valid_rows=None):
    params={k:config[k] for k in ['sae_type','sae_hook','sae_expansion','sae_steps','sae_lr','sae_l1','seed',
        'warmup_steps','sparsity_warmup_steps','resample_steps','buffer_tokens','sae_batch_size','model_batch_size','max_length','validation_interval','sae_validation_samples']}
    return canonical_hash({'model':model_metadata['model_fingerprint'],'layer':layer,'params':params,
        'training_texts':[r['text_hash'] for r in rows],'validation_texts':[r['text_hash'] for r in (valid_rows or [])[:config['sae_validation_samples']]],'code':canonical_hash({name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['train_sae.py','evaluate_sae.py','sae_hooks.py','model_loader.py','data_loader.py']})})[:20]

def checkpoint_location(model_metadata,layer,rows,config,valid_rows=None):
    return ROOT/'checkpoints'/model_metadata['weights_sha256'][:16]/sae_key(model_metadata,layer,rows,config,valid_rows)/f'layer_{layer:02d}'

def load_sae(completion,model_metadata,device):
    if completion['model_fingerprint']!=model_metadata['model_fingerprint']:
        raise ValueError('SAE/model/tokenizer fingerprint mismatch')
    checkpoint=ROOT/completion['best_checkpoint']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=completion['checkpoint_sha256']:
        raise ValueError('SAE checkpoint content hash mismatch')
    payload=torch.load(checkpoint,map_location=device,weights_only=True)
    sae=AutoEncoder(payload['activation_dim'],payload['dict_size']).to(device)
    sae.load_state_dict(payload['state_dict'])
    return sae.eval().requires_grad_(False)

def train_or_load(model,tokenizer,metadata,layer,train_rows,valid_rows,config,allow_training):
    assert_frozen(model)
    if any(row['role']!='validation' for row in valid_rows):raise ValueError('SAE quality must use validation rows')
    location=checkpoint_location(metadata,layer,train_rows,config,valid_rows)
    location.mkdir(parents=True,exist_ok=True)
    with file_lock(location/'training.lock'):
        marker=location/'complete.json'
        if marker.exists():
            completion=read_json(marker)
            return load_sae(completion,metadata,next(model.parameters()).device),completion,True
        if not allow_training:
            raise FileNotFoundError(f'No compatible SAE at {location}; set run_training=true or run train CLI. No training was started.')
        attempt=location/('attempt-'+str(time.time_ns())+'-'+uuid.uuid4().hex[:6])
        attempt.mkdir()
        trainer=StandardTrainer(steps=config['sae_steps'],activation_dim=model.config.hidden_size,
            dict_size=model.config.hidden_size*config['sae_expansion'],layer=layer,lm_name=metadata['checkpoint'],
            lr=config['sae_lr'],l1_penalty=config['sae_l1'],warmup_steps=config['warmup_steps'],
            sparsity_warmup_steps=config['sparsity_warmup_steps'],resample_steps=config['resample_steps'],
            seed=config['seed']+layer,device=str(next(model.parameters()).device),
            submodule_name=f'bert.encoder.layer.{layer}.attention.output.LayerNorm')
        buffer=BertActivationBuffer(model,tokenizer,train_rows,layer,config)
        with torch.no_grad():
            init=next(buffer).to(trainer.device)
            trainer.ae.bias.copy_(init.mean(0))
        logs=[];best=float('inf');best_metrics=None;resamples=[]
        started=time.perf_counter()
        for step in range(config['sae_steps']):
            batch=next(buffer).to(trainer.device)
            dead_before=int((trainer.steps_since_active>config['resample_steps']/2).sum()) if trainer.steps_since_active is not None else 0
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
                    torch.save({'state_dict':{k:v.detach().cpu() for k,v in trainer.ae.state_dict().items()},
                        'activation_dim':trainer.ae.activation_dim,'dict_size':trainer.ae.dict_size},attempt/'best.pt')
                trainer.ae.train()
        completion={'model_fingerprint':metadata['model_fingerprint'],'model_weights_sha256':metadata['weights_sha256'],
            'layer':layer,'sae_key':location.parent.name,'hook':'attention.output.LayerNorm','trainer':'dictionary_learning.trainers.standard.StandardTrainer',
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
        return load_sae(completion,metadata,next(model.parameters()).device),completion,False
