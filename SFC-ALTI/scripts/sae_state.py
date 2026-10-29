"""Exact-order buffer and crash-safe full-state checkpoints; original optimizer is unchanged."""
import copy, hashlib, os, random, warnings
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from sfc_alti import train_sae as legacy
LegacyBuffer=legacy.BertActivationBuffer

class IndexedActivationBuffer(LegacyBuffer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.unread=torch.empty(0,dtype=torch.long)
        self.token_cache=OrderedDict()
    def _refresh(self):
        chunks=[self.activations[self.unread]]; count=len(self.unread)
        while count<self.capacity:
            start=self.position%len(self.rows)
            rows=[self.rows[(self.position+i)%len(self.rows)] for i in range(self.config["model_batch_size"])]
            self.position+=len(rows)
            if start not in self.token_cache:
                self.token_cache[start]=legacy.encode(self.tokenizer,[r["text"] for r in rows],self.config,"cpu",training=True)
                if len(self.token_cache)>256:self.token_cache.popitem(last=False)
            else:self.token_cache.move_to_end(start)
            batch={k:v.to(next(self.model.parameters()).device) for k,v in self.token_cache[start].items()}
            _,x=legacy.capture(self.model,batch,self.layer)
            x=x[batch["attention_mask"].bool()].detach().cpu()
            if not len(x):raise ValueError("Empty activation batch")
            chunks.append(x[:self.capacity-count]);count+=len(chunks[-1]);self.contexts_seen+=len(rows)
        self.activations=torch.cat(chunks);self.unread=torch.arange(len(self.activations));self.refreshes+=1
    def __next__(self):
        if len(self.unread)<self.capacity//2:self._refresh()
        order=torch.randperm(len(self.unread),generator=self.generator)
        n=min(self.batch_size,len(order))
        batch=self.activations[self.unread[order[:n]]]
        self.unread=self.unread[order[n:]]
        return batch
    def state_dict(self):
        return {k:getattr(self,k) for k in ("activations","unread","position","contexts_seen","refreshes","capacity","batch_size")}|{"generator":self.generator.get_state()}
    def load_state_dict(self,state):
        if state["capacity"]!=self.capacity or state["batch_size"]!=self.batch_size:raise ValueError("Buffer configuration mismatch")
        for k in ("activations","unread","position","contexts_seen","refreshes"):setattr(self,k,state[k])
        self.generator.set_state(state["generator"].cpu())
        if self.unread.numel() and (int(self.unread.min())<0 or int(self.unread.max())>=len(self.activations)):raise ValueError("Invalid buffer indices")

def cpu_tree(v):
    if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu_tree(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
    return copy.deepcopy(v)
def rng_state():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"cpu":torch.get_rng_state(),
            "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(s):
    random.setstate(s["python"]);np.random.set_state(s["numpy"]);torch.set_rng_state(s["cpu"].cpu())
    if len(s["cuda"])!=torch.cuda.device_count():raise ValueError("CUDA device count changed")
    if s["cuda"]:torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
def execution_identity():
    return {"torch":str(torch.__version__),"cuda":torch.version.cuda,"dtype":str(torch.get_default_dtype()),
        "matmul_precision":torch.get_float32_matmul_precision(),"matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32":torch.backends.cudnn.allow_tf32,"deterministic":torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic":torch.backends.cudnn.deterministic,"cudnn_benchmark":torch.backends.cudnn.benchmark,
        "devices":[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "threads":torch.get_num_threads(),"amp":False,"gradient_accumulation":False}
def snapshot(trainer,buffer,completed_steps,identity,validation):
    return {"schema":1,"identity":identity,"execution":execution_identity(),"model":cpu_tree(trainer.ae.state_dict()),
        "optimizer":cpu_tree(trainer.optimizer.state_dict()),"scheduler":cpu_tree(trainer.scheduler.state_dict()),
        "completed_steps":completed_steps,"trainer_config":dict(trainer.config),
        "trainer_state":{k:cpu_tree(v) for k,v in vars(trainer).items() if isinstance(v,(str,int,float,bool,type(None),torch.Tensor))},
        "buffer":cpu_tree(buffer.state_dict()),"rng":rng_state(),"validation":cpu_tree(validation)}
def restore(p,trainer,buffer,identity):
    if p["schema"]!=1 or p["identity"]!=identity:raise ValueError("Checkpoint identity/configuration mismatch")
    if p["execution"]!=execution_identity():raise ValueError("Execution precision/library/hardware settings changed")
    if p["trainer_config"]!=dict(trainer.config):raise ValueError("Trainer configuration mismatch")
    trainer.ae.load_state_dict(p["model"]);trainer.optimizer.load_state_dict(p["optimizer"]);trainer.scheduler.load_state_dict(p["scheduler"])
    for k,v in p["trainer_state"].items():setattr(trainer,k,v.to(trainer.device) if isinstance(v,torch.Tensor) else v)
    buffer.load_state_dict(p["buffer"]);trainer.ae.train();restore_rng(p["rng"])
    return p["completed_steps"],p["validation"]
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()
def fsync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def atomic_torch(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp-"+str(os.getpid()))
    try:
        with temp.open("wb") as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
        torch.load(temp,map_location="cpu",weights_only=False)
        os.replace(temp,path);fsync_dir(path.parent)
    finally:
        if temp.exists():temp.unlink()
def checked_load(path):
    path=Path(path);meta=path.with_suffix(".pt.sha256")
    if not meta.exists() or meta.read_text().strip()!=sha256(path):raise ValueError(f"Checksum missing/mismatch: {path}")
    p=torch.load(path,map_location="cpu",weights_only=False)
    required={"schema","identity","execution","model","optimizer","scheduler","completed_steps","trainer_config","trainer_state","buffer","rng","validation"}
    if not isinstance(p,dict) or not required<=p.keys() or p["schema"]!=1:raise ValueError("Incomplete checkpoint")
    if not 0<=p["completed_steps"]<=p["trainer_config"]["steps"]:raise ValueError("Invalid step")
    return p
def load_latest(directory):
    errors=[];directory=Path(directory)
    for name in ("latest.pt","previous.pt"):
        path=directory/name
        if not path.exists() and not path.with_suffix(".pt.sha256").exists():continue
        try:
            p=checked_load(path)
            if errors:warnings.warn("Verified fallback used: "+"; ".join(errors))
            return p,path
        except Exception as e:errors.append(f"{name}: {type(e).__name__}: {e}")
    if errors:raise RuntimeError("No valid checkpoint; NOT restarting: "+"; ".join(errors))
    return None,None
def save_latest(directory,payload):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    pending=directory/"pending.pt";atomic_torch(pending,payload);digest=sha256(pending)
    latest=directory/"latest.pt";previous=directory/"previous.pt"
    existing,path=load_latest(directory);del existing
    if path==latest:
        temp=directory/"previous.link.tmp"
        if temp.exists():temp.unlink()
        os.link(latest,temp);os.replace(temp,previous)
        meta=directory/"previous.sha.tmp"
        with meta.open("w") as f:f.write(sha256(previous)+"\n");f.flush();os.fsync(f.fileno())
        os.replace(meta,previous.with_suffix(".pt.sha256"));fsync_dir(directory)
    os.replace(pending,latest)
    meta=directory/"latest.sha.tmp"
    with meta.open("w") as f:f.write(digest+"\n");f.flush();os.fsync(f.fileno())
    os.replace(meta,latest.with_suffix(".pt.sha256"));fsync_dir(directory)
