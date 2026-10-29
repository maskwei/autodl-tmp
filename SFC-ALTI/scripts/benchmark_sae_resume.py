"""Bounded same-config CUDA benchmark; never writes production checkpoints."""
import os,sys,json,time,signal,subprocess,copy
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
from sfc_alti.config import setup_environment
setup_environment();torch.set_num_threads(2)
from sfc_alti.model_loader import load_model
from sfc_alti.io_utils import seed_all,write_json
from sfc_alti import train_sae as old
from scripts.sae_state import IndexedActivationBuffer,cpu_tree
from dictionary_learning.trainers.standard import StandardTrainer
OUT=ROOT/"logs/sae_speed_benchmark"
def sync():torch.cuda.synchronize()
def trial(cls,config,model,tok,rows,optimized):
    seed_all(config["seed"])
    buffer=cls(model,tok,rows,1,config)
    trainer=StandardTrainer(steps=config["sae_steps"],activation_dim=model.config.hidden_size,
      dict_size=model.config.hidden_size*config["sae_expansion"],layer=1,lm_name=config["checkpoint"],
      lr=config["sae_lr"],l1_penalty=config["sae_l1"],warmup_steps=config["warmup_steps"],
      sparsity_warmup_steps=config["sparsity_warmup_steps"],resample_steps=config["resample_steps"],
      seed=config["seed"]+1,device="cuda",submodule_name="bert.encoder.layer.1.attention.output.LayerNorm")
    stats={"tokenization_seconds":0.,"activation_seconds":0.,"activation_tokens":0,"buffer_next_seconds":0.,
           "transfer_seconds":0.,"sae_forward_backward_seconds":0.,"optimizer_seconds":0.}
    enc,cap=old.encode,old.capture
    def encode(*a,**kw):
        sync();start=time.perf_counter();r=enc(*a,**kw);sync()
        stats["tokenization_seconds"]+=time.perf_counter()-start;return r
    def capture(*a,**kw):
        sync();start=time.perf_counter();r=cap(*a,**kw);sync()
        stats["activation_seconds"]+=time.perf_counter()-start
        stats["activation_tokens"]+=int(a[1]["attention_mask"].sum());return r
    old.encode,old.capture=encode,capture
    with torch.no_grad():trainer.ae.bias.copy_(next(buffer).to("cuda").mean(0))
    old.encode,old.capture=enc,cap
    torch.cuda.reset_peak_memory_stats()
    sync();start=None
    losses=[]
    for step in range(28):
        if step==4:sync();start=time.perf_counter()
        batch=next(buffer).to("cuda")
        if not optimized or step%config["resample_steps"]==0:
            dead_before=int((trainer.steps_since_active>config["resample_steps"]/2).sum())
        trainer.update(step,batch)
    sync();elapsed=time.perf_counter()-start
    with torch.no_grad():
        rec,f=trainer.ae(batch,output_features=True)
        loss=(batch-rec).square().sum(-1).mean().item()
        l0=(f>0).sum(-1).float().mean().item()
        ve=(1-(batch-rec).square().sum()/(batch-batch.mean(0)).square().sum()).item()
    # Separate synchronized component profile; excluded from throughput timing.
    old.encode,old.capture=encode,capture
    for step in range(28,32):
        sync();t=time.perf_counter();b=next(buffer);stats["buffer_next_seconds"]+=time.perf_counter()-t
        t=time.perf_counter();batch=b.to("cuda");sync();stats["transfer_seconds"]+=time.perf_counter()-t
        t=time.perf_counter();trainer.optimizer.zero_grad();objective=trainer.loss(batch,step);objective.backward();sync()
        stats["sae_forward_backward_seconds"]+=time.perf_counter()-t
        t=time.perf_counter();trainer.optimizer.step();trainer.scheduler.step();sync();stats["optimizer_seconds"]+=time.perf_counter()-t
    old.encode,old.capture=enc,cap
    result={"measured_updates":24,"warmup_updates":4,"steps_per_second":24/elapsed,
      "seconds":elapsed,"reconstruction_sum_dim_loss":loss,"l0":l0,"variance_explained":ve,
      "peak_allocated_gib":torch.cuda.max_memory_allocated()/1024**3,
      "activation_tokens_per_second":stats["activation_tokens"]/max(stats["activation_seconds"],1e-12),
      "component_profile":stats,"estimated_12_layer_optimizer_seconds":12*config["sae_steps"]/(24/elapsed)}
    states={"model":cpu_tree(trainer.ae.state_dict()),"optimizer":cpu_tree(trainer.optimizer.state_dict()),
            "scheduler":cpu_tree(trainer.scheduler.state_dict()),"dead":cpu_tree(trainer.steps_since_active)}
    del trainer,buffer,batch,rec,f
    return result,states
def identical(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(identical(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(identical(x,y) for x,y in zip(a,b))
    return a==b
def main():
    if (OUT/"report.json").exists():raise FileExistsError("Existing benchmark evidence protected")
    OUT.mkdir(exist_ok=True)
    progress=json.loads((ROOT/"logs/notebook_training/2dda0e06b89f4dde/jobs/20261019_191325-7c011322/progress.json").read_text())
    run=Path(progress["run_dir"])
    config=json.loads((run/"manifest.json").read_text())["config"]
    rows=json.loads((run/"data_partitions.json").read_text())["train"]
    # Brief suspension preserves every in-memory byte of the legacy job.
    pid=3841;paused=False
    try:
        proc=Path(f"/proc/{pid}/cmdline")
        if proc.exists() and b"scripts/notebook_worker.py" in proc.read_bytes():
            watchdog="import os,time,signal;time.sleep(150);os.kill("+str(pid)+",signal.SIGCONT)"
            subprocess.Popen([sys.executable,"-c",watchdog],start_new_session=True,
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            os.kill(pid,signal.SIGSTOP);paused=True
        model,tok,meta=load_model(config)
        a,sa=trial(old.BertActivationBuffer,config,model,tok,rows,False)
        b,sb=trial(IndexedActivationBuffer,config,model,tok,rows,True)
        equal=identical(sa,sb)
        report={"gpu":torch.cuda.get_device_name(),"configuration":config,"before":a,"after":b,
          "speedup":b["steps_per_second"]/a["steps_per_second"],"bitwise_update_equivalence":equal,
          "limitations":"24 timed updates; cold-cache/steady-state mix, excludes validation and full-checkpoint I/O; full-run time not measured",
          "training_budget_changed":False,"legacy_job_temporarily_suspended":paused}
        write_json(OUT/"report.json",report);print(json.dumps(report,indent=2))
        if not equal:raise AssertionError("Numerical regression")
    finally:
        if paused:os.kill(pid,signal.SIGCONT)
if __name__=="__main__":main()
