import os,sys,time,json
from pathlib import Path
root=Path("/root/autodl-tmp/SFC-ALTI");sys.path.insert(0,str(root))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
torch.set_num_threads(2)
from scripts.sae_state import snapshot,save_latest,cpu_tree
from dictionary_learning.trainers.standard import StandardTrainer
out=root/"logs/checkpoint_io_profile";out.mkdir(exist_ok=True)
if (out/"report.json").exists():raise FileExistsError("Evidence already exists")
config=json.loads((root/"logs/sae_speed_benchmark/report.json").read_text())["configuration"]
t=StandardTrainer(steps=config["sae_steps"],activation_dim=768,dict_size=768*config["sae_expansion"],
 layer=1,lm_name=config["checkpoint"],lr=config["sae_lr"],l1_penalty=config["sae_l1"],
 warmup_steps=config["warmup_steps"],sparsity_warmup_steps=config["sparsity_warmup_steps"],
 resample_steps=config["resample_steps"],seed=config["seed"]+1,device="cuda",
 submodule_name="bert.encoder.layer.1.attention.output.LayerNorm")
x=torch.zeros(config["sae_batch_size"],768,device="cuda");t.update(0,x);torch.cuda.synchronize()
class Buffer:
 def state_dict(self):return {"activations":torch.zeros(config["buffer_tokens"],768),
  "unread":torch.arange(config["buffer_tokens"]),"position":0,"contexts_seen":0,"refreshes":0,
  "capacity":config["buffer_tokens"],"batch_size":config["sae_batch_size"],
  "generator":torch.Generator().manual_seed(config["seed"]+124).get_state()}
best={"state_dict":cpu_tree(t.ae.state_dict()),"activation_dim":768,"dict_size":768*config["sae_expansion"]}
start=time.perf_counter();p=snapshot(t,Buffer(),1,{"purpose":"serialization-only synthetic payload"},
 {"logs":[],"best":0.,"best_metrics":{},"resamples":[],"best_weights":best,"elapsed":0.})
copy_seconds=time.perf_counter()-start
start=time.perf_counter();save_latest(out,p);save_seconds=time.perf_counter()-start
start=time.perf_counter();(out/"training_log.json").write_text(json.dumps([{"step":0,"loss":0.}]))
log_seconds=time.perf_counter()-start
report={"scope":"same dimensions/dtypes and optimizer state; synthetic zeros, serialization-only, concurrent production GPU job",
 "snapshot_cpu_copy_seconds":copy_seconds,"safe_checkpoint_save_seconds":save_seconds,"log_json_seconds":log_seconds,
 "latest_bytes":(out/"latest.pt").stat().st_size,"checkpoint_interval_unchanged":config["validation_interval"],
 "validation_wall_time_not_measured":True}
(out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
