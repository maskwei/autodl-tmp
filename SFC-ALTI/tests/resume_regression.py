"""Short fresh-process regression, isolated from production experiments."""
import argparse,json,os,sys,subprocess,shutil,random
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
torch.set_num_threads(2)
from sfc_alti.config import load_config,setup_environment
setup_environment()
from scripts import sae_resume as runtime
from scripts.sae_state import *
from sfc_alti.io_utils import write_json
BASE=ROOT/"logs/resume_regression"
def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
def child(args):
    from sfc_alti.model_loader import load_model
    from sfc_alti.data_loader import load_data,add_general_corpus
    cfg=load_config({"mode":"smoke","device":"cpu","sae_steps":12,"validation_interval":3,
        "resample_steps":4,"warmup_steps":2,"sparsity_warmup_steps":3,"sae_layers":[0,1]})
    model,tok,meta=load_model(cfg);parts,_=load_data(cfg);parts,_=add_general_corpus(parts,cfg)
    runtime.ROOT=BASE/args.case;legacy.ROOT=runtime.ROOT
    runtime.reject_active_legacy=lambda:None # Isolated tiny CPU fixture cannot modify the production run.
    original=runtime.StandardTrainer
    def trainer(*a,**kw):
        t=original(*a,**kw)
        # Force actual dead-feature resampling in this software-only test.
        with torch.no_grad():t.ae.encoder.bias[:2]=-100
        return t
    runtime.StandardTrainer=trainer
    saved=runtime.save_latest
    def commit(directory,payload):
        saved(directory,payload)
        if args.cut and payload["completed_steps"]==4:raise SystemExit(17)
    runtime.save_latest=commit
    for layer in cfg["sae_layers"]:
        runtime.train_or_load(model,tok,meta,layer,parts["train"],parts["validation"],cfg,True)
    print("CHILD_COMPLETE")
def main():
    p=argparse.ArgumentParser();p.add_argument("--child",action="store_true");p.add_argument("--case");p.add_argument("--cut",action="store_true")
    args=p.parse_args()
    if args.child:return child(args)
    if BASE.exists():raise FileExistsError("Regression outputs already exist; do not overwrite evidence")
    BASE.mkdir(parents=True)
    report={}
    def run(case,cut=False):
        cmd=[sys.executable,"-B",__file__,"--child","--case",case]+(["--cut"] if cut else [])
        r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (BASE/(case+("_cut" if cut else "_full")+".log")).write_text(r.stdout)
        if r.returncode!=(17 if cut else 0):raise RuntimeError(r.stdout)
    run("continuous");run("resumed",True);run("resumed")
    for layer in (0,1):
        rel=f"results/synthetic-bert_sst2/checkpoints/layer_{layer:02d}_attention_output_ln"
        a,_=load_latest(BASE/"continuous"/rel);b,_=load_latest(BASE/"resumed"/rel)
        for key in ("model","optimizer","scheduler","trainer_state","buffer","rng","completed_steps"):
            assert same(a[key],b[key]),(layer,key)
        al=[{k:v for k,v in x.items() if k!="elapsed_seconds"} for x in a["validation"]["logs"]]
        bl=[{k:v for k,v in x.items() if k!="elapsed_seconds"} for x in b["validation"]["logs"]]
        assert same(al,bl),"Loss/quality sequence"
        report[f"layer_{layer}_fresh_process_resume"]="PASS: bitwise parameters/optimizer/RNG/buffer; exact logs except wall time"
    # Completion skip, using a separate Python invocation.
    complete=BASE/"resumed/results/synthetic-bert_sst2/checkpoints/layer_00_attention_output_ln/latest.pt"
    stamp=complete.stat().st_mtime_ns
    run("resumed")
    assert complete.stat().st_mtime_ns==stamp
    report["completed_skip"]="PASS"
    report["fresh_start"]="PASS"
    scratch=BASE/"corrupt";scratch.mkdir()
    directory=complete.parent
    for n in ("latest.pt","latest.pt.sha256","previous.pt","previous.pt.sha256"):shutil.copy2(directory/n,scratch/n)
    (scratch/"latest.pt").write_bytes(b"truncated")
    state,path=load_latest(scratch);assert path.name=="previous.pt"
    report["corrupt_latest_fallback"]="PASS"
    (scratch/"previous.pt").write_bytes(b"truncated")
    try:load_latest(scratch)
    except RuntimeError:report["both_corrupt_stop"]="PASS"
    else:raise AssertionError("Corruption silently ignored")
    identity=BASE/"identity.json";runtime.ensure_identity(identity,{"model":"a","dataset":"sst2"})
    try:runtime.ensure_identity(identity,{"model":"b","dataset":"sst2"})
    except ValueError:report["identity_conflict"]="PASS"
    else:raise AssertionError("Identity silently accepted")
    assert runtime.experiment_name({"backend":"hf","model":"bert","dataset":"sst2"})=="bert_sst2"
    assert runtime.experiment_name({"backend":"hf","model":"bert","dataset":"imdb"})=="bert_imdb"
    report["fixed_names"]="PASS"
    # Equal activation stream across refresh boundaries (actual tiny BERT, original capture).
    from sfc_alti.model_loader import load_model
    from sfc_alti.data_loader import load_data
    cfg=load_config({"device":"cpu","sae_steps":12,"warmup_steps":2,"sparsity_warmup_steps":3})
    model,tok,_=load_model(cfg);parts,_=load_data(cfg)
    a=LegacyBuffer(model,tok,parts["train"],0,cfg);b=IndexedActivationBuffer(model,tok,parts["train"],0,cfg)
    for i in range(24):assert torch.equal(next(a),next(b)),i
    assert a.position==b.position and a.refreshes==b.refreshes and torch.equal(a.generator.get_state(),b.generator.get_state())
    report["legacy_vs_indexed_buffer"]="PASS: 24 identical batches across refreshes"
    report["scope"]="Tiny CPU software fixtures only; production model/hyperparameters unchanged"
    write_json(BASE/"report.json",report);print(json.dumps(report,indent=2))
if __name__=="__main__":main()
