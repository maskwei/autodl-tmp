#!/usr/bin/env python3
"""Evaluate on the official ALTI sample protocol using the upstream evaluator.

No training. Original repositories and existing experiment results are untouched.
The sole AST edit in aupc.main replaces its fixed method-name list with requested
methods; token ranking, perturbation, model calls and envelopes stay upstream.
"""
import argparse
import ast
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from collections import defaultdict
from types import SimpleNamespace

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("HF_ENDPOINT","https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","30")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import numpy as np
import torch
from scipy.stats import rankdata
from sfc_alti.config import setup_environment
from sfc_alti.io_utils import canonical_hash,read_json,write_json,file_lock
from sfc_alti.alti_baseline import official_modules
from sfc_alti.model_loader import load_model
setup_environment()

@contextlib.contextmanager
def working_directory(path):
    previous=Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def upstream_evaluator(alti_root,model,tokenizer,dataset,methods):
    core,_=official_modules(alti_root)
    path=Path(alti_root)/"aupc.py"
    tree=ast.parse(path.read_text())
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
    function=copy.deepcopy(original)
    edits=0
    for node in function.body:
        if isinstance(node,ast.Assign) and any(
                isinstance(t,ast.Name) and t.id=="methods_list" for t in node.targets):
            node.value=ast.Name(id="_requested_methods",ctx=ast.Load())
            edits+=1
    if edits!=1:
        raise RuntimeError("Upstream evaluator structure changed; inspect before reuse")
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    scope={"torch":torch,"np":np,"math":math,"json":json,"os":os,
        "defaultdict":defaultdict,"rankdata":rankdata,"ModelWrapper":core.ModelWrapper,
        "device":str(next(model.parameters()).device),"_requested_methods":list(methods),
        "load_model_data":lambda model_name,dataset_name:(model,tokenizer,dataset)}
    exec(compile(module,str(path),"exec"),scope)
    return scope["main"]

def official_scores(model,batch,alti_root):
    """The ours lines in upstream attributions.py, without D1/D2 transforms."""
    core,utils=official_modules(alti_root)
    wrapped=core.ModelWrapper(model)
    try:
        with torch.no_grad():
            prediction_scores,hidden_states,attentions,data=wrapped(batch)
        resultant_norm=torch.norm(torch.squeeze(data["resultants"]),p=1,dim=-1)
        normalized=utils.normalize_contributions(
            data["contributions"],scaling="min_sum",resultant_norm=resultant_norm)
        mixed=utils.compute_joint_attention(normalized)
        scores=np.asarray(mixed[-1][0])
        return scores,prediction_scores.detach().cpu()
    finally:
        if hasattr(wrapped,"handles"):wrapped.clean_hooks()

def notebook_metrics(comp,suff):
    """Exact loop/arithmetic in upstream evaluation.ipynb (five drops / six)."""
    if set(comp)!=set(suff):raise ValueError("Comp/Suff methods do not align")
    values={}
    for method in comp:
        if len(comp[method])!=len(suff[method]):raise ValueError("Comp/Suff sample mismatch")
        result={}
        for kind,curves in (("comp",comp),("suff",suff)):
            scores=[]
            for i in range(len(comp[method])):
                original_prediction=comp[method][i][0]
                total=0
                for index in range(1,len(curves[method][i])):
                    total+=original_prediction-curves[method][i][index]
                scores.append(total/6)
            result[kind]={"mean":statistics.mean(scores),"per_sample":scores}
        values[method]=result
    return values

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,required=True,
                        help="Consider the first N official test rows, then skip lengths >200")
    parser.add_argument("--methods",choices=["original_alti","all"],default="original_alti")
    parser.add_argument("--stage",choices=["all","attribute","evaluate"],default="all")
    parser.add_argument("--run-dir",type=Path,default=ROOT/"results/bert/bert_sst2")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.samples<1:parser.error("--samples must be positive")
    torch.set_num_threads(2)
    run=args.run_dir.resolve()
    if not run.is_relative_to(ROOT.resolve()):raise ValueError("Run outside integration project")
    manifest=read_json(run/"manifest.json")
    config=dict(manifest["config"])
    if config["model"]!="bert" or config["dataset"]!="sst2":
        raise ValueError("This audited entry implements official BERT-SST2 only")
    if config["checkpoint"]!="textattack/bert-base-uncased-SST-2":
        raise ValueError("Checkpoint differs from the official --model bert SST2 branch")
    if config["max_length"]!=200:raise ValueError("Official attributions.py length limit is 200")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required by this real experiment; no training or CPU fallback")
    output=(args.output or run/"official_protocol"/f"first_{args.samples}_test"/args.methods).resolve()
    if not output.is_relative_to(ROOT.resolve()):raise ValueError("Output outside integration project")
    output.mkdir(parents=True,exist_ok=True)
    import fcntl
    process_lock=(output/"run.lock").open("a+")
    try:fcntl.flock(process_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        process_lock.close()
        raise RuntimeError("This official-protocol run is already active; do not launch a duplicate")
    model,tokenizer,metadata=load_model(config)
    if metadata["model_fingerprint"]!=manifest["model"]["model_fingerprint"]:
        raise ValueError("Frozen model/tokenizer identity differs from trained SAE experiment")
    from datasets import load_dataset
    dataset=load_dataset("glue","sst2",split="test")
    if args.samples>len(dataset):raise ValueError("Requested prefix exceeds official test size")
    output=(args.output or run/"official_protocol"/f"first_{args.samples}_test"/args.methods).resolve()
    if not output.is_relative_to(ROOT.resolve()):raise ValueError("Output outside integration project")
    alti_root=Path(config["alti_root"]).resolve()
    identities={"schema":1,"dataset":"glue/sst2","split":"test",
        "dataset_fingerprint":dataset._fingerprint,"consider_first_rows":args.samples,
        "order":"original dataset order, no shuffling/dedup/refill","skip":"tokenized length including CLS/SEP > 200",
        "model_fingerprint":metadata["model_fingerprint"],"model_weights_sha256":metadata["weights_sha256"],
        "checkpoint":metadata["checkpoint"],"resolved_revision":metadata["resolved_revision"],
        "methods":args.methods,"bins":[0,.01,.05,.1,.2,.5],"aggregation":"upstream evaluation.ipynb: sum five drops / 6",
        "upstream_sources":{name:file_hash(alti_root/name) for name in
            ("attributions.py","aupc.py","evaluation.ipynb","src/contributions.py","src/utils_contributions.py")},
        "adapter_sha256":file_hash(Path(__file__)),"torch":str(torch.__version__)}
    if args.methods=="all":
        identities["selection_sha256"]=file_hash(run/"causal_selection.json")
        identities["discovery_sha256"]=file_hash(run/"candidate_discovery.json")
        identities["sae_checkpoint_hashes"]={
            str(layer):read_json(run/"checkpoints"/f"layer_{layer:02d}_{config['sae_hook']}"/"complete.json")["checkpoint_sha256"]
            for layer in config["sae_layers"]}
    output.mkdir(parents=True,exist_ok=True)
    with contextlib.nullcontext():
        identity_file=output/"identity.json"
        if identity_file.exists():
            if read_json(identity_file)!=identities:
                raise ValueError("Official protocol output has different inputs/configuration; refusing overwrite")
        else:write_json(identity_file,identities)
        if args.stage!="attribute" and (output/"summary.json").exists():
            print(json.dumps(read_json(output/"summary.json"),indent=2));return
        config["method"]=args.methods
        saes={};selection=None;discovery=None
        if args.methods=="all" and args.stage!="evaluate":
            from scripts.config_compat import install as install_config_compat
            install_config_compat()
            from scripts.sae_resume import load_sae
            for layer in config["sae_layers"]:
                completion=read_json(run/"checkpoints"/f"layer_{layer:02d}_{config['sae_hook']}"/"complete.json")
                if not completion["quality"]["quality_gate_passed"]:
                    raise ValueError(f"SAE layer {layer} failed quality gate")
                saes[layer]=load_sae(completion,metadata,next(model.parameters()).device)
            selection=read_json(run/"causal_selection.json")
            discovery=read_json(run/"candidate_discovery.json")
        records=[];included=[];skipped=[]
        for index in range(args.samples):
            row=dataset[index]
            text=row[list(dataset.features.keys())[0]]
            batch=tokenizer(text,return_tensors="pt",return_token_type_ids=False).to(next(model.parameters()).device)
            ids=batch["input_ids"][0].tolist()
            if len(ids)>200:
                skipped.append({"dataset_index":index,"token_count":len(ids)});continue
            path=output/"attributions"/f"sample_{index:05d}.json"
            if path.exists():
                record=read_json(path)
                if record["input_ids"]!=ids or record["sample_id"]!=f"sst2:official_test:{index}":
                    raise ValueError("Cached attribution sample mismatch")
            else:
                if args.stage=="evaluate":raise FileNotFoundError(f"Missing attribution: {path}")
                scores,logits=official_scores(model,batch,alti_root)
                target=int(logits.argmax(-1).item())
                if args.methods=="original_alti":
                    record={"sample_id":f"sst2:official_test:{index}","role":"test",
                        "input_ids":ids,"tokens":tokenizer.convert_ids_to_tokens(ids),
                        "target_class":target,"original_probability":float(logits.softmax(-1)[0,target]),
                        "model_fingerprint":metadata["model_fingerprint"],"fixture_only":False,
                        "methods":{"original_alti":{"scores":scores.tolist()}}}
                else:
                    from sfc_alti.compute_attributions import compute_sample
                    from sfc_alti.data_loader import text_hash
                    item={"sample_id":f"sst2:official_test:{index}","role":"test","text":text,
                          "text_hash":text_hash(text),"label":int(row.get("label",-1))}
                    record=compute_sample(model,tokenizer,item,saes,selection,discovery,config,metadata)
                    np.testing.assert_array_equal(np.asarray(record["methods"]["original_alti"]["scores"]),scores)
                    if record["target_class"]!=target:raise AssertionError("Original target changed")
                write_json(path,record)
            records.append(record);included.append({"dataset_index":index,"sample_id":record["sample_id"],"token_count":len(ids)})
            print(f"OFFICIAL_ATTR {index+1}/{args.samples}: {record['sample_id']}",flush=True)
        write_json(output/"sample_alignment.json",{"considered":args.samples,"included":included,"skipped":skipped})
        if args.stage=="attribute":return
        if not records:raise ValueError("No samples passed official length filter")
        method_names=list(records[0]["methods"])
        if any(set(r["methods"])!=set(method_names) for r in records):raise ValueError("Methods not sample aligned")
        official_names=["ours" if name=="original_alti" else name for name in method_names]
        attributions={official:[np.asarray(r["methods"][name]["scores"]) for r in records]
                      for name,official in zip(method_names,official_names)}
        (output/"data").mkdir(exist_ok=True)
        np_path=output/"data/bert_sst2_attributions.npy"
        temp=np_path.with_suffix(".npy.tmp")
        with temp.open("wb") as stream:np.save(stream,attributions)
        os.replace(temp,np_path)
        evaluate=upstream_evaluator(alti_root,model,tokenizer,dataset,official_names)
        for kind in ("comp","suff"):
            args_upstream=SimpleNamespace(model="bert",dataset="sst2",samples=args.samples,
                fidelity_type=kind,bins=True,max_len=200,max_skip=30,test=False)
            print("UPSTREAM_AUPC_START="+kind,flush=True)
            with working_directory(output):evaluate(args_upstream)
        comp=read_json(output/"data/AUPC/bert_sst2_comp_bins.json")
        suff=read_json(output/"data/AUPC/bert_sst2_suff_bins.json")
        calculated=notebook_metrics(comp,suff)
        summary={"protocol":identities,"sample_count":len(records),"skipped_samples":len(skipped),
                 "methods":{},"paper_checkpoint_note":
                 "Uses the official --model bert loader ID, pinned to the existing experiment. "
                 "The repository also contains author-local MultiBERTs experiments; this is not a claim to reproduce those weights."}
        for name,official in zip(method_names,official_names):
            summary["methods"][name]={kind:{"mean":calculated[official][kind]["mean"]}
                                      for kind in ("comp","suff")}
        write_json(output/"per_sample_metrics.json",calculated)
        write_json(output/"summary.json",summary)
        print("OFFICIAL_SUMMARY="+str(output/"summary.json"),flush=True)
        print(json.dumps(summary["methods"],indent=2))

if __name__=="__main__":main()
