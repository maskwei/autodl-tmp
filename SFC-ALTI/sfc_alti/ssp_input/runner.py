"""Single-writer Note 44 server entry points. No Note 43 write paths."""
import re
import time
import tempfile
from pathlib import Path
import numpy as np
import torch
from sfc_alti.ssp_scalability.config import ROOT, REPS, read, freeze, save, digest
from sfc_alti.ssp_scalability.samples import encode, tokenizer
from sfc_alti.ssp_propagation import runner as r
from . import sources, games, evaluation


def directory(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",name):
        raise ValueError("Invalid RUN_NAME")
    return ROOT/"results/ssp_input_44"/name


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def one(a,m,text,seed,depth,settings,root,token,lookup,smoke=False):
    started = now()
    layer = 12-depth
    x,ref = encode(a,m,text)
    y = m["length"]
    with torch.no_grad():
        cap = r.capture_dual_layer_activations(a.model,x,ref,layers=[layer])
    target = cap.target_class
    steps = 4 if smoke else settings["ig_steps"]
    count = 4 if smoke else settings["permutations"]
    repeat = 2 if smoke else settings["repeats"]
    batch_size = settings["batch"]
    exact = smoke and y-2<=6
    scores,details = {},{}
    def add(method,score,t,**audit):
        z = np.array(score,dtype=np.float64,copy=True).reshape(-1)
        if z.size!=y or not np.isfinite(z).all():
            raise ValueError(f"Invalid {method} scores")
        z[[0,-1]] = 0
        scores[method] = z
        details[method] = dict(attribution_s=now()-t,**audit)

    # Stop on missing or non-equivalent baselines before expensive new propagation.
    t = now()
    z,info = games.attnlrp(a,x,cap)
    add("AttnLRP_NoSAE",z,t,**info)
    if settings["alti"]:
        t = now()
        add("ALTI",games.alti(a,x,cap,settings["alti_root"]),t,class_specific=False)
    t = now()
    gx,ig = games.gradients(a.model,x,ref,target,steps)
    joint_s = now()-t
    add("Gradient_x_Input",gx,t,grad_and_ig_s=joint_s)
    add("IG",ig,t,grad_and_ig_s=joint_s,steps=steps,completeness_error=abs(float(ig.sum())-cap.delta_margin))
    for key in ("Gradient_x_Input","IG"):
        details[key].pop("attribution_s")
    rng = np.random.default_rng(31415+seed)
    for j in range(repeat):
        t = now()
        add(f"Random_{j}",rng.random(y),t)

    def direct(b):
        return games.margin(a.model(**b).logits,target)
    # Reset this seed for all three games, so permutation paths match exactly.
    def input_game(value,endpoints):
        return games.shapley(value,x,ref,endpoints,8201+seed,count,batch_size,exact)
    t = now()
    z,info = input_game(direct,(cap.reference_margin,cap.original_margin))
    add("Direct_Input_SHAP",z,t,**info)
    internal_rows = []
    for rep in REPS:
        if lookup is None:
            source = sources.fresh(a,m,text,rep,seed,depth,root/rep,digest([token,rep]),smoke)
        else:
            source = lookup[m["key"],seed,rep]
        t = now()
        bundle,phi,prop_s,sha = sources.restore(a,cap,m,rep,layer,source)
        with torch.no_grad():
            value = games.proxy(a,x,ref,cap,layer,bundle,phi,rep)
            z,info = input_game(value,(0.0,cap.delta_margin))
        method = rep+"_SSP"
        add(method,z,t,**info,propagation_s=prop_s,phi_hash=sha,
            checkpoint=str(source[0]),residual_abs_share=source[2]["layers"][-1]["residual_abs_share"])
        details[method]["input_stage_s"] = details[method].pop("attribution_s")
        details[method]["end_to_end_s"] = prop_s+details[method]["input_stage_s"]
        if rep=="SAE":
            internal_rows = evaluation.internal(a,x,cap,layer,bundle,phi,
                             settings["feature_ratios"],repeat,1901+seed)
    fills = {"mask":a.tokenizer.mask_token_id}
    if settings["pad_sensitivity"]:
        fills["pad_id_visible"] = a.tokenizer.pad_token_id
    eval_start = now()
    rows = evaluation.evaluate_tokens(a,x,cap,scores,settings["ratios"],batch_size,fills)
    with torch.no_grad():
        torch.testing.assert_close(a.model(**x).logits[0],cap.original_logits,atol=1e-5,rtol=0)
    return dict(sample=m,seed=seed,depth=depth,layer=layer,smoke=smoke,target=target,
                clean_margin=cap.original_margin,reference_margin=cap.reference_margin,
                clean_probability=float(cap.original_logits.softmax(-1)[target]),
                tokens=tokenizer(a).convert_ids_to_tokens(x["input_ids"][0].tolist()),
                scores={k:v.tolist() for k,v in scores.items()},details=details,
                token_rows=rows,internal_rows=internal_rows,token_evaluation_s=now()-eval_start,
                wall_s=now()-started)


class Session:
    def __init__(self,settings,jsonl=None):
        self.settings = dict(settings)
        self.jsonl = jsonl
        self.ready = False
        self.panel = sources.historical_panel()
        self.a,self.fp = sources.load(settings)
        self.out = directory(settings["name"])
        self.signature = digest(self.fp)
        freeze(self.out/"fingerprint.json",self.fp)
        print("Frozen comparison",self.signature[:12],settings)

    def check(self):
        self.ready = False
        games.sanity()
        evaluation.sanity()
        sample = {"check":dict(min(self.panel.values(),key=lambda s:s["length"]))}
        texts = sources.resolve(self.a,sample)
        with tempfile.TemporaryDirectory() as tmp:
            test = one(self.a,sample["check"],texts["check"],0,12,self.settings,Path(tmp),
                       self.signature,None,smoke=True)
        save(self.out/"preflight.json",test)
        self.ready = True
        print("E0 OK. Smoke results excluded from comparisons.",list(test["scores"]))

    def run(self,stage,seeds,depth,source_name,source_stage,keys,resume=True):
        if not self.ready:
            raise RuntimeError("Run E0 in the current kernel first")
        assert depth in (2,4,6,8,10,12) and seeds and len(set(seeds))==len(seeds) and min(seeds)>=0
        lookup,source_meta = None,None
        if stage=="reuse43":
            assert keys and len(set(keys))==len(keys) and re.fullmatch(r"[a-zA-Z0-9_-]+",source_name)
            root = ROOT/"results/ssp_scalability_43"/source_name
            rows,lookup,source_meta = sources.existing(root,self.fp,keys,source_stage,seeds,depth)
            if not source_meta["same_environment"]:
                print("Hardware/software changed. Exclude combined times from hardware comparisons.")
        else:
            groups = {"pilot":["p2","p4_long8"],"p2":["p2"],"p4":["p4_long8"],
                      "imdb":["imdb"],"panel":["p2","p4_long8","imdb"]}[stage]
            rows = {k:dict(v) for k,v in self.panel.items() if v["cohort"] in groups}
            if stage=="pilot":
                chosen = [min((k for k,v in rows.items() if v["cohort"]==g),
                              key=lambda k:rows[k]["length"]) for g in groups]
                rows = {k:rows[k] for k in chosen}
        texts = sources.resolve(self.a,rows,self.jsonl)
        folder = self.out/stage/f"d{depth}"
        plan = dict(signature=self.signature,stage=stage,samples=rows,seeds=seeds,
                    depth=depth,source=source_meta,source_stage=source_stage if lookup else None)
        freeze(folder/"plan.json",plan)
        for key,m in rows.items():
            for seed in seeds:
                task = f"{key}_s{seed}"
                path = folder/"tasks"/f"{task}.json"
                token = digest([plan,key,seed])
                if path.exists():
                    if not resume:
                        raise FileExistsError(path)
                    doc = read(path)
                    assert doc["token"]==token and doc["checksum"]==digest(doc["record"])
                    print("Reused",task)
                    continue
                print("Starting",stage,task,"D",depth,flush=True)
                cp = folder/"checkpoints"/task
                if cp.exists() and not resume:
                    raise FileExistsError(cp)
                result = one(self.a,m,texts[key],seed,depth,self.settings,cp,token,lookup)
                save(path,dict(token=token,record=result,checksum=digest(result)))
                print("Saved",path,round(result["wall_s"],2),"s",flush=True)
        return folder
