"""Budget inference on the frozen grid, including unknown observations."""
from itertools import product
from collections import defaultdict
import numpy as np
import pandas as pd
from .config import REPS, read, save, digest
from .scheduler import result_path, verified
from .probe import predict, estimate


def on_time(row,b):
    if row["status"]=="complete":
        return int(row["seconds"]<=b)
    if row["status"] in ("oom","invalid"):
        return 0
    if row["status"]=="interrupted" and row["progress"]["lower_s"]>=b:
        return 0
    return None


def bounds(d,s):
    options = list(product(*[(0,1) if v is None else (v,) for v in (d,s)]))
    label = {(0,0):"neither",(1,0):"Dense",(0,1):"SAE",(1,1):"both"}
    row = dict(category=label.get((d,s),"unknown"))
    for metric,f in (("Dense",lambda x,y:x),("SAE",lambda x,y:y),
                     ("gain",lambda x,y:y*(1-x)),("net",lambda x,y:y-x)):
        vals = [f(*z) for z in options]
        row[metric+"_lo"],row[metric+"_hi"] = min(vals),max(vals)
    return row


def coverage(matrix,keys):
    columns = [c for c in matrix if c.endswith(("_lo","_hi"))]
    rows = []
    for key,g in matrix.groupby(keys):
        row = dict(zip(keys,key))
        row.update(g[columns].mean().to_dict(),tasks=len(g),unknown=int((g.category=="unknown").sum()))
        row["expansion"] = row["gain_lo"]/row["Dense_lo"] if not row["unknown"] and row["Dense_lo"] else None
        row["expansion_lo"] = row["gain_lo"]/row["Dense_hi"] if row["Dense_lo"] else None
        row["expansion_hi"] = row["gain_hi"]/row["Dense_lo"] if row["Dense_lo"] else None
        rows.append(row)
    return pd.DataFrame(rows)


def paired_stats(df):
    rows = []
    for key,g in df.groupby(["stage","target","depth"]):
        for metric in ("speedup","saved_s","players_ratio","states_ratio"):
            data = g[metric]
            q1,med,q3 = data.quantile([.25,.5,.75])
            row = dict(stage=key[0],target=key[1],depth=key[2],metric=metric,
                       pairs=len(g),q1=q1,median=med,q3=q3,comments=g.text_hash.nunique())
            groups = [x[metric].to_numpy() for _,x in g.groupby("text_hash")]
            if key[0] in ("formal","natural") and len(groups)>1:
                rng = np.random.default_rng(42)
                draws = rng.integers(len(groups),size=(2000,len(groups)))
                boot = [np.median(np.concatenate([groups[i] for i in ids])) for ids in draws]
                row["ci_low"],row["ci_high"] = np.percentile(boot,[2.5,97.5])
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(cfg):
    out = cfg.out
    plan = read(out/"plan.json")
    token = plan["token"]
    expected = digest([digest(read(out/"fingerprints.json")),read(out/"samples.json")["samples"],plan["jobs"]])
    if token != expected:
        raise ValueError("Changed protocol, plan or samples")
    tasks,layers,pending,profiles,probes = [],[],[],[],[]
    pairs = defaultdict(dict)
    forecasts = {}
    for j in plan["jobs"]:
        for depth in j["depths"]:
            doc = verified(result_path(out,j,depth),token)
            row = {**j,"depth":depth,"status":"pending"}
            if doc:
                assert doc["name"]==j["name"] and doc["depth"]==depth
                row.update(doc)
            meta = {k:v for k,v in row.items() if not isinstance(v,(dict,list))}
            if row["status"]!="complete":
                meta["lower_s"] = row.get("progress",{}).get("lower_s")
                pending.append(meta)
            else:
                steps = row["layers"]
                for field in ("players","states","retries"):
                    meta[field] = sum(s[field] for s in steps)
                meta["min_batch"] = min(s["batch"] for s in steps)
                for s in steps:
                    info = {**meta,**{k:v for k,v in s.items() if not isinstance(v,list)}}
                    info["states_per_s"] = s["states"]/s["sampling_s"]
                    if j["mode"]=="profile":
                        info["projection_decode_s"] = s["scalar_s"]-s["encoding_s"]-s["topk_s"]
                        info["other_s"] = s["layer_s"]-sum(s[k] for k in (
                            "player_s","construction_s","aggregation_s","transformer_s","scalar_s"))
                        profiles.append(info)
                    elif j["mode"]=="full":
                        layers.append(info)
                if j["mode"]=="probe":
                    for p in predict(row):
                        probes.append(p)
                        forecasts[p["length"],p["depth"],p["rep"]] = p
            if j["mode"]!="full":
                continue
            tasks.append(meta)
            pairs[j["stage"],j["key"],j["target"],j["length"],depth,j["seed_index"]][j["rep"]] = (
                {**meta,"progress":row.get("progress",{})})
    for item in pending:
        item["estimated_s"] = estimate(item,forecasts)
    comparison, matrix, errors = [],[],[]
    for (stage,key,target,n,d,seed),pair in pairs.items():
        base = dict(stage=stage,key=key,target=target,length=n,depth=d,seed_index=seed)
        x,y = (pair[m] for m in REPS)
        row = dict(**base,dense_status=x["status"],sae_status=y["status"])
        if x["status"]==y["status"]=="complete":
            assert x["token_hash"]==y["token_hash"] and x["target_class"]==y["target_class"]
            assert x["reference_hash"]==y["reference_hash"]
            speed = x["seconds"]/y["seconds"]
            rc = x["states"]/y["states"]
            row.update(text_hash=x["text_hash"],speedup=speed,saved_s=x["seconds"]-y["seconds"],
                       players_ratio=x["players"]/y["players"],states_ratio=rc,
                       compression_efficiency=speed/rc,dense_s=x["seconds"],sae_s=y["seconds"],
                       common_batch=min(x["min_batch"],y["min_batch"]),
                       same_fixed_batch=x["retries"]==y["retries"]==0)
        elif x["status"]=="interrupted" and y["status"]=="complete":
            row["speedup_lower"] = x["progress"]["lower_s"]/y["seconds"]
        comparison.append(row)
        for b in cfg.budgets:
            matrix.append(dict(**base,budget=b,**bounds(on_time(x,b),on_time(y,b))))
        for m,t in pair.items():
            p = forecasts.get((n,d,m))
            if p and t["status"]=="complete" and key==p["key"]:
                errors.append({**base,**p,"actual_s":t["seconds"],
                               "relative_error":abs(p["predicted_s"]/t["seconds"]-1)})
    mat = pd.DataFrame(matrix)
    cov = coverage(mat,["stage","budget"])
    grid = coverage(mat,["stage","budget","target","depth"])
    limits = []
    for m in REPS:
        ok = mat[mat[m+"_lo"]==1]
        for axis,value in (("depth","length"),("length","depth")):
            for (stage,b,v),g in ok.groupby(["stage","budget",axis]):
                limits.append(dict(stage=stage,budget=b,rep=m,axis=axis,at=v,
                                   max_observed=g[value].max()))
    paired = pd.DataFrame(comparison)
    both = paired[(paired.dense_status=="complete") & (paired.sae_status=="complete")]
    growth = []
    for (stage,d,rep),g in pd.DataFrame(tasks).query("status=='complete'").groupby(["stage","depth","rep"]):
        med = g.groupby("length").seconds.median()
        if len(med)>=3:
            beta,alpha = np.polyfit(np.log(med.index.to_numpy()),np.log(med.to_numpy()),1)
            growth.append(dict(stage=stage,depth=d,rep=rep,alpha=alpha,beta=beta,lengths=len(med)))
    refine = bool(errors and np.median([e["relative_error"] for e in errors])>.30)
    common = both[both["same_fixed_batch"]==True] if len(both) else both
    rerun = both[both["same_fixed_batch"]==False] if len(both) else both
    tables = dict(tasks=tasks,layers=layers,paired_comparisons=paired,runtime_predictions=probes,
                  common_batch_pairs=common,common_batch_rerun=rerun,
                  prediction_errors=errors,budget_coverage=cov,feasibility_matrix=mat,
                  grid_coverage=grid,observed_limits=limits,bottleneck=profiles,pending_tasks=pending,
                  paired_stats=paired_stats(both),growth=growth)
    directory = out/"summary"
    directory.mkdir(exist_ok=True)
    save(directory/"recommendation.json",dict(refine=refine,primary=cfg.primary))
    headers = {
        "runtime_predictions":["key","length","depth","rep","predicted_s","low_s","high_s","gpu_hours"],
        "prediction_errors":["stage","key","rep","depth","predicted_s","actual_s","relative_error"],
        "observed_limits":["stage","budget","rep","axis","at","max_observed"],
        "growth":["stage","depth","rep","alpha","beta","lengths"],
        "paired_stats":["stage","target","depth","metric","pairs","median","q1","q3"],
        "pending_tasks":["name","stage","status","depth","estimated_s"],
    }
    for name,rows in tables.items():
        df = pd.DataFrame(rows)
        if not len(df.columns):
            df = pd.DataFrame(columns=headers.get(name,["stage","name","depth","layer","rep"]))
        tables[name] = df
        df.to_csv(directory/f"{name}.csv",index=False)
    return tables
