"""CPU-only aggregation. Average seeds/draws within sentence before pairing."""
from collections import defaultdict
import csv
import numpy as np
from .estimators import comparison_metrics


def avg(rows):
    return {k:float(np.mean([x[k] for x in rows])) for k in rows[0]}


def flat(record):
    data = defaultdict(list)
    for name, metrics in record["official"]["metrics"].items():
        mask = [x for x in record["mask"] if x["rank"]=="signed" and x["draw"]==name]
        if len(mask)!=6:
            raise ValueError("Incomplete Note 44 evaluation")
        row = {f"official_{k}":v for k,v in metrics.items()}
        for k in ("comp_margin","suff_margin","abs_suff_margin","comp_prob","suff_prob","abs_suff_prob"):
            row["mask_"+k] = float(np.mean([x[k] for x in mask]))
        data["Random" if name.startswith("Random_") else name].append(row)
    return {k:avg(v) for k,v in data.items()}


def csv_file(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def paired(records, primary, out, reps):
    groups, lengths, targets = defaultdict(list), {}, {}
    timings, layers, curves = [], [], []
    for r in records:
        sid = r["sample"]["sample_id"]
        identity = (r["sample"]["token_hash"],r["target"])
        if targets.setdefault(sid,identity)!=identity:
            raise ValueError("Unpaired predictions")
        lengths[sid] = r["sample"]["length"]
        base = dict(sample_id=sid,seed=r["seed"],method=r["method"],length=lengths[sid])
        timings.append({**base, **{k:r[k] for k in ("main_s","attribution_s","wall_s","peak_mb")}})
        layers.extend({**base,**z} for z in r["layers"])
        for name, row in flat(r).items():
            groups[name,sid].append(row)
        for name, cv in r["official"]["curves"].items():
            for i,pct in enumerate((0,1,5,10,20,50)):
                curves.append({**base,"method":name,"pct":pct,"comp_probability":cv["comp"][i],
                               "suff_probability":cv["suff"][i]})
    table = {k:avg(v) for k,v in groups.items()}
    csv_file(out/"per_sentence.csv",[dict(method=k,sample_id=s,length=lengths[s],**v) for (k,s),v in table.items()])
    csv_file(out/"timing.csv",timings)
    csv_file(out/"layers.csv",layers)
    csv_file(out/"internal.csv",[{**z,"sample_id":r["sample"]["sample_id"],"seed":r["seed"],
                                  "estimator":r["method"]} for r in records for z in r["internal"]])
    csv_file(out/"official_curves.csv",curves)
    csv_file(out/"mask_curves.csv",[{**z,"sample_id":r["sample"]["sample_id"],"seed":r["seed"]}
                                      for r in records for z in r["mask"]])
    stats = []
    for name in sorted({k for k,s in table}):
        for group,lo,hi in (("all",0,200),("short",0,16),("medium",17,32),("long",33,200)):
            ids = sorted(s for s,n in lengths.items() if lo<=n<=hi and (name,s) in table and (primary,s) in table)
            if not ids:
                continue
            keys = list(table[name,ids[0]])
            def matrix(m):
                return np.array([[table[m,s][k] for k in keys] for s in ids])
            x, y = matrix(primary), matrix(name)
            rng = np.random.default_rng(42)
            boot = np.vstack([(x-y)[rng.integers(len(ids),size=(min(64,reps-i),len(ids)))].mean(1)
                              for i in range(0,reps,64)])
            for i,k in enumerate(keys):
                low, high = np.percentile(boot[:,i],[2.5,97.5])
                stats.append(dict(primary=primary,baseline=name,group=group,n=len(ids),metric=k,
                                  mean=float(x[:,i].mean()), baseline_mean=float(y[:,i].mean()),
                                  difference=float((x-y)[:,i].mean()), low=float(low),high=float(high)))
    csv_file(out/"paired.csv",stats)
    return stats


def comparison(records, candidate):
    refs = {}
    for r in records:
        if r["method"]=="M0_P32":
            refs.setdefault(r["sample"]["sample_id"],r)
    pairs = []
    for r in records:
        name, sid = r["method"], r["sample"]["sample_id"]
        if name not in (candidate,"M0_P32") or sid not in refs or refs[sid] is r:
            continue
        ref = refs[sid]
        x,y = np.array(r["scores"][name][1:-1]),np.array(ref["scores"]["M0_P32"][1:-1])
        metrics = comparison_metrics(x,y)
        for p in (10,20):
            k = max(1,int(np.ceil(len(x)*p/100)))
            a,b = (set(np.argsort(-z,kind="stable")[:k]) for z in (x,y))
            metrics[f"signed_top{p}"] = len(a&b)/k
        f,g = flat(r)[name],flat(ref)["M0_P32"]
        pairs.append(dict(sid=sid, method=name, seed=r["seed"], **metrics,
                          comp=abs(f["official_comp"]-g["official_comp"]),
                          suff=abs(f["official_suff"]-g["official_suff"])))
    return pairs


def forecast(records, candidate, test, cold):
    # Piecewise linear interpolation with clamped tails; no test predictions or labels.
    result = {}
    for name in (candidate,"baselines"):
        data = defaultdict(list)
        peaks = []
        for r in records:
            if r["method"]==name:
                data[r["sample"]["length"]].append(r["main_s"]+r.get("retry_s",0))
                peaks.append(r["peak_mb"])
        if not data:
            raise ValueError(name)
        obs = np.concatenate(list(data.values()))
        lengths = sorted(data)
        pred = np.interp([m["length"] for m in test],lengths,[np.mean(data[k]) for k in lengths])
        result[name] = dict(mean=float(obs.mean()),p50=float(np.median(obs)),p90=float(np.percentile(obs,90)),
                            peak_mb=max(peaks),length_range=[min(data),max(data)],estimated_s=float(pred.sum()))
    result["cold_s"] = cold
    result["hours"] = (cold+result[candidate]["estimated_s"]+result["baselines"]["estimated_s"])/3600
    return result
