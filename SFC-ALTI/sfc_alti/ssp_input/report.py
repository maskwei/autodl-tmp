"""Paired summaries per cohort. Repeated seeds, draws and prefixes are not independent texts."""
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sfc_alti.ssp_scalability.config import digest,read
from .runner import directory

METRICS = [f"{metric}_{scale}" for scale in ("margin","prob")
           for metric in ("comp","suff","abs_suff")]
CURVES = METRICS+["deleted_margin","kept_margin","deleted_prob","kept_prob"]


def paired(frame,groups,main):
    rows = []
    for key,g in frame.groupby(groups):
        if main not in set(g.method):
            continue
        for metric in METRICS:
            table = g.pivot(index=["text_hash","key","seed"],columns="method",values=metric)
            for baseline in table.columns:
                if baseline==main:
                    continue
                diff = (table[main]-table[baseline]).dropna().groupby(level="text_hash").mean().to_numpy()
                if len(diff)==0:
                    continue
                row = dict(zip(groups,key))
                row.update(method=main,baseline=baseline,metric=metric,delta=diff.mean(),texts=len(diff))
                if len(diff)>=2:
                    rng = np.random.default_rng(42)
                    boot = rng.choice(diff,(2000,len(diff)),replace=True).mean(1)
                    row["lo95"],row["hi95"] = np.percentile(boot,[2.5,97.5])
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(name,stage,depth):
    root = directory(name)
    folder = root/stage/f"d{depth}"
    plan = read(folder/"plan.json")
    fp = read(root/"fingerprint.json")
    assert digest(fp)==plan["signature"] and depth==plan["depth"] and stage==plan["stage"]
    tokens,internal,timing,cache,missing = [],[],[],{},[]
    for key,m in plan["samples"].items():
        for seed in plan["seeds"]:
            path = folder/"tasks"/f"{key}_s{seed}.json"
            if not path.exists():
                missing.append(path.name)
                continue
            doc = read(path)
            rec = doc["record"]
            assert doc["token"]==digest([plan,key,seed]) and digest(rec)==doc["checksum"]
            assert not rec["smoke"] and rec["sample"]==m and rec["seed"]==seed
            meta = dict(cohort=m["cohort"],key=key,sample_id=m["sample_id"],text_hash=m["text_hash"],
                        length=m["length"],seed=seed,depth=depth,target=rec["target"],label=m["label"])
            tokens.extend({**meta,**row} for row in rec["token_rows"])
            internal.extend({**meta,**row} for row in rec["internal_rows"])
            for method,detail in rec["details"].items():
                timing.append(dict(**meta,method=method,**detail))
                if not method.startswith("Random_"):
                    cache.setdefault((key,method),{})[seed] = rec["scores"][method][1:-1]
    if not tokens:
        raise ValueError(f"No complete tasks in {folder}")
    output = folder/"summary"
    output.mkdir(exist_ok=True)
    (output/"pending.txt").write_text("\n".join(missing),encoding="utf8")
    raw = pd.DataFrame(tokens)
    unit = ["cohort","text_hash","key","length","seed","method"]
    group = ["cohort","fill","rank"]
    dims = ["fill","rank"]
    per_k = raw.groupby(unit+dims+["pct","k"],as_index=False)[CURVES].mean()
    aopc = per_k.groupby(unit+dims,as_index=False)[METRICS].mean()
    unique = per_k.drop_duplicates(unit+dims+["k"]).groupby(unit+dims,as_index=False)[METRICS].mean()
    inner = pd.DataFrame(internal)
    feat = inner.groupby(unit+["residual","pct"],as_index=False)[METRICS].mean()
    stability = []
    for (key,method),values in cache.items():
        for i,j in combinations(values,2):
            left,right = (pd.Series(values[s],dtype=float) for s in (i,j))
            rho = left.rank().corr(right.rank()) if min(left.nunique(),right.nunique())>1 else None
            stability.append(dict(key=key,method=method,seed_a=i,seed_b=j,spearman=rho))
    summary = aopc.groupby(group+["method"],as_index=False)[METRICS].mean()
    curves = per_k.groupby(group+["method","pct"],as_index=False)[CURVES].mean()
    tables = dict(interventions=raw,curves=curves,sample_aopc=aopc,unique_k_aopc=unique,
                  mean_aopc=summary,paired_deltas=paired(aopc,group,"SAE_SSP"),
                  feature_interventions=inner,feature_means=feat,
                  feature_deltas=paired(feat,["cohort","residual","pct"],"SAE_SSP"),
                  timing_and_checks=pd.DataFrame(timing),
                  seed_stability=pd.DataFrame(stability,columns=["key","method","seed_a","seed_b","spearman"]))
    for table,df in tables.items():
        df.to_csv(output/f"{table}.csv",index=False)
    primary = curves[(curves["rank"]=="signed")&(curves["fill"]=="mask")]
    for cohort,g in primary.groupby("cohort"):
        fig,axes = plt.subplots(2,2,figsize=(12,8))
        for ax,col in zip(axes.flat,["deleted_prob","kept_prob","deleted_margin","kept_margin"]):
            for method,points in g.groupby("method"):
                ax.plot(points.pct,points[col],marker="o",label=method)
            ax.set(xlabel="Selected content WordPieces (%)",ylabel=col.replace("_"," "))
            ax.grid(alpha=.2)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=4)
        fig.tight_layout(rect=[0,0,1,.91])
        fig.savefig(output/f"{cohort}_deletion_insertion.png",dpi=170)
        plt.close(fig)
    print("Incomplete tasks",missing,"\n",output)
    return summary[(summary["rank"]=="signed")&(summary["fill"]=="mask")]
