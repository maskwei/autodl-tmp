"""All intervention scores come from the unmodified classifier."""
import math
import numpy as np
import torch
from sfc_alti.ssp_feasibility.local_forward import (
    forward_from_hook_to_logits, get_bert_extended_attention_mask)
from .games import batch_for, margin, close


def ranked(scores, absolute=False):
    s = np.asarray(scores,dtype=float)
    if s.ndim!=1 or not np.isfinite(s).all():
        raise ValueError("Invalid token scores")
    return np.argsort(-(np.abs(s[1:-1]) if absolute else s[1:-1]),kind="stable")+1


def budget(n,pct):
    return min(n,max(1,math.ceil(n*pct/100)))


def measures(clean, delete, keep):
    result = {}
    for i,k in enumerate(("margin","prob")):
        gap = float(clean[i]-keep[i])
        result.update({f"comp_{k}":float(clean[i]-delete[i]),f"suff_{k}":gap,
                       f"abs_suff_{k}":abs(gap),f"deleted_{k}":float(delete[i]),
                       f"kept_{k}":float(keep[i])})
    return result


def values(logits,y):
    z = torch.stack((margin(logits,y),logits.softmax(-1)[:,y]),dim=-1)
    if not torch.isfinite(z).all():
        raise FloatingPointError("Invalid intervention output")
    return z.double().cpu().numpy()


@torch.no_grad()
def evaluate_tokens(a,x,cap,scores,ratios,batch_size,fill_ids):
    """Deduplicate identical masks across methods, repeats, ratios and ranking variants."""
    ids = x["input_ids"][0]
    n = ids.numel()-2
    target = cap.target_class
    clean = values(cap.original_logits[None,:],target)[0]
    if any(len(s)!=n+2 for s in scores.values()):
        raise ValueError("Scores not aligned with unpadded input")
    rows = []
    for fill_name,fill in fill_ids.items():
        lookup, inputs, specs = {},[],[]
        def index(masked):
            key = tuple(sorted(masked))
            if key not in lookup:
                z = ids.clone()
                if key:
                    z[list(key)] = fill
                lookup[key] = len(inputs)
                inputs.append(z)
            return lookup[key]
        clean_idx = index([])
        for name,s in scores.items():
            for variant in ("signed","absolute"):
                order = ranked(s,variant=="absolute").tolist()
                for pct in ratios:
                    k = budget(n,pct)
                    specs.append((name,variant,pct,k,index(order[:k]),index(order[k:])))
        out = np.vstack([values(a.model(**batch_for(x,torch.stack(inputs[i:i+batch_size]))).logits,target)
                         for i in range(0,len(inputs),batch_size)])
        close(out[clean_idx],clean,"clean evaluation",1e-4)
        for name,variant,pct,k,di,ki in specs:
            method = "Random" if name.startswith("Random_") else name
            rows.append(dict(method=method,draw=name,rank=variant,fill=fill_name,pct=pct,k=k,
                             **measures(clean,out[di],out[ki])))
    return rows


@torch.no_grad()
def internal(a,x,cap,layer,bundle,phi,ratios,repeats,seed):
    """Independent same-layer feature deletion/retention in both residual contexts."""
    ps = bundle.player_set
    feature = np.flatnonzero(ps.type_codes.cpu().numpy()==0)
    residual = np.flatnonzero(ps.type_codes.cpu().numpy()!=0)
    if not len(feature):
        raise ValueError("Empty feature set")
    order = feature[np.argsort(-phi.numpy()[feature],kind="stable")]
    position = ps.positions.cpu().numpy()
    increments = ps.gather_increments(torch.arange(ps.num_players,device=ps.device),
                                      out_dtype=torch.float64).cpu().numpy()
    base = ps.h_ref.double().cpu().numpy()
    def delta(indices):
        arr = np.zeros_like(base)
        np.add.at(arr,position[indices],increments[indices])
        return arr
    all_feat,err = delta(feature),delta(residual)
    close(base+all_feat+err,ps.h_orig.cpu().numpy(),"SAE full reconstruction",1e-4)
    mask = get_bert_extended_attention_mask(a.model,x["attention_mask"])
    def forward(states):
        h = torch.as_tensor(np.stack(states),device=ps.device,dtype=ps.dtype)
        return values(forward_from_hook_to_logits(a.model,layer,h,mask),cap.target_class)
    rng = np.random.default_rng(seed)
    draws = [order]+[rng.permutation(feature) for _ in range(repeats)]
    rows = []
    for context,offset in (("retained",err),("removed",np.zeros_like(err))):
        origin = base+offset
        full = origin+all_feat
        clean,empty = forward([full,origin])
        if context=="retained":
            close(clean[0],cap.original_margin,"internal original")
        else:
            close(empty[0],cap.reference_margin,"internal reference")
        for pct in ratios:
            k = budget(len(feature),pct)
            for j,permutation in enumerate(draws):
                selected = delta(permutation[:k])
                deleted,kept = forward([full-selected,origin+selected])
                rows.append(dict(residual=context,method="Random" if j else "SAE_SSP",
                                 draw=j,pct=pct,k=k,features=len(feature),residuals=len(residual),
                                 context_margin=float(clean[0]),context_prob=float(clean[1]),
                                 empty_margin=float(empty[0]),**measures(clean,deleted,kept)))
    return rows


def sanity():
    assert ranked([100,-3,1,1,100]).tolist()==[2,3,1]
    assert ranked([100,-3,1,1,100],True).tolist()==[1,2,3]
    assert [budget(3,p) for p in (5,10,20,30,40,50)]==[1,1,1,1,2,2]
    r = measures([2,.8],[1,.5],[3,.9])
    assert r["comp_margin"]==1 and r["suff_margin"]==-1 and r["abs_suff_margin"]==1
