"""Read Note 43 results without creating or modifying anything inside its run."""
from pathlib import Path
import hashlib
import re
import torch
from sfc_alti.ssp_propagation import runner as r
from sfc_alti.ssp_propagation.config import load_ssp2_config
from sfc_alti.ssp_propagation.local_games import build_ssp2_player_bundle
from sfc_alti.ssp_scalability.config import ROOT, OLD, REPS, digest, read, environment
from sfc_alti.ssp_scalability.samples import reviews, tokenizer, encode, subsets
from sfc_alti.ssp_scalability.scheduler import verified, result_path
from sfc_alti.ssp_scalability.checkpoint import Journal
from sfc_alti.ssp_scalability.measurement import measure
from .games import close


def file_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def load(settings):
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("CUDA and enabled assertions required")
    r.configure_strict_determinism(seed=42,device="cuda")
    cfg = load_ssp2_config()
    a = r.load_ssp_assets(fcfg=r.build_phase1_compatible_fcfg(cfg),device="cuda",
                          sae_set=cfg["model"]["sae_set"],layers=list(range(12)))
    hist = read(OLD/"plan.json")
    assert a.model_metadata["weights_sha256"]==hist["model"]
    assert {str(k):v for k,v in a.sae_checkpoint_hashes.items()}==hist["sae"]
    assert len(a.saes)==12 and all(s.k_int==64 for s in a.saes.values())
    src = ROOT/"sfc_alti"
    files = [p for p in src.rglob("*.py") if "__pycache__" not in p.parts and ".ipynb_checkpoints" not in p.parts]
    code = {p.relative_to(src).as_posix():file_hash(p) for p in files}
    upstream = {}
    if settings["alti"]:
        for name in ("src/contributions.py","src/utils_contributions.py"):
            path = Path(settings["alti_root"])/name
            if not path.is_file():
                raise FileNotFoundError(f"Set ALTI_ROOT to the upstream transformer-contributions directory: {path}")
            upstream[name] = file_hash(path)
    fp = dict(settings=settings,model=hist["model"],sae=hist["sae"],environment=environment(),
              code=code,upstream=upstream)
    return a,fp


def historical_panel():
    rows = {}
    for group in ("p2","p4_long8"):
        path = ROOT/"results/ssp_propagation_v2/research"/f"ssp_v2_{group}_k64_ma64_mi32_sa1043_si42_r5"
        items = read(path/"sample_ids.json")["samples"]
        assert len(items)==8
        for i,item in enumerate(items):
            rows[f"{group}_{i}"] = dict(sample_id=item["sample_id"],text_hash=item["text_sha256"],
                                        length=item["valid_token_length"],label=item["label"],cohort=group)
    for i,item in enumerate(read(OLD/"plan.json")["samples"][2:]):
        rows[f"imdb_{i}"] = {**item,"cohort":"imdb"}
    if len(rows)!=20 or any(len({m[k] for m in rows.values()})!=20 for k in ("sample_id","text_hash")):
        raise ValueError("P2/P4/IMDB duplicates or missing rows")
    return rows


def resolve(a,rows,jsonl=None):
    texts = {}
    pool = {x["sample_id"]:x for x in a.dev_rows}
    wanted = {m["text_hash"]:m for m in rows.values() if m["sample_id"].startswith("imdb:")}
    if wanted:
        for row in reviews(jsonl):
            h = r.text_hash(row["text"])
            if h in wanted:
                pool[wanted.pop(h)["sample_id"]] = row
            if not wanted:
                break
    if wanted:
        raise ValueError(f"Missing IMDB train reviews: {list(wanted)}")
    tok = tokenizer(a)
    for key,m in rows.items():
        row = pool[m["sample_id"]]
        text,n = row["text"],m["length"]
        assert r.text_hash(text)==m["text_hash"] and int(row["label"])==m["label"]
        ids = tok.encode(text,truncation=False)
        if "token_hash" not in m:
            if len(ids)!=n:
                raise ValueError(f"{key} truncated or changed")
            m.update(group="history",key=key,target=n,original_length=n,
                     token_hash=digest(ids),subsets=m.get("subsets",subsets(n)),
                     reference_hash=digest([ids[0]]+[tok.mask_token_id]*(n-2)+[ids[-1]]))
        assert len(ids)==m["original_length"] and n<=len(ids)
        encode(a,m,text)
        texts[key] = text
    return texts


def existing(root,fp,keys,stage,seeds,depth):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",root.name):
        raise ValueError("Bad source directory")
    old = read(root/"fingerprints.json")
    plan = read(root/"plan.json")
    samples = read(root/"samples.json")["samples"]
    assert digest([digest(old),samples,plan["jobs"]])==plan["token"]
    for field in ("model","sae"):
        assert old[field]==fp[field],field
    if any(fp["code"].get(p)!=h for p,h in old["code"].items()):
        raise ValueError("43 source hash mismatch. Restore the source code used for 43.")
    assert old["protocol"]["formula"]=="41-raw-Full-k64-mask"
    rows = {k:{**samples[k],"cohort":f"43_{stage}"} for k in keys}
    lookup = {}
    for key in keys:
        for seed in seeds:
            for rep in REPS:
                job, = [j for j in plan["jobs"] if (j["stage"],j["key"],j["rep"],j["seed_index"])==
                        (stage,key,rep,seed) and depth in j["depths"] and j["mode"]=="full"]
                path = result_path(root,job,depth)
                record = verified(path,plan["token"])
                cp = root/"checkpoints"/job["name"]
                if not record or record["status"]!="complete" or not (cp/f"layer{12-depth}.pt").is_file():
                    raise RuntimeError(f"Waiting for complete Note 43 record and feature checkpoint: {path}, {cp}")
                assert record["name"]==job["name"] and record["depth"]==depth
                assert record["rep"]==rep and record["seed_index"]==seed
                assert all(s["requested"]==(64 if s["layer"]==11 else 32) for s in record["layers"])
                assert all(record[k]==rows[key][k] for k in ("sample_id","text_hash","token_hash","reference_hash"))
                lookup[key,seed,rep] = (cp,digest([plan["token"],job]),record)
    hashes = {f"{key}_s{seed}_{rep}":digest(record) for (key,seed,rep),(_,_,record) in lookup.items()}
    return rows,lookup,dict(token=plan["token"],records=hashes,environment=old["environment"],
                            same_environment=fp["environment"]==old["environment"])


def fresh(a,m,text,rep,seed,depth,root,token,smoke=False):
    from sfc_alti.ssp_scalability.config import Config
    records = []
    measure(a,m,text,rep,depth,seed,Config(),dict(shared=False),records.append,
            root=root,token=token,mode="smoke" if smoke else "full")
    return root,token,records[-1]


@torch.no_grad()
def restore(a,cap,m,rep,layer,source):
    cp,token,rec = source
    saved = Journal(cp,token).load(f"layer{layer}")
    if not saved or saved["step"]!=rec["layers"][-1]:
        raise ValueError(f"Record and layer checkpoint differ at {cp}")
    step,phi = saved["step"],saved["phi"]
    assert step["layer"]==layer and rec["target_class"]==cap.target_class
    assert rec["rep"]==rep and rec["depth"]==12-layer
    assert hashlib.sha256(phi.numpy().tobytes()).hexdigest()==step["phi_hash"]
    assert step["completed"]==step["requested"] and torch.isfinite(phi).all()
    n = m["length"]
    bundle = build_ssp2_player_bundle(rep,layer,False,cap.h_orig[layer],cap.h_ref[layer],
                                      range(n),sae=a.saes[layer] if rep=="SAE" else None,sep_position=n-1)
    ps = bundle.player_set
    assert step["manifest"]==bundle.player_manifest_hash and len(phi)==ps.num_players
    for key,arr in (("positions",ps.positions),("feature_ids",ps.feature_ids),("types",ps.type_codes)):
        assert torch.equal(saved[key],arr.cpu())
    close(float(phi.sum()),cap.delta_margin,"source conservation")
    return bundle,phi,rec["seconds"],step["phi_hash"]
