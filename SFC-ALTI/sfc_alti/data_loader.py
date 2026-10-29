import hashlib
import json
from pathlib import Path
import random
import re
from .config import DATASETS
from .io_utils import canonical_hash

ROLES = ["train", "validation", "discovery", "causal_validation", "test"]

def text_hash(text):
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode()).hexdigest()

def fixture_width(config):
    return max(64, *(config[k] for k in ("train_samples", "num_samples", "discovery_samples",
                                        "causal_samples", "sae_validation_samples")))

def fixture_data(config):
    width=fixture_width(config)
    if width > 2000:
        raise ValueError("Fixture mode is bounded to 2000 examples per role")
    limits={"train":config["train_samples"], "validation":max(config["sae_validation_samples"], config["num_samples"]),
            "discovery":config["discovery_samples"], "causal_validation":config["causal_samples"], "test":config["num_samples"]}
    result={}
    for role_idx, role in enumerate(ROLES):
        result[role]=[]
        for i in range(limits[role]):
            label=i%2
            text=f"this movie is {'good' if label else 'bad'} . review number {role_idx*width+i}"
            result[role].append({"sample_id":f"fixture:{role}:{i}", "text":text, "label":label,
                                 "role":role, "text_hash":text_hash(text), "source":"synthetic_fixture"})
    return result

def validate_disjoint(partitions):
    seen={}
    ids=set()
    for role, rows in partitions.items():
        for row in rows:
            if row["role"] != role:
                raise ValueError("Role metadata mismatch")
            if row["sample_id"] in ids:
                raise ValueError(f"Duplicate sample ID: {row['sample_id']}")
            ids.add(row["sample_id"])
            key=text_hash(row["text"])
            if key in seen:
                raise ValueError(f"Duplicate text or split leakage: {seen[key]} -> {role}")
            seen[key]=role
    return {role:len(rows) for role,rows in partitions.items()}

def load_data(config, source_datasets=None):
    if config["backend"]=="fixture":
        result=fixture_data(config)
        validate_disjoint(result)
        return result, {"source":"synthetic_fixture", "research_results":False}
    if config["dataset_files"]:
        result={}
        for role in ROLES:
            rows=[]
            path=Path(config["dataset_files"][role])
            for i,line in enumerate(path.read_text().splitlines()):
                raw=json.loads(line)
                rows.append({"sample_id":f"local:{role}:{i}","role":role,"text":raw["text"],
                             "label":int(raw["label"]),"text_hash":text_hash(raw["text"]),"source":str(path)})
            result[role]=rows
        validate_disjoint(result)
        return cap_partitions(result,config),{"source":"explicit_local_jsonl", "research_results":True}
    from datasets import load_dataset
    spec=DATASETS[config["dataset"]]
    args=[spec["hf_path"]]+([spec["hf_name"]] if spec["hf_name"] else [])
    # Optional already-pinned DatasetDict changes input access only.
    # Default Hub loading and all split/hash/cap rules remain unchanged.
    train=load_dataset(*args, split="train") if source_datasets is None else source_datasets["train"]
    test=load_dataset(*args, split=spec["test_split"]) if source_datasets is None else source_datasets[spec["test_split"]]
    result={role:[] for role in ROLES}
    # Reserve ALL official held-out texts before partitioning the training source.
    heldout={text_hash(row[spec["text_key"]]) for row in test}
    seen=set();dropped=0
    for source, rows in [("heldout",test),("official_train",train)]:
        for index,row in enumerate(rows):
            text=row[spec["text_key"]];key=text_hash(text)
            if key in seen or (source=="official_train" and key in heldout):
                dropped+=1;continue
            if not text.strip():continue
            seen.add(key)
            if source=="heldout":role="test"
            else:
                bucket=int(hashlib.sha256(f"{config['seed']}:{key}".encode()).hexdigest()[:8],16)%100
                role="train" if bucket<70 else "validation" if bucket<80 else "discovery" if bucket<90 else "causal_validation"
            result[role].append({"sample_id":f"{config['dataset']}:{source}:{index}","role":role,
                                 "text":text,"label":int(row['label']),"text_hash":key,
                                 "source":f"{spec['hf_path']}:{spec.get('hf_name')}:{spec['test_split'] if source=='heldout' else 'train'}"})
    for role,rows in result.items():
        rows.sort(key=lambda x:hashlib.sha256(f"{config['seed']}:{x['sample_id']}".encode()).hexdigest())
    result=cap_partitions(result,config)
    validate_disjoint(result)
    return result,{"source":"huggingface", "dataset":spec,"duplicates_dropped":dropped,
                   "train_fingerprint":train._fingerprint,"test_fingerprint":test._fingerprint,"research_results":True}

def cap_partitions(result,config):
    caps={"train":config["train_samples"],"validation":max(config["sae_validation_samples"],config["num_samples"]),
          "discovery":config["discovery_samples"],"causal_validation":config["causal_samples"],"test":config["num_samples"]}
    for role,cap in caps.items():
        if len(result[role])<cap:
            raise ValueError(f"Not enough unique {role} examples: {len(result[role])} < {cap}")
        result[role]=result[role][:cap]
    return result

def add_general_corpus(partitions,config):
    if config["backend"]=="fixture":return partitions,{"general_corpus":"fixture-only software test"}
    corpus=[]
    if config["general_corpus_path"]:
        p=Path(config["general_corpus_path"])
        for line in p.read_text().splitlines():
            raw=json.loads(line);corpus.append(raw["text"])
        source=str(p)
    elif config["general_corpus"]:
        from datasets import load_dataset
        spec=config["general_corpus"]
        if spec["split"]!="train":raise ValueError("General English corpus must use its training split")
        args=[spec["path"]]+([spec.get("name")] if spec.get("name") else [])
        rows=load_dataset(*args,split="train")
        corpus=[row["text"] for row in rows if row["text"].strip()][:spec.get("limit",5000)]
        source=f"{spec['path']}:{spec.get('name')}:train"
    else:
        return partitions,{"general_corpus":None,"training_corpus_note":"comments only; configure general_corpus for combined-corpus experiments"}
    excluded={row["text_hash"] for rows in partitions.values() for row in rows}
    accepted=[]
    for i,text in enumerate(corpus):
        key=text_hash(text)
        if key in excluded or not text.strip():continue
        excluded.add(key)
        accepted.append({"sample_id":f"general_train:{i}","role":"train","text":text,"label":None,
                         "text_hash":key,"source":source})
    partitions={k:list(v) for k,v in partitions.items()}
    partitions["train"].extend(accepted)
    validate_disjoint(partitions)
    return partitions,{"general_corpus":source,"general_training_rows":len(accepted)}

def data_fingerprint(partitions):
    return canonical_hash({role:[(r['sample_id'],r['text_hash'],r['label']) for r in rows]
                           for role,rows in partitions.items()})
