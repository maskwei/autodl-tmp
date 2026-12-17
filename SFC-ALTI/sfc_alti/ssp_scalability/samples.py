"""Hash-checked Note 41 replay, exact WordPiece prefixes and disjoint natural reviews."""
import os
import json
import random
from collections import defaultdict
import torch
from sfc_alti.ssp_propagation import runner as r
from .config import GRID, MAIN, OLD, REPS, digest, freeze, read


def reviews(jsonl):
    if jsonl:
        with open(jsonl, encoding="utf8") as f:
            for line in f:
                yield json.loads(line)
    else:
        from datasets import load_dataset, load_from_disk
        disk = os.environ.get("SSP_IMDB_DISK")
        if disk:
            data = load_from_disk(disk)
            yield from data["train"] if "train" in getattr(data, "keys", ()) else data
        else:
            yield from load_dataset("imdb", split="train")


def tokenizer(a):
    return getattr(a.tokenizer, "tokenizer", a.tokenizer)


def encode(a, sample, text):
    tok = tokenizer(a)
    n = sample["length"]
    if n > min(a.model.config.max_position_embeddings, tok.model_max_length):
        raise ValueError(f"Unsupported length {n}")
    if sample["group"] == "history":
        x = r.encode_single_row(a.tokenizer, dict(text=text), dict(a.base_cfg), a.device)
    else:
        ids = tok.encode(text, add_special_tokens=False, truncation=False)
        ids = [tok.cls_token_id] + ids[:n-2] + [tok.sep_token_id]
        t = torch.tensor([ids], device=a.device)
        x = dict(input_ids=t, attention_mask=torch.ones_like(t), token_type_ids=torch.zeros_like(t))
    ref, _ = r._single_mask_reference(x, a.tokenizer)
    assert x["attention_mask"].all() and x["input_ids"].shape == (1, n)
    assert digest(x["input_ids"][0].tolist()) == sample["token_hash"]
    assert digest(ref["input_ids"][0].tolist()) == sample["reference_hash"]
    return x, ref


def subsets(n):
    rng = random.Random(42 + n)
    return [sorted(rng.sample(range(1,n-1), max(1,round((n-2)*frac))))
            for frac in (.05,.1,.2,.4) for _ in range(8)]


def prepare(cfg, a, old, jsonl=None):
    tok = tokenizer(a)
    samples, texts = {}, {}
    frozen = old["samples"]
    assert [frozen[i]["length"] for i in (0,4,5)] == [29,103,105]
    needed = {frozen[i]["text_hash"]: i for i in (4,5)}
    rows = {0: next(x for x in a.dev_rows if x["sample_id"] == frozen[0]["sample_id"])}
    excluded = {x["text_hash"] for x in frozen}
    pool = []
    for i, row in enumerate(reviews(jsonl)):
        h = r.text_hash(row["text"])
        if h in needed and int(row["label"]) == frozen[needed[h]]["label"]:
            idx = needed.pop(h)
            rows[idx] = dict(row, current_index=i)
        elif h not in excluded:
            excluded.add(h)
            pool.append((i, row, h))
    if needed:
        raise ValueError(f"Missing frozen IMDB train texts {needed}")

    def add(key, group, row, sid, n, target, cuts):
        ids = tok.encode(row["text"], truncation=False)
        assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
        assert len(ids) >= n and (group == "prefix" or len(ids) == n)
        ids_n = ids[:n-1] + [ids[-1]]
        ref = [ids[0]] + [tok.mask_token_id]*(n-2) + [ids[-1]]
        assert cuts and all(s and min(s)>=0 and max(s)<n and len(s)==len(set(s)) for s in cuts)
        samples[key] = dict(key=key, group=group, sample_id=sid, text_hash=r.text_hash(row["text"]),
                            length=n, target=target, original_length=len(ids), label=int(row["label"]),
                            token_hash=digest(ids_n), reference_hash=digest(ref), subsets=cuts)
        texts[key] = row["text"]

    for i in (0,4,5):
        m, row = frozen[i], rows[i]
        assert r.text_hash(row["text"]) == m["text_hash"] and int(row["label"]) == m["label"]
        if i and m["sample_id"] != f'imdb:train:{row["current_index"]}':
            print("IMDB reordered, recovered by text hash + label", m["sample_id"], row["current_index"])
        for rep in REPS:
            task = read(OLD / f"s0_d4_{i}_{rep}.json")
            assert all(task[k] == m[k] for k in ("sample_id","text_hash","length","label","subsets"))
            assert (task["depth"],task["seed_index"],task["rep"]) == (4,0,rep)
        key = f"h{i}"
        add(key, "history", row, m["sample_id"], m["length"], m["length"], m["subsets"])
        encode(a, samples[key], texts[key])

    random.Random(42).shuffle(pool)
    counts = defaultdict(int)
    for i, row, h in pool:
        label = int(row["label"])
        assert label in (0,1)
        n = len(tok.encode(row["text"], truncation=False))
        sid = f"imdb:train:{i}"
        if n >= 512 and counts[0,label] < 3:
            j = counts[0,0] + counts[0,1]
            for size in GRID:
                add(f"p{j}_{size}", "prefix", row, sid, size, size, subsets(size))
            counts[0,label] += 1
        else:
            for size in MAIN:
                lo, hi = (504,512) if size == 512 else (size-4,size+4)
                if lo <= n <= hi and counts[size,label] < 2:
                    add(f"n{size}_{label}_{counts[size,label]}", "natural", row, sid,n,size,subsets(n))
                    counts[size,label] += 1
                    break
        if sum(counts.values()) == 30:
            break
    missing = {f"{s}_{l}": (3 if s==0 else 2)-counts[s,l] for s in (0,*MAIN) for l in (0,1)
               if counts[s,l] < (3 if s==0 else 2)}
    if missing:
        print("Missing sample counts (0 denotes prefix cohort)", missing)
    freeze(cfg.out/"samples.json", dict(samples=samples, missing=missing))
    return samples, texts
