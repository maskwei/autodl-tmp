#!/usr/bin/env python3
"""SST-2 Test1000 with one SSP candidate and paired baselines. Restart to resume."""
import argparse
import fcntl
import gc
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sfc_alti.ssp_fast import pipeline, report
from sfc_alti.ssp_fast.config import FastConfig, file_hash, load_assets
from sfc_alti.ssp_fast.stages import checked, store
from sfc_alti.ssp_scalability.config import digest, freeze, save

METHOD = "M2_B512_GRAD_COMP"
BASELINES = ("AttnLRP_full_mask__margin", "AttnLRP_NoSAE", "IG", "Gradient_x_Input", "ALTI")
DRAWS = (*BASELINES, *(f"Random_{i}" for i in range(10)))
METHODS = (METHOD, *BASELINES, "Random")
CFG = FastConfig(name="explore_m2_b512_grad_comp_paired_v4", test_seed=0,
                 include_alti=True, include_historical_attnlrp=True)
OUT = CFG.out


def job_seed(row, job):
    # Only Random uses this argument in the baseline bundle. Avoid repeating
    # the same ten rankings for every sentence of a given length.
    return CFG.test_seed if job == METHOD else CFG.test_seed + row["original_index"]


def compute(assets, row, job):
    start = time.monotonic()
    batch = CFG.batch
    while True:
        try:
            result = pipeline.one(assets, CFG, row, job, job_seed(row, job), batch, pilot=False)
            return dict(result, actual_batch=batch, elapsed_s=time.monotonic()-start)
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            save(OUT/"failures"/f"oom_{time.time_ns()}.json",
                 dict(sample_id=row["sample_id"], batch=batch, retry_batch=batch//2))
            batch //= 2
            print(f"CUDA OOM on {row['sample_id']}, retry batch={batch}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def validate(record, row, job):
    names = {METHOD} if job == METHOD else set(DRAWS)
    if (record["method"] != job or record["seed"] != job_seed(row, job) or record["sample"] != row
            or set(record["scores"]) != names or set(record["official"]["metrics"]) != names
            or set(record["official"]["curves"]) != names
            or record["official"]["sample_id"] != row["sample_id"]):
        raise ValueError(f"Wrong checkpoint for {job} on {row['sample_id']}")
    if job == "baselines":
        return
    layers = record["layers"]
    if ([z["layer"] for z in layers] != list(reversed(range(12)))
            or layers[0]["permutations"] != 64
            or any(z["name"] != METHOD or z["sampled"] != 512 for z in layers[1:])):
        raise ValueError(f"Unexpected run protocol for {row['sample_id']}")


def task(assets, row, job, run_key):
    i = row["original_index"]
    path = OUT/"tasks"/job/f"{i:04d}.json"
    key = digest([run_key, i, job])
    if path.exists():
        record = checked(path, key)
        validate(record, row, job)
        return record, 0.
    start = time.monotonic()
    print(f"Processing {row['sample_id']} length={row['length']} {job}", flush=True)
    record = compute(assets, row, job)
    validate(record, row, job)
    for layer in record["layers"]:
        if layer.get("extended_retry"):
            print(f"Extended precision {row['sample_id']} L{layer['layer']} "
                  f"gap={layer['initial_gap']:.6g} -> {layer['measured_gap']:.6g}", flush=True)
    store(path, key, record)
    return record, time.monotonic()-start


def publish(done, total, status, elapsed, rejected, failed=None):
    n = len(done)
    means = {m:report.avg([x[m] for x in done]) for m in METHODS} if n else {}
    remaining = total-n-len(rejected)
    eta = sum(elapsed)/len(elapsed)*remaining/3600 if len(elapsed)>=20 else None
    table = [dict(method=m, n=n, **scores,
                  delta_comp=means[METHOD]["official_comp"]-scores["official_comp"],
                  delta_suff=means[METHOD]["official_suff"]-scores["official_suff"])
             for m,scores in means.items()]
    summary = dict(status=status, exploratory=True, method=METHOD, seed=CFG.test_seed,
                   requested=1000, eligible=total, skipped_length=1000-total,
                   completed=n, remaining=remaining, failed_sample=failed,
                   rejected=len(rejected), rejected_ids=[r["sample_id"] for r in rejected],
                   paired_only=True,
                   session_compute_s=sum(elapsed), eta_hours=eta, means=means)
    report.csv_file(OUT/"comparison.csv", table)
    report.csv_file(OUT/"rejected.csv", rejected)
    save(OUT/"summary.json", summary)
    print(f"{status} paired={n}/{total} rejected={len(rejected)} remaining={remaining}", flush=True)
    if n:
        suffix = "" if eta is None else f" ETA ~{eta:.2f} h"
        print(f"{status} {n}/{total}{suffix}", flush=True)
        for m, scores in means.items():
            print(f"{m:26s} Comp={scores['official_comp']:.6f} "
                  f"Suff={scores['official_suff']:.6f}", flush=True)


def run():
    print(f"Exploratory SST-2 Test1000 {METHOD} -> {OUT}", flush=True)
    assets, fp = load_assets(CFG)
    rows = pipeline.panel(assets, "test", CFG.test_seed)
    manifest = dict(method=METHOD, baselines=DRAWS, seed=CFG.test_seed, script=file_hash(__file__),
                    assets=digest(fp), split="test", exploratory=True, rows=rows)
    freeze(OUT/"exploration.json", manifest)
    run_key = digest(manifest)
    done, records, elapsed, rejected = [], [], [], []
    for row in rows:
        bad = OUT/"rejected"/f"{row['original_index']:04d}.json"
        key = digest([run_key, row["original_index"], "rejected"])
        try:
            if bad.exists():
                rejected.append(checked(bad, key))
                continue
            start = time.monotonic()
            try:
                primary, t1 = task(assets, row, METHOD, run_key)
            except (FloatingPointError, AssertionError, ValueError) as exc:
                msg = str(exc)
                if not isinstance(exc, FloatingPointError) and not any(
                        s in msg for s in ("input endpoints", "permutation conservation",
                                           "Inconsistent residual endpoints")):
                    raise
                cause = msg.splitlines()[0] if msg.strip() else type(exc).__name__
                issue = dict(sample_id=row["sample_id"], length=row["length"],
                             reason=cause, elapsed_s=time.monotonic()-start,
                             traceback=traceback.format_exc())
                store(bad, key, issue)
                rejected.append(issue)
                elapsed.append(issue["elapsed_s"])
                print(f"REJECTED {row['sample_id']} {cause} see {bad}", flush=True)
                publish(done, len(rows), "partial", elapsed, rejected)
                continue
            base, t2 = task(assets, row, "baselines", run_key)
            if primary["target"] != base["target"] or abs(primary["probability"]-base["probability"]) > 1e-5:
                raise ValueError("Unmatched original predictions")
            item = {**report.flat(primary), **report.flat(base)}
            if set(item) != set(METHODS):
                raise ValueError("Incomplete paired metrics")
            records.extend((primary, base))
            if t1+t2:
                elapsed.append(t1+t2)
        except (Exception, KeyboardInterrupt):
            save(OUT/"failures"/f"{row['original_index']:04d}_{time.time_ns()}.json",
                 dict(sample_id=row["sample_id"], error=traceback.format_exc()))
            publish(done, len(rows), "stopped", elapsed, rejected, row["sample_id"])
            raise
        done.append(item)
        if len(done) < len(rows) and (len(done) == 1 or len(done) % 20 == 0):
            publish(done, len(rows), "partial", elapsed, rejected)
    if records:
        report.paired(records, METHOD, OUT, CFG.bootstrap)
    publish(done, len(rows), "finished_with_rejections" if rejected else "complete", elapsed, rejected)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This experiment is already running.")
        run()
