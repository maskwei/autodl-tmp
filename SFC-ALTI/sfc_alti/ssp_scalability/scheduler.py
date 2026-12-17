"""Explicit stage selection, immutable paired grid and server-only validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import traceback
import numpy as np
import torch
from .config import GRID, MAIN, DEPTHS, REPS, OLD, read, save, freeze, digest
from .measurement import measure, InterruptedTest, Exhausted
from .probe import predict, estimate


def plan(cfg, samples):
    jobs = []
    def pair(stage,key,d,priority,mode="full",seed=0):
        if key not in samples:
            return
        s = samples[key]
        order = REPS if (len(jobs)//2)%2==0 else REPS[::-1]
        for rep in order:
            name = f"{stage}_{key}_s{seed}_{rep}"
            depths = [v for v in DEPTHS if v<=d] if cfg.shared and stage in ("depth","formal","natural") else [d]
            jobs.append(dict(name=name, stage=stage, key=key, depth=d, depths=depths,
                             rep=rep, seed_index=seed, mode=mode, length=s["length"],
                             target=s["target"], priority=priority))
    for i in (4,5):
        pair("replay",f"h{i}",4,0)
    for n in (128,192,256,384,512,64,32,96,160,320,448):
        pair("probe",f"p0_{n}",3,0,"probe")
        pair("refine",f"p0_{n}",5,0,"probe")
    for seed in cfg.seeds:
        for n in GRID:
            pair("length",f"p0_{n}",4,{64:1,128:1,192:2,256:2,384:6,512:6}.get(n,7),seed=seed)
        for n in MAIN:
            pair("depth",f"p0_{n}",12,{64:3,128:3,256:5}.get(n,6),seed=seed)
        for key,s in samples.items():
            if s["group"]=="prefix" and s["target"] in MAIN:
                pair("formal",key,12,7,seed=seed)
            if s["group"]=="natural":
                pair("natural",key,12,7,seed=seed)
    for n in (64,128,256,512):
        pair("profile",f"p0_{n}",6 if n==128 else 3,8,"profile")
    return sorted(jobs,key=lambda j:j["priority"])


def folder(job):
    return {"probe":"probes","profile":"profiles"}.get(job["mode"],
            "replay" if job["stage"]=="replay" else "tasks")


def result_path(out, job, d):
    return out/folder(job)/f'{job["name"]}_d{d}.json'


def verified(path, token):
    if not path.exists():
        return None
    obj = read(path)
    if obj["token"] != token or digest(obj["record"]) != obj["checksum"]:
        raise ValueError(f"Invalid record {path}")
    rec = obj["record"]
    if rec["status"]=="complete":
        assert len(rec["layers"])==rec["depth"]
        assert all(x["completed"]==x["requested"] and x["endpoint_error"]<=1e-3
                   and x["conservation_error"]<=1e-3 for x in rec["layers"])
    return rec


def store(path, token, record):
    save(path,dict(token=token,record=record,checksum=digest(record)))


def compare(one, two):
    for left,right in zip(one,two):
        for k in ("manifest","orders","phi_hash","endpoints","states","completed"):
            assert left[k]==right[k], (left["layer"],k)


class Session:
    def __init__(self,cfg,a,old,fp,samples,texts,start,limit=7200,reserve=600,resume=True):
        self.cfg,self.a,self.samples,self.texts = cfg,a,samples,texts
        self.out = cfg.out
        self.deadline = start+limit-reserve
        self.resume = resume
        self.jobs = plan(cfg,samples)
        self.fp = digest([fp,samples,self.jobs])
        freeze(self.out/"plan.json",dict(token=self.fp,jobs=self.jobs))
        self.passed = set()
        self.partial_ok = True

    def check(self,kind):
        self.passed.discard(kind)
        if kind=="history":
            self.passed.discard("prefix")
        for rep in REPS:
            def trial(d,mode="smoke",**kwargs):
                records = []
                steps = measure(self.a,self.samples["h0"],self.texts["h0"],rep,d,0,
                                self.cfg,{},records.append,mode=mode,**kwargs)
                return steps,records[-1]
            if kind=="smoke":
                self.passed.clear()
                steps,rec = trial(4)
            elif kind=="history":
                assert "smoke" in self.passed
                steps,rec = trial(4,"full",batch=128)
                old = read(OLD/f"s0_d4_0_{rep}.json")
                assert old["status"]=="complete"
                for s,t in zip(steps,old["layers"]):
                    for k in ("players","states","completed","layer"):
                        assert s[k]==t[k], (rep,s["layer"],k)
                for field in ("scores","effects","mae"):
                    np.testing.assert_allclose(rec[field],old[field],atol=1e-5,rtol=1e-4,
                                               equal_nan=False,err_msg=f"{rep} L8 {field}")
            else:
                assert kind=="prefix" and "history" in self.passed
                steps,rec = trial(6)
                for d in (2,4):
                    short,_ = trial(d)
                    compare(short,steps[:d])
                with TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    trial(2,root=root)
                    resumed,_ = trial(6,root=root)
                    compare(resumed,steps)
                try:
                    with TemporaryDirectory() as tmp:
                        try:
                            trial(4,root=Path(tmp),force_partial=True,interrupt=True)
                        except InterruptedTest:
                            pass
                        else:
                            raise AssertionError("Interrupted permutation test did not fire")
                        resumed,_ = trial(4,root=Path(tmp),force_partial=True)
                        compare(resumed,steps[:4])
                except (AssertionError,ValueError) as exc:
                    self.partial_ok = False
                    print("Permutation recovery disabled. Layer-only fallback.",repr(exc))
            save(self.out/"preflight"/f"{kind}_{rep}.json",dict(record=rec,partial=self.partial_ok))
        self.passed.add(kind)
        print(kind,"OK",self.passed)

    def forecasts(self):
        table = {}
        for job in self.jobs:
            if job["mode"]!="probe":
                continue
            rec = verified(result_path(self.out,job,job["depth"]),self.fp)
            if rec and rec["status"]=="complete":
                for row in predict(rec):
                    table[row["length"],row["depth"],row["rep"]] = row
        return table

    def run(self,stage,lengths,depths,profile=False):
        if self.passed!={"smoke","history","prefix"}:
            raise RuntimeError("Run E0 in this kernel first")
        if stage=="profile" and not profile:
            raise ValueError("Set PROFILE=True for the separate synchronized timing run")
        if stage=="formal" and sum(x["group"]=="prefix" for x in self.samples.values())!=6*len(GRID):
            raise ValueError("Incomplete balanced prefix cohort")
        if stage in ("probe","first","auto"):
            stages = ["replay","probe"] if stage!="auto" else ["replay","probe","length","depth"]
            advice = self.out/"summary"/"recommendation.json"
            if stage=="auto" and advice.exists() and read(advice)["refine"]:
                stages.append("refine")
        else:
            stages = [stage]
        queue = [j for j in self.jobs if j["stage"] in stages and
                 (j["stage"]=="replay" or j["target"] in lengths)]
        if stage=="auto" and self.cfg.shared and 2 in depths:
            early = [dict(j,depths=[2]) for j in queue if j["stage"]=="depth" and j["target"] in (384,512)]
            queue = sorted(queue+early,key=lambda j:4 if j in early else j["priority"])
        if not queue:
            raise ValueError("No matching tasks. Check sample counts, STAGE and LENGTHS")
        for job in queue:
            only_two = job["stage"]=="depth" and job["depths"]==[2]
            if only_two:
                job = next(original for original in self.jobs if original["name"]==job["name"])
            if job["stage"]=="probe" and not self.replay_complete():
                break
            targets = [d for d in job["depths"] if d in depths or job["stage"] not in ("depth","formal","natural")]
            if not targets:
                continue
            d = 2 if only_two else max(targets)
            path = result_path(self.out,job,d)
            rec = verified(path,self.fp)
            if rec and rec["status"] in ("complete","oom"):
                continue
            predictions = self.forecasts()
            remaining = self.deadline-time.monotonic()
            cost = estimate(dict(job,depth=d),predictions)
            # Completed prefixes can be restored. Do not require another full time slot.
            credit = max((r["seconds"] for v in targets if v<d
                          for r in [verified(result_path(self.out,job,v),self.fp)]
                          if r and r["status"]=="complete"),default=0)
            cost = max(30,cost-credit)
            if cost > remaining and not only_two and job["stage"] in ("depth","formal","natural"):
                for alt in sorted(targets,reverse=True):
                    p = verified(result_path(self.out,job,alt),self.fp)
                    if p and p["status"]=="complete":
                        break
                    if max(30,estimate(dict(job,depth=alt),predictions)-credit)<=remaining:
                        d = alt
                        cost = max(30,estimate(dict(job,depth=d),predictions)-credit)
                        break
            if cost>remaining:
                print("Deferred",job["name"],round(cost),"s, remaining",round(remaining))
                if job["stage"]=="replay":
                    break
                continue
            self.execute(job,d)

    def replay_complete(self):
        return all((verified(result_path(self.out,j,4),self.fp) or {}).get("status")=="complete"
                   for j in self.jobs if j["stage"]=="replay")

    def execute(self,job,d):
        key, name = job["key"],job["name"]
        sample = self.samples[key]
        common = dict(job,sample_id=sample["sample_id"],text_hash=sample["text_hash"],
                      token_hash=sample["token_hash"],reference_hash=sample["reference_hash"],
                      initial_batch=self.cfg.batch,formula=self.cfg.formula)
        root = self.out/"checkpoints"/name
        progress = dict(lower_s=0.0,shared=len(job["depths"])>1)
        path = result_path(self.out,job,d)
        print("Starting",name,"depth",d,flush=True)
        def emit(rec):
            if rec["depth"] not in job["depths"]:
                return
            dest = result_path(self.out,job,rec["depth"])
            previous = verified(dest,self.fp)
            if previous and previous["status"]=="complete":
                compare(previous["layers"],rec["layers"])
                return
            store(dest,self.fp,{**common,**rec})
            print(name,rec["depth"],round(rec["seconds"],2),"s",flush=True)
        attempts = sorted(root.glob("attempt_*.json"))
        common.update(resume_count=len(attempts),
                      prior_attempt_wall_s=sum(read(p)["attempt_s"] for p in attempts),
                      repeated_partial_s=sum(read(p).get("discarded_s",0) for p in attempts))
        if job["stage"]=="replay":
            # Exercise the identical raw pathway for each method outside the timed run.
            measure(self.a,self.samples["h0"],self.texts["h0"],job["rep"],2,0,
                    self.cfg,{},lambda rec:None,mode="smoke")
        begin = time.monotonic()
        try:
            measure(self.a,sample,self.texts[key],job["rep"],d,job["seed_index"],self.cfg,
                    progress,emit,root=root,token=digest([self.fp,job]),resume=self.resume,
                    mode=job["mode"],partial_ok=self.partial_ok)
        except (KeyboardInterrupt,Exception) as exc:
            discarded = max(0,time.perf_counter()-progress.pop("perm_start")) if "perm_start" in progress else 0
            progress["lower_s"] += discarded
            status = "interrupted" if isinstance(exc,KeyboardInterrupt) else (
                "oom" if isinstance(exc,Exhausted) else "invalid" if isinstance(
                    exc,(AssertionError,FloatingPointError)) else "error")
            failure = {**common,"depth":d,"status":status,"attempt_s":time.monotonic()-begin,"discarded_s":discarded,
                       "progress":progress,"traceback":traceback.format_exc()}
            store(path,self.fp,failure)
            save(root/f"attempt_{time.time_ns()}.json",failure)
            if status!="oom":
                raise
            torch.cuda.empty_cache()
