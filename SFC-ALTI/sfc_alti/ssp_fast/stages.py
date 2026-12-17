"""Single writer. Only execute() launches work. Pilot and test resume by sentence/method/seed."""
from pathlib import Path
import math
import time
import traceback
import numpy as np
import torch
from sfc_alti.ssp_scalability.config import digest, freeze, read, save
from .config import STAGES, load_assets
from .methods import DEFAULT_LOCAL_METHODS, validate_methods
from . import calibration, pipeline, report

BASE = "M0_P32"
DEFAULT = "M0_P2_ANTI"


def checked(path, key):
    doc = read(path)
    if doc["key"] != key or doc["checksum"] != digest([key,doc["data"]]):
        raise ValueError(f"Invalid checkpoint {path}")
    return doc["data"]


def store(path, key, data):
    freeze(path,dict(key=key,checksum=digest([key,data]),data=data))


def valid_policy(p):
    return all(v is not None and math.isfinite(v) for v in p.values()) and (
        p["hours"]>0 and min(p["comp"],p["suff"],p["l2"])>=0 and -1<=p["rho"]<=1)


def qualifies(p, evidence):
    return (valid_policy(p) and evidence["n"]==32 and evidence["paired"]==4
            and evidence["comp"]<=p["comp"] and evidence["suff"]<=p["suff"]
            and evidence["rho"] is not None and evidence["rho"]>=p["rho"]
            and evidence["l2"]<=p["l2"] and evidence["forecast"]["hours"]<=p["hours"])


def approved(cfg):
    out = cfg.out
    fp = digest(read(out/"fingerprint.json"))
    doc = checked(out/"freeze/manifest.json",fp)
    candidate = doc["method"]
    validate_methods([candidate])
    if candidate==BASE or doc["status"]!="approved" or doc["policy"]!=cfg.policy():
        raise ValueError("Approval or policy mismatch")
    evidence = checked(out/"freeze"/f"{candidate}.json",fp)
    if digest(evidence)!=doc["evidence"] or not qualifies(cfg.policy(), evidence):
        raise ValueError("Missing or failed development evidence")
    if evidence["method"]!=candidate or doc["test"]!=digest(read(out/"test_panel.json")):
        raise ValueError("Method or test panel mismatch")
    if doc["settings"]!=digest(cfg.as_dict()) or doc["validation"]!=digest(read(out/"validation_panel.json")):
        raise ValueError("Scientific settings changed")
    return doc


def gated_test1000(cfg, run, confirm_full):
    if run is not True or confirm_full is not True:
        return False
    try:
        approved(cfg)
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


class Pause(Exception):
    """Stop at a checkpoint boundary."""


class StageRunner:
    def __init__(self, cfg, *, run=False, confirm_full=False):
        self.cfg, self.run, self.confirm = cfg, run, confirm_full
        self.out = cfg.out

    def execute(self, stage, *, candidate=DEFAULT, local_methods=DEFAULT_LOCAL_METHODS,
                expand=False, approve=False, summary_stage="pilot", tests_passed=False):
        if stage not in STAGES:
            raise ValueError(stage)
        if self.run is not True:
            return dict(status="disabled",stage=stage)
        if stage=="summary":
            return self._summary(summary_stage,candidate)
        if stage=="test1000" and not gated_test1000(self.cfg,self.run,self.confirm):
            raise PermissionError("Need approved manifest, RUN and CONFIRM_FULL")
        if not __debug__:
            raise RuntimeError("Do not disable protocol assertions")
        self.start = time.monotonic()
        self.deadline = self.start+self.cfg.session_target_sec-self.cfg.session_reserve_sec
        self.stage, self.new, self.reused = stage, 0, 0
        try:
            if stage=="exact":
                data = calibration.exact(self.cfg.exact_seeds)
                store(self.out/"exact/result.json", self._exact_key(),data)
                return data
            self.a, self.fp = load_assets(self.cfg)
            self.key = digest(self.fp)
            self.load_s = time.monotonic()-self.start
            if stage=="preflight":
                return self._preflight()
            checked(self.out/"preflight/result.json",self.key)
            checked(self.out/"exact/result.json",self._exact_key())
            if stage=="local":
                names = validate_methods(local_methods)
                data = calibration.local_checks(self.a,self.fp,self.cfg,names,self._job)
                for name in names:
                    store(self.out/"local"/f"verified_{name}.json",self.key,
                          {l:z["methods"][name] for l,z in data["layers"].items()})
                save(self.out/"local/result.json",data)
                return dict(layers=list(data["layers"]),methods=names)
            if stage=="test1000":
                doc = approved(self.cfg)
                candidate = doc["method"]
                rows = self._panel("test")
                if digest(rows)!=doc["test"]:
                    raise ValueError("Changed test data")
                self._batch(rows, candidate, False)
                return self._summary(stage,candidate)
            validate_methods([candidate])
            if candidate==BASE:
                raise ValueError("Reference cannot be deployed")
            local = checked(self.out/"local"/f"verified_{candidate}.json",self.key)
            rows = self._panel("validation")
            if stage=="pilot":
                self._batch(rows[:4],candidate,True)
                if expand is True:
                    self._batch(rows[4:],candidate,True,extended=True)
                return self._summary("pilot",candidate)
            if stage=="freeze":
                return self._freeze(rows,candidate,local,approve,tests_passed)
            raise ValueError(stage)
        except Pause:
            return dict(status="paused",new=self.new,reused=self.reused)
        except Exception:
            save(self.out/stage/"failures"/f"{time.time_ns()}.json",
                 dict(task=getattr(self,"task",stage),error=traceback.format_exc()))
            raise
        finally:
            save(self.out/stage/"sessions"/f"{time.time_ns()}.json",
                 dict(wall_s=time.monotonic()-self.start,new=self.new,reused=self.reused,
                      load_s=getattr(self,"load_s",None)))

    def _exact_key(self):
        from .config import file_hash
        return digest([self.cfg.exact_seeds,{p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}])

    def _panel(self,split):
        rows = pipeline.panel(self.a,split,self.cfg.validation_seed)
        freeze(self.out/f"{split}_panel.json",rows)
        return rows

    def _preflight(self):
        from sfc_alti.ssp_input import games, evaluation
        games.sanity()
        evaluation.sanity()
        row = min(self._panel("validation"),key=lambda x:x["length"])
        smoke = {}
        for name in ("baselines","M2_B128_GRAD_COMP"):
            smoke[name] = self._job(name,lambda:pipeline.one(self.a,self.cfg,row,name,0,self.cfg.batch))
        data = dict(load_s=self.load_s, sample=row["sample_id"], methods=list(smoke),
                    historical_protocol=pipeline.protocol_check(self.a,self.cfg),
                    warmup_s=sum(z["wall_s"] for z in smoke.values()))
        path = self.out/"preflight/result.json"
        if not path.exists():
            store(path,self.key,data)
        return checked(path,self.key)

    def _job(self,name,compute):
        self.task = name
        path = self.out/self.stage/"tasks"/(name+".json")
        key = digest([self.key,self.stage,name])
        if path.exists():
            self.reused += 1
            return checked(path,key)
        if time.monotonic()>=self.deadline:
            raise Pause()
        print(self.stage,name,flush=True)
        try:
            result = compute()
        except Exception as exc:
            if hasattr(exc,"add_note"):
                exc.add_note(f"Note 45 task: {name}")
            raise
        store(path,key,result)
        self.new += 1
        return result

    def _schedule(self,rows,candidate,pilot,extended=False):
        for i,row in enumerate(rows):
            jobs = [("baselines",self.cfg.test_seed)]
            if pilot and not extended and i<4:
                jobs += [(BASE,s) for s in self.cfg.original_pilot_seeds[:(2 if i<2 else 1)]]
            seeds = self.cfg.fast_pilot_seeds if pilot and not extended and i<4 else (
                     self.cfg.fast_pilot_seeds[:1] if pilot else (self.cfg.test_seed,))
            jobs += [(candidate,s) for s in seeds]
            for method,seed in jobs:
                yield row,method,seed,f'{row["original_index"]}_{method}_{seed}'

    def _batch(self,rows,candidate,pilot,extended=False):
        for row,method,seed,task in self._schedule(rows,candidate,pilot,extended):
            def work():
                batch = self.cfg.batch
                retry = 0.
                while True:
                    t = time.monotonic()
                    try:
                        obj = pipeline.one(self.a,self.cfg,row,method,seed,batch,pilot and not extended)
                        return dict(obj,actual_batch=batch,retry_s=retry)
                    except torch.cuda.OutOfMemoryError:
                        if batch==1:
                            raise
                        retry += time.monotonic()-t
                        save(self.out/self.stage/"failures"/f"{task}_{time.time_ns()}.json",
                             dict(task=task,oom_batch=batch,retrying=True))
                        batch //= 2
                    torch.cuda.empty_cache()
            result = self._job(task,work)
            if result["sample"]!=row or result["method"]!=method or result["seed"]!=seed:
                raise ValueError("Wrong task identity")

    def _records(self,stage,rows,candidate,strict):
        key = digest(read(self.out/"fingerprint.json"))
        data, missing = [], []
        for row,method,seed,task in self._schedule(rows,candidate,stage=="pilot"):
            path = self.out/stage/"tasks"/(task+".json")
            if not path.exists():
                missing.append(task)
                continue
            z = checked(path,digest([key,stage,task]))
            if (z["sample"],z["method"],z["seed"])!=(row,method,seed):
                raise ValueError(task)
            data.append(z)
        if strict and missing:
            raise ValueError(f"Incomplete pilot: {missing[:5]}")
        return data,missing

    def _summary(self,stage,candidate):
        if stage not in ("pilot","test1000"):
            raise ValueError(stage)
        if stage=="test1000":
            candidate = approved(self.cfg)["method"]
        validate_methods([candidate])
        rows = read(self.out/("validation_panel.json" if stage=="pilot" else "test_panel.json"))
        data,missing = self._records(stage,rows,candidate,False)
        dest = self.out/stage/"summary"/candidate
        dest.mkdir(parents=True,exist_ok=True)
        stats = report.paired(data,candidate,dest,self.cfg.bootstrap)
        failed = sorted(p.name for p in (self.out/stage/"failures").glob("*.json"))
        result = dict(planned=len(rows),completed=len({z["sample"]["sample_id"] for z in data if z["method"]==candidate}),
                      pending=missing,failures=failed,paired=stats,comparison=report.comparison(data,candidate),
                      from_scratch_compute_s=sum(z["wall_s"]+z.get("retry_s",0) for z in data),
                      sessions=[read(p) for p in sorted((self.out/stage/"sessions").glob("*.json"))])
        save(dest/"report.json",result)
        return dict(directory=str(dest),completed=result["completed"],pending=len(missing),failures=len(failed))

    def _freeze(self,rows,candidate,local,approve,tests_passed):
        data,_ = self._records("pilot",rows,candidate,True)
        pairs = [p for p in report.comparison(data,candidate) if p["method"]==candidate]
        test = self._panel("test")
        cold = checked(self.out/"preflight/result.json",self.key)
        estimates = report.forecast(data,candidate,test,cold["load_s"]+cold["warmup_s"])
        def mean(k):
            return float(np.mean([p[k] for p in pairs]))
        evidence = dict(method=candidate, n=len(rows), paired=len({p["sid"] for p in pairs}),
                        comp=mean("comp"),suff=mean("suff"),
                        rho=mean("spearman") if all(p["spearman"] is not None for p in pairs) else None,
                        l2=max(float(np.mean([r["metrics"]["relative_l2"] for r in v["runs"]]))
                               for v in local.values()), forecast=estimates, pilot=digest(data))
        store(self.out/"freeze"/f"{candidate}.json",self.key,evidence)
        passed = qualifies(self.cfg.policy(),evidence)
        if approve is True:
            if not passed or tests_passed is not True:
                raise PermissionError("Need reviewed thresholds, passing evidence and completed server tests")
            doc = dict(status="approved",method=candidate,policy=self.cfg.policy(),test=digest(test),
                       validation=digest(rows),evidence=digest(evidence),settings=digest(self.cfg.as_dict()))
            store(self.out/"freeze/manifest.json",self.key,doc)
        return dict(evidence=evidence,eligible=passed,approved=approve is True)
