"""Jupyter controller for the audited official-protocol CLI; no algorithms here."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import asyncio,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path("/root/autodl-tmp/envs/feature-circuits/bin/python")
ENTRY=ROOT/"scripts/official_comp_suff.py"
ALL_ENTRY=ROOT/"scripts/official_compare_all.py"

def alive(pid,output):
    if not isinstance(pid,int) or pid<2:return False
    p=Path("/proc")/str(pid)
    try:
        if p.joinpath("stat").read_text().split(") ",1)[1].split()[0]=="Z":return False
        argv=p.joinpath("cmdline").read_bytes().split(b"\0")
        return any(str(entry).encode() in argv for entry in (ENTRY,ALL_ENTRY)) and str(output).encode() in argv
    except OSError:return False

def start(samples=1000,methods="original_alti",stage="all"):
    if not isinstance(samples,int) or samples<1:raise ValueError("samples must be positive")
    if methods not in ("original_alti","all"):raise ValueError("methods must be original_alti/all")
    if stage not in ("all","attribute","evaluate"):raise ValueError("stage must be all/attribute/evaluate")
    output=ROOT/"results/bert/bert_sst2/official_protocol"/f"first_{samples}_test"/methods
    output.mkdir(parents=True,exist_ok=True)
    import fcntl
    from scripts.notebook_training import atomic_json
    with (output/"launch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job_file=output/"notebook_job.json"
        old=_bert_paths().loads_result_json(job_file.read_text()) if job_file.exists() else {}
        if alive(old.get("pid"),output):return dict(old,attached=True)
        log=output/"console.log"
        entry=ALL_ENTRY if methods=="all" else ENTRY
        command=[str(PYTHON),"-B","-u",str(entry),"--samples",str(samples),
                 "--methods",methods,"--output",str(output)]
        if stage!="all":command.extend(["--stage",stage])
        env=os.environ.copy()
        env.update(PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2")
        env.setdefault("HF_ENDPOINT","https://hf-mirror.com")
        with log.open("ab",buffering=0) as stream:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        job={"pid":child.pid,"output":str(output),"log":str(log),"samples":samples,"methods":methods,
             "stage":stage,"created_at":time.time(),"summary_existed_at_launch":(output/"summary.json").exists()}
        atomic_json(job_file,job)
        return dict(job,attached=False)

async def monitor(job,refresh_seconds=5,log_lines=20):
    from IPython.display import clear_output,display
    from scripts.notebook_training import tail
    output=Path(job["output"])
    while True:
        running=alive(job["pid"],output)
        clear_output(wait=True)
        display({"PID":job["pid"],"running":running,"official_test_prefix":job["samples"],
                 "methods":job["methods"],"output":str(output)})
        print(tail(job["log"],log_lines))
        if not running:
            summary=output/"summary.json"
            if not summary.exists():raise RuntimeError("Official evaluation exited before summary; inspect log above")
            # A pre-existing summary must not mask a new failed verification.
            if job.get("summary_existed_at_launch") and "Traceback (most recent call last)" in tail(job["log"],log_lines):
                raise RuntimeError("Latest verification failed; inspect existing-output identity")
            result=_bert_paths().loads_result_json(summary.read_text())
            import pandas as pd
            comparison=output/"comparison_summary.json"
            if job["methods"]=="all" and not comparison.exists():
                raise RuntimeError("Official points computed but CI table is missing; inspect log")
            if comparison.exists():
                statistics=_bert_paths().loads_result_json(comparison.read_text())
                table=pd.DataFrame(statistics["table"]).set_index("method")
                result["comparison"]=statistics
            else:
                table=pd.DataFrame({name:{"Comp":m["comp"]["mean"],"Suff":m["suff"]["mean"]}
                                    for name,m in result["methods"].items()}).T
            print(f"Eligible samples: {result['sample_count']}; skipped: {result['skipped_samples']}")
            display(table);print("Summary:",summary)
            return result
        await asyncio.sleep(max(1,refresh_seconds))
