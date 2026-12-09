"""Read-only status: no model load, no training."""
import argparse,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    p=argparse.ArgumentParser();p.add_argument("--experiment",default="bert_sst2");args=p.parse_args()
    if Path(args.experiment).name!=args.experiment:raise ValueError("Use a fixed experiment name")
    run=ROOT/"results"/('bert' if str(args.experiment).startswith('bert_') else '.') / args.experiment
    rows=[]
    for path in sorted((run/"checkpoints").glob("layer_*")):
        marker=path/"complete.json";status=path/"resume_status.json"
        rows.append({"layer_directory":path.name,"complete":marker.exists(),
            "saved":json.loads(status.read_text()) if status.exists() else None,
            "latest_exists":(path/"latest.pt").exists(),"previous_exists":(path/"previous.pt").exists()})
    legacy=[]
    for path in (ROOT/"logs/notebook_training").glob("*/latest_job.json"):
        info=json.loads(path.read_text());job=Path(info["job_file"])
        if not job.exists():continue
        progress=job.parent/"progress.json"
        if progress.exists():
            state=json.loads(progress.read_text());pid=state.get("pid")
            state["process_exists"]=bool(pid and Path(f"/proc/{pid}/cmdline").exists() and Path(f"/proc/{pid}/cmdline").read_bytes())
            legacy.append({k:state.get(k) for k in ("pid","status","process_exists","training","completed_layers","run_dir")})
    print(json.dumps({"fixed_experiment":str(run),"identity_registered":(run/"identity.json").exists(),
                      "saes":rows,"notebook_jobs":legacy},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
