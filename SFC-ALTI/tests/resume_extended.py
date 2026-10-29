from pathlib import Path
import json,sys,subprocess,os,importlib.util
root=Path("/root/autodl-tmp/SFC-ALTI");sys.path.insert(0,str(root))
spec=importlib.util.spec_from_file_location("regression",root/"tests/resume_regression.py")
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
commands=[("cut_layer0",True),("cut_layer1",True),("finish",False)]
for label,cut in commands:
 cmd=[sys.executable,"-B",str(root/"tests/resume_regression.py"),"--child","--case","multi_resumed"]+(["--cut"] if cut else [])
 r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (t.BASE/("multi_"+label+".log")).write_text(r.stdout)
 assert r.returncode==(17 if cut else 0),r.stdout
from scripts.sae_state import load_latest
for layer in (0,1):
 rel=f"results/synthetic-bert_sst2/checkpoints/layer_{layer:02d}_attention_output_ln"
 a,_=load_latest(t.BASE/"continuous"/rel);b,_=load_latest(t.BASE/"multi_resumed"/rel)
 for k in ("model","optimizer","scheduler","trainer_state","buffer","rng","completed_steps"):assert t.same(a[k],b[k]),(layer,k)
report=json.loads((t.BASE/"report.json").read_text())
report["two_layers_separate_process_interruptions"]="PASS: both layer 0 and layer 1 interrupted at step 4, resumed in new Python processes, final states bitwise identical"
for mode,case in [("required","missing_required"),("off","multi_resumed")]:
 env=os.environ.copy();env["SFC_ALTI_RESUME"]=mode
 r=subprocess.run([sys.executable,"-B",str(root/"tests/resume_regression.py"),"--child","--case",case],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (t.BASE/(mode+".log")).write_text(r.stdout)
 assert r.returncode!=0 and ("checkpoint missing" in r.stdout if mode=="required" else "cannot overwrite" in r.stdout),r.stdout
 report["resume_"+mode+"_guard"]="PASS"
(t.BASE/"extended_report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
