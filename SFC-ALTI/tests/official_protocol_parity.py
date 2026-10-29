"""Parity against unmodified upstream aupc.main and its real notebook arithmetic."""
import ast,copy,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import statistics
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.official_comp_suff import upstream_evaluator,notebook_metrics,working_directory
from sfc_alti.config import load_config
from sfc_alti.model_loader import load_model
import torch
torch.set_num_threads(2)
UP=Path("/root/autodl-tmp/transformer-contributions")
OUT=ROOT/"logs/official_protocol_parity"
if OUT.exists():raise FileExistsError("Existing parity evidence is retained")
OUT.mkdir()
cfg=load_config({"backend":"fixture","device":"cpu"})
model,tok,_=load_model(cfg)
rows=[{"sentence":"this movie is good ."},{"sentence":"this movie is bad ."},
      {"sentence":" ".join(["movie"]*210)}]
class Dataset:
    features={"sentence":None}
    def __getitem__(self,i):return rows[i]
dataset=Dataset()
names=["ours","rollout","norm","norm2","grad","ig_l2","ig_abs_mean",
       "grad_input_l2","grad_input_mean_abs_mean","ours_l2"]
attributions={name:[] for name in names}
for j,row in enumerate(rows[:2]):
    n=len(tok(row["sentence"])["input_ids"])
    for k,name in enumerate(names):
        # Deliberate ties and short lengths exercise stable ranking and duplicate bins.
        attributions[name].append(np.array([(i+k+j)%3 for i in range(n)],dtype=float))
adapted=upstream_evaluator(UP,model,tok,dataset,names)
tree=ast.parse((UP/"aupc.py").read_text())
original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
scope=dict(adapted.__globals__)
exec(compile(ast.Module(body=[original],type_ignores=[]),str(UP/"aupc.py"),"exec"),scope)
for label,function in (("unmodified",scope["main"]),("adapter",adapted)):
    directory=OUT/label;(directory/"data").mkdir(parents=True)
    np.save(directory/"data/bert_sst2_attributions.npy",attributions)
    for kind in ("comp","suff"):
        args=SimpleNamespace(model="bert",dataset="sst2",samples=3,fidelity_type=kind,
                             bins=True,max_len=200,max_skip=30,test=False)
        with working_directory(directory):function(args)
for kind in ("comp","suff"):
    a=json.loads((OUT/f"unmodified/data/AUPC/bert_sst2_{kind}_bins.json").read_text())
    b=json.loads((OUT/f"adapter/data/AUPC/bert_sst2_{kind}_bins.json").read_text())
    assert a==b,(kind,"probability JSON differs")
    assert all(len(values)==2 and all(len(curve)==6 for curve in values) for values in a.values())
comp=json.loads((OUT/"unmodified/data/AUPC/bert_sst2_comp_bins.json").read_text())
suff=json.loads((OUT/"unmodified/data/AUPC/bert_sst2_suff_bins.json").read_text())
calculated=notebook_metrics(comp,suff)
nb=json.loads((UP/"evaluation.ipynb").read_text())
source=next("".join(c["source"]) for c in nb["cells"]
            if c["cell_type"]=="code" and "dataset2model" in "".join(c["source"]))
tree=ast.parse(source)
# Restrict only the fixture dataset loop; execute the notebook's arithmetic unchanged.
for node in tree.body:
    if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=="dataset_name":
        node.iter=ast.List(elts=[ast.Constant("sst2")],ctx=ast.Load())
ast.fix_missing_locations(tree)
directory=OUT/"notebook";(directory/"data/AUPC").mkdir(parents=True)
for kind,data in (("comp",comp),("suff",suff)):
    (directory/f"data/AUPC/roberta_sst2_{kind}_bins.json").write_text(json.dumps(data))
from collections import defaultdict
scope={"json":json,"pd":pd,"statistics":statistics,"defaultdict":defaultdict}
with working_directory(directory):exec(compile(tree,str(UP/"evaluation.ipynb"),"exec"),scope)
for name in names:
    for kind in ("comp","suff"):
        assert scope["results_dict"]["sst2"+kind][name]==calculated[name][kind]["mean"]
report={"unmodified_aupc_vs_adapter_raw_probability_json":"PASS: exact equality",
 "official_notebook_vs_summary_arithmetic":"PASS: exact equality",
 "ties_duplicate_bins_special_tokens_long_sample_skip":"PASS",
 "scope":"two eligible tiny CPU fixture rows + one overlength skipped row; ten method score arrays",
 "production_results_changed":False}
(OUT/"report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
