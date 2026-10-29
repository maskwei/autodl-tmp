"""Regression for pinned scientific-notation strings; tiny CPU fixture only."""
import copy,json,os,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
torch.set_num_threads(2)
from sfc_alti.config import load_config,setup_environment
setup_environment()
from scripts.config_compat import install,numeric_config
install()
from sfc_alti.model_loader import load_model
from sfc_alti.data_loader import load_data
from dictionary_learning.dictionary import AutoEncoder
from sfc_alti.causal_feature_selection import discover_features,validate_candidates
from sfc_alti.compute_attributions import compute_sample
from sfc_alti.evaluate_comp_suff import evaluate_sample
from sfc_alti.io_utils import canonical_hash
cfg=load_config({"mode":"smoke","device":"cpu","sae_steps":12,"validation_interval":3,
 "resample_steps":4,"warmup_steps":2,"sparsity_warmup_steps":3,"sae_layers":[0,1],
 "candidate_universe_size":8,"selected_features_per_layer":1})
cfg["activation_floor"]="1e-08"
before=canonical_hash(cfg)
model,tok,metadata=load_model(cfg);parts,_=load_data(cfg)
saes={}
for layer in cfg["sae_layers"]:
 path=ROOT/f"logs/resume_regression/continuous/results/synthetic-bert_sst2/checkpoints/layer_{layer:02d}_attention_output_ln/best.pt"
 payload=torch.load(path,map_location="cpu",weights_only=True)
 sae=AutoEncoder(payload["activation_dim"],payload["dict_size"])
 sae.load_state_dict(payload["state_dict"]);saes[layer]=sae.eval().requires_grad_(False)
numeric=dict(cfg,activation_floor=1e-8)
a=discover_features(model,tok,saes,parts["discovery"][:1],cfg)
b=discover_features(model,tok,saes,parts["discovery"][:1],numeric)
assert a==b
selected_a=validate_candidates(model,tok,saes,parts["causal_validation"][:1],copy.deepcopy(a),cfg)
selected_b=validate_candidates(model,tok,saes,parts["causal_validation"][:1],copy.deepcopy(b),numeric)
assert selected_a==selected_b
row=parts["validation"][0]
record=compute_sample(model,tok,row,saes,selected_a,a,cfg,metadata)
reference=compute_sample(model,tok,row,saes,selected_b,b,numeric,metadata)
for name in record["methods"]:
 assert record["methods"][name]["scores"]==reference["methods"][name]["scores"]
result=evaluate_sample(model,record,tok,cfg,metadata["weights_sha256"])
assert canonical_hash(cfg)==before and cfg["activation_floor"]=="1e-08"
assert len(record["methods"])==6 and result
for invalid in ("not-a-number","nan","-1"):
 try:numeric_config(dict(cfg,activation_floor=invalid))
 except ValueError:pass
 else:raise AssertionError("Invalid numeric threshold accepted")
report={"string_vs_float_discovery":"PASS","string_vs_float_selection":"PASS",
 "all_six_token_score_vectors_equal":"PASS","comp_suff_end_to_end":"PASS",
 "pinned_input_config_unchanged":"PASS","invalid_threshold_rejected":"PASS",
 "scope":"one tiny CPU fixture validation sample; not real SST2 Comp/Suff results"}
out=ROOT/"logs/activation_floor_regression_report.json"
out.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
