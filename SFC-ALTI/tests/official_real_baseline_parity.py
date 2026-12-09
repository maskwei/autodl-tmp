from pathlib import Path
import os,sys,json
root=Path("/root/autodl-tmp/SFC-ALTI");sys.path.insert(0,str(root))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("HF_ENDPOINT","https://hf-mirror.com")
import torch,numpy as np
torch.set_num_threads(2)
from sfc_alti.config import setup_environment
setup_environment()
from sfc_alti.io_utils import read_json,model_hash
from sfc_alti.model_loader import load_model
from sfc_alti.alti_baseline import compute_alti
run=root/"results/bert/bert_sst2";manifest=read_json(run/"manifest.json")
model,tok,metadata=load_model(manifest["config"])
errors=[]
for i in (0,1):
 record=read_json(run/"official_protocol/first_2_test/original_alti/attributions"/f"sample_{i:05d}.json")
 ids=torch.tensor([record["input_ids"]],device=next(model.parameters()).device)
 result=compute_alti(model,{"input_ids":ids,"attention_mask":torch.ones_like(ids)},manifest["config"]["alti_root"])
 a=np.asarray(record["methods"]["original_alti"]["scores"]);b=result.scores.numpy()
 np.testing.assert_array_equal(a,b)
 errors.append(float(np.abs(a-b).max()))
assert model_hash(model)==manifest["model"]["weights_sha256"]
assert not any(m._forward_hooks for m in model.modules())
report={"real_BERT_upstream_ours_vs_existing_original_alti":"PASS: bitwise score equality",
 "sample_indices":[0,1],"dataset":"glue/sst2/test","max_absolute_errors":errors,
 "frozen_model_weights_unchanged":True,"no_hooks_left":True}
(root/"logs/official_real_baseline_parity.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
