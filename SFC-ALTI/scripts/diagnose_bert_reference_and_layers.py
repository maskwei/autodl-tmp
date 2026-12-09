#!/usr/bin/env python3
"""Small follow-up checks; reuse existing bridge, reference builder and masks."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import ast
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
RUN=ROOT/"results/bert/bert_sst2"
OUT=RUN/"faithfulness_diagnosis/figure3_42267c56667ab3d7_dev16_v1"


def main():
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["HF_DATASETS_OFFLINE"]="1"
    from sfc_alti.config import setup_environment
    setup_environment()
    import torch
    import bert_figure3_validation as existing
    import diagnose_bert_faithfulness as diagnosis
    from sfc_alti.io_utils import write_json, file_lock
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.sae_hooks import margin
    from full_workflow_notebook import first_field
    assert _bert_paths().loads_result_json((OUT/"gpu_complete.json").read_text())["complete"]
    started=time.time()
    with file_lock(OUT/"diagnosis.lock"):
        manifest=_bert_paths().loads_result_json((RUN/"manifest.json").read_text());cfg=dict(manifest["config"])
        cfg["activation_floor"]=float(cfg["activation_floor"]);cfg["revision"]=manifest["model"]["resolved_revision"]
        model,tokenizer,metadata=load_model(cfg)
        official=existing.official_functions(Path(cfg["sfc_root"]))
        identities=_bert_paths().loads_result_json((OUT/"development_identity.json").read_text())
        assert metadata["model_fingerprint"]==identities["model"]["model_fingerprint"]
        completions={l:_bert_paths().loads_result_json((RUN/"checkpoints"/f"layer_{l:02d}_{cfg['sae_hook']}"/"complete.json").read_text()) for l in range(12)}
        saes={l:load_sae(c,metadata,cfg["device"]) for l,c in completions.items()}
        parts=_bert_paths().loads_result_json((RUN/"data_partitions.json").read_text())
        ref_ids=identities["original_reference_ids"]
        ref_lookup={r["sample_id"]:r for r in parts["validation"]}
        ref_rows=[ref_lookup[x] for x in ref_ids]
        dev_rows=[ref_lookup[x["sample_id"]] for x in identities["samples"]]
        cached=torch.load(identities["reference_cache"],map_location="cpu",weights_only=True)
        # Actual cached means vs reconstruction from original inputs and unchanged builder.
        rebuilt=existing.make_reference(model,tokenizer,{l:saes[l] for l in [0,11]},ref_rows,cfg,8)
        mean_checks=[]
        for l in [0,11]:
            for name in ["z","error"]:
                a=rebuilt["layers"][l][name];b=cached["layers"][l][name]
                difference=float((a-b).abs().max())
                mean_checks.append(dict(layer=l,quantity=name,max_absolute_error=difference,
                    allclose=bool(torch.allclose(a,b,atol=1e-5,rtol=1e-5))))
        assert torch.equal(rebuilt["counts"],cached["counts"])
        assert all(r["allclose"] for r in mean_checks)
        # Numerically test reference accumulation across minibatch grouping too.
        small=ref_rows[:8]
        by2=existing.make_reference(model,tokenizer,{11:saes[11]},small,cfg,2)
        by4=existing.make_reference(model,tokenizer,{11:saes[11]},small,cfg,4)
        grouping=[dict(quantity=name,max_absolute_error=float((by2["layers"][11][name]-by4["layers"][11][name]).abs().max()),
            allclose=bool(torch.allclose(by2["layers"][11][name],by4["layers"][11][name],atol=5e-5,rtol=2e-5))) for name in ["z","error"]]
        assert torch.equal(by2["counts"],by4["counts"])
        assert all(r["allclose"] for r in grouping)
        # Reuse the exact logit-collection adapter from the completed bounded diagnosis.
        tree=ast.parse(Path(diagnosis.__file__).read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="gpu_diagnosis")
        cls=next(n for n in fn.body if isinstance(n,ast.ClassDef) and n.name=="LogitBridge")
        ns={"bridge_module":existing}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),"<existing diagnostic logit collector>","exec"),ns)
        bridge=ns["LogitBridge"](model,tokenizer,saes,cached,cfg,official)
        fixed={l:{k:v.clone() for k,v in values.items()} for l,values in bridge.reference.items()}
        sets=first_field(RUN/"causal_selection.json","feature_sets")
        original=torch.tensor(_bert_paths().loads_result_json((OUT/"stage2_per_example_logits.json").read_text())["logits"]["A_original"])
        target=original.argmax(-1);fm=margin(original,target)
        def evaluate(nodes,complement=False):
            outputs=[]
            for offset in range(0,len(dev_rows),4):
                rows=dev_rows[offset:offset+4]
                batch=encode(tokenizer,[r["text"] for r in rows],cfg,cfg["device"])
                logits=bridge.evaluate(batch,target[offset:offset+len(rows)].to(cfg["device"]),nodes,complement)
                outputs.append(logits.detach().cpu())
            return torch.cat(outputs)
        def summarize(name,start,nodes):
            empty={s:n.clone() for s,n in nodes.items()}
            for n in empty.values():n.act[:]=False;n.resc[:]=False
            fe=margin(evaluate(empty),target);fc_logits=evaluate(nodes);fc=margin(fc_logits,target)
            comp=margin(evaluate(nodes,True),target)
            raw=[dict(target_class=int(target[i]),fm=float(fm[i]),fc=float(fc[i]),fempty=float(fe[i]),fccomp=float(comp[i])) for i in range(len(dev_rows))]
            stats=existing.aggregate(raw,official[3])
            return [dict(condition=name,start_layer=start,**s,
                C_positive_fraction=float((fc_logits.argmax(-1)[torch.ones(len(target),dtype=torch.bool) if s['group']=='overall' else target==(0 if s['group']=='negative' else 1)]==1).float().mean())) for s in stats]
        isolated=[]
        for layer in [0,4,8,11]:
            for mode in ["default","keep"]:
                full=bridge.masks(sets["selected"],0,error_in_c=mode=="keep")
                only={bridge.submodules[layer]:full[bridge.submodules[layer]]}
                isolated.extend(summarize(f"single_layer_{layer:02d}_{mode}",layer,only))
        diagnosis.dump_csv(OUT/"stage3_single_layer_isolation.csv",isolated)
        # Sensitivity only: dev-distribution means, same position/CLS/SEP adapter.
        # No labels, no test-set means, no chosen threshold, no cache replacement.
        dev_reference=existing.make_reference(model,tokenizer,saes,dev_rows,cfg,4)
        bridge.reference={l:{k:v.to(cfg["device"]) for k,v in vals.items()} for l,vals in dev_reference["layers"].items()}
        sensitivity=[]
        for start in [4,0]:
            for mode in ["default","keep"]:
                nodes=bridge.masks(sets["selected"],start,error_in_c=mode=="keep")
                sensitivity.extend(summarize("dev_distribution_reference_"+mode,start,nodes))
        diagnosis.dump_csv(OUT/"stage3_reference_sensitivity.csv",sensitivity)
        bridge.reference=fixed
        write_json(OUT/"stage3_reference_rebuild_checks.json",dict(cached_reference_rebuilt_layers=[0,11],original_reference_samples=len(ref_rows),
            cached_mean_checks=mean_checks,counts_match=True,batch_grouping_checks=grouping,
            sensitivity_is_not_exact_original_paper="Uses the same BERT role-aware variable-length adapter, rather than original templatic paired prompts",
            sensitivity_uses_dev_labels=False,sensitivity_replaces_original_reference=False,
            feature_selection_ablation_reference=cfg["ablation_reference"],
            feature_selection_error_policy="preserve clean reconstruction error on single-node intervention",
            current_joint_evaluation_reference="position-specific mean of independent reference samples",
            elapsed_seconds=time.time()-started))
        protected=_bert_paths().loads_result_json((OUT/"protected_before.json").read_text())
        changed=[p for p,h in protected.items() if existing.digest(Path(p))!=h]
        write_json(OUT/"preservation_followup.json",dict(checked_files=len(protected),changed_files=changed))
        assert not changed
        print("REFERENCE_FOLLOWUP_COMPLETE "+json.dumps(dict(mean_checks=mean_checks,batch_grouping_checks=grouping)),flush=True)


if __name__=="__main__":main()
