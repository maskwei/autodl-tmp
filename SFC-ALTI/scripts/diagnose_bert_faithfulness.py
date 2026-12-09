#!/usr/bin/env python3
"""Bounded diagnosis using the existing Figure 3 bridge and upstream ablation.

No training, discovery, final-test rerun, or modification of existing results.
"""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import argparse
import ast
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
RUN = ROOT / "results/bert/bert_sst2"


def say(message):
    print(message, flush=True)


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def protection(figure, digest):
    paths = list(figure.rglob("*.json")) + list(figure.glob("*.csv"))
    paths += list((ROOT / "sfc_alti").glob("*.py"))
    paths += [ROOT / "scripts/bert_figure3_validation.py",
              ROOT / "notebooks/05_BERT_SFC_Figure3_Validation.ipynb",
              RUN / "manifest.json", RUN / "data_partitions.json",
              RUN / "feature_effects.csv"]
    paths += list((RUN / "official_protocol").rglob("summary.json"))
    return {str(p): digest(p) for p in sorted(set(paths)) if p.is_file()}


def audit_existing(output, old, official, bridge_module, write_json):
    import numpy as np
    from bert_figure3_validation import aggregate
    all_rows, audits = [], []
    for summary in sorted((RUN / "figure3_validation").glob("*/summary.json")):
        saved = _bert_paths().loads_result_json(summary.read_text())
        if not saved.get("rows"):
            continue
        identity = _bert_paths().loads_result_json((summary.parent / "identity.json").read_text())
        cache, differences = {}, []
        failures = []
        for row in saved["rows"]:
            mode = "default" if row["error_mode"] == "remove" else row["error_mode"]
            case = f"k{row['top_k_per_layer']:03d}_start{row['start_layer']:02d}_{mode}_{row['method']}"
            if case not in cache:
                records = []
                for batch in sorted((summary.parent / "cases" / case).glob("batch_*.json")):
                    records.extend(_bert_paths().loads_result_json(batch.read_text()))
                baseline = []
                for batch in sorted((summary.parent / "cases" / f"baseline_start_{row['start_layer']:02d}").glob("batch_*.json")):
                    baseline.extend(_bert_paths().loads_result_json(batch.read_text()))
                base = {r["sample_id"]: r for r in baseline}
                if len(records) != len(identity["evaluation_ids"]) or [r["sample_id"] for r in records] != identity["evaluation_ids"]:
                    failures.append(case + ": sample identity/order mismatch")
                if len(set(r["sample_id"] for r in records)) != len(records):
                    failures.append(case + ": duplicate sample IDs")
                for r in records:
                    b = base.get(r["sample_id"], {})
                    if any(r.get(k) != b.get(k) for k in ["original_index", "target_class", "fm", "fempty"]):
                        failures.append(case + ": baseline/target mismatch")
                        break
                cache[case] = (records, {s["group"]: s for s in aggregate(records, official[3])})
            records, stats = cache[case]
            stat = stats[row["group"]]
            subset = [r for r in records if row["group"] == "overall" or r["target_class"] == (0 if row["group"] == "negative" else 1)]
            signed = np.array([r["fc"] * (2 * r["target_class"] - 1) for r in subset])
            comp_signed = np.array([r["fccomp"] * (2 * r["target_class"] - 1) for r in subset])
            for k in ["fm", "fc", "fempty", "fccomp", "faithfulness", "completeness", "denominator"]:
                if row[k] is not None and stat[k] is not None:
                    differences.append(abs(row[k] - stat[k]))
            all_rows.append(dict(experiment=summary.parent.name, complete=saved.get("complete"), **row,
                faithfulness_plus_completeness_minus_one=None if stat["faithfulness"] is None else stat["faithfulness"] + stat["completeness"] - 1,
                C_positive_prediction_fraction=float((signed > 0).mean()),
                C_class1_minus_class0_mean=float(signed.mean()), C_class1_minus_class0_std=float(signed.std()),
                complement_positive_prediction_fraction=float((comp_signed > 0).mean())))
        source_checks = {p: bridge_module.digest(Path(p)) == v for p, v in identity["sources"].items() if Path(p).exists()}
        audits.append(dict(experiment=summary.parent.name, complete=saved.get("complete"), rows=len(saved["rows"]),
            conditions=len(cache), maximum_recomputed_numeric_difference=max(differences, default=0),
            failures=failures, current_sources_match_recorded=source_checks,
            model=identity["model"], sae_hashes=identity["sae_hashes"], reference_ids=identity["reference_ids"],
            samples=len(identity["evaluation_ids"]),
            reference_cache=_bert_paths().loads_result_json((summary.parent / "reference_info.json").read_text())["cache"]))
    dump_csv(output / "stage1_all_existing_values.csv", all_rows)
    write_json(output / "stage1_audit.json", audits)
    say("STAGE1 " + json.dumps(dict(rows=len(all_rows), audits=[{k:v for k,v in a.items() if k in ['experiment','rows','conditions','maximum_recomputed_numeric_difference','failures']} for a in audits])))
    return all_rows, audits


def existing_control_block():
    """Execute the actual saved selection/control block, without any discovery."""
    source = (ROOT / "sfc_alti/causal_feature_selection.py").read_text()
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "validate_candidates")
    loop = next(n for n in function.body if isinstance(n, ast.For) and ast.unparse(n.target) == "(layer, sae)")
    start = next(i for i,n in enumerate(loop.body) if isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id == "eligible" for t in n.targets))
    end = next(i for i,n in enumerate(loop.body) if isinstance(n, ast.For) and ast.unparse(n.target) == "(name, values)")
    return compile(ast.Module(body=loop.body[start:end], type_ignores=[]), "<existing validate_candidates selection/control block>", "exec")


def rankings_and_controls(cfg, sets, output, write_json):
    import numpy as np
    with (RUN / "feature_effects.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    tables = defaultdict(list)
    for r in raw:
        row = dict(r)
        for key in ["layer", "feature_id", "n_samples"]:
            row[key] = int(row[key])
        for key in ["mean_effect", "firing_frequency", "mean_when_active"]:
            row[key] = float(row[key])
        tables[row["layer"]].append(row)
    code, by_k, details = existing_control_block(), {}, []
    for k in [32, 64, 128]:
        rng = np.random.default_rng(cfg["seed"])
        methods = {name:{} for name in ["selected", "random", "activation_matched"]}
        feasible = True
        for layer in range(12):
            table = tables[layer]
            stats = {key:{r["feature_id"]:r[key] for r in table} for key in ["firing_frequency", "mean_when_active"]}
            namespace = dict(np=np, config={**cfg,"selected_features_per_layer":k}, rng=rng,
                layer_table=table, stats=stats, universe=sets["all"][str(layer)])
            try:
                exec(code, namespace)
            except ValueError as error:
                details.append(dict(k=k,layer=layer,feasible=False,reason=str(error)))
                feasible = False
                break
            for name,key in [("selected","selected"),("random","random_set"),("activation_matched","matched")]:
                methods[name][str(layer)] = namespace[key]
            details.append(dict(k=k,layer=layer,feasible=True,ranked_candidates=len(table),
                eligible=len(namespace["eligible"]),alive=len(namespace["alive"]),
                selected_count=len(namespace["selected"]),pool=len(namespace["pool"]),
                minimum_abs_selected_effect=min(abs(r["mean_effect"]) for r in namespace["eligible"][:k]),
                K32_reproduces_existing={name:methods[name][str(layer)] == sets[name][str(layer)] for name in methods} if k==32 else None))
            if len(namespace["selected"]) != k:
                feasible = False
                break
        if feasible:
            by_k[k] = methods
    if 32 not in by_k or any(by_k[32][name] != sets[name] for name in by_k[32]):
        raise AssertionError("Reused K32 selection/control block differs from saved existing sets")
    for k,methods in by_k.items():
        assert all(methods["selected"][str(l)][:32] == sets["selected"][str(l)] for l in range(12))
        for l in range(12):
            chosen=set(methods["selected"][str(l)])
            assert not chosen.intersection(methods["random"][str(l)])
            assert not chosen.intersection(methods["activation_matched"][str(l)])
    write_json(output / "stage4_rankings_and_controls.json",dict(details=details,sets=by_k,
        scope="Existing causal ranking over 256 discovered candidates/layer; no full-dictionary causal ranking exists",
        no_new_scores=True,no_final_test_threshold_selection=True))
    return by_k, tables


def gpu_diagnosis(output, figure, options, bridge_module, official, cfg, manifest, write_json):
    import numpy as np
    import torch
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.sae_hooks import margin, capture, attention_module, output_hook
    from full_workflow_notebook import first_field
    from bert_figure3_validation import aggregate, roles_for
    parts=_bert_paths().loads_result_json((RUN / "data_partitions.json").read_text())
    old_identity=_bert_paths().loads_result_json((figure / "identity.json").read_text())
    ref_info=_bert_paths().loads_result_json((figure / "reference_info.json").read_text())
    model,tokenizer,metadata=load_model(cfg)
    assert metadata["model_fingerprint"] == old_identity["model"] == manifest["model"]["model_fingerprint"]
    reference_ids=set(old_identity["reference_ids"])
    rows=[r for r in parts["validation"] if r["sample_id"] not in reference_ids and len(tokenizer(r["text"])["input_ids"])<=cfg["max_length"]][:options.samples]
    if len(rows)!=options.samples:
        raise ValueError("Insufficient independent development rows")
    assert all(r["source"]=="glue:sst2:train" for r in rows)
    dev_hashes={r["text_hash"] for r in rows}
    assert not dev_hashes.intersection(old_identity["evaluation_hashes"])
    assert not dev_hashes.intersection(r["text_hash"] for r in parts["validation"] if r["sample_id"] in reference_ids)
    assert not dev_hashes.intersection(r["text_hash"] for role in ["discovery","causal_validation"] for r in parts[role])
    write_json(output/"development_identity.json",dict(samples=[{k:r[k] for k in ["sample_id","source","text_hash"]} for r in rows],
        source="first eligible unused tail of existing training-side validation partition",reference_overlap=0,
        original_final_test_overlap=0,discovery_overlap=0,causal_selection_overlap=0,labels_used=False,model=metadata,
        reference_cache=ref_info["cache"],original_reference_ids=old_identity["reference_ids"]))
    completions={l:_bert_paths().loads_result_json((RUN/"checkpoints"/f"layer_{l:02d}_{cfg['sae_hook']}"/"complete.json").read_text()) for l in range(12)}
    assert all(c["checkpoint_sha256"]==old_identity["sae_hashes"][str(l)] for l,c in completions.items())
    saes={l:load_sae(c,metadata,cfg["device"]) for l,c in completions.items()}
    sets=first_field(RUN/"causal_selection.json","feature_sets")
    reference=torch.load(ref_info["cache"],map_location="cpu",weights_only=True)
    class LogitBridge(bridge_module.BertBridge):
        def __init__(self,*args):
            super().__init__(*args)
            upstream=self.run
            def collect_logits(*args,**kwargs):
                arguments=list(args)
                arguments[6]=lambda wrapped:wrapped.output.logits
                return upstream(*arguments,**kwargs)
            self.run=collect_logits
    bridge=LogitBridge(model,tokenizer,saes,reference,cfg,official)
    def run_nodes(nodes,complement=False,subset=None,batch_size=None):
        current=rows if subset is None else subset
        pieces=[]
        for offset in range(0,len(current),batch_size or options.batch_size):
            group=current[offset:offset+(batch_size or options.batch_size)]
            batch=encode(tokenizer,[r["text"] for r in group],cfg,cfg["device"])
            target=torch.zeros(len(group),dtype=torch.long,device=cfg["device"])
            with torch.no_grad():
                logits=model(**batch).logits if nodes is None else bridge.evaluate(batch,target,nodes,complement)
            pieces.append(logits.detach().cpu())
        return torch.cat(pieces)
    original=run_nodes(None)
    target=original.argmax(-1)
    baseline_margin=margin(original,target)
    saved_logits={"A_original":original}
    stage2=[]
    empty_by_start={}
    for start in [4,0]:
        masks={"A_original":None,
               "B_all_features_and_errors":bridge.masks({},start,full=True),
               "C_all_features_mean_errors":bridge.masks({},start,full=True),
               "D_selected_mean_errors":bridge.masks(sets["selected"],start),
               "D_selected_keep_errors":bridge.masks(sets["selected"],start,error_in_c=True),
               "empty":bridge.masks({},start,empty=True)}
        for mask in masks["C_all_features_mean_errors"].values():
            mask.resc[:]=False
        for name,nodes in masks.items():
            logits=original if name=="A_original" else run_nodes(nodes)
            saved_logits[f"start{start}_{name}"]=logits
            if name=="empty": empty_by_start[start]=margin(logits,target)
            for group,kind in [("overall",None),("negative",0),("positive",1)]:
                which=torch.ones(len(rows),dtype=torch.bool) if kind is None else target==kind
                if not which.any(): continue
                delta=(logits-original).abs()
                row=dict(start_layer=start,state=name,group=group,n=int(which.sum()),
                    mean_margin=float(margin(logits,target)[which].mean()),
                    max_logit_error=float(delta[which].max()),mean_max_logit_error=float(delta[which].max(-1).values.mean()),
                    changed_predictions=int((logits.argmax(-1)[which]!=target[which]).sum()),
                    positive_prediction_fraction=float((logits.argmax(-1)[which]==1).float().mean()),
                    class1_minus_class0_std=float((logits[which,1]-logits[which,0]).std(unbiased=False)))
                stage2.append(row)
            say("STAGE2 "+json.dumps(stage2[-(3 if (target==0).any() and (target==1).any() else 2)]))
        full=saved_logits[f"start{start}_B_all_features_and_errors"]
        if not torch.allclose(full,original,atol=3e-5,rtol=2e-5):
            write_json(output/"stage2_failed_full_restore.json",dict(max_error=float((full-original).abs().max())))
            raise AssertionError("B failed to restore A: stop before interpreting feature sufficiency")
    for r in stage2:
        which=torch.ones(len(rows),dtype=torch.bool) if r["group"]=="overall" else target==(0 if r["group"]=="negative" else 1)
        fe=float(empty_by_start[r["start_layer"]][which].mean());fm=float(baseline_margin[which].mean())
        r.update(fempty=fe,fm=fm,normalized_recovery=(r["mean_margin"]-fe)/(fm-fe))
    dump_csv(output/"stage2_recovery.csv",stage2)
    write_json(output/"stage2_per_example_logits.json",dict(sample_ids=[r["sample_id"] for r in rows],
        fixed_targets=target.tolist(),logits={k:v.tolist() for k,v in saved_logits.items()}))
    say("STAGE2_COMPLETE")

    # Stage 3: existing capture/encode for actual latent occupancy on each dev text.
    activation_rows=[]
    with torch.no_grad():
        for sample,row in enumerate(rows):
            batch=encode(tokenizer,[row["text"]],cfg,cfg["device"])
            roles,active,content=roles_for(batch,tokenizer,cfg["max_length"])
            for layer,sae in saes.items():
                _,hidden=capture(model,batch,layer)
                z=sae.encode(hidden);ids=sets["selected"][str(layer)];selected=z[...,ids]
                fired=z>cfg["activation_floor"];fired_selected=selected>cfg["activation_floor"]
                active_selected=fired_selected[active]
                total_l0=float(fired[active].float().sum(-1).mean())
                selected_l0=float(active_selected.float().sum(-1).mean())
                activation_rows.append(dict(sample_id=row["sample_id"],target_class=int(target[sample]),layer=layer,
                    tokens=int(active.sum()),content_tokens=int(content.sum()),selected_features=len(ids),
                    selected_features_active_anywhere=int(active_selected.any(0).sum()),
                    selected_active_coordinates=int(active_selected.sum()),selected_coordinate_firing_rate=float(active_selected.float().mean()),
                    mean_total_l0=total_l0,mean_selected_l0=selected_l0,
                    selected_active_coordinate_coverage=selected_l0/max(total_l0,1e-12),
                    cls_selected_active=int(fired_selected[0,0].sum()),sep_selected_active=int(fired_selected[0,int(active.sum())-1].sum()),
                    cls_total_l0=int(fired[0,0].sum()),sep_total_l0=int(fired[0,int(active.sum())-1].sum()),
                    reconstruction_error_relative_norm=float((hidden-sae.decode(z))[active].norm()/hidden[active].norm())))
        dump_csv(output/"stage3_per_sample_layer_activations.csv",activation_rows)
    say("STAGE3_ACTIVATIONS_COMPLETE")
    # Independent one-forward algebra check using existing output_hook, not another evaluator.
    algebra=[]
    probes=rows[:2]
    batch=encode(tokenizer,[r["text"] for r in probes],cfg,cfg["device"])
    roles,active,content=roles_for(batch,tokenizer,cfg["max_length"])
    nodes=bridge.masks(sets["selected"],0)
    expected_layers=[]
    def native_hook(layer):
        def replace(hidden):
            sae=saes[layer];node=nodes[bridge.submodules[layer]]
            z=sae.encode(hidden);err=hidden-sae(hidden)
            zmean=bridge.reference[layer]["z"][roles];emean=bridge.reference[layer]["error"][roles]
            edited=torch.where(node.act[None,None,:],z,zmean)
            error=torch.where(node.resc,err,emean)
            changed=sae.decode(edited)+error
            result=torch.where(active[...,None],changed,hidden)
            expected_layers.append(layer)
            algebra.append(dict(layer=layer,hook=f"bert.encoder.layer.{layer}.attention.output.LayerNorm",
                mask_feature_ids=node.act.nonzero().flatten().tolist(),
                selected_ids_match=node.act.nonzero().flatten().tolist()==sorted(sets["selected"][str(layer)]),
                kept_latents_max_error=float((edited[...,node.act]-z[...,node.act]).abs().max()),
                replaced_latents_max_error=float((edited[...,~node.act]-zmean[...,~node.act]).abs().max()),
                padding_preserved_exact=bool(torch.equal(result[~active],hidden[~active])),
                cls_included=bool(active[:,0].all()),sep_roles=[int(roles[i,int(active[i].sum())-1]) for i in range(len(probes))],
                changed_valid_positions=int(((result-hidden).abs().max(-1).values>1e-6)[active].sum()),
                valid_positions=int(active.sum())))
            return result
        return replace
    with torch.no_grad(),ExitStack() as stack:
        for layer in range(12): stack.enter_context(output_hook(attention_module(model,layer),native_hook(layer)))
        native=model(**batch).logits.detach().cpu()
    upstream=run_nodes(nodes,subset=probes,batch_size=2)
    assert expected_layers==list(range(12))
    algebra_error=float((native-upstream).abs().max())
    assert torch.allclose(native,upstream,atol=3e-5,rtol=2e-5)
    complement_nodes={s:~n for s,n in nodes.items()}
    actual_complement=run_nodes(nodes,True,subset=probes,batch_size=2)
    explicit_complement=run_nodes(complement_nodes,subset=probes,batch_size=2)
    complement_error=float((actual_complement-explicit_complement).abs().max())
    assert torch.allclose(actual_complement,explicit_complement,atol=3e-5,rtol=2e-5)
    batch_checks=[]
    for name,mask,comp in [("A",None,False),("D",nodes,False),("complement",nodes,True),("empty",bridge.masks({},0,empty=True),False)]:
        together=run_nodes(mask,comp,subset=probes,batch_size=2)
        alone=run_nodes(mask,comp,subset=probes,batch_size=1)
        reversed_batch=run_nodes(mask,comp,subset=probes[::-1],batch_size=2).flip(0)
        batch_checks.append(dict(state=name,single_vs_batch_max_logit_error=float((together-alone).abs().max()),
            order_max_logit_error=float((together-reversed_batch).abs().max()),
            predictions_equal=bool(torch.equal(together.argmax(-1),alone.argmax(-1)))))
        assert torch.allclose(together,alone,atol=3e-5,rtol=2e-5)
        assert torch.allclose(together,reversed_batch,atol=3e-5,rtol=2e-5)
    # Position references and weighted-mean arithmetic: two samples only, no new reference policy.
    ref_rows=[r for r in parts["validation"] if r["sample_id"] in reference_ids]
    check_rows=ref_rows[:2]
    packed=encode(tokenizer,[r["text"] for r in check_rows],cfg,cfg["device"])
    packed_roles,packed_active,_=roles_for(packed,tokenizer,cfg["max_length"])
    mean_arithmetic=[]
    for layer in [0,11]:
        _,x=capture(model,packed,layer)
        with torch.no_grad(): z=saes[layer].encode(x)
        maximum=0.0
        for i,r in enumerate(check_rows):
            single=encode(tokenizer,[r["text"]],cfg,cfg["device"])
            _,xs=capture(model,single,layer)
            with torch.no_grad(): zs=saes[layer].encode(xs)
            n=int(packed_active[i].sum())
            maximum=max(maximum,float((zs[0]-z[i,:n]).abs().max()))
        mean_arithmetic.append(dict(layer=layer,packed_vs_single_features_max_error=maximum))
    write_json(output/"stage3_mapping_checks.json",dict(algebra=algebra,upstream_vs_existing_native_hook_max_logit_error=algebra_error,
        complement_flag_vs_explicit_masks_max_logit_error=complement_error,batch_checks=batch_checks,
        reference_position_checks=mean_arithmetic,
        role_rule="absolute position for content; CLS=0; SEP=max_length-1; PAD excluded; unseen content positions pooled",
        reference_counts=reference["counts"].tolist(),
        mean_reference_difference_from_official="fixed independent train-side reference, rather than patch/evaluation-distribution position means; same reference reused in all conditions"))
    say("STAGE3_COMPLETE "+json.dumps(dict(algebra_error=algebra_error,complement_error=complement_error,batch_checks=batch_checks)))

    ranked,tables=rankings_and_controls(cfg,sets,output,write_json)
    scan=[]
    for k,methods in ranked.items():
        for start in [4,0]:
            for mode in ["default","keep"]:
                for method,selected in methods.items():
                    nodes=bridge.masks(selected,start,error_in_c=mode=="keep")
                    logits=run_nodes(nodes);comp=run_nodes(nodes,True)
                    records=[dict(sample_id=r["sample_id"],target_class=int(target[i]),fm=float(baseline_margin[i]),
                        fempty=float(empty_by_start[start][i]),fc=float(margin(logits,target)[i]),
                        fccomp=float(margin(comp,target)[i])) for i,r in enumerate(rows)]
                    condition=f"k{k:03d}_start{start:02d}_{mode}_{method}"
                    write_json(output/"dev_cases"/(condition+".json"),dict(records=records,logits=logits.tolist(),complement_logits=comp.tolist()))
                    for stat in aggregate(records,official[3]):
                        scan.append(dict(k=k,start_layer=start,error_mode=mode,method=method,
                            feature_nodes=k*(12-start),error_nodes=(12-start if mode=="keep" else 0),**stat,
                            faithfulness_plus_completeness_minus_one=stat["faithfulness"]+stat["completeness"]-1))
                    dump_csv(output/"stage4_development_scan.csv",scan)
                    say("STAGE4 "+json.dumps(dict(condition=condition,**aggregate(records,official[3])[0])))
    write_json(output/"gpu_complete.json",dict(complete=True,development_samples=len(rows),actual_top_k=list(ranked),
        no_training=True,no_new_discovery=True,no_final_test_rerun=True))
    say("GPU_DIAGNOSIS_COMPLETE")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["audit","gpu"],required=True)
    parser.add_argument("--samples",type=int,default=16)
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--figure",default="42267c56667ab3d7")
    parser.add_argument("--output",default="figure3_42267c56667ab3d7_dev16_v1")
    options=parser.parse_args()
    if not 1<=options.samples<=32 or not 1<=options.batch_size<=4:
        parser.error("This diagnostic is bounded to <=32 dev rows and batch size <=4")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["HF_DATASETS_OFFLINE"]="1"
    from sfc_alti.config import setup_environment
    setup_environment()
    import bert_figure3_validation as existing
    from sfc_alti.io_utils import write_json, file_lock
    manifest=_bert_paths().loads_result_json((RUN/"manifest.json").read_text())
    cfg=dict(manifest["config"]);cfg["activation_floor"]=float(cfg["activation_floor"])
    cfg["revision"]=manifest["model"]["resolved_revision"]
    figure=RUN/"figure3_validation"/options.figure
    output=RUN/"faithfulness_diagnosis"/options.output
    output.mkdir(parents=True,exist_ok=True)
    (output/"dev_cases").mkdir(exist_ok=True)
    say("DIAGNOSIS_OUTPUT="+str(output))
    started=time.time()
    with file_lock(output/"diagnosis.lock"):
        protected_path=output/"protected_before.json"
        if not protected_path.exists(): write_json(protected_path,protection(figure,existing.digest))
        protected=_bert_paths().loads_result_json(protected_path.read_text())
        official=existing.official_functions(Path(cfg["sfc_root"]))
        write_json(output/f"execution_{options.phase}.json",dict(options=vars(options),
            diagnostic_script_sha256=existing.digest(Path(__file__)),existing_bridge_sha256=existing.digest(Path(existing.__file__))))
        if options.phase=="audit":
            audit_existing(output,figure,official,existing,write_json)
        else:
            if not (output/"stage1_audit.json").exists(): raise ValueError("Run audit before GPU diagnosis")
            gpu_diagnosis(output,figure,options,existing,official,cfg,manifest,write_json)
        changed=[p for p,h in protected.items() if not Path(p).exists() or existing.digest(Path(p))!=h]
        write_json(output/f"preservation_{options.phase}.json",dict(checked_files=len(protected),changed_files=changed,
            elapsed_seconds=time.time()-started))
        assert not changed,"Existing source/results changed: "+str(changed)
        say("PRESERVATION_PASSED "+str(len(protected)))


if __name__=="__main__":
    main()
