#!/usr/bin/env python3
"""Independent BERT-SST2 Concept IG workflow; existing repositories stay read-only."""
import argparse
import contextlib
import csv
import io
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
os.environ["HF_HUB_OFFLINE"]="1";os.environ["HF_DATASETS_OFFLINE"]="1"
from sfc_alti.config import setup_environment
setup_environment()
import torch
from sfc_alti.io_utils import read_json,write_json,canonical_hash,file_lock,bootstrap_ci
from sfc_alti.model_loader import load_model,encode
from sfc_alti.train_sae import load_sae
from sfc_alti.sae_hooks import margin,attention_module,output_hook
from sfc_alti.data_loader import text_hash
from sfc_alti.concept_integrated_gradients import ConceptIG,METHODS,NUMERICS,official_order,fit_frozen_weights
from full_workflow_notebook import first_field
import bert_figure3_validation as figure3
from official_comp_suff import upstream_evaluator,notebook_metrics,official_scores,working_directory,file_hash

RUN=ROOT/"results/bert/bert_sst2"
OLD=RUN/"official_protocol/first_1000_test/all"
DIAG=RUN/"faithfulness_diagnosis/figure3_42267c56667ab3d7_dev16_v1"
LEGACY=("original_alti","all_feature_alti","random_feature_alti","activation_matched_alti","sfc_gated_alti","feature_conditioned_alti")


class GateFailure(RuntimeError):pass


def say(value):print(value,flush=True)


def csv_write(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".csv.tmp")
    with temp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.replace(temp,path)


def atomic_npz(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:np.savez_compressed(stream,**arrays)
    os.replace(temporary,path)


def require_gate(path):
    if not path.exists() or not read_json(path).get("passed"):
        raise GateFailure("Required gate missing or failed: "+str(path))


def require_node_gate(ctx):
    """Keep strict defaults; explicit exploratory evaluation records failed F."""
    path=ctx.out/"stage_a_gate.json"
    if not path.exists():
        require_gate(path)
    gate=read_json(path)
    if gate.get("passed"):
        return True
    if ctx.config.get("node_gate_policy","strict")!="record_only":
        require_gate(path)
    write_json(ctx.out/"node_validation_policy.json",dict(
        evaluation_policy="exploratory",node_validation_passed=False,
        original_gate=str(path),original_gate_sha256=file_hash(path),reasons=gate.get("reasons",[]),
        node_gate_policy="record_only",numerical_and_architecture_checks_required=True))
    say("NODE_GATE_FAILED_RECORDED: continuing explicitly configured exploratory Comp/Suff")
    return False


def reuse_development_phase(ctx,phase):
    """Reuse passed science when ONLY downstream numerical/report settings change."""
    import shutil
    gate="stage_a_gate.json" if phase=="a" else "stage_b_gate.json"
    fields=["model","sae_hashes","selection_sha256","reference_sha256","dev_hashes"]
    for candidate in sorted(ctx.out.parent.glob("bert_sst2_layer11_cls_top32_*")):
        if candidate==ctx.out or not (candidate/gate).exists() or not (candidate/"identity.json").exists():continue
        old=read_json(candidate/"identity.json")
        if not all(old.get(k)==ctx.identity.get(k) for k in fields):continue
        if old["config"]["stageA_gate"]!=ctx.config["stageA_gate"]:continue
        unchanged=[ROOT/"scripts/bert_figure3_validation.py",ROOT/"sfc_alti/feature_ablation.py"]
        if not all(old["sources"].get(str(p))==ctx.identity["sources"].get(str(p)) for p in unchanged):continue
        if not read_json(candidate/gate).get("passed"):continue
        if phase=="a":
            names=[gate,"stage_a_records.json","layer11_validation.csv","layer11_paired_controls.csv","layer11_fixed_folds.csv"]
        else:
            core=str(ROOT/"sfc_alti/concept_integrated_gradients.py")
            if old["sources"].get(core)!=ctx.identity["sources"].get(core):continue
            if read_json(candidate/gate)["weight_sha256"]!=file_hash(candidate/"frozen_causal_weights.json"):continue
            names=[gate,"frozen_causal_weights.json","cls_feature_effects_and_weights.csv","cls_architecture_checks.json","cls_development_interventions.csv"]
        if not all((candidate/name).exists() for name in names):continue
        for name in names:
            if not (ctx.out/name).exists():shutil.copyfile(candidate/name,ctx.out/name)
        write_json(ctx.out/("reused_phase_"+phase+".json"),dict(source=str(candidate),unchanged_scientific_inputs=fields,
            reason="Only downstream numeric integration/report settings changed; original passed validation not repeated",
            checksums={name:file_hash(ctx.out/name) for name in names}))
        say("REUSED_PASSED_PHASE_"+phase.upper()+"="+str(candidate))
        return True
    return False


class Context:
    def __init__(self,args):
        from datasets import Dataset
        self.args=args;self.manifest=read_json(RUN/"manifest.json");self.cfg=dict(self.manifest["config"])
        self.cfg["activation_floor"]=float(self.cfg["activation_floor"])
        self.cfg["revision"]=self.manifest["model"]["resolved_revision"]
        self.model,self.tokenizer,self.metadata=load_model(self.cfg)
        if self.metadata["model_fingerprint"]!=self.manifest["model"]["model_fingerprint"]:raise ValueError("Frozen model mismatch")
        if len(self.cfg["sae_layers"])!=12:raise ValueError("Expected twelve preserved SAEs")
        self.completions={l:read_json(RUN/"checkpoints"/f"layer_{l:02d}_{self.cfg['sae_hook']}"/"complete.json") for l in range(12)}
        self.sets=first_field(RUN/"causal_selection.json","feature_sets")
        self.selected=self.sets["selected"]["11"];self.matched=self.sets["activation_matched"]["11"]
        if len(self.selected)!=32 or len(self.matched)!=32:raise ValueError("Expected existing Top32 and matched sets")
        self.sae=load_sae(self.completions[11],self.metadata,self.cfg["device"])
        if self.sae.dict_size!=49152:raise ValueError("Existing SAE dictionary mismatch")
        self.old_summary=read_json(OLD/"summary.json")
        self.old_alignment=read_json(OLD/"sample_alignment.json")
        self.parts=read_json(RUN/"data_partitions.json")
        refinfo=read_json(RUN/"figure3_validation/42267c56667ab3d7/reference_info.json")
        self.reference_path=Path(refinfo["cache"])
        self.official=figure3.official_functions(Path(self.cfg["sfc_root"]))
        val=Dataset.from_file(str(next((ROOT/"cache/datasets/glue/sst2").rglob("glue-validation.arrow"))))
        test=Dataset.from_file(str(next((ROOT/"cache/datasets/glue/sst2").rglob("glue-test.arrow"))))
        excluded={r["text_hash"] for rows in self.parts.values() for r in rows}
        excluded.update(text_hash(r["sentence"]) for r in test)
        eligible=[];length_skips=[];seen=set()
        for i,row in enumerate(val):
            h=text_hash(row["sentence"])
            if h in excluded or h in seen:continue
            if len(self.tokenizer(row["sentence"])["input_ids"])>200:length_skips.append(i);continue
            seen.add(h);eligible.append(dict(sample_id=f"sst2:concept_dev:{i}",original_index=i,text=row["sentence"],text_hash=h,role="validation",source="glue:sst2:validation"))
        self.dev=eligible[:args.dev_samples]
        if len(self.dev)<200:raise GateFailure(f"Only {len(self.dev)} independent eligible dev texts available; need >=200")
        self.test=[]
        for i in range(1000):
            row=test[i];ids=self.tokenizer(row["sentence"])["input_ids"]
            if len(ids)>200:continue
            self.test.append(dict(sample_id=f"sst2:official_test:{i}",original_index=i,text=row["sentence"],text_hash=text_hash(row["sentence"]),role="test",source="glue:sst2:test"))
        if [r["sample_id"] for r in self.test]!=[r["sample_id"] for r in self.old_alignment["included"]]:raise ValueError("Final sample alignment differs from old official baseline")
        self.numerics={**NUMERICS,"steps":args.ig_steps,"max_steps":args.max_ig_steps}
        self.config=dict(model="bert_sst2",layer=11,position=0,selected=self.selected,matched=self.matched,
            numerics=self.numerics,dev_samples=len(self.dev),formal_consider_first=1000,seed=42,bootstrap_repetitions=1000,
            baseline="content MASK word embedding; CLS/SEP unchanged; original position/type/mask retained",
            token_score="signed weighted sum; no absolute value; upstream dense-rank stable order",
            target="original predicted class, frozen along entire path",matched_target="unweighted sum; isolates selection vs unweighted selected",
            stageA_gate=dict(overall_f_min=.8,class_f_min=.7,prediction_agreement_min=.85,class_agreement_min=.8,
                             max_output_class_fraction_shift=.15,min_class_samples=40,min_fold_f=.7,
                             both_control_completeness_difference_ci_upper_below_zero=True),
            matrix_examples=2,individual_matrix_scope="two fixed dev examples, all tokens and all32; on-demand formal matrix supported")
        sources=[ROOT/"sfc_alti/concept_integrated_gradients.py",Path(__file__),ROOT/"scripts/official_comp_suff.py",
            ROOT/"scripts/bert_figure3_validation.py",ROOT/"sfc_alti/feature_ablation.py"]
        identity=dict(config=self.config,model=self.metadata["model_fingerprint"],
            sae_hashes={str(l):c["checkpoint_sha256"] for l,c in self.completions.items()},
            selection_sha256=file_hash(RUN/"causal_selection.json"),feature_effects_sha256=file_hash(RUN/"feature_effects.csv"),
            reference_sha256=file_hash(self.reference_path),dev_hashes=[r["text_hash"] for r in self.dev],
            final_ids=[r["sample_id"] for r in self.test],old_protocol=self.old_summary["protocol"],
            sources={str(p):file_hash(p) for p in sources})
        self.key=canonical_hash(identity)[:16]
        self.out=RUN/"concept_ig"/f"bert_sst2_layer11_cls_top32_{self.key}"
        self.out.mkdir(parents=True,exist_ok=True)
        self.identity=identity
        if (self.out/"identity.json").exists() and read_json(self.out/"identity.json")!=identity:raise ValueError("Run identity collision")
        write_json(self.out/"identity.json",identity)
        write_json(self.out/"fixed_samples.json",dict(development=self.dev,formal=self.test,
            independent_development_available=len(eligible),length_skipped_validation=length_skips,
            dev_overlap_with_sae_train_discovery_causal_reference_old_partitions_final_test=0,
            formal_previously_inspected=True,formal_note="Previously evaluated/analyzed for ALTI and Figure3; not an untouched blind test"))
        say("OUTPUT="+str(self.out))

    def native_again(self):
        self.model,self.tokenizer,metadata=load_model(self.cfg)
        assert metadata["model_fingerprint"]==self.metadata["model_fingerprint"]

    def engine(self):
        return ConceptIG(self.model,self.tokenizer,self.sae,self.selected,self.matched,
                         read_json(self.out/"frozen_causal_weights.json"),self.numerics)


def stage_a(ctx):
    # Default remains the frozen Layer11 workflow. Screening supplies an
    # explicit single layer or a jointly intervened set of retained layers.
    layers=getattr(ctx,"validation_layers",[11])
    saes=getattr(ctx,"saes",None) or {layers[0]:ctx.sae}
    tag="layer11" if layers==[11] else f"layer{layers[0]:02d}" if len(layers)==1 else "joint"
    gatepath=ctx.out/"stage_a_gate.json"
    if not gatepath.exists() and layers==[11]:reuse_development_phase(ctx,"a")
    if gatepath.exists():require_node_gate(ctx);say("REUSE "+tag+" validation");return
    cached=torch.load(ctx.reference_path,map_location="cpu",weights_only=True)
    reference={"layers":{layer:cached["layers"][layer] for layer in layers},"counts":cached["counts"]}
    class LogitsBridge(figure3.BertBridge):
        def __init__(self,*args):
            super().__init__(*args);upstream=self.run
            def logits_run(*args,**kwargs):
                values=list(args);values[6]=lambda wrapped:wrapped.output.logits
                return upstream(*values,**kwargs)
            self.run=logits_run
    bridge=LogitsBridge(ctx.model,ctx.tokenizer,saes,reference,ctx.cfg,ctx.official)
    conditions=[(method,mode) for mode in ["default","keep"] for method in ["selected","random","activation_matched"]]
    all_records={f"{method}_{mode}":[] for method,mode in conditions};full_errors=[]
    batch_size=getattr(ctx,"validation_batch_size",16)
    for offset in range(0,len(ctx.dev),batch_size):
        path=ctx.out/"stage_a_batches"/f"batch_{offset:04d}.json";rows=ctx.dev[offset:offset+batch_size]
        if path.exists():
            payload=read_json(path)
            if payload["sample_ids"]!=[r["sample_id"] for r in rows]:raise ValueError("Cached validation IDs differ")
        else:
            batch=encode(ctx.tokenizer,[r["text"] for r in rows],ctx.cfg,ctx.cfg["device"])
            with torch.no_grad():original=ctx.model(**batch).logits;targets=original.argmax(-1);fm=margin(original,targets)
            full=bridge.evaluate(batch,targets,bridge.masks({},min(layers),full=True))
            error=float((full-original).abs().max())
            if not torch.allclose(full,original,atol=3e-5,rtol=2e-5):raise GateFailure("All-node restoration failed")
            empty=bridge.evaluate(batch,targets,bridge.masks({},min(layers),empty=True));fe=margin(empty,targets)
            payload=dict(sample_ids=[r["sample_id"] for r in rows],full_max_logit_error=error,conditions={})
            for method,mode in conditions:
                nodes=bridge.masks({str(layer):ctx.sets[method][str(layer)] for layer in layers},min(layers),error_in_c=mode=="keep")
                logits=bridge.evaluate(batch,targets,nodes);comp=bridge.evaluate(batch,targets,nodes,True)
                fc=margin(logits,targets);fccomp=margin(comp,targets)
                payload["conditions"][f"{method}_{mode}"]=[dict(sample_id=r["sample_id"],target_class=int(targets[i]),
                    fm=float(fm[i]),fempty=float(fe[i]),fc=float(fc[i]),fccomp=float(fccomp[i]),
                    C_predicted_class=int(logits[i].argmax()),complement_predicted_class=int(comp[i].argmax()),
                    original_logits=original[i].tolist(),C_logits=logits[i].tolist(),complement_logits=comp[i].tolist()) for i,r in enumerate(rows)]
            write_json(path,payload)
        full_errors.append(payload["full_max_logit_error"])
        for key in all_records:all_records[key].extend(payload["conditions"][key])
        if hasattr(ctx,"validation_progress"):ctx.validation_progress(min(offset+batch_size,len(ctx.dev)),len(ctx.dev))
        say(f"{tag.upper()}_VALIDATION {min(offset+batch_size,len(ctx.dev))}/{len(ctx.dev)}")
    results=[];rng=np.random.default_rng(42)
    for key,records in all_records.items():
        method,mode=key.rsplit("_",1)
        stats=figure3.aggregate(records,ctx.official[3])
        for stat in stats:
            subset=[r for r in records if stat["group"]=="overall" or r["target_class"]==(0 if stat["group"]=="negative" else 1)]
            denominator=np.array([r["fm"]-r["fempty"] for r in subset]);num=np.array([r["fc"]-r["fempty"] for r in subset]);cn=np.array([r["fccomp"]-r["fempty"] for r in subset])
            ratios=[]
            for _ in range(1000):
                ix=rng.integers(0,len(subset),len(subset));den=denominator[ix].mean()
                ratios.append([num[ix].mean()/den,cn[ix].mean()/den])
            bounds=np.quantile(ratios,[.025,.975],axis=0)
            results.append(dict(method=method,error_mode=mode,**stat,faithfulness_ci_low=float(bounds[0,0]),faithfulness_ci_high=float(bounds[1,0]),
                completeness_ci_low=float(bounds[0,1]),completeness_ci_high=float(bounds[1,1]),
                prediction_agreement=float(np.mean([r["C_predicted_class"]==r["target_class"] for r in subset])),
                complement_prediction_agreement=float(np.mean([r["complement_predicted_class"]==r["target_class"] for r in subset])),
                original_positive_fraction=float(np.mean([r["target_class"]==1 for r in subset])),
                C_positive_fraction=float(np.mean([r["C_predicted_class"]==1 for r in subset]))))
    if getattr(ctx,"diagnostic_only",False):
        csv_write(ctx.out/(tag+"_validation.csv"),results)
        write_json(ctx.out/"stage_a_records.json",all_records)
        write_json(ctx.out/"diagnostic_complete.json",dict(complete=True,samples=len(ctx.dev),
            scientific_gate_evaluated=False,full_restore_max_logit_error=max(full_errors)))
        ctx.native_again()
        return
    reasons=[];rules=ctx.config["stageA_gate"]
    selected=[r for r in results if r["method"]=="selected" and r["error_mode"]=="default"]
    for r in selected:
        if r["denominator_unstable"]:reasons.append("Unstable denominator: "+r["group"])
        if r["faithfulness"] is None:continue
        if r["faithfulness"]<(rules["overall_f_min"] if r["group"]=="overall" else rules["class_f_min"]):reasons.append("Low faithfulness: "+r["group"])
        if r["prediction_agreement"]<(rules["prediction_agreement_min"] if r["group"]=="overall" else rules["class_agreement_min"]):reasons.append("Class retention failed: "+r["group"])
        if r["group"]!="overall" and r["n"]<rules["min_class_samples"]:reasons.append("Insufficient class population")
        if abs(r["C_positive_fraction"]-r["original_positive_fraction"])>rules["max_output_class_fraction_shift"]:reasons.append("Output class collapse: "+r["group"])
    paired=[];source=all_records["selected_default"]
    for method in ["random","activation_matched"]:
        control=all_records[method+"_default"]
        for group,target in [("overall",None),("negative",0),("positive",1)]:
            ix=[i for i,r in enumerate(source) if target is None or r["target_class"]==target]
            den=np.array([source[i]["fm"]-source[i]["fempty"] for i in ix]);difference=np.array([source[i]["fccomp"]-control[i]["fccomp"] for i in ix])
            vals=[]
            for _ in range(1000):
                draw=rng.integers(0,len(ix),len(ix));vals.append(difference[draw].mean()/den[draw].mean())
            lo,hi=np.quantile(vals,[.025,.975]);paired.append(dict(control=method,group=group,delta_completeness=float(difference.mean()/den.mean()),ci_low=float(lo),ci_high=float(hi)))
            if hi>=0:reasons.append("Completeness does not beat "+method+" / "+group)
    folds=[]
    for fold in range(4):
        group=[r for i,r in enumerate(source) if i%4==fold];s=figure3.aggregate(group,ctx.official[3])[0]
        folds.append(dict(fold=fold,**s))
        if s["faithfulness"]<rules["min_fold_f"]:reasons.append("Unstable fixed fold "+str(fold))
    csv_write(ctx.out/(tag+"_validation.csv"),results);csv_write(ctx.out/(tag+"_paired_controls.csv"),paired)
    csv_write(ctx.out/(tag+"_fixed_folds.csv"),folds)
    write_json(ctx.out/"stage_a_records.json",all_records)
    write_json(gatepath,dict(passed=not reasons,reasons=reasons,samples=len(ctx.dev),rules=rules,full_restore_max_logit_error=max(full_errors),
                            ids_frozen=True,primary_error_mode="default",retention_is_vs_original_prediction=True))
    ctx.native_again()
    passed=require_node_gate(ctx);say("STAGE_A_PASS" if passed else "STAGE_A_FAILED_EXPLORATORY_CONTINUATION")


def stage_weights(ctx):
    require_node_gate(ctx)
    path=ctx.out/"stage_b_gate.json"
    if not path.exists():reuse_development_phase(ctx,"b")
    if path.exists():require_gate(path);say("REUSE CLS validation and causal weights");return
    if (ctx.out/"frozen_causal_weights.json").exists():weights=read_json(ctx.out/"frozen_causal_weights.json")
    else:
        say("Reading only saved Layer11/CLS causal interventions; no new feature discovery")
        weights=fit_frozen_weights(getattr(ctx,"selection_path",RUN/"causal_selection.json"),ctx.selected,ctx.parts["causal_validation"],bootstrap_ci)
        weights["selection_sha256"]=ctx.identity["selection_sha256"]
        write_json(ctx.out/"frozen_causal_weights.json",weights)
    csv_write(ctx.out/"cls_feature_effects_and_weights.csv",weights["feature_effects"])
    records=read_json(ctx.out/"stage_a_records.json")["selected_default"]
    probes=[]
    for target in [0,1]:probes.extend([ctx.dev[i] for i,r in enumerate(records) if r["target_class"]==target][:2])
    checks=[];effects=[]
    from sfc_alti.feature_ablation import ablate_nodes
    for r in probes:
        batch=encode(ctx.tokenizer,r["text"],ctx.cfg,ctx.cfg["device"])
        with torch.no_grad():original=ctx.model(**batch).logits
        def zero_non_cls(hidden):
            changed=hidden.clone();changed[:,1:]=0;return changed
        with torch.no_grad(),output_hook(attention_module(ctx.model,11),zero_non_cls):changed=ctx.model(**batch).logits
        error=float((changed-original).abs().max())
        if error>2e-6:raise GateFailure("Non-CLS final-position changes influence classification: architecture assumption invalid")
        checks.append(dict(sample_id=r["sample_id"],target_class=int(original.argmax(-1)),non_CLS_zero_all_hidden_max_logit_error=error))
        for row in ablate_nodes(ctx.model,batch,ctx.sae,11,[(0,f) for f in ctx.selected],batch_size=16,reference="zero"):
            effects.append(dict(sample_id=r["sample_id"],**row))
    for target in [0,1]:
        if not any(r["target_class"]==target and abs(r["delta_margin"])>2e-6 for r in effects):raise GateFailure("No observed CLS effect in class "+str(target))
    write_json(ctx.out/"cls_architecture_checks.json",checks);csv_write(ctx.out/"cls_development_interventions.csv",effects)
    write_json(path,dict(passed=True,architecture=ctx.model.__class__.__name__,hook="bert.encoder.layer.11.attention.output.LayerNorm",
        classifier_reads_CLS=True,non_CLS_isolation_pass=True,weights_source="original independent causal_validation; no new dev fit",
        coefficients_frozen_along_path=True,weight_sha256=file_hash(ctx.out/"frozen_causal_weights.json")))
    say("STAGE_B_PASS")


def official_evaluate(ctx,row,methods,directory):
    """Call the EXISTING official adapter unchanged, one checkpointable example."""
    from datasets import Dataset
    # Legacy callers retain their SST2 filenames. Configured callers supply the
    # dataset label; model, tokenizer, text and perturbation math remain shared.
    dataset_name=getattr(ctx,"evaluation_dataset","sst2")
    prefix="bert_"+dataset_name
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"data").mkdir(exist_ok=True)
    payload={"ours" if k=="original_alti" else k:[np.asarray(v["scores"])] for k,v in methods.items()}
    temp=directory/"data"/(prefix+"_attributions.npy.tmp")
    with temp.open("wb") as stream:np.save(stream,payload)
    os.replace(temp,directory/"data"/(prefix+"_attributions.npy"))
    dataset=Dataset.from_dict({"sentence" if dataset_name=="sst2" else "text":[row["text"]],"label":[-1]})
    evaluate=upstream_evaluator(ctx.cfg["alti_root"],ctx.model,ctx.tokenizer,dataset,list(payload))
    with contextlib.redirect_stdout(io.StringIO()):
        for kind in ["comp","suff"]:
            args=SimpleNamespace(model="bert",dataset=dataset_name,samples=1,fidelity_type=kind,bins=True,max_len=getattr(ctx,"evaluation_max_length",200),max_skip=30,test=False)
            with working_directory(directory):evaluate(args)
    comp=read_json(directory/"data/AUPC"/(prefix+"_comp_bins.json"))
    suff=read_json(directory/"data/AUPC"/(prefix+"_suff_bins.json"))
    metrics=notebook_metrics(comp,suff)
    return dict(sample_id=row["sample_id"],metrics={name:{kind:metrics[key][kind]["per_sample"][0] for kind in ["comp","suff"]}
        for name,key in [(m,"ours" if m=="original_alti" else m) for m in methods]},
        curves={name:{"comp":comp["ours" if name=="original_alti" else name][0],"suff":suff["ours" if name=="original_alti" else name][0]} for name in methods})


def stage_preflight(ctx):
    stage_a(ctx);stage_weights(ctx)
    gatepath=ctx.out/"preflight_gate.json"
    if gatepath.exists():require_gate(gatepath);say("REUSE IG and protocol preflight");return
    engine=ctx.engine();records=read_json(ctx.out/"stage_a_records.json")["selected_default"]
    chosen=[]
    for target in [0,1]:chosen.extend([i for i,r in enumerate(records) if r["target_class"]==target][:2])
    examples=[];linearity=[];regression=[]
    for i in chosen:
        row=ctx.dev[i];ids=ctx.tokenizer(row["text"])["input_ids"];target=records[i]["target_class"]
        case=ctx.out/"preflight"/f"dev_{row['original_index']:04d}";case.mkdir(parents=True,exist_ok=True)
        methods={}
        for name in METHODS:
            path=case/(name+".json")
            result=read_json(path) if path.exists() else engine.attribute(ids,target,name)
            write_json(path,result);methods[name]=result
        batch=encode(ctx.tokenizer,row["text"],ctx.cfg,ctx.cfg["device"])
        scores,logits=official_scores(ctx.model,batch,ctx.cfg["alti_root"])
        methods["original_alti"]={"scores":scores.tolist()}
        if i==chosen[0] or i==chosen[2]:
            matrix_path=case/"token_feature_ig.npz"
            if not matrix_path.exists():
                matrix,check=engine.feature_matrix(ids,target,ctx.numerics["max_steps"])
                atomic_npz(matrix_path,ig=matrix,feature_ids=np.asarray(ctx.selected),token_ids=np.asarray(ids),
                           weights=np.asarray(engine.weights["coefficients"][str(target)]))
                check["matrix_sha256"]=file_hash(matrix_path)
                write_json(case/"linearity_check.json",check)
            if read_json(case/"linearity_check.json")["matrix_sha256"]!=file_hash(matrix_path):raise ValueError("Matrix integrity failure")
            linearity.append(read_json(case/"linearity_check.json"))
        result=official_evaluate(ctx,row,methods,case/"official_evaluation")
        # Score-renaming regression: duplicated upstream ALTI scores MUST produce identical curves.
        duplicate={"original_alti":methods["original_alti"],"protocol_copy":{"scores":methods["original_alti"]["scores"]}}
        repeated=official_evaluate(ctx,row,duplicate,case/"protocol_regression")
        if repeated["curves"]["original_alti"]!=repeated["curves"]["protocol_copy"]:raise AssertionError("Official method renaming changes evaluation")
        if repeated["curves"]["original_alti"]!=result["curves"]["original_alti"]:raise AssertionError("Official per-sample evaluator inconsistent")
        write_json(case/"official_metrics.json",result)
        example=dict(sample_id=row["sample_id"],original_index=row["original_index"],target_class=target,input_ids=ids,
            tokens=ctx.tokenizer.convert_ids_to_tokens(ids),methods=methods,case=str(case),official_metrics=result["metrics"])
        write_json(case/"example.json",example);examples.append(example)
        regression.append(dict(sample_id=row["sample_id"],passed=True,evaluator="existing official_comp_suff.upstream_evaluator + notebook_metrics"))
        say("IG_PREFLIGHT "+row["sample_id"])
    if any(e["methods"]["sfc_concept_ig"]["all_zero_attribution"] for e in examples):raise GateFailure("Primary IG is all zero on a preflight example")
    write_json(ctx.out/"preflight_examples.json",examples)
    write_json(gatepath,dict(passed=True,examples=len(examples),all32_linearity_checks=linearity,official_regression=regression,
                            original_embedding_endpoint_checked=True,nonfinite_or_incomplete_IG_policy="raise; never silently drop",
                            node_validation_passed=read_json(ctx.out/"stage_a_gate.json")["passed"],
                            node_gate_policy=ctx.config.get("node_gate_policy","strict")))
    frozen=dict(config=ctx.config,input_identity=ctx.identity,weights=read_json(ctx.out/"frozen_causal_weights.json"),
                no_test_tuning=True,formal_previously_inspected=True)
    write_json(ctx.out/"method_frozen.json",frozen)
    say("PREFLIGHT_PASS: method frozen before formal IG")


def cached_attribute(ctx,path,row,ids,target,method,engine):
    expected=dict(run_key=ctx.key,sample_id=row["sample_id"],text_hash=row["text_hash"],input_ids=ids,target_class=target,method=method)
    if path.exists():
        saved=read_json(path)
        if saved["input"]!=expected or saved["checksum"]!=canonical_hash(saved["result"]):raise ValueError("Attribution cache identity/integrity failure: "+str(path))
        return saved["result"]
    result=engine.attribute(ids,target,method)
    write_json(path,dict(input=expected,result=result,checksum=canonical_hash(result)))
    return result


def formal_run(ctx,phase="both"):
    require_gate(ctx.out/"preflight_gate.json")
    if not (ctx.out/"method_frozen.json").exists():raise GateFailure("Method was not frozen")
    engine=ctx.engine();done=0
    old_root=Path(getattr(ctx,"baseline_dir",OLD))
    for row in ctx.test:
        index=row["original_index"];old=read_json(old_root/"attributions"/f"sample_{index:05d}.json")
        ids=ctx.tokenizer(row["text"])["input_ids"]
        if old["sample_id"]!=row["sample_id"] or old["input_ids"]!=ids or old["text_hash"]!=row["text_hash"]:raise ValueError("Old/new attribution sample mismatch")
        if old["model_fingerprint"]!=ctx.metadata["model_fingerprint"]:raise ValueError("Old/new frozen classifier mismatch")
        case=ctx.out/"formal"/f"sample_{index:05d}"
        methods={}
        for name in METHODS:
            path=case/(name+".json")
            if phase=="evaluate" and not path.exists():raise FileNotFoundError("Missing completed attribution: "+str(path))
            methods[name]=cached_attribute(ctx,path,row,ids,old["target_class"],name,engine)
        if phase!="attribute":
            scores_hash=canonical_hash({m:methods[m]["scores"] for m in METHODS})
            path=case/"official_metrics.json"
            if path.exists():
                result=read_json(path)
                if result["scores_hash"]!=scores_hash or result["sample_id"]!=row["sample_id"]:raise ValueError("Cached evaluation mismatch")
                if result["checksum"]!=canonical_hash(result["evaluation"]):raise ValueError("Cached evaluation checksum failure")
            else:
                with torch.no_grad():
                    prediction=ctx.model(input_ids=torch.tensor([ids],device=ctx.cfg["device"])).logits
                if int(prediction.argmax(-1))!=old["target_class"]:raise ValueError("Original target changed before official evaluation")
                if abs(float(prediction.softmax(-1)[0,old["target_class"]])-old["original_probability"])>1e-5:raise ValueError("Original probability changed")
                evaluated=official_evaluate(ctx,row,methods,case/"official")
                write_json(path,dict(sample_id=row["sample_id"],scores_hash=scores_hash,evaluation=evaluated,checksum=canonical_hash(evaluated)))
        done+=1
        write_json(ctx.out/"progress.json",dict(phase=phase,completed_samples=done,expected_samples=len(ctx.test),last_sample=row["sample_id"],
            formal_evaluation_complete=phase!="attribute" and done==len(ctx.test)))
        if done==1 or done%10==0:say(f"CONCEPT_IG_{phase.upper()} {done}/{len(ctx.test)}")
    say("FORMAL_STAGE_COMPLETE="+phase)


def collect_comparison(ctx):
    from scipy.stats import spearmanr
    legacy=tuple(getattr(ctx,"baseline_methods",LEGACY))
    references=[name for name in ("original_alti","feature_conditioned_alti") if name in legacy]
    records=[];positions={r["sample_id"]:i for i,r in enumerate(ctx.old_alignment["included"])}
    old_root=Path(getattr(ctx,"baseline_dir",OLD))
    prefix="bert_"+getattr(ctx,"evaluation_dataset","sst2")
    oldmetrics=read_json(old_root/"per_sample_metrics.json")
    oldcurves={kind:read_json(old_root/"data/AUPC"/f"{prefix}_{kind}_bins.json") for kind in ["comp","suff"]}
    values={m:{"comp":[],"suff":[]} for m in legacy+METHODS};curves={m:{"comp":[],"suff":[]} for m in values}
    rank_rows=[];costs={m:[] for m in values};memories={m:[] for m in METHODS};ig_rows=[];sample_ids=[]
    for row in ctx.test:
        case=ctx.out/"formal"/f"sample_{row['original_index']:05d}";p=case/"official_metrics.json"
        if not p.exists():continue
        saved=read_json(p);evaluation=saved["evaluation"]
        if saved["checksum"]!=canonical_hash(evaluation):raise ValueError("Formal evaluation checksum mismatch")
        old=read_json(old_root/"attributions"/f"sample_{row['original_index']:05d}.json");j=positions[row["sample_id"]]
        samples={name:old["methods"][name] for name in legacy}
        for name in METHODS:
            data=read_json(case/(name+".json"))
            if data["checksum"]!=canonical_hash(data["result"]):raise ValueError("Formal attribution checksum mismatch")
            samples[name]=data["result"]
            ig_rows.append(dict(sample_id=row["sample_id"],target_class=old["target_class"],method=name,**{k:data['result'][k] for k in
                ["ig_steps","completeness_delta","completeness_abs_error","completeness_tolerance","all_zero_attribution","runtime_seconds","peak_gpu_memory_bytes"]}))
            memories[name].append(data["result"]["peak_gpu_memory_bytes"])
        for name in values:
            key="ours" if name=="original_alti" else name
            for kind in ["comp","suff"]:
                values[name][kind].append(oldmetrics[key][kind]["per_sample"][j] if name in legacy else evaluation["metrics"][name][kind])
                curves[name][kind].append(oldcurves[kind][key][j] if name in legacy else evaluation["curves"][name][kind])
            costs[name].append(samples[name].get("runtime_seconds",float("nan")))
            for reference in references:
                a=np.asarray(samples[name]["scores"])[1:-1];b=np.asarray(samples[reference]["scores"])[1:-1]
                constant=len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0
                rho=None if constant else float(spearmanr(a,b).statistic)
                aa=official_order(samples[name]["scores"]);bb=official_order(samples[reference]["scores"])
                result=dict(sample_id=row["sample_id"],method=name,reference=reference,spearman=rho,constant_scores=constant)
                for k in [5,10]:
                    take=min(k,len(aa));intersection=len(set(aa[:take])&set(bb[:take]));union=len(set(aa[:take])|set(bb[:take]))
                    result[f"top{k}_overlap"]=intersection/max(take,1);result[f"top{k}_jaccard"]=intersection/max(union,1)
                rank_rows.append(result)
        sample_ids.append(row["sample_id"])
    if not sample_ids:return None
    output=[]
    for name,v in values.items():
        row=dict(method=name,N=len(sample_ids))
        for kind in ["comp","suff"]:
            own=bootstrap_ci(v[kind],42,1000)
            row.update({kind:own["mean"],kind+"_ci_low":own["ci_low"],kind+"_ci_high":own["ci_high"]})
            for reference,tag in [("original_alti","vs_alti"),("feature_conditioned_alti","vs_d2")]:
                if reference not in values:continue
                ci=bootstrap_ci(np.asarray(v[kind])-np.asarray(values[reference][kind]),42,1000)
                row.update({f"delta_{kind}_{tag}":ci["mean"],f"delta_{kind}_{tag}_ci_low":ci["ci_low"],f"delta_{kind}_{tag}_ci_high":ci["ci_high"]})
        row.update(mean_attribution_seconds=float(np.mean(costs[name])),peak_gpu_memory_bytes=max(memories[name]) if name in METHODS else None,
            timing_note="new end-to-end attribution; shared loaded BERT/SAE memory" if name in METHODS else "historical cache; guided times include shared intervention union; peak memory unavailable")
        output.append(row)
    pairwise=[]
    for a,b,label in [("sfc_concept_ig","sfc_concept_ig_unweighted","causal_weighting"),
        ("sfc_concept_ig_unweighted","matched_feature_concept_ig","feature_selection_unweighted"),
        ("sfc_concept_ig","feature_conditioned_alti","vs_existing_D2")]:
        if a not in values or b not in values:continue
        for kind in ["comp","suff"]:
            ci=bootstrap_ci(np.asarray(values[a][kind])-np.asarray(values[b][kind]),42,1000)
            pairwise.append(dict(comparison=label,method=a,reference=b,metric=kind,**ci))
    csv_write(ctx.out/"comparison.csv",output);csv_write(ctx.out/"paired_method_contrasts.csv",pairwise)
    csv_write(ctx.out/"token_ranking_diagnostics.csv",rank_rows);csv_write(ctx.out/"ig_completeness_and_cost.csv",ig_rows)
    summary=dict(complete=len(sample_ids)==len(ctx.test),N=len(sample_ids),expected_N=len(ctx.test),sample_ids=sample_ids,
        methods=output,contrasts=pairwise,mean_curves={m:{k:np.mean(v,axis=0).tolist() for k,v in kinds.items()} for m,kinds in curves.items()},
        rank_summary=[dict(method=m,reference=ref,mean_spearman=float(np.mean([r["spearman"] for r in rank_rows if r["method"]==m and r["reference"]==ref and r["spearman"] is not None])) if any(r["method"]==m and r["reference"]==ref and r["spearman"] is not None for r in rank_rows) else None,
            mean_top5_overlap=float(np.mean([r["top5_overlap"] for r in rank_rows if r["method"]==m and r["reference"]==ref]))) for m in values for ref in references],
        ig_max_abs_delta=max(r["completeness_abs_error"] for r in ig_rows),ig_all_zero_count=sum(r["all_zero_attribution"] for r in ig_rows),
        formal_previously_inspected=True,aggregation="five nonzero-bin drops / 6; exact existing upstream evaluator")
    write_json(ctx.out/"formal_summary.json",summary)
    return summary


def figures(ctx,summary=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir=ctx.out/"figures";figdir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(figdir/(name+".png"),dpi=170,bbox_inches="tight")
        fig.savefig(figdir/(name+".pdf"),bbox_inches="tight");plt.close(fig)
    path=ctx.out/"layer11_validation.csv"
    if path.exists():
        import pandas as pd
        frame=pd.read_csv(path);colors={"selected":"#C86C2E","random":"#526A8A","activation_matched":"#4B8A75"}
        fig,axes=plt.subplots(2,3,figsize=(14,7),squeeze=False)
        for col,group in enumerate(["overall","negative","positive"]):
            for row,metric in enumerate(["faithfulness","completeness"]):
                ax=axes[row,col]
                for index,name in enumerate(colors):
                    item=frame[(frame.method==name)&(frame.group==group)&(frame.error_mode=="default")].iloc[0]
                    value=float(item[metric]);lo=float(item[metric+"_ci_low"]);hi=float(item[metric+"_ci_high"])
                    ax.errorbar(index,value,yerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt="o",color=colors[name],capsize=4)
                ax.axhline(1 if row==0 else 0,color="#777777",ls="--",lw=1)
                ax.set_xticks(range(3),[f"SFC{len(ctx.selected)}",f"Random{len(ctx.selected)}",f"Matched{len(ctx.matched)}"]);ax.set_title(group+" | "+metric);ax.grid(axis="y",alpha=.2)
        fig.suptitle(f"Layer11 / fixed Top{len(ctx.selected)} | independent dev n={len(ctx.dev)} | paired sample bootstrap 95% CI")
        fig.tight_layout();save(fig,"layer11_faithfulness_completeness")
        fig,ax=plt.subplots(figsize=(9,4))
        for j,name in enumerate(colors):
            values=[frame[(frame.method==name)&(frame.group==g)&(frame.error_mode=="default")].iloc[0].prediction_agreement for g in ["overall","negative","positive"]]
            ax.bar(np.arange(3)+(j-1)*.23,values,width=.23,label=name,color=colors[name])
        ax.set_xticks(range(3),["Overall","Original negative","Original positive"]);ax.set_ylim(0,1.05)
        ax.set_ylabel("Agreement with original prediction");ax.legend();fig.tight_layout();save(fig,"layer11_prediction_retention")
    path=ctx.out/"preflight_examples.json"
    if path.exists():
        for number,example in enumerate(read_json(path)):
            case=Path(example["case"]);matrix=case/"token_feature_ig.npz"
            tokens=example["tokens"]
            if matrix.exists():
                with np.load(matrix,allow_pickle=False) as arrays:ig=arrays["ig"];weights=arrays["weights"];features=arrays["feature_ids"]
                panels=math.ceil(len(tokens)/40);fig,axes=plt.subplots(panels,1,figsize=(14,7*panels),squeeze=False)
                weighted=ig*weights[None,:];bound=max(float(np.abs(weighted).max()),1e-12)
                for p,ax in enumerate(axes[:,0]):
                    begin=p*40;end=min(len(tokens),begin+40)
                    image=ax.imshow(weighted[begin:end].T,aspect="auto",cmap="RdBu_r",vmin=-bound,vmax=bound)
                    ax.set_xticks(range(end-begin),tokens[begin:end],rotation=75,ha="right",fontsize=8)
                    ax.set_yticks(range(len(features)),[str(x) for x in features],fontsize=7);ax.set_ylabel("Layer11 / CLS feature ID")
                    fig.colorbar(image,ax=ax,label="Signed causal-weighted feature IG")
                fig.suptitle(example["sample_id"]+f" | full WordPiece × {len(features)} concept matrix");fig.tight_layout();save(fig,f"token_concept_ig_dev_{number}")
                matrix_rows=[dict(position=i,token=token,**{f"feature_{int(f)}":float(ig[i,j]) for j,f in enumerate(features)}) for i,token in enumerate(tokens)]
                csv_write(case/"token_feature_ig.csv",matrix_rows)
            fig,axes=plt.subplots(2,1,figsize=(max(10,min(18,len(tokens)*.3)),7))
            for name in ["original_alti"]+list(METHODS):
                scores=np.asarray(example["methods"][name]["scores"]);scale=max(float(np.abs(scores).max()),1e-12)
                axes[0].plot(range(len(tokens)),scores/scale,marker=".",label=name)
                order=official_order(scores);ranks=np.full(len(tokens),np.nan)
                for r,p in enumerate(order,1):ranks[p]=r
                axes[1].plot(range(len(tokens)),ranks,marker=".",label=name)
            axes[0].set_ylabel("Score / own max absolute score");axes[0].axhline(0,color="grey",lw=.5)
            axes[1].set_ylabel("Token rank (1=highest)");axes[1].invert_yaxis()
            for ax in axes:ax.set_xticks(range(len(tokens)),tokens,rotation=75,ha="right",fontsize=8);ax.grid(axis="y",alpha=.2)
            axes[0].legend(fontsize=8);fig.suptitle(example["sample_id"]+" | display normalization only; evaluation uses raw signed scores")
            fig.tight_layout();save(fig,f"alti_concept_rank_dev_{number}")
    if summary:
        fig,axes=plt.subplots(1,2,figsize=(14,5))
        for name,curves in summary["mean_curves"].items():
            p0=curves["comp"][0]
            for ax,kind in zip(axes,["comp","suff"]):ax.plot([0,.01,.05,.1,.2,.5],p0-np.asarray(curves[kind]),marker=".",label=name)
        for ax,kind in zip(axes,["comp","suff"]):
            ax.set(xlabel="Fraction of content WordPieces",ylabel="Original-class probability drop",title=kind+f" | same N={summary['N']}")
            ax.grid(alpha=.2)
        axes[1].legend(bbox_to_anchor=(1.02,1),loc="upper left",fontsize=8);fig.tight_layout();save(fig,"official_comp_suff_curves")
        fig,axes=plt.subplots(1,2,figsize=(14,5));rows=summary["methods"];names=[r["method"] for r in rows]
        for ax,kind in zip(axes,["comp","suff"]):
            vals=[r[kind] for r in rows];low=[max(0,r[kind]-r[kind+"_ci_low"]) for r in rows];high=[max(0,r[kind+"_ci_high"]-r[kind]) for r in rows]
            ax.errorbar(vals,range(len(rows)),xerr=[low,high],fmt="o",capsize=3)
            ax.set_yticks(range(len(rows)),names,fontsize=8);ax.set_xlabel(kind+" | sample bootstrap 95% CI");ax.grid(axis="x",alpha=.2)
        fig.tight_layout();save(fig,"all_method_comp_suff")
        fig,axes=plt.subplots(1,2,figsize=(14,5))
        axes[0].barh(names,[r["mean_attribution_seconds"] for r in rows],color=["#C86C2E" if r['method'] in METHODS else "#8796AA" for r in rows])
        axes[0].set_xlabel("Mean attribution seconds (historical timings have different shared-work scope)")
        known=[r for r in rows if r["peak_gpu_memory_bytes"] is not None]
        axes[1].barh([r["method"] for r in known],[r["peak_gpu_memory_bytes"]/1024**3 for r in known],color="#C86C2E")
        axes[1].set_xlabel("Peak allocated GPU GiB; historical peak memory unavailable")
        fig.suptitle("Cost disclosure; cached old guided timings include the shared intervention union")
        fig.tight_layout();save(fig,"runtime_gpu_memory")


def report(ctx):
    summary=collect_comparison(ctx);figures(ctx,summary)
    def gate(name):
        p=ctx.out/name
        return ("PASS" if read_json(p).get("passed") else "FAIL") if p.exists() else "PENDING"
    gates={name:gate(path) for name,path in [("Layer11","stage_a_gate.json"),("CLS effects / weights","stage_b_gate.json"),("Concept IG / protocol","preflight_gate.json")]}
    rows=[]
    if summary:
        for r in summary["methods"]:
            rows.append(f"| {r['method']} | {r['comp']:.6f} | {r['suff']:.6f} | {r['delta_comp_vs_alti']:+.6f} | {r['delta_suff_vs_alti']:+.6f} | {r['N']} |")
    validation="Not run"
    p=ctx.out/"layer11_validation.csv"
    if p.exists():
        with p.open() as stream:rr=list(csv.DictReader(stream))
        validation="\n".join(f"- {r['method']} / {r['error_mode']} / {r['group']}: F={float(r['faithfulness']):.6f}, Comp={float(r['completeness']):.6f}, prediction agreement={float(r['prediction_agreement']):.4f}, n={r['n']}" for r in rr)
    failures=read_json(ctx.out/"failure.json") if (ctx.out/"failure.json").exists() else None
    weights=read_json(ctx.out/"frozen_causal_weights.json") if (ctx.out/"frozen_causal_weights.json").exists() else None
    baseline_note="Formal 1000-sample Concept IG evaluation has NOT run. Old six-method values alone are not a comparison with Concept IG."
    if summary:baseline_note=f"Formal comparison {'complete' if summary['complete'] else 'PARTIAL'}: common N={summary['N']} / expected {summary['expected_N']}."
    answers=[
        "Layer11 fixed-set stability: "+gates['Layer11']+"; complete overall/class/fold tables in layer11_validation.csv and layer11_fixed_folds.csv.",
        "Completeness vs random/matched: paired ratio bootstrap in layer11_paired_controls.csv; gate requires upper95% CI of selected-minus-control below0 in each original-prediction stratum.",
        "Individual CLS effects: cls_feature_effects_and_weights.csv contains all32 IDs, active sample counts, signed measured margins, bootstrap CIs, and identification flags. Four dev probes and non-CLS isolation are separate checks; no claim that every selected feature is independently significant.",
        "Token→concept: "+gates['Concept IG / protocol']+"; Captum completeness, embedding endpoint, and two all32-feature weighted-sum linearity checks required. Heatmaps/matrices cover two predeclared dev examples; every formal example stores its complete WordPiece scores and order.",
        "Ranking differences vs ALTI: "+("token_ranking_diagnostics.csv and formal_summary.json (Spearman with ties, Top5/10 overlap/Jaccard)." if summary else "PENDING formal evaluation; dev ranking charts are exploratory only."),
        "Comp/Suff improvement: "+("comparison.csv reports paired95% CIs vs ALTI and D2; no superiority claim from means alone." if summary else "NOT YET MEASURED on the formal1000; no invented result."),
        "Causal weighting vs generic SAE attribution: "+("paired_method_contrasts.csv separates weighted-vs-unweighted and selected-unweighted-vs-matched-unweighted." if summary else "PENDING; three methods are implemented/frozen but no claimed improvement."),
        "Better than existing D2: "+("use delta_comp_vs_d2 and delta_suff_vs_d2 CIs; both desired directions must be supported before a joint superiority claim." if summary else "UNKNOWN until the aligned formal evaluation completes."),
        "Cost: new IG records contain end-to-end attribution seconds and peak allocated GPU bytes. Historical guided timings include a shared intervention union and lack peak memory; they are not an optimized like-for-like benchmark.",
        "Causal interpretation: validated final-layer node set + independent finite-ablation output coefficients + differentiable token→concept IG. This does NOT establish a jointly validated full Token→Concept→Output path or a12-layer sparse edge circuit."
    ]
    causal_summary="Not yet evaluated."
    if weights:
        lines=[]
        for target in [0,1]:
            items=[r for r in weights["feature_effects"] if r["target_class"]==target]
            affected=[r["feature_id"] for r in items if r["has_measured_nonzero_effect"]]
            supported=[r["feature_id"] for r in items if r["ci_excludes_zero"]]
            lines.append(f"- Original class{target}: measured nonzero CLS intervention effect IDs {affected}; descriptive bootstrap CI excludes0 for {supported}. These are not multiplicity-adjusted feature-selection tests; no IDs are changed.")
        causal_summary="\n".join(lines)
    if summary:
        main=next(r for r in summary["methods"] if r["method"]=="sfc_concept_ig")
        def compare(tag):
            c=f"delta_comp_{tag}";s=f"delta_suff_{tag}"
            supported=main[c+"_ci_low"]>0 and main[s+"_ci_high"]<0
            return f"Joint improvement supported={supported}: ΔComp={main[c]:+.6f} [{main[c+'_ci_low']:+.6f}, {main[c+'_ci_high']:+.6f}]; ΔSuff={main[s]:+.6f} [{main[s+'_ci_low']:+.6f}, {main[s+'_ci_high']:+.6f}]."
        answers[4]="Ranking vs ALTI: "+str(next(r for r in summary["rank_summary"] if r["method"]=="sfc_concept_ig" and r["reference"]=="original_alti"))+". Full paired ranks in token_ranking_diagnostics.csv."
        answers[5]="Versus Original ALTI: "+compare("vs_alti")
        answers[6]="Weighting/selection controls: "+json.dumps([r for r in summary["contrasts"] if r["comparison"]!="vs_existing_D2"])+". Means alone do not establish the source of any improvement."
        answers[7]="Versus D2: "+compare("vs_d2")
        answers[8]=f"Primary attribution cost: mean {main['mean_attribution_seconds']:.6f}s/sample; peak {main['peak_gpu_memory_bytes']/1024**3:.3f} allocated GiB. Old shared-work timing scope differs. IG maximum absolute completeness error {summary['ig_max_abs_delta']:.6g}; all-zero method/sample results {summary['ig_all_zero_count']} (retained/flagged)."
    answer_text="\n".join(f"{i}. {s}" for i,s in enumerate(answers,1))
    runtime=""
    if (ctx.out/"execution_status.json").exists():runtime=json.dumps(read_json(ctx.out/"execution_status.json"),ensure_ascii=False)
    text=f"""# SFC_CONCEPT_IG_EXPERIMENT_REPORT

Project: `{ROOT}`. Output: `{ctx.out}`.

## Status

Gates: {json.dumps(gates)}. {baseline_note}

{('Failure/stop evidence: '+json.dumps(failures,ensure_ascii=False)) if failures else ''}

## Fixed protocol and provenance

- BERT `{ctx.metadata['checkpoint']}`, revision `{ctx.metadata['resolved_revision']}`, frozen FP32; model fingerprint `{ctx.metadata['model_fingerprint']}`.
- All12 original SAEs remain intact. Only existing layer11 SAE/CLS/Top32 is used as the main input-attribution target. IDs: `{ctx.selected}`.
- Development: {len(ctx.dev)} fixed unused GLUE validation texts; excluded SAE train, discovery, causal-validation, reference, all old data partitions and the complete GLUE test split. No true labels used for sampling/weights/target. Independent available pool: {read_json(ctx.out/'fixed_samples.json')['independent_development_available']}.
- Formal: original test order first1000, length includingCLS/SEP>200 skipped without refill; identical IDs/model/original target as the six cached methods. These1000 have already been examined for ALTI/Figure3 and are NOT an untouched blind test.
- Baseline: `[CLS] [MASK]…[MASK] [SEP]` in WORD embeddings; position/type embeddings added exactly once by BERT; attention unchanged. Existing ALTI helper returns full embeddings, so reusing that helper with inputs_embeds would double-add position processing; this necessary word-embedding adaptation is checked against raw-model logits.
- Captum IntegratedGradients with adaptive composite Gauss-Legendre quadrature on the same straight embedding path: initial{ctx.numerics['steps']} nodes, 10-point panels, internal batch10, development-fixed maximum{ctx.numerics['max_steps']} evaluated nodes. Refine the panel with the largest completeness residual. Both global residual and the sum of absolute panel residuals must satisfy the unchanged tolerance .005+.03×abs(endpoint difference). Full32 diagnostics use shared exact batched VJPs and an independent Captum aggregate on identical panels. No tolerance/feature tuning on test.
- Signed per-class finite-ablation coefficients are fit from existing independent causal_validation, CLS-only, using sum(delta_z*delta_margin)/sum(delta_z²), with near-zero/insufficient-data flags. L1-normalized once per class. Original predicted class chooses a fixed vector, frozen for the whole path; the derivative of this discrete route is not attributed. Coefficients are secant approximations, not a universally identified local linear causal law.
- Three new methods: selected weighted; selected unweighted; matched unweighted. The latter pair isolates feature selection; the former pair isolates weighting. Signed WordPiece scores are ranked directly, without taking abs(). CLS/SEP get zero IG because their word embeddings are identical on both endpoints and are removed by official ordering.
- Official Comp/Suff calls existing `official_comp_suff.upstream_evaluator()` (actual author aupc.py, only method list adaption), `notebook_metrics()`: exact ranks, ceil ratios, perturbation IDs/order, probability envelopes, five nonzero drops divided by6.
- Full token×all32 IG matrices are generated for two fixed dev examples and on demand through `--stage matrix --sample-index`. Formal1000 uses three aggregate targets, rather than32 complete integrations per sample. Every formal token score, full ranking, special-token flag, numerical delta and cost is saved with checksums.

## Development Layer11 validation

{validation}

## Same-sample official comparison

| Method | Comp ↑ | Suff ↓ | ΔComp vs ALTI | ΔSuff vs ALTI | N |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows) if rows else '| Concept IG methods | pending | pending | pending | pending | 0 |'}

Paired95% CIs are in comparison.csv / paired_method_contrasts.csv after any actual formal evaluation. Partial results use the same completed subset for ALL9 methods.

## Ten required answers

{answer_text}

## Measured individual CLS effects

{causal_summary}

## Files and reuse

New: `sfc_alti/concept_integrated_gradients.py`, `scripts/sfc_concept_ig_workflow.py`, `notebooks/06_BERT_SFC_Concept_IG.ipynb`.
Reused: frozen model/SAE loaders; first_field; Figure3 bridge, reference cache, aggregate and actual SFC ablation/normalization; existing ablate_nodes; output_hook; Captum; official ALTI scores/evaluator/summary; bootstrap_ci; all six old official caches. SFC/ALTI original repositories are read-only.

Resume: same immutable identity directory, per-method/per-sample checksums, per-batch Layer11 caches. Completed formal attributions/evaluations are not repeated. Code/config changes create a distinct hash namespace, never overwrite an older run.

Figures: `figures/layer11_faithfulness_completeness.*`, `layer11_prediction_retention.*`, `token_concept_ig_dev_*`, `alti_concept_rank_dev_*`; official curves and all-method plots appear after actual formal results.

Execution: `{runtime}`.

```bash
cd /root/autodl-tmp/SFC-ALTI
/root/autodl-tmp/envs/feature-circuits/bin/python -u scripts/sfc_concept_ig_workflow.py --stage all
```

For preflight only use `--stage preflight`; report only `--stage report`; optional extra matrix `--stage matrix --sample-index 0`. Formal execution is blocked unless all preceding gates pass. No training or new feature discovery exists in this entry point.
"""
    write=(ctx.out/"SFC_CONCEPT_IG_EXPERIMENT_REPORT.md");write.write_text(text,encoding="utf-8")
    say("REPORT="+str(write))


def on_demand_matrix(ctx,index):
    require_gate(ctx.out/"preflight_gate.json")
    if not 0<=index<1000:raise ValueError("sample-index outside original1000")
    row=next(r for r in ctx.test if r["original_index"]==index)
    old=read_json(OLD/"attributions"/f"sample_{index:05d}.json");engine=ctx.engine()
    matrix,check=engine.feature_matrix(old["input_ids"],old["target_class"],ctx.numerics["max_steps"])
    path=ctx.out/"extra_matrices"/f"sample_{index:05d}.npz"
    atomic_npz(path,ig=matrix,feature_ids=np.asarray(ctx.selected),token_ids=np.asarray(old["input_ids"]))
    write_json(path.with_suffix(".json"),dict(sample_id=row["sample_id"],check=check,matrix_sha256=file_hash(path)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["audit","validate","weights","preflight","attribute","evaluate","formal","all","report","matrix"],default="all")
    parser.add_argument("--dev-samples",type=int,default=256)
    parser.add_argument("--ig-steps",type=int,default=100)
    parser.add_argument("--max-ig-steps",type=int,default=6400)
    parser.add_argument("--sample-index",type=int,default=0)
    args=parser.parse_args()
    if not 200<=args.dev_samples<=300:parser.error("Independent development size must be200–300")
    if args.ig_steps<10 or args.max_ig_steps<args.ig_steps:parser.error("Invalid IG quadrature")
    ctx=Context(args);began=time.perf_counter();exit_code=0
    with file_lock(ctx.out/"run.lock"):
        try:
            if args.stage in ["validate","all"]:stage_a(ctx)
            if args.stage in ["weights","all"]:
                stage_a(ctx);stage_weights(ctx)
            if args.stage in ["preflight","all"]:stage_preflight(ctx)
            if args.stage in ["attribute","evaluate","formal","all"]:
                formal_run(ctx,"attribute" if args.stage=="attribute" else "evaluate" if args.stage=="evaluate" else "both")
            if args.stage=="matrix":on_demand_matrix(ctx,args.sample_index)
        except GateFailure as error:
            exit_code=4;write_json(ctx.out/"failure.json",dict(stage=args.stage,type=type(error).__name__,message=str(error),formal_stopped=True));say("GATE_FAIL="+str(error))
        except Exception as error:
            exit_code=1;write_json(ctx.out/"failure.json",dict(stage=args.stage,type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),formal_stopped=True));traceback.print_exc()
        finally:
            protected=read_json(DIAG/"protected_before.json");changed=[p for p,h in protected.items() if file_hash(p)!=h]
            write_json(ctx.out/"execution_status.json",dict(stage=args.stage,exit_code=exit_code,elapsed_seconds=time.perf_counter()-began,
                old_protected_files_checked=len(protected),old_files_changed=changed))
            if changed:raise AssertionError("Protected historical files changed")
            report(ctx)
    raise SystemExit(exit_code)


if __name__=="__main__":main()
