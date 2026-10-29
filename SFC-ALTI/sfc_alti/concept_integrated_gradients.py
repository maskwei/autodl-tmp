"""Frozen Layer-11/CLS concept IG; scalar integration uses Captum.

No classifier/SAE parameter updates. Signed scores are ranked without abs().
"""
from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from captum.attr import IntegratedGradients

METHODS=("sfc_concept_ig","sfc_concept_ig_unweighted","matched_feature_concept_ig")
NUMERICS=dict(steps=100,max_steps=6400,internal_batch_size=10,method="gausslegendre",local_order=10,
              quadrature="adaptive composite Captum Gauss-Legendre on the same straight path",
              completeness_atol=.005,completeness_rtol=.03,linearity_atol=2e-4,linearity_rtol=2e-4)


def official_order(scores):
    """Exact dense-rank/stable-sort ordering in upstream aupc.py."""
    from scipy.stats import rankdata
    ranks=rankdata(np.asarray(scores),method="dense",axis=-1)
    order=sorted(range(len(ranks)),key=lambda i:ranks[i],reverse=True)
    order.remove(0);order.remove(len(ranks)-1)
    return order


def effect_records(path):
    """Stream flat saved node records, without loading the GB-scale JSON array.

    Existing write_json serializes indent=2; fail if that documented format differs.
    This is an input reader, not a discovery or intervention implementation.
    """
    found=False;buffer=[];inside=False
    with Path(path).open() as stream:
        for line in stream:
            if not found:
                if line.strip()=='"node_effects": [':found=True
                continue
            if not inside:
                if line.startswith("  ]"):return
                if line.startswith("    {"):
                    inside=True;buffer=[line]
                elif line.strip():raise ValueError("Unexpected saved node-effect layout")
            else:
                buffer.append(line)
                if line.startswith("    }"):
                    raw="".join(buffer).rstrip().rstrip(",")
                    # Reject most non-CLS/non-final records before parsing fields.
                    if '"layer": 11,' in raw and '"token_position": 0,' in raw:
                        yield json.loads(raw)
                    inside=False
    raise ValueError("Missing or truncated saved node_effects array")


def fit_frozen_weights(path,feature_ids,causal_rows,bootstrap,seed=42,repetitions=1000):
    """Class-conditional through-origin secant fit from REAL independent ablations.

    beta[t,k] = sum(delta_z * delta_margin) / sum(delta_z**2).
    No abs(mean_effect), no final-test effects, no synthetic single-feature data.
    """
    wanted=set(feature_ids);ids={r["sample_id"] for r in causal_rows}
    observed={};classes={};records=[]
    for r in effect_records(path):
        if r["sample_id"] not in ids:raise ValueError("Unexpected causal-validation sample")
        if r["role"]!="causal_validation":raise ValueError("Weights must be validation-derived")
        classes.setdefault(r["sample_id"],int(r["target_class"]))
        if classes[r["sample_id"]]!=int(r["target_class"]):raise ValueError("Unstable original target")
        if int(r["feature_id"]) not in wanted:continue
        if r["reference_strategy"]!="zero":raise ValueError("Unexpected historical intervention reference")
        key=(r["sample_id"],int(r["feature_id"]))
        if key in observed:raise ValueError("Duplicate saved CLS intervention")
        observed[key]=r
    if set(classes)!=ids:raise ValueError("Cannot identify fixed original classes for all causal-validation rows")
    coefficients={};tables=[];minimum_difference=1e-6
    for target in [0,1]:
        group=sorted(s for s in ids if classes[s]==target)
        if len(group)<20:raise ValueError("Insufficient original-prediction stratum for causal weights")
        beta=[]
        for feature in feature_ids:
            active=[observed[(sid,feature)] for sid in group if (sid,feature) in observed]
            usable=[r for r in active if abs(r["feature_activation"]-r["reference_activation"])>minimum_difference]
            dz=np.asarray([r["feature_activation"]-r["reference_activation"] for r in usable],float)
            dm=np.asarray([r["delta_margin"] for r in usable],float)
            denominator=float(dz@dz)
            identified=len(usable)>=3 and denominator>1e-6
            value=float(dz@dm/denominator) if identified else 0.
            effects=[float(observed[(sid,feature)]["delta_margin"]) if (sid,feature) in observed else 0. for sid in group]
            ci=bootstrap(effects,seed,repetitions)
            tables.append(dict(target_class=target,feature_id=feature,n_class=len(group),n_observed=len(active),
                n_usable=len(usable),denominator_sum_delta_activation_squared=denominator,identified=identified,
                beta_raw=value,mean_delta_margin=ci["mean"],effect_ci_low=ci["ci_low"],effect_ci_high=ci["ci_high"],
                has_measured_nonzero_effect=any(abs(r["delta_margin"])>2e-6 for r in active),
                ci_excludes_zero=bool(ci["ci_low"]>0 or ci["ci_high"]<0),
                inactive_missing_note="Absent below historical activation floor: zero-reference inactive coordinate, zero effect by protocol"))
            beta.append(value)
        beta=np.asarray(beta);normalizer=float(np.abs(beta).sum())
        if normalizer<=1e-8 or not np.isfinite(beta).all():raise ValueError("No identifiable signed causal weight in a class")
        coefficients[str(target)]=(beta/normalizer).tolist()
    for r in tables:r["beta_normalized"]=coefficients[str(r["target_class"])][feature_ids.index(r["feature_id"])]
    return dict(feature_ids=feature_ids,coefficients=coefficients,feature_effects=tables,
        source_samples=sorted(ids),class_counts={str(t):sum(v==t for v in classes.values()) for t in [0,1]},
        estimator="signed class-conditional through-origin least-squares finite-ablation secant; L1-normalized per class",
        not_local_derivative=True,unidentified_policy="coefficient zero; feature IDs remain fixed; identification flags retained",
        minimum_activation_difference=minimum_difference,minimum_active_observations=3,
        routing="original input prediction selects one frozen coefficient vector; routing held constant along the full IG path",
        labels_used=False,position=0,layer=11,not_from_final_test=True)


class ConceptIG:
    def __init__(self,model,tokenizer,sae,selected,matched,weights,numerics=None):
        from sfc_alti.sae_hooks import assert_frozen
        assert_frozen(model)
        if model.__class__.__name__!="BertForSequenceClassification":raise ValueError("Unverified classifier architecture")
        if any(p.requires_grad for p in sae.parameters()):raise ValueError("SAE must be frozen")
        self.model,self.tokenizer,self.sae=model,tokenizer,sae
        self.ids={"selected":list(selected),"matched":list(matched)}
        self.weights=weights;self.numerics=dict(NUMERICS if numerics is None else numerics)
        self.device=next(model.parameters()).device
        self.module=model.bert.encoder.layer[11].attention.output.LayerNorm

    def inputs(self,ids):
        ids=torch.as_tensor([ids],device=self.device,dtype=torch.long)
        baseline=ids.clone();baseline[:,1:-1]=self.tokenizer.mask_token_id
        with torch.no_grad():
            word=self.model.get_input_embeddings()(ids).detach()
            reference=self.model.get_input_embeddings()(baseline).detach()
        return ids,word,reference

    def concept_values(self,embedding,feature_ids):
        from sfc_alti.sae_hooks import output_hook
        values={}
        index=torch.as_tensor(feature_ids,device=self.device)
        def capture(output):
            # No detach: the encoder output remains differentiable to word embeddings.
            values["concepts"]=self.sae.encode(output[:,0,:])[:,index]
            return output
        size,length=embedding.shape[:2]
        with output_hook(self.module,capture):
            self.model(inputs_embeds=embedding,attention_mask=torch.ones((size,length),device=self.device,dtype=torch.long),
                token_type_ids=torch.zeros((size,length),device=self.device,dtype=torch.long),
                position_ids=torch.arange(length,device=self.device)[None].expand(size,-1))
        return values["concepts"]

    def target(self,embedding,feature_ids,coefficient):
        weight=torch.as_tensor(coefficient,device=self.device,dtype=embedding.dtype)
        return self.concept_values(embedding,feature_ids)@weight

    def scalar_panels(self,forward,word,base,intervals):
        """Captum integrates each segment; segment sums equal the original IG path."""
        result={};delta=word-base;order=self.numerics["local_order"]
        for offset in range(0,len(intervals),5):
            batch=intervals[offset:offset+5]
            low=torch.tensor([p[0] for p in batch],device=self.device,dtype=word.dtype)[:,None,None]
            high=torch.tensor([p[1] for p in batch],device=self.device,dtype=word.dtype)[:,None,None]
            with torch.enable_grad():
                values,errors=IntegratedGradients(forward).attribute(base+high*delta,baselines=base+low*delta,
                    n_steps=order,internal_batch_size=self.numerics["internal_batch_size"],method="gausslegendre",return_convergence_delta=True)
            if not torch.isfinite(values).all() or not torch.isfinite(errors).all():raise FloatingPointError("Nonfinite segment IG")
            scores=values.double().sum(-1).detach().cpu().numpy()
            for i,panel in enumerate(batch):result[panel]=(scores[i],float(errors[i]))
        return result

    def adaptive_scalar(self,forward,word,base,difference,budget):
        order=self.numerics["local_order"];initial=max(1,math.ceil(self.numerics["steps"]/order))
        intervals=[(i/initial,(i+1)/initial) for i in range(initial)]
        panels=self.scalar_panels(forward,word,base,intervals);spent=initial*order
        tolerance=self.numerics["completeness_atol"]+self.numerics["completeness_rtol"]*abs(difference)
        while True:
            scores=sum(v[0] for v in panels.values());bound=sum(abs(v[1]) for v in panels.values())
            error=abs(float(scores.sum())-difference)
            if bound<=tolerance and error<=tolerance:return scores,dict(nodes_evaluated=spent,active_nodes=len(panels)*order,
                intervals=list(panels),absolute_local_delta_bound=bound,error=error,tolerance=tolerance)
            if spent+2*order>budget:raise ArithmeticError(f"Adaptive IG completeness failed: error={error}, local_bound={bound}, tolerance={tolerance}, nodes={spent}")
            worst=max(panels,key=lambda p:abs(panels[p][1]));left,right=worst;middle=(left+right)/2
            children=self.scalar_panels(forward,word,base,[(left,middle),(middle,right)])
            del panels[worst];panels.update(children);spent+=2*order

    def attribute(self,ids,target_class,method,steps=None,feature_override=None,coefficient_override=None):
        if method not in METHODS:raise ValueError(method)
        torch.cuda.synchronize();began=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        tensor,word,base=self.inputs(ids)
        feature_ids=self.ids["matched" if method=="matched_feature_concept_ig" else "selected"]
        coeff=(self.weights["coefficients"][str(target_class)] if method=="sfc_concept_ig" else [1.]*len(feature_ids))
        if feature_override is not None:feature_ids=list(feature_override)
        if coefficient_override is not None:coeff=list(coefficient_override)
        def forward(embedding):return self.target(embedding,feature_ids,coeff)
        with torch.no_grad():
            start=float(forward(base).item());end=float(forward(word).item())
            original=self.model(tensor).logits
            endpoint=self.model(inputs_embeds=word).logits
        endpoint_error=float((original-endpoint).abs().max())
        if endpoint_error>3e-5:raise AssertionError("Word embedding endpoint differs from original classifier")
        if int(original.argmax(-1))!=target_class:raise ValueError("Original prediction changed")
        difference=end-start
        scores,quadrature=self.adaptive_scalar(forward,word,base,difference,int(steps or self.numerics["max_steps"]))
        count=quadrature["nodes_evaluated"];error=quadrature["error"];tolerance=quadrature["tolerance"]
        torch.cuda.synchronize();seconds=time.perf_counter()-began
        if len(ids)>2 and max(abs(scores[0]),abs(scores[-1]))>1e-8:raise AssertionError("Fixed special word embeddings must receive zero IG")
        all_zero=bool(np.max(np.abs(scores))<1e-14)
        if all_zero and abs(difference)>tolerance:raise ArithmeticError("Zero attribution with nonzero concept difference")
        return dict(scores=scores.tolist(),order=official_order(scores),feature_ids=feature_ids,coefficients=coeff,
            ig_steps=count,ig_method=self.numerics["method"],baseline="MASK word embeddings for content; CLS/SEP unchanged; position/type embeddings preserved once",
            endpoint_target=end,baseline_target=start,endpoint_difference=difference,
            completeness_delta=float(scores.sum()-difference),completeness_abs_error=error,completeness_tolerance=tolerance,
            quadrature=quadrature,
            completeness_pass=True,all_zero_attribution=all_zero,endpoint_max_logit_error=endpoint_error,
            special_tokens_excluded_from_ranking=[0,len(ids)-1],ranking="signed sum across embedding dimensions, descending; stable dense-rank ties",
            runtime_seconds=seconds,peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()))

    def feature_matrix(self,ids,target_class,steps):
        _,word,base=self.inputs(ids);delta=(word-base).detach();features=self.ids["selected"];width=len(features)
        with torch.no_grad():difference=(self.concept_values(word,features)-self.concept_values(base,features))[0].double().cpu().numpy()
        tolerance=self.numerics["completeness_atol"]+self.numerics["completeness_rtol"]*np.abs(difference)
        order=self.numerics["local_order"];nodes,gauss_weights=np.polynomial.legendre.leggauss(order)
        def evaluate_panel(panel):
            left,right=panel;size=right-left
            alphas=left+(nodes+1)*size/2;ws=gauss_weights*size/2
            integral=torch.zeros((width,len(ids)),device=self.device,dtype=torch.float64)
            for offset in range(0,order,2):
                a=torch.tensor(alphas[offset:offset+2],device=self.device,dtype=torch.float32)
                w=torch.tensor(ws[offset:offset+2],device=self.device,dtype=torch.float64)
                embedding=(base+a[:,None,None]*delta).detach().requires_grad_(True)
                with torch.enable_grad():
                    values=self.concept_values(embedding,features)
                    basis=torch.eye(width,device=self.device)[:,None,:].expand(width,len(a),width)
                    gradients=torch.autograd.grad(values,embedding,grad_outputs=basis,is_grads_batched=True)[0]
                if not torch.isfinite(gradients).all():raise FloatingPointError("Nonfinite per-feature IG gradient")
                integral+=((gradients.double()*delta[None]).sum(-1)*w[None,:,None]).sum(1)
            with torch.no_grad():
                ends=self.concept_values(torch.cat([base+left*delta,base+right*delta]),features).double().cpu().numpy()
            matrix=integral.T.cpu().numpy();local_error=matrix.sum(0)-(ends[1]-ends[0])
            return matrix,local_error
        initial=max(1,math.ceil(self.numerics["steps"]/order));panels={(i/initial,(i+1)/initial):None for i in range(initial)}
        for panel in panels:panels[panel]=evaluate_panel(panel)
        spent=initial*order
        while True:
            matrix=sum(v[0] for v in panels.values());error=np.abs(matrix.sum(0)-difference)
            bound=sum(np.abs(v[1]) for v in panels.values())
            if np.all(error<=tolerance) and np.all(bound<=tolerance):break
            if spent+2*order>steps:raise ArithmeticError(f"Per-feature adaptive IG failed at {spent} nodes; max error={error.max()}, failed={int((error>tolerance).sum())}")
            worst=max(panels,key=lambda p:float(np.max(np.abs(panels[p][1])/tolerance)))
            left,right=worst;middle=(left+right)/2
            children={(left,middle):evaluate_panel((left,middle)),(middle,right):evaluate_panel((middle,right))}
            del panels[worst];panels.update(children);spent+=2*order
        weights=np.asarray(self.weights["coefficients"][str(target_class)])
        aggregate_panels=self.scalar_panels(lambda x:self.target(x,features,weights),word,base,list(panels))
        aggregate=sum(v[0] for v in aggregate_panels.values())
        linear_error=float(np.max(np.abs(matrix@weights-aggregate)));scale=max(float(np.max(np.abs(aggregate))),1e-8)
        linear_tolerance=self.numerics["linearity_atol"]+self.numerics["linearity_rtol"]*scale
        if linear_error>linear_tolerance:raise AssertionError(f"Aggregate/per-feature IG mismatch: {linear_error}>{linear_tolerance}")
        return matrix,dict(max_error=linear_error,tolerance=linear_tolerance,passed=True,
            features=[dict(feature_id=f,completeness_abs_error=float(error[i]),completeness_tolerance=float(tolerance[i]),completeness_pass=True) for i,f in enumerate(features)],
            nodes_evaluated=spent,active_nodes=len(panels)*order,intervals=list(panels),
            aggregate_steps=len(panels)*order,all_32_features_compared=True,
            implementation="shared forward and batched exact VJPs for32 targets; independent Captum aggregate on identical final path panels")
