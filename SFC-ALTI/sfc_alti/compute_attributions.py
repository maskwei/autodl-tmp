import time
import numpy as np
import torch
from scipy.stats import spearmanr
from .alti_baseline import compute_alti
from .model_loader import encode
from .sae_hooks import capture
from .feature_ablation import ablate_nodes
from .causal_feature_selection import active_nodes
from .sfc_gated_alti import gated_alti
from .feature_conditioned_alti import feature_conditioned_alti

METHODS=['original_alti','all_feature_alti','random_feature_alti','activation_matched_alti',
         'sfc_gated_alti','feature_conditioned_alti']

def content_positions(input_ids):
    if len(input_ids)<2:raise ValueError('BERT input must include boundary CLS/SEP')
    return list(range(1,len(input_ids)-1))

def token_order(scores,positions):
    array=np.asarray(scores,dtype=float)
    if not np.isfinite(array).all():raise FloatingPointError('Token scores must be finite')
    return sorted(positions,key=lambda i:(-float(array[i]),i))

def compare_rankings(baseline,scores,positions,k=5):
    a=token_order(baseline,positions);b=token_order(scores,positions)
    take=min(k,len(positions));aset=set(a[:take]);bset=set(b[:take])
    aa=np.asarray(baseline)[positions];bb=np.asarray(scores)[positions]
    if len(positions)<2:rho=None
    elif np.ptp(aa)==0 or np.ptp(bb)==0:rho=1. if np.array_equal(aa,bb) else None
    else:rho=float(spearmanr(aa,bb).statistic)
    return {'ranking_changed':a!=b,'top_k':take,'spearman_vs_original':rho,
            'top_k_jaccard_vs_original':len(aset&bset)/max(len(aset|bset),1),
            'positive_proportional_scaling_only':bool(np.allclose(aa/aa.sum(),bb/bb.sum(),atol=1e-7,rtol=1e-5)) if aa.sum()>0 and bb.sum()>0 else False}

def serializable_result(value):
    return {key:(item.detach().cpu().tolist() if isinstance(item,torch.Tensor) else item)
            for key,item in value.items()}

def compute_sample(model,tokenizer,row,saes,selection,discovery,config,metadata):
    batch=encode(tokenizer,row['text'],config,next(model.parameters()).device)
    ids=batch['input_ids'][0].tolist();tokens=tokenizer.convert_ids_to_tokens(ids)
    if ids[0]!=tokenizer.cls_token_id or ids[-1]!=tokenizer.sep_token_id:
        raise ValueError('Expected single-sequence BERT CLS...SEP')
    start=time.perf_counter();alti=compute_alti(model,batch,config['alti_root']);baseline_seconds=time.perf_counter()-start
    target=int(alti.logits.argmax(-1).item())
    original_probability=float(alti.logits.softmax(-1)[0,target])
    methods={'original_alti':{'scores':alti.scores.tolist(),'runtime_seconds':baseline_seconds}}
    requested=METHODS if config['method']=='all' else [config['method']]
    if any(name not in METHODS for name in requested):raise ValueError(f'Unknown method: {requested}')
    node_effects=[];intervention_seconds=0.
    if any(name!='original_alti' for name in requested):
        if selection is None or not saes:raise FileNotFoundError('Guided methods need trained SAEs and validation-selected feature sets')
        start=time.perf_counter()
        for layer,sae in saes.items():
            stats=discovery['layers'][str(layer)]
            union=sorted(set().union(*(selection['feature_sets'][name].get(str(layer),[]) for name in ['selected','random','activation_matched','all'])))
            reference=stats['mean_activation'] if config['ablation_reference']=='mean' else None
            _,x=capture(model,batch,layer)
            with torch.no_grad():features=sae.encode(x)
            nodes=active_nodes(features,union,config,reference)
            effects=ablate_nodes(model,batch,sae,layer,nodes,config['ablation_batch_size'],config['ablation_reference'],reference)
            for effect in effects:effect.update(sample_id=row['sample_id'],role=row['role'])
            node_effects.extend(effects)
        intervention_seconds=time.perf_counter()-start
        for name in requested:
            if name=='original_alti':continue
            start=time.perf_counter()
            if name=='sfc_gated_alti':
                result=gated_alti(alti,node_effects,selection['feature_sets']['selected'],config['gated_mix'])
                feature_source='selected'
            else:
                feature_source={'all_feature_alti':'all','random_feature_alti':'random',
                    'activation_matched_alti':'activation_matched','feature_conditioned_alti':'selected'}[name]
                result=feature_conditioned_alti(alti,saes,node_effects,selection['feature_sets'][feature_source],config['activation_floor'])
            result['runtime_seconds']=baseline_seconds+intervention_seconds+time.perf_counter()-start
            result['runtime_note']='includes full shared-union intervention cost; not an optimized per-method benchmark'
            result['feature_source']=feature_source
            methods[name]=serializable_result(result)
    positions=content_positions(ids)
    for name,result in methods.items():
        if len(result['scores'])!=len(ids):raise AssertionError('Token alignment mismatch')
        result.update(compare_rankings(methods['original_alti']['scores'],result['scores'],positions))
        result['top_k_token_positions']=token_order(result['scores'],positions)[:min(5,len(positions))]
        result['top_k_tokens']=[tokens[p] for p in result['top_k_token_positions']]
    if config['method']!='all':methods={k:v for k,v in methods.items() if k in requested or k=='original_alti'}
    return {'sample_id':row['sample_id'],'role':row['role'],'text_hash':row['text_hash'],'label':row['label'],
        'input_ids':ids,'tokens':tokens,'target_class':target,'original_probability':original_probability,
        'original_logits':alti.logits[0].tolist(),'model_weights_sha256':metadata['weights_sha256'],
        'model_fingerprint':metadata['model_fingerprint'],'methods':methods,'node_effects':node_effects,
        'baseline_runtime_seconds':baseline_seconds,'shared_intervention_seconds':intervention_seconds,
        'decomposition_max_error':alti.decomposition_max_error,
        'd2_official_ln_correction_max_relative_change':alti.official_to_exact_ln_max_relative_change,
        'fixture_only':config['backend']=='fixture'}
