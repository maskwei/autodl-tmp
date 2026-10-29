import math
import numpy as np
import torch
from .compute_attributions import content_positions,token_order
from .io_utils import bootstrap_ci
from .sae_hooks import assert_frozen


def perturbation_ids(input_ids,order,count,kind):
    if len(order)!=len(input_ids)-2 or set(order)!=set(range(1,len(input_ids)-1)):
        raise ValueError('Ranking must contain each content token exactly once')
    kept=set(order[count:] if kind=='comp' else order[:count])
    if kind not in ('comp','suff'):raise ValueError(kind)
    return [input_ids[0]]+[token for i,token in enumerate(input_ids) if i in kept]+[input_ids[-1]]

def probability_envelope(probabilities,kind):
    values=np.asarray(probabilities,dtype=float)
    return np.minimum.accumulate(values) if kind=='comp' else np.maximum.accumulate(values)

def evaluate_sample(model,record,tokenizer,config,expected_model_hash):
    assert_frozen(model)
    if any(module._forward_hooks for module in model.modules()):
        raise AssertionError('Comp/Suff must run on the original classifier without SAE hooks')
    if record['model_weights_sha256']!=expected_model_hash:raise ValueError('Attribution/model mismatch')
    if record['role'] not in ('validation','test'):raise ValueError('Comp/Suff only on validation or final test')
    ids=record['input_ids'];target=record['target_class'];device=next(model.parameters()).device
    if ids[0]!=tokenizer.cls_token_id or ids[-1]!=tokenizer.sep_token_id:raise ValueError('Special-token boundary mismatch')
    with torch.no_grad():
        logits=model(input_ids=torch.tensor([ids],device=device)).logits
        p0=float(logits.softmax(-1)[0,target])
    if int(logits.argmax(-1).item())!=target or abs(p0-record['original_probability'])>1e-5:
        raise ValueError('Original prediction/probability mismatch')
    positions=content_positions(ids)
    counts=[0]+[math.ceil(len(positions)*r) for r in config['ratios']]
    output={}
    for method,data in record['methods'].items():
        if len(data['scores'])!=len(ids):raise ValueError('Token importance length mismatch')
        order=token_order(data['scores'],positions)
        curves={};metrics={}
        for kind in ['comp','suff']:
            raw=[];changed_ids=[]
            for count in counts:
                selected=perturbation_ids(ids,order,count,kind)
                changed_ids.append(selected)
                with torch.no_grad():
                    prediction=model(input_ids=torch.tensor([selected],device=device)).logits.softmax(-1)[0,target]
                raw.append(float(prediction))
            envelope=probability_envelope(raw,kind)
            drops=p0-envelope
            # Upstream evaluation.ipynb: five nonzero-bin drops divided by 6 (not 5).
            legacy=float(drops[1:].sum()/6)
            mean_bins=float(drops[1:].mean())
            fractions=np.array([0.]+config['ratios'])
            metrics[kind]=legacy if config['aggregation']=='official_legacy_bins' else mean_bins
            metrics[kind+'_official_legacy']=legacy
            metrics[kind+'_mean_bins']=mean_bins
            metrics[kind+'_drop_area_0_to_max_ratio']=float(np.trapz(drops,fractions))
            metrics[kind+'_probability_aupc_0_to_max_ratio']=float(np.trapz(envelope,fractions))
            curves[kind]={'raw_probability':raw,'envelope_probability':envelope.tolist(),
                          'probability_drop':drops.tolist(),'perturbed_input_ids':changed_ids}
        output[method]={'metrics':metrics,'curves':curves,'order':order}
    return {'sample_id':record['sample_id'],'role':record['role'],'target_class':target,
            'original_probability':p0,'token_counts':counts,'ratios':[0.]+config['ratios'],
            'methods':output,'fixture_only':record['fixture_only']}

def summarize(results,config):
    if not results:raise ValueError('No evaluation results')
    sample_ids=[r['sample_id'] for r in results]
    if len(set(sample_ids))!=len(sample_ids):raise ValueError('Duplicate evaluation sample IDs')
    names=list(results[0]['methods'])
    if any(set(r['methods'])!=set(names) for r in results):raise ValueError('Methods are not sample-aligned')
    summary={}
    for name in names:
        metrics={}
        for kind in ['comp','suff','comp_mean_bins','suff_mean_bins']:
            values=[r['methods'][name]['metrics'][kind] for r in results]
            metrics[kind]=bootstrap_ci(values,config['seed'],config['bootstrap_repetitions'])
            baseline=[r['methods']['original_alti']['metrics'][kind] for r in results]
            metrics[kind+'_difference_vs_original']=bootstrap_ci(np.array(values)-baseline,config['seed'],config['bootstrap_repetitions'])
        for kind in ['comp','suff']:
            curves=np.array([r['methods'][name]['curves'][kind]['probability_drop'] for r in results])
            metrics[kind+'_mean_curve']=curves.mean(0).tolist()
            metrics[kind+'_curve_ci']=[bootstrap_ci(curves[:,i],config['seed'],config['bootstrap_repetitions']) for i in range(curves.shape[1])]
        summary[name]=metrics
    return {'methods':summary,'sample_ids':sample_ids,'sample_count':len(results),
        'evaluation_role':results[0]['role'],'fixture_only':all(r['fixture_only'] for r in results),
        'protocol':{'aggregation':config['aggregation'],'official_legacy_divisor':6,'standard_bin_mean_divisor':len(config['ratios']),
            'ratios':config['ratios'],'counts':'ceil(content_token_count * ratio); duplicate counts retained',
            'special_tokens':'boundary CLS/SEP always retained; internal content order preserved; no re-tokenization',
            'comp_envelope':'running minimum predicted-original-class probability',
            'suff_envelope':'running maximum predicted-original-class probability; starts from CLS/SEP-only input',
            'model':'unmodified frozen original classifier; no SAE hook during evaluation',
            'ci':'paired sample bootstrap, same resampling seed for all methods and paired differences',
            'area_rule':'trapezoid over actual ratios from 0 to max ratio; separately named, not called official Table-2 metric'}}
