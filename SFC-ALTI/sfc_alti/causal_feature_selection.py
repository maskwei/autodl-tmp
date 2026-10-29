from collections import defaultdict
import numpy as np
import torch
from .model_loader import encode
from .sae_hooks import capture
from .sfc_attribution import feature_attribution
from .feature_ablation import ablate_nodes
from .io_utils import bootstrap_ci


def candidate_universe(scores,size):
    return list(range(len(scores))) if size is None else sorted(range(len(scores)),key=lambda f:(-float(scores[f]),f))[:size]


def select_feature_sets(feature_table,discovery,config):
    """Reuse measured interventions for a different predeclared Top-K.

    This is the original ranking/random/matching block extracted unchanged.
    It never reads development, confirmation, or formal-test model outcomes.
    """
    sets={name:{} for name in ['selected','random','activation_matched','all']}
    rng=np.random.default_rng(config['seed'])
    for layer in dict.fromkeys(r['layer'] for r in feature_table):
        layer_table=[r for r in feature_table if r['layer']==layer]
        stats=discovery['layers'][str(layer)];universe=stats['universe']
        eligible=[r for r in layer_table if r['firing_frequency']>0 and abs(r['mean_effect'])>config['causal_min_abs_effect']]
        eligible.sort(key=lambda r:(-abs(r['mean_effect']),r['feature_id']))
        count=config['selected_features_per_layer']
        selected=[r['feature_id'] for r in eligible[:count]]
        alive=[f for f in universe if stats['firing_frequency'][f]>0]
        pool=[f for f in alive if f not in selected]
        if len(pool)<len(selected):raise ValueError('Not enough unselected alive features for equal-cardinality controls; lower selected_features_per_layer')
        random_set=rng.choice(pool,len(selected),replace=False).tolist() if selected else []
        coordinates=np.array([[np.log1p(stats['mean_when_active'][f]),stats['firing_frequency'][f]] for f in alive])
        scales=coordinates.std(0).clip(min=1e-8) if len(coordinates) else np.ones(2)
        available=list(pool);matched=[];matching=[]
        for f in selected:
            target=np.array([np.log1p(stats['mean_when_active'][f]),stats['firing_frequency'][f]])
            def distance(candidate):
                x=np.array([np.log1p(stats['mean_when_active'][candidate]),stats['firing_frequency'][candidate]])
                return float(np.linalg.norm((x-target)/scales))
            match=min(available,key=lambda k:(distance(k),k));available.remove(match);matched.append(match)
            matching.append({'selected':f,'matched':match,'standardized_distance':distance(match)})
        for name,values in [('selected',selected),('random',random_set),('activation_matched',matched),('all',universe)]:
            sets[name][str(layer)]=values
        stats['control_matching']=matching
    return sets


def discover_features(model,tokenizer,saes,rows,config,record_nodes=True,progress=None):
    if any(r['role']!='discovery' for r in rows):raise ValueError('Candidate discovery accepts discovery split only')
    layers={};records=[]
    for layer,sae in saes.items():
        width=sae.dict_size;sums=torch.zeros(width);counts=torch.zeros(width);scores=torch.zeros(width);tokens=0
        for index,row in enumerate(rows):
            batch=encode(tokenizer,row['text'],config,next(model.parameters()).device)
            result=feature_attribution(model,batch,sae,layer)
            f=result['features'][0].cpu();scores+=result['attribution_drop'][0].abs().cpu().sum(0)
            sums+=f.sum(0);counts+=(f>config['activation_floor']).sum(0);tokens+=len(f)
            if progress is not None:progress(layer,index+1,len(rows))
        mean=(sums/max(tokens,1)).tolist()
        frequency=(counts/max(tokens,1)).tolist()
        active_mean=(sums/counts.clamp_min(1)).tolist()
        size=config['candidate_universe_size']
        universe=candidate_universe(scores,size)
        layers[str(layer)]={'universe':universe,'scope':'entire SAE dictionary' if size is None else 'predeclared discovery-ranked candidate universe',
            'dictionary_size':width,'universe_size':len(universe),'mean_activation':mean,'firing_frequency':frequency,
            'mean_when_active':active_mean,'discovery_attribution_abs_sum':scores.tolist(),'tokens':tokens}
        reference=mean if config['ablation_reference']=='mean' else None
        for row in rows if record_nodes else []:
            batch=encode(tokenizer,row['text'],config,next(model.parameters()).device)
            result=feature_attribution(model,batch,sae,layer,reference)
            for p in range(result['features'].shape[1]):
                for f in universe:
                    activation=float(result['features'][0,p,f])
                    if activation<=config['activation_floor'] and (reference is None or reference[f]<=config['activation_floor']):continue
                    records.append({'sample_id':row['sample_id'],'role':'discovery','layer':layer,'token_position':p,
                        'feature_id':f,'feature_activation':activation,'gradient':float(result['gradient'][0,p,f]),
                        'attribution_drop':float(result['attribution_drop'][0,p,f]),'sfc_ie':float(result['sfc_ie'][0,p,f]),
                        'target_class':result['target'],'reference_strategy':config['ablation_reference']})
    return {'layers':layers,'node_attributions':records,'discovery_sample_ids':[r['sample_id'] for r in rows],
            'ie_sign_convention':'SFC patch-minus-clean IE; attribution_drop is its negative',
            'not_a_full_sfc_circuit':True}

def active_nodes(features,universe,config,mean_reference=None):
    f=features[0].detach().cpu()
    nodes=[]
    for p in range(len(f)):
        for feature in universe:
            active=float(f[p,feature])>config['activation_floor']
            if mean_reference is not None:active=active or mean_reference[feature]>config['activation_floor']
            if active:nodes.append((p,feature))
    return nodes

def validate_candidates(model,tokenizer,saes,rows,discovery,config,progress=None,cache_dir=None):
    if any(r['role']!='causal_validation' for r in rows):raise ValueError('Feature selection accepts causal-validation split only')
    effects=[];feature_table=[]
    for layer,sae in saes.items():
        stats=discovery['layers'][str(layer)];universe=stats['universe']
        per_feature={f:np.zeros(len(rows)) for f in universe}
        per_feature_abs={f:np.zeros(len(rows)) for f in universe}
        reference=stats['mean_activation'] if config['ablation_reference']=='mean' else None
        for index,row in enumerate(rows):
            # Optional cache is owned by an identity-locked screening run. The
            # default path and all intervention/ranking calculations are unchanged.
            from pathlib import Path
            from .io_utils import read_json,write_json
            path=Path(cache_dir)/f'layer_{layer:02d}_{index:04d}.json' if cache_dir is not None else None
            if path is not None and path.exists():
                saved=read_json(path)
                if saved['sample_id']!=row['sample_id'] or saved['text_hash']!=row['text_hash']:raise ValueError('Causal cache sample changed')
                result=saved['nodes']
            else:
                batch=encode(tokenizer,row['text'],config,next(model.parameters()).device)
                _,x=capture(model,batch,layer)
                with torch.no_grad():features=sae.encode(x)
                nodes=active_nodes(features,universe,config,reference)
                result=ablate_nodes(model,batch,sae,layer,nodes,config['ablation_batch_size'],
                                   config['ablation_reference'],reference)
                if path is not None:write_json(path,dict(sample_id=row['sample_id'],text_hash=row['text_hash'],nodes=result))
            for node in result:
                node.update(sample_id=row['sample_id'],role='causal_validation')
                effects.append(node)
                per_feature[node['feature_id']][index]+=node['delta_margin']
                per_feature_abs[node['feature_id']][index]+=abs(node['delta_margin'])
            if progress is not None:progress(layer,index+1,len(rows))
        layer_table=[]
        for f in universe:
            estimate=bootstrap_ci(per_feature[f],config['seed'],config['bootstrap_repetitions'])
            entry={'layer':layer,'feature_id':f,'mean_effect':estimate['mean'],'ci_low':estimate['ci_low'],
                'ci_high':estimate['ci_high'],'n_samples':estimate['n'],'mean_abs_node_effect':float(per_feature_abs[f].mean()),
                'statistic':'per-example sum of separately measured single-node drops; not a joint ablation',
                'direction':'supporting' if estimate['mean']>0 else 'suppressing' if estimate['mean']<0 else 'zero',
                'ci_excludes_zero':bool(estimate['ci_low']>0 or estimate['ci_high']<0),
                'firing_frequency':stats['firing_frequency'][f],'mean_when_active':stats['mean_when_active'][f]}
            layer_table.append(entry)
        feature_table.extend(layer_table)
    sets=select_feature_sets(feature_table,discovery,config)
    return {'feature_sets':sets,'feature_effects':feature_table,'node_effects':effects,
            'validation_sample_ids':[r['sample_id'] for r in rows],
            'selection_rule':'rank by abs(mean separately measured node drops) on causal-validation only; retain signs and CIs',
            'all_feature_scope':{k:v['scope'] for k,v in discovery['layers'].items()},
            'activation_matching':{k:v.get('control_matching',[]) for k,v in discovery['layers'].items()},
            'ci_note':'CIs are sample-level descriptive bootstrap intervals; no multiplicity correction or significance claim',
            'redundancy_note':'Small single-node effects do not imply no causal relevance; redundancy and synergy are not resolved'}
