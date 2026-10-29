"""Actual-model numerical and bounded intervention checks for the module DAG."""
import torch
from .bert_module_attribution import select,assign,direction


def pick_edges(edges):
    groups={}
    for e in edges:
        if e['source_type']=='feature_group' or e['target_type']=='feature_group':continue
        pair=(e['source_type'],e['target_type'])
        if pair not in groups or e['edge_ie_abs']>groups[pair]['edge_ie_abs']:groups[pair]=e
    # All native dependency TYPES are checked, rather than just one chosen edge.
    chosen=list(groups.values())
    cross=[e for e in edges if e['source_position'] is not None and e['target_position'] is not None
        and e['source_position']!=e['target_position'] and e['source_type'] in ['attention_key','attention_value']]
    if cross:chosen.append(max(cross,key=lambda e:e['edge_ie_abs']))
    return list({e['edge_id']:e for e in chosen}.values())


def local_edge_checks(graph,values,grads,nodes,edges):
    lookup={n['node_id']:n for n in nodes};results=[]
    for e in pick_edges(edges):
        s,t=lookup[e['source_node_id']],lookup[e['target_node_id']]
        op=graph.by_name[t['site']];pi=op.parents.index(s['site'])
        inputs=[values[p].detach() for p in op.parents]
        delta=direction(inputs[pi],s)
        def fn(x):
            a=list(inputs);a[pi]=x;return select(op.function(*a),t)
        clean,jvp=torch.autograd.functional.jvp(fn,inputs[pi],delta)
        checks=[]
        with torch.no_grad():
            for eps in [.003,.001]:
                fd=(fn(inputs[pi]+eps*delta)-fn(inputs[pi]-eps*delta))/(2*eps)
                err=float((fd-jvp).norm());norm=float(jvp.norm())
                # Norm-scale FP32 criterion; raw vectors, not weighted tiny IE.
                tol=2e-3*(jvp.numel()**.5)+.02*norm
                checks.append({'epsilon':eps,'absolute_l2_error':err,'relative_l2_error':err/max(norm,1e-12),
                    'jvp_norm':norm,'tolerance':tol,'passed':err<=tol})
            measured_weight=float((jvp*select(grads[t['site']],t)).sum())
            full=fn(inputs[pi]+delta)-clean
        contraction_error=abs(measured_weight-e['edge_ie_signed'])
        passed=all(c['passed'] for c in checks) and contraction_error<=1e-6+2e-4*abs(measured_weight)
        results.append({'edge_id':e['edge_id'],'source_type':s['node_type'],'target_type':t['node_type'],
            'source_position':s['position'],'target_position':t['position'],
            'finite_difference':checks,'jvp_ie':measured_weight,'vjp_ie':e['edge_ie_signed'],
            'jvp_vjp_absolute_error':contraction_error,'full_local_response_norm':float(full.norm()),
            'full_local_response_projected':float((full*select(grads[t['site']],t)).sum()),'passed':passed})
    return {'passed':all(x['passed'] for x in results),'checks':results,
        'attention_patterns':'Q,K,V,softmax all differentiated','layernorm':'full mean/variance derivative',
        'reference':'zero selected source output; other immediate parent inputs held clean'}


def node_interventions(graph,values,grads,nodes,batch):
    from sfc_alti.feature_ablation import ablate_nodes
    result=[]
    kinds=['feature','error','attention_head','attention_projection','mlp_gelu','mlp_output','residual_skip','residual_add','layernorm']
    clean=float(values['margin'].item())
    for kind in kinds:
        pool=[n for n in nodes if n['node_type']==kind and n['attribution_score']!=0]
        n=max(pool,key=lambda n:abs(n['attribution_score']))
        def patch(x,fraction=1.):
            y=x.clone();assign(y,n,(1-fraction)*select(x,n));return y
        changed=graph.run({n['site']:patch},grad=False)
        repeat=graph.run({n['site']:patch},grad=False)
        actual=float(changed['margin'])-clean
        epsilon=.001
        plus=graph.run({n['site']:lambda x:patch(x,epsilon)},grad=False)
        minus=graph.run({n['site']:lambda x:patch(x,-epsilon)},grad=False)
        fd=(float(plus['margin'])-float(minus['margin']))/(2*epsilon)
        prediction=n['attribution_score'];tol=.004+.04*abs(prediction)
        existing=None
        if kind=='feature':
            existing=ablate_nodes(graph.model,batch,graph.saes[n['layer']],n['layer'],
                                 [(n['position'],n['feature_id'])],batch_size=1)[0]
            assert abs(existing['delta_margin']+actual)<1e-4
        result.append({'node_id':n['node_id'],'node_type':kind,'predicted_first_order_ie':prediction,
            'actual_patch_minus_clean_margin':actual,'full_ablation_linearization_error':actual-prediction,
            'small_perturbation_fd':fd,'small_perturbation_absolute_error':abs(fd-prediction),
            'small_perturbation_tolerance':tol,'passed':abs(fd-prediction)<=tol,
            'repeat_exact':bool(torch.equal(changed['logits'],repeat['logits'])),
            'existing_feature_ablation':existing})
    return {'passed':all(x['passed'] and x['repeat_exact'] for x in result),'checks':result,
        'full_ablation_agreement_is_diagnostic_only':True}


def feature_total_checks(graph,values,grads,nodes,totals):
    lookup={n['node_id']:n for n in nodes};checks=[]
    candidates=[e for e in totals if e['source_type'] in ['feature','error'] and e['edge_ie_abs']>0]
    chosen=[]
    for typ in ['feature','error']:
        pool=[e for e in candidates if e['source_type']==typ]
        if pool:chosen.append(max(pool,key=lambda e:e['edge_ie_abs']))
    cross=[e for e in candidates if e['source_position']!=e['target_position'] and e['source_type']=='feature']
    if cross:chosen.append(max(cross,key=lambda e:e['edge_ie_abs']))
    assert cross,'No actual cross-position feature total effect found'
    for e in chosen:
        s,t=lookup[e['source_node_id']],lookup[e['target_node_id']]
        weight=select(grads[t['site']],t)
        raw= t['node_type']=='feature'
        prediction=e['edge_ie_signed']/float(weight) if raw else e['edge_ie_signed']
        def val(v):
            x=select(v[t['site']],t);return float(x) if raw else float((x*weight).sum())
        per=[]
        for eps in [.003,.001]:
            def patch(x,f):
                y=x.clone();assign(y,s,(1-f)*select(x,s));return y
            plus=graph.run({s['site']:lambda x:patch(x,eps)},grad=False)
            minus=graph.run({s['site']:lambda x:patch(x,-eps)},grad=False)
            fd=(val(plus)-val(minus))/(2*eps);tol=.003+.03*abs(prediction)
            per.append({'epsilon':eps,'prediction':prediction,'fd':fd,'absolute_error':abs(fd-prediction),
                'tolerance':tol,'passed':abs(fd-prediction)<=tol})
        full=graph.run({s['site']:lambda x:patch(x,1.)},grad=False)
        checks.append({'edge':e,'checks':per,'full_downstream_patch_minus_clean':val(full)-val(values),
            'full_margin_patch_minus_clean':float(full['margin']-values['margin']),
            'passed':all(x['passed'] for x in per)})
    return {'passed':all(c['passed'] for c in checks),'checks':checks}


def sparse_node_cut_validation(graph,values,grads,nodes,thresholds):
    """Fixed SAE-node cuts plus explicit type output deletions, not edge faithfulness."""
    records=[];clean=float(values['margin'])
    for threshold in thresholds:
        for mode in ['keep_selected','remove_selected']:
            patches={};counts={}
            for l in range(graph.first,12):
                site=f'L{l}.features';chosen=[n for n in nodes if n['site']==site and n['node_type']=='feature'
                                            and abs(n['attribution_score'])>threshold]
                mask=torch.zeros_like(values[site],dtype=torch.bool)
                for n in chosen:assign(mask,n,True)
                counts[l]=len(chosen)
                def edit(x,mask=mask,mode=mode):return x* (mask if mode=='keep_selected' else ~mask)
                patches[site]=edit
            changed=graph.run(patches,grad=False)
            records.append({'node_threshold':threshold,'mode':mode,'selected_count_by_layer':counts,
                'margin':float(changed['margin']),'clean_margin':clean,'patch_minus_clean':float(changed['margin'])-clean,
                'error_handling':'preserved at each edited layer; recomputed naturally after upstream edits',
                'measurement':'multilayer SAE node-defined subgraph intervention; not edge-level faithfulness'})
    deletions=[]
    families={'Attention':['attention_projection'],'MLP':['mlp_output'],
        'Residual':['attn_skip','mlp_skip'],'LayerNorm':['attention_ln','mlp_ln'],'Error':['error']}
    for family,ends in families.items():
        sites=[f'L{l}.{end}' for l in range(graph.first,12) for end in ends]
        changed=graph.run({s:torch.zeros_like for s in sites},grad=False)
        deletions.append({'module_family':family,'deleted_output_sites':sites,'margin':float(changed['margin']),
            'patch_minus_clean':float(changed['margin'])-clean,'intervention':'zero entire indicated outputs; parameters unchanged'})
    return {'node_cut_recovery':records,'module_type_deletions':deletions,'edge_level_faithfulness':False}


def matched_edge_diagnostics(graph,values,grads,nodes,edges):
    lookup={n['node_id']:n for n in nodes};pairs=[]
    # Same downstream node, same upstream site/type/dimension; nearest direction
    # norm among lower-score edges. Record matching distance, no invented gate.
    for source_type in ['attention_key','attention_value','feature']:
        pool=[e for e in edges if e['source_type']==source_type and e['edge_ie_abs']>0]
        pair=None
        for high in sorted(pool,key=lambda e:-e['edge_ie_abs']):
            s=lookup[high['source_node_id']]
            lower=[e for e in pool if e['target_node_id']==high['target_node_id'] and
                e['source_site']==high['source_site'] and e['edge_ie_abs']<high['edge_ie_abs']*.5]
            if lower:
                low=min(lower,key=lambda e:abs(lookup[e['source_node_id']]['activation_norm']-s['activation_norm']))
                pair=(high,low);break
        if pair is None:continue
        responses=[]
        for e in pair:
            s,t=lookup[e['source_node_id']],lookup[e['target_node_id']];op=graph.by_name[t['site']]
            args=[values[p].detach().clone() for p in op.parents];pi=op.parents.index(s['site'])
            with torch.no_grad():
                before=select(op.function(*args),t)
                assign(args[pi],s,torch.zeros_like(select(args[pi],s)))
                after=select(op.function(*args),t)
            responses.append({'edge_id':e['edge_id'],'edge_ie':e['edge_ie_signed'],
                'source_direction_norm':s['activation_norm'],'local_response_norm':float((after-before).norm()),
                'local_response_projected':float(((after-before)*select(grads[t['site']],t)).sum())})
        pairs.append({'source_type':source_type,'matching':'same target/site/type/dimension; closest source activation norm among < half-score',
            'direction_norm_gap':abs(responses[0]['source_direction_norm']-responses[1]['source_direction_norm']),
            'high':responses[0],'low':responses[1]})
    return pairs
