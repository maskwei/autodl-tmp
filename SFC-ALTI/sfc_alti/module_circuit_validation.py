"""Actual-model numerical, intervention and edge-level checks for the module DAG.

Sign convention everywhere: patch-minus-clean margin, patch = reference state
of the same site/position/head (see bert_module_graph.reference_states).
"""
import math
import random
import torch
from .bert_module_attribution import select,assign,direction,patched
from .edge_calibration import replay_edges,faithfulness_metrics

FAMILY={'attention_query':'attention','attention_key':'attention','attention_value':'attention','attention_scores':'attention',
    'attention_mask':'attention','attention_probability':'attention','attention_head':'attention','attention_output':'attention',
    'attention_projection':'attention','mlp_dense':'mlp','mlp_gelu':'mlp','mlp_output':'mlp','residual_skip':'residual',
    'residual_add':'residual','layernorm':'layernorm','feature':'sae_feature','feature_group':'sae_feature','error':'sae_error',
    'reconstruction':'sae_reconstruction','hidden_input':'layer_io','hidden_output':'layer_io','boundary':'layer_io'}


def family(edge):
    """Module family an edge exercises (its target operator, else its source)."""
    for k in ('target_type','source_type'):
        f=FAMILY.get(edge[k])
        if f and f!='layer_io':return f
    return 'other'


def _finite(x):return x is not None and math.isfinite(x)


def pick_edges(edges,per_pair=1):
    groups={}
    for e in edges:
        if not e['metric_sensitive_target'] or e['edge_ie_abs']==0:continue
        if e['source_type']=='feature_group' or e['target_type']=='feature_group':continue
        groups.setdefault((e['source_type'],e['target_type']),[]).append(e)
    chosen=[x for g in groups.values() for x in sorted(g,key=lambda e:-e['edge_ie_abs'])[:per_pair]]
    for st in ['attention_key','attention_value']:
        cross=[e for e in edges if e['source_type']==st and e['metric_sensitive_target'] and e['edge_ie_abs']>0
               and e['source_position']!=e['target_position']]
        if cross:chosen.append(max(cross,key=lambda e:e['edge_ie_abs']))
    for st,tt in [('residual_add','layernorm'),('residual_skip','residual_add'),('attention_projection','residual_add'),('mlp_output','residual_add')]:
        pool=sorted([e for e in edges if e['source_type']==st and e['target_type']==tt and e['metric_sensitive_target']],
                    key=lambda e:-e['edge_ie_abs'])[:3]
        chosen+=pool
    return list({e['edge_id']:e for e in chosen}.values())


def local_edge_checks(graph,values,grads,reference,nodes,edges,ig_steps=64):
    """JVP vs central FD along the reference direction, VJP vs JVP contraction,
    stored exact-local value vs recomputation, and midpoint path integral of the
    projected local gradient (must converge to the exact local response)."""
    lookup={n['node_id']:n for n in nodes};results=[]
    for e in pick_edges(edges):
        s,t=lookup[e['source_node_id']],lookup[e['target_node_id']]
        op=graph.by_name[t['site']];pi=op.parents.index(s['site'])
        inputs=[values[p].detach() for p in op.parents]
        delta=direction(inputs[pi],s,reference[s['site']])
        weight=select(grads[t['site']],t)
        def fn(x):
            a=list(inputs);a[pi]=x;return select(op.function(*a),t)
        clean,jvp=torch.autograd.functional.jvp(fn,inputs[pi],delta)
        checks=[]
        with torch.no_grad():
            for eps in [.003,.001]:
                fd=(fn(inputs[pi]+eps*delta)-fn(inputs[pi]-eps*delta))/(2*eps)
                err=float((fd-jvp).norm());norm=float(jvp.norm())
                tol=2e-3*(jvp.numel()**.5)+.02*norm
                checks.append({'epsilon':eps,'absolute_l2_error':err,'relative_l2_error':err/max(norm,1e-12),
                    'jvp_norm':norm,'tolerance':tol,'passed':err<=tol})
            first=float((jvp*weight).sum())
            exact=float(((fn(inputs[pi]+delta)-clean)*weight).sum())
        integral=0.
        for i in range(ig_steps):
            z=(inputs[pi]+(i+.5)/ig_steps*delta).detach().requires_grad_(True)
            integral+=float((torch.autograd.grad((fn(z)*weight).sum(),z)[0]*delta).sum())/ig_steps
        first_err=abs(first-e['edge_ie_first_order']);exact_err=abs(exact-e['edge_ie_signed']);ig_err=abs(integral-exact)
        # Midpoint quadrature converges O(1/n^2) only for smooth operators; the SAE
        # ReLU encoder/error is piecewise linear (O(1/n) at kinks): diagnostic there.
        smooth=t['site'].split('.')[-1] not in ('features','error')
        ig_ok=ig_err<=1e-3+1e-2*abs(exact) if smooth else True
        passed=(all(c['passed'] for c in checks) and first_err<=1e-6+2e-4*abs(first)
                and exact_err<=1e-5+2e-4*abs(exact) and ig_ok)
        results.append({'edge_id':e['edge_id'],'source_type':s['node_type'],'target_type':t['node_type'],'family':family(e),
            'source_position':s['position'],'target_position':t['position'],'operator_linear':op.linear,
            'finite_difference':checks,'jvp_first_order':first,'stored_first_order':e['edge_ie_first_order'],
            'first_order_contraction_error':first_err,'recomputed_exact_local':exact,'stored_exact_local':e['edge_ie_signed'],
            'exact_local_error':exact_err,'path_integral_steps':ig_steps,'path_integral':integral,
            'path_integral_minus_exact':integral-exact,'path_integral_gated':smooth,'passed':passed})
    families=sorted({r['family'] for r in results})
    return {'passed':all(x['passed'] for x in results) and all(f in families for f in ['attention','mlp','residual','layernorm']),
        'families_covered':families,'checks':results,
        'attention_patterns':'Q,K,V,softmax all differentiated, nothing frozen','layernorm':'full mean/variance derivative and exact patch',
        'reference':'reference state of the selected source slice; other immediate parent inputs held clean'}


def node_interventions(graph,values,grads,reference,nodes,batch):
    """Full-model replacement of one node by its reference, per module kind.

    Residual: main branch (attention_projection / mlp_output) vs skip branch
    (residual_skip) vs Add output = LayerNorm input (residual_add); LayerNorm
    output is the separate ``layernorm`` kind.  The small-step FD along the same
    direction is the local-derivative gate; the full replacement is the actual
    causal effect and is reported against the first-order prediction.
    """
    from sfc_alti.feature_ablation import ablate_nodes
    result=[]
    kinds=[('feature','SAE feature coordinate'),('error','SAE error vector'),('attention_head','attention head context'),
           ('attention_probability','attention pattern row'),('attention_projection','attention residual MAIN branch'),
           ('residual_skip','residual SKIP branch'),('mlp_gelu','MLP intermediate'),('mlp_output','MLP residual MAIN branch'),
           ('residual_add','LayerNorm INPUT (residual add output)'),('layernorm','LayerNorm OUTPUT')]
    clean=float(values['margin'].item())
    for kind,meaning in kinds:
        pool=[n for n in nodes if n['node_type']==kind and n['attribution_score']!=0]
        if not pool:
            result.append({'node_type':kind,'meaning':meaning,'passed':False,'reason':'no node with nonzero attribution'});continue
        n=max(pool,key=lambda n:abs(n['attribution_score']));ref=reference[n['site']]
        def patch(x,fraction=1.):
            y=x.clone();assign(y,n,select(x,n)+fraction*(select(ref,n)-select(x,n)));return y
        changed=graph.run({n['site']:patch},grad=False);repeat=graph.run({n['site']:patch},grad=False)
        actual=float(changed['margin'])-clean;eps=1e-3
        plus=graph.run({n['site']:lambda x:patch(x,eps)},grad=False);minus=graph.run({n['site']:lambda x:patch(x,-eps)},grad=False)
        fd=(float(plus['margin'])-float(minus['margin']))/(2*eps)
        prediction=n['attribution_score'];tol=.004+.04*abs(prediction)
        existing=None
        if kind=='feature':
            # Cross-check with the pre-existing single-feature ablation (zero reference).
            existing=ablate_nodes(graph.model,batch,graph.saes[n['layer']],n['layer'],[(n['position'],n['feature_id'])],batch_size=1)[0]
            zero=graph.run({n['site']:lambda x:patch_to(x,n,0.)},grad=False)
            existing['explicit_graph_zero_patch_minus_clean']=float(zero['margin'])-clean
            existing['agrees_with_existing_function']=abs(existing['delta_margin']+existing['explicit_graph_zero_patch_minus_clean'])<1e-4
        result.append({'node_id':n['node_id'],'node_type':kind,'meaning':meaning,'predicted_first_order_ie':prediction,
            'actual_patch_minus_clean_margin':actual,'full_patch_linearization_error':actual-prediction,
            'small_perturbation_fd':fd,'small_perturbation_absolute_error':abs(fd-prediction),
            'small_perturbation_tolerance':tol,'repeat_exact':bool(torch.equal(changed['logits'],repeat['logits'])),
            'existing_feature_ablation':existing,
            'passed':abs(fd-prediction)<=tol and bool(torch.equal(changed['logits'],repeat['logits']))
                     and (existing is None or existing['agrees_with_existing_function'])})
    return {'passed':all(x['passed'] for x in result),'checks':result,
        'full_patch_agreement_is_diagnostic':True,'reference':'per-node reference state'}


def patch_to(x,node,value):
    y=x.clone();assign(y,node,torch.zeros_like(select(x,node))+value);return y


def node_patch_effects(graph,values,nodes,reference,include_heads=False):
    """Actual full-model effect of replacing each (non-head) node by its reference."""
    clean=float(values['margin']);out={}
    for n in nodes:
        if n['layout']=='head' and not include_heads:continue
        if n['node_type'] in ('output','classifier','classifier_input'):continue
        changed=graph.run({n['site']:lambda x,n=n:patched(x,n,reference[n['site']])},grad=False)
        out[n['node_id']]=float(changed['margin'])-clean
    return out


def feature_total_checks(graph,values,grads,reference,nodes,totals):
    lookup={n['node_id']:n for n in nodes};checks=[]
    candidates=[e for e in totals if e['source_type'] in ['feature','error'] and e['edge_ie_abs']>0]
    chosen=[]
    for typ in ['feature','error']:
        pool=[e for e in candidates if e['source_type']==typ]
        if pool:chosen.append(max(pool,key=lambda e:e['edge_ie_abs']))
    cross=[e for e in candidates if e['source_position']!=e['target_position'] and e['source_type']=='feature']
    if cross:chosen.append(max(cross,key=lambda e:e['edge_ie_abs']))
    for e in chosen:
        s,t=lookup[e['source_node_id']],lookup[e['target_node_id']]
        weight=select(grads[t['site']],t);raw=t['node_type']=='feature'
        prediction=e['edge_ie_signed']/float(weight) if raw else e['edge_ie_signed']
        def val(v):
            x=select(v[t['site']],t);return float(x) if raw else float((x*weight).sum())
        def patch(x,f):
            y=x.clone();assign(y,s,select(x,s)+f*(select(reference[s['site']],s)-select(x,s)));return y
        per=[]
        for eps in [.003,.001]:
            plus=graph.run({s['site']:lambda x:patch(x,eps)},grad=False)
            minus=graph.run({s['site']:lambda x:patch(x,-eps)},grad=False)
            fd=(val(plus)-val(minus))/(2*eps);tol=.003+.03*abs(prediction)
            per.append({'epsilon':eps,'prediction':prediction,'fd':fd,'absolute_error':abs(fd-prediction),
                'tolerance':tol,'passed':abs(fd-prediction)<=tol})
        full=graph.run({s['site']:lambda x:patch(x,1.)},grad=False)
        checks.append({'edge':e,'checks':per,'full_downstream_patch_minus_clean':val(full)-val(values),
            'full_margin_patch_minus_clean':float(full['margin']-values['margin']),
            'passed':all(x['passed'] for x in per)})
    return {'passed':bool(checks) and all(c['passed'] for c in checks),'cross_position_checked':bool(cross),'checks':checks}


def reference_diagnostics(graph,values,grads,reference,nodes,edges):
    """Why the historical zero reference failed and whether the new one is sound.

    For every Residual Add -> LayerNorm edge: first-order and exact-local value
    under the zero reference and the configured reference.  For every Residual
    Add: branch cancellation |e_main+e_skip|/(|e_main|+|e_skip|) and additivity
    e_main+e_skip == first-order IE of the Add node (no double counting).
    """
    lookup={n['node_id']:n for n in nodes};ln=[];pairs={}
    for e in edges:
        if e['target_type']=='residual_add' and e['metric_sensitive_target']:
            pairs.setdefault(e['target_node_id'],[]).append(e)
        if e['source_type']!='residual_add' or e['target_type']!='layernorm' or not e['metric_sensitive_target']:continue
        s,t=lookup[e['source_node_id']],lookup[e['target_node_id']];op=graph.by_name[t['site']]
        x=values[s['site']].detach();w=select(grads[t['site']],t)
        leaf=x.clone().requires_grad_(True)
        g=select(torch.autograd.grad((select(op.function(leaf),t)*w).sum(),leaf)[0],s)
        with torch.no_grad():
            clean=select(op.function(x),t)
            zero_exact=float(((select(op.function(patch_to(x,s,0.)),t)-clean)*w).sum())
        ln.append({'edge_id':e['edge_id'],'site':t['site'],'position':t['position'],
            'zero_reference_first_order':float((g*(-select(x,s))).sum()),'zero_reference_exact_local':zero_exact,
            'configured_first_order':e['edge_ie_first_order'],'configured_exact_local':e['edge_ie_signed']})
    cancel=[];additivity=[]
    for tid,es in pairs.items():
        if len(es)!=2:continue
        a,b=es;den=abs(a['edge_ie_signed'])+abs(b['edge_ie_signed'])
        if den>0:cancel.append(abs(a['edge_ie_signed']+b['edge_ie_signed'])/den)
        additivity.append(abs(a['edge_ie_signed']+b['edge_ie_signed']-lookup[tid]['attribution_score']))
    med=lambda v:sorted(v)[len(v)//2] if v else None
    zf=[abs(r['zero_reference_first_order']) for r in ln];cf=[abs(r['configured_exact_local']) for r in ln]
    return {'layernorm_input_edges':ln,
        'zero_reference_max_abs_first_order':max(zf) if zf else None,
        'configured_reference_max_abs_exact':max(cf) if cf else None,
        'configured_reference_median_abs_exact':med(cf),
        'residual_branch_cancellation_median':med(cancel),'residual_branch_cancellation_max':max(cancel) if cancel else None,
        'residual_additivity_max_error':max(additivity) if additivity else None,
        'layernorm_nondegenerate':bool(cf) and max(cf)>1e-4,
        # This ratio is the retained fraction: 0 means full cancellation and
        # 1 means none. Require more than 10% retained (less than 90% cancelled).
        'residual_branches_not_cancelling':bool(cancel) and med(cancel)>.1,
        'residual_additive':bool(additivity) and max(additivity)<1e-4,
        'meaning':'LayerNorm is scale invariant: J_LN x = gamma*(x-mu)/sigma*eps/(var+eps) ~ 0, so a zero reference '
                  '(Delta = -x) is invisible to LN and forces e_main = -e_skip. A position-matched mean reference is not radial.'}


def edge_interventions(graph,values,nodes,edges,reference,per_family=4,seed=0):
    """Destination-specific single-edge replay in the full model.

    Blocking u->d recomputes ONLY the d slice with the u slice at its reference
    (co-parents and all other consumers of u untouched); everything downstream
    is recomputed.  The actual margin change is compared with edge_ie_signed.
    For each family a high edge is paired with a low edge on the same target
    site and source site (closest direction norm among edges with < half score).
    """
    lookup={n['node_id']:n for n in nodes};rng=random.Random(seed)
    clean=float(values['margin']);rows=[];pairs=[]
    sensitive=[e for e in edges if e['metric_sensitive_target']]
    def run(es):
        v=replay_edges(graph,reference,es,nodes);return float(v['margin'])-clean
    by={}
    for e in sensitive:by.setdefault(family(e),[]).append(e)
    for fam,pool in sorted(by.items()):
        pool=sorted(pool,key=lambda e:-e['edge_ie_abs'])
        sample=pool[:per_family]+rng.sample(pool[per_family:],min(per_family,max(0,len(pool)-per_family)))
        for e in sample:
            actual=run([e])
            rows.append({'edge_id':e['edge_id'],'family':fam,'source_type':e['source_type'],'target_type':e['target_type'],
                'cross_position':e['source_position'] is not None and e['target_position'] is not None and e['source_position']!=e['target_position'],
                'predicted':e['edge_ie_signed'],'actual_margin_change':actual,'error':actual-e['edge_ie_signed'],
                'sign_agrees':(actual>0)==(e['edge_ie_signed']>0) if abs(actual)>1e-6 and e['edge_ie_abs']>1e-6 else None})
        high=pool[0] if pool else None
        if high:
            sd=lookup[high['source_node_id']]['direction_norm']
            low=[e for e in pool if e['target_site']==high['target_site'] and e['source_site']==high['source_site']
                 and e['edge_ie_abs']<.5*high['edge_ie_abs']]
            if low:
                low=min(low,key=lambda e:abs(lookup[e['source_node_id']]['direction_norm']-sd))
                pairs.append({'family':fam,'high_edge':high['edge_id'],'high_predicted':high['edge_ie_signed'],'high_actual':run([high]),
                    'low_edge':low['edge_id'],'low_predicted':low['edge_ie_signed'],'low_actual':run([low]),
                    'direction_norm_gap':abs(lookup[low['source_node_id']]['direction_norm']-sd)})
    def spearman(a,b):
        if len(a)<3:return None
        ra=_ranks(a);rb=_ranks(b);n=len(a)
        ma=sum(ra)/n;mb=sum(rb)/n
        cov=sum((x-ma)*(y-mb) for x,y in zip(ra,rb));va=sum((x-ma)**2 for x in ra);vb=sum((y-mb)**2 for y in rb)
        return cov/math.sqrt(va*vb) if va>0 and vb>0 else None
    signs=[r['sign_agrees'] for r in rows if r['sign_agrees'] is not None]
    return {'single_edge':rows,'matched_pairs':pairs,
        'spearman_predicted_vs_actual':spearman([r['predicted'] for r in rows],[r['actual_margin_change'] for r in rows]),
        'sign_agreement_rate':sum(signs)/len(signs) if signs else None,
        'high_beats_low_rate':(sum(abs(p['high_actual'])>abs(p['low_actual']) for p in pairs)/len(pairs)) if pairs else None,
        'intervention':'destination-specific edge replay (edge_calibration.replay_edges), reference source slice'}


def _ranks(v):
    order=sorted(range(len(v)),key=lambda i:v[i]);r=[0.]*len(v)
    for k,i in enumerate(order):r[i]=float(k)
    return r


def edge_circuit_faithfulness(graph,values,nodes,edges,reference,fractions=(.01,.05,.1,.25,.5),random_repeats=3,seed=0):
    """Edge-level keep / complement / equal-budget random circuits.

    Universe: every structural direct edge.  A circuit C keeps its edges clean
    and blocks (replays at reference) every other edge; the complement blocks C.
    faithfulness = (M(C) - M(empty)) / (M(clean) - M(empty)).
    """
    clean=float(values['margin'])
    run=lambda es:float(replay_edges(graph,reference,es,nodes)['margin'])
    empty=run(edges)
    ranked=sorted([e for e in edges if e['metric_sensitive_target'] and e['edge_ie_abs']>0],key=lambda e:-e['edge_ie_abs'])
    rng=random.Random(seed);rows=[]
    for frac in fractions:
        k=max(1,int(round(frac*len(ranked))))
        top={e['edge_id'] for e in ranked[:k]}
        keep=run([e for e in edges if e['edge_id'] not in top]);comp=run([e for e in edges if e['edge_id'] in top])
        rand=[]
        for _ in range(random_repeats):
            ids={e['edge_id'] for e in rng.sample(ranked,k)}
            rand.append(faithfulness_metrics(clean,empty,run([e for e in edges if e['edge_id'] not in ids]),
                                             run([e for e in edges if e['edge_id'] in ids])))
        rows.append({'fraction_of_sensitive_edges':frac,'edges_kept':k,'top':faithfulness_metrics(clean,empty,keep,comp),
                     'random_equal_budget':rand})
    return {'clean_margin':clean,'empty_margin':empty,'universe_edges':len(edges),'ranked_sensitive_edges':len(ranked),
        'budgets':rows,'level':'edge-level, relative to the declared structural edge universe and reference'}


def sparse_node_cut_validation(graph,values,grads,reference,nodes,thresholds):
    """SAE-node cuts plus module-family deletions; NOT edge faithfulness."""
    records=[];clean=float(values['margin'])
    for threshold in thresholds:
        for mode in ['keep_selected','remove_selected']:
            patches={};counts={}
            for l in graph.layers:
                site=f'L{l}.features';chosen=[n for n in nodes if n['site']==site and n['node_type']=='feature'
                                            and abs(n['attribution_score'])>threshold]
                mask=torch.zeros_like(values[site],dtype=torch.bool)
                for n in chosen:assign(mask,n,True)
                counts[l]=len(chosen)
                def edit(x,mask=mask,mode=mode,ref=reference[site]):
                    keep=mask if mode=='keep_selected' else ~mask
                    return torch.where(keep,x,ref)
                patches[site]=edit
            changed=graph.run(patches,grad=False)
            records.append({'node_threshold':threshold,'mode':mode,'selected_count_by_layer':counts,
                'margin':float(changed['margin']),'clean_margin':clean,'patch_minus_clean':float(changed['margin'])-clean,
                'non_kept_features':'set to reference state; SAE error preserved at each edited layer',
                'measurement':'multilayer SAE node-defined subgraph intervention; not edge-level faithfulness'})
    deletions=[]
    families={'Attention (main branch)':['attention_projection'],'MLP (main branch)':['mlp_output'],
        'Residual (skip branch)':['attn_skip','mlp_skip'],'LayerNorm input (residual add)':['attention_add','mlp_add'],
        'LayerNorm output':['attention_ln','mlp_ln'],'SAE error':['error']}
    for fam,ends in families.items():
        sites=[f'L{l}.{end}' for l in graph.layers for end in ends]
        for ref_name in ['reference','zero']:
            over={s:(lambda x,s=s:reference[s].clone()) if ref_name=='reference' else torch.zeros_like for s in sites}
            changed=graph.run(over,grad=False)
            deletions.append({'module_family':fam,'replacement':ref_name,'replaced_output_sites':sites,'margin':float(changed['margin']),
                'patch_minus_clean':float(changed['margin'])-clean,'intervention':'replace entire indicated outputs; parameters unchanged'})
    return {'node_cut_recovery':records,'module_type_deletions':deletions,'edge_level_faithfulness':False}


# ============================================================================
# Edge-faithfulness diagnosis and the selectable-mechanism evaluation (v2).
# The original edge_circuit_faithfulness above is kept unchanged for comparison.
# ============================================================================
OUTPUT_CHAIN=('CLS','pooler_dense','pooler_tanh','classifier_input','logits','margin')

SELECTABLE={('feature','reconstruction'):'sae_feature',('feature_group','reconstruction'):'sae_feature_group',
    ('error','reconstruction'):'sae_error',('attention_projection','residual_add'):'residual_main_attention',
    ('mlp_output','residual_add'):'residual_main_mlp',('residual_skip','residual_add'):'residual_skip',
    ('attention_head','attention_output'):'attention_head',('attention_query','attention_scores'):'attention_qk_query',
    ('attention_key','attention_scores'):'attention_qk_key',('attention_value','attention_head'):'attention_ov_value'}


def edge_class(e):
    """Selectable mechanism class, or None for a structural backbone edge.

    Selectable = a contribution entering an additive aggregation or an attention
    route, whose removal (source slice -> reference, at that destination only) is
    a well-defined intervention:  SAE coordinate -> reconstruction (D(z)+e is
    additive), residual main / skip branch -> add, head context -> merged heads
    (linear concat + projection), query/key -> scores (QK route, includes every
    cross-position key), value -> head context (OV route).
    Backbone = everything else: clones/identity, LayerNorm input/output, MLP
    internals (dense->GELU->dense), masks, softmax, the CLS/pooler/classifier
    chain.  Backbone edges are always kept and never enter a budget."""
    c=SELECTABLE.get((e['source_type'],e['target_type']))
    if c=='residual_skip':c+='_attention' if e['target_site'].endswith('attention_add') else '_mlp'
    return c


def _cross(e):
    return e['source_position'] is not None and e['target_position'] is not None and e['source_position']!=e['target_position']


def diagnose_legacy_faithfulness(graph,values,nodes,edges,reference,legacy=None,fractions=(.01,.05,.1,.25,.5),random_repeats=3,seed=0):
    """Re-draw EXACTLY the legacy circuits (same ranking, same RNG sequence) and log
    why Random / Complement can be identically 0: blocking any single edge of the
    CLS->pooler->classifier->margin chain makes the margin read reference inputs,
    i.e. M = M(empty) bit for bit."""
    clean=float(values['margin'])
    run=lambda es:float(replay_edges(graph,reference,es,nodes)['margin'])
    empty=run(edges)
    chain=[e for e in edges if e['target_site'] in OUTPUT_CHAIN];chain_ids={e['edge_id'] for e in chain}
    margin_edge=[e for e in edges if e['target_site']=='margin'];margin_ids={e['edge_id'] for e in margin_edge}
    block_margin_only=run(margin_edge)
    ranked=sorted([e for e in edges if e['metric_sensitive_target'] and e['edge_ie_abs']>0],key=lambda e:-e['edge_ie_abs'])
    rng=random.Random(seed);rows=[]
    for i,frac in enumerate(fractions):
        k=max(1,int(round(frac*len(ranked))));top=ranked[:k];tid={e['edge_id'] for e in top}
        keep=run([e for e in edges if e['edge_id'] not in tid]);comp=run(top)
        rand=[]
        for r in range(random_repeats):
            ids={e['edge_id'] for e in rng.sample(ranked,k)}
            kept=run([e for e in edges if e['edge_id'] not in ids])
            rec={'kept_margin':kept,'equals_empty_exactly':kept==empty,'contains_all_output_chain_edges':chain_ids<=ids,
                 'contains_logits_to_margin_edge':bool(margin_ids&ids),
                 'output_chain_edges_contained':len(chain_ids&ids),'backbone_edges':sum(edge_class(e) is None for e in ranked if e['edge_id'] in ids)}
            if legacy:
                old=legacy['budgets'][i]['random_equal_budget'][r]
                rec['legacy_kept_margin']=old.get('kept_margin');rec['reproduces_legacy']=abs(old.get('kept_margin',math.nan)-kept)<1e-5
            rand.append(rec)
        row={'fraction':frac,'k':k,'top_kept_margin':keep,'top_complement_margin':comp,
             'complement_equals_empty_exactly':comp==empty,'top_contains_all_output_chain_edges':chain_ids<=tid,
             'top_contains_logits_to_margin_edge':bool(margin_ids&tid),
             'top_backbone_edges':sum(edge_class(e) is None for e in top),'top_selectable_edges':sum(edge_class(e) is not None for e in top),
             'random':rand}
        if legacy:
            old=legacy['budgets'][i]['top'];row['legacy_top_faithfulness']=old.get('faithfulness')
            row['reproduces_legacy_top']=abs(old.get('kept_margin',math.nan)-keep)<1e-5
        rows.append(row)
    return {'clean_margin':clean,'empty_margin':empty,'block_only_logits_to_margin_margin':block_margin_only,
        'blocking_one_output_edge_equals_empty':block_margin_only==empty,'output_chain_edges':sorted(chain_ids),
        'universe_edges':len(edges),'ranked_edges':len(ranked),
        'ranked_backbone_fraction':sum(edge_class(e) is None for e in ranked)/max(1,len(ranked)),'budgets':rows,
        'explanation':'legacy universe mixes structural backbone with selectable mechanisms. Any circuit lacking the '
                      'logits->margin edge returns M(empty) bit for bit (F=0); lacking any other CLS/pooler/classifier '
                      'edge makes M a constant independent of every upstream mechanism. Equal-budget random sets rarely '
                      'contain these few top-ranked edges, and the complement of a top set removes them, so both score '
                      '0 by construction rather than by causal evidence.'}


def faithfulness_invariants(graph,values,nodes,edges,reference,concepts=()):
    """Full / No-op / Empty / complement-partition checks for the v2 universe."""
    sel=[e for e in edges if edge_class(e)];clean=float(values['margin'])
    clean_values={k:v.detach() for k,v in values.items()}
    full=float(replay_edges(graph,reference,[],nodes)['margin'])
    noop=float(replay_edges(graph,clean_values,sel,nodes)['margin'])
    empty_v=replay_edges(graph,reference,sel,nodes);empty=float(empty_v['margin'])
    trivial=sum(bool(torch.equal(select(values[e['source_site']],_n(nodes,e['source_node_id'])),
                                 select(reference[e['source_site']],_n(nodes,e['source_node_id'])))) for e in sel)
    res={'clean_margin':clean,'full_margin':full,'noop_margin':noop,'empty_margin':empty,
        'full_equals_clean':abs(full-clean)<=1e-5,'noop_equals_clean':abs(noop-clean)<=1e-5,
        'empty_finite':math.isfinite(empty),'denominator':clean-empty,'normalizable':abs(clean-empty)>=1e-3,
        'selectable_edges':len(sel),'backbone_edges':len(edges)-len(sel),
        'selectable_edges_with_reference_equal_clean':trivial,
        'empty_definition':'every selectable mechanism replayed at its reference at its destination; backbone kept',
        'full_definition':'no edge replayed (clean forward through the explicit graph)'}
    res['passed']=res['full_equals_clean'] and res['noop_equals_clean'] and res['empty_finite']
    return res


_NODE_CACHE={}
def _n(nodes,nid):
    key=id(nodes)
    if _NODE_CACHE.get('key')!=key:_NODE_CACHE.clear();_NODE_CACHE['key']=key;_NODE_CACHE['map']={n['node_id']:n for n in nodes}
    return _NODE_CACHE['map'][nid]


def readout_edges(edges,graph,position=0):
    """Selectable inputs of the last layer's MLP residual add at the readout (CLS)
    position.  Everything downstream of that add is backbone, so a circuit that
    replays ALL of them returns M(empty) bit for bit (a single-point cut)."""
    site=f'L{graph.last}.mlp_add'
    return [e for e in edges if edge_class(e) and e['target_site']==site and e['target_position']==position]


def edge_circuit_faithfulness_v2(graph,values,nodes,edges,reference,rankings,fractions=(.01,.05,.1,.25,.5,1.),
                                 random_repeats=5,seed=0,concepts=(),paths=(),norm_rel=.1,norm_abs=.1,readout_position=0):
    """Selectable-mechanism edge faithfulness with stratified random controls.

    Universe U = selectable edges (``edge_class``); budgets are fractions of the
    metric-sensitive selectable pool P.  Circuit C (subset of P): replay U \\ C at
    reference; complement: replay C; empty: replay U; full: replay nothing.
    F(C) = (M(C)-M(empty)) / (M(full)-M(empty)).  Random controls match C's
    composition over strata (class, target layer, cross-position) and are drawn
    uniformly inside each stratum of P.  Concept retention uses z_c in place of M.

    Normalization is declared valid only when |M(full)-M(empty)| >=
    max(norm_rel*|M(full)|, norm_abs); otherwise F is None (never a default).
    ``*_cuts_readout`` marks circuits whose replayed set contains every selectable
    input of the final CLS residual add: their margin equals M(empty) by
    construction, which is reported, not read as causal evidence."""
    lookup={n['node_id']:n for n in nodes}
    U=[e for e in edges if edge_class(e)];P=[e for e in U if e['metric_sensitive_target']];pid={e['edge_id'] for e in P}
    byid={e['edge_id']:e for e in U}
    stratum=lambda e:(edge_class(e),e['target_layer'],_cross(e))
    strata={}
    for e in P:strata.setdefault(stratum(e),[]).append(e['edge_id'])
    mass={e['edge_id']:e['edge_ie_abs'] for e in P};total_mass=sum(mass.values())
    concept_edges={c['node_id']:[e['edge_id'] for e in P if e['source_node_id']==c['node_id']] for c in concepts}
    def measure(blocked_ids):
        v=replay_edges(graph,reference,[byid[i] for i in blocked_ids],nodes)
        return {'margin':float(v['margin']),'concepts':{c['node_id']:float(select(v[c['site']],c)) for c in concepts}}
    allU=[e['edge_id'] for e in U]
    clean={'margin':float(values['margin']),'concepts':{c['node_id']:float(select(values[c['site']],c)) for c in concepts}}
    empty=measure(allU)
    min_den=max(norm_rel*abs(clean['margin']),norm_abs)
    readout={e['edge_id'] for e in readout_edges(U,graph,readout_position)}
    def score(kept,comp,C):
        out=faithfulness_metrics(clean['margin'],empty['margin'],kept['margin'],comp['margin'],minimum_denominator=min_den)
        out.update(kept_equals_empty_exactly=kept['margin']==empty['margin'],complement_equals_empty_exactly=comp['margin']==empty['margin'],
            kept_cuts_readout=bool(readout) and not (readout&C),complement_cuts_readout=bool(readout) and readout<=C,
            kept_raw_recovery=kept['margin']-empty['margin'],complement_raw_recovery=comp['margin']-empty['margin'])
        ret={}
        for c in concepts:
            cid=c['node_id'];den=clean['concepts'][cid]-empty['concepts'][cid]
            ret[cid]=(kept['concepts'][cid]-empty['concepts'][cid])/den if abs(den)>=1e-4 else None
        valid=[v for v in ret.values() if v is not None]
        out.update(kept_concepts=kept['concepts'],complement_concepts=comp['concepts'],concept_retention=ret,
            mean_concept_retention=sum(valid)/len(valid) if valid else None,
            concepts_with_kept_output_edge=sum(any(i in C for i in ids) for ids in concept_edges.values()),
            attribution_mass_retained=sum(mass[i] for i in C)/total_mass if total_mass else None,
            effective_paths=sum(1 for p in paths if (s:=[i for i in p['path_edge_ids'] if i in pid]) and set(s)<=C),
            composition={str(k):v for k,v in _composition(C,byid,stratum).items()})
        return out
    rng=random.Random(seed);results={}
    for name,order in rankings.items():
        order=[i for i in order if i in pid];rows=[]
        for frac in fractions:
            k=max(1,int(round(frac*len(P))));C=set(order[:k])
            kept=measure([i for i in allU if i not in C]);comp=measure(sorted(C))
            comp_counts={}
            for i in C:comp_counts[stratum(byid[i])]=comp_counts.get(stratum(byid[i]),0)+1
            rand=[]
            for _ in range(random_repeats):
                R=set()
                for s,cnt in comp_counts.items():R|=set(rng.sample(strata[s],min(cnt,len(strata[s]))))
                rand.append(score(measure([i for i in allU if i not in R]),measure(sorted(R)),R)|{'size':len(R)})
            vals=[r['faithfulness'] for r in rand if r['faithfulness'] is not None]
            rows.append({'fraction':frac,'selected':len(C),'top':score(kept,comp,C),'random':rand,
                'random_mean_faithfulness':sum(vals)/len(vals) if vals else None,
                'random_exact_stratum_match':all(r['size']==len(C) for r in rand)})
        results[name]=rows
    return {'clean':clean,'empty':empty,'universe_selectable':len(U),'pool_sensitive_selectable':len(P),
        'normalization_minimum_denominator':min_den,'normalization_rule':f'|M(full)-M(empty)| >= max({norm_rel}*|M(full)|, {norm_abs})',
        'raw_denominator':clean['margin']-empty['margin'],'readout_edges':sorted(readout),
        'backbone_edges':len(edges)-len(U),'strata':{str(k):len(v) for k,v in strata.items()},'rankings':results,
        'definitions':{'full':'no replay','empty':'all selectable edges at reference; backbone always kept',
            'complement':'replay exactly the selected edges (same universe, same reference)',
            'random':'stratified by (class, target layer, cross-position) matching the selected set',
            'normalization':f'None when |M(full)-M(empty)| < max({norm_rel}*|M(full)|, {norm_abs}) (margin) or |z(full)-z(empty)| < 1e-4 (concept)'}}


def _composition(C,byid,stratum):
    out={}
    for i in C:k=stratum(byid[i])[0];out[k]=out.get(k,0)+1
    return out
