"""Concept-specific sparse circuits on the existing Module-Aware graph.

A *concept* is an original Layer-11 causal Top-K SAE feature at a fixed token
position (default CLS): c = (11, 0, f).  Everything here reuses the existing
graph (bert_module_graph.ModuleGraph), node schema and direct-edge code
(bert_module_attribution.direct_edges): only the downstream metric changes.

Concept-conditioned edge IE  (same exact-local formula as the margin edges,
metric M replaced by the concept activation z_c):

    IE_c(u->d) = < d z_c / d d (clean),  f_d(u <- r_u, co-parents clean) - f_d(clean) >

Concept-mediated margin score of an edge:  IE_c(u->d) * d M / d z_c (clean).
These are first-order selection scores, not measured causal effects; measured
effects come from replay / path-specific / node interventions below.
"""
from collections import defaultdict
import math
import torch
from .bert_module_attribution import select,assign,direction,patched,direct_edges
from .edge_calibration import replay_edges

SAE_TYPES=('feature','feature_group','error')


# ----------------------------------------------------------------------------
# M1: original causal targets and alignment
# ----------------------------------------------------------------------------
def load_causal_targets(selection,layer=11,position=0):
    """Original Top-K (selection order = rank by |mean single-node effect| on the
    causal-validation split).  The original statistic SUMS single-node drops over
    all token positions; the CLS share is recomputed from ``node_effects``."""
    ids=[int(f) for f in selection['feature_sets']['selected'][str(layer)]]
    effects={int(e['feature_id']):e for e in selection.get('feature_effects',[]) if int(e['layer'])==layer}
    agg={f:{'sum':0.,'cls_sum':0.,'abs_sum':0.,'cls_abs_sum':0.,'nodes':0,'cls_nodes':0} for f in ids}
    for n in selection.get('node_effects',[]):
        if int(n['layer'])!=layer or int(n['feature_id']) not in agg:continue
        a=agg[int(n['feature_id'])];d=float(n['delta_margin'])
        a['sum']+=d;a['abs_sum']+=abs(d);a['nodes']+=1
        if int(n['token_position'])==position:a['cls_sum']+=d;a['cls_abs_sum']+=abs(d);a['cls_nodes']+=1
    out=[]
    for rank,f in enumerate(ids):
        e=effects.get(f,{});a=agg[f]
        out.append({'rank':rank,'layer':layer,'position':position,'feature_id':f,
            'mean_effect':e.get('mean_effect'),'ci_low':e.get('ci_low'),'ci_high':e.get('ci_high'),
            'ci_excludes_zero':e.get('ci_excludes_zero'),'direction':e.get('direction'),
            'firing_frequency':e.get('firing_frequency'),'mean_when_active':e.get('mean_when_active'),
            'node_effect_records':a['nodes'],'cls_node_effect_records':a['cls_nodes'],
            'cls_share_of_abs_effect':a['cls_abs_sum']/a['abs_sum'] if a['abs_sum']>0 else None,
            'effect_sign_convention':'delta_margin = clean - ablated (positive = supporting), original single-node ablation'})
    return out


def concept_node(nodes,feature,layer=11,position=0):
    for n in nodes:
        if n['node_type']=='feature' and n['layer']==layer and n['position']==position and n['feature_id']==feature:return n
    return None


# ----------------------------------------------------------------------------
# reachability helpers
# ----------------------------------------------------------------------------
def _upstream_reach(start,edges,weight,threshold):
    parents=defaultdict(list)
    for e in edges:
        w=weight(e)
        if w is not None and abs(w)>threshold:parents[e['target_node_id']].append(e['source_node_id'])
    seen={start};stack=[start]
    while stack:
        u=stack.pop()
        for p in parents[u]:
            if p not in seen:seen.add(p);stack.append(p)
    return seen


def target_coverage(nodes,edges,targets,first,last,concept_ie=None,threshold=0.):
    """Separate node / activation / upstream-connectivity / output-effect coverage.

    Without ``concept_ie`` reachability uses nonzero MARGIN edges (generic, not
    concept-specific); with it, nonzero concept-conditioned edges of that target.
    """
    lookup={n['node_id']:n for n in nodes};rows=[]
    for t in targets:
        n=concept_node(nodes,t['feature_id'],t['layer'],t['position'])
        row={'feature_id':t['feature_id'],'rank':t['rank'],'in_candidate_graph':n is not None}
        if n is None:
            row.update(active=None,reason='not an explicit node: outside the candidate budget of this graph');rows.append(row);continue
        ie=None if concept_ie is None else concept_ie.get(t['feature_id'])
        weight=(lambda e:e['edge_ie_signed']) if ie is None else (lambda e,ie=ie:ie.get(e['edge_id']))
        reach=_upstream_reach(n['node_id'],edges,weight,threshold)
        layers={lookup[r]['layer'] for r in reach if lookup[r]['node_type'] in SAE_TYPES}
        row.update(active=n['activation_norm']>0,reference_active=n['reference_norm']>0,
            direction_norm=n['direction_norm'],margin_node_ie=n['attribution_value'],actual_patch_effect=n.get('actual_patch_effect'),
            has_upstream_edge=any(lookup.get(r) is not None and r!=n['node_id'] for r in reach),
            reaches_layer=sorted(l for l in layers if l is not None and l<last),
            traceable_to_previous_layer=(last-1) in layers,traceable_to_first_layer=first in layers and first<last-1,
            reachability_weight='concept-conditioned edges' if ie is not None else 'nonzero margin edges (generic)',
            reach_threshold=threshold)
        rows.append(row)
    def frac(key):
        v=[r.get(key) for r in rows];return sum(bool(x) for x in v)/len(v) if v else None
    return {'targets':rows,'node_coverage':frac('in_candidate_graph'),'activation_coverage':frac('active'),
        'upstream_connectivity':frac('traceable_to_previous_layer'),'first_layer_connectivity':frac('traceable_to_first_layer'),
        'output_effect_coverage':sum(1 for r in rows if r.get('actual_patch_effect') not in (None,0.))/len(rows) if rows else None,
        'meaning':'node = explicit node exists; activation = active at that token; upstream = nonzero path from an SAE node of '
                  'the previous layer; output effect = nonzero measured full replacement effect on the margin'}


# ----------------------------------------------------------------------------
# M2: concept-conditioned attribution
# ----------------------------------------------------------------------------
def concept_gradients(graph,values,node):
    names=list(values);scalar=select(values[node['site']],node)
    grads=torch.autograd.grad(scalar,[values[n] for n in names],retain_graph=True,allow_unused=True)
    return {n:torch.zeros_like(values[n]) if g is None else g.detach() for n,g in zip(names,grads)}


def concept_edges(graph,values,reference,by_site,margin_edges,node,label,progress=None,cache_dir=None,identity=None):
    """Same structural edge enumeration as the margin pass, concept metric; returns {edge_id: IE_c != 0}."""
    grads=concept_gradients(graph,values,node)
    edges,_,counts=direct_edges(graph,values,grads,reference,by_site,label,progress,cache_dir,identity,keep_evidence=False)
    assert len(edges)==len(margin_edges) and all(a['source_node_id']==b['source_node_id'] and a['target_node_id']==b['target_node_id']
        for a,b in zip(edges,margin_edges)),'concept and margin edge enumerations differ'
    return {e['edge_id']:e['edge_ie_signed'] for e in edges if e['edge_ie_signed']!=0},grads,counts


def concept_total_effects(graph,values,reference,by_site,node,layers):
    """Feature-level SUMMARY: first-order total effect of each lower SAE node on z_c
    through all intermediate modules.  A view of the module graph, never adjacency."""
    scalar=select(values[node['site']],node)
    sites=[f'L{l}.{k}' for l in layers for k in ('features','error')]
    vjps=torch.autograd.grad(scalar,[values[s] for s in sites],retain_graph=True,allow_unused=True)
    rows=[]
    for s,v in zip(sites,vjps):
        if v is None:continue
        for n in by_site[s]:
            val=float((select(v,n)*(select(reference[s],n)-select(values[s],n).detach())).sum())
            if val==0:continue
            rows.append({'source_node_id':n['node_id'],'target_node_id':node['node_id'],'source_layer':n['layer'],
                'source_position':n['position'],'source_type':n['node_type'],'source_feature':n['feature_id'],
                'target_feature':node['feature_id'],'total_effect_on_concept':val,'abs':abs(val),
                'edge_kind':'sae_to_concept_total','is_direct_dependency':False,
                'semantics':'first-order <dz_c/du, r_u-u>, through all modules and positions; summary view only'})
    return sorted(rows,key=lambda r:-r['abs'])


def widest_paths(nodes,edges,weights,concept_id,site_order,last,max_per_layer=10,threshold=0.):
    """Max-bottleneck path from every lower SAE node to the concept on the DIRECT
    module graph, using |concept-conditioned edge IE| as width.

    path_score = min |IE_c| along the path: a deterministic selection heuristic,
    NOT the path's causal effect (that is measured by ``path_specific_effect``)."""
    lookup={n['node_id']:n for n in nodes}
    cand=[e for e in edges if abs(weights.get(e['edge_id'],0.))>threshold]
    cand.sort(key=lambda e:-site_order[e['target_site']])
    best={concept_id:math.inf};nxt={}
    for e in cand:
        d=e['target_node_id']
        if d not in best:continue
        c=min(best[d],abs(weights[e['edge_id']]));u=e['source_node_id']
        if c>best.get(u,0.):best[u]=c;nxt[u]=e
    paths=[]
    by_layer=defaultdict(list)
    for u,score in best.items():
        n=lookup[u]
        if n['node_type'] in SAE_TYPES and n['layer'] is not None and n['layer']<last:by_layer[n['layer']].append((score,u))
    for l,items in by_layer.items():
        for score,u in sorted(items,reverse=True)[:max_per_layer]:
            es=[];cur=u
            while cur!=concept_id:
                e=nxt[cur];es.append(e);cur=e['target_node_id']
            ns=[lookup[u]]+[lookup[e['target_node_id']] for e in es]
            paths.append({'source_node_id':u,'source_layer':l,'source_type':lookup[u]['node_type'],
                'source_feature':lookup[u]['feature_id'],'source_position':lookup[u]['position'],
                'target_concept':concept_id,'target_position':lookup[concept_id]['position'],
                'path_node_ids':[x['node_id'] for x in ns],'path_edge_ids':[e['edge_id'] for e in es],
                'module_types':[x['module_type'] for x in ns],'edge_ie_concept':[weights[e['edge_id']] for e in es],
                'edge_ie_margin':[e['edge_ie_signed'] for e in es],'path_score':score,
                'path_score_definition':'min |concept-conditioned exact-local edge IE| along the path (selection heuristic, not causal)',
                'path_length':len(es),'contains_error':any(x['node_type']=='error' for x in ns),
                'contains_cross_position':any(e['source_position'] is not None and e['target_position'] is not None
                                              and e['source_position']!=e['target_position'] for e in es),
                'module_families':sorted({x['module_type'] for x in ns})})
    return paths


def path_specific_effect(graph,values,reference,lookup,path_edges,concept,margin_grads):
    """Path patching: the source slice takes its reference value and the change is
    propagated ONLY along the listed direct edges (every co-parent and every other
    consumer stays clean); the resulting concept slice is then written into the
    full model to measure the margin.  Also returns the first-order (chained JVP)
    prediction of the same quantity."""
    site=concept['site'];clean_c=select(values[site],concept).detach()
    cur=None;lin=None
    for i,e in enumerate(path_edges):
        s,t=lookup[e['source_node_id']],lookup[e['target_node_id']]
        op=graph.by_name[t['site']];pi=op.parents.index(s['site'])
        args=[values[p].detach() for p in op.parents]
        src=args[pi].clone()
        assign(src,s,select(reference[s['site']],s) if i==0 else cur)
        exact_args=list(args);exact_args[pi]=src
        with torch.no_grad():cur=select(op.function(*exact_args),t).clone()
        base=args[pi]
        if i==0:dirn=direction(base,s,reference[s['site']])
        else:dirn=torch.zeros_like(base);assign(dirn,s,lin)
        def fn(x,args=args,pi=pi,op=op,t=t):
            a=list(args);a[pi]=x;return select(op.function(*a),t)
        _,lin=torch.autograd.functional.jvp(fn,base,dirn)
        lin=lin.detach()
    dz=float((cur-clean_c).sum()) if cur.numel()==1 else float((cur-clean_c).norm())
    changed=graph.run({site:lambda x:_put(x,concept,cur)},grad=False)
    dm=float(changed['margin'])-float(values['margin'])
    g=float(select(margin_grads[site],concept)) if concept['node_type']=='feature' else None
    return {'concept_patch_minus_clean':dz,'margin_patch_minus_clean_via_concept':dm,
        'linear_concept_change':float(lin.sum()),'linear_margin_change':None if g is None else float(lin.sum())*g,
        'supported':True,'semantics':'path-specific patching along direct edges; co-parents and other consumers clean'}


def _put(x,node,value):
    y=x.clone();assign(y,node,value);return y


def _corr(pred,act):
    pairs=[(a,b) for a,b in zip(pred,act) if a is not None and b is not None]
    if len(pairs)<3:return None
    def ranks(v):
        o=sorted(range(len(v)),key=lambda i:v[i]);r=[0.]*len(v)
        for k,i in enumerate(o):r[i]=float(k)
        return r
    a=ranks([p[0] for p in pairs]);b=ranks([p[1] for p in pairs]);n=len(a);ma=sum(a)/n;mb=sum(b)/n
    va=sum((x-ma)**2 for x in a);vb=sum((y-mb)**2 for y in b)
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(va*vb) if va>0 and vb>0 else None


def agreement(pred,act):
    pairs=[(a,b) for a,b in zip(pred,act) if a is not None and b is not None]
    signs=[(a>0)==(b>0) for a,b in pairs if abs(a)>1e-6 and abs(b)>1e-6]
    return {'n':len(pairs),'spearman':_corr(pred,act),
        'mean_absolute_error':sum(abs(a-b) for a,b in pairs)/len(pairs) if pairs else None,
        'sign_agreement':sum(signs)/len(signs) if signs else None}


# ----------------------------------------------------------------------------
# M4: interventions
# ----------------------------------------------------------------------------
def upstream_feature_interventions(graph,values,reference,summary,concept,lookup,watch,top=6):
    """do(z_u = r_u) for the strongest lower SAE nodes of the summary view."""
    site=concept['site'];zc=float(select(values[site],concept));m0=float(values['margin']);rows=[]
    for r in [x for x in summary if x['source_type'] in ('feature','error')][:top]:
        n=lookup[r['source_node_id']]
        changed=graph.run({n['site']:lambda x,n=n:patched(x,n,reference[n['site']])},grad=False)
        downstream=[]
        for w in watch:
            if w['layer'] is None or n['layer'] is None or w['layer']<=n['layer']:continue
            d=float((select(changed[w['site']],w)-select(values[w['site']],w)).sum())
            if d!=0:downstream.append({'node_id':w['node_id'],'patch_minus_clean':d})
        rows.append({'source_node_id':n['node_id'],'source_type':n['node_type'],'source_layer':n['layer'],
            'predicted_concept_change':r['total_effect_on_concept'],
            'concept_patch_minus_clean':float(select(changed[site],concept))-zc,
            'delta_z_task_convention':zc-float(select(changed[site],concept)),
            'margin_patch_minus_clean':float(changed['margin'])-m0,
            'downstream_changes':sorted(downstream,key=lambda d:-abs(d['patch_minus_clean']))[:5]})
    return {'rows':rows,'agreement':agreement([r['predicted_concept_change'] for r in rows],[r['concept_patch_minus_clean'] for r in rows]),
        'semantics':'full replacement of the source SAE node by its reference; SAE error of that layer preserved'}


BRANCH_KINDS={'attention_head':'attention head context','attention_projection':'attention residual MAIN branch',
    'residual_skip':'residual SKIP branch','mlp_output':'MLP residual MAIN branch','mlp_gelu':'MLP intermediate',
    'layernorm':'LayerNorm OUTPUT replaced by its reference (not an edge deletion)'}


def module_branch_interventions(graph,values,reference,path_nodes,concept,concept_grads,per_kind=3):
    site=concept['site'];zc=float(select(values[site],concept));m0=float(values['margin']);rows=[]
    for kind,meaning in BRANCH_KINDS.items():
        pool=[n for n in path_nodes if n['node_type']==kind]
        def pred(n):return float(((select(reference[n['site']],n)-select(values[n['site']],n).detach())*select(concept_grads[n['site']],n)).sum())
        for n in sorted(pool,key=lambda n:-abs(pred(n)))[:per_kind]:
            changed=graph.run({n['site']:lambda x,n=n:patched(x,n,reference[n['site']])},grad=False)
            rows.append({'node_id':n['node_id'],'node_type':kind,'meaning':meaning,'predicted_concept_change':pred(n),
                'concept_patch_minus_clean':float(select(changed[site],concept))-zc,
                'predicted_margin_change':n['attribution_value'],'margin_patch_minus_clean':float(changed['margin'])-m0})
    return {'rows':rows,'agreement_concept':agreement([r['predicted_concept_change'] for r in rows],[r['concept_patch_minus_clean'] for r in rows]),
        'agreement_margin':agreement([r['predicted_margin_change'] for r in rows],[r['margin_patch_minus_clean'] for r in rows])}


def concept_edge_interventions(graph,values,reference,nodes,edges,weights,concept,margin_grads,ranked_ids,top=10,low=6,seed=0):
    """Destination-specific single-edge replay for concept-top and low-score selectable edges."""
    import random
    site=concept['site'];zc=float(select(values[site],concept));m0=float(values['margin'])
    byid={e['edge_id']:e for e in edges};rng=random.Random(seed)
    chosen=ranked_ids[:top]+rng.sample(ranked_ids[top:],min(low,max(0,len(ranked_ids)-top)))
    g=float(select(margin_grads[site],concept));rows=[]
    for eid in chosen:
        e=byid[eid];v=replay_edges(graph,reference,[e],nodes)
        rows.append({'edge_id':eid,'rank':ranked_ids.index(eid),'source_type':e['source_type'],'target_type':e['target_type'],
            'cross_position':e['source_position'] is not None and e['target_position'] is not None and e['source_position']!=e['target_position'],
            'predicted_concept_change':weights.get(eid,0.),'concept_patch_minus_clean':float(select(v[site],concept))-zc,
            'predicted_concept_mediated_margin':weights.get(eid,0.)*g,'predicted_margin_change':e['edge_ie_signed'],
            'margin_patch_minus_clean':float(v['margin'])-m0})
    return {'rows':rows,'agreement_concept':agreement([r['predicted_concept_change'] for r in rows],[r['concept_patch_minus_clean'] for r in rows]),
        'agreement_margin':agreement([r['predicted_margin_change'] for r in rows],[r['margin_patch_minus_clean'] for r in rows])}
