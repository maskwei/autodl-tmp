"""Data-derived Graphviz module/candidate/path views and threshold statistics.

Every drawn edge is a row of the saved candidate edge table; nothing is drawn
by hand.  Large views show the strongest N edges and record the displayed
subset in a sibling ``.display.json``.
"""
from collections import Counter,defaultdict,deque
from pathlib import Path
from .circuit_graph import write_json


def _cross(e):
    return e['source_position'] is not None and e['target_position'] is not None and e['source_position']!=e['target_position']


def stats(nodes,edges):
    layers=sorted({n['layer'] for n in nodes if n['layer'] is not None})
    indegree=Counter(e['target_node_id'] for e in edges);outdegree=Counter(e['source_node_id'] for e in edges)
    kinds=defaultdict(list)
    for n in nodes:kinds[n['node_type']].append(n['attribution_score'])
    shares={}
    for l in layers:
        sums={k:sum(abs(n['attribution_score']) for n in nodes if n['layer']==l and n['node_type']==k)
              for k in ['feature','feature_group','error']}
        denom=sum(sums.values())
        shares[l]={'absolute_node_ie':sums,'absolute_ie_fraction':{k:v/denom if denom else None for k,v in sums.items()},
                   'meaning':'within a single SAE cut; descriptive absolute first-order IE, not causal variance explained'}
    cross=sum(_cross(e) for e in edges)
    by_kind=defaultdict(lambda:{'count':0,'positive':0,'negative':0,'zero':0,'abs_sum':0.})
    for e in edges:
        k=by_kind[e.get('edge_kind','unknown')];k['count']+=1;k['abs_sum']+=e['edge_ie_abs']
        k['positive' if e['edge_ie_signed']>0 else 'negative' if e['edge_ie_signed']<0 else 'zero']+=1
    by_pair=defaultdict(lambda:{'count':0,'abs_sum':0.,'abs_max':0.})
    for e in edges:
        k=by_pair[f"{e['source_type']}->{e['target_type']}"];k['count']+=1;k['abs_sum']+=e['edge_ie_abs'];k['abs_max']=max(k['abs_max'],e['edge_ie_abs'])
    return {'nodes':len(nodes),'edges':len(edges),'nodes_by_layer':dict(Counter(str(n['layer']) for n in nodes)),
        'nodes_by_type':dict(Counter(n['node_type'] for n in nodes)),
        'nodes_by_module_type':dict(Counter(n.get('module_type','?') for n in nodes)),
        'edges_by_layer_pair':dict(Counter(f"{e['source_layer']}->{e['target_layer']}" for e in edges)),
        'edges_by_kind':dict(by_kind),'edges_by_type_pair':dict(by_pair),
        'positive_edges':sum(e['edge_ie_signed']>0 for e in edges),'negative_edges':sum(e['edge_ie_signed']<0 for e in edges),
        'zero_edges':sum(e['edge_ie_signed']==0 for e in edges),'cross_position_edges':cross,
        'cross_position_fraction':cross/max(1,len(edges)),
        'error_node_fraction':sum(n['node_type']=='error' for n in nodes)/max(1,sum(n['node_type'] in ('feature','feature_group','error') for n in nodes)),
        'isolated_nodes':len([n for n in nodes if not indegree[n['node_id']] and not outdegree[n['node_id']]]),
        'attribution_by_type':{k:{'count':len(v),'signed_sum':sum(v),'abs_sum':sum(map(abs,v)),
            'min':min(v),'max':max(v)} for k,v in kinds.items()},'sae_feature_error_shares':shares}


def _flags(n,middle):
    k=n['node_type'];v=0
    if k.startswith('attention'):v|=1
    if k.startswith('mlp'):v|=2
    if k.startswith('residual'):v|=4
    if k=='layernorm':v|=8
    if k=='feature' and n['layer'] in middle:v|=16<<middle.index(n['layer'])
    return v


def measured_path(nodes,edges,first,last,thresholds=(1e-2,1e-3,1e-4,0.)):
    """Shortest actual path first-layer SAE feature -> last-layer SAE feature that
    passes every middle-layer SAE feature cut and the four native families,
    using only edges with |IE| above the largest threshold that admits one."""
    lookup={n['node_id']:n for n in nodes};middle=list(range(first+1,last))
    full=15|sum(16<<i for i in range(len(middle)))
    for th in thresholds:
        adj=defaultdict(list)
        for e in sorted(edges,key=lambda e:-e['edge_ie_abs']):
            if e['edge_ie_abs']>th and e['metric_sensitive_target']:adj[e['source_node_id']].append(e)
        starts=sorted([n for n in nodes if n['layer']==first and n['node_type']=='feature'],key=lambda n:-abs(n['attribution_score']))
        q=deque((n['node_id'],_flags(n,middle),[]) for n in starts);seen=set()
        while q:
            u,mask,path=q.popleft()
            if (u,mask) in seen:continue
            seen.add((u,mask));n=lookup[u]
            if path and n['node_type']=='feature' and n['layer']==last and mask==full:
                return {'edge_threshold':th,'nodes':[lookup[path[0]['source_node_id']]]+[lookup[e['target_node_id']] for e in path],
                        'edges':path,'min_abs_edge':min(e['edge_ie_abs'] for e in path),
                        'selection':'shortest actual path above threshold covering four native families and every middle SAE cut',
                        'path_weight_product':'not computed; no contribution propagation in this stage'}
            for e in adj[u]:
                t=e['target_node_id'];q.append((t,mask|_flags(lookup[t],middle),path+[e]))
    return {'nodes':[],'edges':[],'selection':'no path satisfies the declared coverage; none fabricated'}


def plot_nodes(path,nodes,edges,title,limit=None):
    from graphviz import Digraph
    original=(len(nodes),len(edges))
    if limit:
        edges=sorted(edges,key=lambda e:-e['edge_ie_abs'])[:limit]
        ids={e[k] for e in edges for k in ['source_node_id','target_node_id']}
        nodes=[n for n in nodes if n['node_id'] in ids]
    g=Digraph('circuit',format='svg');g.attr(rankdir='LR',label=title,fontname='DejaVu Sans')
    g.attr('node',fontname='DejaVu Sans',fontsize='9')
    # Graphviz treats ':' as a port separator; keep scientific IDs in JSON only.
    dot_ids={n['node_id']:f'n{i}' for i,n in enumerate(nodes)}
    colors={'feature':'#d6eaf8','error':'#f5cba7','layernorm':'#d5f5e3','residual_add':'#e8daef',
            'residual_skip':'#f4ecf7','feature_group':'#e5e7e9','mlp_gelu':'#fdebd0','mlp_output':'#fdebd0',
            'attention_head':'#fadbd8','attention_projection':'#fadbd8'}
    for n in nodes:
        detail=f"p{n['position']}" if n['position'] is not None else ''
        if n['head_id'] is not None:detail+=f" h{n['head_id']}"
        if n['feature_id'] is not None:detail+=f" f{n['feature_id']}"
        g.node(dot_ids[n['node_id']],f"{n['site']}\n{n['node_type']} {detail}\nIE {n['attribution_score']:+.3g}",
            style='filled',fillcolor=colors.get(n['node_type'],'#ffffff'),
            shape='diamond' if n['node_type']=='error' else 'box')
    for e in edges:
        if e['source_node_id'] not in dot_ids or e['target_node_id'] not in dot_ids:continue
        g.edge(dot_ids[e['source_node_id']],dot_ids[e['target_node_id']],label=f"{e['edge_ie_signed']:+.3g}",
               color='#b33b35' if e['edge_ie_signed']<0 else '#245bb0',fontsize='8')
    g.render(str(path),cleanup=True)
    write_json(str(path)+'.display.json',{'complete_data_counts':original,'displayed_nodes':[n['node_id'] for n in nodes],
        'displayed_edges':[e.get('edge_id') for e in edges],'edge_display_limit':limit})


def sae_view(path,nodes,totals,title,limit=60):
    """Feature/Error cross-layer view from TOTAL-effect diagnostics (labelled as such)."""
    keep=[t for t in totals if t['edge_ie_abs']>0]
    ids={t[k] for t in keep for k in ['source_node_id','target_node_id']}
    plot_nodes(path,[n for n in nodes if n['node_id'] in ids],keep,title+' | TOTAL effects through all modules',limit)


def reachable_upper_features(ns,es,first,last):
    reach={n['node_id'] for n in ns if n['layer']==first and n['node_type']=='feature'}
    nxt=defaultdict(list)
    for e in es:nxt[e['source_node_id']].append(e['target_node_id'])
    q=deque(reach)
    while q:
        u=q.popleft()
        for t in nxt[u]:
            if t not in reach:reach.add(t);q.append(t)
    return [n['node_id'] for n in ns if n['layer']==last and n['node_type']=='feature' and n['node_id'] in reach]


def export_views(directory,nodes,edges,graph,thresholds,totals=()):
    from graphviz import Digraph
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    first,last=graph.first,graph.last
    summaries=[]
    for i,(tn,te) in enumerate(thresholds):
        ns=[n for n in nodes if abs(n['attribution_score'])>tn or n['node_type']=='output']
        ids={n['node_id'] for n in ns}
        es=[e for e in edges if e['edge_ie_abs']>te and e['source_node_id'] in ids and e['target_node_id'] in ids]
        config={'node_threshold':tn,'edge_threshold':te,'comparison':'strict abs greater than'}
        write_json(directory/f'threshold_{i}.json',{'config':config,'node_ids':sorted(ids),'edge_ids':[e['edge_id'] for e in es]})
        st=stats(ns,es)|config
        st['upper_features_reachable_from_first_layer_features']=reachable_upper_features(ns,es,first,last)
        summaries.append(st)
        plot_nodes(directory/f'threshold_{i}',ns,es,f'BERT L{first}-L{last} | node>{tn:g}, edge>{te:g} | strongest 80 edges',80)
    path=measured_path(nodes,edges,first,last);write_json(directory/'measured_path.json',path)
    if path['edges']:plot_nodes(directory/'measured_path',path['nodes'],path['edges'],
                                f"Measured L{first}->L{last} path (all edges |IE|>{path['edge_threshold']:g})")
    if totals:sae_view(directory/'feature_error_total_effects',nodes,list(totals),f'SAE Feature/Error L{first}-L{last}')
    agg=defaultdict(list)
    for e in edges:agg[(e['source_site'],e['target_site'])].append(e['edge_ie_signed'])
    g=Digraph('modules',format='svg');g.attr(rankdir='LR',label='Actual BERT operators; edge labels aggregate measured candidate edges')
    for op in graph.operations:g.node(op.name.replace(':','_'),f'{op.name}\n{op.kind}',shape='box')
    site_edges=[]
    for (s,t),v in agg.items():
        g.edge(s.replace(':','_'),t.replace(':','_'),label=f'n={len(v)} sum={sum(v):+.3g}',fontsize='8')
        site_edges.append({'source_site':s,'target_site':t,'candidate_edges':len(v),'signed_sum':sum(v),'abs_sum':sum(map(abs,v))})
    g.render(str(directory/'module_overview'),cleanup=True)
    write_json(directory/'module_overview.json',{'nodes':[{'site':o.name,'kind':o.kind,'parents':o.parents,
        'module':o.module_name,'linear_in_each_parent':o.linear} for o in graph.operations],'measured_edge_aggregates':site_edges})
    write_json(directory/'threshold_statistics.json',summaries)
    return summaries,path
