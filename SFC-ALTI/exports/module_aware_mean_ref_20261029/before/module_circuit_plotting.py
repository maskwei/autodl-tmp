"""Data-derived Graphviz module/candidate/path views and threshold statistics."""
from collections import Counter,defaultdict,deque
from pathlib import Path
from .circuit_graph import write_json


def stats(nodes,edges):
    indegree=Counter(e['target_node_id'] for e in edges);outdegree=Counter(e['source_node_id'] for e in edges)
    kinds=defaultdict(list)
    for n in nodes:kinds[n['node_type']].append(n['attribution_score'])
    shares={}
    for l in [9,10,11]:
        sums={k:sum(abs(n['attribution_score']) for n in nodes if n['layer']==l and n['node_type']==k)
              for k in ['feature','feature_group','error']}
        denom=sum(sums.values())
        shares[l]={'absolute_node_ie':sums,'absolute_ie_fraction':{k:v/denom if denom else None for k,v in sums.items()},
                   'meaning':'within a single SAE cut; descriptive absolute first-order IE, not causal variance explained'}
    cross=sum(e['source_position'] is not None and e['target_position'] is not None and
              e['source_position']!=e['target_position'] for e in edges)
    return {'nodes':len(nodes),'edges':len(edges),'nodes_by_layer':dict(Counter(str(n['layer']) for n in nodes)),
        'nodes_by_type':dict(Counter(n['node_type'] for n in nodes)),
        'edges_by_layer_pair':dict(Counter(f"{e['source_layer']}->{e['target_layer']}" for e in edges)),
        'positive_edges':sum(e['edge_ie_signed']>0 for e in edges),'negative_edges':sum(e['edge_ie_signed']<0 for e in edges),
        'zero_edges':sum(e['edge_ie_signed']==0 for e in edges),'cross_position_edges':cross,
        'cross_position_fraction':cross/max(1,len(edges)),
        'isolated_nodes':[n['node_id'] for n in nodes if not indegree[n['node_id']] and not outdegree[n['node_id']]],
        'attribution_by_type':{k:{'count':len(v),'signed_sum':sum(v),'abs_sum':sum(map(abs,v)),
            'min':min(v),'max':max(v)} for k,v in kinds.items()},'sae_feature_error_shares':shares}


def measured_path(nodes,edges):
    """BFS on actual nonzero edges, requiring a middle-layer feature and families."""
    lookup={n['node_id']:n for n in nodes};adj=defaultdict(list)
    for e in sorted(edges,key=lambda e:-e['edge_ie_abs']):
        if e['edge_ie_abs']>1e-12:adj[e['source_node_id']].append(e)
    def flags(n):
        k=n['node_type'];v=0
        if k.startswith('attention'):v|=1
        if k.startswith('mlp'):v|=2
        if k.startswith('residual'):v|=4
        if k=='layernorm':v|=8
        if k=='feature' and n['layer']==10:v|=16
        return v
    starts=sorted([n for n in nodes if n['layer']==9 and n['node_type']=='feature'],
                  key=lambda n:-abs(n['attribution_score']))
    q=deque();seen=set()
    for n in starts:q.append((n['node_id'],flags(n),[]))
    while q:
        u,mask,path=q.popleft()
        if (u,mask) in seen:continue
        seen.add((u,mask));n=lookup[u]
        if n['node_type']=='feature' and n['layer']==11 and mask==31:
            return {'nodes':[lookup[path[0]['source_node_id']]]+[lookup[e['target_node_id']] for e in path],
                    'edges':path,'selection':'shortest actual nonzero path covering four native families and layer10 feature',
                    'path_weight_product':'not computed; no contribution propagation'}
        for e in adj[u]:
            t=e['target_node_id'];q.append((t,mask|flags(lookup[t]),path+[e]))
    return {'nodes':[],'edges':[],'selection':'no path satisfies the declared coverage; do not fabricate one'}


def plot_nodes(path,nodes,edges,title,limit=None):
    from graphviz import Digraph
    original=(len(nodes),len(edges))
    if limit:
        edges=sorted(edges,key=lambda e:-e['edge_ie_abs'])[:limit]
        ids={e[k] for e in edges for k in ['source_node_id','target_node_id']}
        nodes=[n for n in nodes if n['node_id'] in ids]
    g=Digraph('circuit',format='svg');g.attr(rankdir='LR',label=title,fontname='DejaVu Sans')
    g.attr('node',fontname='DejaVu Sans',fontsize='9')
    # Graphviz edge() interprets ':' as a port, even inside source sample IDs.
    # Keep scientific IDs in JSON and use local opaque DOT identifiers.
    dot_ids={n['node_id']:f'n{i}' for i,n in enumerate(nodes)}
    colors={'feature':'#d6eaf8','error':'#f5cba7','layernorm':'#d5f5e3','residual_add':'#e8daef',
            'residual_skip':'#f4ecf7','feature_group':'#e5e7e9'}
    for n in nodes:
        detail=f"p{n['position']}" if n['position'] is not None else ''
        if n['head_id'] is not None:detail+=f" h{n['head_id']}"
        if n['feature_id'] is not None:detail+=f" f{n['feature_id']}"
        g.node(dot_ids[n['node_id']],f"{n['site']}\n{n['node_type']} {detail}\nIE {n['attribution_score']:+.3g}",
            style='filled',fillcolor=colors.get(n['node_type'],'#ffffff'),
            shape='diamond' if n['node_type']=='error' else 'box')
    for e in edges:
        g.edge(dot_ids[e['source_node_id']],dot_ids[e['target_node_id']],label=f"{e['edge_ie_signed']:+.3g}",
               color='#b33b35' if e['edge_ie_signed']<0 else '#245bb0',fontsize='8')
    g.render(str(path),cleanup=False)
    write_json(str(path)+'.display.json',{'complete_data_counts':original,'displayed_nodes':[n['node_id'] for n in nodes],
        'displayed_edges':[e['edge_id'] for e in edges],'edge_display_limit':limit})


def export_views(directory,nodes,edges,graph,thresholds):
    from graphviz import Digraph
    directory=Path(directory);directory.mkdir(exist_ok=True)
    summaries=[]
    for i,(tn,te) in enumerate(thresholds):
        ns=[n for n in nodes if abs(n['attribution_score'])>tn or n['node_type']=='output']
        ids={n['node_id'] for n in ns}
        es=[e for e in edges if e['edge_ie_abs']>te and e['source_node_id'] in ids and e['target_node_id'] in ids]
        config={'node_threshold':tn,'edge_threshold':te,'comparison':'strict abs greater than'}
        write_json(directory/f'threshold_{i}.json',{'config':config,'nodes':ns,'edges':es})
        st=stats(ns,es)|config
        # Reachability from any Layer9 SAE feature to Layer11 feature.
        reachable={n['node_id'] for n in ns if n['layer']==9 and n['node_type']=='feature'}
        for _ in range(len(graph.operations)):
            new=reachable|{e['target_node_id'] for e in es if e['source_node_id'] in reachable}
            if new==reachable:break
            reachable=new
        st['layer11_features_reachable_from_layer9']=[n['node_id'] for n in ns if n['layer']==11 and
                                                     n['node_type']=='feature' and n['node_id'] in reachable]
        summaries.append(st)
        plot_nodes(directory/f'threshold_{i}',ns,es,f'BERT | node>{tn:g}, edge>{te:g} | strongest 80 edges shown',80)
    path=measured_path(nodes,edges);write_json(directory/'measured_path.json',path)
    if path['edges']:plot_nodes(directory/'measured_path',path['nodes'],path['edges'],'Measured Layer 9 -> 10 -> 11 path')
    agg=defaultdict(list)
    for e in edges:agg[(e['source_site'],e['target_site'])].append(e['edge_ie_signed'])
    g=Digraph('modules',format='svg');g.attr(rankdir='LR',label='Actual BERT operators; edge labels aggregate measured candidate edges')
    for op in graph.operations:g.node(op.name,f'{op.name}\n{op.kind}',shape='box')
    site_edges=[]
    for (s,t),v in agg.items():
        g.edge(s,t,label=f'n={len(v)} sum={sum(v):+.3g}',fontsize='8')
        site_edges.append({'source_site':s,'target_site':t,'candidate_edges':len(v),'signed_sum':sum(v),'abs_sum':sum(map(abs,v))})
    g.render(str(directory/'module_overview'),cleanup=False)
    write_json(directory/'module_overview.json',{'nodes':[{'site':o.name,'kind':o.kind,'parents':o.parents,
        'module':o.module_name} for o in graph.operations],'measured_edge_aggregates':site_edges})
    write_json(directory/'threshold_statistics.json',summaries)
    return summaries,path
