"""Position-preserving, signed BERT circuit serialization and Graphviz views."""
import hashlib
import json
from pathlib import Path
from collections import Counter


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def node_id(sample, layer, position, feature, node_type=None):
    kind = node_type or ('error' if feature is None else 'feature')
    if kind not in {'feature', 'error', 'output'}:
        raise ValueError(f'Unsupported node type: {kind}')
    return f"{sample}|{layer}|{position}|{kind}|{feature}"


def graph_stats(nodes, edges):
    touched = {e[k] for e in edges for k in ['source_node_id', 'target_node_id']}
    outgoing = {e['source_node_id'] for e in edges}
    incoming = {e['target_node_id'] for e in edges}
    return {'nodes':len(nodes), 'edges':len(edges),
        'nodes_by_layer':dict(Counter(str(n['layer']) for n in nodes)),
        'nodes_by_type':dict(Counter(n['node_type'] for n in nodes)),
        'edges_by_layer':dict(Counter(f"{e['source_layer']}->{e['target_layer']}" for e in edges)),
        'cross_position_edges':sum(e['target_type']!='output' and
            e['source_position']!=e['target_position'] for e in edges),
        'positive_edges':sum(e['edge_ie_signed']>0 for e in edges),
        'negative_edges':sum(e['edge_ie_signed']<0 for e in edges),
        'isolated_nodes':[n['node_id'] for n in nodes if n['node_id'] not in touched],
        'middle_nodes_with_both_directions':sorted(incoming & outgoing),
        'high_layer_incoming':{n['node_id']:sum(e['target_node_id']==n['node_id'] for e in edges)
            for n in nodes if n['layer']==11}}


def save_views(directory, nodes, edges, thresholds):
    from graphviz import Digraph
    directory = Path(directory)
    stats = []
    for i, (tn, te) in enumerate(thresholds):
        ns = [n for n in nodes if n['node_type']=='output' or abs(n['node_ie'])>tn]
        ids = {n['node_id'] for n in ns}
        es = [e for e in edges if e['edge_ie_abs']>te and
              e['source_node_id'] in ids and e['target_node_id'] in ids]
        cfg = {'node_threshold':tn, 'edge_threshold':te, 'comparison':'strict abs > threshold',
            'endpoint_filtered_edges':sum(e['edge_ie_abs']>te for e in edges)-len(es)}
        write_json(directory/f'view_{i}.json', {'config':cfg,'nodes':ns,'edges':es})
        dot = Digraph('BERT', format='svg')
        dot.attr(rankdir='LR', label=f"BERT feature/error circuit | node>{tn:g}, edge>{te:g}")
        for layer in [9,10,11]:
            with dot.subgraph(name=f'cluster_{layer}') as sub:
                sub.attr(label=f'Layer {layer}')
                for n in ns:
                    if n['layer']!=layer: continue
                    sub.node(n['node_id'], f"L{layer} p{n['token_position']} " +
                        ('error' if n['node_type']=='error' else f"f{n['feature_id']}")+
                        f"\nIE={n['node_ie']:.3g}", shape='diamond' if n['node_type']=='error' else 'ellipse')
        for n in ns:
            if n['node_type']=='output':
                dot.node(n['node_id'], 'Original-prediction logit margin', shape='box')
        for e in es:
            dot.edge(e['source_node_id'], e['target_node_id'], label=f"{e['edge_ie_signed']:+.3g}",
                     color='#2455bd' if e['edge_ie_signed']>0 else '#c0392b')
        dot.render(str(directory/f'view_{i}'), cleanup=False)
        stats.append(cfg | graph_stats(ns, es))
    write_json(directory/'threshold_statistics.json', stats)
    return stats
