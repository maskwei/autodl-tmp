"""SFC first-order edge IE on explicit heterogeneous local dependencies.

For edge u->d: <J_{d,u}^T grad_d M, reference_u-clean_u>.
Other inputs of the local operator are detached leaves: this is direct-path
isolation, not a total-effect edge between nonadjacent modules. Full attention
softmax and LayerNorm Jacobians are differentiated without frozen statistics.
"""
from collections import defaultdict
import torch


def select(tensor,node):
    if node['layout']=='global':return tensor[0]
    p=node['position']
    if node['layout']=='head':return tensor[0,node['head_id'],p]
    if node['node_type']=='feature':return tensor[0,p,node['feature_id']]
    if node['node_type']=='feature_group':
        mask=torch.ones(tensor.shape[-1],dtype=torch.bool,device=tensor.device)
        mask[node['excluded_feature_ids']]=False
        return tensor[0,p,mask]
    return tensor[0,p]


def assign(tensor,node,value):
    if node['layout']=='global':tensor[0]=value;return
    p=node['position']
    if node['layout']=='head':tensor[0,node['head_id'],p]=value
    elif node['node_type']=='feature':tensor[0,p,node['feature_id']]=value
    elif node['node_type']=='feature_group':
        mask=torch.ones(tensor.shape[-1],dtype=torch.bool,device=tensor.device)
        mask[node['excluded_feature_ids']]=False
        tensor[0,p,mask]=value
    else:tensor[0,p]=value


def direction(tensor,node):
    out=torch.zeros_like(tensor);assign(out,node,-select(tensor,node));return out


def make_nodes(graph,values,grads,sample,selected,feature_count=3):
    nodes=[];by_site=defaultdict(list)
    for op in graph.operations:
        value=values[op.name];grad=grads[op.name]
        positions=[None] if op.layout=='global' else range(value.shape[2] if op.layout=='head' else value.shape[1])
        heads=range(value.shape[1]) if op.layout=='head' else [None]
        for h in heads:
            for p in positions:
                specs=[(op.kind,None,[])]
                if op.kind=='feature':
                    scores=(value[0,p]*grad[0,p]).abs()
                    active=value[0,p]>0
                    ranked=torch.argsort(scores.masked_fill(~active,-1),descending=True).tolist()
                    chosen=[f for f in ranked[:feature_count] if active[f]]
                    if op.layer==11 and p==0:
                        seeds=sorted([f for f in selected if active[f]],key=lambda f:-float(scores[f]))[:2]
                        chosen=list(dict.fromkeys(seeds+chosen))
                    specs=[('feature',f,[]) for f in chosen]+[('feature_group',None,chosen)]
                for kind,f,excluded in specs:
                    node={'node_id':f'{sample}|{op.name}|p{p}|h{h}|{kind}|f{f}',
                        'sample_id':sample,'site':op.name,'layer':op.layer,'position':p,
                        'node_type':kind,'module_name':op.module_name,'head_id':h,'feature_id':f,
                        'layout':op.layout,'excluded_feature_ids':excluded,
                        'activation_reference':'zero at this node output; external attention mask and parameters unchanged',
                        'tensor_evidence':f'activations.pt::{op.name}',
                        'gradient_evidence':f'gradients.pt::{op.name}',
                        'attribution_method':'first-order SFC attrib; clean output gradient contracted with zero-clean'}
                    x=select(value,node).detach();g=select(grad,node)
                    node.update(tensor_shape=list(x.shape),attribution_score=float((-x*g).sum()),
                        activation_norm=float(x.norm()),gradient_norm=float(g.norm()),calculation_status='computed')
                    assert torch.isfinite(x).all() and torch.isfinite(g).all()
                    nodes.append(node);by_site[op.name].append(node)
    return nodes,by_site


def direct_edges(graph,values,grads,by_site,progress=None,cache_dir=None,identity=None):
    from pathlib import Path
    edges=[];evidence={};zero_counts={}
    for oi,op in enumerate(graph.operations):
        if not op.parents:continue
        cache=Path(cache_dir)/f'op_{oi:03d}.pt' if cache_dir else None
        if cache and cache.exists():
            saved=torch.load(cache,map_location='cpu',weights_only=True)
            assert saved['identity']==identity and saved['site']==op.name
            edges.extend(saved['edges']);evidence.update(saved['evidence']);zero_counts[op.name]=saved['zeros']
            continue
        edge_start=len(edges)
        parents=[values[p].detach().requires_grad_(True) for p in op.parents]
        out=op.function(*parents)
        zero=0
        for target in by_site[op.name]:
            scalar=(select(out,target)*select(grads[op.name],target)).sum()
            local=torch.autograd.grad(scalar,parents,retain_graph=True,allow_unused=True)
            for parent,vjp in zip(op.parents,local):
                if vjp is None:continue
                for source in by_site[parent]:
                    v=select(vjp,source).detach()
                    if not bool(torch.any(v!=0)):
                        zero+=1;continue
                    delta=-select(values[parent],source).detach()
                    weight=float((v*delta).sum())
                    assert torch.isfinite(v).all() and torch.isfinite(delta).all()
                    eid=f'e{len(edges):06d}'
                    edge={'edge_id':eid,'sample_id':source['sample_id'],
                        'source_node_id':source['node_id'],'target_node_id':target['node_id'],
                        'source_site':parent,'target_site':op.name,
                        'source_layer':source['layer'],'target_layer':target['layer'],
                        'source_position':source['position'],'target_position':target['position'],
                        'source_type':source['node_type'],'target_type':target['node_type'],
                        'edge_ie_signed':weight,'edge_ie_abs':abs(weight),
                        'attribution_method':'local eager VJP dot (zero-clean), clean downstream metric gradient',
                        'reference_strategy':'zero source node output',
                        'path_semantics':'direct_dependency; other parent inputs detached',
                        'local_gradient_evidence':f'edge_derivatives.pt::{eid}',
                        'source_direction_evidence':source['tensor_evidence']+' negated and sliced by node schema'}
                    evidence[eid]={'weighted_local_vjp':v.cpu(),
                        'downstream_metric_gradient':select(grads[op.name],target).detach().cpu()}
                    edges.append(edge)
        zero_counts[op.name]=zero
        if cache:
            cache.parent.mkdir(parents=True,exist_ok=True)
            subset=edges[edge_start:]
            tmp=cache.with_suffix('.tmp')
            torch.save({'identity':identity,'site':op.name,'edges':subset,
                'evidence':{e['edge_id']:evidence[e['edge_id']] for e in subset},'zeros':zero},tmp)
            tmp.replace(cache)
        if progress and oi%10==0:progress(f'direct edges: {oi}/{len(graph.operations)} operators, {len(edges)} candidates')
    return edges,evidence,zero_counts


def total_feature_edges(graph,values,grads,by_site,source_layer,target_layer,target_limit=2):
    """Nonadjacent total effects are separate diagnostics, NEVER graph adjacency."""
    ts=f'L{target_layer}.features'
    targets=sorted([n for n in by_site[ts] if n['node_type']=='feature' and n['position']==0],
                   key=lambda n:-abs(n['attribution_score']))[:target_limit]
    targets+=by_site[f'L{target_layer}.error'][:1]
    parents=[f'L{source_layer}.features',f'L{source_layer}.error']
    result=[]
    for t in targets:
        scalar=(select(values[t['site']],t)*select(grads[t['site']],t)).sum()
        vjps=torch.autograd.grad(scalar,[values[p] for p in parents],retain_graph=True)
        for p,vjp in zip(parents,vjps):
            for s in by_site[p]:
                value=float((select(vjp,s)*(-select(values[p],s))).sum())
                result.append({'source_node_id':s['node_id'],'target_node_id':t['node_id'],
                    'edge_ie_signed':value,'edge_ie_abs':abs(value),'source_position':s['position'],
                    'target_position':t['position'],'source_type':s['node_type'],'target_type':t['node_type'],
                    'source_layer':source_layer,'target_layer':target_layer,
                    'path_semantics':'total_through_all_intermediate_modules; excluded_from_direct_adjacency'})
    return result
