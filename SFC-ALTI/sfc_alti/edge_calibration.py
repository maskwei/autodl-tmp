"""Destination-specific edge patching and calibrated local edge attribution.

Edge masks act only on the selected target slice, including cross-position
attention dependencies. Other consumers of the source are never edited.
"""
import torch
from .bert_module_attribution import select, assign


def replay_edges(graph, references, blocked, nodes, grad=False):
    lookup={n['node_id']:n for n in nodes}
    groups={}
    for e in blocked:
        groups.setdefault(e['target_site'],{}).setdefault(e['target_node_id'],[]).append(e)
    values={}
    with torch.set_grad_enabled(grad):
        for op in graph.operations:
            args=[values[p] for p in op.parents]
            output=op.function(*args)
            if op.name in groups:
                output=output.clone()
                for target_id,edges in groups[op.name].items():
                    altered=[a.clone() for a in args]
                    for edge in edges:
                        source=lookup[edge['source_node_id']]
                        pi=op.parents.index(edge['source_site'])
                        reference=references[edge['source_site']]
                        if reference.shape!=altered[pi].shape:raise ValueError('Reference shape mismatch')
                        assign(altered[pi],source,select(reference,source))
                    patched=op.function(*altered)
                    target=lookup[target_id]
                    assign(output,target,select(patched,target))
            values[op.name]=output
    return values


def local_methods(graph, values, gradients, reference, source, target, steps=(16,32,64)):
    """Fixed clean co-parents and fixed clean downstream metric gradient.

    A2 integrates the local vector response, projected onto the same downstream
    gradient as A0/A1. It is not integrated full-output causal effect; the latter
    is measured separately by destination-specific replay.
    """
    op=graph.by_name[target['site']]
    pi=op.parents.index(source['site'])
    args=[values[p].detach() for p in op.parents]
    clean=args[pi]
    ref=reference[source['site']]
    assert ref.shape==clean.shape
    x=select(clean,source).detach()
    r=select(ref,source).detach()
    weight=select(gradients[target['site']],target).detach()
    def response(z):
        inputs=list(args);changed=clean.clone();assign(changed,source,z)
        inputs[pi]=changed
        return select(op.function(*inputs),target)
    def projected(z):return (response(z)*weight).sum()
    leaf=x.clone().requires_grad_(True)
    derivative=torch.autograd.grad(projected(leaf),leaf)[0]
    results={'A0':float((derivative*(-x)).sum()),'A1':float((derivative*(r-x)).sum()),
        'reference_strategy':'real reference state, same site/head/position/shape',
        'other_parents':'fixed clean values','downstream_gradient':'fixed clean metric gradient',
        'local_vjp':derivative.detach(),'direction':r-x,'A2':{},'A2_zero':{}}
    for tag,baseline in [('A2',r),('A2_zero',torch.zeros_like(x))]:
        delta=x-baseline
        for count in steps:
            average=torch.zeros_like(x)
            for i in range(count):
                z=(baseline+(i+.5)/count*delta).detach().requires_grad_(True)
                average+=torch.autograd.grad(projected(z),z)[0].detach()/count
            results[tag][str(count)]=float((average*(-delta)).sum())
    with torch.no_grad():
        results['actual_local_projected_nonzero']=float(projected(r)-projected(x))
        results['actual_local_projected_zero']=float(projected(torch.zeros_like(x))-projected(x))
    return results


def faithfulness_metrics(clean,empty,kept,complement,minimum_denominator=1e-5):
    denominator=clean-empty
    valid=abs(denominator)>=minimum_denominator
    return {'clean_margin':clean,'empty_margin':empty,'kept_margin':kept,
        'complement_margin':complement,'denominator':denominator,'normalization_valid':valid,
        'faithfulness':(kept-empty)/denominator if valid else None,
        'complement_retained_fraction':(complement-empty)/denominator if valid else None,
        'selected_edge_necessity':(clean-complement)/denominator if valid else None,
        'clipped':False,'level':'edge; only relative to the declared patchable edge universe'}
