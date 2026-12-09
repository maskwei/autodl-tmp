#!/usr/bin/env python3
"""Bounded M0--M4 BERT SST2 original-SAE circuit, with mandatory stage gates.

Run inside the EXISTING SFC-ALTI integration project. Never trains anything.
Full sparse candidate tensors are saved; readable graphs select top incoming
edges per target plus all source error positions, then apply explicit thresholds.
"""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import argparse
import json
import subprocess
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfc_alti.bert_circuit_edges import BertEdges
from sfc_alti.circuit_graph import write_json, digest, node_id, save_views, graph_stats
from sfc_alti.circuit_validation import reconstruction_gate, validate_edges


def log(text):
    print(text, flush=True)


def read(path):
    return _bert_paths().loads_result_json(Path(path).read_text())


def coordinates(effects, selected, count, features):
    """Validated Layer 11 identities first, then an independent active non-CLS target."""
    scores=effects.act[0].abs().clone()
    candidates=[(0,f) for f in selected if float(features[0,0,f])>0]
    candidates.sort(key=lambda pf:(-float(scores[pf]),pf))
    if len(candidates)<count:
        for ix in torch.argsort(scores[0],descending=True).tolist():
            if float(features[0,0,ix])>0 and (0,ix) not in candidates:
                candidates.append((0,ix))
            if len(candidates)>=count:break
    result=candidates[:count]
    if scores.shape[0]>1:
        scores[0]=0
        flat=int(scores.argmax())
        result.append((flat//scores.shape[1],flat%scores.shape[1]))
    return list(dict.fromkeys(result+[(0,None),(1,None)]))


def unpack_edges(sample, tensor, source, target, width, limit):
    """Official sparse axes: target(batch,pos,feature+error), source(...)."""
    tensor=tensor.coalesce().cpu()
    indices, values=tensor.indices(),tensor.values()
    assert indices.shape[0]==6 and torch.isfinite(values).all()
    groups={}
    for i in range(len(values)):
        if float(values[i])==0:continue
        _,q,g,_,p,f=indices[:,i].tolist()
        groups.setdefault((q,g),[]).append((p,f,float(values[i])))
    rows=[]
    for (q,g), entries in groups.items():
        entries.sort(key=lambda x:(-abs(x[2]),x[0],x[1]))
        # All activations were differentiated; selecting upstream by edge weight
        # is not restricting sources to their individual output-node rankings.
        kept=entries[:limit]+[e for e in entries[limit:] if e[1]==width]
        for p,f,v in kept:
            sf=None if f==width else f
            tf=None if g==width else g
            rows.append({'sample_id':sample,'source_node_id':node_id(sample,source,p,sf),
                'target_node_id':node_id(sample,target,q,tf), 'source_layer':source,'target_layer':target,
                'source_position':p,'target_position':q,'source_feature_id':sf,'target_feature_id':tf,
                'source_type':'error' if sf is None else 'feature',
                'target_type':'error' if tf is None else 'feature',
                'edge_ie_signed':v,'edge_ie_abs':abs(v),'reference_strategy':'zero feature and vector error',
                'attribution_method':'official attribution.jvp; left=official mean IG gradient; right=reference-clean',
                'path_semantics':'adjacent real BERT path'})
    return rows,{'sparse_nonzero_before_selection':len(values),'readable_candidate_edges':len(rows),
        'selection':'top incoming abs edge per target plus every nonzero source error position',
        'limit_per_target':limit,'source_dictionary_size':width}


def make_nodes(sample, layers, edges, targets, states):
    identities=set()
    for e in edges:
        identities.add((e['source_layer'],e['source_position'],e['source_feature_id']))
        identities.add((e['target_layer'],e['target_position'],e['target_feature_id']))
    for l, coords in targets.items():
        identities.update((l,p,f) for p,f in coords)
    rows=[]
    for l,p,f in sorted(identities,key=lambda x:(x[0],x[1],-1 if x[2] is None else x[2])):
        s=states[l]
        feat,err=s['features'],s['error']
        grad,effect=s['grads'],s['effects']
        rows.append({'node_id':node_id(sample,l,p,f),'sample_id':sample,'layer':l,'token_position':p,
            'node_type':'error' if f is None else 'feature','feature_id':f,
            'activation':err[0,p].tolist() if f is None else float(feat[0,p,f]),
            'reference':[0.]*err.shape[-1] if f is None else 0.,
            'node_ie':float(effect.resc[0,p,0]) if f is None else float(effect.act[0,p,f]),
            'gradient':grad.res[0,p].tolist() if f is None else float(grad.act[0,p,f]),
            'node_attribution_method':'official patching_effect ig',
            'original_active_feature_coordinates':int((feat>0).sum()),
            'error_policy':'one vector node per position; gradient dot vector contraction'})
    return rows


def run(args):
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.sae_hooks import capture
    original=ROOT/'results/bert/bert_sst2'
    manifest=read(original/'manifest.json')
    cfg=manifest['config'].copy()
    cfg.update(device=args.device,sae_layers=[9,10,11])
    cfg['revision']=manifest['model']['resolved_revision']
    official=Path(cfg['sfc_root'])
    files=[Path(__file__),ROOT/'sfc_alti/bert_circuit_edges.py',ROOT/'sfc_alti/circuit_graph.py',
        ROOT/'sfc_alti/circuit_validation.py']
    reuse=[ROOT/'sfc_alti'/n for n in ['model_loader.py','sae_hooks.py','feature_ablation.py',
        'train_sae.py','sfc_attribution.py','causal_feature_selection.py']]
    upstream=[official/n for n in ['attribution.py','activation_utils.py','circuit.py','loading_utils.py',
        'ablation.py','circuit_plotting.py']]
    quality=read(original/'sae_quality.json')
    selected=read(original/'causal_selection.json')['feature_sets']['selected']['11']
    partitions=read(original/'data_partitions.json')
    # Fixed order, no outcome selection; bound lengths before expensive tracing.
    pool=[r for r in partitions['discovery'] if len(r['text'].split())<=10]
    rows=pool[:args.samples]
    assert len(rows)==args.samples and 1<=args.samples<=2
    saemeta={}
    for l in [9,10,11]:
        q=next(x for x in quality if x['layer']==l)
        checkpoint=_bert_paths().result_path(ROOT/q['best_checkpoint'])
        completion=read(checkpoint.parent/'complete.json') if (checkpoint.parent/'complete.json').exists() else read(checkpoint.parent/'metadata.json')
        assert completion['layer']==l and completion['best_checkpoint']==q['best_checkpoint']
        assert completion['checkpoint_sha256']==digest(checkpoint)
        saemeta[l]=completion
    code_identity={str(p):digest(p) for p in files+reuse+upstream}
    config={'model':manifest['model'],'sae':saemeta,'rows':rows,'layers':[9,10,11],
        'hook':'bert.encoder.layer[l].attention.output.LayerNorm (post attention, pre FFN)',
        'ig_steps':args.ig_steps,'targets_per_layer':args.targets,'incoming_edge_limit':args.incoming,
        'reference_strategy':'zero features and zero error vector', 'seed':cfg['seed'],
        'metric':'original predicted class logit minus other class logit',
        'ie_sign':'patch minus clean; opposite to positive-support margin drop',
        'fd_epsilons':[.003,.01],'fd_atol':1e-3,'fd_rtol':.03,
        'thresholds':[[0.,0.],[.001,.001],[.01,.01]],
        'sources':'full dictionary active coordinates at every valid token position',
        'validated_layer11_feature_ids':selected,'code_sha256':code_identity,
        'original_manifest_sha256':digest(original/'manifest.json'),
        'source_commits':manifest['source_commits'],'scope':'bounded candidate circuit; no edge-level faithfulness claim'}
    from sfc_alti.io_utils import canonical_hash
    key=canonical_hash(config)
    out=Path(args.output)
    if not out.is_absolute():out=ROOT/out
    out=out.resolve()
    if not out.is_relative_to(original/'hierarchical_circuit'):
        raise ValueError('Output must be a fresh child of results/bert/bert_sst2/hierarchical_circuit')
    if (out/'config.json').exists():
        assert read(out/'config.json')['identity']==key,'Incompatible cache; choose a fresh directory'
    else:
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/'config.json',config|{'identity':key})
    if (out/'status.json').exists() and read(out/'status.json').get('status')=='complete':
        artifacts=read(out/'artifacts_sha256.json')
        assert all((out/p).exists() and digest(out/p)==h for p,h in artifacts.items())
        log(f'Already complete; matching configuration and artifacts: {out}')
        return
    write_json(out/'status.json',{'status':'running','stage':'loading','identity':key})
    model,tokenizer,metadata=load_model(cfg)
    assert metadata['weights_sha256']==manifest['model']['weights_sha256']
    assert metadata['model_fingerprint']==manifest['model']['model_fingerprint']
    saes={l:load_sae(m,metadata,args.device) for l,m in saemeta.items()}
    assert all(s.activation_dim==768 and s.dict_size==49152 for s in saes.values())
    adapter=BertEdges(model,tokenizer,saes,official)
    allstats=[]
    try:
        for index,row in enumerate(rows):
            directory=out/f'sample_{index}'
            if (directory/'complete.json').exists():
                done=read(directory/'complete.json')
                assert all(digest(directory/p)==h for p,h in done['sha256'].items())
                allstats.append(done['statistics']);continue
            directory.mkdir(exist_ok=True)
            batch=encode(tokenizer,row['text'],cfg,args.device)
            assert batch['input_ids'].shape[1]>=3
            with torch.no_grad():target=model(**batch).logits.argmax(-1)
            write_json(directory/'sample.json',row|{'input_ids':batch['input_ids'].tolist(),
                'tokens':tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist()),
                'target_class':int(target),'model_fingerprint':metadata['model_fingerprint']})
            states={};coords={}
            def get_nodes(l):
                if l in states:return
                cache=directory/f'node_state_{l}.pt'
                if cache.exists():
                    state=torch.load(cache,map_location=args.device,weights_only=True)
                    state['effects']=adapter.SparseAct(**state['effects'])
                    state['grads']=adapter.SparseAct(**state['grads'])
                    state['deltas']=adapter.SparseAct(**state['deltas'])
                else:
                    log(f'{row["sample_id"]}: official node IG layer {l}')
                    effect=adapter.nodes(batch,l,target,args.ig_steps)
                    sub=adapter.submods[l]
                    _,h=capture(model,batch,l)
                    with torch.no_grad():z=saes[l].encode(h);err=h-saes[l].decode(z)
                    state={'effects':effect.effects[sub],'grads':effect.grads[sub],
                        'deltas':effect.deltas[sub],'features':z,'error':err}
                    packed={k:{a:getattr(v,a).detach().cpu() for a in ['act','res','resc'] if getattr(v,a) is not None}
                        if k in ['effects','grads','deltas'] else v.cpu() for k,v in state.items()}
                    torch.save(packed,cache)
                assert all(torch.isfinite(v).all() for v in [state['features'],state['error'],state['grads'].act,state['grads'].res])
                states[l]=state
            gate=reconstruction_gate(model,batch,saes,[10,11])
            write_json(directory/'M1_reconstruction.json',gate)
            get_nodes(11);get_nodes(10)
            coords[11]=coordinates(states[11]['effects'],selected,args.targets,states[11]['features'])
            write_json(directory/'target_coordinates.json',{'11':coords[11]})
            def calculate(s,t,c,tag,stop=()):
                path=directory/f'{tag}_full_sparse.pt'
                if path.exists():sparse=torch.load(path,map_location=args.device,weights_only=True)
                else:
                    log(f'{row["sample_id"]}: official jvp {tag}, {len(c)} targets')
                    sparse=adapter.edges(batch,s,t,c,states[t]['grads'],states[s]['deltas'],stop)
                    torch.save(sparse.cpu(),path)
                es,counts=unpack_edges(row['sample_id'],sparse,s,t,saes[s].dict_size,args.incoming)
                write_json(directory/f'{tag}_candidate_edges.json',es)
                write_json(directory/f'{tag}_selection.json',counts)
                return es
            edges=calculate(10,11,coords[11],'M1_10_11')
            validation=validate_edges(adapter,batch,10,11,edges,states[11]['grads'])
            write_json(directory/'M1_validation.json',validation)
            if not validation['passed']:raise RuntimeError('M1 numerical gate failed; M2 prohibited')
            if args.stage=='m1':
                log('M1 passed. Stopping as requested by --stage m1.');continue
            # The three-layer stage is strictly downstream of the M1 gate.
            write_json(directory/'M2_reconstruction.json',reconstruction_gate(model,batch,saes,[9,10,11]))
            get_nodes(9)
            # Include strongest measured Layer 10 mediators, unrestricted by Top32.
            incoming=sorted(edges,key=lambda e:-e['edge_ie_abs'])
            mediators=[]
            for e in incoming:
                c=(e['source_position'],e['source_feature_id'])
                if e['source_type']=='feature' and c not in mediators:mediators.append(c)
                if len(mediators)>=args.targets+1:break
            coords[10]=list(dict.fromkeys(mediators+coordinates(states[10]['effects'],[],args.targets,states[10]['features'])))
            e9=calculate(9,10,coords[10],'M2_9_10')
            v9=validate_edges(adapter,batch,9,10,e9,states[10]['grads'])
            write_json(directory/'M2_validation.json',v9)
            if not v9['passed']:raise RuntimeError('M2 numerical gate failed; graph export prohibited')
            # Every path from this attention-LN hook crosses the next attention-LN
            # hook in sequential BERT. Stop-gradient there must eliminate 9->11.
            total=calculate(9,11,coords[11],'diagnostic_9_11_total')
            direct=calculate(9,11,coords[11],'diagnostic_9_11_stop10',stop=(10,))
            direct_max=max((e['edge_ie_abs'] for e in direct),default=0.)
            assert direct_max<1e-8,'Unexpected bypass of the full intermediate BERT hook'
            probe=total[0]
            a=adapter.intervene(batch,9,probe['source_position'],probe['source_feature_id'],0.,11,stop=(10,))
            b=adapter.intervene(batch,9,probe['source_position'],probe['source_feature_id'],1.,11,stop=(10,))
            assert torch.equal(a['features'],b['features'])
            write_json(directory/'skip_path_semantics.json',{'passed':True,'total_edges':len(total),
                'isolated_direct_edges':len(direct),'max_isolated_direct_ie':direct_max,
                'clamped_layer10_intervention_noop':True,
                'total_path_semantics':'all paths through layer10; diagnostic only, excluded from adjacency',
                'direct_path_semantics':'official stop_grad at the entire layer10 hook; no bypass in sequential BERT'})
            edges+=e9
            nodes=make_nodes(row['sample_id'],[9,10,11],edges,coords,states)
            assert all(e['source_layer']<e['target_layer'] for e in edges)
            # Match official final-hook -> metric edges. Their weights are the
            # final-hook node IG effects, not finite edge-blocking measurements.
            from sfc_alti.sae_hooks import margin
            with torch.no_grad(): clean_margin=float(margin(model(**batch).logits,target))
            sink=node_id(row['sample_id'],None,None,None,'output')
            for n in list(nodes):
                if n['layer']!=11:continue
                edges.append({'sample_id':row['sample_id'],'source_node_id':n['node_id'],
                    'target_node_id':sink,'source_layer':11,'target_layer':None,
                    'source_position':n['token_position'],'target_position':None,
                    'source_feature_id':n['feature_id'],'target_feature_id':None,
                    'source_type':n['node_type'],'target_type':'output',
                    'edge_ie_signed':n['node_ie'],'edge_ie_abs':abs(n['node_ie']),
                    'reference_strategy':'zero features and zero error vector',
                    'attribution_method':'official final-hook node IG effect to metric',
                    'path_semantics':'final modeled hook to fixed output metric'})
            nodes.append({'node_id':sink,'sample_id':row['sample_id'],'layer':None,'token_position':None,
                'node_type':'output','feature_id':None,'activation':clean_margin,'reference':None,
                'node_ie':None,'gradient':1.,'node_attribution_method':'fixed metric sink; no output baseline attribution'})
            ids={n['node_id'] for n in nodes}
            assert all(e[k] in ids for e in edges for k in ['source_node_id','target_node_id'])
            write_json(directory/'nodes.json',nodes);write_json(directory/'edges.json',edges)
            write_json(directory/'target_coordinates.json',{str(l):c for l,c in coords.items()})
            assert read(directory/'nodes.json')==nodes and read(directory/'edges.json')==edges
            stats=graph_stats(nodes,edges)
            stats['thresholds']=save_views(directory,nodes,edges,config['thresholds'])
            # A repeated official computation checks edge reproducibility too.
            repeat=adapter.edges(batch,10,11,coords[11],states[11]['grads'],states[10]['deltas'])
            saved=torch.load(directory/'M1_10_11_full_sparse.pt',map_location=args.device,weights_only=True).coalesce()
            assert torch.equal(repeat.indices(),saved.indices()) and torch.equal(repeat.values(),saved.values())
            write_json(directory/'M2_structure.json',{'passed':True,'repeat_edge_exact':True,
                'endpoint_integrity':True,'roundtrip_json':True,'cross_position_tested':True,
                'edge_types_actually_tested':sorted({r['edge']['source_type']+'->'+r['edge']['target_type']
                    for v in [validation,v9] for r in v['checks']}),
                'output_node':'explicit fixed margin sink; final-hook edges use official node IG effects',
                'edge_level_faithfulness':'not evaluated','unexplained_paths':'omitted candidates and layers 0-8 are not explained'})
            protected={str(p):digest(p) for p in reuse+upstream}
            assert all(protected[str(p)]==code_identity[str(p)] for p in reuse+upstream)
            for m in saemeta.values():assert digest(_bert_paths().result_path(ROOT/m['best_checkpoint']))==m['checkpoint_sha256']
            write_json(directory/'protected_integrity.json',{'passed':True,'source_hashes':protected,'sae_hashes_unchanged':True})
            hashes={str(p.relative_to(directory)):digest(p) for p in directory.iterdir() if p.is_file() and p.name!='complete.json'}
            write_json(directory/'complete.json',{'passed':True,'identity':key,'statistics':stats,'sha256':hashes})
            allstats.append(stats)
            log(f'VALIDATED THREE-LAYER CIRCUIT: {directory}, {stats["nodes"]} nodes, {stats["edges"]} edges')
        if args.stage=='m1':
            write_json(out/'status.json',{'status':'m1_passed','identity':key,'stage':'M1'});return
        write_json(out/'statistics.json',allstats)
        hashes={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name not in ['status.json','artifacts_sha256.json']}
        write_json(out/'artifacts_sha256.json',hashes)
        write_json(out/'status.json',{'status':'complete','stage':'M4','identity':key,'samples':len(allstats),
            'three_layer_circuit_validated_saved':True,'scope_stop':True,'edge_faithfulness_evaluated':False})
    except Exception as exc:
        write_json(out/'status.json',{'status':'failed_gate','identity':key,'error':repr(exc),'expanded_after_failure':False})
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--stage',choices=['m1','all'],default='all')
    p.add_argument('--device',default='cuda')
    p.add_argument('--samples',type=int,choices=[1,2],default=1)
    p.add_argument('--ig-steps',type=int,default=10)
    p.add_argument('--targets',type=int,default=2)
    p.add_argument('--incoming',type=int,default=8)
    args=p.parse_args()
    if not (2<=args.ig_steps<=20 and 1<=args.targets<=4 and 4<=args.incoming<=32):
        p.error('Bounded smoke scope: IG 2..20, targets 1..4, incoming 4..32')
    run(args)
