#!/usr/bin/env python3
"""Bounded original SST2 Module-Aware SFC: M0 -> M1 -> M2 -> M3 -> M4 -> M5."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sfc_alti.circuit_graph import write_json,digest


def log(x):print(x,flush=True)
def read(p):return json.loads(Path(p).read_text())


def run(args):
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    import torch
    torch.set_num_threads(args.threads)
    from sfc_alti.model_loader import load_model,encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.io_utils import canonical_hash
    from sfc_alti.bert_module_graph import forward_gate,ModuleGraph
    from sfc_alti.bert_module_attribution import make_nodes,direct_edges,total_feature_edges
    from sfc_alti.module_circuit_validation import (local_edge_checks,node_interventions,feature_total_checks,
        sparse_node_cut_validation,matched_edge_diagnostics)
    from sfc_alti.module_circuit_plotting import export_views,stats
    base=ROOT/'results/bert_sst2';manifest=read(base/'manifest.json')
    out=(ROOT/args.output).resolve()
    assert out.is_relative_to(base/'module_aware_circuit')
    cfg=manifest['config'].copy();cfg.update(device=args.device,sae_layers=[9,10,11],revision=manifest['model']['resolved_revision'])
    codes=[ROOT/'sfc_alti'/n for n in ['bert_module_graph.py','bert_module_attribution.py','module_circuit_validation.py',
        'module_circuit_plotting.py','circuit_graph.py','model_loader.py','sae_hooks.py','train_sae.py','feature_ablation.py','sfc_attribution.py']]+[Path(__file__)]
    official=Path(cfg['sfc_root']);sys.path.insert(0,str(official))
    from activation_utils import SparseAct
    deps=[official/n for n in ['activation_utils.py','attribution.py','circuit.py','loading_utils.py']]
    import transformers.models.bert.modeling_bert as bert_source
    deps.append(Path(bert_source.__file__))
    identity={'config':cfg,'feature_candidates_per_position':args.features,'samples':1,
        'sample_selection':'first discovery row with 6..12 actual tokenizer tokens, in original order',
        'layers':[9,10,11],'node_method':'clean first-order SFC attrib',
        'edge_method':'local detached-parent VJP contracted with zero-clean; full softmax and LayerNorm derivatives',
        'reference':'zero output of each explicit node; SAE reconstruction error preserved unless explicitly edited',
        'code_sha256':{str(p):digest(p) for p in codes+deps},
        'source_data_sha256':{n:digest(base/n) for n in ['manifest.json','sae_quality.json','causal_selection.json','data_partitions.json']},
        'thresholds':[[0.,0.],[1e-4,1e-4],[1e-3,1e-3]],
        'finite_difference':{'epsilons':[.003,.001],'local_l2_tolerance':'0.002*sqrt(numel)+0.02*JVP_norm',
                             'total_feature_tolerance':'0.003+0.03*abs(prediction)'},
        'public_jvp_issues':['https://github.com/saprmarks/feature-circuits/issues/10#issuecomment-2563364404',
                             'https://github.com/saprmarks/feature-circuits/issues/16']}
    quality=read(base/'sae_quality.json');completions={}
    for l in [9,10,11]:
        checkpoint=ROOT/next(q['best_checkpoint'] for q in quality if q['layer']==l)
        m=read(checkpoint.parent/'complete.json')
        assert m['layer']==l and digest(checkpoint)==m['checkpoint_sha256']
        completions[l]=m
    identity['sae']=completions
    key=canonical_hash(identity)
    if out.exists():assert read(out/'config.json')['identity']==key,'Configuration changed: use fresh output'
    else:out.mkdir(parents=True);write_json(out/'config.json',identity|{'identity':key})
    def status(stage,state='running',**kw):
        write_json(out/'status.json',{'stage':stage,'status':state,'identity':key,'time_unix':time.time(),**kw})
    if (out/'complete.json').exists():
        complete=read(out/'complete.json')
        assert all(digest(out/p)==h for p,h in complete['artifacts'].items())
        log('Already complete and verified. Scope stop.');return
    status('M0')
    try:
        log('Loading original frozen BERT and 3 original SST2 SAEs on '+args.device)
        model,tokenizer,meta=load_model(cfg)
        assert meta['weights_sha256']==manifest['model']['weights_sha256']
        assert meta['model_fingerprint']==manifest['model']['model_fingerprint']
        saes={l:load_sae(m,meta,args.device) for l,m in completions.items()}
        assert all(s.dict_size==49152 and s.activation_dim==768 for s in saes.values())
        row=next(r for r in read(base/'data_partitions.json')['discovery'] if 6<=len(tokenizer.encode(r['text']))<=12)
        batch=encode(tokenizer,row['text'],cfg,args.device)
        write_json(out/'sample.json',row|{'input_ids':batch['input_ids'].tolist(),
            'tokens':tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist()),'model':meta})
        selected=read(base/'causal_selection.json')['feature_sets']['selected']['11']
        summaries=[]
        for first,phase in [(10,'two_layer'),(9,'three_layer')]:
            directory=out/phase;directory.mkdir(exist_ok=True)
            if (directory/'complete.json').exists():
                done=read(directory/'complete.json')
                assert all(digest(directory/p)==h for p,h in done['artifacts'].items())
                summaries.append(done['summary']);log(phase+' cached gates verified')
                if args.through=='m2':break
                continue
            status('M1' if first==10 else 'M3',phase=phase)
            log(f'{phase}: full forward/gradient equivalence and existing no-op tests')
            graph,values,grads,gate=forward_gate(model,saes,batch,first)
            write_json(directory/'forward_equivalence.json',gate)
            if not gate['passed']:raise RuntimeError(phase+' forward equivalence failed')
            # Reuse existing single-layer feature attribution as an independent
            # full-model derivative baseline; official SparseAct does contraction.
            from sfc_alti.sfc_attribution import feature_attribution
            reference_checks=[]
            for l in range(first,12):
                ref=feature_attribution(model,batch,saes[l],l)
                g=grads[f'L{l}.features'];z=values[f'L{l}.features']
                err=values[f'L{l}.error'];ge=grads[f'L{l}.error']
                contracted=SparseAct(act=-z.detach(),res=-err.detach())@SparseAct(act=g,res=ge)
                same=torch.allclose(g,ref['gradient'],atol=3e-6,rtol=3e-4)
                reference_checks.append({'layer':l,'passed':same,
                    'max_gradient_error':float((g-ref['gradient']).abs().max()),
                    'official_sparseact_feature_ie_sum':float(contracted.act.sum()),
                    'official_sparseact_error_ie_sum':float(contracted.resc.sum())})
            write_json(directory/'existing_attribution_comparison.json',reference_checks)
            if not all(c['passed'] for c in reference_checks):raise RuntimeError('Existing node derivative comparison failed')
            status('M2' if first==10 else 'M3',phase=phase)
            nodes,by_site=make_nodes(graph,values,grads,row['sample_id'],selected,args.features)
            write_json(directory/'nodes.json',nodes)
            torch.save({n:v.detach().cpu() for n,v in values.items()},directory/'activations.pt')
            torch.save({n:g.cpu() for n,g in grads.items()},directory/'gradients.pt')
            edges,raw,zeros=direct_edges(graph,values,grads,by_site,log,directory/'edge_cache',key)
            write_json(directory/'candidate_edges.json',edges)
            torch.save(raw,directory/'edge_derivatives.pt')
            write_json(directory/'zero_derivative_counts.json',{'counts':zeros,
                'meaning':'candidate source/target slices with exact zero weighted local VJP; includes positional independence and zero metric gradients'})
            order={o.name:i for i,o in enumerate(graph.operations)}
            assert all(order[e['source_site']]<order[e['target_site']] and e['source_site'] in graph.by_name[e['target_site']].parents for e in edges)
            log(phase+': validating actual local JVP/VJP/finite differences for all dependency types')
            numerical=local_edge_checks(graph,values,grads,nodes,edges)
            write_json(directory/'local_numerical_validation.json',numerical)
            if not numerical['passed']:raise RuntimeError(phase+' local numerical gate failed')
            totals=[];total_checks=[]
            for s,t in ([(10,11)] if first==10 else [(9,10),(10,11),(9,11)]):
                part=total_feature_edges(graph,values,grads,by_site,s,t)
                totals+=part
                check=feature_total_checks(graph,values,grads,nodes,part)
                total_checks.append({'source_layer':s,'target_layer':t,**check})
            write_json(directory/'total_effect_diagnostics.json',totals)
            write_json(directory/'total_feature_numerical_validation.json',total_checks)
            if not all(c['passed'] for c in total_checks):raise RuntimeError(phase+' total feature numerical gate failed')
            log(phase+': feature and native-module full-model interventions')
            interventions=node_interventions(graph,values,grads,nodes,batch)
            write_json(directory/'node_interventions.json',interventions)
            if not interventions['passed']:raise RuntimeError(phase+' node intervention local-derivative gate failed')
            if first==9:
                stop=graph.run({'L10.output':lambda x:values['L10.output'].detach().clone()},grad=True)
                # No bypass around whole intermediate BERT layer output.
                g=torch.autograd.grad(stop['L11.features'].sum(),stop['L9.features'],allow_unused=True) if stop['L11.features'].requires_grad else (None,)
                direct_max=0. if g[0] is None else float(g[0].abs().max())
                assert direct_max==0.
                write_json(directory/'skip_path_isolation.json',{'passed':True,'blocked_site':'L10.output',
                    'max_direct_derivative':direct_max,'total_9_to_11_excluded_from_adjacency':True})
                status('M4',phase=phase)
                small=sparse_node_cut_validation(graph,values,grads,nodes,[x[0] for x in identity['thresholds']])
                write_json(directory/'small_subgraph_validation.json',small)
                write_json(directory/'matched_high_low_edges.json',matched_edge_diagnostics(graph,values,grads,nodes,edges))
                view_stats,path=export_views(directory/'figures',nodes,edges,graph,identity['thresholds'])
                assert path['edges'],'No real path with required native-module coverage was found'
            else:view_stats=[]
            # Repeat the complete forward/adjoint with identical settings.
            again=graph.run();again_g=graph.gradients(again)
            assert all(torch.equal(v,again[n]) for n,v in values.items())
            assert all(torch.equal(g,again_g[n]) for n,g in grads.items())
            assert read(directory/'nodes.json')==nodes and read(directory/'candidate_edges.json')==edges
            write_json(directory/'structure_validation.json',{'passed':True,'direct_parent_edges_only':True,
                'forward_and_gradients_repeat_exact':True,'json_roundtrip':True,'native_types_have_measured_edges':sorted(set(e['source_type'] for e in edges)),
                'no_contribution_propagation':True,'edge_level_faithfulness':False})
            summary=stats(nodes,edges)|{'phase':phase,'forward_gate':True,'local_gate':True,'total_feature_gate':True,
                'node_intervention_gate':True,'thresholds':view_stats}
            write_json(directory/'statistics.json',summary);summaries.append(summary)
            hashes={str(p.relative_to(directory)):digest(p) for p in directory.rglob('*') if p.is_file() and p.name!='complete.json'}
            write_json(directory/'complete.json',{'identity':key,'summary':summary,'artifacts':hashes})
            log(f'{phase} PASSED: {len(nodes)} nodes, {len(edges)} direct candidate edges')
            if args.through=='m2':status('M2','passed_two_layer');return
        status('M5')
        protected={str(p):digest(p) for p in codes+deps}
        assert protected==identity['code_sha256']
        for m in completions.values():assert digest(ROOT/m['best_checkpoint'])==m['checkpoint_sha256']
        write_json(out/'protected_integrity.json',{'passed':True,'source_sha256':protected,'original_sae_hashes_unchanged':True})
        write_json(out/'statistics.json',summaries)
        hashes={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name not in ['status.json','complete.json']}
        write_json(out/'complete.json',{'identity':key,'artifacts':hashes,'scope_stop':True})
        status('M5','complete',three_layer_module_circuit_validated=True,samples=1)
        log('COMPLETE: validated three-layer module-aware circuit saved; stop at requested scope.')
    except Exception as exc:
        status('failed','failed_gate',error=repr(exc))
        write_json(out/f'failure_{time.time_ns()}.json',{'error':repr(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--features',type=int,choices=range(1,7),default=3)
    p.add_argument('--through',choices=['m2','all'],default='all')
    run(p.parse_args())
