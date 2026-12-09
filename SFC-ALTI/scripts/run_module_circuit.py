#!/usr/bin/env python3
"""Module-Aware SFC on the original SST-2 BERT: M0 -> M1 -> M2 -> M3 -> M4 -> M5.

Layer 10->11 (two_layer) and Layer 9->10->11 (three_layer) explicit operator
graphs with SAE Feature/Error, attention (Q/K/V/scores/softmax/heads/projection),
MLP, both residual adds (main and skip branch) and both LayerNorms.

Run from the workspace root (the folder holding SFC-ALTI/ and feature-circuits/):

    python SFC-ALTI/scripts/run_module_circuit.py --run-id mean_ref_v1

All paths are resolved once from --workspace-root (default '.').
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
import os
from pathlib import Path
import platform
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')   # deterministic cuBLAS (seed_all)
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

PHASES=[(10,'two_layer'),(9,'three_layer')]


def read(p):return _bert_paths().loads_result_json(Path(p).read_text(encoding='utf-8'))


class Workspace:
    """One resolution of the workspace root; legacy absolute paths are mapped onto it."""
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.project=self.root/'SFC-ALTI'
        self.sfc_repo=self.root/'feature-circuits'
        self.alti_repo=self.root/'transformer-contributions'
        self.base=self.project/'results' / 'bert' / 'bert_sst2'
        # Original SST-2 inputs stay in base; all circuit runs share this namespace.
        self.circuit_base=self.project/'results'/'circuit'/'bert_sst2'
        self.resolved=[]
        if not (self.project/'sfc_alti').is_dir():
            raise SystemExit(f'SFC-ALTI/sfc_alti not found under workspace root {self.root}; pass --workspace-root')

    def rel(self,p):
        p=Path(p).resolve()
        try:return p.relative_to(self.root).as_posix()
        except ValueError:return str(p)

    def legacy(self,value,what):
        """Map a historical absolute path (e.g. /root/autodl-tmp/feature-circuits) onto this workspace."""
        p=Path(value)
        if p.exists():
            self.resolved.append({'what':what,'recorded':str(value),'resolved':self.rel(p),'rule':'exists as recorded'});return p
        parts=Path(str(value).replace('\\','/')).parts
        for i,part in enumerate(parts):
            if (self.root/part).exists():
                cand=self.root.joinpath(*parts[i:])
                if cand.exists():
                    self.resolved.append({'what':what,'recorded':str(value),'resolved':self.rel(cand),'rule':'suffix matched in workspace'})
                    return cand
        self.resolved.append({'what':what,'recorded':str(value),'resolved':None,'rule':'missing'})
        raise FileNotFoundError(f'{what}: recorded path {value} does not exist and has no workspace match')


def pick_rows(partitions,tokenizer,count,lo,hi):
    rows=[r for r in partitions['discovery'] if lo<=len(tokenizer.encode(r['text']))<=hi]
    if len(rows)<count:raise RuntimeError(f'only {len(rows)} discovery rows with {lo}..{hi} tokens')
    return rows[:count]


def pick_references(partitions,tokenizer,length,exclude,count,minimum):
    """Same token length, never test rows, never circuit samples; deterministic order."""
    chosen=[];roles=[]
    for role in ['discovery','causal_validation','validation','train']:
        for r in partitions.get(role,[]):
            if r['sample_id'] in exclude or len(tokenizer.encode(r['text']))!=length:continue
            chosen.append(r);roles.append(role)
            if len(chosen)==count:return chosen,roles
    if len(chosen)<minimum:raise RuntimeError(f'only {len(chosen)} same-length ({length}) reference rows; need {minimum}')
    return chosen,roles


def run(args):
    ws=Workspace(args.workspace_root)
    sys.path.insert(0,str(ws.project))
    import torch
    torch.set_num_threads(args.threads)
    from sfc_alti.circuit_graph import write_json,digest
    from sfc_alti.model_loader import load_model,encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.io_utils import canonical_hash
    from sfc_alti.bert_module_graph import forward_gate,reference_states,zero_states,disable_tf32
    from sfc_alti.bert_module_attribution import choose_features,make_nodes,direct_edges,total_feature_edges
    from sfc_alti import module_circuit_validation as V
    from sfc_alti.module_circuit_plotting import export_views,stats
    from sfc_alti.module_circuit_report import write_report
    disable_tf32()
    out=ws.circuit_base/'module_aware_circuit'/args.run_id
    log_lines=[]
    def log(x):
        line=time.strftime('%H:%M:%S ')+str(x);print(line,flush=True);log_lines.append(line)
        (out/'logs').mkdir(parents=True,exist_ok=True)
        with open(out/'logs'/'run.log','a',encoding='utf-8') as f:f.write(line+'\n')

    manifest=read(ws.base/'manifest.json')
    cfg=manifest['config'].copy()
    device=args.device
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg.update(device=device,sae_layers=[9,10,11],revision=manifest['model']['resolved_revision'])
    official=ws.legacy(cfg.get('sfc_root',ws.sfc_repo),'official feature-circuits repository')
    sys.path.insert(0,str(official))
    from activation_utils import SparseAct
    import transformers
    import transformers.models.bert.modeling_bert as bert_source
    code=[ws.project/'sfc_alti'/n for n in ['bert_module_graph.py','bert_module_attribution.py','module_circuit_validation.py',
        'module_circuit_plotting.py','module_circuit_report.py','edge_calibration.py','circuit_graph.py','model_loader.py',
        'sae_hooks.py','train_sae.py','feature_ablation.py','sfc_attribution.py']]+[Path(__file__).resolve()]
    deps=[official/n for n in ['activation_utils.py','attribution.py','circuit.py','loading_utils.py']]+[Path(bert_source.__file__)]
    quality=read(ws.base/'sae_quality.json');completions={}
    for l in [9,10,11]:
        checkpoint=_bert_paths().result_path(ws.project/next(q['best_checkpoint'] for q in quality if q['layer']==l))
        m=read(checkpoint.parent/'complete.json')
        assert m['layer']==l and digest(checkpoint)==m['checkpoint_sha256'],f'SAE layer {l} checkpoint hash mismatch'
        completions[l]=m
    identity={'run_id':args.run_id,'model':manifest['model']['checkpoint'] if 'checkpoint' in manifest['model'] else cfg.get('checkpoint'),
        'revision':cfg['revision'],'sae_layers':[9,10,11],'samples':args.samples,'tokens':[args.min_tokens,args.max_tokens],
        'reference':args.reference,'references_per_sample':args.references,'reference_min':args.reference_min,
        'features':{'per_layer':args.features_per_layer,'per_position':args.features_per_position,'upstream':args.upstream},
        'node_method':'first-order SFC attrib with reference direction; actual full patch for non-head nodes',
        'edge_method':'exact local patch of the source slice (co-parents clean) projected on clean downstream metric gradient',
        'thresholds':[[0.,0.],[1e-4,1e-4],[1e-3,1e-3],[1e-2,1e-2]],
        'code_sha256':{ws.rel(p):digest(p) for p in code},'dependency_sha256':{ws.rel(p):digest(p) for p in deps},
        'source_data_sha256':{n:digest(ws.base/n) for n in ['manifest.json','sae_quality.json','causal_selection.json','data_partitions.json']},
        'sae':{l:{k:m[k] for k in ['best_checkpoint','checkpoint_sha256','model_fingerprint']} for l,m in completions.items()},
        'device':device,'faithfulness':not args.skip_faithfulness}
    key=canonical_hash(identity)
    if (out/'config.json').exists():
        if read(out/'config.json')['identity']!=key:raise SystemExit('Configuration or code changed: use a fresh --run-id')
    else:
        out.mkdir(parents=True,exist_ok=True);write_json(out/'config.json',identity|{'identity':key})
    def status(stage,state='running',**kw):
        write_json(out/'status.json',{'stage':stage,'status':state,'identity':key,'time_unix':time.time(),**kw})
    if (out/'complete.json').exists():
        done=read(out/'complete.json')
        assert all(digest(out/p)==h for p,h in done['artifacts'].items())
        log('Already complete and verified. Scope stop.');return
    status('M0')
    try:
        log(f'workspace={ws.root} device={device} torch={torch.__version__} transformers={transformers.__version__}')
        model,tokenizer,meta=load_model(cfg)
        assert meta['weights_sha256']==manifest['model']['weights_sha256'],'model weights differ from manifest'
        assert meta['model_fingerprint']==manifest['model']['model_fingerprint'],'model fingerprint differs from manifest'
        saes={l:load_sae(m,meta,device) for l,m in completions.items()}
        assert all(s.dict_size==49152 and s.activation_dim==768 for s in saes.values())
        partitions=read(ws.base/'data_partitions.json')
        rows=pick_rows(partitions,tokenizer,args.samples,args.min_tokens,args.max_tokens)
        exclude={r['sample_id'] for r in rows}
        seeds=read(ws.base/'causal_selection.json')['feature_sets']['selected']['11']
        write_json(out/'source_manifest.json',{'workspace_relative_paths':True,'legacy_path_resolution':ws.resolved,
            'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,
            'bert_source':ws.rel(bert_source.__file__),'model':meta,'sae':{l:{k:m.get(k) for k in ['best_checkpoint','checkpoint_sha256','layer','hook']}
            for l,m in completions.items()},'samples':[{'sample_id':r['sample_id'],'text':r['text']} for r in rows],
            'seed_features_layer11':seeds})
        status('M1')
        summaries={}
        for si,row in enumerate(rows):
            tag=f's{si:02d}'
            batch=encode(tokenizer,row['text'],cfg,device)
            length=int(batch['input_ids'].shape[1])
            refs,roles=pick_references(partitions,tokenizer,length,exclude,args.references,args.reference_min)
            ref_batches=[encode(tokenizer,r['text'],cfg,device) for r in refs]
            for first,phase in PHASES:
                if args.through=='m2' and phase=='three_layer':continue
                vdir=out/'validation'/phase/tag
                if (vdir/'complete.json').exists():
                    done=read(vdir/'complete.json')
                    assert all(digest(out/p)==h for p,h in done['artifacts'].items())
                    summaries.setdefault(phase,[]).append(done['summary']);log(f'{phase}/{tag} cached, hashes verified');continue
                status('M2' if phase=='two_layer' else 'M3',phase=phase,sample=tag)
                log(f'{phase}/{tag} {row["sample_id"]} ({length} tokens): forward equivalence, SAE reconstruction, no-op')
                graph,values,grads,gate=forward_gate(model,saes,batch,first)
                write_json(vdir/'forward_equivalence.json',gate)
                if not gate['passed']:raise RuntimeError(f'{phase}/{tag} forward equivalence failed')
                from sfc_alti.sfc_attribution import feature_attribution
                checks=[]
                for l in graph.layers:
                    r=feature_attribution(model,batch,saes[l],l)
                    g=grads[f'L{l}.features'];z=values[f'L{l}.features']
                    contracted=SparseAct(act=-z.detach(),res=-values[f'L{l}.error'].detach())@SparseAct(act=g,res=grads[f'L{l}.error'])
                    checks.append({'layer':l,'passed':torch.allclose(g,r['gradient'],atol=3e-6,rtol=3e-4),
                        'max_gradient_error':float((g-r['gradient']).abs().max()),
                        'official_sparseact_zero_ref_feature_ie_sum':float(contracted.act.sum()),
                        'official_sparseact_zero_ref_error_ie_sum':float(contracted.resc.sum())})
                write_json(vdir/'existing_attribution_comparison.json',checks)
                if not all(c['passed'] for c in checks):raise RuntimeError('existing feature_attribution gradient comparison failed')
                if args.reference=='mean':
                    reference=reference_states(model,saes,ref_batches,first,graph.target)
                    label=f'mean explicit-graph state of {len(refs)} same-length ({length}-token) reference inputs, per site/position/head'
                else:
                    reference=zero_states(values);label='zero output of each explicit node (historical; diagnostic only)'
                write_json(vdir/'reference.json',{'strategy':args.reference,'label':label,
                    'reference_sample_ids':[r['sample_id'] for r in refs],'reference_roles':roles,'token_length':length})
                chosen=choose_features(graph,values,grads,reference,seeds,args.features_per_layer,args.features_per_position,args.upstream)
                nodes,by_site=make_nodes(graph,values,grads,reference,row['sample_id'],chosen,label)
                tdir=out/'tensors'/phase/tag;tdir.mkdir(parents=True,exist_ok=True)
                torch.save({n:v.detach().cpu() for n,v in values.items()},tdir/'activations.pt')
                torch.save({n:g.cpu() for n,g in grads.items()},tdir/'gradients.pt')
                torch.save({n:v.cpu() for n,v in reference.items()},tdir/'reference.pt')
                keep=args.edge_evidence=='all' or (args.edge_evidence=='first' and si==0)
                log(f'{phase}/{tag}: {len(nodes)} nodes; computing structural direct edges')
                edges,raw,counts=direct_edges(graph,values,grads,reference,by_site,label,log,out/'cache'/phase/tag,key,keep)
                if keep:torch.save(raw,tdir/'edge_derivatives.pt')
                order={o.name:i for i,o in enumerate(graph.operations)}
                assert all(order[e['source_site']]<order[e['target_site']] and e['source_site'] in graph.by_name[e['target_site']].parents for e in edges)
                if args.node_patch_effects:
                    log(f'{phase}/{tag}: actual full-model node replacement effects')
                    actual=V.node_patch_effects(graph,values,nodes,reference)
                    for n in nodes:n['actual_patch_effect']=actual.get(n['node_id'])
                write_json(out/'nodes'/phase/f'{tag}.json',nodes)
                write_json(out/'edges'/phase/f'{tag}.json',edges)
                write_json(vdir/'edge_counts.json',{'per_operator':counts,'meaning':'structural = all direct-parent slice pairs with a real '
                    'dependency; metric_insensitive_target = target has exactly zero clean metric gradient (e.g. last-layer non-CLS after attention)'})
                log(f'{phase}/{tag}: local JVP / finite difference / exact-local / path-integral checks')
                numerical=V.local_edge_checks(graph,values,grads,reference,nodes,edges)
                write_json(vdir/'local_numerical_validation.json',numerical)
                if not numerical['passed']:raise RuntimeError(f'{phase}/{tag} local numerical gate failed')
                diag=V.reference_diagnostics(graph,values,grads,reference,nodes,edges)
                write_json(vdir/'reference_diagnostics.json',diag)
                if not diag['residual_additive']:raise RuntimeError('residual branch edges are not additive: double counting')
                if args.reference=='mean' and not diag['layernorm_nondegenerate']:raise RuntimeError('LayerNorm input edges still degenerate')
                totals=[];total_checks=[]
                pairs=[(10,11)] if first==10 else [(9,10),(10,11),(9,11)]
                for s,t in pairs:
                    part=total_feature_edges(graph,values,grads,reference,by_site,s,t);totals+=part
                    total_checks.append({'source_layer':s,'target_layer':t,**V.feature_total_checks(graph,values,grads,reference,nodes,part)})
                write_json(out/'edges'/phase/f'{tag}_total_effects.json',totals)
                write_json(vdir/'total_feature_numerical_validation.json',total_checks)
                if not all(c['passed'] for c in total_checks):raise RuntimeError(f'{phase}/{tag} total feature gate failed')
                log(f'{phase}/{tag}: feature / module interventions')
                inter=V.node_interventions(graph,values,grads,reference,nodes,batch)
                write_json(vdir/'node_interventions.json',inter)
                if not inter['passed']:raise RuntimeError(f'{phase}/{tag} node intervention gate failed')
                log(f'{phase}/{tag}: destination-specific single-edge interventions')
                write_json(vdir/'edge_interventions.json',V.edge_interventions(graph,values,nodes,edges,reference))
                if first==9:
                    stop=graph.run({'L10.output':lambda x:values['L10.output'].detach().clone()},grad=True)
                    g=torch.autograd.grad(stop['L11.features'].sum(),stop['L9.features'],allow_unused=True) if stop['L11.features'].requires_grad else (None,)
                    direct_max=0. if g[0] is None else float(g[0].abs().max())
                    write_json(vdir/'skip_path_isolation.json',{'passed':direct_max==0.,'blocked_site':'L10.output',
                        'max_direct_derivative':direct_max,'total_9_to_11_excluded_from_adjacency':True})
                    if direct_max!=0.:raise RuntimeError('L9->L11 bypass around Layer 10 found')
                    status('M4',phase=phase,sample=tag)
                    write_json(vdir/'small_subgraph_validation.json',
                        V.sparse_node_cut_validation(graph,values,grads,reference,nodes,[x[0] for x in identity['thresholds']]))
                    if not args.skip_faithfulness:
                        log(f'{phase}/{tag}: edge-level keep/complement/random circuits')
                        write_json(vdir/'edge_circuit_faithfulness.json',V.edge_circuit_faithfulness(graph,values,nodes,edges,reference))
                view_stats,path=export_views(out/'figures'/phase/tag,nodes,edges,graph,identity['thresholds'],totals)
                write_json(out/'graphs'/phase/f'{tag}.json',{'sample_id':row['sample_id'],'first_layer':first,'last_layer':graph.last,
                    'operations':[{'site':o.name,'kind':o.kind,'parents':list(o.parents),'module':o.module_name,'layer':o.layer,
                        'layout':o.layout,'linear_in_each_parent':o.linear} for o in graph.operations],
                    'nodes_file':f'nodes/{phase}/{tag}.json','edges_file':f'edges/{phase}/{tag}.json',
                    'total_effects_file':f'edges/{phase}/{tag}_total_effects.json','tensors_dir':f'tensors/{phase}/{tag}',
                    'thresholds':view_stats,'measured_path':{'edge_ids':[e['edge_id'] for e in path['edges']],
                        'edge_threshold':path.get('edge_threshold')}})
                again=graph.run();again_g=graph.gradients(again)
                assert all(torch.equal(v,again[n]) for n,v in values.items()),'forward not repeatable'
                assert all(torch.equal(g,again_g[n]) for n,g in grads.items()),'gradients not repeatable'
                assert read(out/'nodes'/phase/f'{tag}.json')==json.loads(json.dumps(nodes))
                summary=stats(nodes,edges)|{'phase':phase,'sample':tag,'sample_id':row['sample_id'],'tokens':length,
                    'gates':{'forward':True,'existing_gradient':True,'local_numerical':True,'reference_diagnostics':True,
                             'total_feature':True,'node_interventions':True},
                    'layernorm_input_edge_max_abs':diag['configured_reference_max_abs_exact'],
                    'zero_reference_layernorm_input_edge_max_abs':diag['zero_reference_max_abs_first_order'],
                    'residual_branch_cancellation_median':diag['residual_branch_cancellation_median'],
                    'thresholds':[{k:v for k,v in s.items() if k in ('node_threshold','edge_threshold','nodes','edges','cross_position_edges')}
                                  |{'upper_features_reachable':len(s['upper_features_reachable_from_first_layer_features'])} for s in view_stats],
                    'measured_path_threshold':path.get('edge_threshold')}
                write_json(vdir/'statistics.json',summary);summaries.setdefault(phase,[]).append(summary)
                files=[p for d in ['nodes','edges','graphs','tensors','figures'] for p in (out/d/phase).rglob('*')
                       if p.is_file() and (p.name.startswith(tag) or tag in p.parts)]+[p for p in vdir.rglob('*') if p.is_file() and p.name!='complete.json']
                write_json(vdir/'complete.json',{'identity':key,'summary':summary,'artifacts':{p.relative_to(out).as_posix():digest(p) for p in files}})
                log(f'{phase}/{tag} PASSED: {len(nodes)} nodes, {len(edges)} structural direct edges')
        status('M5')
        assert {ws.rel(p):digest(p) for p in code}==identity['code_sha256'],'code changed during run'
        for m in completions.values():assert digest(_bert_paths().result_path(ws.project/m['best_checkpoint']))==m['checkpoint_sha256']
        write_json(out/'protected_integrity.json',{'passed':True,'original_sae_hashes_unchanged':True,'code_unchanged_during_run':True})
        write_json(out/'statistics.json',summaries)
        write_report(out,ws.rel(out))
        hashes={p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()
                and p.name not in ['status.json','complete.json'] and 'cache' not in p.relative_to(out).parts and p.parent.name!='logs'}
        write_json(out/'complete.json',{'identity':key,'artifacts':hashes,'scope_stop':True})
        status('M5','complete',samples=len(rows))
        log('COMPLETE: module-aware L10->11 and L9->10->11 circuits saved; stopping at the requested scope.')
    except Exception as exc:
        status('failed','failed_gate',error=repr(exc))
        write_json(out/'logs'/f'failure_{time.time_ns()}.json',{'error':repr(exc),'traceback':traceback.format_exc()})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workspace-root',default='.',help='folder containing SFC-ALTI/ and feature-circuits/')
    p.add_argument('--run-id',required=True,help='independent output folder under SFC-ALTI/results/circuit/bert_sst2/module_aware_circuit/')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--samples',type=int,default=4)
    p.add_argument('--min-tokens',type=int,default=6)
    p.add_argument('--max-tokens',type=int,default=12)
    p.add_argument('--reference',choices=['mean','zero'],default='mean',help='zero only reproduces the historical degenerate setting')
    p.add_argument('--references',type=int,default=16)
    p.add_argument('--reference-min',type=int,default=8)
    p.add_argument('--features-per-layer',type=int,default=24)
    p.add_argument('--features-per-position',type=int,default=1)
    p.add_argument('--upstream',type=int,default=12)
    p.add_argument('--edge-evidence',choices=['first','all','none'],default='first')
    p.add_argument('--node-patch-effects',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--skip-faithfulness',action='store_true')
    p.add_argument('--through',choices=['m2','all'],default='all')
    run(p.parse_args())


if __name__=='__main__':
    main()
