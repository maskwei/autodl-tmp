#!/usr/bin/env python3
"""Concept-specific sparse circuits + corrected edge faithfulness (M0 -> M6).

Builds on the existing Module-Aware run (default ``mean_ref_v1``) and code:
  dev  : the 4 cached development samples of the source run. Reuses their
         nodes / edges / reference states, re-draws the legacy faithfulness
         circuits to diagnose them, then runs the concept pipeline on a graph
         that additionally forces the original Layer-11 Top-K at CLS.
         Writes frozen_config.json.
  eval : independent samples (default split 'validation', disjoint from the dev
         samples, the causal-selection samples and every reference), evaluated
         with frozen_config.json of a finished dev run; no parameter overrides.

Run from the workspace root:
    python SFC-ALTI/scripts/run_concept_circuit.py --mode dev  --run-id concept_dev_v1
    python SFC-ALTI/scripts/run_concept_circuit.py --mode eval --run-id concept_eval_v1 --frozen-from concept_dev_v1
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
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_module_circuit import Workspace,pick_references,read   # noqa: E402  (existing helpers, reused)

FROZEN_KEYS=['source_run','references','reference_min','features_per_layer','features_per_position','upstream',
             'concepts','paths_per_layer','path_interventions','fractions','random_repeats','target_layer','target_position',
             'eval_role','eval_min_tokens','eval_max_tokens','circuit_fraction','faithfulness_target','norm_rel','norm_abs']


def run(args):
    ws=Workspace(args.workspace_root)
    sys.path.insert(0,str(ws.project))
    import torch
    torch.set_num_threads(args.threads)
    from sfc_alti.circuit_graph import write_json,digest
    from sfc_alti.model_loader import load_model,encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.io_utils import canonical_hash
    from sfc_alti.bert_module_graph import forward_gate,reference_states,disable_tf32
    from sfc_alti.bert_module_attribution import choose_features,make_nodes,direct_edges
    from sfc_alti import module_circuit_validation as V
    from sfc_alti import concept_circuit as C
    from sfc_alti import concept_circuit_report as R
    disable_tf32()
    out=ws.circuit_base/'concept_specific_circuit'/args.run_id
    def log(x):
        line=time.strftime('%H:%M:%S ')+str(x);print(line,flush=True)
        (out/'logs').mkdir(parents=True,exist_ok=True)
        with open(out/'logs'/'run.log','a',encoding='utf-8') as f:f.write(line+'\n')

    # ------------------------------------------------------------- configuration
    if args.mode=='eval':
        frozen_path=ws.circuit_base/'concept_specific_circuit'/args.frozen_from/'frozen_config.json'
        if not frozen_path.exists():raise SystemExit(f'{ws.rel(frozen_path)} missing: finish the dev run first')
        params=read(frozen_path)['parameters']
        missing=[k for k in FROZEN_KEYS if k not in params]
        if missing:raise SystemExit(f'frozen config of {args.frozen_from} predates this code (missing {missing}); rerun --mode dev with a new run id')
        if params.get('circuit_fraction') in (None,1.0):raise SystemExit('frozen circuit_fraction must be a budget < 1; rerun dev with the fixed rule')
        params['samples']=args.samples
    else:
        params={k:getattr(args,k) for k in FROZEN_KEYS if hasattr(args,k)}
        params['fractions']=[float(x) for x in args.fractions.split(',')]
    src=ws.circuit_base/'module_aware_circuit'/params['source_run']
    if not (src/'config.json').exists():
        raise SystemExit(f'source Module-Aware run {ws.rel(src)} not found; do not fabricate it - run run_module_circuit.py first')
    src_cfg=read(src/'config.json');src_manifest=read(src/'source_manifest.json')
    manifest=read(ws.base/'manifest.json');cfg=manifest['config'].copy()
    device=args.device
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg.update(device=device,sae_layers=[9,10,11],revision=manifest['model']['resolved_revision'])
    quality=read(ws.base/'sae_quality.json');completions={}
    for l in [9,10,11]:
        ck=_bert_paths().result_path(ws.project/next(q['best_checkpoint'] for q in quality if q['layer']==l))
        m=read(ck.parent/'complete.json')
        assert digest(ck)==m['checkpoint_sha256']==src_cfg['sae'][str(l)]['checkpoint_sha256'],f'SAE layer {l} differs from source run'
        completions[l]=m
    sel_path=ws.base/'causal_selection.json'
    alignment={'causal_selection_sha256':digest(sel_path),
        'same_file_as_source_run':digest(sel_path)==src_cfg['source_data_sha256']['causal_selection.json'],
        'sae_checkpoints_identical_to_source_run':True,'model_weights_sha256':manifest['model']['weights_sha256'],
        'selection_split':'causal_validation','selection_reference':manifest['config'].get('ablation_reference'),
        'circuit_reference':'position-matched mean explicit-graph state of same-length reference inputs (source run)',
        'reference_compatibility':'different: Top-K was ranked with single-node SAE ablation (reference above); the circuit '
            'uses position-matched mean states. Target identity (model, SAE checkpoint, layer, feature id) is identical.'}
    if not alignment['same_file_as_source_run']:raise SystemExit('causal_selection.json changed since the source run')
    selection=read(sel_path)
    targets=C.load_causal_targets(selection,params['target_layer'],params['target_position'])
    code=[ws.project/'sfc_alti'/n for n in ['concept_circuit.py','concept_circuit_report.py','module_circuit_validation.py',
        'bert_module_attribution.py','bert_module_graph.py','edge_calibration.py']]+[Path(__file__).resolve()]
    identity={'run_id':args.run_id,'mode':args.mode,'parameters':params,'device':device,
        'code_sha256':{ws.rel(p):digest(p) for p in code},'source_run_identity':src_cfg['identity'],
        'causal_selection_sha256':alignment['causal_selection_sha256']}
    key=canonical_hash(identity)
    if (out/'config.json').exists():
        if read(out/'config.json')['identity']!=key:raise SystemExit('configuration or code changed: use a fresh --run-id')
    else:
        out.mkdir(parents=True,exist_ok=True);write_json(out/'config.json',identity|{'identity':key})
    status=lambda stage,state='running',**kw:write_json(out/'status.json',{'stage':stage,'status':state,'time_unix':time.time(),**kw})
    try:
        status('M0')
        model,tokenizer,meta=load_model(cfg)
        assert meta['weights_sha256']==manifest['model']['weights_sha256']
        saes={l:load_sae(m,meta,device) for l,m in completions.items()}
        partitions=read(ws.base/'data_partitions.json')
        dev_ids=[s['sample_id'] for s in src_manifest['samples']]
        selection_ids=set(selection.get('validation_sample_ids',[]))
        if args.mode=='dev':
            rows=[next(r for r in partitions['discovery'] if r['sample_id']==sid) for sid in dev_ids]
        else:
            excl=set(dev_ids)|selection_ids
            pool=[r for r in partitions.get(params['eval_role'],[]) if r['sample_id'] not in excl
                  and params['eval_min_tokens']<=len(tokenizer.encode(r['text']))<=params['eval_max_tokens']]
            rows=pool[:params['samples']]
            if len(rows)<params['samples']:log(f'WARNING only {len(rows)} independent rows available in split {params["eval_role"]}')
        write_json(out/'causal_targets.json',{'targets':targets,'alignment':alignment})
        write_json(out/'source_manifest.json',{'source_run':ws.rel(src),'legacy_path_resolution':ws.resolved,
            'model':meta,'sae':{l:{k:m.get(k) for k in ['best_checkpoint','checkpoint_sha256','layer','hook']} for l,m in completions.items()},
            'samples':[{'sample_id':r['sample_id'],'role':r.get('role'),'text':r['text']} for r in rows],
            'excluded_sample_ids':{'dev':dev_ids,'causal_selection_count':len(selection_ids)} if args.mode=='eval' else None,
            'data_partitions_sha256':digest(ws.base/'data_partitions.json')})
        force=[(params['target_layer'],params['target_position'],t['feature_id']) for t in targets]
        seeds=selection['feature_sets']['selected'][str(params['target_layer'])]
        if not rows:raise SystemExit('no samples selected')
        summaries=[];failures=[]
        for si,row in enumerate(rows):
            tag=f's{si:02d}';done=out/'faithfulness'/f'{tag}.complete.json'
            if done.exists():
                summaries.append(read(done)['summary']);log(f'{tag} cached');continue
            started=time.perf_counter();status('M4' if args.mode=='dev' else 'M5',sample=tag)
            batch=encode(tokenizer,row['text'],cfg,device);T=int(batch['input_ids'].shape[1])
            graph,values,grads,gate=forward_gate(model,saes,batch,9)
            if not gate['passed']:raise RuntimeError(f'{tag}: forward equivalence failed')
            if args.mode=='dev':
                sdir=src/'tensors'/'three_layer'/tag
                cached=torch.load(sdir/'activations.pt',map_location='cpu',weights_only=True)
                drift=max(float((cached[k]-values[k].detach().cpu()).abs().max()) for k in cached)
                if drift>1e-5:raise RuntimeError(f'{tag}: rebuilt graph differs from cached source activations ({drift})')
                reference={k:v.to(device) for k,v in torch.load(sdir/'reference.pt',map_location='cpu',weights_only=True).items()}
                ref_info=read(src/'validation'/'three_layer'/tag/'reference.json')
                # ---- legacy graph: coverage + exact re-draw of the legacy faithfulness circuits
                lnodes=read(src/'nodes'/'three_layer'/f'{tag}.json');ledges=read(src/'edges'/'three_layer'/f'{tag}.json')
                legacy_path=src/'validation'/'three_layer'/tag/'edge_circuit_faithfulness.json'
                legacy=read(legacy_path) if legacy_path.exists() else None
                write_json(out/'target_coverage'/f'{tag}_legacy_graph.json',C.target_coverage(lnodes,ledges,targets,9,11))
                log(f'{tag}: re-drawing legacy faithfulness circuits (diagnosis)')
                write_json(out/'faithfulness'/f'{tag}_legacy_diagnosis.json',
                           V.diagnose_legacy_faithfulness(graph,values,lnodes,ledges,reference,legacy))
                del lnodes,ledges
            else:
                try:
                    refs,roles=pick_references(partitions,tokenizer,T,set(dev_ids)|{r['sample_id'] for r in rows},
                                               params['references'],params['reference_min'])
                except RuntimeError as exc:
                    # Not a numerical gate: the sample cannot get a valid reference. Counted as failure.
                    failures.append({'sample':tag,'sample_id':row['sample_id'],'reason':str(exc)});log(f'{tag} skipped: {exc}');continue
                reference=reference_states(model,saes,[encode(tokenizer,r['text'],cfg,device) for r in refs],9,graph.target)
                ref_info={'reference_sample_ids':[r['sample_id'] for r in refs],'reference_roles':roles,'token_length':T}
            label=f"position-matched mean state of {len(ref_info['reference_sample_ids'])} same-length references"
            # ---- extended candidate graph: original Top-K forced at CLS (nodes only)
            chosen=choose_features(graph,values,grads,reference,seeds,params['features_per_layer'],params['features_per_position'],
                                   params['upstream'],force=force)
            nodes,by_site=make_nodes(graph,values,grads,reference,row['sample_id'],chosen,label)
            lookup={n['node_id']:n for n in nodes}
            log(f'{tag}: {len(nodes)} nodes; margin-conditioned direct edges')
            edges,_,counts=direct_edges(graph,values,grads,reference,by_site,label,log,out/'cache'/tag/'margin',key,False)
            for n in nodes:
                if n['node_type'] in C.SAE_TYPES:
                    changed=graph.run({n['site']:lambda x,n=n:C.patched(x,n,reference[n['site']])},grad=False)
                    n['actual_patch_effect']=float(changed['margin'])-float(values['margin'])
            edge_by_id={e['edge_id']:e for e in edges}
            gdir=out/'concept_graphs'/tag
            write_json(gdir/'nodes.json',nodes);write_json(gdir/'edges.json',edges)
            write_json(gdir/'reference.json',ref_info|{'label':label})
            # ---- concepts of this sample: ACTIVE forced targets ranked by MEASURED effect.
            # An inactive ReLU feature has zero gradient to everything upstream, so it has
            # no upstream circuit; inactive Top-K features (even with a nonzero reference)
            # are reported in target_coverage only and never enter path analysis.
            tnodes=[C.concept_node(nodes,t['feature_id'],params['target_layer'],params['target_position']) for t in targets]
            live=[n for n in tnodes if n is not None and n['activation_norm']>0]
            inactive=[n for n in tnodes if n is not None and n['activation_norm']==0]
            concepts=sorted(live,key=lambda n:-abs(n['actual_patch_effect']))[:params['concepts']]
            order={o.name:i for i,o in enumerate(graph.operations)}
            cie={};paths=[];summaries_c={};cgrads={}
            for ci,c in enumerate(concepts):
                log(f"{tag}: concept f{c['feature_id']} ({ci+1}/{len(concepts)}) conditioned edges, summary, paths")
                ie,g_c,_=C.concept_edges(graph,values,reference,by_site,edges,c,label,None,out/'cache'/tag/f"c{c['feature_id']}",key)
                cie[c['feature_id']]=ie;cgrads[c['node_id']]=g_c
                summaries_c[c['node_id']]=C.concept_total_effects(graph,values,reference,by_site,c,[9,10])
                paths+=[p|{'sample_id':row['sample_id'],'target_feature':c['feature_id']}
                        for p in C.widest_paths(nodes,edges,ie,c['node_id'],order,11,params['paths_per_layer'])]
            write_json(gdir/'concept_edge_ie.json',{str(k):v for k,v in cie.items()})
            write_json(out/'feature_summary_graphs'/f'{tag}.json',{'semantics':'TOTAL first-order effects on each concept; summary '
                'view of the module graph, never additional adjacency','concepts':summaries_c})
            cov=C.target_coverage(nodes,edges,targets,9,11)
            cov['concept_conditioned']=C.target_coverage(nodes,edges,[t for t in targets if t['feature_id'] in cie],9,11,cie)
            cov['concepts_analysed']=[c['feature_id'] for c in concepts]
            cov['concept_selection_rule']='active at the target position (z>0), ranked by |measured full replacement effect on margin|'
            cov['inactive_targets']={'count':len(inactive),'with_nonzero_reference':sum(n['reference_norm']>0 for n in inactive),
                'abs_measured_effect_sum':sum(abs(n['actual_patch_effect']) for n in inactive),
                'feature_ids':[n['feature_id'] for n in inactive],
                'meaning':'inactive at this input; any measured effect comes from moving z from 0 to its reference, not from an upstream circuit'}
            write_json(out/'target_coverage'/f'{tag}.json',cov)
            # ---- rankings over selectable mechanisms
            gm={c['node_id']:float(C.select(grads[c['site']],c)) for c in concepts}
            cscore={}
            for c in concepts:
                for eid,v in cie[c['feature_id']].items():cscore[eid]=cscore.get(eid,0.)+abs(v*gm[c['node_id']])
            sel=[e for e in edges if V.edge_class(e) and e['metric_sensitive_target']]
            # Output route of the concepts: each concept's own SAE->reconstruction edge and the
            # selectable inputs of the final CLS residual add.  They are DOWNSTREAM of z_c, so
            # their concept-conditioned IE is 0 by definition; without them no concept can reach
            # the margin.  Ranked first (by margin |IE|) and counted inside the same budget.
            cids={c['node_id'] for c in concepts}
            route={e['edge_id'] for e in sel if e['source_node_id'] in cids}|{e['edge_id'] for e in V.readout_edges(sel,graph,params['target_position'])}
            concept_rank=[e['edge_id'] for e in sorted(sel,key=lambda e:(e['edge_id'] not in route,
                -(e['edge_ie_abs'] if e['edge_id'] in route else cscore.get(e['edge_id'],0.)),-e['edge_ie_abs']))]
            write_json(out/'concept_graphs'/tag/'concept_output_route.json',{'edge_ids':sorted(route),
                'rule':'concept SAE->reconstruction edges + selectable inputs of the final CLS residual add; ranked first, inside the budget'})
            margin_rank=[e['edge_id'] for e in sorted(sel,key=lambda e:-e['edge_ie_abs'])]
            status('M3',sample=tag)
            inv=V.faithfulness_invariants(graph,values,nodes,edges,reference,concepts)
            write_json(out/'faithfulness'/f'{tag}_invariants.json',inv)
            if not inv['passed']:raise RuntimeError(f'{tag}: Full/No-op/Empty invariants failed - stop before sparsity comparison')
            log(f'{tag}: selectable-mechanism faithfulness (concept_top, margin_top, stratified random, complement)')
            faith=V.edge_circuit_faithfulness_v2(graph,values,nodes,edges,reference,{'concept_top':concept_rank,'margin_top':margin_rank},
                params['fractions'],params['random_repeats'],0,concepts,paths,params['norm_rel'],params['norm_abs'],params['target_position'])
            write_json(out/'faithfulness'/f'{tag}.json',faith)
            write_json(out/'random_controls'/f'{tag}.json',{name:[{'fraction':r['fraction'],'random':r['random'],
                'random_mean_faithfulness':r['random_mean_faithfulness']} for r in rows_] for name,rows_ in faith['rankings'].items()})
            # ---- interventions
            log(f'{tag}: feature / module / edge / path interventions')
            watch=[n for n in nodes if n['node_type']=='feature' and n['layer']==10]
            inter={}
            for c in concepts:
                cp=sorted([p for p in paths if p['target_concept']==c['node_id']],key=lambda p:-p['path_score'])
                pnodes=list({nid:lookup[nid] for p in cp for nid in p['path_node_ids']}.values())
                pres=[]
                for p in cp[:params['path_interventions']]:
                    pe=[edge_by_id[i] for i in p['path_edge_ids']]
                    pres.append({'source_node_id':p['source_node_id'],'path_score':p['path_score'],'path_length':p['path_length'],
                                 **C.path_specific_effect(graph,values,reference,lookup,pe,c,grads)})
                inter[c['node_id']]={
                    'upstream_features':C.upstream_feature_interventions(graph,values,reference,summaries_c[c['node_id']],c,lookup,watch),
                    'module_branches':C.module_branch_interventions(graph,values,reference,pnodes,c,cgrads[c['node_id']]),
                    'edges':C.concept_edge_interventions(graph,values,reference,nodes,edges,cie[c['feature_id']],c,grads,
                        [i for i in concept_rank if i in cie[c['feature_id']]]),
                    'paths':{'rows':pres,'agreement_concept':C.agreement([r['linear_concept_change'] for r in pres],
                                                                         [r['concept_patch_minus_clean'] for r in pres])}}
            write_json(out/'interventions'/f'{tag}.json',inter)
            write_json(out/'paths'/f'{tag}.json',paths)
            if si==0:R.concept_circuit_figure(out/'figures'/f'concept_circuit_{tag}',nodes,edges,paths,concepts,cie)
            elapsed=time.perf_counter()-started
            summary=R.sample_summary(tag,row,cov,faith,inter,paths,concepts,elapsed,len(nodes),len(edges))
            write_json(done,{'identity':key,'summary':summary})
            summaries.append(summary);log(f'{tag} done in {elapsed:.0f}s')
        status('M6')
        if not summaries:raise RuntimeError(f'all samples failed: {failures}')
        agg=R.aggregate(summaries,params['fractions'])
        agg['failures']=failures;agg['failure_rate']=len(failures)/len(rows)
        if args.mode=='dev':
            agg['circuit_fraction_rule']=('smallest budget whose mean concept_top faithfulness over dev samples >= '
                                          f"{params['faithfulness_target']}; else the largest budget < 1")
            frac=R.pick_fraction(agg,params['fractions'],params['faithfulness_target'])
            params['circuit_fraction']=frac
            write_json(out/'frozen_config.json',{'parameters':params,'frozen_from_run':args.run_id,
                'note':'eval runs read these values and accept no overrides except the sample count'})
        write_json(out/'summary.json',agg)
        R.figures(out,summaries,agg,params['fractions'])
        R.write_report(out,ws.rel(out),args.mode,params,alignment,agg,summaries)
        status('M6','complete',samples=len(summaries))
        log('COMPLETE: stopping at the requested scope (no propagation, Token IG or Comp/Suff).')
    except Exception as exc:
        status('failed','failed_gate',error=repr(exc))
        write_json(out/'logs'/f'failure_{time.time_ns()}.json',{'error':repr(exc),'traceback':traceback.format_exc()})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workspace-root',default='.')
    p.add_argument('--run-id',required=True)
    p.add_argument('--mode',choices=['dev','eval'],required=True)
    p.add_argument('--frozen-from',help='dev run id whose frozen_config.json is used (eval)')
    p.add_argument('--samples',type=int,default=50,help='eval: number of independent samples')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--source-run',dest='source_run',default='mean_ref_v1')
    p.add_argument('--references',type=int,default=16)
    p.add_argument('--reference-min',dest='reference_min',type=int,default=8)
    p.add_argument('--features-per-layer',dest='features_per_layer',type=int,default=24)
    p.add_argument('--features-per-position',dest='features_per_position',type=int,default=1)
    p.add_argument('--upstream',type=int,default=12)
    p.add_argument('--concepts',type=int,default=4,help='concepts analysed per sample (active Top-K at CLS, by measured effect)')
    p.add_argument('--paths-per-layer',dest='paths_per_layer',type=int,default=10)
    p.add_argument('--path-interventions',dest='path_interventions',type=int,default=6)
    p.add_argument('--fractions',default='0.01,0.05,0.1,0.25,0.5,1.0')
    p.add_argument('--random-repeats',dest='random_repeats',type=int,default=5)
    p.add_argument('--target-layer',dest='target_layer',type=int,default=11)
    p.add_argument('--target-position',dest='target_position',type=int,default=0)
    p.add_argument('--eval-role',dest='eval_role',default='validation')
    p.add_argument('--eval-min-tokens',dest='eval_min_tokens',type=int,default=6)
    p.add_argument('--eval-max-tokens',dest='eval_max_tokens',type=int,default=16)
    p.add_argument('--circuit-fraction',dest='circuit_fraction',type=float,default=None)
    p.add_argument('--faithfulness-target',dest='faithfulness_target',type=float,default=0.8)
    p.add_argument('--norm-rel',dest='norm_rel',type=float,default=0.1,help='faithfulness valid only if |M(full)-M(empty)| >= max(norm_rel*|M(full)|, norm_abs)')
    p.add_argument('--norm-abs',dest='norm_abs',type=float,default=0.1)
    a=p.parse_args()
    if a.mode=='eval' and not a.frozen_from:p.error('--mode eval requires --frozen-from <dev run id>')
    run(a)


if __name__=='__main__':
    main()
