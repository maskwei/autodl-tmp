"""Summaries, aggregation, figures and report.md for concept-specific circuits.

Everything is computed from saved per-sample results; nothing is invented.
"""
import json
from pathlib import Path
from .circuit_graph import write_json


def _r(p):
    p=Path(p);return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def _pairs(block,pk,ak):
    return [[r[pk],r[ak]] for r in block.get('rows',[]) if r.get(pk) is not None and r.get(ak) is not None]


def sample_summary(tag,row,cov,faith,inter,paths,concepts,elapsed,n_nodes,n_edges):
    curves={}
    for name,rows in faith['rankings'].items():
        curves[name]=[{'fraction':r['fraction'],'selected':r['selected'],'top_faithfulness':r['top']['faithfulness'],
            'complement_faithfulness':r['top']['complement_retained_fraction'],'random_faithfulness':r['random_mean_faithfulness'],
            'top_margin':r['top']['kept_margin'],'complement_margin':r['top']['complement_margin'],
            'concept_retention':r['top']['mean_concept_retention'],'concepts_kept':r['top']['concepts_with_kept_output_edge'],
            'effective_paths':r['top']['effective_paths'],'attribution_mass':r['top']['attribution_mass_retained'],
            'random_concept_retention':_mean([x['mean_concept_retention'] for x in r['random']]),
            'normalizable':r['top']['normalization_valid'],
            'top_raw_recovery':r['top']['kept_raw_recovery'],'random_raw_recovery':_mean([x['kept_raw_recovery'] for x in r['random']]),
            'top_cuts_readout':r['top']['kept_cuts_readout'],'top_equals_empty':r['top']['kept_equals_empty_exactly'],
            'complement_cuts_readout':r['top']['complement_cuts_readout'],'complement_equals_empty':r['top']['complement_equals_empty_exactly'],
            'random_cuts_readout':sum(x['kept_cuts_readout'] for x in r['random']),'random_n':len(r['random'])} for r in rows]
    pairs={'edge_concept':[],'edge_margin':[],'path_concept':[],'upstream_concept':[],'branch_concept':[],'branch_margin':[]}
    for c in inter.values():
        pairs['edge_concept']+=_pairs(c['edges'],'predicted_concept_change','concept_patch_minus_clean')
        pairs['edge_margin']+=_pairs(c['edges'],'predicted_margin_change','margin_patch_minus_clean')
        pairs['path_concept']+=_pairs(c['paths'],'linear_concept_change','concept_patch_minus_clean')
        pairs['upstream_concept']+=_pairs(c['upstream_features'],'predicted_concept_change','concept_patch_minus_clean')
        pairs['branch_concept']+=_pairs(c['module_branches'],'predicted_concept_change','concept_patch_minus_clean')
        pairs['branch_margin']+=_pairs(c['module_branches'],'predicted_margin_change','margin_patch_minus_clean')
    return {'sample':tag,'sample_id':row['sample_id'],'nodes':n_nodes,'edges':n_edges,'seconds':elapsed,
        'clean_margin':faith['clean']['margin'],'empty_margin':faith['empty']['margin'],'raw_denominator':faith['raw_denominator'],
        'normalization_rule':faith['normalization_rule'],'inactive_targets':cov.get('inactive_targets',{}).get('count'),
        'selectable_pool':faith['pool_sensitive_selectable'],'universe_selectable':faith['universe_selectable'],
        'coverage':{k:cov[k] for k in ['node_coverage','activation_coverage','upstream_connectivity','first_layer_connectivity','output_effect_coverage']},
        'concept_coverage':{k:cov['concept_conditioned'][k] for k in ['upstream_connectivity','first_layer_connectivity']},
        'concepts':[c['feature_id'] for c in concepts],'curves':curves,'intervention_pairs':pairs,
        'paths':{'count':len(paths),'to_L10':sum(p['source_layer']==10 for p in paths),'to_L9':sum(p['source_layer']==9 for p in paths),
                 'with_error':sum(p['contains_error'] for p in paths),'cross_position':sum(p['contains_cross_position'] for p in paths)}}


def _mean(v):
    v=[x for x in v if x is not None];return sum(v)/len(v) if v else None


def _median(v):
    v=sorted(x for x in v if x is not None)
    if not v:return {'median':None,'q25':None,'q75':None,'n':0}
    q=lambda f:v[min(len(v)-1,int(round(f*(len(v)-1))))]
    return {'median':q(.5),'q25':q(.25),'q75':q(.75),'n':len(v)}


def _ci(v):
    from .io_utils import bootstrap_ci
    v=[x for x in v if x is not None]
    return bootstrap_ci(v,seed=42,repetitions=1000) if v else {'mean':None,'ci_low':None,'ci_high':None,'n':0}


def aggregate(summaries,fractions):
    from .concept_circuit import agreement
    out={'samples':len(summaries),'seconds_per_sample':_ci([s['seconds'] for s in summaries]),'curves':{},'coverage':{},'interventions':{}}
    for k in summaries[0]['coverage'] if summaries else []:out['coverage'][k]=_ci([s['coverage'][k] for s in summaries])
    for k in ['upstream_connectivity','first_layer_connectivity']:
        out['coverage']['concept_'+k]=_ci([s['concept_coverage'][k] for s in summaries])
    for name in (summaries[0]['curves'] if summaries else {}):
        rows=[]
        for i,f in enumerate(fractions):
            pts=[s['curves'][name][i] for s in summaries]
            diff=[p['top_faithfulness']-p['random_faithfulness'] for p in pts
                  if p['top_faithfulness'] is not None and p['random_faithfulness'] is not None]
            rows.append({'fraction':f,'top':_ci([p['top_faithfulness'] for p in pts]),'random':_ci([p['random_faithfulness'] for p in pts]),
                'complement':_ci([p['complement_faithfulness'] for p in pts]),'top_minus_random':_ci(diff),
                'top_beats_random_rate':sum(d>0 for d in diff)/len(diff) if diff else None,
                'concept_retention':_ci([p['concept_retention'] for p in pts]),'random_concept_retention':_ci([p['random_concept_retention'] for p in pts]),
                'non_normalizable_samples':sum(not p['normalizable'] for p in pts),'selected_mean':_mean([p['selected'] for p in pts]),
                'top_median':_median([p['top_faithfulness'] for p in pts]),'random_median':_median([p['random_faithfulness'] for p in pts]),
                'complement_median':_median([p['complement_faithfulness'] for p in pts]),
                'top_raw_recovery':_ci([p['top_raw_recovery'] for p in pts]),'random_raw_recovery':_ci([p['random_raw_recovery'] for p in pts]),
                'top_cuts_readout':sum(p['top_cuts_readout'] for p in pts),'top_equals_empty':sum(p['top_equals_empty'] for p in pts),
                'complement_cuts_readout':sum(p['complement_cuts_readout'] for p in pts),
                'complement_equals_empty':sum(p['complement_equals_empty'] for p in pts),
                'random_cuts_readout':f"{sum(p['random_cuts_readout'] for p in pts)}/{sum(p['random_n'] for p in pts)}"})
        out['curves'][name]=rows
    for k in (summaries[0]['intervention_pairs'] if summaries else {}):
        pairs=[p for s in summaries for p in s['intervention_pairs'][k]]
        out['interventions'][k]=agreement([p[0] for p in pairs],[p[1] for p in pairs])
    out['paths']={k:sum(s['paths'][k] for s in summaries) for k in (summaries[0]['paths'] if summaries else {})}
    out['raw_denominator']=_median([s['raw_denominator'] for s in summaries])
    out['inactive_targets_per_sample']=_ci([s['inactive_targets'] for s in summaries])
    out['normalization_rule']=summaries[0]['normalization_rule'] if summaries else None
    return out


def pick_fraction(agg,fractions,target):
    """Smallest budget < 1 whose mean concept_top faithfulness reaches ``target``;
    otherwise the largest budget < 1.  The 100% budget is a sanity check (F=1 by
    construction) and is never eligible."""
    rows=[r for r in agg['curves'].get('concept_top',[]) if r['fraction']<1.]
    for r in rows:
        if r['top']['mean'] is not None and r['top']['mean']>=target:return r['fraction']
    below=[f for f in fractions if f<1.]
    return max(below) if below else fractions[-1]


def concept_circuit_figure(path,nodes,edges,paths,concepts,cie,per_concept=4):
    """Union of the strongest measured paths into each concept (direct module graph)."""
    from .module_circuit_plotting import plot_nodes
    lookup={n['node_id']:n for n in nodes};byid={e['edge_id']:e for e in edges}
    keep=[]
    for c in concepts:
        cp=sorted([p for p in paths if p['target_concept']==c['node_id']],key=lambda p:-p['path_score'])
        best9=[p for p in cp if p['source_layer']==9][:per_concept//2];best10=[p for p in cp if p['source_layer']==10][:per_concept//2]
        keep+=best9+best10
    eids=list(dict.fromkeys(i for p in keep for i in p['path_edge_ids']))
    show=[dict(byid[i],edge_ie_signed=next((cie[c['feature_id']][i] for c in concepts if i in cie[c['feature_id']]),0.)) for i in eids]
    nids={e[k] for e in show for k in ['source_node_id','target_node_id']}
    plot_nodes(path,[lookup[n] for n in nids],show,
               'Concept-specific module-aware circuit (edge labels = concept-conditioned exact-local IE)')


def figures(out,summaries,agg,fractions):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=Path(out)/'figures';fig.mkdir(parents=True,exist_ok=True)
    # 1 coverage
    cov=[_r(Path(out)/'target_coverage'/f"{s['sample']}.json") for s in summaries]
    if cov and cov[0]:
        labels=['in graph','active','upstream edge','reach L10','reach L9']
        keys=['in_candidate_graph','active','has_upstream_edge','traceable_to_previous_layer','traceable_to_first_layer']
        plt.figure(figsize=(8,4))
        for i,(s,c) in enumerate(zip(summaries,cov)):
            vals=[sum(bool(t.get(k)) for t in c['targets']) for k in keys]
            plt.bar([x+i*0.8/len(cov) for x in range(5)],vals,width=0.8/len(cov),label=s['sample'])
        plt.xticks([x+0.4 for x in range(5)],labels);plt.ylabel('Layer-11 Top-K features (count)')
        plt.title('Key-concept coverage (reachability over nonzero margin edges)');plt.legend(fontsize=7);plt.tight_layout()
        plt.savefig(fig/'coverage.png',dpi=150);plt.close()
    # 3 faithfulness-sparsity
    for name,rows in agg['curves'].items():
        plt.figure(figsize=(6,4))
        for key,lab in [('top','Top'),('random','Random (stratified)'),('complement','Complement')]:
            m=[r[key]['mean'] for r in rows];lo=[r[key]['ci_low'] for r in rows];hi=[r[key]['ci_high'] for r in rows]
            xs=[r['fraction'] for r in rows]
            plt.plot(xs,m,marker='o',label=lab)
            if all(v is not None for v in lo+hi):plt.fill_between(xs,lo,hi,alpha=.2)
        plt.xscale('log');plt.axhline(1,ls=':',c='gray');plt.axhline(0,ls=':',c='gray')
        plt.xlabel('fraction of selectable sensitive mechanisms kept');plt.ylabel('margin faithfulness')
        plt.title(f'{name}: full = no replay, empty = all selectable at reference (n={agg["samples"]})',fontsize=8)
        plt.legend();plt.tight_layout();plt.savefig(fig/f'faithfulness_{name}.png',dpi=150);plt.close()
    # 4 interventions
    keys=[k for k in agg['interventions'] if [p for s in summaries for p in s['intervention_pairs'][k]]]
    if keys:
        plt.figure(figsize=(4*len(keys),4))
        for i,k in enumerate(keys):
            pts=[p for s in summaries for p in s['intervention_pairs'][k]];a=agg['interventions'][k]
            ax=plt.subplot(1,len(keys),i+1);ax.scatter([p[0] for p in pts],[p[1] for p in pts],s=8)
            lim=max(1e-6,max(abs(v) for p in pts for v in p));ax.plot([-lim,lim],[-lim,lim],ls=':',c='gray')
            sp=a['spearman'];mae=a['mean_absolute_error']
            ax.set_title(f"{k}\nn={a['n']} rho={sp if sp is None else round(sp,2)} MAE={mae if mae is None else round(mae,3)}",fontsize=8)
            ax.set_xlabel('estimated');ax.set_ylabel('actual intervention')
        plt.tight_layout();plt.savefig(fig/'interventions.png',dpi=150);plt.close()


def _f(x,d=3):
    if x is None:return '—'
    if isinstance(x,bool):return '是' if x else '否'
    if isinstance(x,int):return str(x)
    try:return f'{x:.{d}g}'
    except (TypeError,ValueError):return str(x)


def _med_s(c):return '—' if not c or c.get('median') is None else f"{_f(c['median'])} [{_f(c['q25'])}, {_f(c['q75'])}]"


def _ci_s(c):return '—' if not c or c.get('mean') is None else f"{_f(c['mean'])} [{_f(c['ci_low'])}, {_f(c['ci_high'])}]"


def write_report(out,rel,mode,params,alignment,agg,summaries):
    out=Path(out);L=[f'# 关键因果概念专属电路：{mode} 运行结果（自动生成）\n',f'目录 `{rel}`；样本数 {agg["samples"]}。所有数值来自本目录产物。\n',
        '## 对齐\n']+[f'- {k}: {v}' for k,v in alignment.items()]
    L.append(f"\n归一化规则：{agg.get('normalization_rule')}；原始分母 M(full)−M(empty) 中位数 {_med_s(agg.get('raw_denominator'))}\n")
    L.append('\n## 覆盖率（Layer 11 Top-K @ CLS）\n')
    L.append(f"每样本未激活的 Top-K 数：{_ci_s(agg.get('inactive_targets_per_sample'))}（只计入覆盖率，不进入概念路径分析）\n")
    L+=[f'- {k}: {_ci_s(v)}' for k,v in agg['coverage'].items()]
    if mode=='dev':
        L.append('\n## 旧版 Edge Faithfulness 诊断（逐样本）\n')
        L.append('| 样本 | 只阻断 logits→margin = M(empty) | 比例 | Top 含 logits→margin | Complement = M(empty) | 随机集合 = M(empty) 个数 | 随机集合含 logits→margin 个数 | 复现旧值 |')
        L.append('|---|---|---|---|---|---|---|---|')
        for s in summaries:
            d=_r(out/'faithfulness'/f"{s['sample']}_legacy_diagnosis.json")
            if not d:continue
            for b in d['budgets']:
                L.append(f"| {s['sample']} | {_f(d['blocking_one_output_edge_equals_empty'])} | {b['fraction']} | {_f(b['top_contains_logits_to_margin_edge'])} | "
                         f"{_f(b['complement_equals_empty_exactly'])} | {sum(r['equals_empty_exactly'] for r in b['random'])}/{len(b['random'])} | "
                         f"{sum(r['contains_logits_to_margin_edge'] for r in b['random'])}/{len(b['random'])} | {_f(b.get('reproduces_legacy_top'))} |")
    for name,rows in agg['curves'].items():
        L.append(f'\n## 修正版 Faithfulness：{name}（均值 [bootstrap 95% CI]；中位数 [IQR]）\n')
        L.append('| 保留比例 | 平均保留数 | Top 均值 | Top 中位数 | Random 均值 | Random 中位数 | Complement 均值 | Top−Random | Top 胜率 | 概念保留 | 随机概念保留 | 不可归一化 |')
        L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            L.append(f"| {r['fraction']} | {_f(r['selected_mean'])} | {_ci_s(r['top'])} | {_med_s(r['top_median'])} | {_ci_s(r['random'])} | "
                     f"{_med_s(r['random_median'])} | {_ci_s(r['complement'])} | {_ci_s(r['top_minus_random'])} | {_f(r['top_beats_random_rate'])} | "
                     f"{_ci_s(r['concept_retention'])} | {_ci_s(r['random_concept_retention'])} | {r['non_normalizable_samples']} |")
        L.append('\n原始 margin 恢复量 M(C)−M(empty) 与读出瓶颈（"切断读出" = 最终 CLS 残差加法的全部可选择输入都被替换，M 由构造等于 M(empty)）：\n')
        L.append('| 保留比例 | Top 原始恢复 | Random 原始恢复 | Top 切断读出 | Top = M(empty) | Complement 切断读出 | Complement = M(empty) | Random 切断读出 |')
        L.append('|---|---|---|---|---|---|---|---|')
        for r in rows:
            L.append(f"| {r['fraction']} | {_ci_s(r['top_raw_recovery'])} | {_ci_s(r['random_raw_recovery'])} | {r['top_cuts_readout']} | "
                     f"{r['top_equals_empty']} | {r['complement_cuts_readout']} | {r['complement_equals_empty']} | {r['random_cuts_readout']} |")
    L.append('\n## 干预：估计 vs 实测\n')
    L.append('| 类型 | n | Spearman | MAE | 符号一致率 |');L.append('|---|---|---|---|---|')
    for k,a in agg['interventions'].items():L.append(f"| {k} | {a['n']} | {_f(a['spearman'])} | {_f(a['mean_absolute_error'])} | {_f(a['sign_agreement'])} |")
    L.append(f"\n路径统计：{json.dumps(agg['paths'])}\n")
    L.append(f"\n每样本耗时（秒）：{_ci_s(agg['seconds_per_sample'])}；失败率 {_f(agg.get('failure_rate'))}；失败 {json.dumps(agg.get('failures',[]),ensure_ascii=False)}\n")
    L.append('\n## 参数\n```json\n'+json.dumps(params,ensure_ascii=False,indent=1)+'\n```\n')
    L.append('\n文件：causal_targets.json, target_coverage/, concept_graphs/<sample>/{nodes,edges,concept_edge_ie,reference}.json, '
             'feature_summary_graphs/, paths/, faithfulness/, random_controls/, interventions/, figures/, summary.json, logs/。'
             '本阶段不实现贡献传播、Token IG、Comp/Suff。')
    (out/'report.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
