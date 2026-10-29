"""report.md generated ONLY from saved run artefacts (no model call, no invented numbers)."""
import json
from pathlib import Path


def _r(p):
    p=Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def _f(x,d=4):
    if x is None:return '—'
    if isinstance(x,bool):return '是' if x else '否'
    if isinstance(x,(int,)):return str(x)
    try:return f'{x:.{d}g}'
    except (TypeError,ValueError):return str(x)


def _table(head,rows):
    out=['| '+' | '.join(head)+' |','|'+'---|'*len(head)]
    out+=['| '+' | '.join(_f(c) if not isinstance(c,str) else c for c in r)+' |' for r in rows]
    return '\n'.join(out)


def write_report(out,rel_out):
    out=Path(out);cfg=_r(out/'config.json');src=_r(out/'source_manifest.json');stats=_r(out/'statistics.json') or {}
    L=[f'# BERT Module-Aware Sparse Feature Circuit 实验结果（自动生成）\n',
       f'运行目录：`{rel_out}`（相对工作区根目录）。本文件只读取本目录已保存的结果生成。\n',
       '## 1. 配置\n',
       _table(['项目','值'],[['模型',str(cfg.get('model'))],['revision',str(cfg.get('revision'))],['SAE 层','9, 10, 11'],
           ['样本数',str(cfg.get('samples'))],['Token 长度范围',str(cfg.get('tokens'))],['参考',str(cfg.get('reference'))],
           ['每样本参考输入数',str(cfg.get('references_per_sample'))],['特征候选',json.dumps(cfg.get('features'))],
           ['节点方法',cfg.get('node_method','')],['边方法',cfg.get('edge_method','')],['设备',str(cfg.get('device'))]]),
       '\n样本：\n']
    for s in (src or {}).get('samples',[]):L.append(f"- `{s['sample_id']}`: {s['text']}")
    if src and src.get('legacy_path_resolution'):
        L.append('\n历史路径解析：\n');L+=[f"- {x['what']}: `{x['recorded']}` → `{x['resolved']}`（{x['rule']}）" for x in src['legacy_path_resolution']]
    for phase in ['two_layer','three_layer']:
        rows=stats.get(phase,[])
        if not rows:continue
        L.append(f'\n## 2.{1 if phase=="two_layer" else 2} {phase}：{"Layer 10→11" if phase=="two_layer" else "Layer 9→10→11"}\n')
        L.append(_table(['样本','Token','节点','结构直接边','正/负/零','跨位置占比','Add→LN 最大|IE|（当前参考）','Add→LN 最大|IE|（零参考）','残差分支抵消中位数','路径阈值'],
            [[r['sample'],r['tokens'],r['nodes'],r['edges'],f"{r['positive_edges']}/{r['negative_edges']}/{r['zero_edges']}",
              r['cross_position_fraction'],r.get('layernorm_input_edge_max_abs'),r.get('zero_reference_layernorm_input_edge_max_abs'),
              r.get('residual_branch_cancellation_median'),r.get('measured_path_threshold')] for r in rows]))
        L.append('\n阈值统计（节点/边阈值相同）：\n')
        L.append(_table(['样本','阈值','节点','边','跨位置边','可达上层特征数'],
            [[r['sample'],t['edge_threshold'],t['nodes'],t['edges'],t['cross_position_edges'],t['upper_features_reachable']]
             for r in rows for t in r['thresholds']]))
        for r in rows:
            v=out/'validation'/phase/r['sample']
            fe=_r(v/'forward_equivalence.json');ln=_r(v/'local_numerical_validation.json');ni=_r(v/'node_interventions.json')
            ei=_r(v/'edge_interventions.json');rd=_r(v/'reference_diagnostics.json')
            L.append(f"\n### {phase} / {r['sample']} (`{r['sample_id']}`)\n")
            if fe:
                worst=max(fe['comparisons'].items(),key=lambda kv:kv[1]['max_absolute_error'])
                L.append(f"- 前向一致性：{_f(fe['passed'])}；最大绝对误差 {_f(worst[1]['max_absolute_error'])}（{worst[0]}）；"
                         f"logits 误差 {_f(fe['comparisons'].get('sae:logits',{}).get('max_absolute_error'))}；No-op 层数 {len(fe['noop'])} 全部通过：{_f(all(n['passed'] for n in fe['noop']))}")
            if ln:
                L.append(f"- 局部数值检查：{_f(ln['passed'])}，覆盖模块族 {', '.join(ln['families_covered'])}，共 {len(ln['checks'])} 条边；"
                         f"exact-local 最大复算误差 {_f(max(c['exact_local_error'] for c in ln['checks']))}；"
                         f"路径积分与 exact 最大差 {_f(max(abs(c['path_integral_minus_exact']) for c in ln['checks']))}")
            if rd:
                L.append(f"- 参考诊断：LN 输入边非退化 {_f(rd['layernorm_nondegenerate'])}；残差分支不再互相抵消 {_f(rd['residual_branches_not_cancelling'])}；"
                         f"残差可加性最大误差 {_f(rd['residual_additivity_max_error'])}")
            if ni:
                L.append('\n'+_table(['节点类型','含义','一阶预测','完整替换实际','小步 FD','通过'],
                    [[c['node_type'],c.get('meaning',''),c.get('predicted_first_order_ie'),c.get('actual_patch_minus_clean_margin'),
                      c.get('small_perturbation_fd'),c['passed']] for c in ni['checks']]))
            if ei:
                L.append(f"\n- 单边干预：{len(ei['single_edge'])} 条；Spearman(预测, 实际) = {_f(ei['spearman_predicted_vs_actual'])}；"
                         f"符号一致率 {_f(ei['sign_agreement_rate'])}；高分边强于匹配低分边比例 {_f(ei['high_beats_low_rate'])}")
            ef=_r(v/'edge_circuit_faithfulness.json')
            if ef:
                L.append(f"\n边级电路（clean {_f(ef['clean_margin'])}，全部阻断 {_f(ef['empty_margin'])}）：\n")
                L.append(_table(['保留比例','边数','Top 忠实度','Top 补图保留','随机忠实度（均值）'],
                    [[b['fraction_of_sensitive_edges'],b['edges_kept'],b['top']['faithfulness'],b['top']['complement_retained_fraction'],
                      (sum(x['faithfulness'] for x in b['random_equal_budget'] if x['faithfulness'] is not None)/
                       max(1,sum(x['faithfulness'] is not None for x in b['random_equal_budget'])))] for b in ef['budgets']]))
            mp=_r(out/'figures'/phase/r['sample']/'measured_path.json')
            if mp and mp['edges']:
                L.append(f"\n实际路径（全部边 |IE| > {_f(mp['edge_threshold'])}）：\n")
                L.append(_table(['边','来源','目标','有符号边权'],[[e['edge_id'],f"{e['source_site']} p{e['source_position']}",
                    f"{e['target_site']} p{e['target_position']}",e['edge_ie_signed']] for e in mp['edges']]))
    L.append('\n## 3. 文件\n')
    L+=['- `config.json`, `source_manifest.json`, `status.json`, `complete.json`, `protected_integrity.json`, `statistics.json`',
        '- `nodes/<phase>/<sample>.json`：节点表（node_type, module_type, layer, position, head_id, feature_id, branch_id, attribution_value, actual_patch_effect）',
        '- `edges/<phase>/<sample>.json`：全部结构直接边（edge_ie_signed, edge_ie_first_order, edge_kind, reference_strategy, path_isolation）',
        '- `edges/<phase>/<sample>_total_effects.json`：跨层 Feature/Error 总影响（不属于邻接）',
        '- `graphs/<phase>/<sample>.json`：算子 DAG、文件索引、阈值统计、实测路径',
        '- `tensors/<phase>/<sample>/`：activations.pt, gradients.pt, reference.pt, edge_derivatives.pt（首个样本）',
        '- `validation/<phase>/<sample>/`：全部数值、干预与边级验证',
        '- `figures/<phase>/<sample>/`：module_overview.svg, threshold_*.svg, measured_path.svg, feature_error_total_effects.svg',
        '\n本阶段未实现自顶向下贡献传播、Token 归因与 Comp/Suff。']
    (out/'report.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
