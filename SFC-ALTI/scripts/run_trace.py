#!/usr/bin/env python3
"""Stage 2: concept-guided adaptive backward tracing, cost curve and gold comparison.

For every sample (default: discovery split) and every start layer in --firsts
(default 9 6 0) the explicit Module-Aware graph L_first..L11 is built (forward
equivalence gate as in the existing pipeline), the position-matched mean
reference of same-length inputs is computed, and the concept metric
M_C = sum_c w_c z_c over the ACTIVE original Layer-11 Top-K at CLS is traced
backwards with ``sfc_alti.adaptive_tracing``:

  * adaptive traces for every (qk_mode, tau_feat) in the grid  -> cost curve
  * at --gold-first (default 9): the exhaustive trace (tau = 1, no caps) and the
    recall of every adaptive trace against it (influence per layer, edges, cost)
  * feature-node faithfulness of every traced circuit (all SAE layers patched at
    once, Layer-11 concepts as fixed bottleneck) against equal-budget baselines:
    top_ie_concept / top_ie_margin (per layer & position), top_ie_margin_layer
    (per layer, the earlier node-set protocol), random (stratified), gold_budget

Run from the workspace root (the folder holding SFC-ALTI/):
    python SFC-ALTI/scripts/run_trace.py --run-id trace_dev_v1
    python SFC-ALTI/scripts/run_trace.py --run-id trace_smoke --samples 1 --firsts 9 --tau-feats 0.9

Outputs: SFC-ALTI/results/circuit/bert_sst2/adaptive_trace/<run-id>/
  config.json, samples/sNN.json (per-sample records), circuits/sNN/first{F}/<label>.json
  (nodes/edges of the saved configurations), summary.json, summary.md, logs/run.log
"""
import argparse
import gc
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_module_circuit import Workspace, pick_rows, pick_references, read   # noqa: E402  (existing helpers, reused)

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

BASELINES = ['top_ie_concept', 'top_ie_margin', 'top_ie_margin_layer', 'gold_budget']


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def wilcoxon_greater(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 5:
        return None
    try:
        from scipy.stats import wilcoxon
        d = [x - y for x, y in pairs]
        if all(abs(x) < 1e-12 for x in d):
            return 1.
        pv = float(wilcoxon([x for x, _ in pairs], [y for _, y in pairs], alternative='greater').pvalue)
        return None if pv != pv else pv
    except Exception:
        return None


def win_rate(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return sum(x > y for x, y in pairs) / len(pairs) if pairs else None


def flatten_run(first, rec):
    """One table row per (sample, first, label)."""
    s = rec['summary']; c = s['cost']
    row = {'first': first, 'label': s['label'], 'qk_mode': s['config']['qk_mode'], 'tau_feat': s['config']['tau_feat'],
           'exhaustive': s['config']['exhaustive'], 'features': s['kept_features'], 'edges': s['kept_edges'],
           'slices': s['kept_slices'], 'boundary_influence': s['boundary_influence'], 'dead_influence': s['dead_influence'],
           'local_backward': c['local_backward'], 'patch_forward': c['patch_forward'], 'edges_evaluated': c['edges_evaluated'],
           'seconds': c['seconds']}
    for mode, f in rec.get('faithfulness', {}).items():
        circ = f['circuits']
        for key in ('F_C', 'F_margin'):
            row[f'{mode}:{key}:traced'] = circ['traced'][key]
            for b in BASELINES:
                row[f'{mode}:{key}:{b}'] = circ[b][key] if b in circ else None
            rnd = [v[key] for k, v in circ.items() if k.startswith('random_')]
            row[f'{mode}:{key}:random'] = med(rnd)
        row[f'{mode}:valid_M_C'] = f['normalization_valid']['M_C']
    g = rec.get('gold')
    if g:
        row['gold:edge_influence_recall'] = g['edge_influence_recall']
        row['gold:edge_fraction'] = g['edge_fraction']
        row['gold:boundary_recall'] = g['boundary_recall']
        for k, v in g['family_recall'].items():
            row[f'gold:{k}_recall'] = v
        for l, v in g['feature_layers'].items():
            row[f'gold:feature_recall_L{l}'] = v['recall']
            row[f'gold:feature_jaccard_L{l}'] = v.get('top_k_jaccard')
        for k, v in g['cost_ratio'].items():
            row[f'gold:cost_ratio_{k}'] = v
    return row


def aggregate(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['first'], r['label']), []).append(r)
    out = []
    for (first, label), rs in sorted(groups.items(), key=lambda x: (-x[0][0], x[0][1])):
        keys = sorted({k for r in rs for k in r} - {'first', 'label', 'qk_mode', 'tau_feat', 'exhaustive'})
        agg = {'first': first, 'label': label, 'qk_mode': rs[0]['qk_mode'], 'tau_feat': rs[0]['tau_feat'],
               'exhaustive': rs[0]['exhaustive'], 'samples': len(rs)}
        for k in keys:
            vals = [r.get(k) for r in rs]
            if all(isinstance(v, bool) or v is None for v in vals):
                agg[k] = sum(bool(v) for v in vals) / len(vals)
            else:
                agg[k] = med([v for v in vals if not isinstance(v, bool)])
        for mode in ('errors_clean', 'errors_traced'):
            for key in ('F_C', 'F_margin'):
                t = [r.get(f'{mode}:{key}:traced') for r in rs]
                for b in BASELINES + ['random']:
                    o = [r.get(f'{mode}:{key}:{b}') for r in rs]
                    agg[f'{mode}:{key}:win_vs_{b}'] = win_rate(t, o)
                    agg[f'{mode}:{key}:p_vs_{b}'] = wilcoxon_greater(t, o)
        out.append(agg)
    return out


def write_summary(out, args, table, failures, write_json):
    write_json(out / 'summary.json', {'groups': table, 'failures': failures,
               'meaning': {'F_C': 'concept retention, Layer-11 concepts as bottleneck: 0 = no lower feature, 1 = every lower feature',
                           'F_margin': 'same for the bottlenecked margin',
                           'win_vs_X': 'fraction of samples where the traced circuit beats X at equal (layer, position) budget',
                           'p_vs_X': 'one-sided paired Wilcoxon traced > X (None if < 5 pairs or scipy missing)',
                           'gold:*': 'adaptive vs exhaustive trace on the same graph (first == gold_first only)'}})
    f = lambda v, d=3: '—' if v is None else (f'{v:.{d}f}' if isinstance(v, float) else str(v))
    lines = ['# Adaptive concept tracing', '', f'Run `{args.run_id}`; medians over samples. Feature budgets are those of the traced '
             'circuit; baselines get the same number of features per (layer, position).', '',
             '## Cost curve and concept retention (errors as computed)', '',
             '| first | config | samples | features | edges | backward | seconds | F_C traced | top_ie_concept | top_ie_margin | margin_layer | random | gold_budget | win vs concept | p vs concept |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    m = 'errors_clean'
    for g in table:
        lines.append(f"| {g['first']} | {g['label']} | {g['samples']} | {f(g.get('features'), 0)} | {f(g.get('edges'), 0)} | "
                     f"{f(g.get('local_backward'), 0)} | {f(g.get('seconds'), 1)} | {f(g.get(m + ':F_C:traced'))} | "
                     f"{f(g.get(m + ':F_C:top_ie_concept'))} | {f(g.get(m + ':F_C:top_ie_margin'))} | {f(g.get(m + ':F_C:top_ie_margin_layer'))} | "
                     f"{f(g.get(m + ':F_C:random'))} | {f(g.get(m + ':F_C:gold_budget'))} | {f(g.get(m + ':F_C:win_vs_top_ie_concept'), 2)} | "
                     f"{f(g.get(m + ':F_C:p_vs_top_ie_concept'), 4)} |")
    lines += ['', '## Same, errors outside the trace at reference', '',
              '| first | config | F_C traced | top_ie_concept | random | F_margin traced | F_margin top_ie_margin |', '|---|---|---|---|---|---|---|']
    m = 'errors_traced'
    for g in table:
        lines.append(f"| {g['first']} | {g['label']} | {f(g.get(m + ':F_C:traced'))} | {f(g.get(m + ':F_C:top_ie_concept'))} | "
                     f"{f(g.get(m + ':F_C:random'))} | {f(g.get(m + ':F_margin:traced'))} | {f(g.get(m + ':F_margin:top_ie_margin'))} |")
    gold = [g for g in table if g.get('gold:edge_influence_recall') is not None]
    if gold:
        layers = sorted({k.split('_L')[-1] for g in gold for k in g if k.startswith('gold:feature_recall_L')}, key=int)
        lines += ['', f'## Against the exhaustive trace (first = {args.gold_first})', '',
                  '| config | ' + ' | '.join(f'feature recall L{l}' for l in layers) + ' | edge-influence recall | edge fraction | boundary recall | backward ratio | seconds ratio |',
                  '|---|' + '---|' * (len(layers) + 5)]
        for g in gold:
            lines.append(f"| {g['label']} | " + ' | '.join(f(g.get(f'gold:feature_recall_L{l}')) for l in layers) +
                         f" | {f(g.get('gold:edge_influence_recall'))} | {f(g.get('gold:edge_fraction'))} | {f(g.get('gold:boundary_recall'))} | "
                         f"{f(g.get('gold:cost_ratio_local_backward'))} | {f(g.get('gold:cost_ratio_seconds'))} |")
        lines += ['', 'Acceptance target (plan v3): influence recall >= 0.9 with <= 10% of the gold edges.']
    if failures:
        lines += ['', f'{len(failures)} sample/first combinations skipped: see summary.json.']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args):
    ws = Workspace(args.workspace_root)
    sys.path.insert(0, str(ws.project))
    import torch
    torch.set_num_threads(args.threads)
    from sfc_alti.circuit_graph import write_json, digest
    from sfc_alti.model_loader import load_model, encode
    from sfc_alti.train_sae import load_sae
    from sfc_alti.io_utils import canonical_hash
    from sfc_alti.bert_module_graph import forward_gate, reference_states, disable_tf32
    from sfc_alti.concept_circuit import load_causal_targets
    from sfc_alti import adaptive_tracing as A
    disable_tf32()
    out = ws.circuit_base / 'adaptive_trace' / args.run_id
    (out / 'logs').mkdir(parents=True, exist_ok=True)

    def log(x):
        line = time.strftime('%H:%M:%S ') + str(x); print(line, flush=True)
        with open(out / 'logs' / 'run.log', 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')

    manifest = read(ws.base / 'manifest.json')
    cfg = manifest['config'].copy()
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    firsts = sorted(set(args.firsts), reverse=True)
    if any(not 0 <= f <= 11 for f in firsts):
        raise SystemExit('--firsts must be within 0..11')
    layers = list(range(min(firsts), 12))
    cfg.update(device=device, sae_layers=layers, revision=manifest['model']['resolved_revision'])
    completions = {}
    for l in layers:
        path = ws.base / 'checkpoints' / f"layer_{l:02d}_{cfg['sae_hook']}" / 'complete.json'
        if not path.exists():
            raise SystemExit(f'{ws.rel(path)} missing: no SAE for layer {l}')
        c = read(path)
        if c['layer'] != l or c['hook'] != 'attention.output.LayerNorm':
            raise SystemExit(f'SAE mapping mismatch at layer {l}')
        completions[l] = c
    sel_path = ws.base / 'causal_selection.json'
    selection = read(sel_path)
    target_ids = [t['feature_id'] for t in load_causal_targets(selection, 11, 0)]
    configs = [A.TraceConfig(tau_site=args.tau_site, tau_feat=t, k_site=args.k_site, k_feat=args.k_feat,
                             k_feat_site=args.k_feat_site, min_influence=args.min_influence, qk_mode=q)
               for q in args.qk_modes for t in args.tau_feats]
    code = [ws.project / 'sfc_alti' / n for n in ['adaptive_tracing.py', 'bert_module_graph.py', 'bert_module_attribution.py']] + [Path(__file__).resolve()]
    identity = {'run_id': args.run_id, 'role': args.role, 'samples': args.samples, 'tokens': [args.min_tokens, args.max_tokens],
                'firsts': firsts, 'gold_first': args.gold_first, 'configs': [c.as_dict() for c in configs],
                'concept_weight': args.concept_weight, 'concepts': args.concepts, 'references': args.references,
                'reference_min': args.reference_min, 'random_repeats': args.random_repeats, 'norm_rel': args.norm_rel,
                'save_tau': args.save_tau, 'device': device,
                'sae': {l: c['checkpoint_sha256'] for l, c in completions.items()},
                'causal_selection_sha256': digest(sel_path), 'model_weights_sha256': manifest['model']['weights_sha256'],
                'data_partitions_sha256': digest(ws.base / 'data_partitions.json'),
                'code_sha256': {ws.rel(p): digest(p) for p in code}}
    key = canonical_hash(identity)
    if (out / 'config.json').exists():
        if read(out / 'config.json')['identity'] != key:
            raise SystemExit('configuration or code changed: use a fresh --run-id')
    else:
        write_json(out / 'config.json', identity | {'identity': key})
    status = lambda stage, state='running', **kw: write_json(out / 'status.json', {'stage': stage, 'status': state, 'time_unix': time.time(), **kw})
    try:
        status('load')
        model, tokenizer, meta = load_model(cfg)
        assert meta['weights_sha256'] == manifest['model']['weights_sha256'], 'model weights differ from manifest'
        log(f'device={device}; loading SAEs for layers {layers[0]}..11 (read-only, hash checked)')
        saes = {l: load_sae(c, meta, device) for l, c in completions.items()}
        partitions = read(ws.base / 'data_partitions.json')
        rows = pick_rows({'discovery': partitions[args.role]}, tokenizer, args.samples, args.min_tokens, args.max_tokens)
        exclude = {r['sample_id'] for r in rows}
        write_json(out / 'source_manifest.json', {'samples': [{'sample_id': r['sample_id'], 'role': r.get('role'), 'text': r['text']} for r in rows],
                                                  'target_feature_ids': target_ids, 'sae': {l: c.get('best_checkpoint') for l, c in completions.items()}})
        table, failures = [], []
        for si, row in enumerate(rows):
            tag = f's{si:02d}'
            spath = out / 'samples' / f'{tag}.json'
            if spath.exists():
                rec = read(spath)
                if rec.get('identity') == key:
                    table += [flatten_run(fr['first'], r) for fr in rec['firsts'] for r in fr['runs']]
                    failures += rec.get('failures', [])
                    log(f'{tag} cached'); continue
            status('trace', sample=tag)
            batch = encode(tokenizer, row['text'], cfg, device)
            T = int(batch['input_ids'].shape[1])
            try:
                refs, roles = pick_references(partitions, tokenizer, T, exclude, args.references, args.reference_min)
            except RuntimeError as exc:
                failures.append({'sample': tag, 'reason': str(exc)}); log(f'{tag} skipped: {exc}'); continue
            ref_batches = [encode(tokenizer, r['text'], cfg, device) for r in refs]
            sample_rec = {'identity': key, 'sample_id': row['sample_id'], 'tokens': T,
                          'reference_sample_ids': [r['sample_id'] for r in refs], 'reference_roles': roles, 'firsts': [], 'failures': []}
            for first in firsts:
                t_first = time.perf_counter()
                graph, values, grads, gate = forward_gate(model, saes, batch, first)
                if not gate['passed']:
                    raise RuntimeError(f'{tag} first={first}: forward equivalence failed')
                reference = reference_states(model, saes, ref_batches, first, graph.target)
                concepts = A.select_concepts(values, grads, reference, target_ids, 11, 0, args.concept_weight, graph, args.concepts or None)
                if not concepts or sum(abs(c['seed_ie']) for c in concepts) == 0:
                    sample_rec['failures'].append({'sample': tag, 'first': first, 'reason': 'no active Top-K concept with nonzero seed IE at CLS'})
                    log(f'{tag} first={first}: no active concept, skipped'); continue
                metric = A.concept_metric(values, concepts, 11)
                mg = A.metric_gradients(values, metric)
                lower = list(range(first, 11))
                golds = {}
                if first == args.gold_first:
                    for q in args.qk_modes:
                        golds[q] = A.trace(graph, values, reference, mg, concepts, A.TraceConfig.gold(q), row['sample_id'])
                        log(f"{tag} first={first} gold[{q}]: {A.summary(golds[q])['kept_features']} features, "
                            f"{A.summary(golds[q])['kept_edges']} edges, {golds[q]['cost']['seconds']:.1f}s, "
                            f"conservation residual {golds[q]['conservation_residual']:.2e}")
                runs = []
                for c in configs:
                    res = A.trace(graph, values, reference, mg, concepts, c, row['sample_id'])
                    rec = {'summary': A.summary(res)}
                    keep = A.keep_from_trace(res, lower)
                    budget = {l: {p: len(fs) for p, fs in m.items()} for l, m in keep.items()}
                    gold = golds.get(c.qk_mode)
                    keeps = {'traced': keep} | A.baseline_keeps(values, reference, grads, mg, budget, lower, gold,
                                                                seed=si, repeats=args.random_repeats)
                    rec['faithfulness'] = {
                        'errors_clean': A.evaluate_circuits(graph, values, reference, concepts, keeps, lower, None, args.norm_rel),
                        'errors_traced': A.evaluate_circuits(graph, values, reference, concepts, keeps, lower,
                                                             A.errors_from_trace(res, lower), args.norm_rel)}
                    if gold is not None:
                        rec['gold'] = A.compare_to_gold(res, gold)
                    if c.qk_mode == args.qk_modes[0] and abs(c.tau_feat - args.save_tau) < 1e-9 or args.save_all:
                        write_json(out / 'circuits' / tag / f'first{first}' / f'{c.label()}.json',
                                   {'sample_id': row['sample_id'], 'first_layer': first, 'concepts': concepts, 'summary': rec['summary'],
                                    'sites': res['sites'], **A.circuit_records(res, graph, values, mg, reference)})
                    fc = rec['faithfulness']['errors_clean']['circuits']
                    log(f"{tag} first={first} {c.label()}: {rec['summary']['kept_features']} feat, {rec['summary']['kept_edges']} edges, "
                        f"{res['cost']['seconds']:.1f}s | F_C traced {fc['traced']['F_C']} vs concept-IE {fc['top_ie_concept']['F_C']}"
                        + (f" | gold edge recall {rec['gold']['edge_influence_recall']:.3f}" if gold is not None and rec['gold']['edge_influence_recall'] is not None else ''))
                    runs.append(rec)
                    table.append(flatten_run(first, rec))
                gold_recs = {}
                for q, g in golds.items():
                    gk = A.keep_from_trace(g, lower)
                    gold_recs[q] = {'summary': A.summary(g), 'faithfulness_all_influential_features':
                                    A.evaluate_circuits(graph, values, reference, concepts, {'traced': gk}, lower, None, args.norm_rel)}
                sample_rec['firsts'].append({'first': first, 'concepts': concepts, 'gate_passed': True, 'runs': runs, 'gold': gold_recs,
                                             'seconds_total': time.perf_counter() - t_first})
                del graph, values, grads, reference, mg, golds
                gc.collect()
                if device == 'cuda':
                    torch.cuda.empty_cache()
            failures += sample_rec['failures']
            write_json(spath, sample_rec)
        table_agg = aggregate(table)
        write_summary(out, args, table_agg, failures, write_json)
        status('done', 'complete', samples=len(rows))
        log(f'COMPLETE -> {ws.rel(out)}/summary.md')
    except Exception as exc:
        status('failed', 'failed', error=repr(exc))
        write_json(out / 'logs' / f'failure_{time.time_ns()}.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workspace-root', default='.')
    p.add_argument('--run-id', required=True, help='folder under SFC-ALTI/results/circuit/bert_sst2/adaptive_trace/')
    p.add_argument('--role', default='discovery', help='data_partitions role the samples come from')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--min-tokens', type=int, default=6)
    p.add_argument('--max-tokens', type=int, default=16)
    p.add_argument('--firsts', type=int, nargs='+', default=[9, 6, 0])
    p.add_argument('--gold-first', type=int, default=9, help='start layer with an exhaustive trace (-1: none)')
    p.add_argument('--tau-feats', type=float, nargs='+', default=[.5, .8, .9, .95])
    p.add_argument('--tau-site', type=float, default=.98)
    p.add_argument('--k-site', type=int, default=64)
    p.add_argument('--k-feat', type=int, default=8)
    p.add_argument('--k-feat-site', type=int, default=96)
    p.add_argument('--min-influence', type=float, default=1e-4)
    p.add_argument('--qk-modes', nargs='+', choices=['native', 'frozen'], default=['native'])
    p.add_argument('--concept-weight', choices=['grad', 'secant', 'uniform'], default='grad')
    p.add_argument('--concepts', type=int, default=0, help='0 = every active Top-K concept at CLS')
    p.add_argument('--references', type=int, default=16)
    p.add_argument('--reference-min', type=int, default=8)
    p.add_argument('--random-repeats', type=int, default=5)
    p.add_argument('--norm-rel', type=float, default=.1)
    p.add_argument('--save-tau', type=float, default=.9, help='tau_feat whose circuits (nodes/edges) are written')
    p.add_argument('--save-all', action='store_true', help='write nodes/edges of every configuration')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())


if __name__ == '__main__':
    main()
