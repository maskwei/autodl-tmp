#!/usr/bin/env python3
"""Generalisation check of last week's seven SST-2 methods on another dataset (IMDB), Notebook 24 phase 1.

    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage devcheck
    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage devcheck_report
    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage report

The seven methods are exactly those of the two SST-2 formal evaluations (no new method, no tuning):
  M1 original_alti                 official ALTI ('ours' of attributions.py; official_comp_suff.official_scores)
  M2 sfc_concept_ig                Concept IG, L11 Top-32 concepts, class-conditional causal weights
  M3 sfc_concept_ig_unweighted     same 32 concepts, all coefficients 1            (concept_integrated_gradients.py:183-184)
  M4 matched_feature_concept_ig    32 activation-matched features, coefficients 1  (same lines)
  M5 graph_total                   frozen graph, all paths (attribution_graph.total_frozen_token_scores)
  M6 graph_feature_paths           frozen graph, feature paths (replacement_token_scores)
  M7 graph_circuit                 v0 pruned circuit, node threshold 0.8, edge threshold 0.98 (run_circuit_graph defaults)
On the test rows the scores come from the pipeline stages themselves (ALTI baseline, concept_pipeline formal,
circuit_graphs tokens); this script only computes the development check and assembles the report.

Stages
  devcheck         the seven methods on the 64 frozen token-development rows (dev_pool.json), with the same calls
                   as the pipeline stages, official Comp/Suff, implementation checks
  devcheck_report  summary.md + checks.json (gate: zero method failures, every method evaluated, frozen = real,
                   all paths = frozen chain, feature paths = linear frozen chain, recomputation reproduces the scores)
  report           main table (Comp, Suff, deltas vs M1 / M2, paired bootstrap 95% CI, 10,000 resamples), the
                   pre-registered checks V1-V5, final N / skipped rows, SST-2 side by side (same bootstrap on the
                   saved SST-2 per-sample results, read only), seconds per row; gate file report/complete.json
Outputs: results / bert_topk / bert_<dataset> / <set> / seven_methods / {devcheck_v1, report}/
"""
import argparse
import csv
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dataset_adapter                                    # noqa: E402

M = {'original_alti': 'M1', 'sfc_concept_ig': 'M2', 'sfc_concept_ig_unweighted': 'M3', 'matched_feature_concept_ig': 'M4',
     'graph_total': 'M5', 'graph_feature_paths': 'M6', 'graph_circuit': 'M7'}
DESC = {'M1': 'original ALTI', 'M2': 'causally weighted Concept IG', 'M3': 'unweighted Concept IG (same 32 concepts)',
        'M4': 'activation-matched features Concept IG', 'M5': 'frozen graph, all paths', 'M6': 'frozen graph, feature paths',
        'M7': 'v0 pruned circuit (0.8 / 0.98)'}
SEVEN = list(M)
CIG = ['sfc_concept_ig', 'sfc_concept_ig_unweighted', 'matched_feature_concept_ig']
GRAPH = ['graph_total', 'graph_feature_paths', 'graph_circuit']
REPS, SEED = 10000, 42
TOL = dict(frozen_exactness=1e-3, chain_identity=1e-3, real_chain_vs_root=1e-3, recompute=1e-5)
# Pre-registered checks (written before the run).  kind 'both': Comp higher AND Suff lower, both CIs excluding 0;
# 'suff': Suff lower with CI excluding 0 (Comp reported); 'describe': descriptive only.
CHECKS = [('V1', 'sfc_concept_ig', 'original_alti', 'both', 'causally weighted Concept IG better than ALTI on Comp and Suff'),
          ('V2a', 'sfc_concept_ig', 'sfc_concept_ig_unweighted', 'both', 'causal weights needed (M2 vs M3)'),
          ('V2b', 'sfc_concept_ig', 'matched_feature_concept_ig', 'both', 'causal selection needed (M2 vs M4)'),
          ('V3a', 'graph_total', 'original_alti', 'both', 'graph attribution better than ALTI (M5 vs M1)'),
          ('V3b', 'graph_feature_paths', 'original_alti', 'both', 'graph attribution better than ALTI (M6 vs M1)'),
          ('V3c', 'graph_circuit', 'original_alti', 'both', 'graph attribution better than ALTI (M7 vs M1)'),
          ('V4', 'graph_feature_paths', 'graph_total', 'suff', 'feature paths: lower Suff than all paths (M6 vs M5)'),
          ('V5a', 'graph_total', 'sfc_concept_ig', 'describe', 'graph vs Concept IG (M5 vs M2), descriptive'),
          ('V5b', 'graph_feature_paths', 'sfc_concept_ig', 'describe', 'graph vs Concept IG (M6 vs M2), descriptive'),
          ('V5c', 'graph_circuit', 'sfc_concept_ig', 'describe', 'graph vs Concept IG (M7 vs M2), descriptive')]
PREREG = ['## Pre-registered checks (written before the run; not changed afterwards)', '',
          f'Every check: ΔComp and ΔSuff (a − b) with paired bootstrap 95% CIs ({REPS:,} resamples, seed {SEED}); direction compared with SST-2.',
          '- V1: M2 vs M1 — causally weighted Concept IG better than ALTI on both Comp and Suff.',
          '- V2: M2 vs M3 and M2 vs M4 — causal weights and causal selection are both needed.',
          '- V3: M5, M6, M7 each vs M1 — graph attribution better than ALTI.',
          '- V4: M6 vs M5 — feature paths have lower Suff than all paths (SST-2 0.0196 vs 0.0379, not tested before).',
          '- V5: M5, M6, M7 each vs M2 — graph attribution vs Concept IG (descriptive).',
          '"holds" = the claimed direction with the 95% CI excluding 0 (both metrics for V1-V3, Suff for V4). Comp higher / Suff lower is better.', '']
SST2_EXPECTED = {'original_alti': (.2826, .0499), 'sfc_concept_ig': (.3352, .0329), 'sfc_concept_ig_unweighted': (.0888, .1935),
                 'matched_feature_concept_ig': (.1448, .1467), 'graph_total': (.3568, .0379), 'graph_feature_paths': (.3573, .0196),
                 'graph_circuit': (.3256, .0317)}


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def boot(x):
    import numpy as np
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    means = np.empty(REPS)
    for s in range(0, REPS, 1000):
        idx = rng.integers(0, len(x), (min(1000, REPS - s), len(x)))
        means[s:s + len(idx)] = x[idx].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(means, .025)), hi=float(np.quantile(means, .975)))


def load_metrics(rows, alti_dir, pipe, graph, prefix, read_json):
    """Per-row Comp/Suff of the seven methods from the saved pipeline outputs (paired on the same rows)."""
    align = read_json(alti_dir / 'sample_alignment.json')
    pos = {r['sample_id']: i for i, r in enumerate(align['included'])}
    old = read_json(alti_dir / 'per_sample_metrics.json')
    out, missing, secs = {}, [], {m: [] for m in SEVEN}
    for row in rows:
        sd = f"sample_{row['original_index']:05d}"
        ig, tk = pipe / 'concept_ig' / 'formal' / sd / 'official_metrics.json', graph / 'tokens' / sd / 'official_metrics.json'
        if row['sample_id'] not in pos or not ig.exists() or not tk.exists():
            missing.append(row['sample_id']); continue
        j = pos[row['sample_id']]
        rec = {'original_alti': {k: old['ours'][k]['per_sample'][j] for k in ('comp', 'suff')}}
        igm, tkm = read_json(ig)['evaluation']['metrics'], read_json(tk)['evaluation']['metrics']
        rec.update({m: {k: igm[m][k] for k in ('comp', 'suff')} for m in CIG})
        rec.update({m: {k: tkm[m][k] for k in ('comp', 'suff')} for m in GRAPH})
        out[row['sample_id']] = rec
        for m in CIG:
            p = pipe / 'concept_ig' / 'formal' / sd / f'{m}.json'
            if p.exists():
                secs[m].append(read_json(p)['result']['runtime_seconds'])
        a = alti_dir / 'attributions' / f'{sd}.json'
        if a.exists():
            t = read_json(a)['methods']['original_alti'].get('runtime_seconds')
            if t is not None:
                secs['original_alti'].append(t)
    return out, missing, secs


def comparisons(vals):
    import numpy as np
    res = {}
    for name, a, b, kind, desc in CHECKS:
        dc, ds = boot(np.asarray(vals[a]['comp']) - np.asarray(vals[b]['comp'])), boot(np.asarray(vals[a]['suff']) - np.asarray(vals[b]['suff']))
        comp_better, suff_better = dc['lo'] > 0, ds['hi'] < 0
        holds = (comp_better and suff_better) if kind == 'both' else suff_better if kind == 'suff' else None
        res[name] = dict(check=name, a=M[a], b=M[b], kind=kind, description=desc, d_comp=dc['mean'], d_comp_lo=dc['lo'], d_comp_hi=dc['hi'],
                         d_suff=ds['mean'], d_suff_lo=ds['lo'], d_suff_hi=ds['hi'], comp_sig=dc['lo'] > 0 or dc['hi'] < 0,
                         suff_sig=ds['lo'] > 0 or ds['hi'] < 0, holds=holds)
    return res


def main_table(vals, secs):
    import numpy as np
    rows = []
    for m in SEVEN:
        r = dict(id=M[m], method=m, description=DESC[M[m]], N=len(vals[m]['comp']))
        for k in ('comp', 'suff'):
            o = boot(vals[m][k]); r.update({k: o['mean'], f'{k}_lo': o['lo'], f'{k}_hi': o['hi']})
            for ref in ('original_alti', 'sfc_concept_ig'):
                if ref != m:
                    d = boot(np.asarray(vals[m][k]) - np.asarray(vals[ref][k]))
                    r.update({f'd_{k}_vs_{M[ref]}': d['mean'], f'd_{k}_vs_{M[ref]}_lo': d['lo'], f'd_{k}_vs_{M[ref]}_hi': d['hi']})
        r['seconds_per_row'] = float(np.mean(secs[m])) if secs.get(m) else None
        rows.append(r)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def build(args):
    dataset_adapter.activate(args.dataset)
    import numpy as np
    import torch
    import run_token_test1000 as T
    import sfc_concept_ig_workflow as wf
    from official_comp_suff import official_scores
    from sfc_alti.io_utils import read_json, write_json, canonical_hash
    from sfc_alti.model_loader import load_model
    from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path
    from sfc_alti.concept_integrated_gradients import NUMERICS
    from sfc_alti import attribution_graph as A
    from sfc_alti import token_sources as TS
    from sfc_alti import dataset_profile as P

    class Runner(T.Runner):
        """Model / SAE / weights / Concept IG wiring of run_token_test1000.Runner (frozen(), concept_ig()); own rows and outputs."""
        def __init__(self, a, load=True):
            self.args = a
            base = dataset_adapter.STATE['base']
            manifest = read_json(base / 'manifest.json')
            cfg = dict(manifest['config'])
            cfg['activation_floor'] = float(cfg['activation_floor'])
            cfg['revision'] = manifest['model']['resolved_revision']
            cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
            self.cfg, self.manifest = cfg, manifest
            self.set_dir = sae_set_root(base, a.sae_set)
            self.pipe = self.set_dir / 'concept_pipeline' / a.pipeline_run
            self.graph = self.set_dir / 'circuit_graphs' / a.graph_run
            self.root_out = self.set_dir / 'seven_methods'
            self.out = self.root_out / (a.dev_run if a.stage.startswith('devcheck') else 'report')
            self.out.mkdir(parents=True, exist_ok=True)
            self.engine = None
            if not load:
                return
            self.model, self.tokenizer, self.metadata = load_model(cfg)
            if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
                raise ValueError('frozen classifier differs from the manifest')
            self.completions = {l: read_json(completion_path(base, cfg, l, a.sae_set)) for l in range(12)}
            self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
            self.weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
            sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
            self.selected, self.matched = [int(f) for f in sel['selected']['11']], [int(f) for f in sel['activation_matched']['11']]
            if [int(f) for f in self.weights['feature_ids']] != self.selected:
                raise ValueError('frozen weights and Layer-11 selection disagree')
            pi = read_json(self.pipe / 'identity.json')
            self.numerics = {**NUMERICS, 'steps': pi['ig_steps'], 'max_steps': pi['ig_max_steps']}
            self.readout = pi['ig_readout']
            gi = read_json(self.graph / 'identity.json')
            self.node_t, self.edge_t = gi['token_node_threshold'], gi['edge_threshold']
            self.rows = read_json(base / 'dev_pool.json')['token_dev']
            if a.limit:
                self.rows = self.rows[:a.limit]
            identity = dict(kind='seven_methods_devcheck', dataset=a.dataset, model=self.metadata['model_fingerprint'],
                            sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                            weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                            concept_ig=dict(readout=self.readout, numerics=self.numerics), circuit=dict(node=self.node_t, edge=self.edge_t),
                            rows=canonical_hash([r['text_hash'] for r in self.rows]), methods=SEVEN, tolerances=TOL)
            path = self.out / 'identity.json'
            if path.exists() and read_json(path) != identity:
                raise SystemExit(f'{path} differs: use a new --dev-run')
            write_json(path, identity)

        # ------------------------------------------------------------ development check
        def scores(self, fb, batch, ids):
            m, fail, sec, ig = {}, {}, {}, {}

            def timed(k, fn):
                t0 = time.time()
                try:
                    m[k] = [float(v) for v in fn()]
                except Exception as exc:
                    fail[k] = f'{type(exc).__name__}: {exc}'
                sec[k] = time.time() - t0
            timed('original_alti', lambda: official_scores(self.model, batch, self.cfg['alti_root'])[0].tolist())
            for name in CIG:
                def cig(name=name):
                    r = self.concept_ig().attribute(ids, fb.target, name)
                    ig[name] = {k: r[k] for k in ('ig_steps', 'completeness_abs_error', 'completeness_tolerance', 'all_zero_attribution', 'endpoint_difference')}
                    return r['scores']
                timed(name, cig)
            # exactly run_circuit_graph.stage_tokens
            timed('graph_total', lambda: A.total_frozen_token_scores(fb).tolist())
            if fb.concepts is not None and not fb.concepts:
                m['graph_feature_paths'] = [0.] * fb.T
                m['graph_circuit'] = [0.] * fb.T
            else:
                timed('graph_feature_paths', lambda: A.replacement_token_scores(fb).tolist())

                def circuit():
                    g = A.build_graph(fb, self.args.batch)
                    keep, _ = A.prune(g, A.influence(g), self.node_t, self.edge_t)
                    return A.replacement_token_scores(fb, keep).tolist()
                timed('graph_circuit', circuit)
            return m, fail, sec, ig

        def stage_devcheck(self):
            ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
            for n, row in enumerate(self.rows, 1):
                case = self.out / 'rows' / row['sample_id'].replace(':', '_')
                mpath = case / 'official_metrics.json'
                if mpath.exists():
                    continue
                t0 = time.time()
                try:
                    spath = case / 'scores.json'
                    if spath.exists():
                        rec = read_json(spath)
                        if rec['checksum'] != canonical_hash(rec['methods']):
                            raise ValueError(f'score cache corrupted: {spath}')
                    else:
                        fb, batch = self.frozen(row['text'])
                        ids = batch['input_ids'][0].tolist()
                        m, fail, sec, ig = self.scores(fb, batch, ids)
                        chk = dict(frozen_exactness=float(fb.exactness()['max']), forward_error=float(fb.forward_error),
                                   lengths_ok=all(len(v) == fb.T for v in m.values()),
                                   finite=bool(all(np.isfinite(np.asarray(v)).all() for v in m.values())))
                        if 'graph_total' in m:
                            chk['graph_total_vs_chain_frozen_residual'] = float(np.abs(np.asarray(m['graph_total']) - TS.gxi(fb).cpu().numpy()).max())
                        if fb.concepts:
                            if 'graph_feature_paths' in m:
                                chk['feature_paths_vs_chain_frozen_linear'] = float(np.abs(np.asarray(m['graph_feature_paths']) - TS.gxi(fb, mode='linear').cpu().numpy()).max())
                            with torch.no_grad():
                                chk['real_chain_vs_root'] = abs(float(TS.chain_root(fb, fb.x0, attn=True, gates=True, ln='live')) - float(fb.root))
                            if n <= self.args.repro_rows and not fail:
                                m2, f2, _, _ = self.scores(fb, batch, ids)
                                chk['recompute_max_diff'] = max(float(np.abs(np.asarray(m[k]) - np.asarray(m2[k])).max()) for k in m if k in m2)
                                chk['recompute_failures'] = len(f2)
                        rec = dict(sample_id=row['sample_id'], input_ids=ids, T=fb.T, target_class=fb.target, gold_label=row['label'],
                                   active_concepts=len(fb.concepts), failures=fail, seconds=sec, ig=ig, checks=chk,
                                   methods={k: {'scores': v} for k, v in m.items()})
                        rec['checksum'] = canonical_hash(rec['methods'])
                        write_json(spath, rec)
                    ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official') if rec['methods'] else None
                    write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev)))
                except Exception:
                    write_json(self.out / 'logs' / f"failure_devcheck_{row['sample_id'].replace(':', '_')}.json",
                               dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                    raise
                write_json(self.out / 'progress.json', dict(completed=n, expected=len(self.rows), last=row['sample_id']))
                say(f"DEVCHECK {n}/{len(self.rows)} {row['sample_id']} T={rec['T']} failures {list(rec['failures']) or 'none'} {time.time() - t0:.1f}s")
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            say('DEVCHECK_COMPLETE')

        def stage_devcheck_report(self):
            rep = self.out / 'report'; rep.mkdir(exist_ok=True)
            recs, missing, reasons = [], 0, []
            for row in self.rows:
                case = self.out / 'rows' / row['sample_id'].replace(':', '_')
                if not (case / 'official_metrics.json').exists():
                    missing += 1; continue
                recs.append(dict(row=row, scores=read_json(case / 'scores.json'), ev=read_json(case / 'official_metrics.json')['evaluation']))
            if missing:
                reasons.append(f'{missing} rows not evaluated')
            nfail = sum(len(x['scores']['failures']) for x in recs)
            if nfail:
                reasons.append(f'{nfail} method failures: ' + '; '.join(f"{x['row']['sample_id']} {k}: {v[:120]}" for x in recs for k, v in x['scores']['failures'].items())[:600])
            if any(x['ev'] is None or set(SEVEN) - set(x['ev']['metrics']) for x in recs):
                reasons.append('a method is missing from the official evaluation')
            limits = {'frozen_exactness': TOL['frozen_exactness'], 'forward_error': self.args.exactness_tolerance,
                      'graph_total_vs_chain_frozen_residual': TOL['chain_identity'], 'feature_paths_vs_chain_frozen_linear': TOL['chain_identity'],
                      'real_chain_vs_root': TOL['real_chain_vs_root'], 'recompute_max_diff': TOL['recompute'], 'recompute_failures': 0}
            agg = {}
            for x in recs:
                for k, v in x['scores']['checks'].items():
                    agg.setdefault(k, []).append(v)
            crow = []
            for k, v in agg.items():
                if all(isinstance(e, bool) for e in v):
                    ok, val = all(v), f'{sum(v)}/{len(v)} true'
                else:
                    mx = float(np.max(v)); ok = mx <= limits.get(k, float('inf')); val = f'max {mx:.2e}'
                crow.append(dict(check=k, value=val, limit=limits.get(k, 'all true'), passed=ok))
                if not ok:
                    reasons.append(f'{k}: {val}')
            fmt = lambda v, k=4: '—' if v is None else f'{v:.{k}f}'
            lines = [f'# {self.args.dataset.upper()} development check: seven methods ({len(recs)} of {len(self.rows)} token-development rows)', '',
                     'Sanity check only: same calls as the pipeline stages; these numbers select nothing.', '',
                     '## Implementation checks', '', '| check | value | limit | passed |', '|---|---|---|---|']
            lines += [f"| {c['check']} | {c['value']} | {c['limit']} | {'yes' if c['passed'] else '**NO**'} |" for c in crow]
            lines += ['', f'Method failures: {nfail} (gate requires 0).  Rows without an active concept: {sum(1 for x in recs if not x["scores"]["active_concepts"])}.']
            for name in CIG:
                e = [x['scores']['ig'][name] for x in recs if name in x['scores']['ig']]
                if e:
                    lines.append(f"- {M[name]} {name}: IG completeness |Σ − Δ| max {max(i['completeness_abs_error'] for i in e):.2e} "
                                 f"(tolerance median {np.median([i['completeness_tolerance'] for i in e]):.2e}); all-zero {sum(i['all_zero_attribution'] for i in e)}; "
                                 f"median IG nodes {np.median([i['ig_steps'] for i in e]):.0f}")
            good = [x for x in recs if x['ev'] and not set(SEVEN) - set(x['ev']['metrics'])]
            if good:
                vals = {m: {k: [x['ev']['metrics'][m][k] for x in good] for k in ('comp', 'suff')} for m in SEVEN}
                lines += ['', f'## Comp / Suff on the development rows ({len(good)} rows; informative)', '', '| # | method | Comp | Suff | s / row |', '|---|---|---:|---:|---:|']
                for m in SEVEN:
                    s = [x['scores']['seconds'][m] for x in good if m in x['scores']['seconds']]
                    lines.append(f"| {M[m]} | {DESC[M[m]]} | {fmt(float(np.mean(vals[m]['comp'])))} | {fmt(float(np.mean(vals[m]['suff'])))} | {fmt(float(np.mean(s)) if s else None, 2)} |")
            write_json(rep / 'checks.json', dict(passed=not reasons, reasons=reasons, checks=crow, n_rows=len(recs), method_failures=nfail, tolerances=TOL))
            lines += ['', f"**Check {'PASSED' if not reasons else 'FAILED'}**" + ('' if not reasons else ': ' + '; '.join(reasons))]
            (rep / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            say(f"DEVCHECK {'PASSED' if not reasons else 'FAILED: ' + '; '.join(reasons)} -> {rep / 'summary.md'}")

        # ------------------------------------------------------------ final report
        def stage_report(self):
            base = dataset_adapter.STATE['base']
            ev = read_json(base / 'eval_rows_official.json')
            rows = ev['included']
            alti = P.alti_dir(self.args.dataset, 'official', ROOT)
            om, missing, secs = load_metrics(rows, alti, self.pipe, self.graph, f'bert_{self.args.dataset}', read_json)
            ids = [r['sample_id'] for r in rows if r['sample_id'] in om]
            vals = {m: {k: [om[s][m][k] for s in ids] for k in ('comp', 'suff')} for m in SEVEN}
            # ---- SST-2, read only, same bootstrap
            sb = ROOT / 'results' / 'bert' / 'bert_sst2' / 'official_protocol' / 'first_1000_test' / 'all'
            sset = ROOT / 'results' / 'bert_topk' / 'bert_sst2' / self.args.sae_set
            s_rows = [dict(sample_id=r['sample_id'], original_index=r['dataset_index']) for r in read_json(sb / 'sample_alignment.json')['included']]
            som, smiss, ssecs = load_metrics(s_rows, sb, sset / 'concept_pipeline' / 'v1', sset / 'circuit_graphs' / 'v1', 'bert_sst2', read_json)
            sids = [r['sample_id'] for r in s_rows if r['sample_id'] in som]
            svals = {m: {k: [som[s][m][k] for s in sids] for k in ('comp', 'suff')} for m in SEVEN}
            sst_check = {m: (round(float(np.mean(svals[m]['comp'])), 4), round(float(np.mean(svals[m]['suff'])), 4)) for m in SEVEN} if sids else {}
            sst_match = all(abs(sst_check[m][0] - SST2_EXPECTED[m][0]) < 6e-5 and abs(sst_check[m][1] - SST2_EXPECTED[m][1]) < 6e-5 for m in SEVEN) if sids else False
            D = self.args.dataset.upper()
            fmt = lambda v, k=4: '—' if v is None else f'{v:.{k}f}'
            ci = lambda r, k: f"{fmt(r[k])} [{fmt(r[k + '_lo'])}, {fmt(r[k + '_hi'])}]"
            prot = read_json(alti / 'summary.json') if (alti / 'summary.json').exists() else {}
            lines = [f'# {D}: generalisation of the seven SST-2 methods ({self.args.sae_set})', ''] + PREREG + [
                '## Data', '',
                f"{ev['description']}.", f"Considered {ev['considered']} rows, skipped {ev['n_skipped']} (> 200 tokens), **final N = {len(ids)}** "
                f"(evaluated rows of all seven methods; missing: {len(missing)}).",
                f"Gold labels of the evaluated rows: {ev['gold_label_counts']} (the HF IMDB test split is ordered by label, so the official "
                f"first-1000 protocol contains only label-0 reviews); predicted classes: {prot.get('predicted_class_counts', '—')}.",
                f'Same rows, same model, same target (original prediction) for every method; official ALTI evaluator (bins 1/5/10/20/50 %, five drops / 6).', '']
            if not ids:
                (self.out / 'summary.md').write_text('\n'.join(lines + ['No evaluated rows.']), encoding='utf-8')
                write_json(self.out / 'complete.json', dict(passed=False, reasons=['no evaluated rows']))
                return
            trows = main_table(vals, secs)
            write_csv(self.out / 'main_table.csv', trows)
            lines += [f'## Main table ({D}, N = {len(ids)}; paired bootstrap 95% CI, {REPS:,} resamples)', '',
                      '| # | method | Comp [95% CI] | Suff [95% CI] | ΔComp vs M1 | ΔSuff vs M1 | ΔComp vs M2 | ΔSuff vs M2 | s / row |', '|---|---|---|---|---|---|---|---|---:|']
            cell = lambda r, k: '—' if k not in r else ci(r, k)
            for r in trows:
                lines.append(f"| {r['id']} | {r['description']} | {ci(r, 'comp')} | {ci(r, 'suff')} | {cell(r, 'd_comp_vs_M1')} | {cell(r, 'd_suff_vs_M1')} | "
                             f"{cell(r, 'd_comp_vs_M2')} | {cell(r, 'd_suff_vs_M2')} | {fmt(r['seconds_per_row'], 2) if r['seconds_per_row'] is not None else 'not recorded'} |")
            res, sres = comparisons(vals), (comparisons(svals) if sids else {})
            vrows = []
            sign = lambda x: '+' if x > 0 else '−'
            for name, a, b, kind, desc in CHECKS:
                r, s = res[name], sres.get(name)
                same = s is not None and (r['d_comp'] > 0) == (s['d_comp'] > 0) and (r['d_suff'] > 0) == (s['d_suff'] > 0)
                vrows.append(dict(r, sst2_d_comp=s and s['d_comp'], sst2_d_comp_lo=s and s['d_comp_lo'], sst2_d_comp_hi=s and s['d_comp_hi'],
                                  sst2_d_suff=s and s['d_suff'], sst2_d_suff_lo=s and s['d_suff_lo'], sst2_d_suff_hi=s and s['d_suff_hi'],
                                  sst2_holds=s and s['holds'], same_direction_as_sst2=same))
            write_csv(self.out / 'checks_v1_v5.csv', vrows)
            yn = lambda v: '—' if v is None else ('**yes**' if v else 'no')
            lines += ['', f'## V1–V5 (a − b; {D} and SST-2 with the same bootstrap)', '',
                      f'| check | comparison | {D} ΔComp [95% CI] | {D} ΔSuff [95% CI] | {D} holds | SST-2 ΔComp [95% CI] | SST-2 ΔSuff [95% CI] | SST-2 holds | same direction |',
                      '|---|---|---|---|---|---|---|---|---|']
            for v in vrows:
                sc = '—' if v['sst2_d_comp'] is None else f"{fmt(v['sst2_d_comp'])} [{fmt(v['sst2_d_comp_lo'])}, {fmt(v['sst2_d_comp_hi'])}]"
                ss = '—' if v['sst2_d_suff'] is None else f"{fmt(v['sst2_d_suff'])} [{fmt(v['sst2_d_suff_lo'])}, {fmt(v['sst2_d_suff_hi'])}]"
                lines.append(f"| {v['check']} | {v['a']} vs {v['b']}: {v['description']} | {fmt(v['d_comp'])} [{fmt(v['d_comp_lo'])}, {fmt(v['d_comp_hi'])}] | "
                             f"{fmt(v['d_suff'])} [{fmt(v['d_suff_lo'])}, {fmt(v['d_suff_hi'])}] | {yn(v['holds'])} | {sc} | {ss} | {yn(v['sst2_holds'])} | "
                             f"{'yes' if v['same_direction_as_sst2'] else '**no**'} (Comp {sign(v['d_comp'])}, Suff {sign(v['d_suff'])}) |")
            lines += ['', '## SST-2 vs ' + D + ' side by side', '',
                      f'| # | method | SST-2 Comp | {D} Comp | SST-2 Suff | {D} Suff |', '|---|---|---:|---:|---:|---:|']
            smt = {r['id']: r for r in main_table(svals, ssecs)} if sids else {}
            for r in trows:
                s = smt.get(r['id'])
                lines.append(f"| {r['id']} | {r['description']} | {ci(s, 'comp') if s else '—'} | {ci(r, 'comp')} | {ci(s, 'suff') if s else '—'} | {ci(r, 'suff')} |")
            lines += ['', f"SST-2 rows: N = {len(sids)} (missing {len(smiss)}); recomputed means reproduce last week's table: "
                          f"{'yes' if sst_match else 'NO: ' + str(sst_check)}."]
            tested = [v for v in vrows if v['kind'] != 'describe']
            rep_ok = [v['check'] for v in tested if v['holds'] and v['sst2_holds']]
            rep_no = [v['check'] for v in tested if v['sst2_holds'] and not v['holds']]
            new = [v['check'] for v in tested if v['holds'] and not v['sst2_holds']]
            lines += ['', f"**Summary**: reproduced on {D} (holds on both): {', '.join(rep_ok) or 'none'}; held on SST-2 but not on {D}: "
                          f"{', '.join(rep_no) or 'none'}" + (f"; holds on {D} only: {', '.join(new)}" if new else '') + '.']
            (self.out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            reasons = [f'{len(missing)} evaluation rows missing for some method'] if missing else []
            write_json(self.out / 'complete.json', dict(passed=not reasons, reasons=reasons, N=len(ids), skipped=ev['n_skipped'],
                                                        sst2_reproduced=sst_match, reproduced=rep_ok, not_reproduced=rep_no))
            say(f"REPORT -> {self.out / 'summary.md'} (N = {len(ids)}, missing {len(missing)})")
            print('\n'.join(lines))

    return Runner


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--dataset', required=True)
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--graph-run', default='v1')
    p.add_argument('--dev-run', default='devcheck_v1')
    p.add_argument('--stage', choices=['devcheck', 'devcheck_report', 'report'], required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--repro-rows', type=int, default=8, help='devcheck: rows whose seven scores are recomputed and compared')
    p.add_argument('--batch', type=int, default=256, help='v0 VJP batch (engineering only)')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    a = p.parse_args()
    Runner = build(a)
    from sfc_alti.io_utils import read_json, write_json
    runner = Runner(a, load=a.stage != 'report')
    if a.stage == 'devcheck':
        import fcntl
        lock = open(runner.out / '.writer.lock', 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f'another process is already writing {runner.out}')
    status_path = runner.out / 'status.json'
    status = read_json(status_path) if status_path.exists() else {}
    began = time.time()
    status[a.stage] = {'state': 'running', 'started_unix': began}
    write_json(status_path, status)
    say(f'===== stage {a.stage} =====')
    try:
        getattr(runner, f'stage_{a.stage}')()
    except BaseException as exc:
        status[a.stage].update(state='failed', error=f'{type(exc).__name__}: {exc}', seconds=time.time() - began)
        write_json(status_path, status)
        write_json(runner.out / 'logs' / f'failure_{a.stage}_{int(began)}.json', dict(stage=a.stage, traceback=traceback.format_exc()))
        raise
    status[a.stage].update(state='complete', seconds=time.time() - began)
    write_json(status_path, status)


if __name__ == '__main__':
    main()
