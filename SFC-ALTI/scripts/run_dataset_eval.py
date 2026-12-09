#!/usr/bin/env python3
"""Dataset-transfer stages around the frozen nine token-attribution methods (Notebook 24).

    python SFC-ALTI/scripts/run_dataset_eval.py --dataset imdb --stage devcheck --run-id devcheck_v1

Every score comes from run_token_test1000.Runner.method_scores (the exact M1-M9 implementations of the
SST-2 confirmatory evaluation: M7 = prefix 0.7 of the tau 0.95 feature-only trace, M3 = real-model IG with
64 nodes, M8 = secant feature paths, M9 = v0 pruned circuit 0.8 / 0.98, ...).  Nothing is tuned here.

Stages
  fo_smoke        step 4: the M7 adaptive feature circuit on the first 2 concept-development rows: frozen
                  exactness, mass balance of every trace transition, prefix-set reproduction; gate file
  devcheck        step 5: M1-M9 on the frozen token-development rows (dev_pool.json, 64 rows), real per-token
                  effects, official Comp/Suff and algebraic checks (all-paths = frozen chain, feature paths =
                  linear frozen chain, real chain = root, M7 prefix reproduction, IG completeness)
  devcheck_report summary.md, checks.json (gate) and round1_methods.csv (read by run_token_test1000's
                  "development vs test" section).  Development numbers select nothing.
  appendix        balanced appendix rows (eval_rows_balanced.json): M1-M9 all recomputed, real effects, official Comp/Suff
  appendix_report main table, H1-H4 (as the main protocol), secondary comparisons, (f), results per gold label

Outputs: results / bert_topk / bert_<dataset>/<sae-set>/token_sources/<run-id>/ (fo_smoke: circuit_graphs/<run-id>/fo_smoke/)
"""
import argparse
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')     # load_model enables deterministic algorithms
import dataset_adapter                                    # noqa: E402

STAGES = ['fo_smoke', 'devcheck', 'devcheck_report', 'appendix', 'appendix_report']
TOL = dict(frozen_exactness=1e-3, chain_identity=1e-3, real_chain_vs_root=1e-3, accounting_rel=1e-3, prefix_token_diff=1e-5)


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def build(args):
    dataset_adapter.activate(args.dataset)
    import numpy as np
    import torch
    import run_token_test1000 as T
    import sfc_concept_ig_workflow as wf
    from sfc_alti.io_utils import read_json, write_json, canonical_hash
    from sfc_alti.model_loader import load_model
    from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path
    from sfc_alti.concept_integrated_gradients import NUMERICS
    from sfc_alti import adaptive_circuit as C
    from sfc_alti import token_sources as TS

    class EvalRunner(T.Runner):
        """Same model / SAE / weights wiring as run_token_test1000.Runner; own rows, identity and outputs."""
        def __init__(self, a):
            self.args = a
            manifest = read_json(T.BASE / 'manifest.json')
            cfg = dict(manifest['config'])
            cfg['activation_floor'] = float(cfg['activation_floor'])
            cfg['revision'] = manifest['model']['resolved_revision']
            cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
            self.cfg = cfg
            self.model, self.tokenizer, self.metadata = load_model(cfg)
            if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
                raise ValueError('frozen classifier differs from the manifest')
            self.set_dir = sae_set_root(T.BASE, a.sae_set)
            self.pipe = self.set_dir / 'concept_pipeline' / a.pipeline_run
            self.completions = {l: read_json(completion_path(T.BASE, cfg, l, a.sae_set)) for l in range(12)}
            self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
            self.weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
            sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
            self.selected, self.matched = [int(f) for f in sel['selected']['11']], [int(f) for f in sel['activation_matched']['11']]
            if [int(f) for f in self.weights['feature_ids']] != self.selected:
                raise ValueError('frozen weights and Layer-11 selection disagree')
            pi = read_json(self.pipe / 'identity.json')
            self.numerics = {**NUMERICS, 'steps': pi['ig_steps'], 'max_steps': pi['ig_max_steps']}
            self.readout = pi['ig_readout']
            self.engine = None
            self.family = 'fo_smoke' if a.stage == 'fo_smoke' else a.stage.replace('_report', '')
            self.out = (self.set_dir / 'circuit_graphs' / a.run_id / 'fo_smoke') if self.family == 'fo_smoke' else self.set_dir / 'token_sources' / a.run_id
            self.out.mkdir(parents=True, exist_ok=True)
            self.rows = self.load_rows()
            identity = dict(kind=self.family, dataset=a.dataset, pipeline_run=a.pipeline_run, model=self.metadata['model_fingerprint'],
                            sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                            weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                            rows=canonical_hash([r['text_hash'] for r in self.rows]), n_rows=len(self.rows),
                            methods=T.METHOD_TABLE, real_ig_nodes=64, tolerances=TOL, delta=T.DELTA, bootstrap=T.REPS)
            path = self.out / 'identity.json'
            if path.exists() and read_json(path) != identity:
                raise SystemExit(f'{path} differs: use a new --run-id')
            write_json(path, identity)

        def load_rows(self):
            base = dataset_adapter.STATE['base']
            if self.family == 'fo_smoke':
                return read_json(self.pipe / 'dev_samples.json')[:2]
            if self.family == 'devcheck':
                rows = read_json(base / 'dev_pool.json')['token_dev']
                write_json(self.out / 'rows.json', dict(rows=rows, source='dev_pool.json token_dev (frozen at prepare)'))
                return rows[:self.args.limit] if self.args.limit else rows
            frozen = {r['sample_id']: r for r in read_json(base / 'eval_rows_balanced.json')['included']}
            rows = dataset_adapter.eval_rows(self.tokenizer, 'balanced')
            for r in rows:
                r['label'] = frozen[r['sample_id']]['label']
            return rows[:self.args.limit] if self.args.limit else rows

        def case(self, row):
            return self.out / 'rows' / row['sample_id'].replace(':', '_')

        # ---------------------------------------------------------- fo_smoke
        def prefix_check(self, fb, m7=None):
            fo = C.Config(name='tau0.95_feature_only', tau_feat=.95, module_nodes=False)
            big = C.trace(fb, fo)
            Ps = C.prefix_sets(fb, big, .7)
            tr = C.trace(fb, fo, {l: Ps['feat'][l] for l in range(fb.L - 1)})
            same = all(sorted(tr['feat'][l]['idx'].tolist()) == sorted(Ps['feat'][l].tolist()) for l in range(fb.L - 1))
            scale = max(1., abs(float(fb.root)))
            acc = max(abs(x['residual']) for t in (big, tr) for x in t['accounting']) / scale
            res = dict(prefix_sets_reproduced=bool(same), accounting_max_rel_residual=float(acc),
                       counts={str(l): int(len(tr['feat'][l]['idx'])) for l in range(fb.L - 1)},
                       trace_seconds=float(big['seconds'] + tr['seconds']))
            if m7 is not None:
                res['token_diff_vs_method_scores'] = float(np.abs(np.asarray(tr['token'].tolist()) - np.asarray(m7)).max())
            return res

        def stage_fo_smoke(self):
            recs = []
            for row in self.rows:
                fb, batch = self.frozen(row['text'])
                rec = dict(sample_id=row['sample_id'], T=fb.T, target_class=fb.target, exactness=fb.exactness()['max'],
                           active_concepts=len(fb.concepts))
                if fb.concepts:
                    t0 = time.time()
                    m, _, _, counts = self.method_scores(['fo_prefix0.7'], fb, None, batch, None)
                    rec['m7_seconds'] = time.time() - t0
                    rec.update(self.prefix_check(fb, m['fo_prefix0.7']))
                    rec['m7_counts'] = counts.get('fo_prefix0.7')
                else:
                    rec['skipped'] = 'no active concept at CLS'
                recs.append(rec)
                say(f"FO_SMOKE {row['sample_id']} T={fb.T} {rec}")
            reasons = []
            for r in recs:
                if r['exactness'] > TOL['frozen_exactness']:
                    reasons.append(f"{r['sample_id']}: frozen exactness {r['exactness']:.1e}")
                if r.get('skipped'):
                    continue
                if not r['prefix_sets_reproduced']:
                    reasons.append(f"{r['sample_id']}: prefix sets not reproduced")
                if r['accounting_max_rel_residual'] > TOL['accounting_rel']:
                    reasons.append(f"{r['sample_id']}: mass balance {r['accounting_max_rel_residual']:.1e}")
                if r['token_diff_vs_method_scores'] > TOL['prefix_token_diff']:
                    reasons.append(f"{r['sample_id']}: M7 not reproduced ({r['token_diff_vs_method_scores']:.1e})")
            if all(r.get('skipped') for r in recs):
                reasons.append('no smoke row has an active concept')
            write_json(self.out / 'summary.json', dict(passed=not reasons, reasons=reasons, rows=recs, tolerances=TOL))
            say(f"FO_SMOKE {'PASSED' if not reasons else 'FAILED: ' + '; '.join(reasons)}")

        # ---------------------------------------------------------- devcheck / appendix rows
        def stage_rows(self, with_checks):
            a = self.args
            ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
            for n, row in enumerate(self.rows, 1):
                case = self.case(row)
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
                        rec = self.score_row(row, n, with_checks)
                        write_json(spath, rec)
                    ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official')
                    write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev)))
                except Exception:
                    write_json(self.out / 'logs' / f"failure_{self.family}_{row['sample_id'].replace(':', '_')}.json",
                               dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                    raise
                write_json(self.out / 'progress.json', dict(completed=n, expected=len(self.rows), last=row['sample_id']))
                say(f"{self.family.upper()} {n}/{len(self.rows)} {row['sample_id']} T={rec['T']} {time.time() - t0:.1f}s")
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            say(f'{self.family.upper()}_COMPLETE')

        def score_row(self, row, n, with_checks):
            """stage_test1000's per-row computation with every method recomputed (keys = all nine)."""
            a = self.args
            fb, batch = self.frozen(row['text'])
            fb_m, _ = self.frozen(row['text'], root='margin')
            ids = batch['input_ids'][0].tolist()
            if fb.forward_error > a.exactness_tolerance:
                raise RuntimeError(f'frozen forward differs from the model ({fb.forward_error:.2e})')
            rec = dict(sample_id=row['sample_id'], input_ids=ids, T=fb.T, target_class=fb.target, root=float(fb.root),
                       active_concepts=len(fb.concepts), gold_label=row.get('label'), recomputed=list(T.ALL9))
            if fb.concepts:
                base = TS.baseline_x0(fb, self.tokenizer)
                m, sec, extra, counts = self.method_scores(T.ALL9, fb, fb_m, batch, base)
                t1 = time.time(); rec['real_effects'] = TS.real_effects(fb, self.tokenizer); sec['real_effects'] = time.time() - t1
            else:
                rec['skipped'] = 'no active concept at CLS'
                m, sec, extra, counts = self.method_scores(['graph_total_margin', 'original_alti'], fb, fb_m, batch, None)
                for k in T.ALL9:
                    m.setdefault(k, [0.] * fb.T)
                rec['real_effects'] = None
            if with_checks:
                chk = dict(frozen_exactness=float(fb.exactness()['max']), forward_error=float(fb.forward_error),
                           lengths_ok=all(len(v) == fb.T for v in m.values()),
                           finite=bool(all(np.isfinite(np.asarray(v)).all() for v in m.values())))
                chk['graph_total_margin_vs_chain_frozen_residual'] = float(np.abs(np.asarray(m['graph_total_margin']) - TS.gxi(fb_m).cpu().numpy()).max())
                if fb.concepts:
                    chk['graph_total_vs_chain_frozen_residual'] = float(np.abs(np.asarray(m['graph_total']) - TS.gxi(fb).cpu().numpy()).max())
                    chk['feature_paths_vs_chain_frozen_linear'] = float(np.abs(np.asarray(m['graph_feature_paths']) - TS.gxi(fb, mode='linear').cpu().numpy()).max())
                    with torch.no_grad():
                        chk['real_chain_vs_root'] = abs(float(TS.chain_root(fb, fb.x0, attn=True, gates=True, ln='live')) - float(fb.root))
                    if n <= a.repro_rows:
                        chk['m7'] = self.prefix_check(fb, m['fo_prefix0.7'])
                rec['checks'] = chk
            rec.update(methods={k: {'scores': s} for k, s in m.items()}, seconds=sec, extra=extra, layer_counts=counts)
            rec['checksum'] = canonical_hash(rec['methods'])
            return rec

        def stage_devcheck(self):
            self.stage_rows(True)

        def stage_appendix(self):
            self.stage_rows(False)

        # ---------------------------------------------------------- reports
        def records(self):
            recs, missing = [], 0
            for row in self.rows:
                case = self.case(row)
                if not (case / 'official_metrics.json').exists():
                    missing += 1; continue
                recs.append(dict(row=row, metrics=read_json(case / 'official_metrics.json')['evaluation']['metrics'],
                                 scores=read_json(case / 'scores.json')))
            return recs, missing

        def tables(self, recs, lines, hypotheses):
            fmt = lambda v, k=4: '—' if v is None else f'{v:.{k}f}'
            ci = lambda r, k: f"{fmt(r[k])} [{fmt(r[k + '_ci_low'])}, {fmt(r[k + '_ci_high'])}]"
            N = len(recs)
            vals = {m: {k: np.array([r['metrics'][m][k] for r in recs]) for k in ('comp', 'suff')} for m in T.ALL9}
            refs = ('original_alti', 'sfc_concept_ig', 'graph_total_margin')
            trows = []
            for m in T.ALL9:
                r = dict(id=T.M[m], method=m, description=next(b for a_, b, _, _ in T.METHOD_TABLE if a_ == T.M[m]), N=N)
                for kind in ('comp', 'suff'):
                    own = T.boot(vals[m][kind]); r.update({kind: own['mean'], f'{kind}_ci_low': own['ci_low'], f'{kind}_ci_high': own['ci_high']})
                    for ref in refs:
                        if ref != m:
                            d = T.boot(vals[m][kind] - vals[ref][kind])
                            r.update({f'd_{kind}_vs_{ref}': d['mean'], f'd_{kind}_vs_{ref}_ci_low': d['ci_low'], f'd_{kind}_vs_{ref}_ci_high': d['ci_high']})
                s = [x['scores']['seconds'][m] for x in recs if m in x['scores'].get('seconds', {})]
                r['seconds_per_row'] = float(np.mean(s)) if s else None
                trows.append(r)
            wf.csv_write(self.out / 'report' / 'main_table.csv', trows)
            lines += [f'## Main table ({N} rows; paired bootstrap 95% CI, {T.REPS:,} resamples)', '',
                      '| # | method | Comp [95% CI] | Suff [95% CI] | ΔComp vs M1 | ΔSuff vs M1 | ΔComp vs M2 | ΔSuff vs M2 | ΔComp vs M4 | ΔSuff vs M4 | s / row |',
                      '|---|---|---|---|---|---|---|---|---|---|---:|']
            cell = lambda r, k: '—' if r.get(k) is None else ci(r, k)
            for r in trows:
                lines.append(f"| {r['id']} | {r['description']} | {ci(r, 'comp')} | {ci(r, 'suff')} | "
                             + ' | '.join(cell(r, f'd_{k}_vs_{ref}') for ref in refs for k in ('comp', 'suff'))
                             + f" | {fmt(r['seconds_per_row'], 2)} |")
            hrows = []
            for h, x, y, desc in T.HYP:
                ds, dc = T.boot(vals[x]['suff'] - vals[y]['suff']), T.boot(vals[x]['comp'] - vals[y]['comp'])
                hrows.append(dict(hypothesis=h, comparison=desc, a=T.M[x], b=T.M[y], d_suff=ds['mean'], d_suff_ci_low=ds['ci_low'],
                                  d_suff_ci_high=ds['ci_high'], p_raw=ds['p_less'], d_comp=dc['mean'], d_comp_ci_low=dc['ci_low'],
                                  d_comp_ci_high=dc['ci_high'], non_inferior=dc['ci_low'] > -T.DELTA))
            for hr, pa in zip(hrows, T.holm([hr['p_raw'] for hr in hrows])):
                hr.update(p_holm=pa, suff_superior=pa < .05)
                hr['holds'] = hr['suff_superior'] and hr['non_inferior']
            wf.csv_write(self.out / 'report' / 'hypotheses.csv', hrows)
            lines += ['', f'## H1-H4 ({hypotheses}; Suff: one-sided paired bootstrap, Holm; Comp non-inferiority: lower 95% CI bound of ΔComp > −{T.DELTA})', '',
                      '| H | comparison | ΔSuff [95% CI] | p raw | p Holm | Suff lower | ΔComp [95% CI] | non-inferior | holds |', '|---|---|---|---:|---:|---|---|---|---|']
            for hr in hrows:
                lines.append(f"| {hr['hypothesis']} | {hr['comparison']} | {fmt(hr['d_suff'])} [{fmt(hr['d_suff_ci_low'])}, {fmt(hr['d_suff_ci_high'])}] | "
                             f"{hr['p_raw']:.4f} | {hr['p_holm']:.4f} | {'yes' if hr['suff_superior'] else 'no'} | "
                             f"{fmt(hr['d_comp'])} [{fmt(hr['d_comp_ci_low'])}, {fmt(hr['d_comp_ci_high'])}] | {'yes' if hr['non_inferior'] else 'no'} | "
                             f"**{'yes' if hr['holds'] else 'no'}** |")
            lines += ['', '## Secondary comparisons (uncorrected, descriptive)', '', '| comparison | ΔComp [95% CI] | ΔSuff [95% CI] |', '|---|---|---|']
            for x, y, desc in T.SECONDARY:
                dc, ds = T.boot(vals[x]['comp'] - vals[y]['comp']), T.boot(vals[x]['suff'] - vals[y]['suff'])
                lines.append(f"| {desc} | {fmt(dc['mean'])} [{fmt(dc['ci_low'])}, {fmt(dc['ci_high'])}] | {fmt(ds['mean'])} [{fmt(ds['ci_low'])}, {fmt(ds['ci_high'])}] |")
            sp = {m: {k: [] for k in ('mask', 'delete')} for m in T.ALL9}
            for x in recs:
                eff = x['scores'].get('real_effects')
                if eff:
                    for m in T.ALL9:
                        for k in ('mask', 'delete'):
                            s = TS.spearman_content(x['scores']['methods'][m]['scores'], eff[k])
                            if s is not None:
                                sp[m][k].append(s)
            lines += ['', '## Rank correlation with real per-token effects (mean Spearman, content tokens)', '',
                      '| # | method | vs real [MASK] replacement | vs real deletion |', '|---|---|---:|---:|']
            lines += [f"| {T.M[m]} | {m} | {fmt(float(np.mean(sp[m]['mask'])) if sp[m]['mask'] else None, 3)} | "
                      f"{fmt(float(np.mean(sp[m]['delete'])) if sp[m]['delete'] else None, 3)} |" for m in T.ALL9]
            return trows, hrows, vals

        def stage_devcheck_report(self):
            recs, missing = self.records()
            rep = self.out / 'report'; rep.mkdir(exist_ok=True)
            lines = [f'# {self.args.dataset.upper()} development check ({len(recs)} of {len(self.rows)} rows; sanity only)', '',
                     'Methods: exactly the nine methods of the SST-2 confirmatory evaluation (run_token_test1000.method_scores).',
                     'These numbers select nothing: no method, threshold or setting is chosen from them.', '']
            reasons = []
            if missing:
                reasons.append(f'{missing} rows not evaluated')
            # ---- algebraic / implementation checks
            agg = {}
            for x in recs:
                c = x['scores'].get('checks', {})
                for k, v in c.items():
                    if k == 'm7':
                        agg.setdefault('m7_prefix_sets_reproduced', []).append(v['prefix_sets_reproduced'])
                        agg.setdefault('m7_accounting_max_rel_residual', []).append(v['accounting_max_rel_residual'])
                        agg.setdefault('m7_token_diff_vs_method_scores', []).append(v['token_diff_vs_method_scores'])
                    else:
                        agg.setdefault(k, []).append(v)
            limits = {'frozen_exactness': TOL['frozen_exactness'], 'graph_total_vs_chain_frozen_residual': TOL['chain_identity'],
                      'feature_paths_vs_chain_frozen_linear': TOL['chain_identity'], 'graph_total_margin_vs_chain_frozen_residual': TOL['chain_identity'],
                      'real_chain_vs_root': TOL['real_chain_vs_root'], 'm7_accounting_max_rel_residual': TOL['accounting_rel'],
                      'm7_token_diff_vs_method_scores': TOL['prefix_token_diff']}
            crow = []
            for k, v in agg.items():
                if all(isinstance(e, bool) for e in v):
                    ok = all(v); val = f'{sum(v)}/{len(v)} true'
                else:
                    mx = float(np.max(v)); ok = k not in limits or mx <= limits[k]; val = f'max {mx:.2e}'
                    if k == 'forward_error':
                        ok = mx <= self.args.exactness_tolerance
                crow.append(dict(check=k, value=val, limit=limits.get(k, 'all true' if isinstance(v[0], bool) else None), passed=ok))
                if not ok:
                    reasons.append(f'{k}: {val}')
            ig = [x['scores']['extra'].get('real_ig_completeness_abs_error') for x in recs if x['scores'].get('extra')]
            ig = [e for e in ig if e is not None]
            evaluated = all(set(T.ALL9) <= set(x['metrics']) for x in recs)
            if not evaluated:
                reasons.append('a method is missing from the official evaluation')
            lines += ['## Implementation checks', '', '| check | value | limit | passed |', '|---|---|---|---|']
            lines += [f"| {c['check']} | {c['value']} | {c['limit']} | {'yes' if c['passed'] else '**NO**'} |" for c in crow]
            if ig:
                lines += ['', f'M3 completeness |Σ − ΔR| (max / mean / median, reported only): {max(ig):.4f} / {np.mean(ig):.4f} / {np.median(ig):.4f}']
            lines += [f"Rows without an active concept: {sum(1 for x in recs if x['scores'].get('skipped'))}", '']
            if recs:
                trows, _, _ = self.tables(recs, lines, 'development rows; informative only, not a test')
                import csv
                with (rep / 'round1_methods.csv').open('w', newline='') as f:     # run_token_test1000 dev-vs-test section
                    w = csv.DictWriter(f, fieldnames=['method', 'comp', 'suff', 'N'])
                    w.writeheader()
                    for r in trows:
                        w.writerow(dict(method=T.DEV_KEY[r['method']], comp=r['comp'], suff=r['suff'], N=r['N']))
            write_json(rep / 'checks.json', dict(passed=not reasons, reasons=reasons, checks=crow, n_rows=len(recs), tolerances=TOL))
            lines += ['', f"**Check {'PASSED' if not reasons else 'FAILED'}**" + ('' if not reasons else ': ' + '; '.join(reasons))]
            (rep / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            say(f"DEVCHECK {'PASSED' if not reasons else 'FAILED: ' + '; '.join(reasons)}  -> {rep / 'summary.md'}")

        def stage_appendix_report(self):
            recs, missing = self.records()
            rep = self.out / 'report'; rep.mkdir(exist_ok=True)
            base = dataset_adapter.STATE['base']
            ev = read_json(base / 'eval_rows_balanced.json')
            lines = [f'# Appendix: label-balanced {self.args.dataset.upper()} test rows ({len(recs)} rows)', '',
                     ev['description'] + f"; considered {ev['considered']}, included {ev['n_included']}, skipped {ev['n_skipped']}, "
                     f"gold labels {ev['gold_label_counts']}.", 'All nine methods recomputed on these rows with the frozen settings; '
                     'H1-H4 as pre-registered for the main protocol (this appendix is secondary).',
                     f'Missing rows: {missing}.', '']
            if recs:
                self.tables(recs, lines, 'appendix')
                fmt = lambda v: f'{v:.4f}'
                lines += ['', '## By gold label (descriptive means)', '', '| # | Comp label 0 | Comp label 1 | Suff label 0 | Suff label 1 |', '|---|---:|---:|---:|---:|']
                for m in T.ALL9:
                    by = {l: [x for x in recs if x['row']['label'] == l] for l in (0, 1)}
                    mean = lambda l, k: fmt(float(np.mean([x['metrics'][m][k] for x in by[l]]))) if by[l] else '—'
                    lines.append(f"| {T.M[m]} | {mean(0, 'comp')} | {mean(1, 'comp')} | {mean(0, 'suff')} | {mean(1, 'suff')} |")
                pred = [x['scores']['target_class'] for x in recs]
                lines += ['', f"Predicted classes: 0 = {pred.count(0)}, 1 = {pred.count(1)}; accuracy on these rows "
                          f"{np.mean([p == x['row']['label'] for p, x in zip(pred, recs)]):.4f}."]
            (rep / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            say(f"APPENDIX REPORT -> {rep / 'summary.md'}")

    return EvalRunner


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--dataset', required=True)
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--run-id', required=True)
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--limit', type=int, default=0, help='first N rows only (smoke)')
    p.add_argument('--repro-rows', type=int, default=8, help='devcheck: rows with the M7 prefix-reproduction check')
    p.add_argument('--batch', type=int, default=256, help='v0 VJP batch (engineering only)')
    p.add_argument('--v0-counts', action='store_true')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    Runner = build(args)
    from sfc_alti.io_utils import read_json, write_json
    runner = Runner(args)
    if not args.stage.endswith('_report'):
        import fcntl
        lock = open(runner.out / '.writer.lock', 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f'another process is already writing {runner.out}')
    status_path = runner.out / 'status.json'
    status = read_json(status_path) if status_path.exists() else {}
    began = time.time()
    status[args.stage] = {'state': 'running', 'started_unix': began}
    write_json(status_path, status)
    say(f'===== stage {args.stage} =====')
    try:
        getattr(runner, f'stage_{args.stage}')()
    except BaseException as exc:
        status[args.stage].update(state='failed', error=f'{type(exc).__name__}: {exc}', seconds=time.time() - began)
        write_json(status_path, status)
        write_json(runner.out / 'logs' / f'failure_{args.stage}_{int(began)}.json', dict(stage=args.stage, traceback=traceback.format_exc()))
        raise
    status[args.stage].update(state='complete', seconds=time.time() - began)
    write_json(status_path, status)


if __name__ == '__main__':
    main()
