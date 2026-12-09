#!/usr/bin/env python3
"""QK path: do input tokens that act by changing attention allocation make the SAE feature-path attributions more
faithful?  SST-2, Notebook 26.  New run; nothing existing is modified or overwritten (existing results are read only).

Methods (sfc_alti/qk_path_attribution.py; every base method x {concept root, margin root} -> 18 methods):
  base       OV only, every attention pattern frozen = the existing method, recomputed (M6 / M5 / IFP-16)
  base+QK    patterns live through the stop-gradient trick (forward value = frozen graph), total = OV + QK
  QK-only    total - base (descriptive: is the QK term alone informative?)
  M6  frozen graph, feature paths       (gamma 0, m 1; = attribution_graph.replacement_token_scores)
  M5  frozen graph, all paths           (gamma 1, m 1; = attribution_graph.total_frozen_token_scores)
  IFP integrated feature path, m = 16, zero baseline, midpoint (Idea 4 confirmatory setting; = IFP.ifp_scores)

Stages (each resumable: per-row caches)
  sanity     token-development rows (token_sources/<dev-source-rows>/rows.json): C1 forward value (live = frozen, frozen =
             real at the freezing point), C2 OV reproduces M6 / M5 / IFP, C3 single-layer QK = pattern-gradient route,
             C4 stop-gradient gradient = live-softmax gradient = finite difference (float64 copy), C5 finite / lengths /
             [CLS] [SEP], C6 interaction share (descriptive); then the official evaluator end to end on the same rows
             and the time per row.  Gate: sanity/passed.json.  STOP and review before the next stages.
  mechanism  token-development rows: real-model removal of every content token (x0 row -> 0) with attention live vs
             pinned to the clean patterns (real QK effect), per layer; agreement of the predicted OV / QK / total with
             the real effects; layer / head / query-key / feature-level decomposition; attention change of the top-QK
             tokens.  Descriptive (mechanism), no Comp / Suff.
  test       GLUE SST-2 test first 1000 (<= max_length; exactly the rows of the existing tables): 18 methods, official
             Comp / Suff, reproduction checks against the saved M5 / M6 (Stage A), M4 = M5 margin (test1000_final) and
             IFP-16 (idea4_ifp_v1 held-out) scores where they exist.
  report     main table, pre-registered tests (PREREG), descriptive comparisons, checks, timing, mechanism summary.

Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (default qk_path_v1)
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import run_token_test1000 as T                # noqa: E402  (rows, frozen graphs, weights, saved metrics: reused unchanged)
import sfc_concept_ig_workflow as wf          # noqa: E402  (official evaluator adapter, unchanged)
import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash                  # noqa: E402
from sfc_alti.model_loader import load_model, encode                                 # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path            # noqa: E402
from sfc_alti import attribution_graph as A                                          # noqa: E402
from sfc_alti import integrated_feature_path as IFP                                  # noqa: E402
from sfc_alti import qk_path_attribution as Q                                        # noqa: E402

STAGES = ['sanity', 'mechanism', 'test', 'report']
CODE = ['scripts/run_qk_path.py', 'sfc_alti/qk_path_attribution.py', 'sfc_alti/integrated_feature_path.py', 'sfc_alti/attribution_graph.py',
        'scripts/run_token_test1000.py', 'scripts/sfc_concept_ig_workflow.py', 'scripts/official_comp_suff.py']
SEED = 20261127
REPS = 10000
ALPHA = .05
ROOTS = ('concept', 'margin')
BASES = {'M6': dict(gamma=0., m=1, desc='frozen graph, feature paths (graph_feature_paths)'),
         'M5': dict(gamma=1., m=1, desc='frozen graph, all paths (graph_total)'),
         'IFP': dict(gamma=0., m=16, desc='integrated feature path, m = 16, zero baseline, midpoint (Idea-4 confirmatory setting)')}
KIND_DESC = {'ov': 'OV only (existing method, recomputed)', 'total': '+QK (OV + QK)', 'qk': 'QK term only'}
TOL = dict(value=1e-3, live_value=1e-6, reproduce=1e-5, pattern_gradient=1e-4, trick_vs_live=1e-6, finite_difference=1e-4, saved=1e-5)


def key(base, kind, root):
    return {'ov': f'{base}__{root}', 'total': f'{base}_QK__{root}', 'qk': f'QKonly_{base}__{root}'}[kind]


METHODS = [key(b, k, r) for r in ROOTS for b in BASES for k in ('ov', 'total', 'qk')]
HYP = [(f'H{i + 1}', key(b, 'total', r), key(b, 'ov', r), f'{b}+QK vs {b} ({r} root)')
       for i, (r, b) in enumerate((r, b) for r in ROOTS for b in BASES)]
PREREG = ['## Pre-registered tests (fixed 2026-11-27, before any test-set row of this run was computed)', '',
          'Rows: GLUE SST-2 test first 1000 within max_length (the rows of the existing tables; the base methods were evaluated '
          'there before, the +QK methods were not).  Evaluator: official ALTI Comp / Suff, unchanged.  No parameter of the +QK '
          'methods is tuned: total = OV + QK with weight 1; the IFP setting is the Idea-4 confirmatory one.', '',
          f'H1-H6 (main tests): for every base in {{M6, M5, IFP}} and every root in {{concept, margin}}: base+QK has HIGHER Comp '
          f'AND LOWER Suff than base.  Paired bootstrap ({REPS:,} resamples, seed {SEED}) of the per-row differences; one-sided '
          f'p for each metric, p(H) = max(p_Comp, p_Suff) (intersection-union test); Holm over the six tests at {ALPHA}.', '',
          'Verdict per H: **supported** (Holm-adjusted p < .05); **one metric only** (one 95% CI excludes 0 in the predicted '
          'direction, the other does not); **not supported**; **worse** (both CIs exclude 0 in the wrong direction).', '',
          'Descriptive (no correction): QK-only vs base; base+QK vs M1 (ALTI) and vs M2 (Concept IG) from the saved per-row '
          'metrics; concept vs margin root of every +QK method.  Mechanism stage (development rows): agreement of OV / QK / '
          'total with the real-model removal effects (attention live vs pinned).', '']


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def rid(row):
    return row['sample_id'].replace(':', '_')


def boot(x):
    """Paired bootstrap of per-row values: mean, 95% CI, one-sided p_greater (mean > 0) and p_less (mean < 0), add-one."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    means = np.empty(REPS)
    for s in range(0, REPS, 1000):
        idx = rng.integers(0, len(x), (min(1000, REPS - s), len(x)))
        means[s:s + len(idx)] = x[idx].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(means, .025)), hi=float(np.quantile(means, .975)),
                p_greater=float((np.sum(means <= 0) + 1) / (REPS + 1)), p_less=float((np.sum(means >= 0) + 1) / (REPS + 1)))


def fmt(v, n=4):
    return '—' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{n}f}'


def sci(v):
    return '—' if v is None else f'{v:.2e}'


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def l1(v):
    return float(np.abs(np.asarray(v, float)).sum())


class Runner(T.Runner):
    """Model / SAE / weight wiring of run_token_test1000.Runner (test_rows(), frozen(), old_metrics() reused); own outputs."""

    def __init__(self, args, load=True):
        self.args = args
        manifest = read_json(T.BASE / 'manifest.json')
        cfg = dict(manifest['config'])
        cfg['activation_floor'] = float(cfg['activation_floor'])
        cfg['revision'] = manifest['model']['resolved_revision']
        cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        self.cfg = cfg
        self.set_dir = sae_set_root(T.BASE, args.sae_set)
        self.pipe = self.set_dir / 'concept_pipeline' / args.pipeline_run
        self.stage_a = self.set_dir / 'circuit_graphs' / args.stage_a_run
        self.out = self.set_dir / 'token_sources' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.engine = None
        if not load:
            return
        self.model, self.tokenizer, self.metadata = load_model(cfg)
        if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
            raise ValueError('frozen classifier differs from the manifest')
        self.completions = {l: read_json(completion_path(T.BASE, cfg, l, args.sae_set)) for l in range(12)}
        self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
        self.weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
        sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
        self.selected, self.matched = [int(f) for f in sel['selected']['11']], [int(f) for f in sel['activation_matched']['11']]
        if [int(f) for f in self.weights['feature_ids']] != self.selected:
            raise ValueError('frozen weights and Layer-11 selection disagree')
        identity = dict(kind='qk_path', stage_a_run=args.stage_a_run, pipeline_run=args.pipeline_run, dev_source_rows=args.dev_source_rows,
                        model=self.metadata['model_fingerprint'], sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                        bases=BASES, methods=METHODS, hypotheses=HYP, bootstrap=REPS, seed=SEED, tolerances=TOL,
                        exactness_tolerance=args.exactness_tolerance)
        identity = json.loads(json.dumps(identity))      # tuples -> lists, as read back from identity.json (re-runs compare equal)
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs: use a new --run-id')
        write_json(path, identity)
        self.id_hash = canonical_hash(identity)

    # ------------------------------------------------------------------ rows / frozen graphs
    def dev_rows(self):
        return read_json(self.set_dir / 'token_sources' / self.args.dev_source_rows / 'rows.json')['rows']

    def graphs(self, row):
        fb, batch = self.frozen(row['text'])
        fb_m, _ = self.frozen(row['text'], root='margin')
        for f in (fb, fb_m):
            if f.forward_error > self.args.exactness_tolerance:
                raise RuntimeError(f"frozen forward differs from the model ({f.forward_error:.2e}) for {row['sample_id']}")
        return fb, fb_m, batch

    def base_x0(self, f, spec):
        return torch.zeros_like(f.x0) if spec['m'] == 1 else IFP.baseline_x0(f, self.tokenizer, 'zero')

    # ------------------------------------------------------------------ the 18 methods of one row
    def compute(self, fb, fb_m):
        methods, extra = {}, {}
        cuda = torch.cuda.is_available() and self.cfg['device'] == 'cuda'
        for root, f in (('concept', fb), ('margin', fb_m)):
            for b, spec in BASES.items():
                tag = f'{b}__{root}'
                if root == 'concept' and not f.concepts:            # as the existing tables: concept-rooted scores 0, row kept
                    for k in ('ov', 'total', 'qk'):
                        methods[key(b, k, root)] = [0.] * f.T
                    extra[tag] = dict(skipped='no active concept at CLS')
                    continue
                base = self.base_x0(f, spec)
                if cuda:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                res = Q.path_scores(f, base, spec['m'], spec['gamma'], 'midpoint', root, chunk=self.args.alpha_chunk,
                                    check_tol=self.args.exactness_tolerance)
                if cuda:
                    torch.cuda.synchronize()
                sc = res['scores']
                for k in ('ov', 'total', 'qk'):
                    methods[key(b, k, root)] = [float(v) for v in sc[k].tolist()]
                inf = dict(res['info'], seconds=time.time() - t0, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
                           qk_share=l1(sc['qk'][1:-1]) / max(1e-30, l1(sc['ov'][1:-1]) + l1(sc['qk'][1:-1])))
                if spec['m'] > 1:                                   # completeness w.r.t. the real model (diagnostic)
                    rr = IFP.real_roots(f, base, root)
                    r1, r0 = rr['preact'] if root == 'concept' else rr['margin']
                    inf.update(real_delta=r1 - r0, completeness_gap_ov=float(sc['ov'].sum()) - (r1 - r0),
                               completeness_gap_total=float(sc['total'].sum()) - (r1 - r0))
                extra[tag] = inf
        return methods, extra

    def reproduce_checks(self, fb, fb_m, methods):
        """OV scores (m = 1) vs the existing functions, every row (cheap)."""
        out = {}
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root == 'concept' and not f.concepts:
                continue
            for b, fn in (('M6', A.replacement_token_scores), ('M5', A.total_frozen_token_scores)):
                ref = fn(f).double().cpu().numpy()
                out[f'{b}__{root}'] = float(np.abs(np.asarray(methods[key(b, 'ov', root)]) - ref).max()) / max(1., float(np.abs(ref).max()))
        return out

    def saved_references(self, row):
        """Saved scores of the existing runs for this test row (where they exist): {method key: (scores, source)}."""
        refs = {}
        if ':official_test:' not in row['sample_id']:      # dev rows also carry original_index (validation index)
            return refs
        sd = T.sample_dir(row)
        p = self.stage_a / 'tokens' / sd / 'scores.json'
        if p.exists():
            sc = read_json(p)
            refs['M6__concept'] = (sc['methods']['graph_feature_paths']['scores'], 'circuit_graphs/tokens graph_feature_paths')
            refs['M5__concept'] = (sc['methods']['graph_total']['scores'], 'circuit_graphs/tokens graph_total')
            refs['_stage_a'] = (sc['input_ids'], sc['target_class'])
        p = self.set_dir / 'token_sources' / 'test1000_final' / 'rows' / sd / 'scores.json'
        if p.exists():
            m = read_json(p)['methods']
            if 'graph_total_margin' in m:
                refs['M5__margin'] = (m['graph_total_margin']['scores'], 'test1000_final graph_total_margin (M4)')
        for root in ROOTS:
            p = self.set_dir / 'token_sources' / 'idea4_ifp_v1' / 'heldout' / 'rows' / rid(row) / 'scores' / f'IFP__{root}__m16__zero__midpoint.json'
            if p.exists():
                refs[f'IFP__{root}'] = (read_json(p)['scores'], 'idea4_ifp_v1 heldout IFP-16')
        return refs

    def record(self, row):
        fb, fb_m, batch = self.graphs(row)
        ids = batch['input_ids'][0].tolist()
        refs = self.saved_references(row)
        if '_stage_a' in refs and (refs['_stage_a'][0] != ids or refs['_stage_a'][1] != fb.target):
            raise ValueError(f"input ids / target differ from the existing tables for {row['sample_id']}")
        methods, extra = self.compute(fb, fb_m)
        checks = dict(frozen_exactness=float(fb.exactness()['max']), forward_error=max(float(fb.forward_error), float(fb_m.forward_error)),
                      lengths_ok=all(len(v) == fb.T for v in methods.values()),
                      finite=bool(all(np.isfinite(np.asarray(v)).all() for v in methods.values())),
                      max_value_error=max([e.get('max_value_error', 0.) for e in extra.values()]),
                      max_live_value_diff=max([e.get('max_live_value_diff', 0.) for e in extra.values()]),
                      reproduce=self.reproduce_checks(fb, fb_m, methods),
                      saved={k: dict(max_abs_diff=float(np.abs(np.asarray(methods[k]) - np.asarray(v)).max()), source=s)
                             for k, (v, s) in refs.items() if not k.startswith('_') and (fb.concepts or k.endswith('margin'))})
        rec = dict(sample_id=row['sample_id'], identity=self.id_hash, input_ids=ids, T=fb.T, target_class=fb.target,
                   active_concepts=len(fb.concepts), methods={k: {'scores': v} for k, v in methods.items()}, extra=extra, checks=checks)
        rec['checksum'] = canonical_hash(rec['methods'])
        return rec, (fb, fb_m, batch)

    def process_rows(self, rows, set_name, holder=None):
        """Scores (cached) + official Comp / Suff (cached), one directory per row, resumable."""
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        for n, row in enumerate(rows, 1):
            case = self.out / set_name / 'rows' / rid(row)
            mpath = case / 'official_metrics.json'
            if mpath.exists():
                continue
            t0 = time.time()
            try:
                spath = case / 'scores.json'
                if spath.exists():
                    rec = read_json(spath)
                    if rec['identity'] != self.id_hash or rec['checksum'] != canonical_hash(rec['methods']):
                        raise ValueError(f'score cache does not match this run / is corrupted: {spath}')
                else:
                    rec, _ = self.record(row)
                    write_json(spath, rec)
                te = time.time()
                ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official')
                write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev), evaluation_seconds=time.time() - te))
            except Exception:
                write_json(self.out / 'logs' / f"failure_{set_name}_{rid(row)}.json", dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(self.out / f'progress_{set_name}.json', dict(completed=n, expected=len(rows), last=row['sample_id']))
            if n == 1 or n % 10 == 0 or n == len(rows):
                say(f"{set_name.upper()} {n}/{len(rows)} {row['sample_id']} T={rec['T']} {time.time() - t0:.1f}s")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        say(f'{set_name.upper()}_COMPLETE')

    def collect(self, set_name, rows):
        recs, missing = [], []
        for row in rows:
            case = self.out / set_name / 'rows' / rid(row)
            if not (case / 'official_metrics.json').exists():
                missing.append(row['sample_id']); continue
            recs.append(dict(row=row, scores=read_json(case / 'scores.json'), ev=read_json(case / 'official_metrics.json')))
        return recs, missing

    # ------------------------------------------------------------------ sanity
    def stage_sanity(self):
        a = self.args
        d = self.out / 'sanity'
        rows = self.dev_rows()[:a.sanity_rows]
        res = dict(rows=[r['sample_id'] for r in rows], c3=[], c4=[], c6=[], c2_ifp=[])
        for i, row in enumerate(rows):
            spath = d / 'rows' / rid(row) / 'scores.json'
            if spath.exists():
                rec = read_json(spath); fb = None
            else:
                rec, (fb, fb_m, _) = self.record(row)
                write_json(spath, rec)
            if i >= max(a.pg_rows, a.fd_rows):
                continue
            cpath = d / 'checks' / f'{rid(row)}.json'
            if cpath.exists():
                c = read_json(cpath)
            else:
                if fb is None:
                    fb, fb_m, _ = self.graphs(row)
                c = self.deep_checks(row, fb, fb_m, rec, i)
                write_json(cpath, c)
            for k in ('c2_ifp', 'c3', 'c4', 'c6'):
                res[k] += c.get(k, [])
        self.process_rows(rows, 'sanity')
        recs, missing = self.collect('sanity', rows)
        ch = [x['scores']['checks'] for x in recs]
        res['c1'] = dict(max_value_error=max(c['max_value_error'] for c in ch), max_live_value_diff=max(c['max_live_value_diff'] for c in ch),
                         frozen_exactness=max(c['frozen_exactness'] for c in ch), forward_error=max(c['forward_error'] for c in ch))
        res['c2'] = dict(max_relative_diff=max((v for c in ch for v in c['reproduce'].values()), default=None))
        res['c5'] = dict(finite=all(c['finite'] for c in ch), lengths=all(c['lengths_ok'] for c in ch),
                         ifp_cls_sep_zero=all(abs(x['scores']['methods'][key('IFP', k, r)]['scores'][j]) == 0.
                                              for x in recs for k in ('ov', 'total') for r in ROOTS for j in (0, -1)))
        res['timing'] = self.timing(recs)
        P = dict(c1=res['c1']['max_value_error'] <= TOL['value'] and res['c1']['max_live_value_diff'] <= TOL['live_value']
                 and res['c1']['frozen_exactness'] <= a.exactness_tolerance,
                 c2=res['c2']['max_relative_diff'] is not None and res['c2']['max_relative_diff'] <= TOL['reproduce']
                 and all(c['max_relative_diff'] <= TOL['reproduce'] for c in res['c2_ifp']),
                 c3=bool(res['c3']) and all(c['relative_error'] <= TOL['pattern_gradient'] for c in res['c3']),
                 c4=bool(res['c4']) and all(c['trick_vs_live'] <= TOL['trick_vs_live'] and c['best_relative_error'] <= TOL['finite_difference'] for c in res['c4']),
                 c5=res['c5']['finite'] and res['c5']['lengths'] and res['c5']['ifp_cls_sep_zero'],
                 evaluator=not missing)
        res['passed_by_check'], res['passed'] = P, all(P.values())
        write_json(d / 'summary.json', res)
        md = self.sanity_markdown(res)
        (d / 'sanity_summary.md').write_text(md, encoding='utf-8')
        print(md)
        if res['passed']:
            write_json(d / 'passed.json', dict(passed=True, identity=self.id_hash, written_unix=time.time()))
        else:
            (d / 'passed.json').unlink(missing_ok=True)
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'}: review sanity/sanity_summary.md before the mechanism / test stages")

    def deep_checks(self, row, fb, fb_m, rec, i):
        a = self.args
        out = dict(c2_ifp=[], c3=[], c4=[], c6=[])
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root == 'concept' and not f.concepts:
                continue
            if i < a.pg_rows:
                # C2 (IFP): OV of the IFP-16 chain = IFP.ifp_scores
                b = IFP.baseline_x0(f, self.tokenizer, 'zero')
                s, _ = IFP.ifp_scores(f, b, 16, 0., 'midpoint', root, self.args.alpha_chunk)
                mine = np.asarray(rec['methods'][key('IFP', 'ov', root)]['scores'])
                out['c2_ifp'].append(dict(sample_id=row['sample_id'], root=root,
                                          max_relative_diff=float(np.abs(mine - s.double().numpy()).max()) / max(1., float(s.abs().max()))))
                # C3: single-layer QK, gamma 1, vs the pattern-gradient route;  C6: interaction share (gamma 0 and 1)
                GP = A.pattern_gradients(f)
                for g in (0., 1.):
                    sc = Q.path_scores(f, torch.zeros_like(f.x0), 1, g, 'midpoint', root, variants=Q.layer_variants(f.L), chunk=1)['scores']
                    inter = sc['qk'] - sum(sc[f'qk_layer{l}'] for l in range(f.L))
                    out['c6'].append(dict(sample_id=row['sample_id'], root=root, gamma=g,
                                          interaction_share=l1(inter) / max(1e-30, l1(sc['qk']))))
                    if g == 1.:
                        # qk_layer = (gradient with layer l live) - (OV gradient) in float32: its rounding error scales with the
                        # SCORES, not with the (possibly tiny) QK term, so the error is relative to max |score|
                        scale = max(1e-12, float(sc['ov'].abs().max()), float(sc['total'].abs().max()))
                        for l in range(f.L):
                            ref = Q.qk_layer_via_pattern_gradient(f, l, root, GP)
                            diff = float((sc[f'qk_layer{l}'] - ref).abs().max())
                            out['c3'].append(dict(sample_id=row['sample_id'], root=root, layer=l, relative_error=diff / scale,
                                                  relative_to_qk_layer=diff / max(1e-12, float(ref.abs().max())), qk_layer_l1=l1(ref)))
        if i < a.fd_rows:
            out['c4'] = self.gradient_check(row)
        return out

    def gradient_check(self, row):
        """C4: float64 copy; stop-gradient gradient vs the gradient of the live-softmax chain, and the directional
        derivative of the live-softmax chain (central differences, best eps) vs autograd, random content direction."""
        model = copy.deepcopy(self.model).to(torch.float64)
        saes = {l: copy.deepcopy(s).to(torch.float64) for l, s in self.saes.items()}
        batch = encode(self.tokenizer, row['text'], self.cfg, self.cfg['device'])
        with torch.no_grad():
            target = int(self.model(**batch).logits.argmax(-1))
        cases = []
        for root in ROOTS:
            concepts = list(zip(self.selected, self.weights['coefficients'][str(target)])) if root == 'concept' else None
            f = A.FrozenBert(model, saes, batch, concepts)
            if root == 'concept' and not f.concepts:
                continue
            G = IFP.PointGates(f, f.x0[None])
            X = f.x0[None]
            gen = torch.Generator(device='cpu').manual_seed(SEED)
            v = torch.zeros_like(X)
            v[:, 1:-1] = torch.randn(X[:, 1:-1].shape, generator=gen, dtype=torch.float64).to(X.device)
            v = v * f.x0[1:-1].norm() / v.norm()
            for g in (0., 1.):
                grads = {}
                for val in ('frozen', 'live'):
                    Xg = X.clone().requires_grad_(True)
                    with torch.enable_grad():
                        grads[val] = torch.autograd.grad(Q.chain_root(f, G, Xg, 0, g, root, 'all', value=val).sum(), Xg)[0]
                ad = float((grads['live'] * v).sum())
                errs = {}
                for eps in (1e-2, 1e-3, 1e-4):
                    with torch.no_grad():
                        fd = float((Q.chain_root(f, G, X + eps * v, 0, g, root, 'all', value='live')
                                    - Q.chain_root(f, G, X - eps * v, 0, g, root, 'all', value='live')).sum()) / (2 * eps)
                    errs[eps] = abs(ad - fd) / max(abs(ad), abs(fd), 1e-12)
                with torch.enable_grad():
                    Xg = X.clone().requires_grad_(True)
                    g_ov = torch.autograd.grad(Q.chain_root(f, G, Xg, 0, g, root, None).sum(), Xg)[0]
                cases.append(dict(sample_id=row['sample_id'], root=root, gamma=g,
                                  trick_vs_live=float((grads['frozen'] - grads['live']).abs().max()) / max(1e-12, float(grads['live'].abs().max())),
                                  relative_error_by_eps={str(k): e for k, e in errs.items()}, best_relative_error=min(errs.values()),
                                  qk_directional=float(((grads['live'] - g_ov) * v).sum()), ov_directional=float((g_ov * v).sum())))
        del model, saes
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return cases

    @staticmethod
    def timing(recs):
        t = {}
        for x in recs:
            for tag, e in x['scores']['extra'].items():
                if 'seconds' in e:
                    t.setdefault(tag, dict(seconds=[], peak=[]))
                    t[tag]['seconds'].append(e['seconds'])
                    if e.get('peak_gpu_mb') is not None:
                        t[tag]['peak'].append(e['peak_gpu_mb'])
        out = {k: dict(seconds_mean=float(np.mean(v['seconds'])), seconds_max=float(np.max(v['seconds'])),
                       peak_gpu_mb=float(np.max(v['peak'])) if v['peak'] else None) for k, v in t.items()}
        ev = [x['ev'].get('evaluation_seconds') for x in recs if x['ev'].get('evaluation_seconds') is not None]
        out['_official_evaluation'] = dict(seconds_mean=float(np.mean(ev)) if ev else None, seconds_max=float(np.max(ev)) if ev else None)
        out['_rows'] = len(recs)
        return out

    def sanity_markdown(self, res):
        P = res['passed_by_check']
        yn = lambda b: 'yes' if b else '**NO**'
        L = ['# QK path: sanity checks', '', f"Rows: {len(res['rows'])} token-development rows; deep checks (C2-IFP, C3, C6) on the first "
             f'{self.args.pg_rows}, finite differences (C4) on the first {self.args.fd_rows}.', '',
             '| check | observed | limit | passed |', '|---|---|---|---|',
             f"| C1 frozen root vs real model at the freezing point (max) | {res['c1']['max_value_error']:.2e} | {TOL['value']} (relative) | {yn(P['c1'])} |",
             f"| C1 forward value: live patterns vs frozen (max abs; expected exactly 0) | {res['c1']['max_live_value_diff']:.2e} | {TOL['live_value']} | {yn(P['c1'])} |",
             f"| C1 FrozenBert exactness (max) | {res['c1']['frozen_exactness']:.2e} | {self.args.exactness_tolerance} | {yn(P['c1'])} |",
             f"| C2 OV (m = 1) vs M6 / M5 functions, every row (max relative) | {sci(res['c2']['max_relative_diff'])} | {TOL['reproduce']} | {yn(P['c2'])} |",
             f"| C2 OV (IFP-16) vs IFP.ifp_scores (max relative) | {max((c['max_relative_diff'] for c in res['c2_ifp']), default=float('nan')):.2e} | {TOL['reproduce']} | {yn(P['c2'])} |",
             f"| C3 single-layer QK vs pattern-gradient route (max relative, {len(res['c3'])} cases) | {max((c['relative_error'] for c in res['c3']), default=float('nan')):.2e} | {TOL['pattern_gradient']} | {yn(P['c3'])} |",
             f"| C4 stop-gradient vs live-softmax gradient (max relative) | {max((c['trick_vs_live'] for c in res['c4']), default=float('nan')):.2e} | {TOL['trick_vs_live']} | {yn(P['c4'])} |",
             f"| C4 finite difference, float64, best eps (worst case) | {max((c['best_relative_error'] for c in res['c4']), default=float('nan')):.2e} | {TOL['finite_difference']} | {yn(P['c4'])} |",
             f"| C5 finite, lengths, IFP [CLS]/[SEP] = 0 | {res['c5']} | all true | {yn(P['c5'])} |",
             f"| official evaluator on every row | {'all rows' if P['evaluator'] else 'missing rows'} | all rows | {yn(P['evaluator'])} |", '',
             f"**Sanity passed: {res['passed']}**", '']
        if res['c6']:
            L += ['## C6 interaction share |qk - Σ_l qk_layer l|₁ / |qk|₁ (descriptive: how much of the QK term needs >= 2 live layers)', '',
                  '| root | gamma | mean | max |', '|---|---|---|---|']
            for r in ROOTS:
                for g in (0., 1.):
                    v = [c['interaction_share'] for c in res['c6'] if c['root'] == r and c['gamma'] == g]
                    if v:
                        L.append(f'| {r} | {g:g} | {np.mean(v):.3f} | {np.max(v):.3f} |')
            L.append('')
        if res['c4']:
            L += ['## C4 directional derivatives (float64): QK vs OV part', '', '| row | root | gamma | OV | QK | best rel. FD error |', '|---|---|---|---|---|---|']
            L += [f"| {c['sample_id']} | {c['root']} | {c['gamma']:g} | {c['ov_directional']:.4g} | {c['qk_directional']:.4g} | {c['best_relative_error']:.1e} |"
                  for c in res['c4']]
            L.append('')
        t = res['timing']
        L += [f"## Time per row ({t['_rows']} rows)", '', '| method group | mean s | max s | peak GPU MB |', '|---|---|---|---|']
        L += [f"| {k} | {v['seconds_mean']:.2f} | {v['seconds_max']:.2f} | {fmt(v['peak_gpu_mb'], 0)} |" for k, v in t.items() if not k.startswith('_')]
        ev = t['_official_evaluation']
        L += [f"| official evaluator (18 methods) | {fmt(ev['seconds_mean'], 2)} | {fmt(ev['seconds_max'], 2)} | |", '']
        per_row = sum(v['seconds_mean'] for k, v in t.items() if not k.startswith('_')) + (ev['seconds_mean'] or 0.)
        L += [f'Projected test stage (1000 rows): ≈ {per_row * 1000 / 3600:.1f} h (development rows; test rows have a similar length).', '']
        return '\n'.join(L)

    def require_sanity(self):
        p = self.out / 'sanity' / 'passed.json'
        if not p.exists() or read_json(p).get('identity') != self.id_hash:
            raise SystemExit('run --stage sanity first (sanity/passed.json missing or from another identity)')

    # ------------------------------------------------------------------ mechanism
    def stage_mechanism(self):
        self.require_sanity()
        rows = self.dev_rows()[:self.args.mechanism_rows]
        d = self.out / 'mechanism'
        recs = []
        for n, row in enumerate(rows, 1):
            p = d / 'rows' / f'{rid(row)}.json'
            if not p.exists():
                t0 = time.time()
                try:
                    write_json(p, self.mechanism_row(row))
                except Exception:
                    write_json(self.out / 'logs' / f'failure_mechanism_{rid(row)}.json', dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                    raise
                say(f"MECHANISM {n}/{len(rows)} {row['sample_id']} {time.time() - t0:.1f}s")
                write_json(self.out / 'progress_mechanism.json', dict(completed=n, expected=len(rows), last=row['sample_id']))
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            recs.append(read_json(p))
        summary = mechanism_summary(recs)
        write_json(d / 'summary.json', summary)
        md = mechanism_markdown(summary)
        (d / 'mechanism_summary.md').write_text(md, encoding='utf-8')
        print(md)
        say('MECHANISM_COMPLETE')

    def mechanism_row(self, row):
        fb, fb_m, batch = self.graphs(row)
        toks = self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())
        real = Q.real_removal_effects(fb, per_layer=True)
        out = dict(sample_id=row['sample_id'], identity=self.id_hash, T=fb.T, tokens=toks, target_class=fb.target,
                   active_concepts=len(fb.concepts), pin_consistency=real['pin_consistency'], tv=real['tv'].tolist(), roots={})
        for root, f in (('concept', fb), ('margin', fb_m)):
            if root == 'concept' and not f.concepts:
                continue
            R = dict(real={k: v.tolist() for k, v in real['effects'][root].items()}, pred={})
            zeros = torch.zeros_like(f.x0)
            for b in ('M6', 'M5'):
                var = dict(Q.layer_variants(f.L), **Q.side_variants())
                if b == 'M6':
                    var.update(Q.head_variants(f.L, f.H, f.x0.device))
                sc = Q.path_scores(f, zeros, 1, BASES[b]['gamma'], 'midpoint', root, variants=var, chunk=1)['scores']
                pred = {k: sc[k].tolist() for k in ('ov', 'total', 'qk', 'qk_query', 'qk_key')}
                pred['qk_layer'] = [sc[f'qk_layer{l}'].tolist() for l in range(f.L)]
                if b == 'M6':
                    pred['qk_head'] = [[sc[f'qk_L{l}H{k}'].tolist() for k in range(f.H)] for l in range(f.L)]
                R['pred'][b] = pred
            sc = Q.path_scores(f, IFP.baseline_x0(f, self.tokenizer, 'zero'), 16, 0., 'midpoint', root, chunk=self.args.alpha_chunk)['scores']
            R['pred']['IFP'] = {k: sc[k].tolist() for k in ('ov', 'total', 'qk')}
            mass = [l1(v[1:-1]) for v in R['pred']['M6']['qk_layer']]
            top_layers = [l for l in sorted(range(1, f.L), key=lambda l: -mass[l])[:self.args.feature_layers]]
            R['features'] = [Q.qk_feature_scores(f, l, root, 0., tokens=toks) for l in top_layers]
            out['roots'][root] = R
        return out

    # ------------------------------------------------------------------ test
    def stage_test(self):
        self.require_sanity()
        rows = self.test_rows()
        if self.args.limit:
            rows = rows[:self.args.limit]
        p = self.out / 'test' / 'rows.json'
        if p.exists() and not self.args.limit:
            if [r['sample_id'] for r in read_json(p)['rows']] != [r['sample_id'] for r in rows]:
                raise SystemExit('test rows differ from the saved test/rows.json')
        elif not self.args.limit:
            write_json(p, dict(rule='GLUE SST-2 test first 1000 within max_length (run_token_test1000.Runner.test_rows)', rows=rows))
        self.process_rows(rows, 'test')

    # ------------------------------------------------------------------ report
    def stage_report(self):
        rows = read_json(self.out / 'test' / 'rows.json')['rows']
        recs, missing = self.collect('test', rows)
        if not recs:
            raise SystemExit('no evaluated test rows')
        rep = self.out / 'report'
        rep.mkdir(parents=True, exist_ok=True)
        ids = [x['row']['sample_id'] for x in recs]
        vals = {m: {k: np.array([x['ev']['evaluation']['metrics'][m][k] for x in recs]) for k in ('comp', 'suff')} for m in METHODS}
        old = self.old_metrics([x['row'] for x in recs])
        have_old = all(s in old for s in ids)
        if have_old:
            for m in ('original_alti', 'sfc_concept_ig'):
                vals[m] = {k: np.array([old[s][m][k] for s in ids]) for k in ('comp', 'suff')}
        # ---- main table
        table = []
        for m in METHODS + [m for m in ('original_alti', 'sfc_concept_ig') if m in vals]:
            r = dict(method=m, N=len(ids))
            for k in ('comp', 'suff'):
                o = boot(vals[m][k]); r.update({k: o['mean'], f'{k}_lo': o['lo'], f'{k}_hi': o['hi']})
            table.append(r)
        wf.csv_write(rep / 'main_table.csv', table)
        # ---- pre-registered tests
        hyp = []
        for name, a_, b_, desc in HYP:
            dc, ds = boot(vals[a_]['comp'] - vals[b_]['comp']), boot(vals[a_]['suff'] - vals[b_]['suff'])
            hyp.append(dict(test=name, a=a_, b=b_, description=desc, d_comp=dc['mean'], d_comp_lo=dc['lo'], d_comp_hi=dc['hi'],
                            p_comp=dc['p_greater'], d_suff=ds['mean'], d_suff_lo=ds['lo'], d_suff_hi=ds['hi'], p_suff=ds['p_less'],
                            p=max(dc['p_greater'], ds['p_less'])))
        for h, pa in zip(hyp, T.holm([h['p'] for h in hyp])):
            h['p_holm'] = pa
            cb, sb = h['d_comp_lo'] > 0, h['d_suff_hi'] < 0
            cw, sw = h['d_comp_hi'] < 0, h['d_suff_lo'] > 0
            h['verdict'] = ('supported' if pa < ALPHA else 'worse' if cw and sw else 'one metric only' if cb or sb else 'not supported')
        wf.csv_write(rep / 'hypotheses.csv', hyp)
        # ---- descriptive comparisons
        desc = []
        pairs = [(key(b, 'qk', r), key(b, 'ov', r), 'QK-only vs base') for r in ROOTS for b in BASES]
        pairs += [(key(b, 'total', r), ref, f'+QK vs {ref}') for r in ROOTS for b in BASES for ref in ('original_alti', 'sfc_concept_ig') if ref in vals]
        pairs += [(key(b, 'total', 'concept'), key(b, 'total', 'margin'), 'concept vs margin root (+QK)') for b in BASES]
        pairs += [(key(b, 'ov', 'concept'), key(b, 'ov', 'margin'), 'concept vs margin root (base)') for b in BASES]
        for a_, b_, what in pairs:
            dc, ds = boot(vals[a_]['comp'] - vals[b_]['comp']), boot(vals[a_]['suff'] - vals[b_]['suff'])
            desc.append(dict(a=a_, b=b_, comparison=what, d_comp=dc['mean'], d_comp_lo=dc['lo'], d_comp_hi=dc['hi'],
                             d_suff=ds['mean'], d_suff_lo=ds['lo'], d_suff_hi=ds['hi']))
        # ---- checks
        ch = [x['scores']['checks'] for x in recs]
        saved = {}
        for c in ch:
            for k, v in c['saved'].items():
                saved.setdefault(k, dict(source=v['source'], diffs=[]))['diffs'].append(v['max_abs_diff'])
        checks = dict(rows=len(recs), missing=len(missing), frozen_exactness=max(c['frozen_exactness'] for c in ch),
                      forward_error=max(c['forward_error'] for c in ch), max_value_error=max(c['max_value_error'] for c in ch),
                      max_live_value_diff=max(c['max_live_value_diff'] for c in ch),
                      reproduce_m5_m6=max((v for c in ch for v in c['reproduce'].values()), default=None),
                      finite=all(c['finite'] for c in ch), lengths=all(c['lengths_ok'] for c in ch),
                      saved={k: dict(source=v['source'], rows=len(v['diffs']), max_abs_diff=float(np.max(v['diffs'])),
                                     rows_over_tol=int(np.sum(np.asarray(v['diffs']) > TOL['saved']))) for k, v in saved.items()})
        if have_old:                                       # evaluator reproducibility on identical scores (informative)
            checks['evaluator_vs_saved'] = {f'{mine} vs {theirs}': {k: float(np.max(np.abs(vals[mine][k] - np.array([old[s][theirs][k] for s in ids]))))
                                                                     for k in ('comp', 'suff')}
                                            for mine, theirs in (('M6__concept', 'graph_feature_paths'), ('M5__concept', 'graph_total'))}
        ok = (checks['finite'] and checks['lengths'] and checks['max_live_value_diff'] <= TOL['live_value'] and checks['reproduce_m5_m6'] is not None
              and checks['reproduce_m5_m6'] <= TOL['reproduce'] and checks['max_value_error'] <= TOL['value'])
        diag = self.diagnostics(recs)
        res = dict(N=len(recs), missing=missing, table=table, hypotheses=hyp, descriptive=desc, checks=checks, checks_passed=ok,
                   diagnostics=diag, timing=self.timing(recs))
        write_json(rep / 'report.json', res)
        mech = self.out / 'mechanism' / 'mechanism_summary.md'
        md = report_markdown(res, mech.read_text(encoding='utf-8') if mech.exists() else None)
        (rep / 'qk_path_report.md').write_text(md, encoding='utf-8')
        write_json(rep / 'complete.json', dict(complete=not missing and ok, N=len(recs), missing=len(missing), checks_passed=ok))
        print(md)

    @staticmethod
    def diagnostics(recs):
        out = {}
        for b, spec in BASES.items():
            for r in ROOTS:
                e = [x['scores']['extra'].get(f'{b}__{r}', {}) for x in recs]
                e = [v for v in e if 'qk_share' in v]
                d = dict(rows=len(e), qk_share_mean=float(np.mean([v['qk_share'] for v in e])) if e else None)
                if spec['m'] > 1 and e:
                    d['completeness_gap_ov_mean_abs'] = float(np.mean([abs(v['completeness_gap_ov']) for v in e]))
                    d['completeness_gap_total_mean_abs'] = float(np.mean([abs(v['completeness_gap_total']) for v in e]))
                    d['real_delta_mean_abs'] = float(np.mean([abs(v['real_delta']) for v in e]))
                out[f'{b}__{r}'] = d
        return out


# ====================================================================================
# mechanism summary (pure numpy on the saved rows)
# ====================================================================================
def mechanism_summary(recs):
    S = dict(rows=len(recs), pin_consistency_max=max(max(r['pin_consistency'].values()) for r in recs), roots={})
    for root in ROOTS:
        rr = [r for r in recs if root in r['roots']]
        if not rr:
            continue
        R = dict(rows=len(rr), agreement={}, layers={}, sides={}, heads=None, attention_change=None, qk_share={}, features=[])
        for b in ('M6', 'M5', 'IFP'):
            ag = {}
            for pk, rk in (('ov', 'pinned'), ('ov', 'live'), ('total', 'live'), ('qk', 'qk')):
                sp = [spearman(x['roots'][root]['pred'][b][pk][1:-1], x['roots'][root]['real'][rk][1:-1]) for x in rr]
                pe = [pearson(x['roots'][root]['pred'][b][pk][1:-1], x['roots'][root]['real'][rk][1:-1]) for x in rr]
                sp, pe = [v for v in sp if v is not None], [v for v in pe if v is not None]
                ag[f'{pk}~{rk}'] = dict(spearman_mean=float(np.mean(sp)) if sp else None, spearman_median=float(np.median(sp)) if sp else None,
                                        pearson_mean=float(np.mean(pe)) if pe else None, rows=len(sp))
            # does adding QK bring the scores closer to the real (live) removal effect?  paired over rows
            dif = [(spearman(x['roots'][root]['pred'][b]['total'][1:-1], x['roots'][root]['real']['live'][1:-1]),
                    spearman(x['roots'][root]['pred'][b]['ov'][1:-1], x['roots'][root]['real']['live'][1:-1])) for x in rr]
            dif = [a - c for a, c in dif if a is not None and c is not None]
            if dif:
                o = boot(dif)
                ag['delta_spearman_total_vs_ov_on_live'] = dict(mean=o['mean'], lo=o['lo'], hi=o['hi'], rows=len(dif))
            R['agreement'][b] = ag
            R['qk_share'][b] = dict(predicted=float(np.mean([l1(x['roots'][root]['pred'][b]['qk'][1:-1]) /
                                                             max(1e-30, l1(x['roots'][root]['pred'][b]['ov'][1:-1]) + l1(x['roots'][root]['pred'][b]['qk'][1:-1])) for x in rr])))
        R['qk_share']['real'] = float(np.mean([l1(x['roots'][root]['real']['qk'][1:-1]) /
                                               max(1e-30, l1(x['roots'][root]['real']['pinned'][1:-1]) + l1(x['roots'][root]['real']['qk'][1:-1])) for x in rr]))
        L = len(rr[0]['roots'][root]['real']['layer'])

        def profile(layers):                        # per-row share of the single-layer |QK| mass, [L]
            m = np.array([l1(v[1:-1]) for v in layers])
            return m / max(1e-30, float(m.sum()))
        for b in ('M6', 'M5'):
            prof_p = np.mean([profile(x['roots'][root]['pred'][b]['qk_layer']) for x in rr], 0)
            corr = [[spearman(x['roots'][root]['pred'][b]['qk_layer'][l][1:-1], x['roots'][root]['real']['layer'][l][1:-1]) for x in rr] for l in range(L)]
            R['layers'][b] = dict(predicted_profile=prof_p.tolist(),
                                  spearman_vs_real_layer=[float(np.mean([v for v in c if v is not None])) if any(v is not None for v in c) else None for c in corr])
            q = [l1(x['roots'][root]['pred'][b]['qk_query'][1:-1]) for x in rr]
            k = [l1(x['roots'][root]['pred'][b]['qk_key'][1:-1]) for x in rr]
            R['sides'][b] = dict(query_share=float(np.mean([a / max(1e-30, a + c) for a, c in zip(q, k)])))
        R['layers']['real_profile'] = np.mean([profile(x['roots'][root]['real']['layer']) for x in rr], 0).tolist()
        # heads (M6, gamma 0): mean normalised |QK| mass per head
        hm = []
        for x in rr:
            m = np.array([[l1(np.asarray(h)[1:-1]) for h in lay] for lay in x['roots'][root]['pred']['M6']['qk_head']])
            hm.append(m / max(1e-30, m.sum()))
        hm = np.mean(hm, 0)
        order = np.argsort(-hm, axis=None)[:10]
        R['heads'] = [dict(layer=int(i // hm.shape[1]), head=int(i % hm.shape[1]), mass_share=float(hm.flat[i])) for i in order]
        # attention change of the top-3 |QK| tokens (M6) vs the other content tokens (real model, mean TV over heads, per layer)
        top, rest = [], []
        for x in rr:
            qk = np.abs(np.asarray(x['roots'][root]['pred']['M6']['qk'])[1:-1])
            tv = np.asarray(x['tv'])[1:-1].mean(-1)             # [T-2, L]
            o = np.argsort(-qk)
            if len(o) >= 4:
                top.append(tv[o[:3]].mean(0)); rest.append(tv[o[3:]].mean(0))
        if top:
            R['attention_change'] = dict(top3_qk_tokens=np.mean(top, 0).tolist(), other_tokens=np.mean(rest, 0).tolist(), rows=len(top))
        for x in rr[:5]:
            for fr in x['roots'][root]['features']:
                R['features'].append(dict(sample_id=x['sample_id'], layer=fr['layer'], error_share=fr['error_share'],
                                          conservation_abs_error=fr['conservation_abs_error'],
                                          top=[{k: t.get(k) for k in ('kind', 'position', 'token', 'feature_id', 'qk_contribution')} for t in fr['top'][:5]]))
        S['roots'][root] = R
    return S


def mechanism_markdown(S):
    L = ['# QK path: mechanism (token-development rows)', '',
         f"Rows: {S['rows']}.  Real effect of a content token = R(x0) - R(x0 with that row set to 0) in the REAL model (no SAE); "
         'QK effect = (attention live) - (every pattern pinned to the clean pattern); pinning at x0 changes the root by at most '
         f"{S['pin_consistency_max']:.1e}.  Predictions at the clean point (m = 1) and IFP-16 (zero baseline).", '']
    for root, R in S['roots'].items():
        L += [f'## {root} root ({R["rows"]} rows)', '', '### Agreement with the real removal effects (mean per-row Spearman over content tokens)', '',
              '| base | OV ~ pinned | OV ~ live | total ~ live | QK ~ real QK | Δ Spearman (total − OV) on live [95% CI] |', '|---|---|---|---|---|---|']
        for b, ag in R['agreement'].items():
            dl = ag.get('delta_spearman_total_vs_ov_on_live')
            L.append(f"| {b} | {fmt(ag['ov~pinned']['spearman_mean'], 3)} | {fmt(ag['ov~live']['spearman_mean'], 3)} | {fmt(ag['total~live']['spearman_mean'], 3)} | "
                     f"{fmt(ag['qk~qk']['spearman_mean'], 3)} | {fmt(dl['mean'], 3) + ' [' + fmt(dl['lo'], 3) + ', ' + fmt(dl['hi'], 3) + ']' if dl else '—'} |")
        L += ['', '### Size of the QK term: |QK|₁ / (|OV|₁ + |QK|₁) over content tokens', '',
              '| M6 | M5 | IFP | real model |', '|---|---|---|---|',
              f"| {fmt(R['qk_share']['M6']['predicted'], 3)} | {fmt(R['qk_share']['M5']['predicted'], 3)} | {fmt(R['qk_share']['IFP']['predicted'], 3)} | {fmt(R['qk_share']['real'], 3)} |", '',
              '### Layers: share of the single-layer |QK| mass, and Spearman of the predicted vs real single-layer QK effect', '',
              '| layer | M6 share | M5 share | real share | M6 ρ | M5 ρ |', '|---|---|---|---|---|---|']
        for l in range(len(R['layers']['real_profile'])):
            L.append(f"| {l} | {R['layers']['M6']['predicted_profile'][l]:.3f} | {R['layers']['M5']['predicted_profile'][l]:.3f} | "
                     f"{R['layers']['real_profile'][l]:.3f} | {fmt(R['layers']['M6']['spearman_vs_real_layer'][l], 3)} | {fmt(R['layers']['M5']['spearman_vs_real_layer'][l], 3)} |")
        L += ['', f"Query-side share of the QK mass (keys detached vs queries detached): M6 {R['sides']['M6']['query_share']:.3f}, "
              f"M5 {R['sides']['M5']['query_share']:.3f}.", '', '### Top heads (M6, share of the per-row |QK| mass)', '',
              ', '.join(f"L{h['layer']}.H{h['head']} {h['mass_share']:.3f}" for h in R['heads']), '']
        ac = R['attention_change']
        if ac:
            L += ['### Real attention change when a token is removed (mean total variation over heads and query rows)', '',
                  '| layer | top-3 |QK| tokens | other tokens |', '|---|---|---|']
            L += [f'| {l} | {a:.4f} | {c:.4f} |' for l, (a, c) in enumerate(zip(ac['top3_qk_tokens'], ac['other_tokens']))]
            L.append('')
        if R['features']:
            L += ['### Feature-level QK sources (first rows, top layers by single-layer QK mass)', '']
            for fr in R['features']:
                tops = '; '.join(f"{t['kind']}{'' if t['feature_id'] is None else ' f' + str(t['feature_id'])}@{t['position']}"
                                 f"({t['token']}) {t['qk_contribution']:+.3g}" for t in fr['top'])
                L.append(f"- {fr['sample_id']} layer {fr['layer']} (error share {fmt(fr['error_share'], 2)}): {tops}")
            L.append('')
    return '\n'.join(L)


def report_markdown(res, mech_md):
    L = ['# QK path on SST-2: does adding the QK contribution make SAE feature-path attributions more faithful?', '',
         f"Rows: {res['N']} of GLUE SST-2 test first 1000 (missing {len(res['missing'])}).  Comp higher / Suff lower is better.", '']
    L += PREREG
    L += ['## Main table', '', '| method | Comp [95% CI] | Suff [95% CI] |', '|---|---|---|']
    for r in res['table']:
        L.append(f"| {r['method']} | {fmt(r['comp'])} [{fmt(r['comp_lo'])}, {fmt(r['comp_hi'])}] | {fmt(r['suff'])} [{fmt(r['suff_lo'])}, {fmt(r['suff_hi'])}] |")
    L += ['', '## Pre-registered tests H1-H6 (base+QK − base)', '',
          '| test | comparison | ΔComp [95% CI] | p | ΔSuff [95% CI] | p | Holm p | verdict |', '|---|---|---|---|---|---|---|---|']
    for h in res['hypotheses']:
        L.append(f"| {h['test']} | {h['description']} | {h['d_comp']:+.4f} [{h['d_comp_lo']:+.4f}, {h['d_comp_hi']:+.4f}] | {h['p_comp']:.4f} | "
                 f"{h['d_suff']:+.4f} [{h['d_suff_lo']:+.4f}, {h['d_suff_hi']:+.4f}] | {h['p_suff']:.4f} | {h['p_holm']:.4f} | **{h['verdict']}** |")
    L += ['', '## Descriptive comparisons (unadjusted 95% CIs)', '', '| comparison | a | b | ΔComp [95% CI] | ΔSuff [95% CI] |', '|---|---|---|---|---|']
    for d in res['descriptive']:
        L.append(f"| {d['comparison']} | {d['a']} | {d['b']} | {d['d_comp']:+.4f} [{d['d_comp_lo']:+.4f}, {d['d_comp_hi']:+.4f}] | "
                 f"{d['d_suff']:+.4f} [{d['d_suff_lo']:+.4f}, {d['d_suff_hi']:+.4f}] |")
    L += ['', '## Diagnostics', '', '| method | rows | QK share | IFP |gap| OV | IFP |gap| +QK | mean |ΔR| |', '|---|---|---|---|---|---|']
    for k, d in res['diagnostics'].items():
        L.append(f"| {k} | {d['rows']} | {fmt(d['qk_share_mean'], 3)} | {fmt(d.get('completeness_gap_ov_mean_abs'), 3)} | "
                 f"{fmt(d.get('completeness_gap_total_mean_abs'), 3)} | {fmt(d.get('real_delta_mean_abs'), 3)} |")
    c = res['checks']
    L += ['', '## Implementation checks', '',
          f"- frozen exactness max {c['frozen_exactness']:.2e}; forward error max {c['forward_error']:.2e}; frozen root vs real model max {c['max_value_error']:.2e}",
          f"- forward value with live patterns − frozen: max {c['max_live_value_diff']:.2e} (expected exactly 0; limit {TOL['live_value']})",
          f"- OV vs M5 / M6 functions, every row: max relative {sci(c['reproduce_m5_m6'])} (limit {TOL['reproduce']})",
          f"- finite {c['finite']}, lengths {c['lengths']}"]
    for k, v in c['saved'].items():
        L.append(f"- saved scores {k} ({v['source']}): {v['rows']} rows, max |diff| {v['max_abs_diff']:.2e}, rows over {TOL['saved']}: {v['rows_over_tol']}")
    for k, v in c.get('evaluator_vs_saved', {}).items():
        L.append(f"- evaluator on recomputed vs saved per-row metrics, {k}: max |ΔComp| {v['comp']:.2e}, max |ΔSuff| {v['suff']:.2e}")
    L += [f"- **checks passed: {res['checks_passed']}**", '', '## Time per row', '', '| method group | mean s | peak GPU MB |', '|---|---|---|']
    L += [f"| {k} | {v['seconds_mean']:.2f} | {fmt(v['peak_gpu_mb'], 0)} |" for k, v in res['timing'].items() if not k.startswith('_')]
    L.append('')
    if mech_md:
        L += ['---', '', '(Mechanism stage, token-development rows; copied from mechanism/mechanism_summary.md.)', '', mech_md]
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1', help='circuit_graphs run with the saved M5 / M6 test-1000 scores (read only)')
    p.add_argument('--dev-source-rows', default='v1', help='token_sources run with the token-development rows (rows.json)')
    p.add_argument('--run-id', default='qk_path_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--sanity-rows', type=int, default=20)
    p.add_argument('--pg-rows', type=int, default=5, help='sanity: rows with the IFP reproduction, pattern-gradient and interaction checks')
    p.add_argument('--fd-rows', type=int, default=2, help='sanity: rows with the float64 finite-difference check')
    p.add_argument('--mechanism-rows', type=int, default=64)
    p.add_argument('--feature-layers', type=int, default=3, help='mechanism: layers with feature-level QK sources per row')
    p.add_argument('--limit', type=int, default=0, help='test: first N rows only (smoke test; rows.json is not written)')
    p.add_argument('--alpha-chunk', type=int, default=32, help='interpolation points per batch (lower it if out of memory)')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    from sfc_alti.imdb_compat import activate_dataset
    activate_dataset(args.dataset)
    runner = Runner(args, load=args.stage != 'report')
    if args.stage != 'report':
        import fcntl
        lock = open(runner.out / '.writer.lock', 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f'another process is already writing {runner.out}; wait for it or stop it first')
    status_path = runner.out / 'status.json'
    status = read_json(status_path) if status_path.exists() else {}
    began = time.time()
    status[args.stage] = {'state': 'running', 'started_unix': began, 'code_sha256': {c: wf.file_hash(ROOT / c) for c in CODE}}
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
