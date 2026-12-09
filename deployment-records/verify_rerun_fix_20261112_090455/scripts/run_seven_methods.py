#!/usr/bin/env python3
"""Generalisation check of last week's seven SST-2 methods on another dataset (IMDB), Notebook 24 phase 1.

    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage devcheck
    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage devcheck_report
    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage report
    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage timing            (before devcheck)
    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage appendix          (after the main results)
    python SFC-ALTI/scripts/run_seven_methods.py --dataset imdb --stage appendix_report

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
  timing           4 token-development rows of different lengths (shortest, 1/3, 2/3, longest) through the same
                   calls; measured seconds per method and row, projected total for the main evaluation and the
                   appendix (timing/summary.md); the rows are devcheck rows, so devcheck reuses them
  appendix         label-balanced rows (eval_rows_balanced.json), the seven methods through the same calls as
                   devcheck, official Comp/Suff; runs after the main results
  appendix_report  the same tables on the balanced rows, per-label means, cross-check against the main results
                   on the rows both sets share
Decisions of 2026-11-11 (these override earlier wording): replication criteria and main tests (PREREG below);
the "reproduction rule check" is three numeric identities (RULES below); test rows are computed in step 6 only.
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
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')     # load_model enables deterministic algorithms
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
ALPHA = .05
MAIN_TESTS = ('V1', 'V4')            # Holm-corrected over these two; every other check is descriptive
APPENDIX_RUN = 'appendix_balanced_v1'
TOL = dict(frozen_exactness=1e-3, chain_identity=1e-3, real_chain_vs_root=1e-3, recompute=1e-5)
# "Reproduction rule check" (defined 2026-11-11): three numeric identities, per row
RULES = {'graph_total_vs_chain_frozen_residual': 'rule 1: all-paths scores = frozen chain',
         'feature_paths_vs_chain_frozen_linear': 'rule 2: feature-path scores = linear graph chain',
         'real_chain_vs_root': 'rule 3: unfrozen chain = root value of the real model'}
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
PREREG = ['## Pre-registered checks and replication criteria (fixed 2026-11-11, before any test-set result)', '',
          f'Every check: ΔComp and ΔSuff (a − b) with paired bootstrap 95% CIs ({REPS:,} resamples, seed {SEED}). Comp higher / Suff lower is better.',
          '- V1 (**main test**): M2 vs M1 — causally weighted Concept IG better than ALTI on both Comp and Suff.',
          '- V2 (descriptive): M2 vs M3 and M2 vs M4 — causal weights and causal selection are both needed.',
          '- V3 (descriptive): M5, M6, M7 each vs M1 — graph attribution better than ALTI.',
          '- V4 (**main test**): M6 vs M5 — feature paths have lower Suff than all paths (SST-2 0.0196 vs 0.0379).',
          '- V5 (descriptive): M5, M6, M7 each vs M2 — graph attribution vs Concept IG.', '',
          "Verdict, against the SST-2 direction (sign of the SST-2 difference in last week's table):",
          '- **reproduced**: same direction as SST-2 and the 95% CI excludes 0;',
          '- **same direction, not significant**: same direction as SST-2, the CI contains 0;',
          '- **not reproduced**: opposite direction.', '',
          'Main tests: V1 and V4, Holm-corrected over these two tests. V1 needs Comp and Suff together (its p is the larger of the two '
          'two-sided paired-bootstrap p-values); V4 is the Suff test. For the main tests "the CI excludes 0" is applied at the Holm-adjusted '
          f'level (adjusted p < {ALPHA}); the unadjusted 95% CIs are shown next to it. V2, V3 and V5 are descriptive: per metric, unadjusted '
          '95% CIs, and they do not enter the replication conclusion.', '']
NUMBERING = ['## Method numbers: this report (7 methods) vs the 9-method design', '',
             'The two designs number the methods differently; M3, M4 and M7 mean different methods in the two.', '',
             '| this report (7 methods) | method | 9-method design |', '|---|---|---|',
             '| M1 | original ALTI | M1 |', '| M2 | causally weighted Concept IG | M2 |',
             '| M3 | unweighted Concept IG (same 32 concepts) | — (not in that design) |',
             '| M4 | activation-matched features Concept IG | — (not in that design) |',
             '| M5 | frozen graph, all paths, concept root | M5 |', '| M6 | frozen graph, feature paths | M6 |',
             '| M7 | v0 pruned circuit (0.8 / 0.98) | M9 |',
             '| — (not in this phase) | real-model IG (x0, [MASK], 64 nodes) | M3 |',
             '| — (not in this phase) | frozen graph, all paths, logit-margin root | M4 |',
             '| — (not in this phase) | adaptive feature circuit, prefix 0.7 | M7 |',
             '| — (not in this phase) | secant feature paths | M8 |', '']
ENGINEERING = ['## Engineering changes (no algorithmic change)', '',
               '- `attribution_graph.prune` (v0 pruning; used by the step-4 graphs and by M7): the candidate edges are held in tensors instead of '
               'a Python list of tuples (`scripts/dataset_adapter.py: prune_lowmem`, installed for IMDB only; the SST-2 file is unchanged). '
               'Reason: on long IMDB rows the list reached > 70 GB at node threshold 0.95 and the build was killed twice at the 80 GB container '
               'limit (exit -9, 2026-11-11 18:20 and 19:41). The result is bit-identical to the original: same kept nodes, same edges in the same '
               'order with the same values (unit test on random graphs; real-graph check `circuit_graphs/v1/prune_equivalence.json`).',
               '- `run_token_test1000` identity check (reuse check, step 6): its method / hypothesis tables are compared as lists, the form in which '
               'they are saved as JSON (they were tuples, so re-running the same run directory always failed). Bookkeeping only; nothing is computed differently.', '']
SST2_EXPECTED = {'original_alti': (.2826, .0499), 'sfc_concept_ig': (.3352, .0329), 'sfc_concept_ig_unweighted': (.0888, .1935),
                 'matched_feature_concept_ig': (.1448, .1467), 'graph_total': (.3568, .0379), 'graph_feature_paths': (.3573, .0196),
                 'graph_circuit': (.3256, .0317)}


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def boot(x):
    """Paired bootstrap of a per-row array: mean, 95% CI, two-sided p = 2 * min(P(mean* <= 0), P(mean* >= 0)) (add-one)."""
    import numpy as np
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    means = np.empty(REPS)
    for s in range(0, REPS, 1000):
        idx = rng.integers(0, len(x), (min(1000, REPS - s), len(x)))
        means[s:s + len(idx)] = x[idx].mean(1)
    p = min(1., 2 * min((np.sum(means <= 0) + 1) / (REPS + 1), (np.sum(means >= 0) + 1) / (REPS + 1)))
    return dict(mean=float(x.mean()), lo=float(np.quantile(means, .025)), hi=float(np.quantile(means, .975)), p=float(p))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.] * len(ps), 0.
    for k, i in enumerate(order):
        run = max(run, min(1., (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def sst2_direction(a, b):
    """Reference direction of a − b: sign of the SST-2 difference in last week's table, (Comp, Suff)."""
    return tuple(1 if SST2_EXPECTED[a][i] > SST2_EXPECTED[b][i] else -1 for i in (0, 1))


def verdict(d, significant, ref):
    if d == 0 or (d > 0) != (ref > 0):
        return 'not reproduced'
    return 'reproduced' if significant else 'same direction, not significant'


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
    """All checks on one set of rows.  Descriptive checks: verdict per metric from the unadjusted 95% CI.
    Main tests (V1, V4): Holm over the two; V1 p = max(p Comp, p Suff), V4 p = p Suff; 'reproduced' needs the SST-2
    direction on the required metric(s) and adjusted p < ALPHA."""
    import numpy as np
    res = {}
    for name, a, b, kind, desc in CHECKS:
        dc, ds = boot(np.asarray(vals[a]['comp']) - np.asarray(vals[b]['comp'])), boot(np.asarray(vals[a]['suff']) - np.asarray(vals[b]['suff']))
        rc, rs = sst2_direction(a, b)
        comp_better, suff_better = dc['lo'] > 0, ds['hi'] < 0
        holds = (comp_better and suff_better) if kind == 'both' else suff_better if kind == 'suff' else None
        res[name] = dict(check=name, a=M[a], b=M[b], kind=kind, main_test=name in MAIN_TESTS, description=desc,
                         d_comp=dc['mean'], d_comp_lo=dc['lo'], d_comp_hi=dc['hi'], p_comp=dc['p'],
                         d_suff=ds['mean'], d_suff_lo=ds['lo'], d_suff_hi=ds['hi'], p_suff=ds['p'],
                         comp_sig=dc['lo'] > 0 or dc['hi'] < 0, suff_sig=ds['lo'] > 0 or ds['hi'] < 0, holds=holds,
                         sst2_sign_comp=rc, sst2_sign_suff=rs,
                         verdict_comp=verdict(dc['mean'], dc['lo'] > 0 or dc['hi'] < 0, rc),
                         verdict_suff=verdict(ds['mean'], ds['lo'] > 0 or ds['hi'] < 0, rs), p_main=None, p_holm=None)
    for name in MAIN_TESTS:
        r = res[name]
        r['p_main'] = max(r['p_comp'], r['p_suff']) if r['kind'] == 'both' else r['p_suff']
    for name, pa in zip(MAIN_TESTS, holm([res[n]['p_main'] for n in MAIN_TESTS])):
        r = res[name]
        r['p_holm'] = pa
        need = [('comp', r['sst2_sign_comp']), ('suff', r['sst2_sign_suff'])] if r['kind'] == 'both' else [('suff', r['sst2_sign_suff'])]
        if any(r[f'd_{k}'] == 0 or (r[f'd_{k}'] > 0) != (ref > 0) for k, ref in need):
            r['verdict'] = 'not reproduced'
        else:
            r['verdict'] = 'reproduced' if pa < ALPHA else 'same direction, not significant'
    for name, r in res.items():
        if name not in MAIN_TESTS:
            r['verdict'] = f"Comp: {r['verdict_comp']}; Suff: {r['verdict_suff']}"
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
    fields = list(dict.fromkeys(k for r in rows for k in r))      # union, first-seen order (M1 has no 'vs M1' columns)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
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
            self.cfg, self.manifest, self.base = cfg, manifest, base
            self.set_dir = sae_set_root(base, a.sae_set)
            self.pipe = self.set_dir / 'concept_pipeline' / a.pipeline_run
            self.graph = self.set_dir / 'circuit_graphs' / a.graph_run
            self.root_out = self.set_dir / 'seven_methods'
            self.dev_out, self.appx_out = self.root_out / a.dev_run, self.root_out / APPENDIX_RUN
            appendix = a.stage.startswith('appendix')
            self.out = self.appx_out if appendix else self.root_out / 'report' if a.stage == 'report' else self.dev_out
            self.out.mkdir(parents=True, exist_ok=True)
            self.engine = None
            self.rows = read_json(base / 'eval_rows_balanced.json')['included'] if appendix else read_json(base / 'dev_pool.json')['token_dev']
            if a.limit:
                self.rows = self.rows[:a.limit]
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
            identity = dict(kind='seven_methods_appendix' if appendix else 'seven_methods_devcheck', dataset=a.dataset,
                            model=self.metadata['model_fingerprint'],
                            sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                            weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                            concept_ig=dict(readout=self.readout, numerics=self.numerics), circuit=dict(node=self.node_t, edge=self.edge_t),
                            rows=canonical_hash([r['text_hash'] for r in self.rows]), methods=SEVEN, tolerances=TOL)
            path = self.out / 'identity.json'
            if path.exists() and read_json(path) != identity:
                raise SystemExit(f'{path} differs: use a new --dev-run')
            write_json(path, identity)

        # ------------------------------------------------------------ scores of one row (same calls as the pipeline stages)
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

        def process_rows(self, rows, recompute, tag, progress='progress.json'):
            """Scores, implementation checks (incl. the three reproduction-rule identities) and official Comp/Suff, one
            directory per row, resumable.  recompute: sample ids whose seven scores are computed twice and compared."""
            ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
            for n, row in enumerate(rows, 1):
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
                            if row['sample_id'] in recompute and not fail:
                                m2, f2, _, _ = self.scores(fb, batch, ids)
                                chk['recompute_max_diff'] = max(float(np.abs(np.asarray(m[k]) - np.asarray(m2[k])).max()) for k in m if k in m2)
                                chk['recompute_failures'] = len(f2)
                        rec = dict(sample_id=row['sample_id'], input_ids=ids, T=fb.T, target_class=fb.target, gold_label=row['label'],
                                   active_concepts=len(fb.concepts), failures=fail, seconds=sec, ig=ig, checks=chk,
                                   methods={k: {'scores': v} for k, v in m.items()})
                        rec['checksum'] = canonical_hash(rec['methods'])
                        write_json(spath, rec)
                    te = time.time()
                    ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official') if rec['methods'] else None
                    write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev), evaluation_seconds=time.time() - te))
                except Exception:
                    write_json(self.out / 'logs' / f"failure_{tag.lower()}_{row['sample_id'].replace(':', '_')}.json",
                               dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                    raise
                write_json(self.out / progress, dict(completed=n, expected=len(rows), last=row['sample_id']))
                say(f"{tag} {n}/{len(rows)} {row['sample_id']} T={rec['T']} failures {list(rec['failures']) or 'none'} {time.time() - t0:.1f}s")
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            say(f'{tag}_COMPLETE')

        def collect(self, out, rows):
            recs, missing = [], 0
            for row in rows:
                case = out / 'rows' / row['sample_id'].replace(':', '_')
                if not (case / 'official_metrics.json').exists():
                    missing += 1; continue
                om = read_json(case / 'official_metrics.json')
                recs.append(dict(row=row, scores=read_json(case / 'scores.json'), ev=om['evaluation'], eval_seconds=om.get('evaluation_seconds')))
            return recs, missing

        def check_table(self, recs):
            """Implementation checks with limit, source of the limit and observed maximum; the three reproduction rules are marked."""
            limits = {'frozen_exactness': TOL['frozen_exactness'], 'forward_error': self.args.exactness_tolerance,
                      'graph_total_vs_chain_frozen_residual': TOL['chain_identity'], 'feature_paths_vs_chain_frozen_linear': TOL['chain_identity'],
                      'real_chain_vs_root': TOL['real_chain_vs_root'], 'recompute_max_diff': TOL['recompute'], 'recompute_failures': 0}
            code = 'run_circuit_graph.py --exactness-tolerance (default 1e-3, the SST-2 Stage A value)'
            kept = 'no threshold in the SST-2 code; 1e-3 kept'
            source = {'frozen_exactness': code, 'forward_error': code, 'graph_total_vs_chain_frozen_residual': kept,
                      'feature_paths_vs_chain_frozen_linear': kept, 'real_chain_vs_root': kept,
                      'recompute_max_diff': 'SST-2 reuse rule (Notebook 23): < 1e-5', 'recompute_failures': 'must be 0'}
            agg, crow, reasons = {}, [], []
            for x in recs:
                for k, v in x['scores']['checks'].items():
                    agg.setdefault(k, []).append(v)
            for k, v in agg.items():
                if all(isinstance(e, bool) for e in v):
                    ok, val = all(v), f'{sum(v)}/{len(v)} true'
                else:
                    mx = float(np.max(v)); ok = mx <= limits.get(k, float('inf')); val = f'max {mx:.2e}'
                crow.append(dict(check=k, rule=RULES.get(k, ''), value=val, limit=limits.get(k, 'all true'), source=source.get(k, ''), rows=len(v), passed=ok))
                if not ok:
                    reasons.append(f'{k}: {val}')
            absent = [k for k in RULES if k not in agg]
            if recs and absent:
                reasons.append(f'reproduction rule not evaluated on any row: {absent}')
            rule = dict(definition='three numeric identities: all-paths scores = frozen chain; feature-path scores = linear graph chain; '
                                   'unfrozen chain = root value of the real model',
                        passed=bool(recs) and not absent and all(c['passed'] for c in crow if c['check'] in RULES),
                        observed={c['check']: c['value'] for c in crow if c['check'] in RULES})
            return crow, reasons, rule

        @staticmethod
        def check_lines(crow):
            L = ['| check | value | limit | source of the limit | rows | passed |', '|---|---|---|---|---:|---|']
            return L + [f"| {c['check']}{' — **' + c['rule'] + '**' if c['rule'] else ''} | {c['value']} | {c['limit']} | {c['source']} | {c['rows']} | "
                        f"{'yes' if c['passed'] else '**NO**'} |" for c in crow]

        # ------------------------------------------------------------ timing (before devcheck; rows are devcheck rows)
        def stage_timing(self):
            n = {r['sample_id']: len(self.tokenizer(r['text'])['input_ids']) for r in self.rows}
            order = sorted(self.rows, key=lambda r: (n[r['sample_id']], r['sample_id']))
            pick = []
            for q in (0, 1 / 3, 2 / 3, 1):
                r = order[round(q * (len(order) - 1))]
                if r not in pick:
                    pick.append(r)
            out = self.root_out / 'timing'
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / 'rows.json', dict(rule='token-development rows at length quantiles 0, 1/3, 2/3, 1 (shortest .. longest)',
                                               sample_ids=[r['sample_id'] for r in pick], tokens=[n[r['sample_id']] for r in pick]))
            say(f"TIMING rows (tokens): {[(r['sample_id'], n[r['sample_id']]) for r in pick]}")
            # same recompute rule as devcheck (first --repro-rows rows), so reusing these rows changes nothing
            self.process_rows(pick, {r['sample_id'] for r in self.rows[:self.args.repro_rows]}, 'TIMING', progress='progress_timing.json')
            self.timing_report()

        def timing_report(self):
            """Measured seconds per method and row; projected total of step 6 (official rows) and of the appendix (balanced rows)."""
            out = self.root_out / 'timing'
            if not (out / 'rows.json').exists():
                return
            picked = read_json(out / 'rows.json')['sample_ids']
            recs, _ = self.collect(self.dev_out, read_json(self.base / 'dev_pool.json')['token_dev'])
            recs = [x for x in recs if not x['scores']['failures'] and x['eval_seconds'] is not None]
            if not recs:
                return
            keys = SEVEN + ['official_evaluation']
            T = np.array([len(x['scores']['input_ids']) for x in recs], float)
            sec = {m: np.array([x['scores']['seconds'].get(m, 0.) for x in recs]) for m in SEVEN}
            sec['official_evaluation'] = np.array([x['eval_seconds'] for x in recs])

            def predict(y, lengths):
                L = np.clip(np.asarray(lengths, float), T.min(), T.max())
                if len(np.unique(T)) >= 3:
                    return np.maximum(np.polyval(np.polyfit(T, y, 2), L), 0.)
                return np.full(len(L), float(y.mean()))
            name = lambda k: f'{M[k]} {DESC[M[k]]}' if k in M else 'official Comp/Suff evaluation (all seven)'
            fmt = lambda v, k=2: f'{v:.{k}f}'
            lines = [f'# {self.args.dataset.upper()}: measured runtime of the seven methods and projected total', '',
                     f'Basis: {len(recs)} token-development rows (no test row is touched before step 6); the 4 designated timing rows are the '
                     f'shortest, 1/3, 2/3 and longest of the {len(read_json(self.base / "dev_pool.json")["token_dev"])} rows. Same calls as the pipeline stages.', '',
                     '## Measured seconds per row', '', '| row | tokens | ' + ' | '.join(M.get(k, 'eval') for k in keys) + ' | total |',
                     '|---|---:|' + '---:|' * (len(keys) + 1)]
            by_id = {x['row']['sample_id']: i for i, x in enumerate(recs)}
            for s in picked:
                if s in by_id:
                    i = by_id[s]
                    lines.append(f'| {s} | {int(T[i])} | ' + ' | '.join(fmt(sec[k][i]) for k in keys) + f' | {fmt(sum(sec[k][i] for k in keys))} |')
            proj = {}
            for es, label in (('official', 'step 6 main evaluation'), ('balanced', 'balanced appendix')):
                p = self.base / f'eval_rows_{es}.json'
                if not p.exists():
                    continue
                lengths = [r['token_count'] for r in read_json(p)['included']]
                hours = {k: float(predict(sec[k], lengths).sum() / 3600) for k in keys}
                proj[es] = dict(label=label, rows=len(lengths), tokens=dict(min=min(lengths), median=float(np.median(lengths)), max=max(lengths)),
                                hours=hours, total_hours=sum(hours.values()))
            lines += ['', '## Projected total', '', '| part | rows | ' + ' | '.join(M.get(k, 'eval') for k in keys) + ' | **total hours** |',
                      '|---|---:|' + '---:|' * (len(keys) + 1)]
            for es, v in proj.items():
                lines.append(f"| {v['label']} | {v['rows']} | " + ' | '.join(fmt(v['hours'][k]) for k in keys) + f" | **{fmt(v['total_hours'], 1)}** |")
            lines += ['', 'Method columns: ' + '; '.join(name(k) for k in keys) + '.',
                      f'Projection: least-squares quadratic in the token count fitted on the measured rows, evaluated at the token count of every '
                      f'evaluation row (clipped to the measured range {int(T.min())}–{int(T.max())} tokens) and summed. Not included: model and SAE loading, '
                      'the 20-row reuse check, reports. Step 6 computes the same scores through the pipeline stages (formal, tokens), whose per-row '
                      'bookkeeping differs slightly, so this is an estimate; the measured step time is in run_report.md.']
            write_json(out / 'timing.json', dict(basis_rows=len(recs), designated=picked, projected=proj,
                                                 measured=[dict(sample_id=x['row']['sample_id'], tokens=int(T[i]), seconds={k: float(sec[k][i]) for k in keys})
                                                           for i, x in enumerate(recs)]))
            (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            say(f"TIMING ({len(recs)} rows) -> {out / 'summary.md'}: " + '; '.join(f"{v['label']} {v['total_hours']:.1f} h" for v in proj.values()))

        # ------------------------------------------------------------ development check
        def stage_devcheck(self):
            self.process_rows(self.rows, {r['sample_id'] for r in self.rows[:self.args.repro_rows]}, 'DEVCHECK')

        def stage_devcheck_report(self):
            rep = self.out / 'report'; rep.mkdir(exist_ok=True)
            recs, missing = self.collect(self.out, self.rows)
            reasons = [f'{missing} rows not evaluated'] if missing else []
            nfail = sum(len(x['scores']['failures']) for x in recs)
            if nfail:
                reasons.append(f'{nfail} method failures: ' + '; '.join(f"{x['row']['sample_id']} {k}: {v[:120]}" for x in recs for k, v in x['scores']['failures'].items())[:600])
            if any(x['ev'] is None or set(SEVEN) - set(x['ev']['metrics']) for x in recs):
                reasons.append('a method is missing from the official evaluation')
            crow, bad, rule = self.check_table(recs)
            reasons += bad
            fmt = lambda v, k=4: '—' if v is None else f'{v:.{k}f}'
            lines = [f'# {self.args.dataset.upper()} development check: seven methods ({len(recs)} of {len(self.rows)} token-development rows)', '',
                     'Sanity check only: same calls as the pipeline stages; these numbers select nothing.', '',
                     '## Implementation checks (limit, where the limit comes from, observed maximum)', '',
                     f"Reproduction rule check ({rule['definition']}): **{'passed' if rule['passed'] else 'FAILED'}**.", ''] + self.check_lines(crow)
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
            write_json(rep / 'checks.json', dict(passed=not reasons, reasons=reasons, checks=crow, reproduction_rule=rule, n_rows=len(recs),
                                                 method_failures=nfail, tolerances=TOL))
            lines += ['', f"**Check {'PASSED' if not reasons else 'FAILED'}**" + ('' if not reasons else ': ' + '; '.join(reasons))]
            (rep / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            say(f"DEVCHECK {'PASSED' if not reasons else 'FAILED: ' + '; '.join(reasons)} -> {rep / 'summary.md'}")
            self.timing_report()          # projection refined with every development row

        # ------------------------------------------------------------ shared report blocks
        def sst2(self):
            """SST-2 per-row results of the same seven methods (read only), same bootstrap."""
            if not hasattr(self, '_sst2'):
                sb = ROOT / 'results' / 'bert' / 'bert_sst2' / 'official_protocol' / 'first_1000_test' / 'all'
                sset = ROOT / 'results' / 'bert_topk' / 'bert_sst2' / self.args.sae_set
                svals, ssecs, sids, smiss = {}, {}, [], []
                if (sb / 'sample_alignment.json').exists():
                    s_rows = [dict(sample_id=r['sample_id'], original_index=r['dataset_index']) for r in read_json(sb / 'sample_alignment.json')['included']]
                    som, smiss, ssecs = load_metrics(s_rows, sb, sset / 'concept_pipeline' / 'v1', sset / 'circuit_graphs' / 'v1', 'bert_sst2', read_json)
                    sids = [r['sample_id'] for r in s_rows if r['sample_id'] in som]
                    svals = {m: {k: [som[s][m][k] for s in sids] for k in ('comp', 'suff')} for m in SEVEN}
                check = {m: (round(float(np.mean(svals[m]['comp'])), 4), round(float(np.mean(svals[m]['suff'])), 4)) for m in SEVEN} if sids else {}
                match = bool(sids) and all(abs(check[m][i] - SST2_EXPECTED[m][i]) < 6e-5 for m in SEVEN for i in (0, 1))
                self._sst2 = dict(vals=svals, secs=ssecs, ids=sids, missing=smiss, check=check, match=match,
                                  res=comparisons(svals) if sids else {}, table={r['id']: r for r in main_table(svals, ssecs)} if sids else {})
            return self._sst2

        def result_blocks(self, vals, secs, n, out, D):
            """Main table, V1-V5 with verdicts, SST-2 side by side, conclusion.  Returns (lines, verdict rows)."""
            fmt = lambda v, k=4: '—' if v is None else f'{v:.{k}f}'
            ci = lambda r, k: f"{fmt(r[k])} [{fmt(r[k + '_lo'])}, {fmt(r[k + '_hi'])}]"
            cell = lambda r, k: '—' if k not in r else ci(r, k)
            S = self.sst2()
            trows = main_table(vals, secs)
            write_csv(out / 'main_table.csv', trows)
            tj = self.root_out / 'timing' / 'timing.json'          # fallback for methods whose stage records no seconds
            meas = read_json(tj)['measured'] if tj.exists() else []
            dev = {m: float(np.mean([x['seconds'][m] for x in meas])) for m in SEVEN if meas and m in meas[0]['seconds']}
            sec_cell = lambda r: (fmt(r['seconds_per_row'], 2) if r['seconds_per_row'] is not None else
                                  f"{dev[r['method']]:.2f} (dev rows)" if r['method'] in dev else 'not recorded')
            lines = [f'## Main table ({D}, N = {n}; paired bootstrap 95% CI, {REPS:,} resamples)', '',
                     '| # | method | Comp [95% CI] | Suff [95% CI] | ΔComp vs M1 | ΔSuff vs M1 | ΔComp vs M2 | ΔSuff vs M2 | s / row |', '|---|---|---|---|---|---|---|---|---:|']
            for r in trows:
                lines.append(f"| {r['id']} | {r['description']} | {ci(r, 'comp')} | {ci(r, 'suff')} | {cell(r, 'd_comp_vs_M1')} | {cell(r, 'd_suff_vs_M1')} | "
                             f"{cell(r, 'd_comp_vs_M2')} | {cell(r, 'd_suff_vs_M2')} | {sec_cell(r)} |")
            lines += ['', 's / row: measured in the stage that computed the scores; "(dev rows)" = the tokens stage records no per-method time, so the '
                          'step-5 measurement on the 64 development rows is shown.']
            res = comparisons(vals)
            vrows = []
            for name, a, b, kind, desc in CHECKS:
                r, s = res[name], S['res'].get(name)
                vrows.append(dict(r, sst2_d_comp=s and s['d_comp'], sst2_d_comp_lo=s and s['d_comp_lo'], sst2_d_comp_hi=s and s['d_comp_hi'],
                                  sst2_d_suff=s and s['d_suff'], sst2_d_suff_lo=s and s['d_suff_lo'], sst2_d_suff_hi=s and s['d_suff_hi'],
                                  same_direction_as_sst2=(r['d_comp'] > 0) == (r['sst2_sign_comp'] > 0) and (r['d_suff'] > 0) == (r['sst2_sign_suff'] > 0)))
            write_csv(out / 'checks_v1_v5.csv', vrows)
            sgn = lambda x: '+' if x > 0 else '−'
            lines += ['', f'## V1–V5 (a − b; {D} and SST-2 with the same bootstrap)', '',
                      f'| check | comparison | {D} ΔComp [95% CI] | {D} ΔSuff [95% CI] | SST-2 ΔComp [95% CI] | SST-2 ΔSuff [95% CI] | SST-2 direction (Comp, Suff) | p Holm | verdict |',
                      '|---|---|---|---|---|---|---|---:|---|']
            for v in vrows:
                sc = '—' if v['sst2_d_comp'] is None else f"{fmt(v['sst2_d_comp'])} [{fmt(v['sst2_d_comp_lo'])}, {fmt(v['sst2_d_comp_hi'])}]"
                ss = '—' if v['sst2_d_suff'] is None else f"{fmt(v['sst2_d_suff'])} [{fmt(v['sst2_d_suff_lo'])}, {fmt(v['sst2_d_suff_hi'])}]"
                lines.append(f"| {v['check']}{' (**main**)' if v['main_test'] else ''} | {v['a']} vs {v['b']}: {v['description']} | "
                             f"{fmt(v['d_comp'])} [{fmt(v['d_comp_lo'])}, {fmt(v['d_comp_hi'])}] | {fmt(v['d_suff'])} [{fmt(v['d_suff_lo'])}, {fmt(v['d_suff_hi'])}] | "
                             f"{sc} | {ss} | {sgn(v['sst2_sign_comp'])}, {sgn(v['sst2_sign_suff'])} | {fmt(v['p_holm']) if v['main_test'] else 'descriptive'} | "
                             f"{'**' + v['verdict'] + '**' if v['main_test'] else v['verdict']} |")
            lines += ['', f'V4 is judged on Suff only (its Comp columns are informative). p Holm: V1 = larger of the Comp / Suff p-values, V4 = Suff p-value, '
                          f'Holm over the two; "reproduced" needs adjusted p < {ALPHA}.',
                      '', '## SST-2 vs ' + D + ' side by side', '', f'| # | method | SST-2 Comp | {D} Comp | SST-2 Suff | {D} Suff |', '|---|---|---:|---:|---:|---:|']
            for r in trows:
                s = S['table'].get(r['id'])
                lines.append(f"| {r['id']} | {r['description']} | {ci(s, 'comp') if s else fmt(SST2_EXPECTED[r['method']][0])} | {ci(r, 'comp')} | "
                             f"{ci(s, 'suff') if s else fmt(SST2_EXPECTED[r['method']][1])} | {ci(r, 'suff')} |")
            lines += ['', (f"SST-2 rows: N = {len(S['ids'])} (missing {len(S['missing'])}); recomputed means reproduce last week's table: "
                           f"{'yes' if S['match'] else 'NO: ' + str(S['check'])}." if S['ids'] else
                           "SST-2 per-row results are not available here: SST-2 columns show last week's table without CIs.")]
            main = [v for v in vrows if v['main_test']]
            lines += ['', '**Replication conclusion (main tests, Holm over V1 and V4)**: ' + '; '.join(
                          f"{v['check']} ({v['a']} vs {v['b']}) — {v['verdict']} (p Holm {fmt(v['p_holm'])})" for v in main) + '.',
                      '', 'Descriptive checks (do not enter the conclusion): ' + '; '.join(f"{v['check']} — {v['verdict']}" for v in vrows if not v['main_test']) + '.']
            return lines, vrows

        def sae_lines(self):
            """Two SAE versions (comparison.md of step 1), CLS VE per layer of the main set, which methods it affects."""
            vd = self.set_dir / 'sae_versions'
            if not (vd / 'comparison.md').exists():
                return []
            lines = ['## SAE training budget and quality (two versions, step 1)', ''] + (vd / 'comparison.md').read_text(encoding='utf-8').splitlines()[2:] + ['']
            if (vd / 'comparison.json').exists():
                dec = read_json(vd / 'comparison.json')
                main = dec['layers'][dec['chosen']]
                low = [f'L{l}' for l in range(12) if main[str(l)]['cls_ve'] < .8]
                lines += [f"CLS VE of the main set ({dec['chosen']}) per layer: " + ', '.join(f"L{l} {main[str(l)]['cls_ve']:.3f}" for l in range(12))
                          + f". Below 0.8: {', '.join(low) or 'none'}.",
                          'Which methods this affects: M6 (feature paths) and M7 (pruned circuit) route the attribution through SAE features of every layer, '
                          'so at the [CLS] position of the early layers they are affected by the weaker reconstruction (the part the SAE misses sits in '
                          'error nodes, which feature paths leave out). M1–M5 are not affected: M1 uses no SAE, M2–M4 read Layer 11 only, and M5 (all paths) '
                          'includes the error nodes, so its decomposition stays exact.', '']
            return lines

        def smoke_lines(self):
            p = self.graph / 'smoke_checks.json'
            if not p.exists():
                return []
            L = ['Step 4 smoke (2 development rows) and official cross-check:', '', '| check | observed max | threshold | source of the threshold | passed |', '|---|---|---|---|---|']
            return L + [f"| {c['check']} | {c['observed']} | {c['threshold']} | {c['source']} | {'yes' if c['passed'] else '**NO**'} |" for c in read_json(p)['checks']] + ['']

        # ------------------------------------------------------------ final report (main protocol)
        def stage_report(self):
            ev = read_json(self.base / 'eval_rows_official.json')
            rows = ev['included']
            alti = P.alti_dir(self.args.dataset, 'official', ROOT)
            om, missing, secs = load_metrics(rows, alti, self.pipe, self.graph, f'bert_{self.args.dataset}', read_json)
            ids = [r['sample_id'] for r in rows if r['sample_id'] in om]
            vals = {m: {k: [om[s][m][k] for s in ids] for k in ('comp', 'suff')} for m in SEVEN}
            D = self.args.dataset.upper()
            prot = read_json(alti / 'summary.json') if (alti / 'summary.json').exists() else {}
            lines = [f'# {D}: generalisation of the seven SST-2 methods ({self.args.sae_set})', ''] + PREREG + NUMBERING + ENGINEERING + [
                '## Data', '',
                f"{ev['description']}.", f"Considered {ev['considered']} rows, skipped {ev['n_skipped']} (> 200 tokens), **final N = {len(ids)}** "
                f"(evaluated rows of all seven methods; missing: {len(missing)}).",
                f"Gold labels of the evaluated rows: {ev['gold_label_counts']} (the HF IMDB test split is ordered by label, so the official "
                f"first-1000 protocol contains only label-0 reviews; the label-balanced appendix is `seven_methods/{APPENDIX_RUN}/report/summary.md`); "
                f"predicted classes: {prot.get('predicted_class_counts', '—')}.",
                'Same rows, same model, same target (original prediction) for every method; official ALTI evaluator (bins 1/5/10/20/50 %, five drops / 6). '
                'Test rows are computed in step 6 only.', '']
            lines += self.sae_lines()
            lines += ['## Checks: thresholds and observed maxima', ''] + self.smoke_lines()
            dc = self.dev_out / 'report' / 'checks.json'
            if dc.exists():
                d = read_json(dc)
                rule = d.get('reproduction_rule', {})
                lines += [f"Step 5 development check ({d['n_rows']} rows, method failures {d['method_failures']}): {'passed' if d['passed'] else 'FAILED'}. "
                          f"Reproduction rule check ({rule.get('definition', '')}): {'passed' if rule.get('passed') else 'FAILED'}.", ''] + self.check_lines(d['checks']) + ['']
            if not ids:
                (self.out / 'summary.md').write_text('\n'.join(lines + ['No evaluated rows.']), encoding='utf-8')
                write_json(self.out / 'complete.json', dict(passed=False, reasons=['no evaluated rows']))
                return
            block, vrows = self.result_blocks(vals, secs, len(ids), self.out, D)
            lines += block
            tj = self.root_out / 'timing' / 'timing.json'
            if tj.exists():
                t = read_json(tj)['projected'].get('official')
                if t:
                    lines += ['', f"Runtime: projected before step 6 from {read_json(tj)['basis_rows']} development rows: {t['total_hours']:.1f} h for the "
                                  f"{t['rows']} rows (`seven_methods/timing/summary.md`); measured step time: run_report.md."]
            (self.out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            reasons = [f'{len(missing)} evaluation rows missing for some method'] if missing else []
            write_json(self.out / 'complete.json', dict(passed=not reasons, reasons=reasons, N=len(ids), skipped=ev['n_skipped'],
                                                        sst2_reproduced=self.sst2()['match'],
                                                        main_tests={v['check']: dict(verdict=v['verdict'], p_holm=v['p_holm']) for v in vrows if v['main_test']},
                                                        descriptive={v['check']: v['verdict'] for v in vrows if not v['main_test']}))
            say(f"REPORT -> {self.out / 'summary.md'} (N = {len(ids)}, missing {len(missing)})")
            print('\n'.join(lines))

        # ------------------------------------------------------------ label-balanced appendix (after the main results)
        def stage_appendix(self):
            self.process_rows(self.rows, set(), 'APPENDIX')

        def stage_appendix_report(self):
            rep = self.out / 'report'; rep.mkdir(exist_ok=True)
            ev = read_json(self.base / 'eval_rows_balanced.json')
            recs, missing = self.collect(self.out, self.rows)
            reasons = [f'{missing} rows not evaluated'] if missing else []
            nfail = sum(len(x['scores']['failures']) for x in recs)
            if nfail:
                reasons.append(f'{nfail} method failures')
            good = [x for x in recs if x['ev'] and not set(SEVEN) - set(x['ev']['metrics'])]
            if len(good) != len(recs):
                reasons.append('a method is missing from the official evaluation')
            crow, bad, rule = self.check_table(recs)
            reasons += bad
            D = self.args.dataset.upper()
            fmt = lambda v, k=4: '—' if v is None else f'{v:.{k}f}'
            labels = [x['row']['label'] for x in good]
            lines = [f'# {D} appendix: the seven methods on label-balanced rows ({self.args.sae_set})', '',
                     'Appendix to the main report (`seven_methods/report/summary.md`). The replication conclusion rests on the main protocol; the same '
                     'tables and the same criteria are computed here to see whether the picture changes once positive reviews are included.', '',
                     '## Data', '', f"{ev['description']}.",
                     f"Considered {ev['considered']} rows, skipped {ev['n_skipped']} (> 200 tokens), **N = {len(good)}** (missing {missing}); "
                     f"gold labels: {{'0': {labels.count(0)}, '1': {labels.count(1)}}}. All seven methods are computed on every row with the calls of the "
                     'development check (the same calls as the pipeline stages).', '',
                     '## Implementation checks on these rows', '',
                     f"Reproduction rule check ({rule['definition']}): **{'passed' if rule['passed'] else 'FAILED'}**. Method failures: {nfail}.", ''] + self.check_lines(crow) + ['']
            vrows = []
            if good:
                vals = {m: {k: [x['ev']['metrics'][m][k] for x in good] for k in ('comp', 'suff')} for m in SEVEN}
                secs = {m: [x['scores']['seconds'][m] for x in good if m in x['scores']['seconds']] for m in SEVEN}
                block, vrows = self.result_blocks(vals, secs, len(good), rep, f'{D} balanced')
                lines += block
                lines += ['', '## By gold label (means)', '', '| # | method | Comp label 0 | Comp label 1 | Suff label 0 | Suff label 1 |', '|---|---|---:|---:|---:|---:|']
                by = lambda m, k, lab: [x['ev']['metrics'][m][k] for x in good if x['row']['label'] == lab]
                mean = lambda v: fmt(float(np.mean(v))) if v else '—'
                for m in SEVEN:
                    lines.append(f"| {M[m]} | {DESC[M[m]]} | {mean(by(m, 'comp', 0))} | {mean(by(m, 'comp', 1))} | {mean(by(m, 'suff', 0))} | {mean(by(m, 'suff', 1))} |")
                # rows shared with the main protocol: the two code paths (pipeline stages vs these calls) must agree
                official = read_json(self.base / 'eval_rows_official.json')['included']
                om, _, _ = load_metrics(official, P.alti_dir(self.args.dataset, 'official', ROOT), self.pipe, self.graph, '', read_json)
                shared = [x for x in good if x['row']['sample_id'] in om]
                if shared:
                    diff = {m: max(abs(x['ev']['metrics'][m][k] - om[x['row']['sample_id']][m][k]) for x in shared for k in ('comp', 'suff')) for m in SEVEN}
                    lines += ['', f'## Cross-check against the main results ({len(shared)} rows are in both sets)', '',
                              'Max |Comp / Suff difference| between this appendix and the main results on the shared rows: '
                              + ', '.join(f'{M[m]} {diff[m]:.1e}' for m in SEVEN) + '.']
                    write_json(rep / 'cross_check.json', dict(shared_rows=len(shared), max_abs_diff={M[m]: diff[m] for m in SEVEN}))
            write_json(rep / 'complete.json', dict(passed=not reasons, reasons=reasons, N=len(good), skipped=ev['n_skipped'], method_failures=nfail,
                                                   reproduction_rule=rule, checks=crow,
                                                   main_tests={v['check']: dict(verdict=v['verdict'], p_holm=v['p_holm']) for v in vrows if v['main_test']}))
            lines += ['', f"**Appendix {'complete' if not reasons else 'INCOMPLETE'}**" + ('' if not reasons else ': ' + '; '.join(reasons))]
            (rep / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            say(f"APPENDIX REPORT -> {rep / 'summary.md'} (N = {len(good)}, missing {missing})")

    return Runner


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--dataset', required=True)
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--graph-run', default='v1')
    p.add_argument('--dev-run', default='devcheck_v1')
    p.add_argument('--stage', choices=['timing', 'devcheck', 'devcheck_report', 'report', 'appendix', 'appendix_report'], required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--repro-rows', type=int, default=8, help='devcheck: rows whose seven scores are recomputed and compared')
    p.add_argument('--batch', type=int, default=256, help='v0 VJP batch (engineering only)')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    a = p.parse_args()
    Runner = build(a)
    from sfc_alti.io_utils import read_json, write_json
    compute = a.stage in ('timing', 'devcheck', 'appendix')
    runner = Runner(a, load=compute)
    if compute:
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
