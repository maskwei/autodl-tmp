#!/usr/bin/env python3
"""Confirmatory evaluation on the official SST-2 test first 1000 (once; the source of the paper's main table).

Methods and settings are the versions fixed on the development set; nothing is added, tuned or changed here.
Comparable with Stage A's token table (Notebook 21, run_circuit_graph.py --stage tokens: original_alti,
sfc_concept_ig, graph_total, graph_feature_paths, graph_circuit), which is reused after a check.

Stages
  verify       settings of last week's run vs this run (item by item); reuse check: 20 fixed rows, token scores of
               M5 / M6 recomputed (max |diff| < 1e-5 to reuse), plus last week's table reproduced from the saved
               per-sample AUPC and the official evaluator re-run on the 20 rows (informative; an evaluator mismatch
               forces recomputing all reused methods)
  test1000     new methods M3, M4, M7, M8 (exactly the development versions), the real per-token effects, and any
               reused method the check rejected; official Comp/Suff
  report_test  main table M1-M9, pre-registered H1-H4 (non-inferiority, Holm), secondary comparisons, (f), seconds
  secant_diag  development rows only (separate run id): completeness error of the secant linearisation split by
               component (GELU secant / mean patterns / mean LN denominators)
  secant_cons  development rows only: conservative secant linearisation (exact-difference rules for attention and
               LN, exact GELU secant; token_sources.conservative_scores), Comp / Suff / completeness vs C-8 and
               method 8.  Not part of the test evaluation.

Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (test1000_final; secant_diag_v1)
Last week's results are read only.
"""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sfc_concept_ig_workflow as wf          # noqa: E402
import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
from official_comp_suff import official_scores                                       # noqa: E402
from topk_concept_pipeline import PreActivationReadout                               # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash, bootstrap_ci    # noqa: E402
from sfc_alti.model_loader import load_model, encode                                 # noqa: E402
from sfc_alti.data_loader import text_hash                                           # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path, ARCH      # noqa: E402
from sfc_alti.concept_integrated_gradients import ConceptIG, NUMERICS                # noqa: E402
from sfc_alti import attribution_graph as A                                          # noqa: E402
from sfc_alti import adaptive_circuit as C                                           # noqa: E402
from sfc_alti import token_sources as TS                                             # noqa: E402

BASE = ROOT / 'results' / 'bert' / 'bert_sst2'
STAGES = ['verify', 'test1000', 'report_test', 'secant_diag', 'secant_cons']
CODE = ['scripts/run_token_test1000.py', 'sfc_alti/token_sources.py', 'sfc_alti/attribution_graph.py', 'sfc_alti/adaptive_circuit.py',
        'sfc_alti/concept_integrated_gradients.py', 'scripts/sfc_concept_ig_workflow.py', 'scripts/official_comp_suff.py']
OLD5 = ['original_alti', 'sfc_concept_ig', 'graph_total', 'graph_feature_paths', 'graph_circuit']
GRAPH3 = ['graph_total', 'graph_feature_paths', 'graph_circuit']
NEW4 = ['real_ig', 'graph_total_margin', 'fo_prefix0.7', 'secant_feature_paths']
M = {'original_alti': 'M1', 'sfc_concept_ig': 'M2', 'real_ig': 'M3', 'graph_total_margin': 'M4', 'graph_total': 'M5',
     'graph_feature_paths': 'M6', 'fo_prefix0.7': 'M7', 'secant_feature_paths': 'M8', 'graph_circuit': 'M9'}
ALL9 = sorted(M, key=lambda k: int(M[k][1:]))
METHOD_TABLE = [
    ('M1', 'ALTI', 'baseline', 'reused (last week)'),
    ('M2', 'Concept IG (Part 1)', 'baseline', 'reused (last week)'),
    ('M3', 'real-model IG (x0 space, [MASK] baseline, 64 nodes)', 'baseline', 'new'),
    ('M4', 'frozen graph, all paths, logit-margin target', 'LRP-style baseline', 'new'),
    ('M5', 'frozen graph, all paths, concept root', 'CRP-style baseline (top level concept-conditioned); rule candidate (highest Comp)', 'reused graph_total'),
    ('M6', 'feature paths (method 8)', 'paper method (SAE features only, layer by layer)', 'reused graph_feature_paths'),
    ('M7', 'adaptive feature circuit, prefix 0.7', 'paper method (layer-wise circuit); circuit configuration fixed after the development round', 'new'),
    ('M8', 'secant linearisation, feature paths (C-8, development version unchanged)', 'rule candidate (lowest Suff)', 'new'),
    ('M9', 'v0 pruned circuit', 'reference', 'reused graph_circuit'),
]
DELTA = .02
REPS = 10000
HYP = [('H1', 'fo_prefix0.7', 'graph_total', 'M7 (layer-wise circuit) vs M5 (top-level conditioning)'),
       ('H2', 'fo_prefix0.7', 'graph_total_margin', 'M7 vs M4 (LRP-style)'),
       ('H3', 'graph_feature_paths', 'graph_total_margin', 'M6 (feature paths) vs M4'),
       ('H4', 'secant_feature_paths', 'graph_total_margin', 'M8 (secant) vs M4')]
SECONDARY = [('graph_total', 'graph_total_margin', 'M5 vs M4: concept root vs logit target'),
             ('fo_prefix0.7', 'graph_circuit', 'M7 vs M9: adaptive circuit vs v0 circuit')]
DEV_KEY = {'original_alti': 'original_alti', 'sfc_concept_ig': 'concept_ig', 'graph_total': 'graph_total', 'graph_feature_paths': 'graph_feature_paths',
           'graph_circuit': 'circuit_v0', 'secant_feature_paths': 'secant_feature_paths', 'fo_prefix0.7': 'fo_prefix0.7',
           'graph_total_margin': 'graph_total_margin', 'real_ig': 'real_ig'}
PREREG = (['## Methods and pre-registered hypotheses (written before the run; not changed afterwards)', '',
           '| # | method | role | source |', '|---|---|---|---|'] + [f'| {a} | {b} | {c} | {d} |' for a, b, c, d in METHOD_TABLE] + [
          '', 'Data: GLUE SST-2 test first 1000 (rows of Part 1 and Stage A).  Evaluation: official ALTI evaluator, deletion bins',
          '1/5/10/20/50 %, as Part 1.  SAE topk_k64_x16; root = Layer-11 causally weighted concept metric over the active concepts',
          '(except M4: logit margin).', '',
          f'Non-inferiority margin δ = {DELTA} (Comp).  Paired bootstrap 95% CIs with {REPS:,} resamples (seed 42) for every difference.',
          '- H1: M7 (layer-wise circuit) vs M5 (top-level conditioning): Suff significantly lower, and the lower CI bound of ΔComp > −δ.',
          '- H2: M7 vs M4 (LRP-style): as H1.',
          '- H3: M6 (feature paths) vs M4: as H1.',
          '- H4: M8 (secant) vs M4: as H1.',
          'The Suff superiority tests of H1-H4 are Holm-corrected (one-sided paired bootstrap p; raw and adjusted p reported).',
          'Secondary (uncorrected, descriptive): every method vs M1 (ALTI) and M2 (Concept IG); M5 vs M4 (concept root vs logit target);',
          'M7 vs M9 (adaptive vs v0 circuit).',
          'M5 and M6 were evaluated on these rows by Stage A before the development round (not blind).', ''])


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def sample_dir(row):
    return f"sample_{row['original_index']:05d}"


def boot(x, reps=REPS, seed=42):
    """Paired bootstrap of a per-row array: mean, 95% CI, one-sided p for 'mean < 0' = (#{means >= 0} + 1) / (reps + 1)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for s in range(0, reps, 1000):
        idx = rng.integers(0, len(x), (min(1000, reps - s), len(x)))
        means[s:s + len(idx)] = x[idx].mean(1)
    return dict(mean=float(x.mean()), ci_low=float(np.quantile(means, .025)), ci_high=float(np.quantile(means, .975)),
                p_less=float((np.sum(means >= 0) + 1) / (reps + 1)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.] * len(ps), 0.
    for k, i in enumerate(order):
        run = max(run, min(1., (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


class Runner:
    def __init__(self, args):
        self.args = args
        manifest = read_json(BASE / 'manifest.json')
        cfg = dict(manifest['config'])
        cfg['activation_floor'] = float(cfg['activation_floor'])
        cfg['revision'] = manifest['model']['resolved_revision']
        cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        self.cfg = cfg
        self.model, self.tokenizer, self.metadata = load_model(cfg)
        if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
            raise ValueError('frozen classifier differs from the manifest')
        self.set_dir = sae_set_root(BASE, args.sae_set)
        self.pipe = self.set_dir / 'concept_pipeline' / args.pipeline_run
        self.stage_a = self.set_dir / 'circuit_graphs' / args.stage_a_run
        self.completions = {l: read_json(completion_path(BASE, cfg, l, args.sae_set)) for l in range(12)}
        self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
        self.weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
        sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
        self.selected, self.matched = [int(f) for f in sel['selected']['11']], [int(f) for f in sel['activation_matched']['11']]
        pi = read_json(self.pipe / 'identity.json')
        self.numerics = {**NUMERICS, 'steps': pi['ig_steps'], 'max_steps': pi['ig_max_steps']}
        self.readout = pi['ig_readout']
        self.out = self.set_dir / 'token_sources' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        diag = args.stage in ('secant_diag', 'secant_cons')
        identity = dict(kind='secant_diag' if diag else 'test1000_final', stage_a_run=args.stage_a_run, pipeline_run=args.pipeline_run,
                        model=self.metadata['model_fingerprint'], sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'))
        if diag:
            identity.update(dev_rows=args.dev_source_rows, dev_table=args.dev_source, softmax_nodes=args.softmax_nodes)
        else:
            identity.update(methods=METHOD_TABLE, delta=DELTA, bootstrap=REPS, hypotheses=HYP, real_ig_nodes=64,
                            verify_rows=args.verify_rows, verify_seed=args.verify_seed)
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs: use a new --run-id')
        write_json(path, identity)
        self.engine = None

    # ------------------------------------------------------------------ helpers
    def test_rows(self):
        """Exactly run_circuit_graph.test_rows: GLUE test first 1000 within max_length (aligned with the ALTI baseline)."""
        from datasets import Dataset
        test = Dataset.from_file(str(next((ROOT / 'cache' / 'datasets' / 'glue' / 'sst2').rglob('glue-test.arrow'))))
        rows = []
        for i in range(1000):
            s = test[i]['sentence']
            if len(self.tokenizer(s)['input_ids']) <= self.cfg['max_length']:
                rows.append(dict(sample_id=f'sst2:official_test:{i}', original_index=i, text=s, text_hash=text_hash(s)))
        return rows

    def frozen(self, text, root='concept'):
        batch = encode(self.tokenizer, text, self.cfg, self.cfg['device'])
        with torch.no_grad():
            target = int(self.model(**batch).logits.argmax(-1))
        concepts = list(zip(self.selected, self.weights['coefficients'][str(target)])) if root == 'concept' else None
        return A.FrozenBert(self.model, self.saes, batch, concepts), batch

    def concept_ig(self):
        if self.engine is None:
            sae = self.saes[11]
            if self.readout == 'preact' and self.completions[11].get('arch') == ARCH:
                sae = PreActivationReadout(sae)
            self.engine = ConceptIG(self.model, self.tokenizer, sae, self.selected, self.matched, self.weights, self.numerics)
        return self.engine

    def old_metrics(self, rows):
        """Last week's per-sample Comp/Suff of the five reused methods, exactly as run_circuit_graph.token_report reads them."""
        align = read_json(wf.OLD / 'sample_alignment.json')
        pos = {r['sample_id']: i for i, r in enumerate(align['included'])}
        old = read_json(wf.OLD / 'per_sample_metrics.json')
        out = {}
        for row in rows:
            p = self.stage_a / 'tokens' / sample_dir(row) / 'official_metrics.json'
            ig = self.pipe / 'concept_ig' / 'formal' / sample_dir(row) / 'official_metrics.json'
            if not p.exists() or not ig.exists():
                continue
            ev = read_json(p)['evaluation']['metrics']
            igm = read_json(ig)['evaluation']['metrics']['sfc_concept_ig']
            j = pos[row['sample_id']]
            out[row['sample_id']] = {m: {k: ev[m][k] for k in ('comp', 'suff')} for m in GRAPH3}
            out[row['sample_id']]['original_alti'] = {k: old['ours'][k]['per_sample'][j] for k in ('comp', 'suff')}
            out[row['sample_id']]['sfc_concept_ig'] = {k: igm[k] for k in ('comp', 'suff')}
        return out

    def old_scores(self, row):
        sc = read_json(self.stage_a / 'tokens' / sample_dir(row) / 'scores.json')['methods']
        res = {m: sc[m]['scores'] for m in GRAPH3}
        res['original_alti'] = read_json(wf.OLD / 'attributions' / f"{sample_dir(row)}.json")['methods']['original_alti']['scores']
        res['sfc_concept_ig'] = read_json(self.pipe / 'concept_ig' / 'formal' / sample_dir(row) / 'sfc_concept_ig.json')['result']['scores']
        return res

    @staticmethod
    def last_week_table(vals, refs):
        """token_report's arithmetic (bootstrap_ci defaults: seed 42, 1000 resamples), to reproduce last week's table."""
        rows = []
        N = len(next(iter(vals.values()))['comp'])
        for m, v in vals.items():
            r = dict(method=m, N=N)
            for kind in ('comp', 'suff'):
                own = bootstrap_ci(v[kind]); r.update({kind: own['mean'], f'{kind}_ci_low': own['ci_low'], f'{kind}_ci_high': own['ci_high']})
                for ref in refs:
                    if m != ref and N:
                        d = bootstrap_ci(np.asarray(v[kind]) - np.asarray(vals[ref][kind]))
                        r.update({f'delta_{kind}_vs_{ref}': d['mean'], f'delta_{kind}_vs_{ref}_ci_low': d['ci_low'],
                                  f'delta_{kind}_vs_{ref}_ci_high': d['ci_high']})
            rows.append(r)
        return rows

    # ------------------------------------------------------------------ verify
    def stage_verify(self):
        a = self.args
        d = self.out / 'verify'
        d.mkdir(exist_ok=True)
        ida = read_json(self.stage_a / 'identity.json')
        st = read_json(self.stage_a / 'status.json')
        rows = self.test_rows()
        align = read_json(wf.OLD / 'sample_alignment.json')
        items = []

        def item(name, last, now, ok, kind='required', note=''):
            items.append(dict(item=name, last_week=last, this_run=now, consistent=ok, kind=kind, note=note))
        item('model (fingerprint)', ida['model'], self.metadata['model_fingerprint'], ida['model'] == self.metadata['model_fingerprint'],
             note='textattack/bert-base-uncased-SST-2 (manifest)')
        item('SAE set', ida['sae_set'], a.sae_set, ida['sae_set'] == a.sae_set)
        now_hashes = {str(l): c['checkpoint_sha256'] for l, c in self.completions.items()}
        item('SAE checkpoints (12 layers, sha256)', canonical_hash(ida['sae_hashes'])[:16], canonical_hash(now_hashes)[:16], ida['sae_hashes'] == now_hashes)
        item('Part-1 pipeline run', ida['pipeline_run'], a.pipeline_run, ida['pipeline_run'] == a.pipeline_run)
        wsha = wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
        item('L11 Top-32 concepts + class-conditional causal weights (sha256)', ida['weights_sha256'][:16], wsha[:16], ida['weights_sha256'] == wsha)
        item('root', ida['root'], 'concept (active concepts, weighted pre-activation)', ida['root'] == 'concept')
        item('M9 thresholds (node / edge)', f"{ida['token_node_threshold']} / {ida['edge_threshold']}", '0.8 / 0.98',
             ida['token_node_threshold'] == .8 and ida['edge_threshold'] == .98)
        ids_ok = [r['sample_id'] for r in rows] == [r['sample_id'] for r in align['included']]
        bad = [r['sample_id'] for r in rows
               if read_json(self.stage_a / 'tokens' / sample_dir(r) / 'scores.json')['input_ids'] != self.tokenizer(r['text'])['input_ids']]
        item('data rows (GLUE test first 1000: rows, order, tokenisation, max_length)', f"{len(align['included'])} rows", f"{len(rows)} rows",
             ids_ok and not bad, note=f'token-id mismatches: {len(bad)}')
        code_then = st['tokens']['code_sha256']['sfc_alti/attribution_graph.py']
        item('frozen local model code (attribution_graph.py sha256)', code_then[:16], wf.file_hash(ROOT / 'sfc_alti/attribution_graph.py')[:16], None,
             'checked', 'file changed since; decided by recomputing M5 / M6 on 20 rows')
        item('evaluator (official aupc; bins 1/5/10/20/50 %, max_len 200, max_skip 30)', 'official_evaluate', 'official_evaluate', None,
             'checked', 'decided by re-running the evaluator on the 20 rows')
        item("last week's table (bootstrap seed 42, 1000 resamples)", 'token_comp_suff.csv', 'reproduced from per-sample AUPC', None,
             'checked', 'informative')
        # ---- last week's table, digit by digit
        import csv
        om = self.old_metrics(rows)
        vals = {m: {k: [om[s][m][k] for s in om] for k in ('comp', 'suff')} for m in GRAPH3 + ['original_alti', 'sfc_concept_ig']}
        rep_rows = self.last_week_table(vals, ('original_alti', 'sfc_concept_ig'))
        saved = {r['method']: r for r in csv.DictReader(open(self.stage_a / 'report' / 'token_comp_suff.csv'))}
        diffs = []
        for r in rep_rows:
            s = saved.get(r['method'], {})
            for k, v in r.items():
                if k == 'method' or v is None:
                    continue
                sv = s.get(k)
                if sv in (None, '') or f'{float(sv):.4f}' != f'{float(v):.4f}':
                    diffs.append(dict(method=r['method'], field=k, saved=sv, reproduced=v))
        # ---- 20 fixed rows: M5 / M6 token scores; evaluator re-run
        rng = np.random.default_rng(a.verify_seed)
        pick = sorted(rng.choice(len(rows), a.verify_rows, replace=False).tolist())
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        score_diff, eval_diff, checked = 0., 0., []
        for i in pick:
            row = rows[i]
            fb, _ = self.frozen(row['text'])
            saved_sc = read_json(self.stage_a / 'tokens' / sample_dir(row) / 'scores.json')
            new = {'graph_total': A.total_frozen_token_scores(fb).tolist(), 'graph_feature_paths': A.replacement_token_scores(fb).tolist()}
            sd = max(float(np.abs(np.array(new[m]) - np.array(saved_sc['methods'][m]['scores'])).max()) for m in new)
            ev = wf.official_evaluate(ctx, row, {m: {'scores': saved_sc['methods'][m]['scores']} for m in new}, d / 'evaluator_rerun' / sample_dir(row))
            old_ev = read_json(self.stage_a / 'tokens' / sample_dir(row) / 'official_metrics.json')['evaluation']['metrics']
            ed = max(abs(ev['metrics'][m][k] - old_ev[m][k]) for m in new for k in ('comp', 'suff'))
            score_diff, eval_diff = max(score_diff, sd), max(eval_diff, ed)
            checked.append(dict(sample_id=row['sample_id'], max_token_score_diff=sd, max_comp_suff_diff=ed, target_matches=fb.target == saved_sc['target_class']))
            say(f"VERIFY {row['sample_id']} score diff {sd:.1e} evaluator diff {ed:.1e}")
        scores_ok = score_diff < 1e-5 and all(c['target_matches'] for c in checked)
        evaluator_ok = eval_diff < 1e-6
        recompute = [] if scores_ok and evaluator_ok else (GRAPH3 if evaluator_ok else list(OLD5))
        reason = ('' if not recompute else
                  ('M5 / M6 token scores differ from last week (max |diff| %.2e >= 1e-5): M5, M6, M9 recomputed' % score_diff if evaluator_ok else
                   'the official evaluator does not reproduce last week (max |diff| %.2e): all five reused methods recomputed' % eval_diff))
        for it in items:
            if it['consistent'] is None:
                it['consistent'] = {'frozen local model code (attribution_graph.py sha256)': scores_ok,
                                    'evaluator (official aupc; bins 1/5/10/20/50 %, max_len 200, max_skip 30)': evaluator_ok,
                                    "last week's table (bootstrap seed 42, 1000 resamples)": not diffs}[it['item']]
        cons = dict(items=items, passed=all(i['consistent'] for i in items if i['kind'] == 'required'))
        reuse = dict(rows_checked=checked, max_token_score_diff=score_diff, max_comp_suff_diff=eval_diff, scores_ok=scores_ok,
                     evaluator_ok=evaluator_ok, table_reproduced=not diffs, table_differences=diffs[:50], n_rows_table=len(om),
                     recompute=recompute, reason=reason, reuse=[m for m in OLD5 if m not in recompute])
        write_json(d / 'consistency.json', cons)
        write_json(d / 'reuse_check.json', reuse)
        say(f"SETTINGS {'CONSISTENT' if cons['passed'] else 'INCONSISTENT'}; reuse {reuse['reuse']}, recompute {recompute or 'none'} "
            f"(score diff {score_diff:.1e}, evaluator diff {eval_diff:.1e}, last week's table {'reproduced' if not diffs else 'NOT reproduced'})")

    # ------------------------------------------------------------------ test1000
    def method_scores(self, keys, fb, fb_m, batch, base):
        m, sec, extra, counts = {}, {}, {}, {}
        L = fb.L
        ids = batch['input_ids'][0].tolist()

        def timed(k, fn):
            t0 = time.time(); m[k] = [float(v) for v in fn()]; sec[k] = time.time() - t0

        def prefix():
            fo = C.Config(name='tau0.95_feature_only', tau_feat=.95, module_nodes=False)
            big = C.trace(fb, fo)
            P = C.prefix_sets(fb, big, .7)
            tr = C.trace(fb, fo, {l: P['feat'][l] for l in range(L - 1)})
            counts['fo_prefix0.7'] = {str(l): int(len(tr['feat'][l]['idx'])) for l in range(L - 1)}
            return tr['token'].tolist()

        def ig():
            s, err = TS.integrated_gradients(fb, base, 64, attn=True, gates=True, ln='live')
            extra['real_ig_completeness_abs_error'] = err
            return s.tolist()

        def secant():
            F = TS.secant_frozen(fb, base)
            return (TS.gradient(fb, frozen=F, mode='linear') * (fb.x0 - base)).sum(-1).tolist()

        def circuit():
            g = A.build_graph(fb, self.args.batch)
            keep, _ = A.prune(g, A.influence(g), .8, .98)
            counts['graph_circuit'] = {str(l): int(k.sum()) for l, k in enumerate(keep) if l < L - 1}
            return A.replacement_token_scores(fb, keep).tolist()
        fns = {'real_ig': ig, 'graph_total_margin': lambda: A.total_frozen_token_scores(fb_m).tolist(), 'fo_prefix0.7': prefix,
               'secant_feature_paths': secant, 'original_alti': lambda: official_scores(self.model, batch, self.cfg['alti_root'])[0].tolist(),
               'sfc_concept_ig': lambda: self.concept_ig().attribute(ids, fb.target, 'sfc_concept_ig')['scores'],
               'graph_total': lambda: A.total_frozen_token_scores(fb).tolist(), 'graph_feature_paths': lambda: A.replacement_token_scores(fb).tolist(),
               'graph_circuit': circuit}
        for k in keys:
            timed(k, fns[k])
        if 'graph_circuit' not in keys and self.args.v0_counts and fb.concepts:
            g = A.build_graph(fb, self.args.batch)
            keep, _ = A.prune(g, A.influence(g), .8, .98)
            counts['graph_circuit'] = {str(l): int(k.sum()) for l, k in enumerate(keep) if l < L - 1}
        return m, sec, extra, counts

    def stage_test1000(self):
        a = self.args
        cpath, rpath = self.out / 'verify' / 'consistency.json', self.out / 'verify' / 'reuse_check.json'
        if not cpath.exists() or not rpath.exists():
            raise SystemExit('run --stage verify first')
        if not read_json(cpath)['passed']:
            raise SystemExit('required settings differ from last week (verify/consistency.json): stop and investigate')
        recompute = read_json(rpath)['recompute']
        keys = NEW4 + recompute
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        rows = self.test_rows()[:a.limit] if a.limit else self.test_rows()
        for n, row in enumerate(rows, 1):
            case = self.out / 'rows' / sample_dir(row)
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
                    fb_m, _ = self.frozen(row['text'], root='margin')
                    ids = batch['input_ids'][0].tolist()
                    old = read_json(self.stage_a / 'tokens' / sample_dir(row) / 'scores.json')
                    if ids != old['input_ids'] or fb.target != old['target_class']:
                        raise ValueError(f"input ids / target differ from last week for {row['sample_id']}")
                    if fb.forward_error > a.exactness_tolerance:
                        raise RuntimeError(f'frozen forward differs from the model ({fb.forward_error:.2e})')
                    rec = dict(sample_id=row['sample_id'], input_ids=ids, T=fb.T, target_class=fb.target, root=float(fb.root),
                               active_concepts=len(fb.concepts), recomputed=recompute)
                    if fb.concepts:
                        base = TS.baseline_x0(fb, self.tokenizer)
                        m, sec, extra, counts = self.method_scores(keys, fb, fb_m, batch, base)
                        t1 = time.time(); rec['real_effects'] = TS.real_effects(fb, self.tokenizer); sec['real_effects'] = time.time() - t1
                    else:                 # as last week: concept-rooted scores 0, the row is kept
                        rec['skipped'] = 'no active concept at CLS'
                        m, sec, extra, counts = self.method_scores([k for k in keys if k in ('graph_total_margin', 'original_alti')],
                                                                   fb, fb_m, batch, None)
                        for k in keys:
                            m.setdefault(k, [0.] * fb.T)
                        rec['real_effects'] = None
                    rec.update(methods={k: {'scores': s} for k, s in m.items()}, seconds=sec, extra=extra, layer_counts=counts)
                    rec['checksum'] = canonical_hash(rec['methods'])
                    write_json(spath, rec)
                ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official')
                write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev)))
            except Exception:
                write_json(self.out / 'logs' / f"failure_test1000_{sample_dir(row)}.json", dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(self.out / 'progress.json', dict(completed=n, expected=len(rows), last=row['sample_id']))
            if n == 1 or n % 10 == 0:
                say(f"TEST1000 {n}/{len(rows)} {row['sample_id']} {time.time() - t0:.1f}s")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        say('TEST1000_COMPLETE')

    # ------------------------------------------------------------------ report_test
    def stage_report_test(self):
        from scipy.stats import kendalltau
        import csv
        rep = self.out / 'report'
        rep.mkdir(exist_ok=True)
        rows = self.test_rows()
        om = self.old_metrics(rows)
        reuse = read_json(self.out / 'verify' / 'reuse_check.json')
        cons = read_json(self.out / 'verify' / 'consistency.json')
        recs, missing = [], 0
        for row in rows:
            case = self.out / 'rows' / sample_dir(row)
            if not (case / 'official_metrics.json').exists() or row['sample_id'] not in om:
                missing += 1; continue
            met = read_json(case / 'official_metrics.json')['evaluation']['metrics']
            sc = read_json(case / 'scores.json')
            recs.append(dict(row=row, metrics={**{k: v for k, v in om[row['sample_id']].items() if k not in sc['recomputed']}, **met}, scores=sc))
        fmt = lambda v, n=4: '—' if v is None else f'{v:.{n}f}'
        N = len(recs)
        lines = [f'# SST-2 test 1000: confirmatory evaluation ({self.args.sae_set}, run {self.args.run_id})', ''] + PREREG
        lines += ['## Settings vs last week (Stage A tokens)', '', '| item | last week | this run | consistent | note |', '|---|---|---|---|---|']
        lines += [f"| {i['item']} | {i['last_week']} | {i['this_run']} | {'yes' if i['consistent'] else '**NO**'} | {i['note']} |" for i in cons['items']]
        lines += ['', '## Reuse check', '',
                  f"- 20 fixed rows, M5 / M6 token scores recomputed: max |diff| {reuse['max_token_score_diff']:.2e} (reuse if < 1e-5)",
                  f"- official evaluator re-run on the 20 rows: max |Comp/Suff diff| {reuse['max_comp_suff_diff']:.2e}",
                  f"- last week's table reproduced digit by digit from the per-sample AUPC: {'yes' if reuse['table_reproduced'] else 'no'}",
                  f"- reused: {', '.join(M[m] for m in reuse['reuse']) or 'none'}; recomputed: {', '.join(M[m] for m in reuse['recompute']) or 'none'}"
                  + (f" ({reuse['reason']})" if reuse['reason'] else ''), '',
                  f"Rows: {N} of {len(rows)} ({missing} not available); "
                  f"{sum(1 for r in recs if r['scores'].get('skipped'))} without an active concept (concept-rooted scores 0, kept as last week).", '']
        if not N:
            (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8'); return
        vals = {m: {k: np.array([r['metrics'][m][k] for r in recs]) for k in ('comp', 'suff')} for m in ALL9}
        refs = ('original_alti', 'sfc_concept_ig', 'graph_total_margin')
        trows = []
        for m in ALL9:
            r = dict(id=M[m], method=m, description=next(b for a_, b, _, _ in METHOD_TABLE if a_ == M[m]), N=N)
            for kind in ('comp', 'suff'):
                own = boot(vals[m][kind]); r.update({kind: own['mean'], f'{kind}_ci_low': own['ci_low'], f'{kind}_ci_high': own['ci_high']})
                for ref in refs:
                    if ref != m:
                        dd = boot(vals[m][kind] - vals[ref][kind])
                        r.update({f'd_{kind}_vs_{ref}': dd['mean'], f'd_{kind}_vs_{ref}_ci_low': dd['ci_low'], f'd_{kind}_vs_{ref}_ci_high': dd['ci_high']})
            s = [x['scores']['seconds'][m] for x in recs if m in x['scores'].get('seconds', {})]
            r['seconds_per_row'] = float(np.mean(s)) if s else None
            trows.append(r)
        wf.csv_write(rep / 'main_table.csv', trows)
        ci = lambda r, k: '—' if r.get(k) is None else f"{fmt(r[k])} [{fmt(r[k + '_ci_low'])}, {fmt(r[k + '_ci_high'])}]"
        lines += [f'## Main table ({N} rows; paired bootstrap 95% CI, {REPS:,} resamples)', '',
                  '| # | method | Comp [95% CI] | Suff [95% CI] | ΔComp vs M1 | ΔSuff vs M1 | ΔComp vs M2 | ΔSuff vs M2 | ΔComp vs M4 | ΔSuff vs M4 | s / row |',
                  '|---|---|---|---|---|---|---|---|---|---|---:|']
        for r in trows:
            secs = 'reused' if r['seconds_per_row'] is None else '%.2f' % r['seconds_per_row']
            lines.append(f"| {r['id']} | {r['description']} | {ci(r, 'comp')} | {ci(r, 'suff')} | "
                         + ' | '.join(ci(r, f'd_{k}_vs_{ref}') for ref in refs for k in ('comp', 'suff')) + f' | {secs} |')
        # ---- H1-H4
        hrows = []
        for h, x, y, desc in HYP:
            ds, dc = boot(vals[x]['suff'] - vals[y]['suff']), boot(vals[x]['comp'] - vals[y]['comp'])
            hrows.append(dict(hypothesis=h, comparison=desc, a=M[x], b=M[y], d_suff=ds['mean'], d_suff_ci_low=ds['ci_low'], d_suff_ci_high=ds['ci_high'],
                              p_raw=ds['p_less'], d_comp=dc['mean'], d_comp_ci_low=dc['ci_low'], d_comp_ci_high=dc['ci_high'],
                              non_inferior=dc['ci_low'] > -DELTA))
        for hr, pa in zip(hrows, holm([hr['p_raw'] for hr in hrows])):
            hr['p_holm'] = pa
            hr['suff_superior'] = pa < .05
            hr['holds'] = hr['suff_superior'] and hr['non_inferior']
        wf.csv_write(rep / 'hypotheses.csv', hrows)
        lines += ['', f'## H1-H4 (Suff superiority: one-sided paired bootstrap, Holm; Comp non-inferiority: lower 95% CI bound of ΔComp > −{DELTA})', '',
                  '| H | comparison | ΔSuff [95% CI] | p raw | p Holm | Suff lower | ΔComp [95% CI] | non-inferior | holds |', '|---|---|---|---:|---:|---|---|---|---|']
        for hr in hrows:
            lines.append(f"| {hr['hypothesis']} | {hr['comparison']} | {fmt(hr['d_suff'])} [{fmt(hr['d_suff_ci_low'])}, {fmt(hr['d_suff_ci_high'])}] | "
                         f"{hr['p_raw']:.4f} | {hr['p_holm']:.4f} | {'yes' if hr['suff_superior'] else 'no'} | "
                         f"{fmt(hr['d_comp'])} [{fmt(hr['d_comp_ci_low'])}, {fmt(hr['d_comp_ci_high'])}] | {'yes' if hr['non_inferior'] else 'no'} | "
                         f"**{'yes' if hr['holds'] else 'no'}** |")
        lines += ['', f"Held: {', '.join(h['hypothesis'] for h in hrows if h['holds']) or 'none'} of H1-H4.  "
                  f'p resolution 1/{REPS + 1}.', '']
        # ---- secondary
        lines += ['## Secondary comparisons (uncorrected, descriptive)', '', '| comparison | ΔComp [95% CI] | ΔSuff [95% CI] |', '|---|---|---|']
        srows = []
        for x, y, desc in SECONDARY:
            dc, ds = boot(vals[x]['comp'] - vals[y]['comp']), boot(vals[x]['suff'] - vals[y]['suff'])
            srows.append(dict(comparison=desc, d_comp=dc['mean'], d_comp_ci_low=dc['ci_low'], d_comp_ci_high=dc['ci_high'],
                              d_suff=ds['mean'], d_suff_ci_low=ds['ci_low'], d_suff_ci_high=ds['ci_high']))
            lines.append(f"| {desc} | {fmt(dc['mean'])} [{fmt(dc['ci_low'])}, {fmt(dc['ci_high'])}] | {fmt(ds['mean'])} [{fmt(ds['ci_low'])}, {fmt(ds['ci_high'])}] |")
        wf.csv_write(rep / 'secondary.csv', srows)
        lines.append('All methods vs M1 / M2: main table (descriptive).')
        # ---- (f)
        sp = {m: {k: [] for k in ('mask', 'delete')} for m in ALL9}
        for x in recs:
            eff = x['scores'].get('real_effects')
            if not eff:
                continue
            scores = {**self.old_scores(x['row']), **{k: v['scores'] for k, v in x['scores']['methods'].items()}}
            for m in ALL9:
                for k in ('mask', 'delete'):
                    s = TS.spearman_content(scores[m], eff[k])
                    if s is not None:
                        sp[m][k].append(s)
        lines += ['', '## Rank correlation with real per-token effects (mean Spearman over rows, content tokens; as (f) on the development set)', '',
                  '| # | method | vs real [MASK] replacement | vs real deletion |', '|---|---|---:|---:|']
        lines += [f"| {M[m]} | {m} | {fmt(float(np.mean(sp[m]['mask'])) if sp[m]['mask'] else None, 3)} | "
                  f"{fmt(float(np.mean(sp[m]['delete'])) if sp[m]['delete'] else None, 3)} |" for m in ALL9]
        # ---- circuits, completeness
        lines += ['', '## Circuit features kept per layer (mean over rows)', '']
        for m in ('fo_prefix0.7', 'graph_circuit'):
            cs = [x['scores']['layer_counts'][m] for x in recs if m in x['scores'].get('layer_counts', {})]
            if cs:
                per = {l: float(np.mean([c[l] for c in cs])) for l in sorted(cs[0], key=int)}
                lines.append(f"- {M[m]} {m}: total {sum(per.values()):.1f}; " + ', '.join(f'L{l} {v:.1f}' for l, v in per.items()))
        ig = [x['scores']['extra'].get('real_ig_completeness_abs_error') for x in recs if x['scores'].get('extra')]
        ig = [e for e in ig if e is not None]
        if ig:
            lines += ['', f'M3 completeness |Σ − ΔR| (max / mean / median): {max(ig):.4f} / {np.mean(ig):.4f} / {np.median(ig):.4f}']
        # ---- development vs test (descriptive)
        devp = self.set_dir / 'token_sources' / self.args.dev_source / 'report' / 'round1_methods.csv'
        if devp.exists():
            dev = {r['method']: r for r in csv.DictReader(open(devp))}
            T = {r['method']: r for r in trows}
            ms = [m for m in ALL9 if DEV_KEY[m] in dev]
            dv = {m: {k: float(dev[DEV_KEY[m]][k]) for k in ('comp', 'suff')} for m in ms}
            tv = {m: {k: T[m][k] for k in ('comp', 'suff')} for m in ms}
            rank = lambda d, k: {m: i + 1 for i, m in enumerate(sorted(ms, key=lambda m: d[m][k], reverse=(k == 'comp')))}
            rd, rt = {k: rank(dv, k) for k in ('comp', 'suff')}, {k: rank(tv, k) for k in ('comp', 'suff')}
            lines += ['', '## Development (240 rows) vs test', '', '| # | dev Comp | test Comp | Comp rank dev → test | dev Suff | test Suff | Suff rank dev → test |',
                      '|---|---:|---:|---|---:|---:|---|']
            for m in ms:
                lines.append(f"| {M[m]} | {fmt(dv[m]['comp'])} | {fmt(tv[m]['comp'])} | {rd['comp'][m]} → {rt['comp'][m]}{'' if rd['comp'][m] == rt['comp'][m] else ' *'} | "
                             f"{fmt(dv[m]['suff'])} | {fmt(tv[m]['suff'])} | {rd['suff'][m]} → {rt['suff'][m]}{'' if rd['suff'][m] == rt['suff'][m] else ' *'} |")
            kt = {k: kendalltau([rd[k][m] for m in ms], [rt[k][m] for m in ms])[0] for k in ('comp', 'suff')}
            lines += ['', f"Kendall tau of the method ranks (dev vs test): Comp {kt['comp']:.3f}, Suff {kt['suff']:.3f} (* = rank changed).", '']
        (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "summary.md"}')
        print('\n'.join(lines))

    # ------------------------------------------------------------------ secant diagnosis (development rows only)
    def dev_rows(self):
        rows = read_json(self.set_dir / 'token_sources' / self.args.dev_source_rows / 'rows.json')['rows']
        return rows[:self.args.limit] if self.args.limit else rows

    def stage_secant_diag(self):
        """Completeness error of the secant linearisation by component.  Each variant is an affine frozen chain, so
        Σ scores − ΔR = e_clean − e_base, e_clean = R_F(x0) − R(x0), e_base = R_F(base) − R(base) (R: real model).
        Variants: clean (method 6 frozen values, x (input − base)), gelu_only (secant GELU multipliers, patterns and LN at
        the clean values), attn_only (mean patterns), ln_only (mean LN denominators), full (= C).  e_sae =
        R_F,linear(base) − R_F,residual(base): the SAE linearisation of the feature-path mode (clean errors, clean active set,
        linear codes; decoder biases are constants and cancel in the scores)."""
        out = []
        for n, row in enumerate(self.dev_rows(), 1):
            path = self.out / 'diag_rows' / f"{row['sample_id'].replace(':', '_')}.json"
            if path.exists():
                out.append(read_json(path)); continue
            fb, _ = self.frozen(row['text'])
            if not fb.concepts:
                continue
            base = TS.baseline_x0(fb, self.tokenizer)
            full = TS.secant_frozen(fb, base)
            variants = {'clean': {}, 'gelu_only': {'gate': full['gate']}, 'attn_only': {'P': full['P']},
                        'ln_only': {'s1': full['s1'], 's2': full['s2']}, 'full': full}
            with torch.no_grad():
                R0, Rb = float(fb.root), float(TS.chain_root(fb, base, attn=True, gates=True, ln='live'))
                rec = dict(sample_id=row['sample_id'], R=R0, R_base=Rb, variants={})
                for name, F in variants.items():
                    v = {}
                    for mode in ('residual', 'linear'):
                        f0 = float(TS.chain_root(fb, fb.x0, frozen=F, mode=mode))
                        fbs = float(TS.chain_root(fb, base, frozen=F, mode=mode))
                        v[mode] = dict(e_clean=f0 - R0, e_base=fbs - Rb, error=abs((f0 - R0) - (fbs - Rb)), R_F_base=fbs)
                    v['e_sae'] = v['linear']['R_F_base'] - v['residual']['R_F_base']
                    rec['variants'][name] = v
            write_json(path, rec)
            out.append(rec)
            if n == 1 or n % 20 == 0:
                say(f'SECANT_DIAG {n}')
        rep = self.out / 'report'
        rep.mkdir(exist_ok=True)
        fmt = lambda v: f'{v:.3f}'
        lines = [f'# Secant linearisation: completeness error by component (development rows of token_sources {self.args.dev_source_rows})', '',
                 f'{len(out)} rows.  Affine frozen chain: Σ scores − ΔR = e_clean − e_base, e_clean = R_F(x0) − R(x0), e_base = R_F(base) − R(base)',
                 '(R: real model).  Mean |·| over rows.  e_sae = R_F,linear(base) − R_F,residual(base) (SAE linearisation of the feature-path mode).', '',
                 '| variant | mode | mean |error| | median |error| | mean |e_clean| | mean |e_base| | mean |e_sae| |', '|---|---|---:|---:|---:|---:|---:|']
        tab = []
        for name in ('clean', 'gelu_only', 'attn_only', 'ln_only', 'full'):
            for mode in ('residual', 'linear'):
                e = [r['variants'][name][mode] for r in out]
                t = dict(variant=name, mode=mode, mean_error=float(np.mean([x['error'] for x in e])), median_error=float(np.median([x['error'] for x in e])),
                         mean_abs_e_clean=float(np.mean([abs(x['e_clean']) for x in e])), mean_abs_e_base=float(np.mean([abs(x['e_base']) for x in e])),
                         mean_abs_e_sae=float(np.mean([abs(r['variants'][name]['e_sae']) for r in out])))
                tab.append(t)
                lines.append(f"| {name} | {'all paths' if mode == 'residual' else 'feature paths'} | {fmt(t['mean_error'])} | {fmt(t['median_error'])} | "
                             f"{fmt(t['mean_abs_e_clean'])} | {fmt(t['mean_abs_e_base'])} | {fmt(t['mean_abs_e_sae']) if mode == 'linear' else ''} |")
        wf.csv_write(rep / 'secant_diag.csv', tab)
        lines += ['', f"Mean |R(x0)| {np.mean([abs(r['R']) for r in out]):.3f}, mean |R(base)| {np.mean([abs(r['R_base']) for r in out]):.3f}.", '']
        (rep / 'diag_summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "diag_summary.md"}')
        print('\n'.join(lines))

    def stage_secant_cons(self):
        """Conservative secant linearisation on the development rows: Comp / Suff (official evaluator), completeness,
        rank correlation with the real effects; paired comparison with C-8 (v2_round1) and method 8 / 6 (v1)."""
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        src1 = self.set_dir / 'token_sources' / self.args.dev_source_rows
        src2 = self.set_dir / 'token_sources' / self.args.dev_source
        keys = ['secant_cons_total', 'secant_cons_feature_paths']
        for n, row in enumerate(self.dev_rows(), 1):
            case = self.out / 'cons_rows' / row['sample_id'].replace(':', '_')
            mpath = case / 'official_metrics.json'
            if mpath.exists():
                continue
            v1 = read_json(src1 / 'rows' / row['sample_id'].replace(':', '_') / 'scores.json')
            if v1.get('skipped'):
                continue
            fb, batch = self.frozen(row['text'])
            if batch['input_ids'][0].tolist() != v1['input_ids']:
                raise ValueError(f"input ids differ from the development run for {row['sample_id']}")
            base = TS.baseline_x0(fb, self.tokenizer)
            m, info, sec = {}, {}, {}
            for k, mode in (('secant_cons_total', 'residual'), ('secant_cons_feature_paths', 'linear')):
                t0 = time.time()
                s, inf = TS.conservative_scores(fb, base, mode, self.args.softmax_nodes)
                m[k], info[k], sec[k] = s.tolist(), inf, time.time() - t0
            eff = v1['real_effects']
            rec = dict(sample_id=row['sample_id'], methods={k: {'scores': v} for k, v in m.items()}, info=info, seconds=sec,
                       spearman={k: {kind: TS.spearman_content(v, eff[kind]) for kind in ('mask', 'delete')} for k, v in m.items()})
            rec['checksum'] = canonical_hash(rec['methods'])
            write_json(case / 'scores.json', rec)
            ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official')
            write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev)))
            if n == 1 or n % 20 == 0:
                say(f'SECANT_CONS {n}')
        # ---- report
        recs = []
        for row in self.dev_rows():
            sid = row['sample_id'].replace(':', '_')
            p = self.out / 'cons_rows' / sid / 'official_metrics.json'
            if not p.exists():
                continue
            m1 = read_json(src1 / 'rows' / sid / 'official_metrics.json')['evaluation']['metrics']
            m2 = read_json(src2 / 'rows' / sid / 'official_metrics.json')['evaluation']['metrics']
            mc = read_json(p)['evaluation']['metrics']
            recs.append(dict(metrics={**m1, **m2, **mc}, scores=read_json(self.out / 'cons_rows' / sid / 'scores.json'),
                             v2=read_json(src2 / 'rows' / sid / 'scores.json')))
        fmt = lambda v, n=4: '—' if v is None else f'{v:.{n}f}'
        names = keys + ['secant_feature_paths', 'secant_total', 'graph_feature_paths', 'graph_total']
        vals = {k: {kind: np.array([r['metrics'][k][kind] for r in recs]) for kind in ('comp', 'suff')} for k in names}
        lines = [f'# Conservative secant linearisation (development rows, {len(recs)} paired rows)', '',
                 'Attention: exact-difference rules (q k^T and P v by the product rule with arithmetic means; softmax by its average',
                 f'Jacobian on the segment, {self.args.softmax_nodes} Gauss-Legendre nodes); LayerNorm: product rule + difference of squares +',
                 'secant of 1/sqrt; GELU: exact secant.  Feature paths: TopK codes by their per-coordinate secant; the SAE error increments',
                 'form a separate error bucket (tokens + bucket = ΔR).  Paired bootstrap 95% CI (bootstrap_ci, seed 42, 1000).', '',
                 '| method | Comp | Suff | ΔComp vs C-8 | ΔSuff vs C-8 | ΔComp vs method 8 | ΔSuff vs method 8 | completeness tokens (mean / max) | tokens + error bucket (mean / max) |',
                 '|---|---:|---:|---|---|---|---|---|---|']
        tab = []
        for k in names:
            row = dict(method=k, comp=float(vals[k]['comp'].mean()), suff=float(vals[k]['suff'].mean()))
            for ref in ('secant_feature_paths', 'graph_feature_paths'):
                for kind in ('comp', 'suff'):
                    d = bootstrap_ci(vals[k][kind] - vals[ref][kind])
                    row.update({f'd_{kind}_vs_{ref}': d['mean'], f'd_{kind}_vs_{ref}_ci_low': d['ci_low'], f'd_{kind}_vs_{ref}_ci_high': d['ci_high']})
            if k in keys:
                ct = [r['scores']['info'][k]['completeness_tokens'] for r in recs]
                cw = [r['scores']['info'][k]['completeness_with_errors'] for r in recs]
                row.update(completeness_tokens_mean=float(np.mean(ct)), completeness_tokens_max=float(np.max(ct)),
                           completeness_with_errors_mean=float(np.mean(cw)), completeness_with_errors_max=float(np.max(cw)))
            elif k in ('secant_feature_paths', 'secant_total'):
                ce = [r['v2']['extra'][k]['completeness_abs_error'] for r in recs if k in r['v2'].get('extra', {})]
                row.update(completeness_tokens_mean=float(np.mean(ce)) if ce else None, completeness_tokens_max=float(np.max(ce)) if ce else None)
            tab.append(row)
            cell = lambda ref, kind: '—' if k == ref else f"{fmt(row[f'd_{kind}_vs_{ref}'])} [{fmt(row[f'd_{kind}_vs_{ref}_ci_low'])}, {fmt(row[f'd_{kind}_vs_{ref}_ci_high'])}]"
            comp_t = '—' if row.get('completeness_tokens_mean') is None else f"{row['completeness_tokens_mean']:.4f} / {row['completeness_tokens_max']:.4f}"
            comp_w = '—' if row.get('completeness_with_errors_mean') is None else f"{row['completeness_with_errors_mean']:.4f} / {row['completeness_with_errors_max']:.4f}"
            lines.append(f"| {k} | {fmt(row['comp'])} | {fmt(row['suff'])} | {cell('secant_feature_paths', 'comp')} | {cell('secant_feature_paths', 'suff')} | "
                         f"{cell('graph_feature_paths', 'comp')} | {cell('graph_feature_paths', 'suff')} | {comp_t} | {comp_w} |")
        wf.csv_write(self.out / 'report' / 'secant_cons.csv', tab)
        sp = {k: {kind: float(np.mean([r['scores']['spearman'][k][kind] for r in recs if r['scores']['spearman'][k][kind] is not None]))
                  for kind in ('mask', 'delete')} for k in keys}
        lines += ['', 'Rank correlation with the real effects (mean Spearman): ' + '; '.join(
                      f"{k}: [MASK] {sp[k]['mask']:.3f}, deletion {sp[k]['delete']:.3f}" for k in keys),
                  'C-8 / method 8 for comparison: development (f) table of v2_round1.',
                  'Seconds per row: ' + ', '.join(f"{k} {np.mean([r['scores']['seconds'][k] for r in recs]):.2f}" for k in keys), '',
                  'This result only decides whether the secant direction continues; it does not enter the test 1000 evaluation.', '']
        (self.out / 'report' / 'cons_summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f"REPORT {self.out / 'report' / 'cons_summary.md'}")
        print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1', help="circuit_graphs run whose tokens stage is last week's table")
    p.add_argument('--dev-source', default='v2_round1', help='token_sources run with the development round (round1_methods.csv, C-8 per row)')
    p.add_argument('--dev-source-rows', default='v1', help='token_sources run with the development rows (secant stages)')
    p.add_argument('--run-id', default='test1000_final')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--verify-rows', type=int, default=20)
    p.add_argument('--verify-seed', type=int, default=20261110)
    p.add_argument('--v0-counts', action='store_true', help='rebuild the v0 graph to report M9 layer counts (~3 s / row; scores stay reused)')
    p.add_argument('--softmax-nodes', type=int, default=16, help='secant_cons: Gauss-Legendre nodes of the softmax average Jacobian')
    p.add_argument('--limit', type=int, default=0, help='first N rows only (smoke test)')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    runner = Runner(args)
    if args.stage != 'report_test':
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
