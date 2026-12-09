#!/usr/bin/env python3
"""Where does the token-attribution gain come from?  Comp/Suff ablation table on a development set.

Separates the effect of freezing (LN / attention / gates), of the target definition (Concept IG over
all selected concepts vs only the active ones), of feature paths (vs all paths) and of pruning
(v0 / adaptive circuits), plus LN-aware gradient x (input - baseline) and deletion-effect
predictions.  Comp / Suff: the ALTI paper's official evaluator through the existing adapter
(sfc_concept_ig_workflow.official_evaluate), exactly as Part 1 and Stage A.  Never touches the
official SST-2 test first 1000 (reserved for the final evaluation).

Stages
  rows       development rows (GLUE SST-2 validation, never the GLUE test): unused rows first, then the
             old non-TopK pipeline's test partition, then Part-1 concept-dev rows 160-255 (layer
             screening only); provenance of every row in rows.json
  attribute  per row: token scores of every method (scores.json), the official Comp/Suff evaluation
             (official_metrics.json) and the real per-token effects ([MASK] replacement and deletion)
  report     summary.md and CSVs: method x (Comp, Suff, deltas vs ALTI and vs Concept IG with paired
             bootstrap 95% CIs, root share), pairwise contrasts, rank correlation with real effects

Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/
Run from the workspace root:
    python SFC-ALTI/scripts/run_token_sources.py --stage attribute --rows 240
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
import sfc_concept_ig_workflow as wf          # noqa: E402  (offline env, official evaluator adapter)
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
STAGES = ['rows', 'attribute', 'report']
CODE = ['scripts/run_token_sources.py', 'sfc_alti/token_sources.py', 'sfc_alti/attribution_graph.py', 'sfc_alti/adaptive_circuit.py',
        'sfc_alti/concept_integrated_gradients.py', 'scripts/sfc_concept_ig_workflow.py', 'scripts/official_comp_suff.py']
# (key, table number, description) in table order
METHODS = [
    ('original_alti', '1', 'ALTI (reference)'),
    ('concept_ig', '2', 'Concept IG, causally weighted, all selected concepts (Part 1)'),
    ('concept_ig_active', '3', 'Concept IG, target = active concepts only (graph target)'),
    ('real_gxi', '4', 'real model, gradient x input (x0)'),
    ('real_ig', '5', 'real model, IG in x0 space ([MASK] baseline)'),
    ('graph_total', '6', 'frozen graph, all paths (Stage A)'),
    ('freeze_ln_only', '7a', 'only LN denominators frozen, gradient x input'),
    ('freeze_attn_only', '7b', 'only attention patterns frozen, gradient x input'),
    ('freeze_gates_only', '7c', 'only GELU gates frozen, gradient x input'),
    ('graph_feature_paths', '8', 'feature paths (Stage A)'),
    ('circuit_v0', '9a', 'pruned circuit, v0 tau=0.8'),
    ('circuit_adaptive_features', '9b', 'pruned circuit, adaptive tau=0.8, features only'),
    ('circuit_adaptive_modules', '9c', 'pruned circuit, adaptive tau=0.8, features + modules'),
    ('live_ln_gxib', '10', 'attention + gates frozen, LN live, gradient x (input - [MASK] baseline)'),
    ('delpred_feature_ln1', '11a', 'deletion-effect prediction, feature paths, LN first order'),
    ('delpred_all_ln1', '11b', 'deletion-effect prediction, all paths, LN first order'),
    ('delpred_feature_lnfrozen', '11c', 'control: deletion-effect prediction, feature paths, LN frozen'),
    ('delpred_all_lnfrozen', '11d', 'control: deletion-effect prediction, all paths, LN frozen'),
]
KEYS = [m[0] for m in METHODS]
CONTRASTS = [  # (question, a, b): a - b
    ('a', 'real_gxi', 'graph_total'), ('a', 'freeze_ln_only', 'real_gxi'), ('a', 'freeze_attn_only', 'real_gxi'),
    ('a', 'freeze_gates_only', 'real_gxi'), ('a', 'real_ig', 'real_gxi'),
    ('b', 'concept_ig_active', 'concept_ig'), ('b', 'real_ig', 'concept_ig_active'),
    ('c', 'graph_feature_paths', 'graph_total'),
    ('d', 'circuit_v0', 'graph_feature_paths'), ('d', 'circuit_adaptive_features', 'graph_feature_paths'),
    ('d', 'circuit_adaptive_modules', 'graph_feature_paths'),
    ('e', 'live_ln_gxib', 'graph_total'), ('e', 'delpred_all_ln1', 'graph_total'), ('e', 'delpred_feature_ln1', 'graph_feature_paths'),
    ('e', 'delpred_feature_ln1', 'delpred_feature_lnfrozen'), ('e', 'delpred_all_ln1', 'delpred_all_lnfrozen'),
]


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


def fname(sample_id):
    return sample_id.replace(':', '_')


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
        self.completions = {l: read_json(completion_path(BASE, cfg, l, args.sae_set)) for l in range(12)}
        self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
        self.weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
        sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
        if [int(f) for f in self.weights['feature_ids']] != [int(f) for f in sel['selected']['11']]:
            raise ValueError('frozen weights and Layer-11 selection disagree')
        self.selected, self.matched = [int(f) for f in sel['selected']['11']], [int(f) for f in sel['activation_matched']['11']]
        self.pipe_identity = read_json(self.pipe / 'identity.json')
        pi = self.pipe_identity
        self.numerics = {**NUMERICS, 'steps': pi['ig_steps'], 'max_steps': pi['ig_max_steps']}
        self.readout = pi['ig_readout']
        self.out = self.set_dir / 'token_sources' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows, self.row_info = self.build_rows()
        identity = dict(sae_set=args.sae_set, pipeline_run=args.pipeline_run, model=self.metadata['model_fingerprint'],
                        sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                        concept_ig=dict(readout=self.readout, numerics=self.numerics), methods=KEYS,
                        rows=canonical_hash([r['text_hash'] for r in self.rows]), n_rows=len(self.rows),
                        x0_ig_steps=args.x0_ig_steps, circuit=dict(v0_node=.8, v0_edge=.98, adaptive_tau=.8),
                        baseline='[MASK] for content tokens, CLS/SEP unchanged (evaluator deletes tokens)')
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs (rows, SAE set, Part-1 run or method settings changed): use a new --run-id')
        write_json(path, identity)
        self.engine = None

    # ------------------------------------------------------------------ rows
    def build_rows(self):
        """Development rows from the GLUE SST-2 validation split (never the GLUE test), priority:
        1 never used anywhere; 2 old non-TopK pipeline test partition; 3 Part-1 concept-dev rows 160-255."""
        from datasets import Dataset
        a, tok, L = self.args, self.tokenizer, self.cfg['max_length']
        fits = lambda t: len(tok(t)['input_ids']) <= L
        cache = ROOT / 'cache' / 'datasets' / 'glue' / 'sst2'
        val = Dataset.from_file(str(next(cache.rglob('glue-validation.arrow'))))
        test = Dataset.from_file(str(next(cache.rglob('glue-test.arrow'))))
        parts = read_json(BASE / 'data_partitions.json')
        test_hashes = {text_hash(r['sentence']) for r in test}
        dev = read_json(self.pipe / 'dev_samples.json')
        conf_path = self.pipe / 'confirmation_samples.json'
        conf = read_json(conf_path) if conf_path.exists() else []
        part_hashes = {r['text_hash'] for rows in parts.values() for r in rows}
        dev_hashes, conf_hashes = {r['text_hash'] for r in dev}, {r['text_hash'] for r in conf}
        val_index = {}
        for i, row in enumerate(val):
            val_index.setdefault(text_hash(row['sentence']), (i, row['sentence'], int(row['label'])))
        tiers = {1: [], 2: [], 3: []}
        seen = set()
        for h, (i, t, lab) in sorted(val_index.items(), key=lambda kv: kv[1][0]):
            if h in seen or h in test_hashes or not fits(t):
                continue
            if h not in part_hashes and h not in dev_hashes and h not in conf_hashes:
                tiers[1].append(dict(sample_id=f'sst2:token_dev:{i}', original_index=i, text=t, label=lab, text_hash=h, tier=1,
                                     provenance='never used: GLUE validation, not in data_partitions (SAE / discovery / causal / '
                                                'reference / old test), not Part-1 dev or confirmation, not GLUE test'))
                seen.add(h)
        for r in parts.get('test', []):
            h = r['text_hash']
            if h in seen or h in test_hashes or h in dev_hashes or h in conf_hashes or h not in val_index or not fits(r['text']):
                continue
            i = val_index[h][0]
            tiers[2].append(dict(sample_id=f'sst2:token_dev:{i}', original_index=i, text=r['text'], label=int(r['label']), text_hash=h, tier=2,
                                 provenance='old non-TopK pipeline test partition (data_partitions "test"); never used by the TopK '
                                            'Part 1, circuit tuning or circuit held-out'))
            seen.add(h)
        for k, r in enumerate(dev[160:256], 160):
            h = r['text_hash']
            if h in seen or h in test_hashes or not fits(r['text']):
                continue
            tiers[3].append(dict(sample_id=f"sst2:token_dev:{r['original_index']}", original_index=r['original_index'], text=r['text'],
                                 text_hash=h, tier=3, concept_dev_row=k,
                                 provenance=f'Part-1 concept-development row {k}: used only for Part-1 layer screening (F/C per layer); '
                                            'not circuit dev (0-31) or held-out (32-159)'))
            seen.add(h)
        rows = (tiers[1] + tiers[2] + tiers[3])[:a.rows]
        if len(rows) < a.min_rows:
            raise SystemExit(f'only {len(rows)} development rows available (need >= {a.min_rows})')
        if any(r['text_hash'] in test_hashes for r in rows) or {r['text_hash'] for r in rows} & {r['text_hash'] for r in dev[:160]}:
            raise ValueError('development rows overlap the GLUE test or the circuit dev / held-out rows')
        info = dict(available={str(t): len(v) for t, v in tiers.items()}, used={str(t): sum(r['tier'] == t for r in rows) for t in tiers})
        p = self.out / 'rows.json'
        if p.exists() and read_json(p)['rows'] != rows:
            raise SystemExit(f'{p}: frozen development rows changed (use a new --run-id)')
        write_json(p, dict(rows=rows, **info))
        return rows, info

    def stage_rows(self):
        say(f"ROWS {len(self.rows)}: available per tier {self.row_info['available']}, used {self.row_info['used']} -> {self.out / 'rows.json'}")

    # ------------------------------------------------------------------ attribute
    def concept_ig(self):
        if self.engine is None:
            sae = self.saes[11]
            if self.readout == 'preact' and self.completions[11].get('arch') == ARCH:
                sae = PreActivationReadout(sae)
            self.engine = ConceptIG(self.model, self.tokenizer, sae, self.selected, self.matched, self.weights, self.numerics)
        return self.engine

    def scores_one(self, row):
        a = self.args
        batch = encode(self.tokenizer, row['text'], self.cfg, self.cfg['device'])
        ids = batch['input_ids'][0].tolist()
        with torch.no_grad():
            target = int(self.model(**batch).logits.argmax(-1))
        concepts = list(zip(self.selected, self.weights['coefficients'][str(target)]))
        fb = A.FrozenBert(self.model, self.saes, batch, concepts)
        rec = dict(sample_id=row['sample_id'], text_hash=row['text_hash'], input_ids=ids, T=fb.T, target_class=target,
                   root=float(fb.root), active_concepts=[c for c, _ in fb.concepts], exactness=fb.exactness()['max'], failures={}, seconds={})
        if rec['exactness'] > a.exactness_tolerance:
            raise RuntimeError(f"frozen model not exact ({rec['exactness']:.1e}) for {row['sample_id']}")
        if not fb.concepts:
            rec['skipped'] = 'no active concept at CLS'
            return rec
        base = TS.baseline_x0(fb, self.tokenizer)
        m = {}

        def timed(key, fn):
            t0 = time.time()
            try:
                m[key] = fn()
            except Exception as exc:                       # recorded; the row is excluded from the tables
                rec['failures'][key] = f'{type(exc).__name__}: {exc}'
            rec['seconds'][key] = time.time() - t0
        timed('original_alti', lambda: official_scores(self.model, batch, self.cfg['alti_root'])[0].tolist())
        eng = self.concept_ig()
        ig = {}

        def run_ig(key, **kw):
            res = eng.attribute(ids, target, 'sfc_concept_ig', **kw)
            ig[key] = {k: res[k] for k in ('endpoint_difference', 'completeness_abs_error', 'ig_steps')}
            return res['scores']
        timed('concept_ig', lambda: run_ig('concept_ig'))
        timed('concept_ig_active', lambda: run_ig('concept_ig_active', feature_override=[c for c, _ in fb.concepts],
                                                  coefficient_override=[w for _, w in fb.concepts]))
        timed('real_gxi', lambda: TS.gxi(fb, attn=True, gates=True, ln='live').tolist())

        def real_ig():
            s, err = TS.integrated_gradients(fb, base, a.x0_ig_steps, attn=True, gates=True, ln='live')
            ig['real_ig'] = {'completeness_abs_error': err}
            return s.tolist()
        timed('real_ig', real_ig)
        timed('graph_total', lambda: A.total_frozen_token_scores(fb).tolist())
        timed('freeze_ln_only', lambda: TS.gxi(fb, attn=True, gates=True, ln='frozen').tolist())
        timed('freeze_attn_only', lambda: TS.gxi(fb, attn=False, gates=True, ln='live').tolist())
        timed('freeze_gates_only', lambda: TS.gxi(fb, attn=True, gates=False, ln='live').tolist())
        timed('graph_feature_paths', lambda: A.replacement_token_scores(fb).tolist())

        def v0():
            g = A.build_graph(fb, a.batch)
            keep, _ = A.prune(g, A.influence(g), .8, .98)
            return A.replacement_token_scores(fb, keep).tolist()
        timed('circuit_v0', v0)
        timed('circuit_adaptive_features', lambda: C.trace(fb, C.Config(name='tau0.8_feature_only', tau_feat=.8, module_nodes=False))['token'].tolist())
        timed('circuit_adaptive_modules', lambda: C.trace(fb, C.Config(name='tau0.8', tau_feat=.8, tau_head=.8, tau_mlp=.8))['token'].tolist())
        timed('live_ln_gxib', lambda: TS.gxi(fb, base, attn=False, gates=False, ln='live').tolist())
        for key, ln, mode in (('delpred_feature_ln1', 'first_order', 'linear'), ('delpred_all_ln1', 'first_order', 'residual'),
                              ('delpred_feature_lnfrozen', 'frozen', 'linear'), ('delpred_all_lnfrozen', 'frozen', 'residual')):
            timed(key, lambda ln=ln, mode=mode: TS.replacement_predictions(fb, base, ln=ln, mode=mode).tolist())
        rec['ig'] = ig
        # algebraic identities (numerical checks)
        chk = {}
        if 'graph_total' in m:
            chk['graph_total_vs_chain_frozen_residual'] = float(np.abs(np.array(m['graph_total']) - TS.gxi(fb).cpu().numpy()).max())
        if 'graph_feature_paths' in m:
            chk['feature_paths_vs_chain_frozen_linear'] = float(np.abs(np.array(m['graph_feature_paths']) - TS.gxi(fb, mode='linear').cpu().numpy()).max())
        if 'delpred_all_ln1' in m and 'live_ln_gxib' in m:
            chk['delpred_all_ln1_vs_live_ln_gxib'] = float(np.abs(np.array(m['delpred_all_ln1'][1:-1]) - np.array(m['live_ln_gxib'][1:-1])).max())
        with torch.no_grad():
            chk['real_chain_vs_root'] = abs(float(TS.chain_root(fb, fb.x0, attn=True, gates=True, ln='live')) - float(fb.root))
        rec['checks'] = chk
        t0 = time.time()
        eff = TS.real_effects(fb, self.tokenizer)
        rec['seconds']['real_effects'] = time.time() - t0
        rec['real_effects'] = eff
        rec['spearman'] = {k: {kind: TS.spearman_content(v, eff[kind]) for kind in ('mask', 'delete')} for k, v in m.items()}
        rec['root_share'] = {k: float(np.sum(v)) / float(fb.root) if float(fb.root) != 0 else None for k, v in m.items()}
        rec['methods'] = {k: {'scores': v} for k, v in m.items()}
        rec['checksum'] = canonical_hash(rec['methods'])
        return rec

    def stage_attribute(self):
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        for n, row in enumerate(self.rows, 1):
            case = self.out / 'rows' / fname(row['sample_id'])
            mpath = case / 'official_metrics.json'
            if mpath.exists():
                continue
            spath = case / 'scores.json'
            t0 = time.time()
            try:
                if spath.exists():
                    rec = read_json(spath)
                    if rec.get('methods') is not None and rec['checksum'] != canonical_hash(rec['methods']):
                        raise ValueError(f'score cache corrupted: {spath}')
                else:
                    rec = self.scores_one(row)
                    write_json(spath, rec)
                if rec.get('skipped'):
                    write_json(mpath, dict(sample_id=row['sample_id'], skipped=rec['skipped']))
                else:
                    ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official')
                    write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev)))
            except Exception:
                write_json(self.out / 'logs' / f"failure_attribute_{fname(row['sample_id'])}.json",
                           dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(self.out / 'progress.json', dict(completed=n, expected=len(self.rows), last=row['sample_id']))
            say(f"ATTRIBUTE {n}/{len(self.rows)} {row['sample_id']} T={rec['T']} "
                + (rec.get('skipped') or f"failures {list(rec['failures']) or 'none'} | {time.time() - t0:.0f}s"))
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        say('ATTRIBUTE_COMPLETE')

    # ------------------------------------------------------------------ report
    def stage_report(self):
        rep = self.out / 'report'
        rep.mkdir(exist_ok=True)
        recs, skipped, failed = [], [], []
        for row in self.rows:
            case = self.out / 'rows' / fname(row['sample_id'])
            if not (case / 'official_metrics.json').exists():
                continue
            met = read_json(case / 'official_metrics.json')
            sc = read_json(case / 'scores.json')
            if met.get('skipped'):
                skipped.append(row['sample_id']); continue
            if sc['failures'] or any(k not in met['evaluation']['metrics'] for k in KEYS):
                failed.append(dict(sample_id=row['sample_id'], failures=sc['failures'])); continue
            recs.append(dict(row=row, metrics=met['evaluation']['metrics'], scores=sc))
        fmt = lambda v, n=4: '—' if v is None else f'{v:.{n}f}'
        N = len(recs)
        lines = [f'# Token-attribution sources: Comp / Suff ablation ({self.args.sae_set}, run {self.args.run_id})', '',
                 f'Development rows evaluated: {N} (of {len(self.rows)} frozen rows; {len(skipped)} without an active concept, '
                 f'{len(failed)} with a failed method, all excluded so every comparison is paired on the same rows).',
                 'Rows per provenance tier (available / used): ' + ', '.join(
                     f"tier {t}: {self.row_info['available'][t]} / {self.row_info['used'][t]}" for t in ('1', '2', '3')),
                 'tier 1 = never used; tier 2 = old non-TopK pipeline test partition (never used by the TopK work); tier 3 = Part-1 concept-dev rows',
                 '160-255 (Part-1 layer screening only).  The official SST-2 test first 1000 are not used.  List: rows.json.', '',
                 'Comp (higher better) / Suff (lower better): official ALTI evaluator (bins 1/5/10/20/50 %, deletion of tokens), as Part 1.',
                 'Baseline of IG / gradient x (input - baseline) / deletion predictions: [MASK] for content tokens (the evaluator deletes',
                 'tokens instead; a fixed-length model cannot represent deletion).  Root share = sum of token scores / concept root.', '']
        if not N:
            (rep / 'summary.md').write_text('\n'.join(lines + ['no evaluated rows yet.']), encoding='utf-8')
            return
        vals = {k: {kind: np.array([r['metrics'][k][kind] for r in recs]) for kind in ('comp', 'suff')} for k in KEYS}
        rows = []
        for key, num, desc in METHODS:
            r = dict(number=num, method=key, description=desc, N=N)
            for kind in ('comp', 'suff'):
                own = bootstrap_ci(vals[key][kind])
                r.update({kind: own['mean'], f'{kind}_ci_low': own['ci_low'], f'{kind}_ci_high': own['ci_high']})
                for ref in ('original_alti', 'concept_ig'):
                    d = bootstrap_ci(vals[key][kind] - vals[ref][kind]) if key != ref else None
                    r.update({f'd_{kind}_vs_{ref}': d and d['mean'], f'd_{kind}_vs_{ref}_ci_low': d and d['ci_low'],
                              f'd_{kind}_vs_{ref}_ci_high': d and d['ci_high']})
            share = [x['scores']['root_share'][key] for x in recs if x['scores']['root_share'].get(key) is not None]
            r['root_share_mean'] = float(np.mean(share)) if share else None
            r['root_share_median'] = float(np.median(share)) if share else None
            for kind in ('mask', 'delete'):
                s = [x['scores']['spearman'][key][kind] for x in recs if x['scores']['spearman'][key][kind] is not None]
                r[f'spearman_real_{kind}'] = float(np.mean(s)) if s else None
            rows.append(r)
        wf.csv_write(rep / 'token_sources.csv', rows)
        ci = lambda r, k: f"{fmt(r[k])} [{fmt(r[k + '_ci_low'])}, {fmt(r[k + '_ci_high'])}]"
        lines += ['## Main table', '',
                  '| # | method | Comp | Suff | ΔComp vs ALTI [CI] | ΔSuff vs ALTI [CI] | ΔComp vs Concept IG [CI] | ΔSuff vs Concept IG [CI] | root share (mean / median) |',
                  '|---|---|---:|---:|---|---|---|---|---|']
        for r in rows:
            da = ('—', '—') if r['method'] == 'original_alti' else (ci(r, 'd_comp_vs_original_alti'), ci(r, 'd_suff_vs_original_alti'))
            dc = ('—', '—') if r['method'] == 'concept_ig' else (ci(r, 'd_comp_vs_concept_ig'), ci(r, 'd_suff_vs_concept_ig'))
            share = 'n/a (normalised)' if r['method'] == 'original_alti' else f"{fmt(r['root_share_mean'], 3)} / {fmt(r['root_share_median'], 3)}"
            lines.append(f"| {r['number']} | {r['description']} | {fmt(r['comp'])} | {fmt(r['suff'])} | {da[0]} | {da[1]} | {dc[0]} | {dc[1]} | {share} |")
        crows = []
        for q, x, y in CONTRASTS:
            c = dict(question=q, a=x, b=y)
            for kind in ('comp', 'suff'):
                d = bootstrap_ci(vals[x][kind] - vals[y][kind])
                c.update({f'd_{kind}': d['mean'], f'd_{kind}_ci_low': d['ci_low'], f'd_{kind}_ci_high': d['ci_high']})
            crows.append(c)
        wf.csv_write(rep / 'contrasts.csv', crows)
        lines += ['', '## Contrasts for questions (a)-(e) (a − b, paired bootstrap 95% CI; Comp higher / Suff lower is better)', '',
                  '| question | a | b | ΔComp [CI] | ΔSuff [CI] |', '|---|---|---|---|---|']
        for c in crows:
            lines.append(f"| ({c['question']}) | {c['a']} | {c['b']} | {ci(c, 'd_comp')} | {ci(c, 'd_suff')} |")
        lines += ['', '## (f) Rank correlation with real per-token effects (mean Spearman over rows, content tokens)', '',
                  '| method | vs real [MASK] replacement | vs real deletion |', '|---|---:|---:|']
        for r in rows:
            lines.append(f"| {r['method']} | {fmt(r['spearman_real_mask'], 3)} | {fmt(r['spearman_real_delete'], 3)} |")
        chk = {}
        for x in recs:
            for k, v in x['scores']['checks'].items():
                chk[k] = max(chk.get(k, 0.), v)
        igc = max(x['scores']['ig'].get('real_ig', {}).get('completeness_abs_error', 0.) for x in recs)
        secs = {}
        for x in recs:
            for k, v in x['scores']['seconds'].items():
                secs.setdefault(k, []).append(v)
        lines += ['', '## Checks', ''] + [f'- max {k}: {v:.2e}' for k, v in chk.items()] + [
            f'- real-model x0 IG completeness, max |sum - ΔR|: {igc:.2e}',
            '- delpred_all_ln1 equals live_ln_gxib by construction (affine chain); the check above is the numerical difference.', '',
            '## Seconds per row (mean)', '', ', '.join(f'{k} {np.mean(v):.2f}' for k, v in secs.items()), '']
        (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "summary.md"}')
        print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--run-id', default='v1')
    p.add_argument('--stage', choices=STAGES + ['all'], default='rows')
    p.add_argument('--rows', type=int, default=240, help='development rows (frozen in rows.json)')
    p.add_argument('--min-rows', type=int, default=200)
    p.add_argument('--x0-ig-steps', type=int, default=64, help='Gauss-Legendre nodes of the real-model x0 IG (method 5)')
    p.add_argument('--batch', type=int, default=256, help='v0 VJP batch')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    runner = Runner(args)
    if args.stage != 'report':
        import fcntl
        lock = open(runner.out / '.writer.lock', 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f'another process is already writing {runner.out}; wait for it or stop it first')
    status_path = runner.out / 'status.json'
    status = read_json(status_path) if status_path.exists() else {}
    for stage in (STAGES if args.stage == 'all' else [args.stage]):
        began = time.time()
        status[stage] = {'state': 'running', 'started_unix': began, 'code_sha256': {c: wf.file_hash(ROOT / c) for c in CODE}}
        write_json(status_path, status)
        say(f'===== stage {stage} =====')
        try:
            getattr(runner, f'stage_{stage}')()
        except BaseException as exc:
            status[stage].update(state='failed', error=f'{type(exc).__name__}: {exc}', seconds=time.time() - began)
            write_json(status_path, status)
            write_json(runner.out / 'logs' / f'failure_{stage}_{int(began)}.json', dict(stage=stage, traceback=traceback.format_exc()))
            raise
        status[stage].update(state='complete', seconds=time.time() - began)
        write_json(status_path, status)


if __name__ == '__main__':
    main()
