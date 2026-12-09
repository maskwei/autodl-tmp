#!/usr/bin/env python3
"""Token attribution, improvement round 1 (development set of token_sources v1; exploratory).

Adds key controls (A: Ali-style LRP, logit-margin targets, root variants, selection controls of the
adaptive feature circuit, finer real-model IG), a size sweep of the adaptive feature circuit (B), a
secant (DeepLIFT-style) linearisation (C) and an LN-frozen IG (D), evaluates them with the official
ALTI evaluator exactly as token_sources v1, pairs them with the v1 methods (read, not recomputed) and
selects <= 2 candidates with the pre-registered rule G for a single later evaluation on SST-2 test 1000.

Stages
  attribute  per v1 development row: token scores of the new methods, official Comp/Suff, checks
  report     summary.md (selection rule first), CSVs, Pareto figure of the size sweep

Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (default run-id v2_round1)
Run from the workspace root:
    python SFC-ALTI/scripts/run_token_round1.py --stage attribute
"""
import argparse
import hashlib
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
import run_token_sources as R1                # noqa: E402  (v1 method table, Concept IG wiring)
from topk_concept_pipeline import PreActivationReadout                               # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash, bootstrap_ci    # noqa: E402
from sfc_alti.model_loader import load_model, encode                                 # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path, ARCH      # noqa: E402
from sfc_alti.concept_integrated_gradients import ConceptIG, NUMERICS                # noqa: E402
from sfc_alti import attribution_graph as A                                          # noqa: E402
from sfc_alti import adaptive_circuit as C                                           # noqa: E402
from sfc_alti import token_sources as TS                                             # noqa: E402

BASE = ROOT / 'results' / 'bert' / 'bert_sst2'
STAGES = ['attribute', 'report']
CODE = ['scripts/run_token_round1.py', 'scripts/run_token_sources.py', 'sfc_alti/token_sources.py', 'sfc_alti/attribution_graph.py',
        'sfc_alti/adaptive_circuit.py', 'sfc_alti/concept_integrated_gradients.py', 'scripts/sfc_concept_ig_workflow.py']
TAUS = [.5, .7, .9, .95]                  # tau 0.8 = v1 circuit_adaptive_features (9b)
PREFIX = [.5, .7, .8, .9]                 # prefix sets of the tau 0.95 trace
# (key, label, description, complexity = (integration, pruning, extra passes))
NEW = [
    ('lrp_ali', 'A1', 'Ali et al. 2022 style LRP: attention patterns + LN frozen, GELU live, gradient x input', (0, 0, 0)),
    ('graph_total_margin', 'A3-6', 'all paths, logit-margin target', (0, 0, 0)),
    ('graph_feature_paths_margin', 'A3-8', 'feature paths, logit-margin target', (0, 0, 0)),
    ('circuit_adaptive_features_margin', 'A3-9b', 'adaptive feature circuit tau 0.8, logit-margin target', (0, 1, 0)),
    ('ig_margin', 'A3-IG', 'IG (Concept IG numerics, [MASK] baseline), logit-margin target', (1, 0, 1)),
    ('graph_total_concept_err', 'A4i-6', 'all paths, root = active concepts (raw beta) + L11 error node (margin units)', (0, 0, 0)),
    ('graph_feature_paths_concept_err', 'A4i-8', 'feature paths, root = active concepts (raw beta) + L11 error node', (0, 0, 0)),
    ('graph_total_pos', 'A4ii-6', 'all paths, root = active concepts with positive causal weight', (0, 0, 0)),
    ('graph_feature_paths_pos', 'A4ii-8', 'feature paths, root = active concepts with positive causal weight', (0, 0, 0)),
    ('a5_random_s0', 'A5-r0', '9b counts per layer, random features (seed 0)', (0, 1, 0)),
    ('a5_random_s1', 'A5-r1', '9b counts per layer, random features (seed 1)', (0, 1, 0)),
    ('a5_random_s2', 'A5-r2', '9b counts per layer, random features (seed 2)', (0, 1, 0)),
    ('a5_activation', 'A5-act', '9b counts per layer, largest activations', (0, 1, 0)),
    ('real_ig_256', 'A6', 'real model IG in x0 space, 256 Gauss-Legendre nodes', (1, 0, 1)),
    *[(f'fo_tau{t:g}', f'B-tau{t:g}', f'adaptive feature circuit tau {t:g} (features only)', (0, 1, 0)) for t in TAUS],
    *[(f'fo_prefix{t:g}', f'B-prefix{t:g}', f'prefix {t:g} of the tau 0.95 feature trace', (0, 1, 0)) for t in PREFIX],
    ('secant_total', 'C-6', 'secant (DeepLIFT-style) linearisation, all paths, x (input - [MASK] baseline)', (0, 0, 1)),
    ('secant_feature_paths', 'C-8', 'secant linearisation, feature paths', (0, 0, 1)),
    ('ig_ln_detached_total', 'D-6', 'IG with LN denominators detached in the backward pass, all paths, 128 nodes', (1, 0, 1)),
    ('ig_ln_detached_feature_paths', 'D-8', 'IG with LN denominators detached, feature paths, 128 nodes', (1, 0, 1)),
]
NEW_KEYS = [m[0] for m in NEW]
V1_COMPLEXITY = {'original_alti': (0, 0, 0), 'concept_ig': (1, 0, 1), 'concept_ig_active': (1, 0, 1), 'real_gxi': (0, 0, 0),
                 'real_ig': (1, 0, 1), 'graph_total': (0, 0, 0), 'freeze_ln_only': (0, 0, 0), 'freeze_attn_only': (0, 0, 0),
                 'freeze_gates_only': (0, 0, 0), 'graph_feature_paths': (0, 0, 0), 'circuit_v0': (0, 1, 0),
                 'circuit_adaptive_features': (0, 1, 0), 'circuit_adaptive_modules': (0, 1, 0), 'live_ln_gxib': (0, 0, 0),
                 'delpred_feature_ln1': (0, 0, 1), 'delpred_all_ln1': (0, 0, 1), 'delpred_feature_lnfrozen': (0, 0, 1),
                 'delpred_all_lnfrozen': (0, 0, 1)}
CONTRASTS = [  # (question, a, b): a - b
    ('g', 'graph_total', 'lrp_ali'),
    ('h', 'graph_total', 'graph_total_margin'), ('h', 'graph_feature_paths', 'graph_feature_paths_margin'),
    ('h', 'circuit_adaptive_features', 'circuit_adaptive_features_margin'), ('h', 'concept_ig', 'ig_margin'),
    ('i', 'circuit_adaptive_features', 'a5_random_mean'), ('i', 'circuit_adaptive_features', 'a5_activation'),
    ('j', 'secant_total', 'graph_total'), ('j', 'secant_feature_paths', 'graph_feature_paths'),
    ('j', 'ig_ln_detached_total', 'graph_total'), ('j', 'ig_ln_detached_feature_paths', 'graph_feature_paths'),
    ('A4', 'graph_total_concept_err', 'graph_total'), ('A4', 'graph_feature_paths_concept_err', 'graph_feature_paths'),
    ('A4', 'graph_total_pos', 'graph_total'), ('A4', 'graph_feature_paths_pos', 'graph_feature_paths'),
    ('A6', 'real_ig_256', 'real_ig'),
]
RULE = ['## Candidate selection rule (fixed before looking at the results)', '',
        '1. Eligibility: compared with Concept IG (method 2), neither Comp nor Suff is significantly worse (paired bootstrap 95% CI)',
        '   and at least one of them is significantly better.',
        '2. Among eligible methods pick (i) the highest Comp and (ii) the lowest Suff; one candidate if they coincide.',
        '3. If eligible methods exist whose Comp and Suff differences from method 8 (feature paths) are both non-significant and a pick',
        '   is among them (or is method 8), the simplest of them is taken instead (no pruning, no integration, one backward pass).',
        '4. This round is exploratory; significance claims rest on the single evaluation of the candidates on SST-2 test 1000.',
        '   References (ALTI, Concept IG) and the individual random seeds of A5 are not candidates.', '']


def fname(sample_id):
    return sample_id.replace(':', '_')


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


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
        self.selected, self.matched = [int(f) for f in sel['selected']['11']], [int(f) for f in sel['activation_matched']['11']]
        if self.selected != [int(f) for f in self.weights['feature_ids']]:
            raise ValueError('frozen weights and Layer-11 selection disagree')
        self.beta_raw = {t: {} for t in (0, 1)}
        for r in self.weights['feature_effects']:
            self.beta_raw[int(r['target_class'])][int(r['feature_id'])] = float(r['beta_raw'])
        pi = read_json(self.pipe / 'identity.json')
        self.numerics = {**NUMERICS, 'steps': pi['ig_steps'], 'max_steps': pi['ig_max_steps']}
        self.readout = pi['ig_readout']
        self.src = self.set_dir / 'token_sources' / args.source_run
        self.src_identity = read_json(self.src / 'identity.json')
        self.rows = read_json(self.src / 'rows.json')['rows']
        if canonical_hash([r['text_hash'] for r in self.rows]) != self.src_identity['rows']:
            raise ValueError('source rows.json does not match the source identity')
        self.out = self.set_dir / 'token_sources' / args.run_id
        if self.out == self.src:
            raise SystemExit('use a new --run-id (the source run is read only)')
        self.out.mkdir(parents=True, exist_ok=True)
        identity = dict(source_run=args.source_run, source_identity=canonical_hash(self.src_identity), methods=NEW_KEYS,
                        model=self.metadata['model_fingerprint'], sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                        weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                        taus=TAUS, prefix=PREFIX, a5_seeds=3, real_ig_nodes=256, ig_ln_detached_nodes=128,
                        concept_ig=dict(readout=self.readout, numerics=self.numerics))
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs: use a new --run-id')
        write_json(path, identity)
        self.engine = None

    def concept_ig(self):
        if self.engine is None:
            sae = self.saes[11]
            if self.readout == 'preact' and self.completions[11].get('arch') == ARCH:
                sae = PreActivationReadout(sae)
            self.engine = ConceptIG(self.model, self.tokenizer, sae, self.selected, self.matched, self.weights, self.numerics)
        return self.engine

    # ------------------------------------------------------------------ attribute
    def scores_one(self, row, v1):
        batch = encode(self.tokenizer, row['text'], self.cfg, self.cfg['device'])
        ids = batch['input_ids'][0].tolist()
        target = int(v1['target_class'])
        if ids != v1['input_ids']:
            raise ValueError(f"input ids differ from the source run for {row['sample_id']}")
        fb = A.FrozenBert(self.model, self.saes, batch, list(zip(self.selected, self.weights['coefficients'][str(target)])))
        if fb.target != target:
            raise ValueError('target class differs from the source run')
        fb_m = A.FrozenBert(self.model, self.saes, batch, None)
        fb_pos = A.FrozenBert(self.model, self.saes, batch, [(c, w) for c, w in zip(self.selected, self.weights['coefficients'][str(target)]) if w > 0])
        base = TS.baseline_x0(fb, self.tokenizer)
        L = fb.L
        rec = dict(sample_id=row['sample_id'], text_hash=row['text_hash'], input_ids=ids, T=fb.T, target_class=target, root=float(fb.root),
                   failures={}, seconds={}, extra={}, layer_counts={})
        m = {}

        def timed(key, fn):
            t0 = time.time()
            try:
                m[key] = [float(v) for v in fn()]
            except Exception as exc:
                rec['failures'][key] = f'{type(exc).__name__}: {exc}'
            rec['seconds'][key] = time.time() - t0
        fo = lambda t: C.Config(name=f'tau{t:g}_feature_only', tau_feat=t, module_nodes=False)
        counts = lambda tr: {str(l): int(len(tr['feat'][l]['idx'])) for l in range(L - 1)}
        with torch.no_grad():
            r_base = float(TS.chain_root(fb, base, attn=True, gates=True, ln='live'))
        dR = float(fb.root) - r_base
        # ---- A1
        timed('lrp_ali', lambda: TS.gxi(fb, attn=False, gates=True, ln='frozen').tolist())
        # ---- A3 logit margin
        timed('graph_total_margin', lambda: A.total_frozen_token_scores(fb_m).tolist())
        timed('graph_feature_paths_margin', lambda: A.replacement_token_scores(fb_m).tolist())
        timed('circuit_adaptive_features_margin', lambda: C.trace(fb_m, fo(.8))['token'].tolist())

        def ig_margin():
            eng = self.concept_ig()
            _, word, wbase = eng.inputs(ids)
            dev = word.device

            def fwd(e):
                n, T = e.shape[:2]
                lg = self.model(inputs_embeds=e, attention_mask=torch.ones((n, T), device=dev, dtype=torch.long),
                                token_type_ids=torch.zeros((n, T), device=dev, dtype=torch.long),
                                position_ids=torch.arange(T, device=dev)[None].expand(n, -1)).logits
                return lg[:, target] - lg[:, 1 - target]
            with torch.no_grad():
                diff = float(fwd(word) - fwd(wbase))
            scores, quad = eng.adaptive_scalar(fwd, word, wbase, diff, int(eng.numerics['max_steps']))
            rec['extra']['ig_margin'] = dict(completeness_abs_error=quad['error'], nodes=quad['nodes_evaluated'], difference=diff)
            return np.asarray(scores).tolist()
        timed('ig_margin', ig_margin)
        # ---- A4 root variants
        beta = {c: self.beta_raw[target].get(c, 0.) for c, _ in fb.concepts}
        ro = TS.error_readout(fb, beta, TS.margin_gradient_last(fb))
        timed('graph_total_concept_err', lambda: TS.gxi(fb, readout=ro).tolist())
        timed('graph_feature_paths_concept_err', lambda: TS.gxi(fb, mode='linear', readout=ro).tolist())
        rec['extra']['positive_active_concepts'] = len(fb_pos.concepts)
        timed('graph_total_pos', lambda: A.total_frozen_token_scores(fb_pos).tolist() if fb_pos.concepts else [0.] * fb.T)
        timed('graph_feature_paths_pos', lambda: A.replacement_token_scores(fb_pos).tolist() if fb_pos.concepts else [0.] * fb.T)
        # ---- A5 selection controls of 9b (same per-layer counts, same propagation)
        tr9 = C.trace(fb, fo(.8))
        K = {l: int(len(tr9['feat'][l]['idx'])) for l in range(L - 1)}
        rec['layer_counts']['circuit_adaptive_features'] = counts(tr9)
        same = C.trace(fb, fo(.8), {l: tr9['feat'][l]['idx'] for l in range(L - 1)})['token']
        rec['extra']['a5_override_identity'] = float((same - tr9['token']).abs().max())
        seed = int(hashlib.sha256(f"a5:{row['sample_id']}".encode()).hexdigest()[:8], 16)
        for s in range(3):
            rng = np.random.default_rng(seed + s)
            ov = {l: sorted(rng.choice(len(fb.feats[l][0]), K[l], replace=False).tolist()) for l in range(L - 1)}
            timed(f'a5_random_s{s}', lambda ov=ov: C.trace(fb, fo(.8), ov)['token'].tolist())
        ov = {l: fb.feats[l][2].detach().cpu().argsort(descending=True, stable=True)[:K[l]].tolist() for l in range(L - 1)}
        timed('a5_activation', lambda: C.trace(fb, fo(.8), ov)['token'].tolist())
        # ---- A6
        def ig256():
            s, err = TS.integrated_gradients(fb, base, 256, attn=True, gates=True, ln='live')
            rec['extra']['real_ig_256'] = dict(completeness_abs_error=err, difference=dR)
            return s.tolist()
        timed('real_ig_256', ig256)
        # ---- B size sweep (features only)
        traces = {}
        for t in TAUS:
            def one(t=t):
                traces[t] = C.trace(fb, fo(t))
                rec['layer_counts'][f'fo_tau{t:g}'] = counts(traces[t])
                return traces[t]['token'].tolist()
            timed(f'fo_tau{t:g}', one)
        big = traces.get(.95) or C.trace(fb, fo(.95))
        for t in PREFIX:
            def pre(t=t):
                P = C.prefix_sets(fb, big, t)
                tr = C.trace(fb, fo(.95), {l: P['feat'][l] for l in range(L - 1)})
                rec['layer_counts'][f'fo_prefix{t:g}'] = counts(tr)
                return tr['token'].tolist()
            timed(f'fo_prefix{t:g}', pre)
        # ---- C secant linearisation
        F = TS.secant_frozen(fb, base)
        for key, mode in (('secant_total', 'residual'), ('secant_feature_paths', 'linear')):
            def sec(mode=mode, key=key):
                s = (TS.gradient(fb, frozen=F, mode=mode) * (fb.x0 - base)).sum(-1)
                rec['extra'][key] = dict(completeness_abs_error=abs(float(s.sum()) - dR), difference=dR)
                return s.tolist()
            timed(key, sec)
        # ---- D LN-frozen IG
        for key, mode in (('ig_ln_detached_total', 'residual'), ('ig_ln_detached_feature_paths', 'linear')):
            def igd(mode=mode, key=key):
                s, err = TS.integrated_gradients(fb, base, 128, attn=True, gates=True, ln='detach', mode=mode)
                rec['extra'][key] = dict(completeness_abs_error=err, difference_own_chain=True)
                return s.tolist()
            timed(key, igd)
        eff = read_json(self.src / 'rows' / fname(row['sample_id']) / 'scores.json')['real_effects']
        rec['spearman'] = {k: {kind: TS.spearman_content(v, eff[kind]) for kind in ('mask', 'delete')} for k, v in m.items()}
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
            v1m = read_json(self.src / 'rows' / fname(row['sample_id']) / 'official_metrics.json')
            if v1m.get('skipped'):
                write_json(mpath, dict(sample_id=row['sample_id'], skipped=v1m['skipped'])); continue
            v1 = read_json(self.src / 'rows' / fname(row['sample_id']) / 'scores.json')
            spath = case / 'scores.json'
            t0 = time.time()
            try:
                if spath.exists():
                    rec = read_json(spath)
                    if rec['checksum'] != canonical_hash(rec['methods']):
                        raise ValueError(f'score cache corrupted: {spath}')
                else:
                    rec = self.scores_one(row, v1)
                    write_json(spath, rec)
                ev = wf.official_evaluate(ctx, row, rec['methods'], case / 'official')
                write_json(mpath, dict(sample_id=row['sample_id'], evaluation=ev, checksum=canonical_hash(ev)))
            except Exception:
                write_json(self.out / 'logs' / f"failure_attribute_{fname(row['sample_id'])}.json",
                           dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(self.out / 'progress.json', dict(completed=n, expected=len(self.rows), last=row['sample_id']))
            say(f"ROUND1 {n}/{len(self.rows)} {row['sample_id']} T={rec['T']} failures {list(rec['failures']) or 'none'} | {time.time() - t0:.0f}s")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        say('ROUND1_COMPLETE')

    # ------------------------------------------------------------------ report
    def stage_report(self):
        rep = self.out / 'report'
        rep.mkdir(exist_ok=True)
        fmt = lambda v, n=4: '—' if v is None else f'{v:.{n}f}'
        recs, failed = [], []
        for row in self.rows:
            s1 = self.src / 'rows' / fname(row['sample_id'])
            s2 = self.out / 'rows' / fname(row['sample_id'])
            if not (s2 / 'official_metrics.json').exists():
                continue
            m2 = read_json(s2 / 'official_metrics.json')
            if m2.get('skipped'):
                continue
            m1, sc1, sc2 = read_json(s1 / 'official_metrics.json'), read_json(s1 / 'scores.json'), read_json(s2 / 'scores.json')
            if sc1['failures'] or sc2['failures']:
                failed.append(dict(sample_id=row['sample_id'], failures={**sc1['failures'], **sc2['failures']})); continue
            recs.append(dict(metrics={**m1['evaluation']['metrics'], **m2['evaluation']['metrics']}, v1=sc1, v2=sc2))
        N = len(recs)
        lines = [f'# Token attribution, improvement round 1 ({self.args.sae_set}, {self.args.source_run} -> {self.args.run_id})', ''] + RULE + [
            f'Development rows: {N} paired rows (the {len(self.rows)} frozen rows of {self.args.source_run}; {len(failed)} rows with a failed '
            'method excluded).  v1 methods are read from the source run, not recomputed.  Comp (higher better) / Suff (lower better):',
            'official ALTI evaluator, deletion bins 1/5/10/20/50 %, [MASK] baseline for baseline-based methods, as v1.', '']
        if not N:
            (rep / 'summary.md').write_text('\n'.join(lines + ['no evaluated rows yet.']), encoding='utf-8')
            return
        desc = {k: (num, d) for k, num, d in R1.METHODS} | {k: (lab, d) for k, lab, d, _ in NEW}
        complexity = V1_COMPLEXITY | {k: c for k, _, _, c in NEW}
        keys = R1.KEYS + NEW_KEYS
        vals = {k: {kind: np.array([r['metrics'][k][kind] for r in recs]) for kind in ('comp', 'suff')} for k in keys}
        vals['a5_random_mean'] = {kind: np.mean([vals[f'a5_random_s{s}'][kind] for s in range(3)], axis=0) for kind in ('comp', 'suff')}
        desc['a5_random_mean'] = ('A5-rand', '9b counts per layer, random features (mean of 3 seeds, per row)')
        complexity['a5_random_mean'] = (0, 1, 0)
        order = keys + ['a5_random_mean']

        def secs(k):
            src = 'v1' if k in R1.KEYS else 'v2'
            if k == 'a5_random_mean':
                return float(np.mean([r['v2']['seconds'].get(f'a5_random_s{s}', 0.) for r in recs for s in range(3)]))
            return float(np.mean([r[src]['seconds'].get(k, 0.) for r in recs]))

        def spear(k, kind):
            if k == 'a5_random_mean':
                v = [r['v2']['spearman'][f'a5_random_s{s}'][kind] for r in recs for s in range(3)]
            else:
                v = [r['v1' if k in R1.KEYS else 'v2']['spearman'][k][kind] for r in recs]
            v = [x for x in v if x is not None]
            return float(np.mean(v)) if v else None
        rows = []
        for k in order:
            r = dict(label=desc[k][0], method=k, description=desc[k][1], N=N, seconds_per_row=secs(k))
            for kind in ('comp', 'suff'):
                own = bootstrap_ci(vals[k][kind])
                r.update({kind: own['mean'], f'{kind}_ci_low': own['ci_low'], f'{kind}_ci_high': own['ci_high']})
                for ref in ('original_alti', 'concept_ig', 'graph_feature_paths'):
                    d = bootstrap_ci(vals[k][kind] - vals[ref][kind]) if k != ref else None
                    r.update({f'd_{kind}_vs_{ref}': d and d['mean'], f'd_{kind}_vs_{ref}_ci_low': d and d['ci_low'],
                              f'd_{kind}_vs_{ref}_ci_high': d and d['ci_high']})
            r['spearman_real_mask'], r['spearman_real_delete'] = spear(k, 'mask'), spear(k, 'delete')
            rows.append(r)
        wf.csv_write(rep / 'round1_methods.csv', rows)
        R = {r['method']: r for r in rows}
        # ---------------- rule G
        worse = lambda r, kind, ref: (r[f'd_{kind}_vs_{ref}_ci_high'] < 0) if kind == 'comp' else (r[f'd_{kind}_vs_{ref}_ci_low'] > 0)
        better = lambda r, kind, ref: (r[f'd_{kind}_vs_{ref}_ci_low'] > 0) if kind == 'comp' else (r[f'd_{kind}_vs_{ref}_ci_high'] < 0)
        pool = [k for k in order if k not in ('original_alti', 'concept_ig') and not k.startswith('a5_random_s')]
        eligible = [k for k in pool if not worse(R[k], 'comp', 'concept_ig') and not worse(R[k], 'suff', 'concept_ig')
                    and (better(R[k], 'comp', 'concept_ig') or better(R[k], 'suff', 'concept_ig'))]
        sel_lines = ['## Candidates (rule above)', '']
        if not eligible:
            sel_lines += ['No eligible method: none is significantly better than Concept IG without being significantly worse on the other metric.', '']
            picks = []
        else:
            equiv = [k for k in eligible if k == 'graph_feature_paths' or (R[k]['d_comp_vs_graph_feature_paths_ci_low'] <= 0 <= R[k]['d_comp_vs_graph_feature_paths_ci_high']
                                                                          and R[k]['d_suff_vs_graph_feature_paths_ci_low'] <= 0 <= R[k]['d_suff_vs_graph_feature_paths_ci_high'])]
            raw = [('highest Comp', max(eligible, key=lambda k: R[k]['comp'])), ('lowest Suff', min(eligible, key=lambda k: R[k]['suff']))]
            picks = []
            for why, k in raw:
                final, note = k, ''
                if k in equiv:
                    simplest = min(equiv, key=lambda x: (complexity[x], x != k))
                    if simplest != k:
                        final, note = simplest, f' (rule 3: {k} is not distinguishable from method 8 on either metric; simpler {simplest} taken)'
                if final not in [p[1] for p in picks]:
                    picks.append((why, final, note))
            sel_lines += [f'Eligible ({len(eligible)}): ' + ', '.join(eligible), '',
                          f'Methods not distinguishable from method 8 on either metric: {", ".join(equiv) or "none"}.', '']
            for why, k, note in picks:
                r = R[k]
                sel_lines.append(f"- **{k}** ({desc[k][1]}) — {why}{note}: Comp {fmt(r['comp'])}, Suff {fmt(r['suff'])}; vs Concept IG ΔComp "
                                 f"{fmt(r['d_comp_vs_concept_ig'])} [{fmt(r['d_comp_vs_concept_ig_ci_low'])}, {fmt(r['d_comp_vs_concept_ig_ci_high'])}], "
                                 f"ΔSuff {fmt(r['d_suff_vs_concept_ig'])} [{fmt(r['d_suff_vs_concept_ig_ci_low'])}, {fmt(r['d_suff_vs_concept_ig_ci_high'])}]")
            sel_lines.append('')
        write_json(rep / 'candidates.json', dict(eligible=eligible, picks=[dict(reason=w, method=k, note=n) for w, k, n in picks]))
        lines += sel_lines
        # ---------------- main table
        ci = lambda r, k: '—' if r[k] is None else f"{fmt(r[k])} [{fmt(r[k + '_ci_low'])}, {fmt(r[k + '_ci_high'])}]"
        lines += ['## Main table', '',
                  '| # | method | Comp | Suff | ΔComp vs ALTI | ΔSuff vs ALTI | ΔComp vs Concept IG | ΔSuff vs Concept IG | ΔComp vs method 8 | ΔSuff vs method 8 | s / row |',
                  '|---|---|---:|---:|---|---|---|---|---|---|---:|']
        for r in rows:
            lines.append(f"| {r['label']} | {r['description']} | {fmt(r['comp'])} | {fmt(r['suff'])} | {ci(r, 'd_comp_vs_original_alti')} | "
                         f"{ci(r, 'd_suff_vs_original_alti')} | {ci(r, 'd_comp_vs_concept_ig')} | {ci(r, 'd_suff_vs_concept_ig')} | "
                         f"{ci(r, 'd_comp_vs_graph_feature_paths')} | {ci(r, 'd_suff_vs_graph_feature_paths')} | {r['seconds_per_row']:.2f} |")
        # ---------------- contrasts
        crows = []
        for q, x, y in CONTRASTS:
            c = dict(question=q, a=x, b=y)
            for kind in ('comp', 'suff'):
                d = bootstrap_ci(vals[x][kind] - vals[y][kind])
                c.update({f'd_{kind}': d['mean'], f'd_{kind}_ci_low': d['ci_low'], f'd_{kind}_ci_high': d['ci_high']})
            crows.append(c)
        wf.csv_write(rep / 'round1_contrasts.csv', crows)
        lines += ['', '## Contrasts for (g)-(j), A4, A6 (a − b, paired bootstrap 95% CI)', '', '| question | a | b | ΔComp [CI] | ΔSuff [CI] |', '|---|---|---|---|---|']
        lines += [f"| ({c['question']}) | {c['a']} | {c['b']} | {ci(c, 'd_comp')} | {ci(c, 'd_suff')} |" for c in crows]
        # ---------------- completeness, counts, checks
        def comp_err(k):
            v = [r['v2']['extra'][k]['completeness_abs_error'] for r in recs if k in r['v2']['extra']]
            return (float(np.max(v)), float(np.mean(v)), float(np.median(v))) if v else (None, None, None)
        lines += ['', '## Completeness |Σ scores − ΔR| (max / mean / median over rows)', '']
        for k in ('real_ig_256', 'secant_total', 'secant_feature_paths', 'ig_ln_detached_total', 'ig_ln_detached_feature_paths', 'ig_margin'):
            mx, mn, md = comp_err(k)
            lines.append(f'- {k}: {fmt(mx)} / {fmt(mn)} / {fmt(md)}')
        v1ig = [r['v1']['ig'].get('real_ig', {}).get('completeness_abs_error') for r in recs]
        v1ig = [x for x in v1ig if x is not None]
        if v1ig:
            lines.append(f'- real_ig (v1, 64 nodes), for comparison: {max(v1ig):.4f} / {np.mean(v1ig):.4f} / {np.median(v1ig):.4f}')
        lines += ['- secant: ΔR = real R(x) − R(base); ig_ln_detached: ΔR of the same chain (the forward is the real model / graph-linear model).',
                  f"- A5 override with 9b's own selection reproduces 9b: max |diff| {max(r['v2']['extra']['a5_override_identity'] for r in recs):.1e}",
                  f"- rows without a positive-weight active concept (A4ii scores set to 0): {sum(1 for r in recs if r['v2']['extra']['positive_active_concepts'] == 0)}", '']
        cnt_keys = ['circuit_adaptive_features'] + [f'fo_tau{t:g}' for t in TAUS] + [f'fo_prefix{t:g}' for t in PREFIX]
        layers = sorted({int(l) for r in recs for l in r['v2']['layer_counts'].get('circuit_adaptive_features', {})})
        lines += ['## B. Features kept per layer (mean over rows)', '', '| config | total | ' + ' | '.join(f'L{l}' for l in layers) + ' |',
                  '|---|---:|' + '---:|' * len(layers)]
        crow = []
        for k in cnt_keys:
            per = {l: float(np.mean([r['v2']['layer_counts'][k][str(l)] for r in recs if k in r['v2']['layer_counts']])) for l in layers}
            crow.append(dict(config=k, total=sum(per.values()), **{f'L{l}': v for l, v in per.items()}))
            lines.append(f"| {k} | {sum(per.values()):.1f} | " + ' | '.join(f'{per[l]:.1f}' for l in layers) + ' |')
        wf.csv_write(rep / 'round1_layer_counts.csv', crow)
        lines += ['', 'Pareto figure: report/pareto_comp_suff.png (size sweep + reference points).', '']
        # ---------------- (f)
        lines += ['## (f) Rank correlation with real per-token effects (mean Spearman over rows, content tokens)', '',
                  '| method | vs real [MASK] replacement | vs real deletion |', '|---|---:|---:|']
        lines += [f"| {r['method']} | {fmt(r['spearman_real_mask'], 3)} | {fmt(r['spearman_real_delete'], 3)} |" for r in rows]
        lines += ['', '## A2 (AttnLRP, lxt)', '',
                  'Skipped: it needs the lxt package in the server environment (not installed; the environment is kept fixed), rule patches of',
                  "Hugging Face's BertModel for the pinned transformers version, and an LRP rule for the Layer-11 SAE concept read-out, which lxt",
                  'does not provide.  A1 (attention + LN frozen, gradient x input) is the closest available control.', '']
        self.pareto(rep, R, desc)
        (rep / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
        say(f'REPORT {rep / "summary.md"}')
        print('\n'.join(lines))

    def pareto(self, rep, R, desc):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except Exception as exc:
            say(f'figure skipped: {exc}'); return
        sweep = ['circuit_adaptive_features'] + [f'fo_tau{t:g}' for t in TAUS] + [f'fo_prefix{t:g}' for t in PREFIX]
        refs = ['graph_total', 'graph_feature_paths', 'concept_ig', 'original_alti']
        pts = {k: (R[k]['comp'], R[k]['suff']) for k in sweep + refs}
        front = [k for k, (c, s) in pts.items() if not any(c2 >= c and s2 <= s and (c2 > c or s2 < s) for c2, s2 in pts.values())]
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        for k in sweep:
            c, s = pts[k]
            ax.scatter(c, s, c='tab:blue', marker='o', s=30)
            ax.annotate(k.replace('circuit_adaptive_features', 'fo_tau0.8 (9b)').replace('fo_', ''), (c, s), fontsize=7, xytext=(3, 3), textcoords='offset points')
        for k, mk in zip(refs, ('s', 'D', '^', 'v')):
            c, s = pts[k]
            ax.scatter(c, s, c='tab:red', marker=mk, s=45, label=desc[k][1][:40])
        fr = sorted(pts[k] for k in front)
        ax.plot([p[0] for p in fr], [p[1] for p in fr], 'k--', lw=.8, label='Pareto front')
        ax.set_xlabel('Comp (higher better)'); ax.set_ylabel('Suff (lower better)'); ax.legend(fontsize=6)
        ax.set_title('adaptive feature circuit size sweep')
        fig.tight_layout(); fig.savefig(rep / 'pareto_comp_suff.png', dpi=150); plt.close(fig)
        write_json(rep / 'pareto.json', dict(points={k: list(v) for k, v in pts.items()}, front=front))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--source-run', default='v1', help='token_sources run whose rows / methods / real effects are read')
    p.add_argument('--run-id', default='v2_round1')
    p.add_argument('--stage', choices=STAGES + ['all'], default='attribute')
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
