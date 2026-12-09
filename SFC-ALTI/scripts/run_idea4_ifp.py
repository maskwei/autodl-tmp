#!/usr/bin/env python3
"""Idea 4: Integrated Feature-Path attribution (IFP) on SST-2, with controls.  New run; nothing existing is
modified or overwritten (existing results are read only, for the reproduction checks).

Sets (GLUE SST-2; labels are never read for test rows, the evaluator uses the predicted class):
  dev      ALL GLUE-validation rows with no text overlap with GLUE test and <= max_length tokens (deduplicated
           by text hash, first occurrence; the filters of token_sources/v1/rows.json).  m / baseline / rule are
           chosen here.
  heldout  GLUE test first 1000 (<= max_length): the ALTI protocol set used by the existing tables.  NOT BLIND
           (the baselines were evaluated there before); the decision rule on it is PROVISIONAL.
  blind    GLUE test rows 1000-1820, same filter / max_length.  Config + command only; the stage refuses to run
           without --confirm-single-blind-run, and once started it can only be resumed, never restarted.

Stages (each resumable: per-example score caches, per-example official metrics)
  sanity       Step-2 checks 1-5 + 50-example smoke test (time per example per m, peak GPU memory); then STOP
  dev          all dev conditions (main conditions, baseline / rule ablations, m curve on a 200-row subset)
               requires sanity passed and --approved-after-smoke
  choose       pre-registered selection of (m, baseline, rule) from the dev metrics -> frozen_choice.json
  dev_chosen   dev rows at the chosen setting: margin root, [MASK]-baseline IFP, locality (200 rows)
  heldout      GLUE test first 1000 at the frozen choice (all conditions, both roots, locality on 200 rows)
  report       tables (CSV) + report/idea4_report.md
  blind_check  writes / checks the blind config (row filter, max_len) without attributing anything
  blind        the single blind run (guarded)

Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (default run id idea4_ifp_v1)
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
import sfc_concept_ig_workflow as wf          # noqa: E402  (official evaluator adapter, unchanged)
import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash                  # noqa: E402
from sfc_alti.model_loader import load_model, encode                                 # noqa: E402
from sfc_alti.data_loader import text_hash                                           # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path            # noqa: E402
from sfc_alti import attribution_graph as A                                          # noqa: E402
from sfc_alti import token_sources as TS                                             # noqa: E402
from sfc_alti import integrated_feature_path as IFP                                  # noqa: E402

BASE = ROOT / 'results' / 'bert' / 'bert_sst2'
STAGES = ['sanity', 'dev', 'choose', 'dev_chosen', 'gate', 'heldout', 'report', 'blind_check', 'blind']
CODE = ['scripts/run_idea4_ifp.py', 'scripts/idea4_report.py', 'sfc_alti/integrated_feature_path.py', 'sfc_alti/token_sources.py', 'sfc_alti/attribution_graph.py',
        'scripts/sfc_concept_ig_workflow.py', 'scripts/official_comp_suff.py']
SEED = 20261117
REPS = 10000
D8_NODES = 128                        # as round 1 (run_token_round1.py: ig_ln_detached_feature_paths)
M_MAIN = [8, 16]                      # IFP / IFull / IG conditions (and the m candidates of the selection)
M_CURVE = [1, 2, 4, 8, 16, 32]        # m curve (IFP and IFull, dev subset)
CURVE_ROWS = 200
LOCALITY_ROWS = 200
SANITY = dict(reproduce_rows=20, gate_rows=3, gate_alpha=.25, fd_alpha=.5, convergence_rows=50, completeness_ms=[1, 8, 16, 32],
              smoke_rows=50, smoke_ms=[1, 8, 16, 32])
# ---- pre-registered selection rule (written before any dev result exists; not changed afterwards) ----
SELECTION = dict(
    objective='dev mean(Comp) - mean(Suff) (official per-example values; higher is better)',
    tie_tolerance=0.001,
    tie_break='within tie_tolerance of the best objective, take the default / cheaper candidate in this order',
    m=dict(candidates=[8, 16], fixed=dict(baseline='zero', rule='midpoint'), order=[8, 16], rows='all dev rows'),
    baseline=dict(candidates=['zero', 'pad', 'mask'], fixed=dict(m=16, rule='midpoint'), order=['zero', 'mask', 'pad'], rows='all dev rows'),
    rule=dict(candidates=['midpoint', 'left_riemann', 'right_riemann'], fixed=dict(m=16, baseline='zero'),
              order=['midpoint', 'left_riemann', 'right_riemann'], rows='all dev rows'),
    combination='each factor chosen separately (one factor at a time around IFP-16 zero midpoint); final = (m*, baseline*, rule*)')
# ---- confirmatory hypotheses for the held-out run (written 2026-11-17 AFTER the dev gate said NO-GO for the original
# feature-path claim, BEFORE any held-out row was computed; derived from dev, frozen here, stored in heldout/started.json) ----
CONFIRMATORY = dict(
    written='2026-11-17, after the dev gate (original Idea-4 claim NO-GO), before any held-out row',
    setting=dict(m=16, baseline='zero', rule='midpoint', root='concept'),
    hypotheses=[('H1', 'IFull', 'M5', 're-linearisation along the path helps (all paths): IFull-16 vs M5'),
                ('H2', 'IFP', 'M6', 're-linearisation along the path helps (feature paths): IFP-16 vs M6'),
                ('H3', 'IFull', 'IG', 'frozen graphs beat live-model IG (all paths): IFull-16 vs IG-16'),
                ('H4', 'IFP', 'IG', 'frozen graphs beat live-model IG (feature paths): IFP-16 vs IG-16'),
                ('H5', 'IFull', 'C8', 'IFull-16 beats the best existing Suff method: IFull-16 vs C-8')],
    test='two-sided Wilcoxon signed-rank per metric (Comp, Suff); Holm over all 10 tests; paired bootstrap 95% CIs',
    beats='first method better on at least one metric with Holm p < .05 and not significantly worse on the other',
    claims={'A: re-linearising the frozen graph along the input path beats single-point linearisation': ['H1', 'H2'],
            'B: integrating through frozen graphs beats integrating through the live model': ['H3', 'H4'],
            'C: IFull-16 beats C-8': ['H5']})


def confirm_family():
    st = CONFIRMATORY['setting']
    key = lambda meth: cond(meth, root=st['root'], m=st['m'], baseline=st['baseline'], rule=st['rule'])['key']
    return [(key(a), key(b), f'{h}: {a} vs {b}') for h, a, b, _ in CONFIRMATORY['hypotheses']]


DESCRIPTIONS = {
    'M5': 'frozen graph at x, all paths (graph_total; existing code)',
    'M6': 'frozen graph at x, feature paths only (graph_feature_paths; existing code)',
    'C8': 'C-8 secant linearisation, feature paths, [MASK] baseline (existing code; margin root: defined in integrated_feature_path)',
    'D8': 'D-8: IG with LN denominators detached, feature paths, [MASK] baseline, 128 Gauss-Legendre nodes (existing code; descriptive)',
    'IFP': 'integrated feature path, gamma = 0',
    'IFull': 'integrated full propagation, gamma = 1 (control)',
    'IG': 'standard IG of the real model, same root / x0 space / baseline / alphas (control)',
}


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


# ====================================================================================
# conditions
# ====================================================================================
def cond(method, root='concept', m=1, baseline='zero', rule='midpoint'):
    if method in ('M5', 'M6', 'C8', 'D8'):
        c = dict(method=method, root=root, m=1, baseline={'M5': 'zero', 'M6': 'zero', 'C8': 'mask', 'D8': 'mask'}[method], rule='-')
        c['key'] = f'{method}__{root}'
    else:
        c = dict(method=method, root=root, m=int(m), baseline=baseline, rule=rule)
        c['key'] = f'{method}__{root}__m{int(m)}__{baseline}__{rule}'
    c['gamma'] = {'IFP': 0., 'IFull': 1., 'M5': 1., 'M6': 0., 'C8': 0., 'D8': 0.}.get(method)
    return c


def label(c):
    if c['method'] in ('M5', 'M6', 'C8', 'D8'):
        return c['method'] if c['root'] == 'concept' else f"{c['method']} (margin)"
    extra = '' if (c['baseline'], c['rule']) == ('zero', 'midpoint') else f" [{c['baseline']}, {c['rule']}]"
    return f"{c['method']}-{c['m']}{extra}" + ('' if c['root'] == 'concept' else ' (margin)')


def dev_conditions():
    main = [cond(k) for k in ('M5', 'M6', 'C8', 'D8')]
    for m in M_MAIN:
        main += [cond('IFP', m=m), cond('IFull', m=m), cond('IG', m=m)]
    abl = [cond('IFP', m=16, baseline=b) for b in ('pad', 'mask')] + [cond('IFP', m=16, rule=r) for r in ('left_riemann', 'right_riemann')]
    curve = [cond(meth, m=m) for meth in ('IFP', 'IFull') for m in M_CURVE]
    return main, abl, curve


def final_conditions(choice):
    m, b, r = choice['m'], choice['baseline'], choice['rule']
    con = [cond(k) for k in ('M5', 'M6', 'C8', 'D8')]
    for mm in [m] + [x for x in M_MAIN if x != m]:
        con += [cond('IFP', m=mm, baseline=b, rule=r), cond('IFull', m=mm, baseline=b, rule=r), cond('IG', m=mm, baseline=b, rule=r)]
    if b != 'mask':
        con.append(cond('IFP', m=m, baseline='mask', rule=r))           # baseline-confound control next to C-8
    mar = [cond(k, root='margin') for k in ('M5', 'M6', 'C8')] + [cond(k, root='margin', m=m, baseline=b, rule=r) for k in ('IFP', 'IFull', 'IG')]
    return con, mar


def family(choice, root):
    m, b, r = choice['m'], choice['baseline'], choice['rule']
    ifp = cond('IFP', root=root, m=m, baseline=b, rule=r)['key']
    return ifp, [(ifp, cond('M6', root=root)['key'], 'IFP vs M6'), (ifp, cond('C8', root=root)['key'], 'IFP vs C-8'),
                 (ifp, cond('IFull', root=root, m=m, baseline=b, rule=r)['key'], f'IFP vs IFull (m = {m})'),
                 (ifp, cond('IG', root=root, m=m, baseline=b, rule=r)['key'], f'IFP vs IG (m = {m})')]


# ====================================================================================
# statistics
# ====================================================================================
def boot(x, reps=REPS, seed=42):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for s in range(0, reps, 1000):
        idx = rng.integers(0, len(x), (min(1000, reps - s), len(x)))
        means[s:s + len(idx)] = x[idx].mean(1)
    return dict(mean=float(x.mean()), ci_low=float(np.quantile(means, .025)), ci_high=float(np.quantile(means, .975)))


def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if not np.any(d != 0):
        return 1.0
    return float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.] * len(ps), 0.
    for k, i in enumerate(order):
        run = max(run, min(1., (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def read_json_roundtrip(value):
    """value as it reads back from JSON (tuples -> lists etc.), for comparisons with stored records."""
    import json
    return json.loads(json.dumps(value, default=str))


def spearman(a, b):
    v = TS.spearman_content(a, b)
    return None if v is None or not np.isfinite(v) else v


# ====================================================================================
# runner
# ====================================================================================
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
        self.selected = [int(f) for f in sel['selected']['11']]
        if self.selected != [int(f) for f in self.weights['feature_ids']]:
            raise ValueError('frozen weights and Layer-11 selection disagree')
        self.out = self.set_dir / 'token_sources' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.identity = dict(kind='idea4_integrated_feature_path', sae_set=args.sae_set, pipeline_run=args.pipeline_run,
                             model=self.metadata['model_fingerprint'], sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                             weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'),
                             max_length=self.cfg['max_length'], evaluator=dict(bins=[.01, .05, .1, .2, .5], max_len=200, aggregation='five drops / 6'),
                             d8_nodes=D8_NODES, selection=SELECTION, seed=SEED)
        self.id_hash = canonical_hash(self.identity)
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != self.identity:
            raise SystemExit(f'{path} differs (model / SAEs / weights / protocol changed): use a new --run-id')
        write_json(path, self.identity)
        self.ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)

    # ------------------------------------------------------------------ rows
    def _glue(self, split):
        from datasets import Dataset
        return Dataset.from_file(str(next((ROOT / 'cache' / 'datasets' / 'glue' / 'sst2').rglob(f'glue-{split}.arrow'))))

    def _fits(self, s):
        return len(self.tokenizer(s)['input_ids']) <= self.cfg['max_length']

    def dev_rows(self):
        p = self.out / 'dev' / 'rows.json'
        if p.exists():
            return read_json(p)['rows']
        val, test = self._glue('validation'), self._glue('test')
        test_hashes = {text_hash(r['sentence']) for r in test}
        prov = {}
        v1 = self.set_dir / 'token_sources' / 'v1' / 'rows.json'
        v1_hashes = {r['text_hash'] for r in read_json(v1)['rows']} if v1.exists() else None
        devp = self.pipe / 'dev_samples.json'
        part1 = {r['text_hash'] for r in read_json(devp)} if devp.exists() else None
        parts_p = BASE / 'data_partitions.json'
        parts = {k: {r['text_hash'] for r in v} for k, v in read_json(parts_p).items()} if parts_p.exists() else None
        rows, seen, n_overlap, n_long, n_dup = [], set(), 0, 0, 0
        for i, r in enumerate(val):
            s = r['sentence']
            h = text_hash(s)
            if h in seen:
                n_dup += 1; continue
            seen.add(h)
            if h in test_hashes:
                n_overlap += 1; continue
            if not self._fits(s):
                n_long += 1; continue
            rows.append(dict(sample_id=f'sst2:token_dev:{i}', original_index=i, text=s, text_hash=h,
                             in_token_sources_v1=None if v1_hashes is None else h in v1_hashes,
                             in_part1_concept_dev=None if part1 is None else h in part1,
                             in_data_partitions=None if parts is None else sorted(k for k, v in parts.items() if h in v)))
        info = dict(source='GLUE SST-2 validation', n_validation=len(val), duplicates_skipped=n_dup, test_text_overlap_skipped=n_overlap,
                    longer_than_max_length_skipped=n_long, n_rows=len(rows), max_length=self.cfg['max_length'],
                    in_token_sources_v1=None if v1_hashes is None else sum(bool(r['in_token_sources_v1']) for r in rows))
        write_json(p, dict(rows=rows, info=info))
        return rows

    def test_rows(self, start=0, stop=1000):
        """Exactly run_token_test1000.test_rows (GLUE test rows [start, stop) within max_length)."""
        test = self._glue('test')
        rows = []
        for i in range(start, min(stop, len(test))):
            s = test[i]['sentence']
            if self._fits(s):
                rows.append(dict(sample_id=f'sst2:official_test:{i}', original_index=i, text=s, text_hash=text_hash(s)))
        return rows

    def perm(self, rows):
        rng = np.random.default_rng(SEED)
        return [rows[i] for i in rng.permutation(len(rows))]

    # ------------------------------------------------------------------ per-row state
    def row_dir(self, set_name, row):
        return self.out / set_name / 'rows' / row['sample_id'].replace(':', '_')

    def state(self, row):
        st = SimpleNamespace(row=row, fb=None, fb_m=None, bases={}, build_seconds=0.)
        t0 = time.time()
        batch = encode(self.tokenizer, row['text'], self.cfg, self.cfg['device'])
        with torch.no_grad():
            target = int(self.model(**batch).logits.argmax(-1))
        st.batch, st.target, st.ids = batch, target, batch['input_ids'][0].tolist()
        st.fb = A.FrozenBert(self.model, self.saes, batch, list(zip(self.selected, self.weights['coefficients'][str(target)])))
        st.fb_m = A.FrozenBert(self.model, self.saes, batch, None)
        for fb in (st.fb, st.fb_m):
            if fb.forward_error > self.args.exactness_tolerance:
                raise RuntimeError(f"frozen forward differs from the model ({fb.forward_error:.2e}) for {row['sample_id']}")
        st.build_seconds = time.time() - t0
        return st

    def base(self, st, kind, fb):
        key = (kind, id(fb))
        if key not in st.bases:
            st.bases[key] = TS.baseline_x0(fb, self.tokenizer) if kind == 'c8_mask' else IFP.baseline_x0(fb, self.tokenizer, kind)
        return st.bases[key]

    def compute(self, st, c):
        fb = st.fb if c['root'] == 'concept' else st.fb_m
        if c['root'] == 'concept' and not fb.concepts:
            return [0.] * fb.T, dict(skipped='no active concept at CLS')
        meth, extra = c['method'], {}
        if meth == 'M5':
            s = A.total_frozen_token_scores(fb)
        elif meth == 'M6':
            s = A.replacement_token_scores(fb)
        elif meth == 'C8':
            b = self.base(st, 'c8_mask', fb)
            if c['root'] == 'concept':          # existing code, exactly run_token_round1 / run_token_test1000
                F = TS.secant_frozen(fb, b)
                s = (TS.gradient(fb, frozen=F, mode='linear') * (fb.x0 - b)).sum(-1)
            else:
                s = IFP.secant_scores(fb, b, 'margin')
        elif meth == 'D8':
            if c['root'] != 'concept':
                raise ValueError('D-8 is defined for the concept root only')
            s, err = TS.integrated_gradients(fb, self.base(st, 'c8_mask', fb), D8_NODES, attn=True, gates=True, ln='detach', mode='linear')
            extra['own_chain_completeness_abs_error'] = err
        elif meth in ('IFP', 'IFull'):
            s, info = IFP.ifp_scores(fb, self.base(st, c['baseline'], fb), c['m'], c['gamma'], c['rule'], c['root'], self.args.alpha_chunk)
            extra.update({k: v for k, v in info.items() if k != 'alphas'})
        elif meth == 'IG':
            s, _ = IFP.ig_scores(fb, self.base(st, c['baseline'], fb), c['m'], c['rule'], c['root'], self.args.alpha_chunk)
        else:
            raise ValueError(meth)
        return [float(v) for v in s.tolist()], extra

    def scores(self, set_name, row, conds, st_holder):
        """Cached token scores {key: record}; computes the missing ones (records seconds and peak GPU memory)."""
        d = self.row_dir(set_name, row) / 'scores'
        out = {}
        for c in conds:
            p = d / f"{c['key']}.json"
            if p.exists():
                rec = read_json(p)
                if rec['identity'] != self.id_hash or rec['checksum'] != canonical_hash(rec['scores']):
                    raise ValueError(f'score cache does not match this run / is corrupted: {p}')
                out[c['key']] = rec
                continue
            if st_holder.get('st') is None:
                st_holder['st'] = self.state(row)
            st = st_holder['st']
            cuda = torch.cuda.is_available() and self.cfg['device'] == 'cuda'
            if cuda:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            s, extra = self.compute(st, c)
            if cuda:
                torch.cuda.synchronize()
            rec = dict(sample_id=row['sample_id'], identity=self.id_hash, condition={k: v for k, v in c.items() if k != 'key'},
                       input_ids=st.ids, target_class=st.target, active_concepts=len(st.fb.concepts or []), scores=s,
                       seconds=time.time() - t0, frozen_build_seconds=st.build_seconds,
                       peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None, extra=extra)
            rec['checksum'] = canonical_hash(s)
            write_json(p, rec)
            out[c['key']] = rec
        return out

    def roots(self, set_name, row, st_holder):
        """Real-model roots at x and at every baseline (completeness gap), cached."""
        p = self.row_dir(set_name, row) / 'roots.json'
        if p.exists():
            return read_json(p)
        if st_holder.get('st') is None:
            st_holder['st'] = self.state(row)
        st = st_holder['st']
        out = dict(identity=self.id_hash)
        for root, fb in (('concept', st.fb), ('margin', st.fb_m)):
            if root == 'concept' and not fb.concepts:
                out[root] = None; continue
            out[root] = {k: IFP.real_roots(fb, self.base(st, k, fb), root) for k in IFP.BASELINES}
            out[root]['c8_mask'] = IFP.real_roots(fb, self.base(st, 'c8_mask', fb), root)
        write_json(p, out)
        return out

    def locality(self, set_name, row, st_holder):
        """Real margin drop when deleting only token q (positions renumbered, as the evaluator)."""
        p = self.row_dir(set_name, row) / 'locality.json'
        if p.exists():
            return read_json(p)
        if st_holder.get('st') is None:
            st_holder['st'] = self.state(row)
        st = st_holder['st']
        ids, t = st.ids, st.target
        dev = self.cfg['device']

        def margins(seqs):
            outv = []
            for i in range(0, len(seqs), 64):
                x = torch.tensor(seqs[i:i + 64], device=dev)
                with torch.no_grad():
                    lg = self.model(input_ids=x, attention_mask=torch.ones_like(x)).logits
                outv += (lg[:, t] - lg[:, 1 - t]).tolist()
            return outv
        m0 = margins([ids])[0]
        drops = [0.] + [m0 - v for v in margins([ids[:q] + ids[q + 1:] for q in range(1, len(ids) - 1)])] + [0.]
        rec = dict(identity=self.id_hash, margin=m0, delete_drop=drops)
        write_json(p, rec)
        return rec

    def metrics(self, set_name, row, recs):
        """Official Comp / Suff per condition (cached per key; one evaluator call for all missing keys)."""
        d = self.row_dir(set_name, row) / 'metrics'
        out, missing = {}, {}
        for k, rec in recs.items():
            p = d / f'{k}.json'
            if p.exists():
                m = read_json(p)
                if m['scores_checksum'] != rec['checksum']:
                    raise ValueError(f'metrics were computed from other scores: {p}')
                out[k] = m
            else:
                missing[k] = {'scores': rec['scores']}
        if missing:
            ev = wf.official_evaluate(self.ctx, row, missing, self.row_dir(set_name, row) / 'official')
            for k in missing:
                m = dict(sample_id=row['sample_id'], comp=ev['metrics'][k]['comp'], suff=ev['metrics'][k]['suff'],
                         curves=ev['curves'][k], scores_checksum=recs[k]['checksum'])
                write_json(d / f'{k}.json', m)
                out[k] = m
        return out

    def run_rows(self, set_name, rows, conds, tag, loc_ids=(), evaluate=True):
        for n, row in enumerate(rows, 1):
            t0 = time.time()
            holder = {}
            try:
                recs = self.scores(set_name, row, conds, holder)
                self.roots(set_name, row, holder)
                if row['sample_id'] in loc_ids:
                    self.locality(set_name, row, holder)
                if evaluate:
                    self.metrics(set_name, row, recs)
            except Exception:
                write_json(self.out / 'logs' / f"failure_{tag}_{row['sample_id'].replace(':', '_')}.json",
                           dict(sample_id=row['sample_id'], traceback=traceback.format_exc()))
                raise
            write_json(self.out / set_name / f'progress_{tag}.json', dict(completed=n, expected=len(rows), last=row['sample_id']))
            if n == 1 or n % 20 == 0 or n == len(rows):
                say(f"{tag.upper()} {n}/{len(rows)} {row['sample_id']} {time.time() - t0:.1f}s")
            del holder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------ stage: sanity
    def stage_sanity(self):
        S = SANITY
        d = self.out / 'sanity'
        d.mkdir(parents=True, exist_ok=True)
        dev = self.dev_rows()
        pool = []                                     # rows only: FrozenBert states are rebuilt per check (GPU memory)
        for row in self.perm(dev):                    # rows with an active concept (the concept root exists)
            if self.state(row).fb.concepts:
                pool.append(row)
            if len(pool) >= max(S['smoke_rows'], S['convergence_rows']):
                break
        states = lambda rows: ((r, self.state(r)) for r in rows)
        res = dict(rows=[r['sample_id'] for r in pool])
        # ---- 1. m = 1 reproduces M6 (gamma 0) and M5 (gamma 1)
        rep = []
        for row, st in states(pool[:S['reproduce_rows']]):
            for root, fb in (('concept', st.fb), ('margin', st.fb_m)):
                b = IFP.baseline_x0(fb, self.tokenizer, 'zero')
                for meth, ref_fn, g in (('M6', A.replacement_token_scores, 0.), ('M5', A.total_frozen_token_scores, 1.)):
                    ref = ref_fn(fb).cpu()
                    new, _ = IFP.ifp_scores(fb, b, 1, g, 'midpoint', root)
                    diff = float((new[1:-1] - ref[1:-1]).abs().max())
                    rep.append(dict(sample_id=row['sample_id'], root=root, method=meth, gamma=g, max_abs_diff_content=diff,
                                    max_abs_ref=float(ref[1:-1].abs().max()), specials_new=[float(new[0]), float(new[-1])]))
        worst = max(r['max_abs_diff_content'] / max(1., r['max_abs_ref']) for r in rep)
        res['check1_reproduce'] = dict(rows=rep, max_abs_diff=max(r['max_abs_diff_content'] for r in rep), worst_relative=worst,
                                       passed=worst < 1e-5,
                                       note='content tokens; [CLS]/[SEP] score 0 by design (kept at x0), ignored by the evaluator')
        say(f"CHECK1 m=1 reproduction: max |diff| {res['check1_reproduce']['max_abs_diff']:.2e} (relative {worst:.2e})")
        # ---- 2. gates recomputed at alpha = 0.25 vs alpha = 1
        gates = []
        for row, st in states(pool[:S['gate_rows']]):
            fb = st.fb
            b = IFP.baseline_x0(fb, self.tokenizer, 'zero')
            G = IFP.PointGates(fb, IFP.path_points(fb.x0, b, [S['gate_alpha'], 1.]))
            per = []
            for l in range(fb.L):
                sets = []
                for i in range(2):
                    pt, pos, feat = G.active[l]
                    sel = pt == i
                    sets.append(set(zip(pos[sel].tolist(), feat[sel].tolist())))
                inter, union = len(sets[0] & sets[1]), len(sets[0] | sets[1])
                per.append(dict(layer=l, attn_max_abs_diff=float((G.P[l][0] - G.P[l][1]).abs().max()),
                                attn_mean_abs_diff=float((G.P[l][0] - G.P[l][1]).abs().mean()),
                                topk_jaccard=inter / union if union else 1., active_a=len(sets[0]), active_1=len(sets[1]),
                                error_norm_a=float(G.e[l][0].norm()), error_norm_1=float(G.e[l][1].norm()),
                                gelu_gate_max_abs_diff=float((G.gate[l][0] - G.gate[l][1]).abs().max())))
            at1 = max(float((G.P[l][1] - fb.P[l]).abs().max()) for l in range(fb.L))
            gates.append(dict(sample_id=row['sample_id'], alpha=S['gate_alpha'], layers=per, alpha1_vs_frozenbert_attn_max_abs_diff=at1,
                              differ=any(p['attn_max_abs_diff'] > 1e-4 for p in per) and any(p['topk_jaccard'] < 1 for p in per)
                              and any(abs(p['error_norm_a'] - p['error_norm_1']) > 1e-4 for p in per)))
        res['check2_gates'] = dict(rows=gates, passed=all(g['differ'] and g['alpha1_vs_frozenbert_attn_max_abs_diff'] < 1e-5 for g in gates))
        say(f"CHECK2 gates recomputed: {res['check2_gates']['passed']}")
        # ---- 3. autograd vs finite difference of the SAME frozen graph (float64 copy; float32 reported too)
        res['check3_gradient'] = self.gradient_check(pool[0])
        say(f"CHECK3 gradient: worst relative error float64 {res['check3_gradient']['worst_relative_float64']:.2e}")
        # ---- 4. convergence m = 16 vs 32
        conv = {}
        for g in (0., 1.):
            rhos = []
            for row, st in states(pool[:S['convergence_rows']]):
                b = IFP.baseline_x0(st.fb, self.tokenizer, 'zero')
                a16, _ = IFP.ifp_scores(st.fb, b, 16, g, 'midpoint', 'concept', self.args.alpha_chunk)
                a32, _ = IFP.ifp_scores(st.fb, b, 32, g, 'midpoint', 'concept', self.args.alpha_chunk)
                rhos.append(spearman(a16.tolist(), a32.tolist()))
            r = [x for x in rhos if x is not None]
            conv[str(g)] = dict(mean=float(np.mean(r)), median=float(np.median(r)), min=float(np.min(r)), n=len(r))
        res['check4_convergence'] = conv
        say(f"CHECK4 Spearman m16 vs m32: {conv}")
        # ---- 5. completeness gap
        comp = []
        for row, st in states(pool[:S['convergence_rows']]):
            fb = st.fb
            b = IFP.baseline_x0(fb, self.tokenizer, 'zero')
            rr = IFP.real_roots(fb, b, 'concept')
            for g in (0., 1.):
                for m in S['completeness_ms']:
                    s, info = IFP.ifp_scores(fb, b, m, g, 'midpoint', 'concept', self.args.alpha_chunk)
                    tot = float(s[1:-1].sum())
                    comp.append(dict(sample_id=row['sample_id'], gamma=g, m=m, sum_scores=tot,
                                     delta_preact=rr['preact'][0] - rr['preact'][1], delta_topk=rr['topk'][0] - rr['topk'][1],
                                     concept_inactive_rate=info.get('concept_inactive_rate')))
        res['check5_completeness'] = dict(rows=comp, summary=completeness_summary(comp, ('gamma', 'm')))
        say('CHECK5 completeness ' + '; '.join(f"g{r['gamma']} m{r['m']}: median |sum/dR| {r['median_ratio_preact']:.3g}"
                                              for r in res['check5_completeness']['summary']))
        # ---- 6. smoke: time per example per m, peak GPU memory, end-to-end evaluator on 50 dev rows
        smoke_conds = [cond(k) for k in ('M5', 'M6', 'C8', 'D8')] + [cond(meth, m=m) for meth in ('IFP', 'IFull', 'IG') for m in S['smoke_ms']]
        rows = pool[:S['smoke_rows']]
        t0 = time.time()
        self.run_rows('dev', rows, smoke_conds, 'smoke', evaluate=True)
        wall = time.time() - t0
        tab = {}
        for row in rows:
            for c in smoke_conds:
                rec = read_json(self.row_dir('dev', row) / 'scores' / f"{c['key']}.json")
                t = tab.setdefault(c['key'], dict(condition=label(c), seconds=[], peak_gpu_mb=[]))
                t['seconds'].append(rec['seconds'])
                if rec['peak_gpu_mb'] is not None:
                    t['peak_gpu_mb'].append(rec['peak_gpu_mb'])
        smoke = [dict(key=k, condition=v['condition'], seconds_mean=float(np.mean(v['seconds'])), seconds_median=float(np.median(v['seconds'])),
                      peak_gpu_mb_max=float(max(v['peak_gpu_mb'])) if v['peak_gpu_mb'] else None) for k, v in tab.items()]
        lens = [len(self.tokenizer(r['text'])['input_ids']) for r in rows]
        res['check6_smoke'] = dict(rows=len(rows), wall_seconds_incl_evaluator=wall, wall_seconds_per_row=wall / len(rows),
                                   tokens_mean=float(np.mean(lens)), tokens_max=int(max(lens)), table=smoke,
                                   device=self.cfg['device'], gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        res['passed'] = res['check1_reproduce']['passed'] and res['check2_gates']['passed'] and res['check3_gradient']['passed']
        write_json(d / 'sanity.json', res)
        (d / 'sanity_summary.md').write_text(sanity_markdown(res), encoding='utf-8')
        print(sanity_markdown(res))
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'}: STOP here and review sanity/sanity_summary.md before the full run "
            f"(the dev stage needs --approved-after-smoke)")

    def gradient_check(self, row):
        import copy
        out = dict(alpha=SANITY['fd_alpha'], cases=[])
        for dtype in (torch.float64, torch.float32):
            model = copy.deepcopy(self.model).to(dtype) if dtype == torch.float64 else self.model
            saes = {l: copy.deepcopy(s).to(dtype) for l, s in self.saes.items()} if dtype == torch.float64 else self.saes
            batch = encode(self.tokenizer, row['text'], self.cfg, self.cfg['device'])
            with torch.no_grad():
                target = int(self.model(**batch).logits.argmax(-1))
            for root in ('concept', 'margin'):
                concepts = list(zip(self.selected, self.weights['coefficients'][str(target)])) if root == 'concept' else None
                fb = A.FrozenBert(model, saes, batch, concepts)
                b = IFP.baseline_x0(fb, self.tokenizer, 'zero')
                X = IFP.path_points(fb.x0, b, [SANITY['fd_alpha']])
                G = IFP.PointGates(fb, X)
                gen = torch.Generator(device='cpu').manual_seed(SEED)
                v = torch.zeros_like(X)
                v[:, 1:-1] = torch.randn(X[:, 1:-1].shape, generator=gen, dtype=torch.float64).to(X.device, dtype)
                v = v * (fb.x0 - b)[1:-1].norm() / v.norm()
                for g in (0., 1.):
                    Xg = X.clone().requires_grad_(True)
                    with torch.enable_grad():
                        grad = torch.autograd.grad(IFP.frozen_root(fb, G, Xg, g, root).sum(), Xg)[0]
                    ad = float((grad * v).sum())
                    for eps in (1e-1, 1e-2, 1e-3):
                        with torch.no_grad():
                            fd = float((IFP.frozen_root(fb, G, X + eps * v, g, root) - IFP.frozen_root(fb, G, X - eps * v, g, root)).sum()) / (2 * eps)
                        out['cases'].append(dict(dtype=str(dtype).split('.')[-1], root=root, gamma=g, eps=eps, autograd=ad, finite_difference=fd,
                                                 relative_error=abs(ad - fd) / max(abs(ad), abs(fd), 1e-12)))
            if dtype == torch.float64:
                del model, saes
        r64 = [c for c in out['cases'] if c['dtype'] == 'float64']
        best = {}
        for c in r64:
            k = (c['root'], c['gamma'])
            best[k] = min(best.get(k, 1.), c['relative_error'])
        out['worst_relative_float64'] = max(best.values())
        out['passed'] = out['worst_relative_float64'] < 1e-3
        out['note'] = ('directional derivative along a random content-row direction at x(alpha); the frozen graph is affine in X, '
                       'so the central difference is exact up to rounding; per (root, gamma) the best eps is taken')
        return out

    # ------------------------------------------------------------------ stage: dev
    def stage_dev(self):
        s = self.out / 'sanity' / 'sanity.json'
        if not s.exists() or not read_json(s)['passed']:
            raise SystemExit('sanity checks have not passed: run --stage sanity first')
        if not self.args.approved_after_smoke:
            raise SystemExit('the smoke-test numbers must be reviewed first: rerun with --approved-after-smoke')
        rows = self.dev_rows()
        main, abl, curve = dev_conditions()
        sub = {r['sample_id'] for r in self.perm(rows)[:CURVE_ROWS]}
        write_json(self.out / 'dev' / 'curve_rows.json', sorted(sub))
        self.run_rows('dev', rows, main + abl, 'dev_main')
        self.run_rows('dev', [r for r in rows if r['sample_id'] in sub], curve, 'dev_curve')
        say('DEV_COMPLETE')

    # ------------------------------------------------------------------ stage: choose
    def load_metrics(self, set_name, rows, keys):
        """{key: {'comp': array, 'suff': array}} over rows where every key exists; plus the row list."""
        keep, vals = [], {k: {'comp': [], 'suff': [], 'curves': []} for k in keys}
        for row in rows:
            d = self.row_dir(set_name, row) / 'metrics'
            if not all((d / f'{k}.json').exists() for k in keys):
                continue
            keep.append(row)
            for k in keys:
                m = read_json(d / f'{k}.json')
                vals[k]['comp'].append(m['comp']); vals[k]['suff'].append(m['suff']); vals[k]['curves'].append(m['curves'])
        return {k: {kk: np.asarray(vv, float) if kk != 'curves' else vv for kk, vv in v.items()} for k, v in vals.items()}, keep

    def stage_choose(self):
        rows = self.dev_rows()
        out, choice = {}, {}
        for factor, spec in (('m', SELECTION['m']), ('baseline', SELECTION['baseline']), ('rule', SELECTION['rule'])):
            fx = dict(m=spec['fixed'].get('m'), baseline=spec['fixed'].get('baseline'), rule=spec['fixed'].get('rule'))
            cands = []
            for v in spec['candidates']:
                p = dict(fx, **{factor: v})
                cands.append((v, cond('IFP', m=p['m'], baseline=p['baseline'], rule=p['rule'])['key']))
            vals, keep = self.load_metrics('dev', rows, [k for _, k in cands])
            if len(keep) < len(rows):
                raise SystemExit(f'dev metrics incomplete for factor {factor}: {len(keep)} of {len(rows)} rows')
            tab = [dict(value=v, key=k, comp=float(vals[k]['comp'].mean()), suff=float(vals[k]['suff'].mean()),
                        objective=float(vals[k]['comp'].mean() - vals[k]['suff'].mean())) for v, k in cands]
            best = max(t['objective'] for t in tab)
            pick = next(v for v in spec['order'] if next(t for t in tab if t['value'] == v)['objective'] >= best - SELECTION['tie_tolerance'])
            choice[factor] = pick
            out[factor] = dict(table=tab, best_objective=best, chosen=pick, n_rows=len(keep))
        rec = dict(choice=choice, selection_rule=SELECTION, details=out, dev_rows=len(rows))
        p = self.out / 'frozen_choice.json'
        if p.exists():
            old = read_json(p)
            if old['choice'] != choice:
                raise SystemExit(f'{p} exists with a different choice {old["choice"]}: the choice is frozen; investigate')
        write_json(p, rec)
        say(f'FROZEN CHOICE {choice}')

    def choice(self):
        p = self.out / 'frozen_choice.json'
        if not p.exists():
            raise SystemExit('run --stage choose first')
        return read_json(p)['choice']

    # ------------------------------------------------------------------ stage: dev_chosen / heldout / blind
    def stage_dev_chosen(self):
        rows = self.dev_rows()
        con, mar = final_conditions(self.choice())
        loc = {r['sample_id'] for r in self.perm(rows)[:LOCALITY_ROWS]}
        self.run_rows('dev', rows, con + mar, 'dev_chosen', loc_ids=loc)
        say('DEV_CHOSEN_COMPLETE')

    def _guarded(self, set_name, rows, extra):
        ch = self.choice()
        started = self.out / set_name / 'started.json'
        sig = dict(choice=ch, rows=canonical_hash([r['text_hash'] for r in rows]), n_rows=len(rows), identity=self.id_hash, **extra)
        if started.exists():
            old = {k: v for k, v in read_json(started).items() if k != 'started_unix'}
            if old != read_json_roundtrip(sig):
                raise SystemExit(f'{started} differs: this set may be run only once, with the frozen choice (resume only)')
        else:
            write_json(started, dict(sig, started_unix=time.time()))
        con, mar = final_conditions(ch)
        loc = {r['sample_id'] for r in rows[:LOCALITY_ROWS]}
        self.run_rows(set_name, rows, con + mar, set_name, loc_ids=loc)
        say(f'{set_name.upper()}_COMPLETE')

    def stage_gate(self):
        """Automatic go / no-go for the held-out run, fixed in code before the dev results were read: the decision rule
        applied to the DEV rows at the frozen choice (concept root; 8 two-sided Wilcoxon tests, Holm).  GO only if IFP
        beats M6 AND beats C-8 (Suff or Comp better with Holm p < .05, no significant loss on the other metric) AND is
        not significantly worse than IFull at the same m on either metric.  Writes dev_gate.json; always exits 0."""
        from idea4_report import family_tests, decision
        ch = self.choice()
        rows = self.dev_rows()
        ifp, fam = family(ch, 'concept')
        keys = sorted({k for a, b, _ in fam for k in (a, b)})
        vals, keep = self.load_metrics('dev', rows, keys)
        if len(keep) < len(rows):
            raise SystemExit(f'dev metrics incomplete for the gate: {len(keep)} of {len(rows)} rows (run dev_chosen first)')
        tests = family_tests(vals, fam)
        dec = decision(tests)
        rec = dict(go=bool(dec['success']), decision=dec, choice=ch, n_rows=len(keep), tests=tests,
                   rule='GO iff IFP beats M6 and C-8 on dev (Suff or Comp, Holm p < .05, no significant loss on the other) '
                        'and is not significantly worse than IFull at the same m')
        write_json(self.out / 'dev_gate.json', rec)
        say(f"DEV GATE: {'GO -> held-out will run' if rec['go'] else 'NO-GO -> held-out is skipped'} "
            f"(beats M6 {dec['beats_M6']}, beats C-8 {dec['beats_C8']}, not worse than IFull {dec['feature_path_not_worse_than_IFull']})")

    def stage_heldout(self):
        if self.args.require_dev_gate:
            g = self.out / 'dev_gate.json'
            if not g.exists():
                raise SystemExit('--require-dev-gate: run --stage gate first')
            gate = read_json(g)
            if gate['choice'] != self.choice():
                raise SystemExit('dev_gate.json was computed for another choice')
            if not gate['go']:
                say('HELD-OUT SKIPPED: the dev gate is NO-GO (dev_gate.json); the held-out set was not touched')
                return
        ch = self.choice()
        st = CONFIRMATORY['setting']
        if (ch['m'], ch['baseline'], ch['rule']) != (st['m'], st['baseline'], st['rule']):
            raise SystemExit(f'frozen choice {ch} differs from the confirmatory setting {st}')
        self._guarded('heldout', self.test_rows(0, 1000), dict(label='ALTI protocol set (GLUE test first 1000), not blind',
                                                                confirmatory=CONFIRMATORY))

    def blind_config(self):
        p = ROOT / 'configs' / 'idea4_blind_sst2_test1000_1820.yaml'
        import yaml
        return yaml.safe_load(p.read_text(encoding='utf-8'))

    def stage_blind_check(self):
        bc = self.blind_config()
        if bc['max_length'] != self.cfg['max_length'] or bc['evaluator_max_len'] != 200:
            raise SystemExit(f"blind config max_length {bc['max_length']} / evaluator {bc['evaluator_max_len']} differ from the "
                             f"first-1000 protocol ({self.cfg['max_length']} / 200)")
        test = self._glue('test')
        rows = self.test_rows(bc['start'], bc['stop'])
        first = self.test_rows(0, 1000)
        dev = self.dev_rows()
        fh, dh = {r['text_hash'] for r in first}, {r['text_hash'] for r in dev}
        rec = dict(config=bc, n_test=len(test), candidates=min(bc['stop'], len(test)) - bc['start'], n_rows=len(rows),
                   skipped_long=min(bc['stop'], len(test)) - bc['start'] - len(rows),
                   text_overlap_with_first_1000=sum(r['text_hash'] in fh for r in rows),
                   text_overlap_with_dev=sum(r['text_hash'] in dh for r in rows),
                   same_filter_as_first_1000='len(tokenizer(sentence)["input_ids"]) <= max_length, as run_token_test1000.test_rows',
                   rows_sha256=canonical_hash([r['text_hash'] for r in rows]), started=(self.out / 'blind' / 'started.json').exists(),
                   command=bc['command'])
        write_json(self.out / 'blind_check.json', rec)
        say(f"BLIND CHECK: {rec['n_rows']} rows ({rec['skipped_long']} longer than max_length), overlaps: first-1000 "
            f"{rec['text_overlap_with_first_1000']}, dev {rec['text_overlap_with_dev']}; NOT RUN")

    def stage_blind(self):
        if not self.args.confirm_single_blind_run:
            raise SystemExit('the blind set is used once, for the single final confirmatory run: pass --confirm-single-blind-run')
        bc = self.blind_config()
        self._guarded('blind', self.test_rows(bc['start'], bc['stop']), dict(label='blind (GLUE test rows 1000-1820)'))

    # ------------------------------------------------------------------ stage: report
    def stage_report(self):
        from idea4_report import build_report
        build_report(self)


# ====================================================================================
# small report helpers shared with the sanity stage
# ====================================================================================
def completeness_summary(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in sorted(groups.items()):
        rec = dict(zip(keys, g), n=len(rs))
        for kind in ('preact', 'topk'):
            dR = np.array([r[f'delta_{kind}'] for r in rs]); S = np.array([r['sum_scores'] for r in rs])
            ok = np.abs(dR) > 1e-8
            rec[f'median_ratio_{kind}'] = float(np.median(np.abs(S[ok] / dR[ok]))) if ok.any() else None
            rec[f'mean_abs_gap_{kind}'] = float(np.mean(np.abs(S - dR)))
            rec[f'median_rel_gap_{kind}'] = float(np.median(np.abs(S[ok] - dR[ok]) / np.abs(dR[ok]))) if ok.any() else None
        ia = [r.get('concept_inactive_rate') for r in rs if r.get('concept_inactive_rate') is not None]
        rec['concept_inactive_rate'] = float(np.mean(ia)) if ia else None
        out.append(rec)
    return out


def sanity_markdown(res):
    f = lambda v, n=3: '—' if v is None else (f'{v:.{n}g}' if isinstance(v, float) else str(v))
    L = ['# Idea 4: sanity checks (Step 2)', '', f"Rows (dev, with an active concept): {len(res['rows'])}", '',
         '## 1. m = 1 reproduces M6 (gamma 0) and M5 (gamma 1)', '',
         f"max |diff| over {len(res['check1_reproduce']['rows'])} (row, root, method) cases: {res['check1_reproduce']['max_abs_diff']:.3e}; "
         f"worst relative {res['check1_reproduce']['worst_relative']:.3e}; passed: **{res['check1_reproduce']['passed']}**  ",
         res['check1_reproduce']['note'], '', '## 2. Gates recomputed (alpha = 0.25 vs alpha = 1)', '',
         '| row | layer | attn max abs(ΔP) | TopK Jaccard | #active α / 1 | error norm α / 1 | GELU gate max abs diff |', '|---|---:|---:|---:|---|---|---:|']
    for g in res['check2_gates']['rows']:
        for p in g['layers']:
            L.append(f"| {g['sample_id']} | {p['layer']} | {p['attn_max_abs_diff']:.3g} | {p['topk_jaccard']:.3f} | {p['active_a']} / {p['active_1']} | "
                     f"{p['error_norm_a']:.3g} / {p['error_norm_1']:.3g} | {p['gelu_gate_max_abs_diff']:.3g} |")
    L += ['', f"alpha = 1 gates equal FrozenBert's (max attention diff): " + ', '.join(f"{g['alpha1_vs_frozenbert_attn_max_abs_diff']:.1e}" for g in res['check2_gates']['rows']),
          f"passed: **{res['check2_gates']['passed']}**", '', '## 3. Autograd vs finite difference of the same frozen graph', '',
          '| dtype | root | gamma | eps | autograd | finite diff | rel. error |', '|---|---|---:|---:|---:|---:|---:|']
    for c in res['check3_gradient']['cases']:
        L.append(f"| {c['dtype']} | {c['root']} | {c['gamma']} | {c['eps']} | {c['autograd']:.6g} | {c['finite_difference']:.6g} | {c['relative_error']:.2e} |")
    L += ['', f"worst relative error (float64, best eps): {res['check3_gradient']['worst_relative_float64']:.2e}; passed (< 1e-3): **{res['check3_gradient']['passed']}**",
          '', '## 4. Convergence: Spearman (content tokens) m = 16 vs m = 32', '', '| gamma | mean | median | min | n |', '|---:|---:|---:|---:|---:|']
    for g, v in res['check4_convergence'].items():
        L.append(f"| {g} | {v['mean']:.4f} | {v['median']:.4f} | {v['min']:.4f} | {v['n']} |")
    L += ['', '## 5. Completeness gap (diagnostic): sum of token scores vs real root(x) - root(b), zero baseline', '',
          '| gamma | m | median abs(sum / dR) preact | median rel gap preact | mean abs gap preact | median abs(sum / dR) TopK | concept inactive rate along path |',
          '|---:|---:|---:|---:|---:|---:|---:|']
    for r in res['check5_completeness']['summary']:
        L.append(f"| {r['gamma']} | {r['m']} | {f(r['median_ratio_preact'])} | {f(r['median_rel_gap_preact'])} | {f(r['mean_abs_gap_preact'])} | "
                 f"{f(r['median_ratio_topk'])} | {f(r['concept_inactive_rate'])} |")
    sm = res['check6_smoke']
    L += ['', f"## 6. Smoke test: {sm['rows']} dev rows on {sm['device']} ({sm['gpu']}); tokens mean {sm['tokens_mean']:.1f}, max {sm['tokens_max']}", '',
          f"Wall time incl. official evaluator: {sm['wall_seconds_per_row']:.2f} s / row", '',
          '| condition | s / example (mean) | median | peak GPU MB |', '|---|---:|---:|---:|']
    for t in sm['table']:
        L.append(f"| {t['condition']} | {t['seconds_mean']:.3f} | {t['seconds_median']:.3f} | {f(t['peak_gpu_mb_max'], 5)} |")
    L += ['', f"**Overall: {'PASSED' if res['passed'] else 'FAILED'}** (checks 1-3 are pass/fail; 4-6 are diagnostics).  "
          'STOP: review these numbers before the full run.', '']
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--run-id', default='idea4_ifp_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--alpha-chunk', type=int, default=32, help='interpolation points per batch (lower it for long inputs / small GPUs)')
    p.add_argument('--approved-after-smoke', action='store_true', help='dev stage: the sanity / smoke numbers were reviewed')
    p.add_argument('--confirm-single-blind-run', action='store_true', help='blind stage: the one and only blind run')
    p.add_argument('--require-dev-gate', action='store_true', help='heldout stage: run only if dev_gate.json says GO')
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
    began = time.time()
    status[args.stage] = {'state': 'running', 'started_unix': began, 'code_sha256': {c: wf.file_hash(ROOT / c) for c in CODE}}
    write_json(status_path, status)
    say(f'===== stage {args.stage} (run {args.run_id}) =====')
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
