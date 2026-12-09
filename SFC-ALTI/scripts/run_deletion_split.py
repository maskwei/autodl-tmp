#!/usr/bin/env python3
"""Deletion split (Step 1 of the bilinear-QK plan): how much of a token's DELETION effect is the removed value (OV),
attention renormalisation, changed attention scores (QK proper) and the position shift?  And can a linear readout of
the TRUE pattern change predict the QK parts (oracle bound for Steps 2-3)?
GLUE SST-2 VALIDATION development rows only (the same first rows as Notebook 27); no test row, no IMDB.
New run; nothing existing is modified (Notebook 27 results are read only).

Code: sfc_alti/deletion_split.py (interventions, split, pattern-space readouts).

Stages (resumable; per-row caches)
  sanity  first --sanity-rows (10) dev rows: pinned clean patterns = real model; layer-0 masked pattern = renormalised
          pattern; layer-0 score part = 0; masked position unread; physical deletion = Notebook 27's saved deletion
          effects; float64 finite differences of the pattern-space gradient (first --fd-rows rows); finite
          -> sanity/passed.json + sanity_summary.md.  STOP and review.
  split   first --rows (128) dev rows -> split/summary.json, split/summary.md (shares, per-layer score parts, proxy
          check, oracle agreement, current methods vs each target, pre-specified decisions) + split/complete.json

Inputs (read only): token_sources/<dev-source-rows>/rows.json; token_sources/<diag-run>/diagnostics/rows/<id>/record.json
(M5 / M6 / +QK / Real-OV / IFP scores and deletion effects of Notebook 27).
Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (default deletion_split_v1)
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import run_qk_diagnostic as D                 # noqa: E402  (runner wiring, bootstrap, rows, f64 graphs: reused unchanged)
import run_token_test1000 as T               # noqa: E402
import sfc_concept_ig_workflow as wf          # noqa: E402
import numpy as np                            # noqa: E402
import torch                                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash                  # noqa: E402
from sfc_alti.model_loader import load_model                                         # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path            # noqa: E402
from sfc_alti import gate_restoration as GR                                          # noqa: E402
from sfc_alti import deletion_split as DS                                            # noqa: E402

STAGES = ['sanity', 'split']
CODE = ['scripts/run_deletion_split.py', 'sfc_alti/deletion_split.py', 'sfc_alti/gate_restoration.py',
        'sfc_alti/integrated_feature_path.py', 'sfc_alti/attribution_graph.py', 'scripts/run_qk_diagnostic.py']
ROOTS = ('concept', 'margin')
TOL = dict(pin=1e-3, layer0_pattern=1e-5, layer0_score=1e-4, unread=1e-6, deletion=1e-4, fd=1e-4)
NOISE = D.NOISE
# methods of Notebook 27 compared with each target (read from its diagnostics records)
EXP2_METHODS = ('M6', 'M5', 'M6_QK', 'M5_QK', 'RealOV', 'RealOVQK')
EXP1_METHODS = ('IFP', 'IFull', 'RealIG')
TARGETS = ('del', 'mask', 'ren', 'cut')
ORACLES = (('cut_lin', 'ov'), ('ren_lin', 'renorm'), ('score_lin_clean', 'score'), ('score_lin_ren', 'score'))
# ---- pre-specified decision rules (fixed before the split stage runs) ----
PROXY_MIN = .8
ORACLE_MIN = .5
RULES = {
    'proxy': f'Masked deletion is an adequate same-length stand-in for physical deletion if the mean per-row Spearman '
             f'(E_mask, E_del) >= {PROXY_MIN} for both roots; otherwise Step 3 must target physical deletion and the '
             f'position part is reported as material.',
    'route': 'Per row d = share(renorm) - share(score) of the summed |parts|.  Bootstrap 95% CI of mean d above 0 for both '
             'roots -> "renorm" (renormalisation dominates the QK effect); below 0 for both -> "score"; otherwise "both".',
    'oracle_score': f'The bilinear score route (Steps 2-3) can help token scores only if the linear readout of the TRUE '
                    f'pattern change at the clean point predicts the score part: mean per-row Spearman '
                    f'(score_lin_clean, score) >= {ORACLE_MIN} for both roots.  Otherwise Step 2 is descriptive only.',
    'oracle_renorm': f'A closed-form renormalisation correction is worth testing in Step 3 if the mean per-row Spearman '
                     f'(ren_lin, renorm) >= {ORACLE_MIN} for both roots and the route is "renorm" or "both".',
}


def say(x):
    print(time.strftime('%H:%M:%S ') + str(x), flush=True)


rid = D.rid
boot = D.boot
ci = D.ci
fmt = D.fmt
sci = D.sci


def tolist(d):
    return {k: v.tolist() for k, v in d.items()}


class Runner(D.Runner):
    """Wiring of run_qk_diagnostic.Runner (rows(), f64(), graphs64(), require(), loop() reused); own identity and outputs."""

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
        self.diag = self.set_dir / 'token_sources' / args.diag_run
        self.out.mkdir(parents=True, exist_ok=True)
        self.engine, self._f64 = None, None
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
        identity = json.loads(json.dumps(self.identity_dict()))
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs: use a new --run-id')
        write_json(path, identity)
        self.id_hash = canonical_hash(identity)

    def common_identity(self):
        """Model / SAE / weight fingerprints shared by every run built on this wiring."""
        return dict(stage_a_run=self.args.stage_a_run, pipeline_run=self.args.pipeline_run,
                    dev_source_rows=self.args.dev_source_rows, model=self.metadata['model_fingerprint'],
                    sae_hashes={str(l): c['checkpoint_sha256'] for l, c in self.completions.items()},
                    weights_sha256=wf.file_hash(self.pipe / 'concept_ig' / 'frozen_causal_weights.json'))

    def identity_dict(self):
        """Run identity (subclasses override).  Key order and content unchanged from the first deletion_split_v1 run."""
        args, c = self.args, self.common_identity()
        return dict(kind='deletion_split', stage_a_run=c['stage_a_run'], pipeline_run=c['pipeline_run'],
                    dev_source_rows=c['dev_source_rows'], diag_run=args.diag_run, rows=args.rows,
                    sanity_rows=args.sanity_rows, fd_rows=args.fd_rows,
                    model=c['model'], sae_hashes=c['sae_hashes'], weights_sha256=c['weights_sha256'],
                    tolerances=TOL, noise=NOISE, rules=RULES, proxy_min=PROXY_MIN, oracle_min=ORACLE_MIN,
                    exp2_methods=EXP2_METHODS, exp1_methods=EXP1_METHODS, exactness_tolerance=args.exactness_tolerance)

    # ------------------------------------------------------------------ Notebook 27 record of a row (read only)
    def diag_record(self, row):
        if not self.args.diag_run or str(self.args.diag_run).lower() in ('none', 'null', ''):
            return None
        p = self.diag / 'diagnostics' / 'rows' / rid(row) / 'record.json'
        if not p.exists():
            if getattr(self.args, 'dataset', 'sst2') != 'sst2':
                return None
            raise SystemExit(f'{p} missing: the split compares with Notebook 27 diagnostics records (run its stage 2 first)')
        rec = read_json(p)
        if rec['sample_id'] != row['sample_id']:
            raise ValueError(f'{p}: sample id {rec["sample_id"]} != {row["sample_id"]}')
        return rec

    # ------------------------------------------------------------------ one row
    def split_row(self, row, deep=False, fd=False):
        fb, _, batch = self.graphs(row)
        old = self.diag_record(row)
        t0 = time.time()
        res = DS.deletion_split(fb, chunk=self.args.chunk)
        sec = time.time() - t0
        rec = dict(sample_id=row['sample_id'], identity=self.id_hash, T=fb.T, target_class=fb.target,
                   tokens=self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist()),
                   active_concepts=len(fb.concepts or []), root_values=res['root_values'], checks=dict(res['checks']),
                   roots={}, seconds=dict(split=sec))
        for r in res['effects']:
            R = abs(res['root_values'][r])
            methods = {}
            if old is not None:
                saved = old.get('deletion', {}).get(r)
                if saved is not None:
                    rec['checks'][f'deletion_vs_saved_{r}'] = float(np.abs(np.asarray(saved) - res['effects'][r]['del'].numpy()).max()) / max(1., R)
                if r in old.get('roots', {}):
                    s2, s1 = old['roots'][r]['exp2']['scores'], old['roots'][r]['exp1']['zero']['scores']
                    methods.update({k: s2[k] for k in EXP2_METHODS if k in s2})
                    methods.update({k: s1[k] for k in EXP1_METHODS if k in s1})
            rec['roots'][r] = dict(effects=tolist(res['effects'][r]), layer=res['layer'][r].tolist(),
                                   interaction=res['interaction'][r].tolist(), preds=tolist(res['preds'][r]), methods=methods)
        if deep:
            content = list(range(1, fb.T - 1))
            rec['checks']['unread'] = max(DS.unread_check(fb, t, seed=t) for t in content[:3])
        if fd:
            fb64, _ = self.graphs64(row)
            t = 1 + (fb64.T - 2) // 2
            rec['checks']['fd'] = DS.readout_fd_check(fb64, t)
        return rec

    # ------------------------------------------------------------------ stages
    def stage_sanity(self):
        a = self.args
        rows = self.rows(a.sanity_rows)
        fd_ids = {r['sample_id'] for r in rows[:a.fd_rows]}          # by position in the row list (stable on resume)
        self.loop('sanity', rows, lambda row: self.split_row(row, deep=True, fd=row['sample_id'] in fd_ids),
                  lambda r, rec: None, 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        res = sanity_checks(recs)
        res.update(identity=self.id_hash, rows=[r['sample_id'] for r in rows], written_unix=time.time(),
                   seconds_per_row=float(np.mean([r['seconds']['split'] for r in recs])))
        d = self.out / 'sanity'
        write_json(d / 'summary.json', res)
        (d / 'sanity_summary.md').write_text(sanity_markdown(res, a), encoding='utf-8')
        if res['passed']:
            write_json(d / 'passed.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'}: review sanity/sanity_summary.md before the split stage")
        if not res['passed']:
            raise SystemExit('Sanity checks failed; see sanity/sanity_summary.md')

    def stage_split(self):
        self.require('sanity')
        a = self.args
        rows = self.rows(a.rows)
        self.loop('split', rows, self.split_row, lambda r, rec: None, 'SPLIT')
        recs = [read_json(self.out / 'split' / 'rows' / rid(r) / 'record.json') for r in rows]
        S = summarize(recs)
        S['decisions'] = decide(S)
        S.update(identity=self.id_hash, rows=len(recs), written_unix=time.time())
        d = self.out / 'split'
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(split_markdown(S), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time(), decisions=S['decisions']))
        say(f"SPLIT complete: {S['decisions']}")


# ====================================================================================
# sanity checks (pure functions of the cached records)
# ====================================================================================
def sanity_checks(recs):
    mx = lambda key: max((r['checks'][key] for r in recs if r['checks'].get(key) is not None), default=None)
    pin = max(r['checks']['pin_vs_live'] / max(1., max(abs(v) for v in r['root_values'].values())) for r in recs)
    dele = [r['checks'][k] for r in recs for k in r['checks'] if k.startswith('deletion_vs_saved_')]
    fd = [v['rel_error'] for r in recs if 'fd' in r['checks'] for v in r['checks']['fd'].values()]
    rows = [('pinned clean patterns vs real model (max rel)', pin, TOL['pin']),
            ('layer-0 masked pattern vs renormalised pattern (max abs)', mx('layer0_pattern'), TOL['layer0_pattern']),
            ('layer-0 score part (max rel to max(1,|R|))', mx('layer0_score'), TOL['layer0_score']),
            ('masked position unread: noise in x0[t] (max abs)', mx('unread'), TOL['unread']),
            ('float64 FD of the pattern-space gradient (max rel)', max(fd) if fd else None, TOL['fd'])]
    if dele:
        rows.insert(4, ('physical deletion vs Notebook 27 saved (max rel)', max(dele), TOL['deletion']))
    table = [dict(check=c, observed=v, limit=lim, passed=v is not None and v <= lim) for c, v, lim in rows]
    finite = all(r['checks']['finite'] for r in recs)
    table.append(dict(check='finite', observed=finite, limit=True, passed=finite))
    return dict(table=table, passed=all(t['passed'] for t in table))


def sanity_markdown(res, a):
    L = ['# Deletion split: sanity checks', '',
         f"Rows: {len(res['rows'])} development rows (unread check on 3 tokens per row, float64 FD on the first {a.fd_rows}).", '',
         '| check | observed | limit | passed |', '|---|---|---|---|']
    for t in res['table']:
        v = t['observed']
        L.append(f"| {t['check']} | {v if isinstance(v, bool) else sci(v)} | {t['limit']} | {'yes' if t['passed'] else 'NO'} |")
    L += ['', f"**Sanity passed: {res['passed']}**", '', f"Time per row: {res['seconds_per_row']:.1f} s.", '',
          'STOP: review before running --stage split.']
    return '\n'.join(L) + '\n'


# ====================================================================================
# summary (pure functions of the cached records; tested on synthetic records)
# ====================================================================================
def _arr(x):
    return np.asarray(x, float)


def _spear(p, e, floor):
    return GR.agreement(p, e, floor)['spearman']


def summarize(recs):
    out = {}
    for root in ROOTS:
        rr = [r for r in recs if root in r['roots']]
        if not rr:
            continue
        S = dict(n=len(rr), shares={}, proxy={}, oracle={}, methods={}, layer_share=None, interaction_share=None)
        shares = {k: [] for k in DS.PARTS + ('qk',)}
        route, lay, inter = [], [], []
        prox = {k: [] for k in ('mask', 'ren', 'cut')}
        orc = {f'{p}|{t}': dict(spearman=[], nae=[]) for p, t in ORACLES}
        orc['cut_lin+ren_lin|ren'] = dict(spearman=[], nae=[])
        meth = {}
        for r in rr:
            R = r['roots'][root]
            floor = NOISE * max(1., abs(r['root_values'][root]))
            e = {k: _arr(v) for k, v in R['effects'].items()}
            parts = DS.split_parts(e)
            mass = {k: np.abs(v[1:-1]).sum() for k, v in parts.items()}
            tot = sum(mass.values())
            if tot > floor:
                for k in DS.PARTS:
                    shares[k].append(mass[k] / tot)
                shares['qk'].append((mass['renorm'] + mass['score']) / tot)
                route.append((mass['renorm'] - mass['score']) / tot)
            ly = np.abs(_arr(R['layer'])[:, 1:-1]).sum(1)
            it = np.abs(_arr(R['interaction'])[1:-1]).sum()
            den = ly.sum() + it
            if den > floor:
                lay.append(ly / den)
                inter.append(it / den)
            for k in prox:
                prox[k].append(_spear(e[k], e['del'], floor))
            pr = {k: _arr(v) for k, v in R['preds'].items()}
            pr['cut_lin+ren_lin'] = pr['cut_lin'] + pr['ren_lin']
            tg = dict(parts, ren=e['ren'])
            for key in orc:
                p, t = key.split('|')
                ag = GR.agreement(pr[p], tg[t], floor)
                orc[key]['spearman'].append(ag['spearman'])
                orc[key]['nae'].append(ag['nae'])
            sc = dict(R['methods'], cut_lin=pr['cut_lin'], **{'cut_lin+ren_lin': pr['cut_lin+ren_lin']})
            for m, v in sc.items():
                for t in TARGETS:
                    meth.setdefault(m, {}).setdefault(t, []).append(_spear(v, e[t], floor))
        S['shares'] = {k: boot(v) for k, v in shares.items()}
        S['route_diff'] = boot(route)
        S['proxy'] = {f'{k}_vs_del': boot(v) for k, v in prox.items()}
        S['oracle'] = {k: {m: boot(v) for m, v in d.items()} for k, d in orc.items()}
        S['methods'] = {m: {t: boot(v) for t, v in d.items()} for m, d in meth.items()}
        if lay:
            lay = np.stack(lay)
            S['layer_share'] = [boot(lay[:, l].tolist()) for l in range(lay.shape[1])]
            S['interaction_share'] = boot(inter)
        out[root] = S
    return out


def _mean(b):
    return None if b is None else b['mean']


def decide(S):
    rs = list(S)
    if not rs:
        return dict(proxy=None, route=None, oracle_score=None, oracle_renorm=None, next='no rows')
    proxy = all((_mean(S[r]['proxy']['mask_vs_del']) or -1) >= PROXY_MIN for r in rs)
    rd = [S[r]['route_diff'] for r in rs]
    if all(b is not None and b['lo'] > 0 for b in rd):
        route = 'renorm'
    elif all(b is not None and b['hi'] < 0 for b in rd):
        route = 'score'
    else:
        route = 'both'
    o_sc = all((_mean(S[r]['oracle']['score_lin_clean|score']['spearman']) or -1) >= ORACLE_MIN for r in rs)
    o_rn = all((_mean(S[r]['oracle']['ren_lin|renorm']['spearman']) or -1) >= ORACLE_MIN for r in rs) and route in ('renorm', 'both')
    nxt = []
    if o_rn:
        nxt.append('Step 3a: test the closed-form renormalisation correction (cut_lin + ren_lin) first')
    if o_sc and route in ('score', 'both'):
        nxt.append('Steps 2-3: build the bilinear score predictor')
    elif not o_sc:
        nxt.append('Step 2 descriptive only: a linear readout of even the true pattern change does not predict the score part')
    if not proxy:
        nxt.append('Step 3 must target physical deletion (position part material)')
    return dict(proxy=proxy, route=route, oracle_score=o_sc, oracle_renorm=o_rn, next=nxt)


def split_markdown(S):
    dec = S['decisions']
    L = ['# Deletion split (development rows)', '',
         'E_del = ov + renorm + score + position (telescoping, exact).  Shares = per-row Σ|part| / Σ over parts, mean [95% CI].', '']
    for root in ROOTS:
        if root not in S:
            continue
        R = S[root]
        L += [f'## {root} root ({R["n"]} rows)', '', '| part | share |', '|---|---|']
        L += [f'| {k} | {ci(R["shares"][k])} |' for k in DS.PARTS + ('qk',)]
        L += ['', f'share(renorm) − share(score): {ci(R["route_diff"])}', '',
              '| proxy: Spearman with E_del | mean [95% CI] |', '|---|---|']
        L += [f'| E_{k.split("_")[0]} | {ci(v)} |' for k, v in R['proxy'].items()]
        if R['layer_share']:
            L += ['', '| score part by layer | ' + ' | '.join(f'L{l}' for l in range(len(R['layer_share']))) + ' | interaction |',
                  '|---|' + '---|' * (len(R['layer_share']) + 1),
                  '| share | ' + ' | '.join(fmt(_mean(b), 3) for b in R['layer_share']) + f' | {fmt(_mean(R["interaction_share"]), 3)} |']
        L += ['', '| pattern-space readout → target | Spearman | NAE |', '|---|---|---|']
        L += [f'| {k} | {ci(v["spearman"])} | {ci(v["nae"])} |' for k, v in R['oracle'].items()]
        L += ['', '| method: Spearman with | ' + ' | '.join(f'E_{t}' for t in TARGETS) + ' |', '|---|' + '---|' * len(TARGETS)]
        L += [f'| {m} | ' + ' | '.join(fmt(_mean(d.get(t)), 3) for t in TARGETS) + ' |' for m, d in R['methods'].items()]
        L.append('')
    L += ['## Pre-specified decisions', '']
    L += [f'- **{k}**: {RULES[k]}' for k in RULES]
    L += ['', f"Result: proxy adequate {dec['proxy']}; route **{dec['route']}**; score oracle passes {dec['oracle_score']}; "
          f"renorm oracle passes {dec['oracle_renorm']}.", '', 'Next:'] + [f'- {x}' for x in dec['next']]
    return '\n'.join(L) + '\n'


# ====================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1', help='token_sources run with the development rows (rows.json)')
    p.add_argument('--diag-run', default='qk_diag_v1', help='Notebook 27 run (read only; pass none if absent)')
    p.add_argument('--run-id', default='deletion_split_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--fd-rows', type=int, default=2)
    p.add_argument('--chunk', type=int, default=16, help='tokens per batch')
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    from sfc_alti.imdb_compat import activate_dataset
    activate_dataset(args.dataset)
    runner = Runner(args)
    say(f'===== stage {args.stage} =====')
    began = time.time()
    getattr(runner, f'stage_{args.stage}')()
    say(f'stage {args.stage} done in {time.time() - began:.0f} s')


if __name__ == '__main__':
    main()
