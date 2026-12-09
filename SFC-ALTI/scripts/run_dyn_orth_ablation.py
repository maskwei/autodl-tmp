#!/usr/bin/env python3
"""Supplementary Experiment B: Dynamic Non-SAE Rank-64 Orthogonal Projection Ablation on SST-2 dev-128.

Reuses cached per-row results (read-only) from pa_ablation_v1 for:
  - SAE-Vanilla   (M6)
  - SAE-SpecNorm  (M6_specnorm)
  - PCA64-Orth    (M6_pca64)
  - OP-SAE (OV)   (M6_orth)

Adds 2 per-token dynamic non-SAE rank-64 orthogonal projections (concept root, frozen attention):
  - Top64-Neuron  : per-token top-64 largest |h_{l,p}| coordinate mask (diagonal orthogonal projection)
  - RandOrth64    : per-token deterministic Gaussian + batched QR orthonormal basis Q Q^T

Outputs merged 6-method table (Comp ↑, Suff ↓, Spearman ρ ↑, NAE ↓, ||grad_x0||_2) and paired
Bootstrap + Holm-corrected p-values for OP-SAE (OV) vs Top64-Neuron and OP-SAE (OV) vs RandOrth64.

Stages (resumable; per-row caches):
  sanity    first --sanity-rows (10) dev rows -> sanity/passed.json + sanity_summary.md. STOP and review.
  evaluate  first --rows (128) dev rows -> evaluate/summary.md + summary.json + complete.json.
"""
import argparse
import os
from pathlib import Path
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np                                          # noqa: E402
import run_deletion_split as RS                             # noqa: E402
import run_qk_diagnostic as D                               # noqa: E402
import run_token_test1000 as T                              # noqa: E402
from sfc_alti.io_utils import read_json, write_json         # noqa: E402
from sfc_alti import gate_restoration as GR                 # noqa: E402
from sfc_alti import edge_localization_and_dyn_ablation as EL  # noqa: E402

STAGES = ['sanity', 'evaluate']
NEW_METHODS = ('Top64_Neuron', 'RandOrth64')
CACHED_METHODS = ('M6', 'M6_specnorm', 'M6_pca64', 'M6_orth')
ALL_METHODS = ('M6', 'M6_specnorm', 'M6_pca64', 'Top64_Neuron', 'RandOrth64', 'M6_orth')
DISPLAY_NAME = {
    'M6': 'SAE-Vanilla (`M6`)',
    'M6_specnorm': 'SAE-SpecNorm (`M6_specnorm`)',
    'M6_pca64': 'PCA64-Orth (`M6_pca64`)',
    'Top64_Neuron': 'Top64-Neuron',
    'RandOrth64': 'RandOrth64',
    'M6_orth': '**OP-SAE (OV) (`M6_orth`)**',
}
RANK = 64
NOISE = D.NOISE
TOL = dict(max_fwd_err=1e-3)
HYP = [
    ('H1', 'M6_orth__concept', 'Top64_Neuron__concept', 'OP-SAE (OV) beats dynamic Top64-Neuron'),
    ('H2', 'M6_orth__concept', 'RandOrth64__concept', 'OP-SAE (OV) beats dynamic RandOrth64'),
]
ALPHA = 0.05
HYP_RULE = (
    'Each hypothesis is two one-sided paired bootstrap tests over dev-128 rows: '
    'Comp(a) > Comp(b) and Suff(a) < Suff(b); Holm over the 4 tests. Verdict: "win" if both '
    'adjusted p < 0.05; "Comp only" / "Suff only" if one; "worse" if either metric is significantly '
    'worse (unadjusted one-sided p < 0.05 in the wrong direction); otherwise "no difference".'
)

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


class Runner(RS.Runner):
    def __init__(self, args, load=True):
        super().__init__(args, load)
        self.pa_dir = self.set_dir / 'token_sources' / args.pa_ablation_run
        self.split_dir = self.set_dir / 'token_sources' / args.split_run

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='dyn_orth_ablation',
            **c,
            pa_ablation_run=a.pa_ablation_run,
            split_run=a.split_run,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            rank=a.rank,
            new_methods=NEW_METHODS,
            cached_methods=CACHED_METHODS,
            tolerances=TOL,
            hypotheses=HYP,
            hypothesis_rule=HYP_RULE,
            exactness_tolerance=a.exactness_tolerance,
        )

    def split_record(self, row):
        p = self.split_dir / 'split' / 'rows' / rid(row) / 'record.json'
        return read_json(p) if p.exists() else None

    def load_pa_ablation_cache(self, rows):
        """Load cached per-row records and official_metrics from pa_ablation_v1 (read-only)."""
        cached_recs = {}
        cached_evs = {}
        for row in rows:
            sid = row['sample_id']
            base = self.pa_dir / 'evaluate' / 'rows' / rid(row)
            rp = base / 'record.json'
            ep = base / 'official_metrics.json'
            if rp.exists() and ep.exists():
                cached_recs[sid] = read_json(rp)
                cached_evs[sid] = read_json(ep)
        return cached_recs, cached_evs

    def dyn_row(self, row):
        fb, _, _ = self.graphs(row)
        sp = self.split_record(row)
        t0 = time.time()
        base_seed = 20261201 + (zlib.crc32(row['sample_id'].encode('utf-8')) % 100000)
        sc, diag, checks = EL.dyn_ablation_row_scores(fb, rank=self.args.rank, base_seed=base_seed)
        offline = {}
        if sp is not None and 'concept' in sp.get('roots', {}):
            offline['concept'] = dict(root_value=sp['root_values']['concept'], effects=sp['roots']['concept']['effects'])
        return dict(
            sample_id=row['sample_id'],
            identity=self.id_hash,
            T=fb.T,
            scores={k: v.tolist() for k, v in sc.items()},
            grad_l2=diag['grad_l2'],
            offline=offline,
            checks=checks,
            seconds=dict(scores=time.time() - t0),
        )

    def evaluate_row(self, set_name, row, rec):
        return self.evaluate(set_name, row, rec['scores'])

    def stage_sanity(self):
        rows = self.rows(self.args.sanity_rows)
        self.loop('sanity', rows, self.dyn_row, lambda row, rec: self.evaluate_row('sanity', row, rec), 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        c_recs, c_evs = self.load_pa_ablation_cache(rows)
        res = sanity_checks(recs, evs, c_recs, c_evs)
        res.update(
            identity=self.id_hash,
            rows=[r['sample_id'] for r in rows],
            written_unix=time.time(),
            seconds_per_row=float(np.mean([r['seconds']['scores'] for r in recs])),
            evaluation_seconds_per_row=float(np.mean([e['evaluation_seconds'] for e in evs])),
        )
        d = self.out / 'sanity'
        write_json(d / 'summary.json', res)
        (d / 'sanity_summary.md').write_text(sanity_markdown(res), encoding='utf-8')
        if res['passed']:
            write_json(d / 'passed.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'}: review sanity/sanity_summary.md before evaluate")
        if not res['passed']:
            raise SystemExit('Sanity checks failed; see sanity/sanity_summary.md')

    def stage_evaluate(self):
        self.require('sanity')
        rows = self.rows(self.args.rows)
        self.loop('evaluate', rows, self.dyn_row, lambda row, rec: self.evaluate_row('evaluate', row, rec), 'EVALUATE')
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        c_recs, c_evs = self.load_pa_ablation_cache(rows)
        S = summarize(recs, evs, c_recs, c_evs)
        S.update(identity=self.id_hash, rows=len(evs), written_unix=time.time())
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(evaluate_markdown(S), encoding='utf-8')
        write_json(
            d / 'complete.json',
            dict(
                identity=self.id_hash,
                written_unix=time.time(),
                verdicts={h['id']: h['verdict'] for h in S['hypotheses']},
                next=S['next'],
            ),
        )
        say(f"EVALUATE complete: {[(h['id'], h['verdict']) for h in S['hypotheses']]}")


def sanity_checks(recs, evs, c_recs, c_evs):
    mx_fwd = max((r['checks']['max_fwd_err'] for r in recs), default=None)
    finite = all(r['checks']['finite'] for r in recs)
    evaluated = all(set(e['evaluation']['metrics']) == set(r['scores']) for r, e in zip(recs, evs))
    n_cached = sum(1 for r in recs if r['sample_id'] in c_recs and r['sample_id'] in c_evs)
    table = [
        dict(check='forward value vs real BERT (max abs)', observed=mx_fwd, limit=TOL['max_fwd_err'],
             passed=mx_fwd is not None and mx_fwd <= TOL['max_fwd_err']),
        dict(check='finite', observed=finite, limit=True, passed=finite),
        dict(check='official evaluator on every row and new method', observed=evaluated, limit=True, passed=evaluated),
        dict(check=f'pa_ablation_v1 per-row cache found ({n_cached} / {len(recs)})',
             observed=(n_cached == len(recs)), limit=True, passed=(n_cached == len(recs))),
    ]
    return dict(table=table, passed=all(t['passed'] for t in table))


def sanity_markdown(res):
    L = [
        '# Experiment B — Dynamic Non-SAE Orthogonal Projection Ablation: sanity checks',
        '',
        f"Rows: {len(res['rows'])} development rows.",
        '',
        '| check | observed | limit | passed |',
        '|---|---|---|---|',
    ]
    for t in res['table']:
        v = t['observed']
        L.append(f"| {t['check']} | {v if isinstance(v, bool) else sci(v)} | {t['limit']} | {'yes' if t['passed'] else 'NO'} |")
    L += [
        '',
        f"**Sanity passed: {res['passed']}**",
        '',
        f"Time per row: scores {res['seconds_per_row']:.2f} s, official evaluation {res['evaluation_seconds_per_row']:.2f} s.",
        '',
        'STOP: review before running --stage evaluate.',
    ]
    return '\n'.join(L) + '\n'


def hypotheses(cs):
    tests = []
    for hid, a, b, desc in HYP:
        if a not in cs or b not in cs or cs[a]['ids'] != cs[b]['ids']:
            raise ValueError(f'{hid}: {a} and {b} not aligned')
        dc = D.boot(list(np.asarray(cs[a]['comp']) - np.asarray(cs[b]['comp'])))
        ds = D.boot(list(np.asarray(cs[a]['suff']) - np.asarray(cs[b]['suff'])))
        tests.append(dict(
            id=hid, a=a, b=b, desc=desc, n=len(cs[a]['ids']),
            d_comp=dc, d_suff=ds, p_comp=dc['p_greater'], p_suff=ds['p_less'],
        ))
    adj = T.holm([p for t in tests for p in (t['p_comp'], t['p_suff'])])
    for i, t in enumerate(tests):
        t['p_comp_holm'], t['p_suff_holm'] = adj[2 * i], adj[2 * i + 1]
        c_sig, s_sig = t['p_comp_holm'] < ALPHA, t['p_suff_holm'] < ALPHA
        c_bad, s_bad = t['d_comp']['p_less'] < ALPHA, t['d_suff']['p_greater'] < ALPHA
        if c_bad or s_bad:
            t['verdict'] = 'worse' + (' (Comp)' if c_bad else '') + (' (Suff)' if s_bad else '')
        elif c_sig and s_sig:
            t['verdict'] = 'win'
        elif c_sig:
            t['verdict'] = 'Comp only'
        elif s_sig:
            t['verdict'] = 'Suff only'
        else:
            t['verdict'] = 'no difference'
    return tests


def summarize(recs, evs, c_recs, c_evs):
    cs = {}
    grad_acc = {m: [] for m in ALL_METHODS}
    off_acc = {}

    for r, e in zip(recs, evs):
        sid = r['sample_id']
        merged_ev = dict(e['evaluation']['metrics'])
        merged_scores = dict(r['scores'])
        merged_grad = dict(r['grad_l2'])
        if sid in c_evs:
            for k, v in c_evs[sid]['evaluation']['metrics'].items():
                if k not in merged_ev:
                    merged_ev[k] = v
        if sid in c_recs:
            for k, v in c_recs[sid]['scores'].items():
                if k not in merged_scores:
                    merged_scores[k] = v
            for k, v in c_recs[sid].get('grad_l2', {}).items():
                if k not in merged_grad:
                    merged_grad[k] = v

        for m in ALL_METHODS:
            k = f'{m}__concept'
            if k in merged_ev:
                d = cs.setdefault(k, dict(ids=[], comp=[], suff=[]))
                d['ids'].append(sid)
                d['comp'].append(float(merged_ev[k]['comp']))
                d['suff'].append(float(merged_ev[k]['suff']))
            if m in merged_grad:
                grad_acc[m].append(float(merged_grad[m]))

        off = r.get('offline', {}).get('concept') or (c_recs[sid].get('offline', {}).get('concept') if sid in c_recs else None)
        if off is not None:
            floor = NOISE * max(1.0, abs(off['root_value']))
            eff = {tk: np.asarray(tv, float) for tk, tv in off['effects'].items()}
            for m in ALL_METHODS:
                k = f'{m}__concept'
                if k not in merged_scores:
                    continue
                arr = np.asarray(merged_scores[k], float)
                for tgt in ('del', 'mask'):
                    if tgt in eff:
                        off_acc.setdefault((m, tgt), []).append(GR.agreement(arr, eff[tgt], floor))

    tests = hypotheses(cs)
    table = {}
    for m in ALL_METHODS:
        k = f'{m}__concept'
        if k not in cs:
            continue
        table[m] = dict(n=len(cs[k]['ids']), comp=D.boot(cs[k]['comp']), suff=D.boot(cs[k]['suff']))

    grad_l2 = {m: D.boot(v) for m, v in grad_acc.items() if len(v) >= 2}
    offline = {}
    for m in ALL_METHODS:
        offline[m] = {}
        for tgt in ('del', 'mask'):
            if (m, tgt) in off_acc:
                offline[m][tgt] = dict(
                    rho=D.boot([x['spearman'] for x in off_acc[(m, tgt)]]),
                    nae=D.boot([x['nae'] for x in off_acc[(m, tgt)]]),
                )

    nxt = [f"Dynamic non-SAE ablation verdicts: {[(h['id'], h['verdict']) for h in tests]}"]
    return dict(hypotheses=tests, table=table, grad_l2=grad_l2, offline=offline, next=nxt)


def evaluate_markdown(S):
    L = [
        '# Experiment B: Complete 6-Method Subspace Projection Ablation (SST-2 dev-128, concept root)',
        '',
        f"Rows: {S['rows']}. Merges cached `pa_ablation_v1` (4 methods) with dynamic non-SAE rank-64 controls (`Top64-Neuron`, `RandOrth64`).",
        '',
        '## 1. Pre-registered Hypotheses (Holm over 4 one-sided tests)',
        '',
        HYP_RULE,
        '',
        '| id | a vs b | ΔComp | p (Holm) | ΔSuff | p (Holm) | verdict |',
        '|---|---|---|---:|---|---:|---|',
    ]
    for h in S['hypotheses']:
        L.append(
            f"| {h['id']} | {h['a']} vs {h['b']} | {ci(h['d_comp'], 4)} | {h['p_comp_holm']:.4f} | "
            f"{ci(h['d_suff'], 4)} | {h['p_suff_holm']:.4f} | **{h['verdict']}** |"
        )
    L += [
        '',
        '## 2. Merged 6-Method Ablation Table',
        '',
        '| method | Comp ↑ | Suff ↓ | ρ vs E_del ↑ | NAE vs E_del ↓ | ρ vs E_mask ↑ | NAE vs E_mask ↓ | ||grad_x0||_2 |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for m in ALL_METHODS:
        if m not in S['table']:
            continue
        r = S['table'][m]
        off = S['offline'].get(m, {})
        od = off.get('del')
        om = off.get('mask')
        L.append(
            f"| {DISPLAY_NAME[m]} | {ci(r['comp'], 4)} | {ci(r['suff'], 4)} | "
            f"{ci(od['rho'], 3) if od else '—'} | {ci(od['nae'], 3) if od else '—'} | "
            f"{ci(om['rho'], 3) if om else '—'} | {ci(om['nae'], 3) if om else '—'} | "
            f"{ci(S['grad_l2'].get(m), 3)} |"
        )
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='qk_diag_v1')
    p.add_argument('--pa-ablation-run', default='pa_ablation_v1')
    p.add_argument('--split-run', default='deletion_split_v1')
    p.add_argument('--run-id', default='dyn_orth_ablation_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--rank', type=int, default=RANK)
    p.add_argument('--exactness-tolerance', type=float, default=1e-4)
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
