#!/usr/bin/env python3
"""Experiment 3: P_A Mechanism Ablation on SST-2 dev-128 (concept root, frozen attention).

Isolates why orthogonal projection P_A works by comparing four rank-64 / feature-path operators:
  1. M6          : native SAE backward Jacobian J_l = D_A W_{e,A} (scale + oblique distortion)
  2. M6_specnorm : spectral-normalized Jacobian J_l / sigma_max(J_l) (controls scale only)
  3. M6_pca64    : fixed global rank-64 PCA orthogonal projection P_{PCA,64} = U_64 U_64^T (same rank k=64)
  4. M6_orth     : per-token dynamic active subspace orthogonal projection P_A

Evaluates official ALTI Comp ↑ / Suff ↓ and offline single-token deletion fidelity (Spearman ρ, NAE
vs E_del / E_mask from deletion_split_v1).

Stages (resumable; per-row caches):
  sanity    first --sanity-rows (10) dev rows -> sanity/passed.json + sanity_summary.md. STOP and review.
  evaluate  first --rows (128) dev rows -> evaluate/summary.md + summary.json + complete.json.
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import run_deletion_split as RS                       # noqa: E402
import run_qk_diagnostic as D                         # noqa: E402
import run_token_test1000 as T                        # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import gate_restoration as GR           # noqa: E402
from sfc_alti import wrapup_experiments as WE         # noqa: E402

STAGES = ['sanity', 'evaluate']
METHODS = ('M6', 'M6_specnorm', 'M6_pca64', 'M6_orth')
LAM = 1e-6
PCA_RANK = 64
NOISE = D.NOISE
TOL = dict(max_fwd_err=1e-3, pca_ortho_err=1e-5)
HYP = [
    ('H1', 'M6_orth__concept', 'M6__concept', 'P_A beats native M6'),
    ('H2', 'M6_orth__concept', 'M6_specnorm__concept', 'P_A beats scale-only spectral normalization'),
    ('H3', 'M6_orth__concept', 'M6_pca64__concept', 'dynamic P_A beats fixed rank-64 PCA projection'),
]
ALPHA = 0.05
HYP_RULE = (
    'Each hypothesis is two one-sided paired bootstrap tests over dev-128 rows: '
    'Comp(a) > Comp(b) and Suff(a) < Suff(b); Holm over the 6 tests. Verdict: "win" if both '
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
        self.split_dir = self.set_dir / 'token_sources' / args.split_run
        self._pca_bases = None
        self._pca_stats = None

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='pa_ablation',
            **c,
            split_run=a.split_run,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            pca_rank=a.pca_rank,
            lam=a.lam,
            methods=METHODS,
            tolerances=TOL,
            hypotheses=HYP,
            hypothesis_rule=HYP_RULE,
            exactness_tolerance=a.exactness_tolerance,
        )

    def ensure_pca_bases(self):
        """Fit (or load cached) layerwise rank-64 PCA bases U_l [d, 64] on dev-128 clean h_l activations."""
        if self._pca_bases is not None:
            return self._pca_bases, self._pca_stats
        basis_path = self.out / f'pca{self.args.pca_rank}_bases.pt'
        stats_path = self.out / f'pca{self.args.pca_rank}_stats.json'
        if basis_path.exists() and stats_path.exists():
            self._pca_bases = torch.load(basis_path, map_location='cpu', weights_only=True)
            self._pca_stats = read_json(stats_path)
            return self._pca_bases, self._pca_stats

        fit_rows = self.rows(self.args.rows)
        say(f'Fitting rank-{self.args.pca_rank} PCA bases on {len(fit_rows)} dev rows...')
        layer_acts = {l: [] for l in range(12)}
        for row in fit_rows:
            fb, _, _ = self.graphs(row)
            for l in range(fb.L):
                layer_acts[l].append(fb.h[l].detach().cpu())
        bases, stats = WE.fit_layer_pca_bases(layer_acts, rank=self.args.pca_rank)
        torch.save(bases, basis_path)
        write_json(stats_path, {str(k): v for k, v in stats.items()})
        self._pca_bases = bases
        self._pca_stats = {str(k): v for k, v in stats.items()}
        say(f'Saved PCA bases to {basis_path}')
        return self._pca_bases, self._pca_stats

    def split_record(self, row):
        p = self.split_dir / 'split' / 'rows' / rid(row) / 'record.json'
        if not p.exists():
            return None
        return read_json(p)

    def ablation_row(self, row):
        bases, _ = self.ensure_pca_bases()
        fb, _, _ = self.graphs(row)
        sp = self.split_record(row)
        t0 = time.time()
        sc, diag, checks = WE.pa_ablation_row_scores(
            fb, bases, lam=self.args.lam, check_tol=self.args.exactness_tolerance
        )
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
        _, pca_stats = self.ensure_pca_bases()
        rows = self.rows(self.args.sanity_rows)
        self.loop('sanity', rows, self.ablation_row, lambda row, rec: self.evaluate_row('sanity', row, rec), 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        res = sanity_checks(recs, evs, pca_stats, self.args.pca_rank)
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
        _, pca_stats = self.ensure_pca_bases()
        rows = self.rows(self.args.rows)
        self.loop('evaluate', rows, self.ablation_row, lambda row, rec: self.evaluate_row('evaluate', row, rec), 'EVALUATE')
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        S = summarize(recs, evs, pca_stats)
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


def sanity_checks(recs, evs, pca_stats, expected_rank=64):
    mx_fwd = max((r['checks']['max_fwd_err'] for r in recs), default=None)
    mx_ortho = max((v['ortho_err'] for v in pca_stats.values()), default=None)
    ranks_ok = all(int(v['rank']) == int(expected_rank) for v in pca_stats.values())
    finite = all(r['checks']['finite'] for r in recs)
    evaluated = all(set(e['evaluation']['metrics']) == set(r['scores']) for r, e in zip(recs, evs))
    table = [
        dict(check='forward value vs real BERT (max abs)', observed=mx_fwd, limit=TOL['max_fwd_err'],
             passed=mx_fwd is not None and mx_fwd <= TOL['max_fwd_err']),
        dict(check=f'PCA basis exact rank == {expected_rank} across all layers', observed=ranks_ok, limit=True, passed=ranks_ok),
        dict(check='PCA orthonormality ||U^T U - I||_F (max)', observed=mx_ortho, limit=TOL['pca_ortho_err'],
             passed=mx_ortho is not None and mx_ortho <= TOL['pca_ortho_err']),
        dict(check='finite', observed=finite, limit=True, passed=finite),
        dict(check='official evaluator on every row and method', observed=evaluated, limit=True, passed=evaluated),
    ]
    return dict(table=table, passed=all(t['passed'] for t in table))


def sanity_markdown(res):
    L = [
        '# Experiment 3 — P_A Mechanism Ablation: sanity checks',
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


def summarize_offline(recs):
    rr = [r for r in recs if 'concept' in r.get('offline', {})]
    if not rr:
        return {}
    acc = {}
    for r in rr:
        off = r['offline']['concept']
        floor = NOISE * max(1.0, abs(off['root_value']))
        eff = {k: np.asarray(v, float) for k, v in off['effects'].items()}
        for m in METHODS:
            k = f'{m}__concept'
            if k not in r['scores']:
                continue
            arr = np.asarray(r['scores'][k], float)
            for tgt in ('del', 'mask'):
                if tgt in eff:
                    acc.setdefault((m, tgt), []).append(GR.agreement(arr, eff[tgt], floor))
    out = {}
    for m in METHODS:
        out[m] = {}
        for tgt in ('del', 'mask'):
            if (m, tgt) in acc:
                out[m][tgt] = dict(
                    rho=D.boot([x['spearman'] for x in acc[(m, tgt)]]),
                    nae=D.boot([x['nae'] for x in acc[(m, tgt)]]),
                )
    return out


def summarize(recs, evs, pca_stats):
    cs = {}
    for e in evs:
        for m, mv in e['evaluation']['metrics'].items():
            d = cs.setdefault(m, dict(ids=[], comp=[], suff=[]))
            d['ids'].append(e['sample_id'])
            d['comp'].append(float(mv['comp']))
            d['suff'].append(float(mv['suff']))

    tests = hypotheses(cs)
    table = {}
    for m in METHODS:
        k = f'{m}__concept'
        row = dict(n=len(cs[k]['ids']), comp=D.boot(cs[k]['comp']), suff=D.boot(cs[k]['suff']), vs={})
        for ref in ('M6__concept', 'M6_orth__concept'):
            if ref != k and ref in cs:
                row['vs'][ref] = dict(
                    d_comp=D.boot(list(np.asarray(cs[k]['comp']) - np.asarray(cs[ref]['comp']))),
                    d_suff=D.boot(list(np.asarray(cs[k]['suff']) - np.asarray(cs[ref]['suff']))),
                )
        table[m] = row

    grad_l2 = {m: D.boot([r['grad_l2'][m] for r in recs]) for m in METHODS}
    offline = summarize_offline(recs)
    pca_evr = {k: v['explained_var_ratio'] for k, v in sorted(pca_stats.items(), key=lambda kv: int(kv[0]))}
    nxt = [f"Ablation verdicts: {[(h['id'], h['verdict']) for h in tests]}"]
    return dict(hypotheses=tests, table=table, grad_l2=grad_l2, offline=offline, pca_evr=pca_evr, next=nxt)


def evaluate_markdown(S):
    L = [
        '# Experiment 3: $P_A$ Mechanism Ablation on SST-2 dev-128 (concept root, frozen attention)',
        '',
        f"Rows: {S['rows']}. Comp ↑ / Suff ↓, offline single-token deletion Spearman ρ ↑ / NAE ↓.",
        '',
        '## 1. Pre-registered Hypotheses (Holm over 6 one-sided tests)',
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
        '## 2. Full Ablation Comparison Table',
        '',
        '| method | Comp ↑ | Suff ↓ | ρ vs E_del ↑ | NAE vs E_del ↓ | ρ vs E_mask ↑ | NAE vs E_mask ↓ | ||grad_x0||_2 |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for m in METHODS:
        r = S['table'][m]
        off = S['offline'].get(m, {})
        od = off.get('del')
        om = off.get('mask')
        L.append(
            f"| {m} | {ci(r['comp'], 4)} | {ci(r['suff'], 4)} | "
            f"{ci(od['rho'], 3) if od else '—'} | {ci(od['nae'], 3) if od else '—'} | "
            f"{ci(om['rho'], 3) if om else '—'} | {ci(om['nae'], 3) if om else '—'} | "
            f"{ci(S['grad_l2'][m], 3)} |"
        )
    L += [
        '',
        '## 3. PCA-64 Explained Variance Ratio by Layer',
        '',
        ', '.join(f"L{k}: {v:.3f}" for k, v in S['pca_evr'].items()),
    ]
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='qk_diag_v1')
    p.add_argument('--split-run', default='deletion_split_v1')
    p.add_argument('--run-id', default='pa_ablation_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--pca-rank', type=int, default=PCA_RANK)
    p.add_argument('--lam', type=float, default=LAM)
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
