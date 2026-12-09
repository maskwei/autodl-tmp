#!/usr/bin/env python3
"""Experiment 1: 12-layer TopK SAE backward Jacobian spectrum & Orthogonal-Projection SAE Attribution (P_A).

Runs on GLUE SST-2 VALIDATION development rows (first 128 rows). Reads qk_diag_v1 (M6/M5) and
deletion_split_v1 (E_del/E_mask) read-only.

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
import run_deletion_split as RS                       # noqa: E402
import run_qk_diagnostic as D                         # noqa: E402
import run_token_test1000 as T                        # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import gate_restoration as GR           # noqa: E402
from sfc_alti import orth_sae_attribution as OS       # noqa: E402

STAGES = ['sanity', 'evaluate']
ROOTS = ('concept', 'margin')
LAM = 1e-6
NOISE = D.NOISE
TOL = dict(
    max_fwd_err=1e-3,
    orth_smax_max=1.0 + 1e-5,
    orth_idempotence_err=1e-4,
)
NEW_METHODS = (
    'M6_orth_zero',
    'M6_orth_mask',
    'AttnLRP_orth_zero',
    'AttnLRP_orth_mask',
    'AsymAttnLRP_orth_stream_zero',
    'AsymAttnLRP_orth_stream_mask',
    'AttnLRP_feat_mask',
    'AttnLRP_full_mask',
)
REF_METHODS = ('M6', 'M5')
HYP = [
    ('H1', 'AttnLRP_orth_mask__concept', 'M6__concept', 'orthogonal-projection AttnLRP + mask beats M6'),
    ('H2', 'AttnLRP_orth_mask__concept', 'AttnLRP_feat_mask__concept', 'orthogonal P_A improves AttnLRP_feat_mask'),
    ('H3', 'AsymAttnLRP_orth_stream_mask__concept', 'M6__concept', 'orthogonal P_A dual-stream + mask beats M6'),
    ('H4', 'M6_orth_zero__concept', 'M6__concept', 'orthogonal P_A improves M6 directly'),
]
ALPHA = .05
HYP_RULE = (
    'Each hypothesis is two one-sided paired bootstrap tests over rows: Comp(a) > Comp(b) and Suff(a) < Suff(b); '
    'Holm over the 8 tests.  Verdict: "win" if both adjusted p < 0.05; "Comp only" / "Suff only" if one; "worse" '
    'if either metric is significantly worse (unadjusted one-sided p < 0.05 in the wrong direction); otherwise '
    '"no difference".  Margin root, spectrum, and offline correlations: descriptive, no correction.'
)

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


class Runner(RS.Runner):
    def __init__(self, args, load=True):
        super().__init__(args, load)
        self.split_dir = self.set_dir / 'token_sources' / args.split_run

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='orth_sae_attribution',
            **c,
            diag_run=a.diag_run,
            split_run=a.split_run,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            lam=a.lam,
            tolerances=TOL,
            methods=NEW_METHODS,
            refs=REF_METHODS,
            hypotheses=HYP,
            hypothesis_rule=HYP_RULE,
            exactness_tolerance=a.exactness_tolerance,
        )

    def split_record(self, row):
        p = self.split_dir / 'split' / 'rows' / rid(row) / 'record.json'
        if not p.exists():
            raise SystemExit(f'{p} missing: run Notebook 28 (deletion split) first')
        return read_json(p)

    def orth_row(self, row):
        fb, fb_m, _ = self.graphs(row)
        old = self.diag_record(row)
        sp = self.split_record(row)
        t0 = time.time()
        sc, diag, checks = OS.row_scores(
            fb, fb_m, self.tokenizer, lam=self.args.lam, check_tol=self.args.exactness_tolerance
        )
        scores = {k: v.tolist() for k, v in sc.items()}
        for r in ROOTS:
            if r in old['roots']:
                s2 = old['roots'][r]['exp2']['scores']
                for m in REF_METHODS:
                    scores[f'{m}__{r}'] = s2[m]
        offline = {}
        for r in ROOTS:
            if r in sp['roots']:
                sr = sp['roots'][r]
                offline[r] = dict(root_value=sp['root_values'][r], effects=sr['effects'])
        return dict(
            sample_id=row['sample_id'],
            identity=self.id_hash,
            T=fb.T,
            scores=scores,
            spectrum=diag['spectrum'],
            grad_l2=diag['grad_l2'],
            offline=offline,
            checks=checks,
            seconds=dict(scores=time.time() - t0),
        )

    def evaluate_row(self, set_name, row, rec):
        return self.evaluate(set_name, row, rec['scores'])

    def stage_sanity(self):
        a = self.args
        rows = self.rows(a.sanity_rows)
        self.loop('sanity', rows, self.orth_row, lambda row, rec: self.evaluate_row('sanity', row, rec), 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        res = sanity_checks(recs, evs)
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
        self.loop('evaluate', rows, self.orth_row, lambda row, rec: self.evaluate_row('evaluate', row, rec), 'EVALUATE')
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        S = summarize(recs, evs)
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


def sanity_checks(recs, evs):
    mx = lambda k: max((r['checks'][k] for r in recs if r['checks'].get(k) is not None), default=None)
    rows = [
        ('forward value vs real BERT (max abs)', mx('max_fwd_err'), TOL['max_fwd_err']),
        ('orthogonal P_A max singular value', mx('orth_smax_max'), TOL['orth_smax_max']),
        ('P_A idempotence ||P_A^2 - P_A|| / ||P_A||', mx('orth_idempotence_err'), TOL['orth_idempotence_err']),
    ]
    table = [dict(check=c, observed=v, limit=lim, passed=v is not None and v <= lim) for c, v, lim in rows]
    finite = all(r['checks']['finite'] for r in recs)
    table.append(dict(check='finite', observed=finite, limit=True, passed=finite))
    expected = {k for r in recs for k in r['scores']}
    evaluated = all(set(e['evaluation']['metrics']) == set(r['scores']) for r, e in zip(recs, evs))
    table.append(
        dict(
            check=f'official evaluator on every row and method ({len(expected)} method-root keys)',
            observed=evaluated,
            limit=True,
            passed=evaluated,
        )
    )
    return dict(table=table, passed=all(t['passed'] for t in table))


def sanity_markdown(res):
    L = [
        '# Orthogonal-Projection SAE Attribution (P_A): sanity checks',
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
        f"Time per row: scores {res['seconds_per_row']:.1f} s, official evaluation {res['evaluation_seconds_per_row']:.1f} s.",
        '',
        'STOP: review before running --stage evaluate.',
    ]
    return '\n'.join(L) + '\n'


def hypotheses(cs):
    tests = []
    for hid, a, b, desc in HYP:
        if a not in cs or b not in cs or cs[a]['ids'] != cs[b]['ids']:
            raise ValueError(f'{hid}: {a} and {b} not evaluated on the same rows')
        dc = D.boot(list(np.asarray(cs[a]['comp']) - np.asarray(cs[b]['comp'])))
        ds = D.boot(list(np.asarray(cs[a]['suff']) - np.asarray(cs[b]['suff'])))
        tests.append(
            dict(
                id=hid,
                a=a,
                b=b,
                desc=desc,
                n=len(cs[a]['ids']),
                d_comp=dc,
                d_suff=ds,
                p_comp=dc['p_greater'],
                p_suff=ds['p_less'],
            )
        )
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


def summarize_spectrum(recs):
    L = len(recs[0]['spectrum']['layers'])
    layers = []
    for l in range(L):
        layers.append(dict(
            layer=l,
            smax_cls=D.boot([r['spectrum']['layers'][l]['smax_cls'] for r in recs]),
            smax_content_mean=D.boot([r['spectrum']['layers'][l]['smax_content_mean'] for r in recs]),
            smax_content_max=float(max(r['spectrum']['layers'][l]['smax_content_max'] for r in recs)),
            s1_s2_ratio_mean=D.boot([r['spectrum']['layers'][l]['s1_s2_ratio_mean'] for r in recs]),
            gram_max_mean=D.boot([r['spectrum']['layers'][l]['gram_max_mean'] for r in recs]),
            orth_smax_max=float(max(r['spectrum']['layers'][l]['orth_smax_max'] for r in recs)),
        ))
    products = dict(
        prod_smax_cls=D.boot([r['spectrum']['prod_smax_cls'] for r in recs]),
        prod_smax_content_mean=D.boot([r['spectrum']['prod_smax_content_mean'] for r in recs]),
        mean_token_prod_smax_content=D.boot([r['spectrum']['mean_token_prod_smax_content'] for r in recs]),
    )
    gkeys = sorted({k for r in recs for k in r.get('grad_l2', {})})
    grad_l2 = {k: D.boot([r['grad_l2'][k] for r in recs if k in r.get('grad_l2', {})]) for k in gkeys}
    return dict(layers=layers, products=products, grad_l2=grad_l2)


def summarize_offline(recs):
    out = {}
    for root in ROOTS:
        rr = [r for r in recs if root in r.get('offline', {})]
        if not rr:
            continue
        tot_acc = {}
        for r in rr:
            off = r['offline'][root]
            floor = NOISE * max(1., abs(off['root_value']))
            eff = {k: np.asarray(v, float) for k, v in off['effects'].items()}
            for k, v in r['scores'].items():
                if not k.endswith(f'__{root}'):
                    continue
                mname = k[: -(len(root) + 2)]
                arr = np.asarray(v, float)
                ag_del = GR.agreement(arr, eff['del'], floor)
                ag_msk = GR.agreement(arr, eff['mask'], floor)
                tot_acc.setdefault(mname, dict(del_rho=[], del_nae=[], mask_rho=[], mask_nae=[]))
                tot_acc[mname]['del_rho'].append(ag_del['spearman'])
                tot_acc[mname]['del_nae'].append(ag_del['nae'])
                tot_acc[mname]['mask_rho'].append(ag_msk['spearman'])
                tot_acc[mname]['mask_nae'].append(ag_msk['nae'])
        out[root] = dict(n=len(rr), total_deletion={k: {m: D.boot(v) for m, v in d.items()} for k, d in tot_acc.items()})
    return out


def next_steps(H):
    winners = [h['id'] for h in H if h['verdict'] == 'win']
    partial = [f"{h['id']} ({h['verdict']})" for h in H if h['verdict'] in ('Comp only', 'Suff only')]
    if winners:
        return [f"orthogonal P_A won ({', '.join(winners)}): validate on sst2_test1000, blind 1000-1820, and IMDB"]
    if partial:
        return [f"partial wins ({', '.join(partial)}): review NAE collapse vs Comp/Suff trade-offs"]
    return ['none of H1-H4 beat M6 on both Comp and Suff; inspect NAE collapse vs Comp/Suff bottleneck below']


def summarize(recs, evs):
    names = sorted({k for e in evs for k in e['evaluation']['metrics']})
    cs = D.comp_suff(evs, names)
    tabs = {}
    for r in ROOTS:
        sub = {k: v for k, v in cs.items() if k.endswith(f'__{r}')}
        if sub:
            tabs[r] = D.cs_table(sub, [f'M6__{r}', f'AttnLRP_feat_mask__{r}', f'AttnLRP_full_mask__{r}'])
    H = hypotheses(cs)
    off = summarize_offline(recs)
    spec = summarize_spectrum(recs)
    return dict(methods=names, tables=tabs, hypotheses=H, offline=off, spectrum=spec, next=next_steps(H), rule=HYP_RULE)


def evaluate_markdown(S):
    L = [
        '# Orthogonal-Projection SAE Attribution (P_A) & 12-Layer Jacobian Spectrum (dev rows)',
        '',
        f"Rows: {S['rows']}.  Comp higher / Suff lower is better; paired differences on the same rows, mean [95% CI].",
        '',
        '## 1. 12-Layer TopK SAE Backward Jacobian Spectrum (J_l = D_A W_{e,A} vs P_A)',
        '',
        '| layer | σ_max(J_l) CLS [95% CI] | σ_max(J_l) content mean [95% CI] | σ_max(J_l) max | σ_1/σ_2 content [95% CI] | λ_max(D_A^T D_A) [95% CI] | σ_max(P_A) max |',
        '|---|---|---|---|---|---|---|',
    ]
    sp = S['spectrum']
    for row in sp['layers']:
        L.append(
            f"| L{row['layer']} | {ci(row['smax_cls'], 3)} | {ci(row['smax_content_mean'], 3)} | "
            f"{row['smax_content_max']:.3f} | {ci(row['s1_s2_ratio_mean'], 3)} | "
            f"{ci(row['gram_max_mean'], 3)} | {row['orth_smax_max']:.6f} |"
        )
    pr = sp['products']
    L += [
        '',
        f"- 12-layer product $\\prod_l \\sigma_{{\\max}}(J_l)$ (CLS): **{ci(pr['prod_smax_cls'], 2)}**",
        f"- 12-layer product $\\prod_l \\bar\\sigma_{{\\max}}(J_l)$ (content mean): **{ci(pr['prod_smax_content_mean'], 2)}**",
        f"- Per-token 12-layer product mean (content): **{ci(pr['mean_token_prod_smax_content'], 2)}**",
        '',
        '### Input-gradient L2 norm comparison (content tokens mean)',
        '',
        '| chain__root | ||grad_x0||_2 mean [95% CI] |',
        '|---|---|',
    ]
    for k, v in sorted(sp['grad_l2'].items()):
        L.append(f"| {k} | {ci(v, 3)} |")

    L += [
        '',
        '## 2. Pre-registered hypotheses (concept root, Holm over 8 tests)',
        '',
        S['rule'],
        '',
        '| id | a vs b | ΔComp | p (Holm) | ΔSuff | p (Holm) | verdict |',
        '|---|---|---|---|---|---|---|',
    ]
    for h in S['hypotheses']:
        L.append(
            f"| {h['id']} | {h['a']} vs {h['b']} | {ci(h['d_comp'], 4)} | {h['p_comp_holm']:.4f} | "
            f"{ci(h['d_suff'], 4)} | {h['p_suff_holm']:.4f} | **{h['verdict']}** |"
        )
    L += ['', 'Next:'] + [f'- {x}' for x in S['next']] + ['']

    for r, off in S.get('offline', {}).items():
        L += [
            f'## 3. Offline single-token deletion fidelity — {r} root (N={off["n"]}, vs E_del / E_mask)',
            '',
            '| method | ρ vs E_del | NAE vs E_del | ρ vs E_mask | NAE vs E_mask |',
            '|---|---|---|---|---|',
        ]
        for k, d in sorted(off['total_deletion'].items()):
            L.append(f"| {k} | {ci(d['del_rho'], 3)} | {ci(d['del_nae'], 3)} | {ci(d['mask_rho'], 3)} | {ci(d['mask_nae'], 3)} |")
        L.append('')

    for r, tab in S['tables'].items():
        L += [
            f'## 4. Official Comp / Suff — {r} root (descriptive)',
            '',
            '| method | N | Comp | Suff | ΔComp vs M6 | ΔSuff vs M6 | ΔComp vs AttnLRP_feat_mask | ΔSuff vs AttnLRP_feat_mask | ΔComp vs AttnLRP_full_mask | ΔSuff vs AttnLRP_full_mask |',
            '|---|---|---|---|---|---|---|---|---|---|',
        ]
        for n, t in sorted(tab.items()):
            g = lambda k: ci(t.get(k), 4)
            L.append(
                f"| {n} | {t['N']} | {ci(t['comp'], 4)} | {ci(t['suff'], 4)} | "
                f"{g(f'd_comp_vs_M6__{r}')} | {g(f'd_suff_vs_M6__{r}')} | "
                f"{g(f'd_comp_vs_AttnLRP_feat_mask__{r}')} | {g(f'd_suff_vs_AttnLRP_feat_mask__{r}')} | "
                f"{g(f'd_comp_vs_AttnLRP_full_mask__{r}')} | {g(f'd_suff_vs_AttnLRP_full_mask__{r}')} |"
            )
        L.append('')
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
    p.add_argument('--run-id', default='orth_sae_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--lam', type=float, default=LAM)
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
