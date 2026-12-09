#!/usr/bin/env python3
"""Literature-grounded QK experiments (2023-2026) on GLUE SST-2 VALIDATION dev rows (first 128 rows).

Evaluates three literature families head-to-head against M6 / M5 / AttnCut_frozen on BOTH:
  (A) Single-token deletion fidelity against Notebook 28 (deletion_split_v1) cached ground truth (E_del, E_mask, score),
  (B) Official ALTI cumulative deletion Comp / Suff.

Code: sfc_alti/literature_qk.py.
Inputs (read only): token_sources/<dev-source-rows>/rows.json, <diag-run>/diagnostics/rows/<id>/record.json,
                    <split-run>/split/rows/<id>/record.json.
Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (default literature_qk_v1)
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np                           # noqa: E402
import run_deletion_split as RS              # noqa: E402
import run_qk_diagnostic as D                # noqa: E402
import run_token_test1000 as T               # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import deletion_split as DS             # noqa: E402
from sfc_alti import gate_restoration as GR           # noqa: E402
from sfc_alti import literature_qk as LQ              # noqa: E402

STAGES = ['sanity', 'evaluate']
ROOTS = ('concept', 'margin')
IG_M = 8
NOISE = D.NOISE
TOL = dict(
    attnlrp_fwd_err=1e-3,
    decompx_add_err=1e-3,
    bilinear_id_err=1e-4,
    layer0_ds_max=1e-7,
    softmax_rowsum_err=1e-5,
    softmax_masked_col_max=1e-6,
    zero_ds_renorm_err=1e-5,
)
NEW_METHODS = (
    'AttnLRP_full',
    'AttnLRP_feat',
    f'AttnLRP_IG{IG_M}_full',
    f'AttnLRP_IG{IG_M}_feat',
    'AtPStar_Bilinear_frozen',
    'AtPStar_Bilinear_feat',
    'AtPStar_Bilinear_real',
    'AtPStar_Hop1_frozen',
    'M6_Plus_AtPStarQK_frozen',
    'M6_Plus_AtPStarQK_renscore',
)
REF_METHODS = ('M6', 'M5', 'AttnCut_frozen')
HYP = [
    ('H1', 'AttnLRP_feat__concept', 'M6__concept', 'AttnLRP feature-path beats M6'),
    ('H2', 'AtPStar_Bilinear_frozen__concept', 'M6__concept', 'DecompX + Bilinear dS + AtP* (RelP chain) beats M6'),
    ('H3', 'M6_Plus_AtPStarQK_frozen__concept', 'M6__concept', 'M6 OV + AtP* bilinear score QK beats M6'),
    ('H4', f'AttnLRP_IG{IG_M}_feat__concept', 'M6__concept', 'EAP-IG + AttnLRP feature-path beats M6'),
]
ALPHA = .05
HYP_RULE = (
    'Each hypothesis is two one-sided paired bootstrap tests over rows: Comp(a) > Comp(b) and Suff(a) < Suff(b); '
    'Holm over the 8 tests.  Verdict: "win" if both adjusted p < 0.05; "Comp only" / "Suff only" if one; "worse" '
    'if either metric is significantly worse (unadjusted one-sided p < 0.05 in the wrong direction); otherwise '
    '"no difference".  Margin root and offline correlations: descriptive, no correction.'
)

say = RS.say
rid = RS.rid
ci = D.ci
fmt = D.fmt
sci = D.sci


class Runner(RS.Runner):
    def __init__(self, args, load=True):
        super().__init__(args, load)
        self.split_dir = self.set_dir / 'token_sources' / args.split_run

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='literature_qk',
            **c,
            diag_run=a.diag_run,
            split_run=a.split_run,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            ig_m=IG_M,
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

    def lit_row(self, row):
        fb, fb_m, _ = self.graphs(row)
        old = self.diag_record(row)
        sp = self.split_record(row)
        m6_scores = {
            r: old['roots'][r]['exp2']['scores']['M6']
            for r in ROOTS
            if r in old['roots']
        }
        t0 = time.time()
        sc, score_preds, checks = LQ.row_scores(
            fb, fb_m, self.tokenizer, m6_scores, ig_m=IG_M, check_tol=self.args.exactness_tolerance
        )
        scores = {k: v.tolist() for k, v in sc.items()}
        for r in ROOTS:
            if r in old['roots']:
                s2 = old['roots'][r]['exp2']['scores']
                for m in ('M6', 'M5'):
                    scores[f'{m}__{r}'] = s2[m]
        offline = {}
        for r in ROOTS:
            if r in sp['roots'] and r in score_preds:
                sr = sp['roots'][r]
                offline[r] = dict(
                    root_value=sp['root_values'][r],
                    effects=sr['effects'],
                    oracle_score_lin_clean=sr['preds']['score_lin_clean'],
                    score_preds={k: v.tolist() for k, v in score_preds[r].items()},
                )
        return dict(
            sample_id=row['sample_id'],
            identity=self.id_hash,
            T=fb.T,
            scores=scores,
            offline=offline,
            checks=checks,
            seconds=dict(scores=time.time() - t0),
        )

    def evaluate_row(self, set_name, row, rec):
        return self.evaluate(set_name, row, rec['scores'])

    def stage_sanity(self):
        a = self.args
        rows = self.rows(a.sanity_rows)
        self.loop('sanity', rows, self.lit_row, lambda row, rec: self.evaluate_row('sanity', row, rec), 'SANITY')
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
        self.loop('evaluate', rows, self.lit_row, lambda row, rec: self.evaluate_row('evaluate', row, rec), 'EVALUATE')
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


# ====================================================================================
# Sanity & Summarisation (pure functions)
# ====================================================================================
def sanity_checks(recs, evs):
    mx = lambda k: max((r['checks'][k] for r in recs if r['checks'].get(k) is not None), default=None)
    rows = [
        ('AttnLRP forward vs real BERT (max abs)', mx('attnlrp_fwd_err'), TOL['attnlrp_fwd_err']),
        ('DecompX additivity full (max rel)', mx('decompx_add_err_full'), TOL['decompx_add_err']),
        ('DecompX additivity feat (max rel)', mx('decompx_add_err_feat'), TOL['decompx_add_err']),
        ('2nd-order bilinear dS identity (max rel)', mx('bilinear_id_err'), TOL['bilinear_id_err']),
        ('layer-0 dS == 0 (max abs)', mx('layer0_ds_max'), TOL['layer0_ds_max']),
        ('AtP* masked softmax row-sum err (max abs)', mx('softmax_rowsum_err'), TOL['softmax_rowsum_err']),
        ('AtP* masked column prob (max abs)', mx('softmax_masked_col_max'), TOL['softmax_masked_col_max']),
        ('AtP* dS=0 vs exact Rn (max abs)', mx('zero_ds_renorm_err'), TOL['zero_ds_renorm_err']),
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
        '# Literature QK attribution: sanity checks',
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


def summarize_offline(recs):
    """Compare single-token predictions against Notebook 28 cached E_del, E_mask, and score = E_mask - E_ren."""
    out = {}
    for root in ROOTS:
        rr = [r for r in recs if root in r.get('offline', {})]
        if not rr:
            continue
        score_acc = {}
        tot_acc = {}
        for r in rr:
            off = r['offline'][root]
            floor = NOISE * max(1., abs(off['root_value']))
            eff = {k: np.asarray(v, float) for k, v in off['effects'].items()}
            parts = DS.split_parts(eff)
            score_tgt = parts['score']

            sp_dict = dict(off['score_preds'])
            sp_dict['oracle_score_lin_clean'] = off['oracle_score_lin_clean']
            for name, pred in sp_dict.items():
                ag = GR.agreement(np.asarray(pred, float), score_tgt, floor)
                score_acc.setdefault(name, dict(spearman=[], nae=[])).get('spearman').append(ag['spearman'])
                score_acc[name]['nae'].append(ag['nae'])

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

        out[root] = dict(
            n=len(rr),
            score_part={k: {m: D.boot(v) for m, v in d.items()} for k, d in score_acc.items()},
            total_deletion={k: {m: D.boot(v) for m, v in d.items()} for k, d in tot_acc.items()},
        )
    return out


def next_steps(H):
    winners = [h['id'] for h in H if h['verdict'] == 'win']
    partial = [f"{h['id']} ({h['verdict']})" for h in H if h['verdict'] in ('Comp only', 'Suff only')]
    if winners:
        return [f"confirm {', '.join(winners)} on sst2_test1000 and blind 1000-1820 with identical pre-registered rules"]
    if partial:
        return [f"partial wins ({', '.join(partial)}): inspect trade-off before deciding on blind confirmation"]
    return ['none of H1-H4 beat M6 on both Comp and Suff; review offline score fidelity vs cumulative Comp/Suff']


def summarize(recs, evs):
    names = sorted({k for e in evs for k in e['evaluation']['metrics']})
    cs = D.comp_suff(evs, names)
    tabs = {}
    for r in ROOTS:
        sub = {k: v for k, v in cs.items() if k.endswith(f'__{r}')}
        if sub:
            tabs[r] = D.cs_table(sub, [f'M6__{r}', f'M5__{r}', f'AttnCut_frozen__{r}'])
    H = hypotheses(cs)
    off = summarize_offline(recs)
    return dict(methods=names, tables=tabs, hypotheses=H, offline=off, next=next_steps(H), rule=HYP_RULE)


def evaluate_markdown(S):
    L = [
        '# Literature QK attribution: official Comp / Suff & offline deletion fidelity (dev rows)',
        '',
        f"Rows: {S['rows']}.  Comp higher / Suff lower is better; paired differences on the same rows, mean [95% CI].",
        '',
        '## Pre-registered hypotheses (concept root, Holm over 8 tests)',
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
            f'## Offline QK score-part fidelity — {r} root (N={off["n"]}, vs Notebook 28 score = E_mask - E_ren)',
            '',
            '| predictor | Spearman ρ [95% CI] | NAE [95% CI] |',
            '|---|---|---|',
        ]
        for k, d in sorted(off['score_part'].items()):
            L.append(f"| {k} | {ci(d['spearman'], 3)} | {ci(d['nae'], 3)} |")
        L += [
            '',
            f'## Offline single-token deletion fidelity — {r} root (N={off["n"]}, vs E_del / E_mask)',
            '',
            '| method | ρ vs E_del | NAE vs E_del | ρ vs E_mask | NAE vs E_mask |',
            '|---|---|---|---|---|',
        ]
        for k, d in sorted(off['total_deletion'].items()):
            L.append(f"| {k} | {ci(d['del_rho'], 3)} | {ci(d['del_nae'], 3)} | {ci(d['mask_rho'], 3)} | {ci(d['mask_nae'], 3)} |")
        L.append('')

    for r, tab in S['tables'].items():
        L += [
            f'## Official Comp / Suff — {r} root (descriptive)',
            '',
            '| method | N | Comp | Suff | ΔComp vs M6 | ΔSuff vs M6 | ΔComp vs AttnCut_frozen | ΔSuff vs AttnCut_frozen |',
            '|---|---|---|---|---|---|---|---|',
        ]
        for n, t in sorted(tab.items()):
            g = lambda k: ci(t.get(k), 4)
            L.append(
                f"| {n} | {t['N']} | {ci(t['comp'], 4)} | {ci(t['suff'], 4)} | {g(f'd_comp_vs_M6__{r}')} | "
                f"{g(f'd_suff_vs_M6__{r}')} | {g(f'd_comp_vs_AttnCut_frozen__{r}')} | {g(f'd_suff_vs_AttnCut_frozen__{r}')} |"
            )
        L.append('')
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='qk_diag_v1')
    p.add_argument('--split-run', default='deletion_split_v1')
    p.add_argument('--run-id', default='literature_qk_v2')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--exactness-tolerance', type=float, default=1e-3)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    runner = Runner(args)
    say(f'===== stage {args.stage} =====')
    began = time.time()
    getattr(runner, f'stage_{args.stage}')()
    say(f'stage {args.stage} done in {time.time() - began:.0f} s')


if __name__ == '__main__':
    main()
