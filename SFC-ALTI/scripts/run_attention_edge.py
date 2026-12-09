#!/usr/bin/env python3
"""Step 3a: attention-edge token scores (AttnCut / AttnCutRen; real-model and feature-path versions) against M5 / M6 and
an AttAttr baseline on the official Comp / Suff.  GLUE SST-2 VALIDATION development rows only (the same first rows as
Notebooks 27 / 28); no test row, no IMDB.  New run; earlier results are read only.

Code: sfc_alti/attention_edge.py (scores, closed-form renormalisation, AttAttr baseline).

Stages (resumable; per-row caches)
  sanity    first --sanity-rows (10) rows: real-model AttnCut / AttnCutRen = the deletion split's cut_lin / cut_lin+ren_lin;
            restored frozen chain (gamma 1, LN / GELU / tanh live) = real pattern gradient; finite; official evaluator
            on every row; AttAttr completeness (descriptive) -> sanity/passed.json + sanity_summary.md.  STOP and review.
  evaluate  first --rows (128) rows: official Comp / Suff of every method, pre-specified hypotheses (Holm), summary
            -> evaluate/summary.json, summary.md, complete.json

Inputs (read only): token_sources/<diag-run>/diagnostics/rows/<id>/record.json (M5 / M6 scores, Notebook 27);
token_sources/<split-run>/split/rows/<id>/record.json (cut_lin / ren_lin, Notebook 28).
Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/   (default attention_edge_v1)
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import run_deletion_split as RS              # noqa: E402  (runner wiring reused)
import run_qk_diagnostic as D                # noqa: E402  (evaluate(), comp_suff(), cs_table(), boot)
import run_token_test1000 as T               # noqa: E402  (holm)
import numpy as np                           # noqa: E402
import torch                                 # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import attention_edge as AE             # noqa: E402

STAGES = ['sanity', 'evaluate']
ROOTS = ('concept', 'margin')
ATTATTR_M = 20
TOL = dict(match_split=1e-4, renorm_explicit=1e-8, restored_grad=1e-4)
RENORM_IMPL = ('float64, coefficient (1 - 1/S), S and the G*P remainder by exclusive prefix/suffix sums '
               '(v2; v1 used float32 p / (1 - p) and failed sanity)')
NEW = ('AttnCut_real', 'AttnCutRen_real', 'AttnCut_feat', 'AttnCutRen_feat', 'AttnCut_frozen', 'AttnCutRen_frozen', 'AttAttr')
REF = ('M6', 'M5')
# ---- pre-specified primary family (concept root, fixed before the evaluate stage runs) ----
HYP = [('H1', 'AttnCut_real__concept', 'M6__concept', 'real-model attention-edge score beats M6'),
       ('H2', 'AttnCut_feat__concept', 'M6__concept', 'feature-path attention-edge score beats M6'),
       ('H3', 'AttnCut_real__concept', 'AttAttr__concept', 'the gain is not just Self-Attention Attribution')]
ALPHA = .05
HYP_RULE = ('Each hypothesis is two one-sided paired bootstrap tests over rows: Comp(a) > Comp(b) and Suff(a) < Suff(b); '
            'Holm over the 6 tests.  Verdict: "win" if both adjusted p < 0.05; "Comp only" / "Suff only" if one; "worse" '
            'if either metric is significantly worse (unadjusted one-sided p < 0.05 in the wrong direction); otherwise '
            '"no difference".  Margin root and every other comparison: descriptive, no correction.')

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
        return dict(kind='attention_edge', **c, diag_run=a.diag_run, split_run=a.split_run, rows=a.rows,
                    sanity_rows=a.sanity_rows, attattr_m=ATTATTR_M, tolerances=TOL, methods=NEW, refs=REF,
                    hypotheses=HYP, hypothesis_rule=HYP_RULE, renorm_impl=RENORM_IMPL, exactness_tolerance=a.exactness_tolerance)

    def split_record(self, row):
        p = self.split_dir / 'split' / 'rows' / rid(row) / 'record.json'
        if not p.exists():
            raise SystemExit(f'{p} missing: run Notebook 28 (deletion split) first')
        return read_json(p)

    # ------------------------------------------------------------------ one row
    def edge_row(self, row, check_split=False):
        fb, fb_m, _ = self.graphs(row)
        old = self.diag_record(row)
        t0 = time.time()
        sc, checks = AE.row_scores(fb, fb_m, ATTATTR_M, self.args.exactness_tolerance)
        scores = {k: v.tolist() for k, v in sc.items()}
        for r in ROOTS:
            if r in old['roots']:
                s2 = old['roots'][r]['exp2']['scores']
                for m in REF:
                    scores[f'{m}__{r}'] = s2[m]
        if check_split:
            sp = self.split_record(row)
            worst = dict(cut=0., cutren=0.)
            for r, R in sp['roots'].items():
                pr = {k: np.asarray(v, float)[1:-1] for k, v in R['preds'].items()}
                for k, name, ref in (('cut', f'AttnCut_real__{r}', pr['cut_lin']),
                                     ('cutren', f'AttnCutRen_real__{r}', pr['cut_lin'] + pr['ren_lin'])):
                    got = np.asarray(scores[name], float)[1:-1]
                    worst[k] = max(worst[k], float(np.abs(got - ref).max()) / max(1e-12, float(np.abs(ref).max())))
            checks['match_split_cut'] = worst['cut']
            checks['split_cutren_deviation'] = worst['cutren']      # descriptive: Notebook 28's ren_lin was float32
        return dict(sample_id=row['sample_id'], identity=self.id_hash, T=fb.T, scores=scores, checks=checks,
                    seconds=dict(scores=time.time() - t0))

    def evaluate_row(self, set_name, row, rec):
        return self.evaluate(set_name, row, rec['scores'])

    # ------------------------------------------------------------------ stages
    def stage_sanity(self):
        a = self.args
        rows = self.rows(a.sanity_rows)
        self.loop('sanity', rows, lambda row: self.edge_row(row, check_split=True),
                  lambda row, rec: self.evaluate_row('sanity', row, rec), 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        res = sanity_checks(recs, evs)
        res.update(identity=self.id_hash, rows=[r['sample_id'] for r in rows], written_unix=time.time(),
                   seconds_per_row=float(np.mean([r['seconds']['scores'] for r in recs])),
                   evaluation_seconds_per_row=float(np.mean([e['evaluation_seconds'] for e in evs])))
        d = self.out / 'sanity'
        write_json(d / 'summary.json', res)
        (d / 'sanity_summary.md').write_text(sanity_markdown(res), encoding='utf-8')
        if res['passed']:
            write_json(d / 'passed.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'}: review sanity/sanity_summary.md before the evaluate stage")
        if not res['passed']:
            raise SystemExit('Sanity checks failed; see sanity/sanity_summary.md')

    def stage_evaluate(self):
        self.require('sanity')
        rows = self.rows(self.args.rows)
        self.loop('evaluate', rows, self.edge_row, lambda row, rec: self.evaluate_row('evaluate', row, rec), 'EVALUATE')
        evs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        S = summarize(evs)
        S.update(identity=self.id_hash, rows=len(evs), written_unix=time.time())
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(evaluate_markdown(S), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time(),
                                             verdicts={h['id']: h['verdict'] for h in S['hypotheses']}, next=S['next']))
        say(f"EVALUATE complete: {[(h['id'], h['verdict']) for h in S['hypotheses']]}")


# ====================================================================================
# sanity (pure functions of the cached records)
# ====================================================================================
def attattr_completeness(recs):
    """Median and max over rows / layers / roots of |sum - delta| / max(|delta|, 1e-3)."""
    v = [abs(c['sum'] - c['delta']) / max(abs(c['delta']), 1e-3)
         for r in recs for lst in r['checks']['attattr_completeness'].values() for c in lst]
    return dict(median=float(np.median(v)), max=float(np.max(v))) if v else None


def sanity_checks(recs, evs):
    mx = lambda k: max((r['checks'][k] for r in recs if r['checks'].get(k) is not None), default=None)
    mn = lambda k: min((r['checks'][k] for r in recs if r['checks'].get(k) is not None), default=None)
    rows = [('real AttnCut vs deletion-split cut_lin (max rel)', mx('match_split_cut'), TOL['match_split']),
            ('closed-form renorm vs explicit per-key renorm, float64 (max rel)', mx('renorm_closed_vs_explicit_f64'), TOL['renorm_explicit']),
            ('frozen chain, gamma 1, LN/GELU/tanh restored: pattern gradient vs real (max rel)', mx('restored_chain_vs_real_grad'), TOL['restored_grad'])]
    table = [dict(check=c, observed=v, limit=lim, passed=v is not None and v <= lim) for c, v, lim in rows]
    finite = all(r['checks']['finite'] for r in recs)
    table.append(dict(check='finite', observed=finite, limit=True, passed=finite))
    expected = {k for r in recs for k in r['scores']}
    evaluated = all(set(e['evaluation']['metrics']) == set(r['scores']) for r, e in zip(recs, evs))
    table.append(dict(check=f'official evaluator on every row and method ({len(expected)} methods)', observed=evaluated,
                      limit=True, passed=evaluated))
    descriptive = dict(split_cutren_deviation=mx('split_cutren_deviation'), max_p_content=mx('max_p_content'),
                       min_remainder_content=mn('min_remainder_content'))
    return dict(table=table, passed=all(t['passed'] for t in table), attattr_completeness=attattr_completeness(recs),
                descriptive=descriptive)


def sanity_markdown(res):
    L = ['# Attention-edge scores (Step 3a): sanity checks', '', f"Rows: {len(res['rows'])} development rows.", '',
         '| check | observed | limit | passed |', '|---|---|---|---|']
    for t in res['table']:
        v = t['observed']
        L.append(f"| {t['check']} | {v if isinstance(v, bool) else sci(v)} | {t['limit']} | {'yes' if t['passed'] else 'NO'} |")
    dsc = res.get('descriptive', {})
    if dsc:
        L += ['', 'Descriptive (not gated):',
              f"- real AttnCutRen vs Notebook 28 float32 cut_lin + ren_lin (max rel): {sci(dsc['split_cutren_deviation'])} "
              '(Notebook 28 computed ren_lin in float32 with C / C.sum; large values mean its ren_lin was hit by rounding)',
              f"- largest attention weight on a content key: {dsc['max_p_content']}; smallest remainder 1 − p: "
              f"{sci(dsc['min_remainder_content'])} (near 0: the linear renorm term p / (1 − p) is ill-conditioned there)"]
    c = res['attattr_completeness']
    if c:
        L += ['', f"AttAttr completeness (descriptive, m = {ATTATTR_M} midpoint): |Σ − ΔR| / |ΔR| median {sci(c['median'])}, max {sci(c['max'])}."]
    L += ['', f"**Sanity passed: {res['passed']}**", '',
          f"Time per row: scores {res['seconds_per_row']:.1f} s, official evaluation {res['evaluation_seconds_per_row']:.1f} s.", '',
          'STOP: review before running --stage evaluate.']
    return '\n'.join(L) + '\n'


# ====================================================================================
# evaluation summary (pure functions; tested on synthetic metrics)
# ====================================================================================
def method_names(evs):
    names = set()
    for e in evs:
        names |= set(e['evaluation']['metrics'])
    return sorted(names)


def hypotheses(cs):
    tests = []
    for hid, a, b, desc in HYP:
        if a not in cs or b not in cs or cs[a]['ids'] != cs[b]['ids']:
            raise ValueError(f'{hid}: {a} and {b} not evaluated on the same rows')
        dc = D.boot(list(np.asarray(cs[a]['comp']) - np.asarray(cs[b]['comp'])))
        ds = D.boot(list(np.asarray(cs[a]['suff']) - np.asarray(cs[b]['suff'])))
        tests.append(dict(id=hid, a=a, b=b, desc=desc, n=len(cs[a]['ids']), d_comp=dc, d_suff=ds,
                          p_comp=dc['p_greater'], p_suff=ds['p_less']))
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


def next_steps(H):
    v = {h['id']: h['verdict'] for h in H}
    out = []
    winners = [k for k in ('H1', 'H2') if v[k] == 'win']
    if winners:
        out.append(f"confirm {' and '.join(winners)} on the first 1000 test rows, then on blind rows 1000-1820, "
                   'with the same hypotheses fixed in advance')
        if v['H1'] == 'win' and v['H3'] != 'win':
            out.append('H1 wins but not against AttAttr: the gain is shared with Self-Attention Attribution; '
                       'claim it as an existing idea that works under this target, not as a new method')
    else:
        out.append('no attention-edge version beats M6 on Comp and Suff: report as a negative result; the single-token '
                   'ranking gain of Notebook 28 does not carry over to cumulative deletion')
    if v['H2'] != 'win' and v['H1'] == 'win':
        out.append('the feature-path restriction (M6 main line) does not keep the gain: compare AttnCut_feat vs AttnCut_real below')
    return out


def summarize(evs):
    names = method_names(evs)
    cs = D.comp_suff(evs, names)
    tabs = {}
    for r in ROOTS:
        sub = {k: v for k, v in cs.items() if k.endswith(f'__{r}')}
        if sub:
            tabs[r] = D.cs_table(sub, [f'M6__{r}', f'AttAttr__{r}', f'AttnCut_real__{r}'])
    H = hypotheses(cs)
    return dict(methods=names, tables=tabs, hypotheses=H, next=next_steps(H), rule=HYP_RULE)


def evaluate_markdown(S):
    L = ['# Attention-edge scores (Step 3a): official Comp / Suff (development rows)', '',
         f"Rows: {S['rows']}.  Comp higher / Suff lower is better; paired differences on the same rows, mean [95% CI].", '',
         '## Pre-specified hypotheses (concept root, Holm over 6 tests)', '', S['rule'], '',
         '| id | a vs b | ΔComp | p (Holm) | ΔSuff | p (Holm) | verdict |', '|---|---|---|---|---|---|---|']
    for h in S['hypotheses']:
        L.append(f"| {h['id']} | {h['a']} vs {h['b']} | {ci(h['d_comp'], 4)} | {h['p_comp_holm']:.4f} | "
                 f"{ci(h['d_suff'], 4)} | {h['p_suff_holm']:.4f} | **{h['verdict']}** |")
    L += ['', 'Next:'] + [f'- {x}' for x in S['next']] + ['']
    for r, tab in S['tables'].items():
        L += [f'## {r} root (descriptive)', '',
              '| method | N | Comp | Suff | ΔComp vs M6 | ΔSuff vs M6 | ΔComp vs AttAttr | ΔSuff vs AttAttr | ΔComp vs AttnCut_real | ΔSuff vs AttnCut_real |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for n, t in sorted(tab.items()):
            g = lambda k: ci(t.get(k), 4)
            L.append(f"| {n} | {t['N']} | {ci(t['comp'], 4)} | {ci(t['suff'], 4)} | {g(f'd_comp_vs_M6__{r}')} | {g(f'd_suff_vs_M6__{r}')} | "
                     f"{g(f'd_comp_vs_AttAttr__{r}')} | {g(f'd_suff_vs_AttAttr__{r}')} | {g(f'd_comp_vs_AttnCut_real__{r}')} | "
                     f"{g(f'd_suff_vs_AttnCut_real__{r}')} |")
        L.append('')
    return '\n'.join(L) + '\n'


# ====================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1', help='token_sources run with the development rows (rows.json)')
    p.add_argument('--diag-run', default='qk_diag_v1', help='Notebook 27 run (read only: M5 / M6 scores)')
    p.add_argument('--split-run', default='deletion_split_v1', help='Notebook 28 run (read only: sanity cross-check)')
    p.add_argument('--run-id', default='attention_edge_v2', help='v1 failed sanity (float32 renorm); v2 = fixed formula')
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
