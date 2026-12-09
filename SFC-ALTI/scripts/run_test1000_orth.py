#!/usr/bin/env python3
"""Experiment 1: Official SST-2 test-1000 main evaluation for Orthogonal-Projection SAE Attribution.

Evaluates on GLUE SST-2 test first 1000 rows (<= max_length, aligned with ALTI baseline):
  - M6_orth_zero__concept (P_A + frozen attention, concept root)
  - AttnLRP_full_mask__concept (gamma=1 + half_rule + [MASK] baseline, concept root)
  - AsymAttnLRP_orth_stream_mask__concept (OV P_A + decoupled full-path QK + [MASK], concept root)
  - M6_orth_zero__margin (P_A + frozen attention, margin root control)

Reuses cached official Comp/Suff per-row metrics (read-only) for:
  - ALTI (original_alti)
  - SFC Concept IG (sfc_concept_ig)
  - M6 (graph_feature_paths)
  - M5 (graph_total, descriptive reference)

Stages (resumable; per-row caches):
  sanity    first --sanity-rows (10) test rows -> sanity/passed.json + sanity_summary.md. STOP and review.
  evaluate  all --rows (1000) test rows -> evaluate/summary.md + summary.json + complete.json.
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
import sfc_concept_ig_workflow as wf                  # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import gate_restoration as GR           # noqa: E402
from sfc_alti import integrated_feature_path as IFP   # noqa: E402
from sfc_alti import literature_qk as LQ              # noqa: E402
from sfc_alti import orth_sae_attribution as OS       # noqa: E402

STAGES = ['sanity', 'evaluate']
LAM = 1e-6
TOL = dict(max_fwd_err=1e-3)
NEW_KEYS = (
    'M6_orth_zero__concept',
    'AttnLRP_full_mask__concept',
    'AsymAttnLRP_orth_stream_mask__concept',
    'M6_orth_zero__margin',
)
CACHED_MAP = {
    'original_alti': 'ALTI__concept',
    'sfc_concept_ig': 'SFC_Concept_IG__concept',
    'graph_feature_paths': 'M6__concept',
    'graph_total': 'M5__concept',
}
HYP = [
    ('H1', 'M6_orth_zero__concept', 'M6__concept', 'M6_orth_zero beats M6 on SST-2 test-1000'),
    ('H2', 'M6_orth_zero__concept', 'AttnLRP_full_mask__concept', 'M6_orth_zero beats AttnLRP_full_mask on SST-2 test-1000'),
]
ALPHA = 0.05
HYP_RULE = (
    'Each hypothesis is two one-sided paired bootstrap tests over aligned test-1000 rows: '
    'Comp(a) > Comp(b) and Suff(a) < Suff(b); Holm over the 4 tests. Verdict: "win" if both '
    'adjusted p < 0.05; "Comp only" / "Suff only" if one; "worse" if either metric is significantly '
    'worse (unadjusted one-sided p < 0.05 in the wrong direction); otherwise "no difference".'
)

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


def compute_test1000_row_scores(fb, fb_m, tokenizer, lam=1e-6, check_tol=None):
    """Compute only the 4 required method-root token score vectors for one SST-2 test-1000 row."""
    scores = {}
    max_fwd_err = 0.0
    with torch.no_grad():
        real_out = GR.real_values(fb, fb.x0[None])

    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    G_c1 = IFP.PointGates(fb, fb.x0[None])
    G_m1 = IFP.PointGates(fb_m, fb_m.x0[None])

    if fb.concepts:
        ref_c = float(real_out['concept'][0])
        # 1. M6_orth_zero__concept
        R1, g1 = OS._grad_x(
            lambda ff, GG, XX, root: OS.m6_orth_chain_root(ff, GG, XX, root=root, lam=lam),
            fb, G_c1, fb.x0[None], 'concept',
        )
        max_fwd_err = max(max_fwd_err, abs(float(R1[0]) - ref_c))
        scores['M6_orth_zero__concept'] = LQ._zero_special((fb.x0 * g1[0]).sum(-1))

        # 2. AttnLRP_full_mask__concept
        R2, g2 = OS._grad_x(
            lambda ff, GG, XX, root: LQ.attnlrp_chain_root(ff, GG, XX, gamma=1., root=root, check_tol=check_tol),
            fb, G_c1, fb.x0[None], 'concept',
        )
        max_fwd_err = max(max_fwd_err, abs(float(R2[0]) - ref_c))
        scores['AttnLRP_full_mask__concept'] = LQ._zero_special((dx_mask * g2[0]).sum(-1))

        # 3. AsymAttnLRP_orth_stream_mask__concept
        R3, g3 = OS._grad_x(
            lambda ff, GG, XX, root: OS.asym_orth_stream_chain_root(ff, GG, XX, root=root, lam=lam),
            fb, G_c1, fb.x0[None], 'concept',
        )
        max_fwd_err = max(max_fwd_err, abs(float(R3[0]) - ref_c))
        scores['AsymAttnLRP_orth_stream_mask__concept'] = LQ._zero_special((dx_mask * g3[0]).sum(-1))

    # 4. M6_orth_zero__margin
    ref_m = float(real_out['margin'][0]) if 'margin' in real_out else float(GR.real_values(fb_m, fb_m.x0[None])['margin'][0])
    Rm, gm = OS._grad_x(
        lambda ff, GG, XX, root: OS.m6_orth_chain_root(ff, GG, XX, root=root, lam=lam),
        fb_m, G_m1, fb_m.x0[None], 'margin',
    )
    max_fwd_err = max(max_fwd_err, abs(float(Rm[0]) - ref_m))
    scores['M6_orth_zero__margin'] = LQ._zero_special((fb_m.x0 * gm[0]).sum(-1))

    checks = dict(
        max_fwd_err=max_fwd_err,
        finite=all(bool(torch.isfinite(v).all()) for v in scores.values()),
    )
    return scores, checks


class Runner(RS.Runner):
    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='test1000_orth',
            **c,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            lam=a.lam,
            tolerances=TOL,
            new_keys=NEW_KEYS,
            cached_map=CACHED_MAP,
            hypotheses=HYP,
            hypothesis_rule=HYP_RULE,
            exactness_tolerance=a.exactness_tolerance,
        )

    def test_rows(self):
        return T.Runner.test_rows(self)

    def load_cached_metrics(self, rows):
        """Read cached per-sample Comp/Suff on test-1000 (ALTI, SFC Concept IG, M6, M5) read-only."""
        out = {}
        align_path = wf.OLD / 'sample_alignment.json'
        old_path = wf.OLD / 'per_sample_metrics.json'
        pos = {}
        old = None
        if align_path.exists() and old_path.exists():
            align = read_json(align_path)
            pos = {r['sample_id']: i for i, r in enumerate(align['included'])}
            old = read_json(old_path)

        for row in rows:
            sid = row['sample_id']
            sdir = T.sample_dir(row)
            m = {}
            if old is not None and sid in pos:
                j = pos[sid]
                m['ALTI__concept'] = {k: float(old['ours'][k]['per_sample'][j]) for k in ('comp', 'suff')}
            ig_p = self.pipe / 'concept_ig' / 'formal' / sdir / 'official_metrics.json'
            if ig_p.exists():
                igm = read_json(ig_p)['evaluation']['metrics']['sfc_concept_ig']
                m['SFC_Concept_IG__concept'] = {k: float(igm[k]) for k in ('comp', 'suff')}
            ga_p = self.stage_a / 'tokens' / sdir / 'official_metrics.json'
            if ga_p.exists():
                ev = read_json(ga_p)['evaluation']['metrics']
                if 'graph_feature_paths' in ev:
                    m['M6__concept'] = {k: float(ev['graph_feature_paths'][k]) for k in ('comp', 'suff')}
                if 'graph_total' in ev:
                    m['M5__concept'] = {k: float(ev['graph_total'][k]) for k in ('comp', 'suff')}
            if m:
                out[sid] = m
        return out

    def score_row(self, row):
        fb, fb_m, _ = self.graphs(row)
        t0 = time.time()
        sc, checks = compute_test1000_row_scores(
            fb, fb_m, self.tokenizer, lam=self.args.lam, check_tol=self.args.exactness_tolerance
        )
        return dict(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            has_concepts=bool(fb.concepts),
            scores={k: v.tolist() for k, v in sc.items()},
            checks=checks,
            seconds=dict(scores=time.time() - t0),
        )

    def evaluate_row(self, set_name, row, rec):
        return self.evaluate(set_name, row, rec['scores'])

    def stage_sanity(self):
        rows = self.test_rows()[: self.args.sanity_rows]
        self.loop('sanity', rows, self.score_row, lambda row, rec: self.evaluate_row('sanity', row, rec), 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        cached = self.load_cached_metrics(rows)
        res = sanity_checks(recs, evs, cached)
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
        rows = self.test_rows()[: self.args.rows]
        from sfc_alti.imdb_compat import check_valid_alignment, protocol_header_lines
        align_info = check_valid_alignment(getattr(self.args, 'dataset', 'sst2'), T.BASE, rows)
        self.loop('evaluate', rows, self.score_row, lambda row, rec: self.evaluate_row('evaluate', row, rec), 'EVALUATE')
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        cached = self.load_cached_metrics(rows)
        S = summarize(recs, evs, cached)
        S.update(
            identity=self.id_hash,
            dataset=getattr(self.args, 'dataset', 'sst2'),
            protocol=align_info,
            token_lengths=[int(r['T']) for r in recs],
            rows=len(evs),
            written_unix=time.time(),
        )
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        hdr = '\n'.join(protocol_header_lines(
            getattr(self.args, 'dataset', 'sst2'), T.BASE, token_lengths=[int(r['T']) for r in recs], split_kind='test'
        ))
        (d / 'summary.md').write_text(hdr + '\n\n' + evaluate_markdown(S), encoding='utf-8')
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


def sanity_checks(recs, evs, cached):
    mx_fwd = max((r['checks']['max_fwd_err'] for r in recs), default=None)
    finite = all(r['checks']['finite'] for r in recs)
    evaluated = all(set(e['evaluation']['metrics']) == set(r['scores']) for r, e in zip(recs, evs))
    n_cached_m6 = sum(1 for r in recs if 'M6__concept' in cached.get(r['sample_id'], {}))
    n_cached_alti = sum(1 for r in recs if 'ALTI__concept' in cached.get(r['sample_id'], {}))
    n_cached_ig = sum(1 for r in recs if 'SFC_Concept_IG__concept' in cached.get(r['sample_id'], {}))
    table = [
        dict(check='forward value vs real BERT (max abs)', observed=mx_fwd, limit=TOL['max_fwd_err'],
             passed=mx_fwd is not None and mx_fwd <= TOL['max_fwd_err']),
        dict(check='finite', observed=finite, limit=True, passed=finite),
        dict(check='official evaluator on every row and method', observed=evaluated, limit=True, passed=evaluated),
        dict(check=f'cached baselines found (ALTI={n_cached_alti}, IG={n_cached_ig}, M6={n_cached_m6} / {len(recs)})',
             observed=(n_cached_m6 == len(recs) and n_cached_alti == len(recs) and n_cached_ig == len(recs)),
             limit=True,
             passed=(n_cached_m6 == len(recs) and n_cached_alti == len(recs) and n_cached_ig == len(recs))),
    ]
    return dict(table=table, passed=all(t['passed'] for t in table))


def sanity_markdown(res):
    L = [
        '# Experiment 1 — SST-2 test-1000 Main Evaluation: sanity checks',
        '',
        f"Rows: {len(res['rows'])} test rows.",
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


def _paired_diff(cs, a, b):
    if a not in cs or b not in cs:
        return None
    idx_b = {sid: i for i, sid in enumerate(cs[b]['ids'])}
    common = [(i, idx_b[sid]) for i, sid in enumerate(cs[a]['ids']) if sid in idx_b]
    if len(common) < 2:
        return None
    ia = [x[0] for x in common]
    ib = [x[1] for x in common]
    dc = D.boot(list(np.asarray(cs[a]['comp'])[ia] - np.asarray(cs[b]['comp'])[ib]))
    ds = D.boot(list(np.asarray(cs[a]['suff'])[ia] - np.asarray(cs[b]['suff'])[ib]))
    return dict(n=len(common), d_comp=dc, d_suff=ds)


def hypotheses(cs):
    tests = []
    for hid, a, b, desc in HYP:
        pd = _paired_diff(cs, a, b)
        if pd is None:
            raise ValueError(f'{hid}: {a} and {b} have fewer than 2 common rows')
        tests.append(dict(
            id=hid, a=a, b=b, desc=desc, n=pd['n'],
            d_comp=pd['d_comp'], d_suff=pd['d_suff'],
            p_comp=pd['d_comp']['p_greater'], p_suff=pd['d_suff']['p_less'],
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


def summarize(recs, evs, cached):
    cs = {}
    for r, e in zip(recs, evs):
        sid = r['sample_id']
        merged = dict(e['evaluation']['metrics'])
        for k, v in cached.get(sid, {}).items():
            if k not in merged:
                merged[k] = v
        for m, mv in merged.items():
            d = cs.setdefault(m, dict(ids=[], comp=[], suff=[]))
            d['ids'].append(sid)
            d['comp'].append(float(mv['comp']))
            d['suff'].append(float(mv['suff']))

    tests = hypotheses(cs)
    order = [
        'ALTI__concept',
        'SFC_Concept_IG__concept',
        'M5__concept',
        'M6__concept',
        'AttnLRP_full_mask__concept',
        'AsymAttnLRP_orth_stream_mask__concept',
        'M6_orth_zero__concept',
        'M6_orth_zero__margin',
    ]
    present = [m for m in order if m in cs] + sorted(m for m in cs if m not in order)
    refs = ['M6__concept', 'AttnLRP_full_mask__concept', 'ALTI__concept', 'SFC_Concept_IG__concept']
    table = {}
    for m in present:
        row = dict(n=len(cs[m]['ids']), comp=D.boot(cs[m]['comp']), suff=D.boot(cs[m]['suff']), vs={})
        for ref in refs:
            if ref != m and ref in cs:
                pd = _paired_diff(cs, m, ref)
                if pd is not None:
                    row['vs'][ref] = pd
        table[m] = row

    margin_vs_concept = _paired_diff(cs, 'M6_orth_zero__margin', 'M6_orth_zero__concept')
    wins = [t['id'] for t in tests if t['verdict'] == 'win']
    nxt = [f"Passed both Comp and Suff (Holm p<0.05): {wins}" if wins else "Review per-metric CIs and Holm p-values below"]
    return dict(hypotheses=tests, order=present, table=table, margin_vs_concept=margin_vs_concept, next=nxt)


def evaluate_markdown(S):
    L = [
        '# Experiment 1: SST-2 test-1000 Official Main Evaluation (Comp ↑ / Suff ↓)',
        '',
        f"Rows: {S['rows']}. Official ALTI physical deletion (1/5/10/20/50%). Paired bootstrap 95% CI (10,000 resamples).",
        '',
        '## 1. Pre-registered Hypotheses (Holm over 4 one-sided tests)',
        '',
        HYP_RULE,
        '',
        '| id | a vs b | N | ΔComp | p (Holm) | ΔSuff | p (Holm) | verdict |',
        '|---|---|---:|---|---:|---|---:|---|',
    ]
    for h in S['hypotheses']:
        L.append(
            f"| {h['id']} | {h['a']} vs {h['b']} | {h['n']} | {ci(h['d_comp'], 4)} | {h['p_comp_holm']:.4f} | "
            f"{ci(h['d_suff'], 4)} | {h['p_suff_holm']:.4f} | **{h['verdict']}** |"
        )
    L += [
        '',
        '## 2. Main Table (Aligned with Cached ALTI / SFC Concept IG / M6)',
        '',
        '| method | N | Comp ↑ | Suff ↓ | ΔComp vs M6 | ΔSuff vs M6 | ΔComp vs AttnLRP_full_mask | ΔSuff vs AttnLRP_full_mask |',
        '|---|---:|---|---|---|---|---|---|',
    ]
    for m in S['order']:
        r = S['table'][m]
        vm6 = r['vs'].get('M6__concept')
        vaf = r['vs'].get('AttnLRP_full_mask__concept')
        L.append(
            f"| {m} | {r['n']} | {ci(r['comp'], 4)} | {ci(r['suff'], 4)} | "
            f"{ci(vm6['d_comp'], 4) if vm6 else '—'} | {ci(vm6['d_suff'], 4) if vm6 else '—'} | "
            f"{ci(vaf['d_comp'], 4) if vaf else '—'} | {ci(vaf['d_suff'], 4) if vaf else '—'} |"
        )
    if S.get('margin_vs_concept'):
        mc = S['margin_vs_concept']
        L += [
            '',
            '## 3. Root Control: M6_orth_zero (margin vs concept)',
            '',
            f"- N={mc['n']}: ΔComp = {ci(mc['d_comp'], 4)}, ΔSuff = {ci(mc['d_suff'], 4)}",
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
    p.add_argument('--run-id', default='test1000_orth_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=1000)
    p.add_argument('--sanity-rows', type=int, default=10)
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
