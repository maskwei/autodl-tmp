#!/usr/bin/env python3
"""Two-stage QK Feature Interaction Attribution & QK-only Causal Intervention (Kamath et al., 2025).

Runs on GLUE SST-2 VALIDATION development rows (first 128 rows).
  Stage 1: M6_orth per-head / per-edge OV loadings (positive supporting edges, PAD filtered, token-type stats)
  Stage 2: Exact bilinear QK feature-pair decomposition C_ij (raw & row-centered scores, zero bias leakage)
  Stage 3: Real-model QK-only causal intervention on single edge (K=1) and cumulative Top-K edges (K=1, 5, 10)
           vs matched random feature-pair controls.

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
from sfc_alti import qk_feature_interactions as QFI   # noqa: E402

STAGES = ['sanity', 'evaluate']
KS = (1, 5, 10)
TOL = dict(
    stage1_fwd_err=1e-3,
    stage2_x_recon_err=1e-4,
    stage2_raw_decomp_err=1e-4,
    stage2_centered_decomp_err=1e-4,
    stage2_c_sum_err=1e-4,
    stage3_zero_delta_err=1e-5,
    stage3_non_target_row_err=1e-6,
)
ALPHA = .05

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


class Runner(RS.Runner):
    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='qk_feature_interactions',
            **c,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            lam=a.lam,
            top_edges=a.top_edges,
            top_heads=a.top_heads,
            top_pairs=a.top_pairs,
            ks=list(KS),
            n_rand=a.n_rand,
            tolerances=TOL,
        )

    def qfi_row(self, row):
        fb, _, batch = self.graphs(row)
        t0 = time.time()
        seed = 20261201 + abs(hash(row['sample_id'])) % 100000
        if not fb.concepts:
            return dict(
                sample_id=row['sample_id'],
                identity=self.id_hash,
                T=fb.T,
                skipped_no_concepts=True,
                checks=dict(
                    stage1_fwd_err=0.,
                    stage2_x_recon_err=0.,
                    stage2_raw_decomp_err=0.,
                    stage2_centered_decomp_err=0.,
                    stage2_c_sum_err=0.,
                    stage3_zero_delta_err=0.,
                    stage3_non_target_row_err=0.,
                    finite=True,
                ),
                seconds=dict(analysis=time.time() - t0),
            )
        res = QFI.row_analysis(
            fb,
            root='concept',
            lam=self.args.lam,
            top_edges=self.args.top_edges,
            top_heads=self.args.top_heads,
            top_pairs=self.args.top_pairs,
            ks=KS,
            n_rand=self.args.n_rand,
            pad_token_id=self.tokenizer.pad_token_id,
            seed=seed,
        )
        res.update(
            sample_id=row['sample_id'],
            identity=self.id_hash,
            T=fb.T,
            tokens=self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist()),
            skipped_no_concepts=False,
            seconds=dict(analysis=time.time() - t0),
        )
        return res

    def stage_sanity(self):
        a = self.args
        rows = self.rows(a.sanity_rows)
        self.loop('sanity', rows, self.qfi_row, lambda row, rec: None, 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        res = sanity_checks(recs)
        res.update(
            identity=self.id_hash,
            rows=[r['sample_id'] for r in rows],
            written_unix=time.time(),
            seconds_per_row=float(np.mean([r['seconds']['analysis'] for r in recs])),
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
        self.loop('evaluate', rows, self.qfi_row, lambda row, rec: None, 'EVALUATE')
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        S = summarize(recs)
        S.update(identity=self.id_hash, rows=len(recs), written_unix=time.time())
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(evaluate_markdown(S), encoding='utf-8')
        write_json(
            d / 'complete.json',
            dict(
                identity=self.id_hash,
                written_unix=time.time(),
                verdicts={k: v['verdict'] for k, v in S['stage3_tests'].items()},
                n_active_rows=S['n_active_rows'],
            ),
        )
        say(f"EVALUATE complete: {[(k, v['verdict']) for k, v in S['stage3_tests'].items()]}")


def sanity_checks(recs):
    mx = lambda k: max((r['checks'][k] for r in recs if r['checks'].get(k) is not None), default=None)
    rows = [
        ('Stage 1 M6_orth forward vs real BERT (max abs)', mx('stage1_fwd_err'), TOL['stage1_fwd_err']),
        ('Stage 2 x_l = sum(v_tilde) + e_tilde + b_eff (max rel)', mx('stage2_x_recon_err'), TOL['stage2_x_recon_err']),
        ('Stage 2 raw s_h(q,k) decomp err (max abs)', mx('stage2_raw_decomp_err'), TOL['stage2_raw_decomp_err']),
        ('Stage 2 row-centered s_tilde decomp err (max abs)', mx('stage2_centered_decomp_err'), TOL['stage2_centered_decomp_err']),
        ('Stage 2 sum(C_ij) == ff err (max abs)', mx('stage2_c_sum_err'), TOL['stage2_c_sum_err']),
        ('Stage 3 zero-delta vs real BERT (max abs)', mx('stage3_zero_delta_err'), TOL['stage3_zero_delta_err']),
        ('Stage 3 non-target (h,q) rows untouched (max abs)', mx('stage3_non_target_row_err'), TOL['stage3_non_target_row_err']),
    ]
    table = [dict(check=c, observed=v, limit=lim, passed=v is not None and v <= lim) for c, v, lim in rows]
    finite = all(r['checks']['finite'] for r in recs)
    table.append(dict(check='finite', observed=finite, limit=True, passed=finite))
    return dict(table=table, passed=all(t['passed'] for t in table))


def sanity_markdown(res):
    L = [
        '# Two-Stage QK Feature Interactions (Kamath et al., 2025): sanity checks',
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
        f"Time per row: {res['seconds_per_row']:.2f} s.",
        '',
        'STOP: review before running --stage evaluate.',
    ]
    return '\n'.join(L) + '\n'


def summarize(recs):
    active = [r for r in recs if not r.get('skipped_no_concepts')]

    # Stage 1 position stats across rows
    pos_keys = ('q_cls', 'q_sep', 'q_content', 'k_cls', 'k_sep', 'k_content')
    stage1_pos = {k: D.boot([r['stage1']['pos_stats'][k] for r in active]) for k in pos_keys}

    # Stage 2 decomposition stats (per-row mean across Top-K edges)
    def _row_edge_mean(r, fn):
        vals = [fn(e) for e in r['stage2']['edges'] if fn(e) is not None]
        return float(np.mean(vals)) if vals else None

    s2_metrics = {
        'raw_ff_abs_share': lambda e: e['raw_shares']['ff_abs_share'],
        'raw_fe_ef_abs_share': lambda e: e['raw_shares']['fe_ef_abs_share'],
        'raw_fb_abs_share': lambda e: e['raw_shares']['fb_abs_share'],
        'raw_ee_res_abs_share': lambda e: e['raw_shares']['ee_res_abs_share'],
        'centered_ff_abs_share': lambda e: e['centered_shares']['ff_abs_share'],
        'centered_fe_ef_abs_share': lambda e: e['centered_shares']['fe_ef_abs_share'],
        'centered_fb_abs_share': lambda e: e['centered_shares']['fb_abs_share'],
        'centered_ee_res_abs_share': lambda e: e['centered_shares']['ee_res_abs_share'],
        'top10_pairs_over_abs_scentered': lambda e: (
            e['top10_sum'] / abs(e['s_centered_clean']) if abs(e['s_centered_clean']) > 1e-3 else None
        ),
        'n_pos_pairs': lambda e: float(e['n_pos_pairs']),
    }
    stage2_summary = {k: D.boot([_row_edge_mean(r, fn) for r in active]) for k, fn in s2_metrics.items()}

    # Stage 3 cumulative interventions (K = 1, 5, 10): Top pairs vs Random pairs
    stage3 = {}
    stage3_tests = {}
    p_vals = []
    k_order = [str(K) for K in KS]
    for ks_key in k_order:
        rr = [r['stage3']['cumulative'][ks_key] for r in active if ks_key in r['stage3']['cumulative']]
        if not rr:
            continue
        top_dp = D.boot([x['top']['mean_delta_p'] for x in rr])
        rand_dp = D.boot([x['rand']['mean_delta_p'] for x in rr])
        top_tv = D.boot([x['top']['mean_row_tv'] for x in rr])
        rand_tv = D.boot([x['rand']['mean_row_tv'] for x in rr])
        top_dc = D.boot([x['top']['delta_concept'] for x in rr])
        rand_dc = D.boot([x['rand']['delta_concept'] for x in rr])
        top_abs_dc = D.boot([x['top']['abs_delta_concept'] for x in rr])
        rand_abs_dc = D.boot([x['rand']['abs_delta_concept'] for x in rr])
        top_dm = D.boot([x['top']['delta_margin'] for x in rr])
        rand_dm = D.boot([x['rand']['delta_margin'] for x in rr])
        top_flip = D.boot([x['top']['pred_flip'] for x in rr])
        rand_flip = D.boot([x['rand']['pred_flip'] for x in rr])

        # Paired difference: Top-p should drop concept MORE (delta_concept_top < delta_concept_rand)
        # and cause larger |delta_concept| and row TV than random pairs.
        diff_dc = D.boot([x['top']['delta_concept'] - x['rand']['delta_concept'] for x in rr])
        diff_abs_dc = D.boot([x['top']['abs_delta_concept'] - x['rand']['abs_delta_concept'] for x in rr])
        diff_tv = D.boot([x['top']['mean_row_tv'] - x['rand']['mean_row_tv'] for x in rr])
        diff_dm = D.boot([x['top']['delta_margin'] - x['rand']['delta_margin'] for x in rr])

        stage3[ks_key] = dict(
            n=len(rr),
            top_dp=top_dp, rand_dp=rand_dp,
            top_tv=top_tv, rand_tv=rand_tv, diff_tv=diff_tv,
            top_dc=top_dc, rand_dc=rand_dc, diff_dc=diff_dc,
            top_abs_dc=top_abs_dc, rand_abs_dc=rand_abs_dc, diff_abs_dc=diff_abs_dc,
            top_dm=top_dm, rand_dm=rand_dm, diff_dm=diff_dm,
            top_flip=top_flip, rand_flip=rand_flip,
        )
        p_vals.append(diff_abs_dc['p_greater'])
        stage3_tests[f'K={ks_key}'] = dict(diff_abs_dc=diff_abs_dc, diff_dc=diff_dc, diff_tv=diff_tv)

    if p_vals:
        adj = T.holm(p_vals)
        for idx, ks_key in enumerate(stage3_tests):
            p_h = adj[idx]
            stage3_tests[ks_key]['p_holm'] = p_h
            stage3_tests[ks_key]['verdict'] = 'top > rand (significant)' if p_h < ALPHA else 'no difference'

    return dict(
        n_active_rows=len(active),
        stage1_pos=stage1_pos,
        stage2=stage2_summary,
        stage3=stage3,
        stage3_tests=stage3_tests,
    )


def evaluate_markdown(S):
    L = [
        '# Two-Stage QK Feature Interactions & QK-only Causal Intervention (dev rows)',
        '',
        f"Active rows: {S['n_active_rows']} / {S['rows']}.",
        '',
        '## 1. Stage 1: Top-K Positive M6_orth Edge Position Distribution (l >= 1, PAD filtered)',
        '',
        '| endpoint | [CLS] share [95% CI] | [SEP] share [95% CI] | content share [95% CI] |',
        '|---|---|---|---|',
    ]
    sp = S['stage1_pos']
    L.append(f"| query (`q_pos`) | {ci(sp['q_cls'], 3)} | {ci(sp['q_sep'], 3)} | {ci(sp['q_content'], 3)} |")
    L.append(f"| key (`k_pos`) | {ci(sp['k_cls'], 3)} | {ci(sp['k_sep'], 3)} | {ci(sp['k_content'], 3)} |")

    L += [
        '',
        '## 2. Stage 2: Exact Bilinear QK Decomposition (Raw $s_h$ vs Row-Centered $\\tilde{s}_h$)',
        '',
        '| component (abs share) | raw $s_h(q,k)$ [95% CI] | row-centered $\\tilde{s}_h(q,k)$ [95% CI] |',
        '|---|---|---|',
    ]
    s2 = S['stage2']
    L.append(f"| Feature-Feature ($C_{{ij}}$) | {ci(s2['raw_ff_abs_share'], 3)} | {ci(s2['centered_ff_abs_share'], 3)} |")
    L.append(f"| Feature-Error + Error-Feature | {ci(s2['raw_fe_ef_abs_share'], 3)} | {ci(s2['centered_fe_ef_abs_share'], 3)} |")
    L.append(f"| Feature-Bias + Bias-Feature | {ci(s2['raw_fb_abs_share'], 3)} | {ci(s2['centered_fb_abs_share'], 3)} |")
    L.append(f"| Error-Error + Bias Residual | {ci(s2['raw_ee_res_abs_share'], 3)} | {ci(s2['centered_ee_res_abs_share'], 3)} |")
    L += [
        '',
        f"- Mean positive feature pairs per edge (`C_ij > 0`): {ci(s2['n_pos_pairs'], 1)}",
        f"- Top-10 positive pairs sum / $|\\tilde{{s}}_h(q,k)|$: {ci(s2['top10_pairs_over_abs_scentered'], 3)}",
        '',
        '## 3. Stage 3: Cumulative QK-only Causal Intervention (Top-p Pairs vs Random Pairs)',
        '',
        '| K edges | mode | mean $\\Delta P$ | mean row TV | $\\Delta R_{\\text{concept}}$ | $|\\Delta R_{\\text{concept}}|$ | $\\Delta R_{\\text{margin}}$ | flip rate |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for K in KS:
        ks_key = str(K)
        if ks_key not in S['stage3']:
            continue
        x = S['stage3'][ks_key]
        L.append(
            f"| K={K} | **Top pairs** | {ci(x['top_dp'], 4)} | {ci(x['top_tv'], 4)} | "
            f"{ci(x['top_dc'], 4)} | {ci(x['top_abs_dc'], 4)} | {ci(x['top_dm'], 4)} | {ci(x['top_flip'], 4)} |"
        )
        L.append(
            f"| K={K} | Random pairs | {ci(x['rand_dp'], 4)} | {ci(x['rand_tv'], 4)} | "
            f"{ci(x['rand_dc'], 4)} | {ci(x['rand_abs_dc'], 4)} | {ci(x['rand_dm'], 4)} | {ci(x['rand_flip'], 4)} |"
        )

    L += [
        '',
        '### Paired Causal Contrast (Top pairs − Random pairs, Holm over K)',
        '',
        '| K | $\\Delta(\\text{row TV})$ | $\\Delta(\\Delta R_{\\text{concept}})$ | $\\Delta(|\\Delta R_{\\text{concept}}|)$ | p (Holm) | verdict |',
        '|---|---|---|---|---|---|',
    ]
    for ks_key, t in S['stage3_tests'].items():
        L.append(
            f"| {ks_key} | {ci(t['diff_tv'], 4)} | {ci(t['diff_dc'], 4)} | "
            f"{ci(t['diff_abs_dc'], 4)} | {t['p_holm']:.4f} | **{t['verdict']}** |"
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
    p.add_argument('--run-id', default='qk_feat_inter_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--lam', type=float, default=1e-6)
    p.add_argument('--top-edges', type=int, default=10)
    p.add_argument('--top-heads', type=int, default=5)
    p.add_argument('--top-pairs', type=int, default=10)
    p.add_argument('--n-rand', type=int, default=5)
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
