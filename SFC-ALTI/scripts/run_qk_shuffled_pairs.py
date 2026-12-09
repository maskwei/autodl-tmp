#!/usr/bin/env python3
"""Experiment 4: QK Feature-Pair Shuffled-Pairs Causal Control on SST-2 test-1000 subsample (N=256).

Extends Stage 3 of sfc_alti/qk_feature_interactions.py with a three-arm QK-only causal intervention
(OV paths untouched; only pre-softmax scores intervened on K in {1, 5, 10} Top-K M6_orth edges):
  1. Top-k Original : subtract sum_{m=1}^{10} C_{i_m, j_m}
  2. Top-k Shuffled : preserve exact same Top-10 query multiset {i_m} and key multiset {j_m},
                      randomly permute pairing pi (minimizing original-pair overlap, N_SHUFFLE=5)
  3. Random-k       : sample 10 active feature pairs uniformly (N_RAND=5)

Stages (resumable; per-row caches):
  sanity    first --sanity-rows (10) sampled test rows -> sanity/passed.json + sanity_summary.md.
  evaluate  all --rows (256) sampled test rows -> evaluate/summary.md + summary.json + complete.json.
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

import numpy as np                                    # noqa: E402
import run_deletion_split as RS                       # noqa: E402
import run_qk_diagnostic as D                         # noqa: E402
import run_token_test1000 as T                        # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import qk_feature_interactions as QFI   # noqa: E402

STAGES = ['sanity', 'evaluate']
KS = (1, 5, 10)
SAMPLE_SEED = 20261201
TOL = dict(
    stage1_fwd_err=1e-3,
    stage2_x_recon_err=1e-4,
    stage2_raw_decomp_err=1e-4,
    stage2_centered_decomp_err=1e-4,
    stage2_c_sum_err=1e-4,
    stage3_zero_delta_err=1e-5,
    stage3_non_target_row_err=1e-6,
)
ALPHA = 0.05

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


class Runner(RS.Runner):
    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='qk_shuffled_pairs',
            **c,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            sample_seed=a.sample_seed,
            lam=a.lam,
            top_edges=a.top_edges,
            top_heads=a.top_heads,
            top_pairs=a.top_pairs,
            ks=KS,
            n_shuffle=a.n_shuffle,
            n_rand=a.n_rand,
            tolerances=TOL,
        )

    def sampled_test_rows(self):
        """Fixed-seed subsample of --rows from SST-2 test-1000, persisted to sampled_rows.json."""
        all_rows = T.Runner.test_rows(self)
        n = min(int(self.args.rows), len(all_rows))
        rng = np.random.default_rng(int(self.args.sample_seed))
        pick = sorted(int(i) for i in rng.choice(len(all_rows), size=n, replace=False))
        chosen = [all_rows[i] for i in pick]
        p = self.out / 'sampled_rows.json'
        if not p.exists():
            write_json(
                p,
                dict(
                    identity=self.id_hash,
                    sample_seed=int(self.args.sample_seed),
                    total_test_rows=len(all_rows),
                    n_sampled=len(chosen),
                    indices=pick,
                    sample_ids=[r['sample_id'] for r in chosen],
                    original_indices=[r['original_index'] for r in chosen],
                ),
            )
        return chosen

    def shuffled_row(self, row):
        fb, _, batch = self.graphs(row)
        t0 = time.time()
        seed = 20261201 + (zlib.crc32(row['sample_id'].encode('utf-8')) % 100000)
        if not fb.concepts:
            return dict(
                sample_id=row['sample_id'],
                original_index=row['original_index'],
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
        res = QFI.row_analysis_shuffled(
            fb,
            root='concept',
            lam=self.args.lam,
            top_edges=self.args.top_edges,
            top_heads=self.args.top_heads,
            top_pairs=self.args.top_pairs,
            ks=KS,
            n_shuffle=self.args.n_shuffle,
            n_rand=self.args.n_rand,
            pad_token_id=self.tokenizer.pad_token_id,
            seed=seed,
        )
        res.update(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            tokens=self.tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist()),
            skipped_no_concepts=False,
            seconds=dict(analysis=time.time() - t0),
        )
        return res

    def stage_sanity(self):
        rows = self.sampled_test_rows()[: self.args.sanity_rows]
        self.loop('sanity', rows, self.shuffled_row, lambda r, rec: None, 'SANITY')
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
        rows = self.sampled_test_rows()
        self.loop('evaluate', rows, self.shuffled_row, lambda r, rec: None, 'EVALUATE')
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        S = summarize(recs)
        S.update(
            identity=self.id_hash,
            rows=len(recs),
            sample_seed=self.args.sample_seed,
            written_unix=time.time(),
        )
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(evaluate_markdown(S), encoding='utf-8')
        write_json(
            d / 'complete.json',
            dict(
                identity=self.id_hash,
                written_unix=time.time(),
                n_active_rows=S['n_active_rows'],
                verdicts={k: v['verdict'] for k, v in S['contrasts'].items()},
            ),
        )
        say(f"EVALUATE complete: {[(k, v['verdict']) for k, v in S['contrasts'].items()]}")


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
        '# Experiment 4 — QK Shuffled-Pairs Causal Control: sanity checks',
        '',
        f"Rows: {len(res['rows'])} sampled SST-2 test rows.",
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
    arms = ('top', 'shuffled', 'rand')
    metrics = ('mean_delta_s', 'mean_delta_p', 'mean_row_tv', 'delta_concept', 'abs_delta_concept', 'delta_margin', 'pred_flip')

    stage3 = {}
    contrast_items = []
    for K in KS:
        kk = str(K)
        sub = [r for r in active if kk in r['stage3']['cumulative']]
        if not sub:
            continue
        k_entry = dict(n=len(sub))
        for arm in arms:
            arm_dict = {m: D.boot([r['stage3']['cumulative'][kk][arm][m] for r in sub]) for m in metrics}
            rel_dm = []
            for r in sub:
                ref_m = r['stage3'].get('ref_margin')
                dm = r['stage3']['cumulative'][kk][arm]['delta_margin']
                if ref_m is not None and abs(float(ref_m)) > 1e-6 and dm is not None:
                    rel_dm.append(float(dm) / abs(float(ref_m)))
            arm_dict['rel_delta_margin'] = D.boot(rel_dm) if len(rel_dm) >= 2 else None
            k_entry[arm] = arm_dict
        k_entry['shuffle_overlap_rate'] = D.boot([r['stage3']['cumulative'][kk]['shuffled']['overlap_rate'] for r in sub])
        stage3[kk] = k_entry

        for ctrl_name, ctrl_arm in (('Original_vs_Shuffled', 'shuffled'), ('Original_vs_Random', 'rand')):
            diff_ds = D.boot([
                r['stage3']['cumulative'][kk]['top']['mean_delta_s'] - r['stage3']['cumulative'][kk][ctrl_arm]['mean_delta_s']
                for r in sub
            ])
            diff_tv = D.boot([
                r['stage3']['cumulative'][kk]['top']['mean_row_tv'] - r['stage3']['cumulative'][kk][ctrl_arm]['mean_row_tv']
                for r in sub
            ])
            diff_dc = D.boot([
                r['stage3']['cumulative'][kk]['top']['delta_concept'] - r['stage3']['cumulative'][kk][ctrl_arm]['delta_concept']
                for r in sub
            ])
            diff_abs_dc = D.boot([
                r['stage3']['cumulative'][kk]['top']['abs_delta_concept'] - r['stage3']['cumulative'][kk][ctrl_arm]['abs_delta_concept']
                for r in sub
            ])
            diff_dm = D.boot([
                r['stage3']['cumulative'][kk]['top']['delta_margin'] - r['stage3']['cumulative'][kk][ctrl_arm]['delta_margin']
                for r in sub
            ])
            contrast_items.append(dict(
                key=f'K={K}__{ctrl_name}',
                K=K,
                contrast=ctrl_name,
                diff_ds=diff_ds,
                diff_tv=diff_tv,
                diff_dc=diff_dc,
                diff_abs_dc=diff_abs_dc,
                diff_dm=diff_dm,
                p_raw=diff_abs_dc['p_greater'],
            ))

    adj = T.holm([c['p_raw'] for c in contrast_items]) if contrast_items else []
    contrasts = {}
    for c, pa in zip(contrast_items, adj):
        c['p_holm'] = pa
        c['verdict'] = 'significant (Original > ctrl)' if pa < ALPHA else 'no difference'
        contrasts[c['key']] = c

    return dict(n_active_rows=len(active), stage3=stage3, contrasts=contrasts)


def evaluate_markdown(S):
    L = [
        '# Experiment 4: QK Feature-Pair Shuffled-Pairs Causal Control (SST-2 test-256)',
        '',
        f"Active rows: {S['n_active_rows']} / {S['rows']} (subsample seed={S['sample_seed']}). OV paths untouched; pre-softmax QK-only intervention.",
        '',
        '## 1. Three-Arm Cumulative Causal Intervention (Original vs Shuffled vs Random)',
        '',
        '| K edges | arm | mean $\\Delta s$ | mean $\\Delta P$ | mean row TV | $\\Delta R_{\\text{concept}}$ | $|\\Delta R_{\\text{concept}}|$ | $\\Delta R_{\\text{margin}}$ | $\\Delta R_{\\text{margin}} / |R_{\\text{margin}}|$ | flip rate |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    arm_labels = [('top', '**Top-k Original**'), ('shuffled', 'Top-k Shuffled'), ('rand', 'Random-k')]
    for K in KS:
        kk = str(K)
        if kk not in S['stage3']:
            continue
        x = S['stage3'][kk]
        for arm, label in arm_labels:
            a = x[arm]
            L.append(
                f"| K={K} | {label} | {ci(a['mean_delta_s'], 3)} | {ci(a['mean_delta_p'], 4)} | "
                f"{ci(a['mean_row_tv'], 4)} | {ci(a['delta_concept'], 4)} | {ci(a['abs_delta_concept'], 4)} | "
                f"{ci(a['delta_margin'], 4)} | {ci(a.get('rel_delta_margin'), 4)} | {ci(a['pred_flip'], 4)} |"
            )
    L += [
        '',
        'Shuffled pair overlap rate with original pairs (lower = cleaner derangement):',
    ]
    for K in KS:
        kk = str(K)
        if kk in S['stage3']:
            L.append(f"- K={K}: {ci(S['stage3'][kk]['shuffle_overlap_rate'], 3)}")
    L += [
        '',
        '## 2. Paired Causal Contrasts (Holm over 6 one-sided tests on $|\\Delta R_{\\text{concept}}|$)',
        '',
        '| contrast | $\\Delta(\\text{row TV})$ | $\\Delta(\\Delta R_{\\text{concept}})$ | $\\Delta(|\\Delta R_{\\text{concept}}|)$ | $\\Delta(\\Delta R_{\\text{margin}})$ | p (Holm) | verdict |',
        '|---|---|---|---|---|---:|---|',
    ]
    for k, c in S['contrasts'].items():
        L.append(
            f"| {k} | {ci(c['diff_tv'], 4)} | {ci(c['diff_dc'], 4)} | {ci(c['diff_abs_dc'], 4)} | "
            f"{ci(c['diff_dm'], 4)} | {c['p_holm']:.4f} | **{c['verdict']}** |"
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
    p.add_argument('--run-id', default='qk_shuffled_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--sample-seed', type=int, default=SAMPLE_SEED)
    p.add_argument('--lam', type=float, default=1e-6)
    p.add_argument('--top-edges', type=int, default=10)
    p.add_argument('--top-heads', type=int, default=5)
    p.add_argument('--top-pairs', type=int, default=10)
    p.add_argument('--n-shuffle', type=int, default=5)
    p.add_argument('--n-rand', type=int, default=5)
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
