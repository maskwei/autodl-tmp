#!/usr/bin/env python3
"""Supplementary Experiment A: Causal Circuit (Attention-Edge) Localization Benchmark on SST-2 test-256.

Reuses the exact same 256 SST-2 test rows as qk_shuffled_v1 (via qk_shuffled_v1/sampled_rows.json).
Compares 5 attention-edge localization methods (unified concept root, PAD edges strictly filtered):
  1. OP_SAE_OV     : M6_orth (frozen attention + P_A), L = (dR/dP) * P
  2. SAE_Vanilla   : M6 (frozen attention + native D_A W_{e,A}), L = (dR/dP) * P
  3. BERT_Frozen   : M5 (frozen attention + gamma=1, no intermediate SAE), L = (dR/dP) * P
  4. AttnLRP_NoSAE : AttnLRP_full (gamma=1 + half_rule), L = (dR/dP) * P via P.retain_grad()
  5. Raw_Attn      : clean attention weights P (gradient-free lower bound)

Fair Causal Evaluation (Edge Knockout on real nonlinear BERT, K in {1, 5, 10, 20}):
  Knocks out each method's Top-K positive edges (L > 0) before real softmax (-inf), with explicit
  NaN protection when an entire valid query row is exhausted (post-softmax row -> 0.0, logged).
  Reports causal impact (Delta R_concept, |Delta R_concept|, Delta R_margin, flip_rate), semantic
  purity ([SEP]/[CLS]/content shares), and paired Bootstrap 95% CI + Holm-corrected p-values.

Stages (resumable; per-row caches):
  sanity    first --sanity-rows (10) test rows -> sanity/passed.json + sanity_summary.md. STOP and review.
  evaluate  all --rows (256) test rows -> evaluate/summary.md + summary.json + complete.json.
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np                                          # noqa: E402
import run_deletion_split as RS                             # noqa: E402
import run_qk_diagnostic as D                               # noqa: E402
import run_token_test1000 as T                              # noqa: E402
from sfc_alti.io_utils import read_json, write_json         # noqa: E402
from sfc_alti import edge_localization_and_dyn_ablation as EL  # noqa: E402

STAGES = ['sanity', 'evaluate']
KS = (1, 5, 10, 20)
METHODS = EL.EDGE_METHODS
CONTRASTS = (
    ('OP_SAE_OV_vs_SAE_Vanilla', 'OP_SAE_OV', 'SAE_Vanilla'),
    ('OP_SAE_OV_vs_BERT_Frozen', 'OP_SAE_OV', 'BERT_Frozen'),
    ('OP_SAE_OV_vs_AttnLRP_NoSAE', 'OP_SAE_OV', 'AttnLRP_NoSAE'),
    ('OP_SAE_OV_vs_Raw_Attn', 'OP_SAE_OV', 'Raw_Attn'),
)
SAMPLE_SEED = 20261201
TOL = dict(max_fwd_err=1e-3, zero_ko_err=1e-5)
ALPHA = 0.05

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


class Runner(RS.Runner):
    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='edge_localization_benchmark',
            **c,
            shuffled_run=a.shuffled_run,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            sample_seed=a.sample_seed,
            lam=a.lam,
            ks=KS,
            methods=METHODS,
            tolerances=TOL,
            exactness_tolerance=a.exactness_tolerance,
        )

    def sampled_test_rows(self):
        """Strictly reuse qk_shuffled_v1/sampled_rows.json indices if present; verify identical sample_ids."""
        all_rows = T.Runner.test_rows(self)
        shuf_p = self.set_dir / 'token_sources' / self.args.shuffled_run / 'sampled_rows.json'
        if shuf_p.exists():
            meta = read_json(shuf_p)
            indices = [int(i) for i in meta['indices']]
            chosen = [all_rows[i] for i in indices]
            if [r['sample_id'] for r in chosen] != meta['sample_ids']:
                raise RuntimeError(f'sample_ids mismatch against {shuf_p}')
            source_note = str(shuf_p)
        else:
            n = min(int(self.args.rows), len(all_rows))
            rng = np.random.default_rng(int(self.args.sample_seed))
            indices = sorted(int(i) for i in rng.choice(len(all_rows), size=n, replace=False))
            chosen = [all_rows[i] for i in indices]
            source_note = f'deterministic_seed_{self.args.sample_seed}'

        out_p = self.out / 'sampled_rows.json'
        if not out_p.exists():
            write_json(
                out_p,
                dict(
                    identity=self.id_hash,
                    source=source_note,
                    n_sampled=len(chosen),
                    indices=indices,
                    sample_ids=[r['sample_id'] for r in chosen],
                    original_indices=[r['original_index'] for r in chosen],
                ),
            )
        return chosen

    def bench_row(self, row):
        fb, _, _ = self.graphs(row)
        t0 = time.time()
        if not fb.concepts:
            return dict(
                sample_id=row['sample_id'],
                original_index=row['original_index'],
                identity=self.id_hash,
                T=fb.T,
                skipped_no_concepts=True,
                checks=dict(max_fwd_err=0.0, zero_ko_err=0.0, finite=True),
                seconds=dict(bench=time.time() - t0),
            )
        res = EL.evaluate_edge_localization_row(
            fb,
            ks=KS,
            lam=self.args.lam,
            pad_token_id=self.tokenizer.pad_token_id,
            check_tol=self.args.exactness_tolerance,
            include_l1_subset=True,
        )
        res.update(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            skipped_no_concepts=False,
            seconds=dict(bench=time.time() - t0),
        )
        return res

    def stage_sanity(self):
        rows = self.sampled_test_rows()[: self.args.sanity_rows]
        self.loop('sanity', rows, self.bench_row, lambda r, rec: None, 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        shuf_exists = (self.set_dir / 'token_sources' / self.args.shuffled_run / 'sampled_rows.json').exists()
        res = sanity_checks(recs, shuf_exists=shuf_exists)
        res.update(
            identity=self.id_hash,
            rows=[r['sample_id'] for r in rows],
            written_unix=time.time(),
            seconds_per_row=float(np.mean([r['seconds']['bench'] for r in recs])),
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
        rows = self.sampled_test_rows()[: self.args.rows]
        self.loop('evaluate', rows, self.bench_row, lambda r, rec: None, 'EVALUATE')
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
                n_active_rows=S['n_active_rows'],
                verdicts={k: v['verdict'] for k, v in S['scopes']['all_layers']['contrasts'].items()},
            ),
        )
        say(f"EVALUATE complete on {S['n_active_rows']} active rows")


def sanity_checks(recs, shuf_exists=True):
    mx = lambda k: max((r['checks'][k] for r in recs if r['checks'].get(k) is not None), default=None)
    table = [
        dict(check='forward value vs real BERT across all 5 methods (max abs)', observed=mx('max_fwd_err'),
             limit=TOL['max_fwd_err'], passed=mx('max_fwd_err') is not None and mx('max_fwd_err') <= TOL['max_fwd_err']),
        dict(check='K=0 Edge Knockout vs real BERT (max abs)', observed=mx('zero_ko_err'),
             limit=TOL['zero_ko_err'], passed=mx('zero_ko_err') is not None and mx('zero_ko_err') <= TOL['zero_ko_err']),
        dict(check='finite (zero NaN/Inf across all K and methods)', observed=all(r['checks']['finite'] for r in recs),
             limit=True, passed=all(r['checks']['finite'] for r in recs)),
    ]
    total_exhausted = sum(
        r['results']['all_layers'][m][str(K)]['row_exhausted_count']
        for r in recs if not r.get('skipped_no_concepts')
        for m in METHODS for K in KS
    )
    return dict(
        table=table,
        passed=all(t['passed'] for t in table),
        shuf_sampled_rows_aligned=shuf_exists,
        total_row_exhausted_events=int(total_exhausted),
    )


def sanity_markdown(res):
    L = [
        '# Experiment A — Attention-Edge Localization Benchmark: sanity checks',
        '',
        f"Rows: {len(res['rows'])} test rows (aligned with `qk_shuffled_v1/sampled_rows.json`: {res['shuf_sampled_rows_aligned']}).",
        '',
        '| check | observed | limit | passed |',
        '|---|---|---|---|',
    ]
    for t in res['table']:
        v = t['observed']
        L.append(f"| {t['check']} | {v if isinstance(v, bool) else sci(v)} | {t['limit']} | {'yes' if t['passed'] else 'NO'} |")
    L += [
        '',
        f"- Total `row_exhausted_count` events protected during sanity: `{res['total_row_exhausted_events']}`",
        f"- **Sanity passed: {res['passed']}**",
        f"- Time per row: {res['seconds_per_row']:.2f} s.",
        '',
        'STOP: review before running --stage evaluate.',
    ]
    return '\n'.join(L) + '\n'


def _summarize_scope(active, scope_name):
    by_k = {}
    contrast_items = []
    for K in KS:
        kk = str(K)
        m_stats = {}
        for m in METHODS:
            vals = [r['results'][scope_name][m][kk] for r in active]
            m_stats[m] = dict(
                delta_concept=D.boot([v['delta_concept'] for v in vals]),
                abs_delta_concept=D.boot([v['abs_delta_concept'] for v in vals]),
                delta_margin=D.boot([v['delta_margin'] for v in vals]),
                abs_delta_margin=D.boot([v['abs_delta_margin'] for v in vals]),
                pred_flip=D.boot([v['pred_flip'] for v in vals]),
                row_exhausted_total=int(sum(v['row_exhausted_count'] for v in vals)),
                q_sep=D.boot([v['pos_stats']['q_sep'] for v in vals]),
                q_cls=D.boot([v['pos_stats']['q_cls'] for v in vals]),
                q_content=D.boot([v['pos_stats']['q_content'] for v in vals]),
                k_sep=D.boot([v['pos_stats']['k_sep'] for v in vals]),
                k_cls=D.boot([v['pos_stats']['k_cls'] for v in vals]),
                k_content=D.boot([v['pos_stats']['k_content'] for v in vals]),
            )
        by_k[kk] = m_stats

        for cname, a, b in CONTRASTS:
            va = [r['results'][scope_name][a][kk] for r in active]
            vb = [r['results'][scope_name][b][kk] for r in active]
            d_dc = D.boot([x['delta_concept'] - y['delta_concept'] for x, y in zip(va, vb)])
            d_abs_dc = D.boot([x['abs_delta_concept'] - y['abs_delta_concept'] for x, y in zip(va, vb)])
            d_abs_dm = D.boot([x['abs_delta_margin'] - y['abs_delta_margin'] for x, y in zip(va, vb)])
            d_flip = D.boot([x['pred_flip'] - y['pred_flip'] for x, y in zip(va, vb)])
            d_ksep = D.boot([x['pos_stats']['k_sep'] - y['pos_stats']['k_sep'] for x, y in zip(va, vb)])
            # One-sided test: OP_SAE_OV causes larger |Delta R_concept| than baseline b
            # Also track two-sided direction for transparent reporting
            contrast_items.append(dict(
                key=f'K={K}__{cname}',
                K=K,
                contrast=cname,
                a=a,
                b=b,
                diff_dc=d_dc,
                diff_abs_dc=d_abs_dc,
                diff_abs_dm=d_abs_dm,
                diff_flip=d_flip,
                diff_ksep=d_ksep,
                p_greater=d_abs_dc['p_greater'],
                p_less=d_abs_dc['p_less'],
            ))

    adj_gt = T.holm([c['p_greater'] for c in contrast_items]) if contrast_items else []
    adj_lt = T.holm([c['p_less'] for c in contrast_items]) if contrast_items else []
    contrasts = {}
    for c, pgt, plt in zip(contrast_items, adj_gt, adj_lt):
        c['p_holm_greater'] = pgt
        c['p_holm_less'] = plt
        if pgt < ALPHA:
            c['verdict'] = f"{c['a']} > {c['b']} (sig)"
        elif plt < ALPHA:
            c['verdict'] = f"{c['a']} < {c['b']} (worse)"
        else:
            c['verdict'] = 'no difference'
        contrasts[c['key']] = c

    return dict(by_k=by_k, contrasts=contrasts)


def summarize(recs):
    active = [r for r in recs if not r.get('skipped_no_concepts')]
    scopes = {}
    for sc in ('all_layers', 'l1_plus'):
        if active and sc in active[0]['results']:
            scopes[sc] = _summarize_scope(active, sc)
    return dict(n_active_rows=len(active), scopes=scopes)


def _scope_markdown(title, sc_data):
    L = [
        f'## {title}',
        '',
        '### Causal Knockout Impact & Attention-Sink Contamination (`[SEP]` share)',
        '',
        '| K | method | $\\Delta R_{\\text{concept}}$ | $|\\Delta R_{\\text{concept}}|$ ↑ | $\\Delta R_{\\text{margin}}$ | flip rate ↑ | q `[SEP]` ↓ | k `[SEP]` ↓ | k content ↑ | exhausted |',
        '|---|---|---|---|---|---|---|---|---|---:|',
    ]
    for K in KS:
        kk = str(K)
        for m in METHODS:
            x = sc_data['by_k'][kk][m]
            lbl = f'**{m}**' if m == 'OP_SAE_OV' else m
            L.append(
                f"| K={K} | {lbl} | {ci(x['delta_concept'], 4)} | {ci(x['abs_delta_concept'], 4)} | "
                f"{ci(x['delta_margin'], 4)} | {ci(x['pred_flip'], 4)} | "
                f"{ci(x['q_sep'], 3)} | {ci(x['k_sep'], 3)} | {ci(x['k_content'], 3)} | {x['row_exhausted_total']} |"
            )
    L += [
        '',
        '### Paired Bootstrap Contrasts (Holm over 16 tests on $|\\Delta R_{\\text{concept}}|$)',
        '',
        '| contrast | $\\Delta(|\\Delta R_{\\text{concept}}|)$ | $\\Delta(\\Delta R_{\\text{concept}})$ | $\\Delta(|\\Delta R_{\\text{margin}}|)$ | $\\Delta(\\text{k [SEP]})$ | $p_{\\text{Holm}}$ (>) | $p_{\\text{Holm}}$ (<) | verdict |',
        '|---|---|---|---|---|---:|---:|---|',
    ]
    for k, c in sc_data['contrasts'].items():
        L.append(
            f"| {k} | {ci(c['diff_abs_dc'], 4)} | {ci(c['diff_dc'], 4)} | {ci(c['diff_abs_dm'], 4)} | "
            f"{ci(c['diff_ksep'], 3)} | {c['p_holm_greater']:.4f} | {c['p_holm_less']:.4f} | **{c['verdict']}** |"
        )
    L.append('')
    return L


def evaluate_markdown(S):
    L = [
        '# Experiment A: Attention-Edge Causal Localization Benchmark (SST-2 test-256)',
        '',
        f"Active rows: {S['n_active_rows']} / {S['rows']} (exact same SST-2 test-256 subsample as `qk_shuffled_v1`).",
        'Fair real-model Edge Knockout: pre-softmax `-inf` on Top-K positive edges ($L > 0$), OV paths untouched, NaN-protected.',
        '',
    ]
    if 'all_layers' in S['scopes']:
        L += _scope_markdown('1. Primary Scope: All 12 Layers (`l = 0..11`)', S['scopes']['all_layers'])
    if 'l1_plus' in S['scopes']:
        L += _scope_markdown('2. Stage-2 Aligned Scope: Layers `l = 1..11`', S['scopes']['l1_plus'])
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='qk_diag_v1')
    p.add_argument('--shuffled-run', default='qk_shuffled_v1')
    p.add_argument('--run-id', default='edge_loc_bench_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--sample-seed', type=int, default=SAMPLE_SEED)
    p.add_argument('--lam', type=float, default=1e-6)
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
