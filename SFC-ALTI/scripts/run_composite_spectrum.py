#!/usr/bin/env python3
"""Experiment 2: Lightweight Real Composite Spectral Norm (Power Iteration) & Layerwise Grad Propagation.

Runs on the first 32 rows of SST-2 dev-128 (concept root, frozen attention).
Compares three strictly same-protocol chains:
  - Real_Frozen (gamma=1, frozen attention, no intermediate SAE truncation; same protocol as M5)
  - M6 (gamma=0, original SAE Jacobian J_l = D_A W_{e,A})
  - M6_orth (gamma=0, orthogonal projection P_A)

Outputs:
  1. True 12-layer composite operator spectral norm sigma_max(J_{11 -> 0}) via JVP/VJP power iteration
     (both full-sequence and [CLS]-output), contrasted with single-layer product upper bound.
  2. Layerwise (l = 11 -> 0) gradient L2 norms ([CLS] and content-token mean) and cosine similarity
     curves of M6 and M6_orth against Real_Frozen.

Stages (resumable; per-row caches):
  sanity    first --sanity-rows (10) dev rows -> sanity/passed.json + sanity_summary.md. STOP and review.
  evaluate  first --rows (32) dev rows -> evaluate/summary.md + summary.json + complete.json.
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
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import integrated_feature_path as IFP   # noqa: E402
from sfc_alti import orth_sae_attribution as OS       # noqa: E402
from sfc_alti import wrapup_experiments as WE         # noqa: E402

STAGES = ['sanity', 'evaluate']
MODES = ('Real_Frozen', 'M6', 'M6_orth')
LAM = 1e-6
TOL = dict(
    max_fwd_err=1e-3,
    power_iter_rel_change=5e-3,
    self_cos_err=1e-5,
)

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


class Runner(RS.Runner):
    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='composite_spectrum',
            **c,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            power_iters=a.power_iters,
            lam=a.lam,
            modes=MODES,
            tolerances=TOL,
            exactness_tolerance=a.exactness_tolerance,
        )

    def diag_comp_row(self, row):
        fb, _, _ = self.graphs(row)
        t0 = time.time()
        G = IFP.PointGates(fb, fb.x0[None])
        seed = 20261201 + (zlib.crc32(row['sample_id'].encode('utf-8')) % 100000)

        comp_full = {}
        comp_cls = {}
        max_rel_change = 0.0
        for m in MODES:
            r_full = WE.composite_spectral_norm_power_iter(
                fb, G, mode=m, n_iters=self.args.power_iters, cls_only=False,
                lam=self.args.lam, seed=seed, check_tol=self.args.exactness_tolerance,
            )
            r_cls = WE.composite_spectral_norm_power_iter(
                fb, G, mode=m, n_iters=self.args.power_iters, cls_only=True,
                lam=self.args.lam, seed=seed + 1, check_tol=self.args.exactness_tolerance,
            )
            comp_full[m] = r_full
            comp_cls[m] = r_cls
            max_rel_change = max(max_rel_change, r_full['rel_change'], r_cls['rel_change'])

        spec_ub = OS.sae_jacobian_spectrum(fb, lam=self.args.lam)
        grad_prop = WE.layerwise_grad_propagation(
            fb, G, root='concept', lam=self.args.lam, check_tol=self.args.exactness_tolerance
        )

        self_cos_err = max(
            abs(1.0 - lay['Real_Frozen_cos_all']) for lay in grad_prop['layers']
        )
        checks = dict(
            max_fwd_err=grad_prop['max_fwd_err'],
            power_iter_rel_change=max_rel_change,
            self_cos_err=self_cos_err,
            finite=bool(
                np.isfinite(grad_prop['max_fwd_err'])
                and all(np.isfinite(comp_full[m]['sigma_max']) and np.isfinite(comp_cls[m]['sigma_max']) for m in MODES)
            ),
        )
        return dict(
            sample_id=row['sample_id'],
            identity=self.id_hash,
            T=fb.T,
            composite_full=comp_full,
            composite_cls=comp_cls,
            upper_bound=dict(
                prod_smax_cls=spec_ub['prod_smax_cls'],
                prod_smax_content_mean=spec_ub['prod_smax_content_mean'],
                mean_token_prod_smax_content=spec_ub['mean_token_prod_smax_content'],
            ),
            grad_prop=dict(layers=grad_prop['layers'], x0=grad_prop['x0']),
            checks=checks,
            seconds=dict(diag=time.time() - t0),
        )

    def stage_sanity(self):
        rows = self.rows(self.args.sanity_rows)
        self.loop('sanity', rows, self.diag_comp_row, lambda r, rec: None, 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        res = sanity_checks(recs)
        res.update(
            identity=self.id_hash,
            rows=[r['sample_id'] for r in rows],
            written_unix=time.time(),
            seconds_per_row=float(np.mean([r['seconds']['diag'] for r in recs])),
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
        self.loop('evaluate', rows, self.diag_comp_row, lambda r, rec: None, 'EVALUATE')
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        S = summarize(recs)
        S.update(identity=self.id_hash, rows=len(recs), power_iters=self.args.power_iters, written_unix=time.time())
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(evaluate_markdown(S), encoding='utf-8')
        write_json(
            d / 'complete.json',
            dict(
                identity=self.id_hash,
                written_unix=time.time(),
                rows=len(recs),
                sigma_max_full_mean={m: S['composite_full'][m]['mean'] for m in MODES},
                sigma_max_cls_mean={m: S['composite_cls'][m]['mean'] for m in MODES},
            ),
        )
        say(f"EVALUATE complete on {len(recs)} rows")


def sanity_checks(recs):
    mx = lambda k: max((r['checks'][k] for r in recs if r['checks'].get(k) is not None), default=None)
    rows = [
        ('forward value vs real BERT (max abs)', mx('max_fwd_err'), TOL['max_fwd_err']),
        ('power iteration final rel change (max)', mx('power_iter_rel_change'), TOL['power_iter_rel_change']),
        ('Real_Frozen self-cosine error (max)', mx('self_cos_err'), TOL['self_cos_err']),
    ]
    table = [dict(check=c, observed=v, limit=lim, passed=v is not None and v <= lim) for c, v, lim in rows]
    finite = all(r['checks']['finite'] for r in recs)
    table.append(dict(check='finite', observed=finite, limit=True, passed=finite))
    return dict(table=table, passed=all(t['passed'] for t in table))


def sanity_markdown(res):
    L = [
        '# Experiment 2 — Composite Spectral Norm & Layerwise Grad Propagation: sanity checks',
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
    comp_full = {m: D.boot([r['composite_full'][m]['sigma_max'] for r in recs]) for m in MODES}
    comp_cls = {m: D.boot([r['composite_cls'][m]['sigma_max'] for r in recs]) for m in MODES}
    upper_bound = {
        k: D.boot([r['upper_bound'][k] for r in recs])
        for k in ('prod_smax_cls', 'prod_smax_content_mean', 'mean_token_prod_smax_content')
    }
    ratio_m6_vs_real_full = D.boot([
        r['composite_full']['M6']['sigma_max'] / max(1e-12, r['composite_full']['Real_Frozen']['sigma_max'])
        for r in recs
    ])
    ratio_orth_vs_real_full = D.boot([
        r['composite_full']['M6_orth']['sigma_max'] / max(1e-12, r['composite_full']['Real_Frozen']['sigma_max'])
        for r in recs
    ])

    L_num = len(recs[0]['grad_prop']['layers'])
    layers = []
    for l in range(L_num):
        row = dict(layer=l)
        for m in MODES:
            for field in ('cls_l2', 'content_l2', 'cos_cls', 'cos_content', 'cos_all'):
                k = f'{m}_{field}'
                row[k] = D.boot([r['grad_prop']['layers'][l][k] for r in recs])
        layers.append(row)

    x0 = {}
    for m in MODES:
        for field in ('cls_l2', 'content_l2', 'cos_cls', 'cos_content', 'cos_all'):
            k = f'{m}_{field}'
            x0[k] = D.boot([r['grad_prop']['x0'][k] for r in recs])

    return dict(
        composite_full=comp_full,
        composite_cls=comp_cls,
        upper_bound=upper_bound,
        ratio_m6_vs_real_full=ratio_m6_vs_real_full,
        ratio_orth_vs_real_full=ratio_orth_vs_real_full,
        layers=layers,
        x0=x0,
    )


def evaluate_markdown(S):
    L = [
        '# Experiment 2: True Composite Spectral Norm & Layerwise Gradient Propagation (dev-32)',
        '',
        f"Rows: {S['rows']} (SST-2 dev-128 first {S['rows']}); power iteration steps: {S['power_iters']}; concept root, frozen attention.",
        '',
        '## 1. True 12-Layer Composite Spectral Norm $\\sigma_{\\max}(\\mathcal{J}_{11\\to 0})$ vs Single-Layer Product Upper Bound',
        '',
        '| operator / chain | full-seq $\\sigma_{\\max}(\\mathcal{J}_{11\\to 0})$ [95% CI] | [CLS]-out $\\sigma_{\\max}(\\mathcal{J}_{11[\\text{CLS}]\\to 0})$ [95% CI] |',
        '|---|---|---|',
    ]
    for m in MODES:
        L.append(f"| {m} | {ci(S['composite_full'][m], 3)} | {ci(S['composite_cls'][m], 3)} |")
    L += [
        '',
        f"- Single-layer product upper bound $\\prod_l \\sigma_{{\\max}}(J_l)$ (CLS): {ci(S['upper_bound']['prod_smax_cls'], 2)}",
        f"- Single-layer product upper bound $\\prod_l \\bar\\sigma_{{\\max}}(J_l)$ (content mean): {ci(S['upper_bound']['prod_smax_content_mean'], 2)}",
        f"- Amplification ratio `M6 / Real_Frozen` (full-seq): {ci(S['ratio_m6_vs_real_full'], 3)}",
        f"- Ratio `M6_orth / Real_Frozen` (full-seq): {ci(S['ratio_orth_vs_real_full'], 3)}",
        '',
        '## 2. Layerwise Gradient L2 Norm ($l = 11 \\to 0$)',
        '',
        '| layer | Real_Frozen CLS | M6 CLS | M6_orth CLS | Real_Frozen content | M6 content | M6_orth content |',
        '|---|---|---|---|---|---|---|',
    ]
    for lay in reversed(S['layers']):
        L.append(
            f"| L{lay['layer']} | {ci(lay['Real_Frozen_cls_l2'], 3)} | {ci(lay['M6_cls_l2'], 3)} | {ci(lay['M6_orth_cls_l2'], 3)} | "
            f"{ci(lay['Real_Frozen_content_l2'], 3)} | {ci(lay['M6_content_l2'], 3)} | {ci(lay['M6_orth_content_l2'], 3)} |"
        )
    x0 = S['x0']
    L.append(
        f"| **x0** | {ci(x0['Real_Frozen_cls_l2'], 3)} | {ci(x0['M6_cls_l2'], 3)} | {ci(x0['M6_orth_cls_l2'], 3)} | "
        f"{ci(x0['Real_Frozen_content_l2'], 3)} | {ci(x0['M6_content_l2'], 3)} | {ci(x0['M6_orth_content_l2'], 3)} |"
    )
    L += [
        '',
        '## 3. Layerwise Cosine Similarity vs Same-Protocol `Real_Frozen` ($l = 11 \\to 0$)',
        '',
        '| layer | M6 cos (CLS) | M6_orth cos (CLS) | M6 cos (content) | M6_orth cos (content) | M6 cos (all) | M6_orth cos (all) |',
        '|---|---|---|---|---|---|---|',
    ]
    for lay in reversed(S['layers']):
        L.append(
            f"| L{lay['layer']} | {ci(lay['M6_cos_cls'], 3)} | {ci(lay['M6_orth_cos_cls'], 3)} | "
            f"{ci(lay['M6_cos_content'], 3)} | {ci(lay['M6_orth_cos_content'], 3)} | "
            f"{ci(lay['M6_cos_all'], 3)} | {ci(lay['M6_orth_cos_all'], 3)} |"
        )
    L.append(
        f"| **x0** | {ci(x0['M6_cos_cls'], 3)} | {ci(x0['M6_orth_cos_cls'], 3)} | "
        f"{ci(x0['M6_cos_content'], 3)} | {ci(x0['M6_orth_cos_content'], 3)} | "
        f"{ci(x0['M6_cos_all'], 3)} | {ci(x0['M6_orth_cos_all'], 3)} |"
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
    p.add_argument('--run-id', default='composite_spectrum_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=32)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--power-iters', type=int, default=25)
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
