#!/usr/bin/env python3
"""E6: Runtime/VRAM Efficiency Benchmark & Ridge Lambda Sensitivity Sweep for OP-SAE.

Part 1 — Efficiency & Peak VRAM (N=--eff-rows, default 32, after --warmup-rows warmup):
  Benchmarks per-sample wall-clock latency (ms) and peak GPU memory (GB) for:
    - SAE-Vanilla     (M6, frozen attention + native D_A W_{e,A})
    - OP-SAE (OV)     (M6_orth, frozen attention + P_A)
    - OP-SAE (OV+QK)  (AsymAttnLRP_orth_stream_mask, OV P_A + decoupled full QK)
    - AttnLRP (No-SAE)(AttnLRP_full_mask, gamma=1 + half_rule)

Part 2 — Ridge Lambda Sensitivity Sweep (N=--rows, default 128 dev rows):
  Evaluates OP-SAE (OV) across lambda in {1e-6 (ref), 1e-4, 1e-3, 1e-2, 1e-1} on:
    - Official ALTI Comp ↑ / Suff ↓
    - Offline Spearman rho & NAE vs E_del (from --split-run, if available)
    - Causal Edge Localization (K=10 Delta R_concept & |Delta R_concept|, NaN-protected, on first --edge-rows)

Stages (resumable; per-row caches):
  sanity    --sanity-rows (default 4 or 10) -> sanity/passed.json + sanity_summary.md
  evaluate  full efficiency (32) + lambda sweep (128) -> evaluate/summary.md + summary.json + complete.json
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
import torch                                                # noqa: E402
import run_deletion_split as RS                             # noqa: E402
import run_qk_diagnostic as D                               # noqa: E402
import run_token_test1000 as T                              # noqa: E402
from sfc_alti.io_utils import read_json, write_json         # noqa: E402
from sfc_alti import gate_restoration as GR                 # noqa: E402
from sfc_alti import integrated_feature_path as IFP         # noqa: E402
from sfc_alti import literature_qk as LQ                    # noqa: E402
from sfc_alti import orth_sae_attribution as OS             # noqa: E402
from sfc_alti import edge_localization_and_dyn_ablation as EL  # noqa: E402
from sfc_alti import qk_feature_interactions as QFI         # noqa: E402
from sfc_alti.imdb_compat import activate_dataset, protocol_header_lines  # noqa: E402

STAGES = ['sanity', 'evaluate']
DEFAULT_LAMBDAS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
EFF_METHODS = ('SAE_Vanilla', 'OP_SAE_OV', 'OP_SAE_OV_QK', 'AttnLRP_NoSAE')
EFF_DISPLAY = {
    'SAE_Vanilla': 'SAE-Vanilla (`M6`)',
    'OP_SAE_OV': 'OP-SAE (OV) (`M6_orth`)',
    'OP_SAE_OV_QK': 'OP-SAE (OV+QK) (`AsymAttnLRP_orth_stream`)',
    'AttnLRP_NoSAE': 'AttnLRP (No-SAE) (`AttnLRP_full`)',
}
TOL = dict(max_fwd_err=1e-3)
NOISE = D.NOISE

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


def lam_key(lam):
    return f'lam_{lam:.0e}'.replace('-', 'm').replace('+', 'p')


def _sync_cuda(device):
    if device == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_row_efficiency(fb, tokenizer, lam=1e-6, check_tol=None):
    """Measure per-method wall-clock ms and peak GPU MB for one sample."""
    dev = 'cuda' if (fb.x0.device.type == 'cuda' and torch.cuda.is_available()) else 'cpu'
    G = IFP.PointGates(fb, fb.x0[None])
    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    root = 'concept' if fb.concepts else 'margin'

    def _run_m6():
        _, g = OS._grad_x(
            lambda ff, GG, XX, r: IFP.frozen_root(ff, GG, XX, gamma=0., root=r, check_tol=check_tol),
            fb, G, fb.x0[None], root,
        )
        return LQ._zero_special((fb.x0 * g[0]).sum(-1))

    def _run_op_ov():
        _, g = OS._grad_x(
            lambda ff, GG, XX, r: OS.m6_orth_chain_root(ff, GG, XX, root=r, lam=lam),
            fb, G, fb.x0[None], root,
        )
        return LQ._zero_special((fb.x0 * g[0]).sum(-1))

    def _run_op_ovqk():
        _, g = OS._grad_x(
            lambda ff, GG, XX, r: OS.asym_orth_stream_chain_root(ff, GG, XX, root=r, lam=lam),
            fb, G, fb.x0[None], root,
        )
        return LQ._zero_special((dx_mask * g[0]).sum(-1))

    def _run_attnlrp():
        _, g = OS._grad_x(
            lambda ff, GG, XX, r: LQ.attnlrp_chain_root(ff, GG, XX, gamma=1., root=r, check_tol=check_tol),
            fb, G, fb.x0[None], root,
        )
        return LQ._zero_special((dx_mask * g[0]).sum(-1))

    fns = {
        'SAE_Vanilla': _run_m6,
        'OP_SAE_OV': _run_op_ov,
        'OP_SAE_OV_QK': _run_op_ovqk,
        'AttnLRP_NoSAE': _run_attnlrp,
    }
    timings = {}
    for name in EFF_METHODS:
        if dev == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        sc = fns[name]()
        _sync_cuda(dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        peak_gb = float(torch.cuda.max_memory_allocated()) / (1024 ** 3) if dev == 'cuda' else 0.0
        timings[name] = dict(ms=float(dt_ms), peak_gb=peak_gb, finite=bool(torch.isfinite(sc).all()))
    return timings


def lambda_sweep_row(fb, lambdas, do_edge_loc=False, edge_k=10, pad_token_id=None):
    """Compute OP-SAE (OV) token scores (and optional K=10 edge knockout) across ridge lambdas."""
    if not fb.concepts:
        raise ValueError('concept root with at least one active concept required')
    G = IFP.PointGates(fb, fb.x0[None])
    with torch.no_grad():
        real_ref = GR.real_values(fb, fb.x0[None])
        ref_c = float(real_ref['concept'][0])
        ref_m = float(real_ref['margin'][0])

    scores = {}
    edge_loc = {}
    max_fwd_err = 0.0
    row_exhausted_total = 0
    all_finite = True
    vm = QFI._valid_mask(fb, pad_token_id=pad_token_id) if do_edge_loc else None

    for lam in lambdas:
        lk = lam_key(lam)
        R, g = OS._grad_x(
            lambda ff, GG, XX, r, _l=lam: OS.m6_orth_chain_root(ff, GG, XX, root=r, lam=_l),
            fb, G, fb.x0[None], 'concept',
        )
        max_fwd_err = max(max_fwd_err, abs(float(R[0]) - ref_c))
        sc = LQ._zero_special((fb.x0 * g[0]).sum(-1))
        if not bool(torch.isfinite(sc).all()):
            all_finite = False
        scores[lk] = sc

        if do_edge_loc:
            G_e = IFP.PointGates(fb, fb.x0[None])
            P_clean = [p.detach() for p in G_e.P]
            leaves = [p.clone().requires_grad_(True) for p in P_clean]
            G_e.P = leaves
            with torch.enable_grad():
                R_e = OS.m6_orth_chain_root(fb, G_e, fb.x0[None], root='concept', lam=lam)
                grads_e = torch.autograd.grad(R_e.sum(), leaves)
            valid_2d = (vm[:, None] & vm[None, :]).double()
            L_mat = torch.stack([(ge[0] * pe[0]).detach().double().cpu() for ge, pe in zip(grads_e, P_clean)], dim=0) * valid_2d[None, None]
            ranked = EL.rank_positive_edges(L_mat, fb.T, max_k=edge_k, min_layer=0)
            ko = EL.run_with_edge_knockout(fb, ranked[:edge_k], valid_mask=vm)
            dc = float(ko['concept'] - ref_c)
            dm = float(ko['margin'] - ref_m)
            row_exhausted_total += int(ko['row_exhausted_count'])
            if not (np.isfinite(dc) and np.isfinite(dm)):
                all_finite = False
            edge_loc[lk] = dict(
                delta_concept=dc,
                abs_delta_concept=abs(dc),
                delta_margin=dm,
                row_exhausted_count=int(ko['row_exhausted_count']),
            )

    checks = dict(
        max_fwd_err=max_fwd_err,
        row_exhausted_count=row_exhausted_total,
        finite=all_finite,
    )
    return scores, edge_loc, checks


class Runner(RS.Runner):
    def __init__(self, args, load=True):
        self.lambdas = tuple(float(x) for x in args.lambdas.split(',') if x.strip())
        super().__init__(args, load)
        self.split_dir = self.set_dir / 'token_sources' / args.split_run

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='efficiency_and_lambda',
            **c,
            split_run=a.split_run,
            rows=a.rows,
            eff_rows=a.eff_rows,
            edge_rows=a.edge_rows,
            sanity_rows=a.sanity_rows,
            lambdas=list(self.lambdas),
            edge_k=a.edge_k,
            tolerances=TOL,
            exactness_tolerance=a.exactness_tolerance,
        )

    def split_record(self, row):
        p = self.split_dir / 'split' / 'rows' / rid(row) / 'record.json'
        return read_json(p) if p.exists() else None

    def score_lambda_row(self, row, do_edge_loc=False):
        fb, _, _ = self.graphs(row)
        sp = self.split_record(row)
        t0 = time.time()
        sc, edge_loc, checks = lambda_sweep_row(
            fb, self.lambdas, do_edge_loc=do_edge_loc, edge_k=self.args.edge_k, pad_token_id=self.tokenizer.pad_token_id
        )
        offline = {}
        if sp is not None and 'concept' in sp.get('roots', {}):
            floor = NOISE * max(1.0, abs(float(sp['root_values']['concept'])))
            edel = np.asarray(sp['roots']['concept']['effects']['del'], float)
            for lk, vec in sc.items():
                ag = GR.agreement(vec.double().cpu().numpy(), edel, floor)
                offline[lk] = dict(rho=ag['spearman'], nae=ag['nae'])
        return dict(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            scores={k: v.tolist() for k, v in sc.items()},
            edge_loc=edge_loc,
            offline=offline,
            checks=checks,
            seconds=dict(scores=time.time() - t0),
        )

    def run_efficiency(self, rows, warmup=3):
        """Run warmup + timed efficiency benchmark on `rows`."""
        eff_rows = rows[: min(len(rows), self.args.eff_rows)]
        # Warmup
        for r in eff_rows[: min(warmup, len(eff_rows))]:
            fb, _, _ = self.graphs(r)
            benchmark_row_efficiency(fb, self.tokenizer, lam=1e-6, check_tol=self.args.exactness_tolerance)
        records = []
        for i, r in enumerate(eff_rows, 1):
            fb, _, _ = self.graphs(r)
            t = benchmark_row_efficiency(fb, self.tokenizer, lam=1e-6, check_tol=self.args.exactness_tolerance)
            records.append(dict(sample_id=r['sample_id'], T=fb.T, timings=t))
        return records

    def stage_sanity(self):
        rows = self.rows(self.args.sanity_rows)
        self.loop(
            'sanity',
            rows,
            lambda r: self.score_lambda_row(r, do_edge_loc=True),
            lambda r, rec: self.evaluate('sanity', r, rec['scores']),
            'SANITY',
        )
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        eff_recs = self.run_efficiency(rows, warmup=1)
        mx_fwd = max(r['checks']['max_fwd_err'] for r in recs)
        exh = sum(r['checks']['row_exhausted_count'] for r in recs)
        finite = all(r['checks']['finite'] for r in recs) and all(
            all(v['finite'] for v in er['timings'].values()) for er in eff_recs
        )
        evaluated = all(set(e['evaluation']['metrics']) == set(r['scores']) for r, e in zip(recs, evs))
        table = [
            dict(check='forward value vs real BERT (max abs)', observed=mx_fwd, limit=TOL['max_fwd_err'], passed=mx_fwd <= TOL['max_fwd_err']),
            dict(check='edge knockout row_exhausted_count', observed=exh, limit=0, passed=(exh == 0)),
            dict(check='finite (scores, edge_loc, efficiency)', observed=finite, limit=True, passed=finite),
            dict(check='official evaluator on every row and lambda', observed=evaluated, limit=True, passed=evaluated),
        ]
        res = dict(
            identity=self.id_hash,
            rows=[r['sample_id'] for r in rows],
            table=table,
            passed=all(t['passed'] for t in table),
            written_unix=time.time(),
        )
        d = self.out / 'sanity'
        write_json(d / 'summary.json', res)
        md = ['# E6 Efficiency & Lambda Sensitivity: sanity checks', '', f"Rows: {len(rows)}.", '', '| check | observed | limit | passed |', '|---|---|---|---|']
        for t in table:
            v = t['observed']
            md.append(f"| {t['check']} | {v if isinstance(v, (bool, int)) else sci(v)} | {t['limit']} | {'yes' if t['passed'] else 'NO'} |")
        md += ['', f"**Sanity passed: {res['passed']}**"]
        (d / 'sanity_summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
        if res['passed']:
            write_json(d / 'passed.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'}")
        if not res['passed']:
            raise SystemExit('E6 sanity failed')

    def stage_evaluate(self):
        self.require('sanity')
        rows = self.rows(self.args.rows)
        edge_ids = {r['sample_id'] for r in rows[: min(self.args.edge_rows, len(rows))]}
        self.loop(
            'evaluate',
            rows,
            lambda r: self.score_lambda_row(r, do_edge_loc=(r['sample_id'] in edge_ids)),
            lambda r, rec: self.evaluate('evaluate', r, rec['scores']),
            'EVALUATE',
        )
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        eff_path = self.out / 'evaluate' / 'efficiency_records.json'
        if eff_path.exists():
            eff_recs = read_json(eff_path)
        else:
            eff_recs = self.run_efficiency(rows, warmup=self.args.warmup_rows)
            write_json(eff_path, eff_recs)

        S = summarize(recs, evs, eff_recs, self.lambdas, self.args.edge_k)
        S.update(
            identity=self.id_hash,
            dataset=getattr(self.args, 'dataset', 'sst2'),
            rows=len(recs),
            eff_rows=len(eff_recs),
            edge_rows=len(edge_ids),
            written_unix=time.time(),
        )
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        hdr = '\n'.join(protocol_header_lines(
            getattr(self.args, 'dataset', 'sst2'),
            T.BASE,
            token_lengths=[int(r['T']) for r in recs],
            sample_ids_path=str(self.set_dir / 'token_sources' / self.args.dev_source_rows / 'rows.json'),
            split_kind='dev',
        ))
        (d / 'summary.md').write_text(hdr + '\n\n' + evaluate_markdown(S), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time(), rows=len(recs)))
        say(f"EVALUATE complete: {len(recs)} lambda rows, {len(eff_recs)} efficiency rows")


def summarize(recs, evs, eff_recs, lambdas, edge_k=10):
    eff_t = [int(r['T']) for r in eff_recs]
    eff_summary = {}
    for m in EFF_METHODS:
        ms = [r['timings'][m]['ms'] for r in eff_recs]
        gb = [r['timings'][m]['peak_gb'] for r in eff_recs]
        eff_summary[m] = dict(
            ms=D.boot(ms),
            peak_gb_mean=float(np.mean(gb)),
            peak_gb_max=float(np.max(gb)),
        )
    lam_summary = {}
    for lam in lambdas:
        lk = lam_key(lam)
        comps = [float(e['evaluation']['metrics'][lk]['comp']) for e in evs]
        suffs = [float(e['evaluation']['metrics'][lk]['suff']) for e in evs]
        rhos = [r['offline'][lk]['rho'] for r in recs if lk in r.get('offline', {}) and r['offline'][lk].get('rho') is not None]
        naes = [r['offline'][lk]['nae'] for r in recs if lk in r.get('offline', {}) and r['offline'][lk].get('nae') is not None]
        dcs = [r['edge_loc'][lk]['delta_concept'] for r in recs if lk in r.get('edge_loc', {})]
        adcs = [r['edge_loc'][lk]['abs_delta_concept'] for r in recs if lk in r.get('edge_loc', {})]
        exh = sum(r['edge_loc'][lk]['row_exhausted_count'] for r in recs if lk in r.get('edge_loc', {}))
        lam_summary[lk] = dict(
            lam=float(lam),
            n=len(comps),
            comp=D.boot(comps),
            suff=D.boot(suffs),
            rho=D.boot(rhos) if len(rhos) >= 2 else None,
            nae=D.boot(naes) if len(naes) >= 2 else None,
            edge_n=len(dcs),
            edge_delta_concept=D.boot(dcs) if len(dcs) >= 2 else None,
            edge_abs_delta_concept=D.boot(adcs) if len(adcs) >= 2 else None,
            row_exhausted_count=int(exh),
        )
    return dict(
        eff_token_len=dict(n=len(eff_t), mean=float(np.mean(eff_t)), median=float(np.median(eff_t)), max=int(max(eff_t))),
        efficiency=eff_summary,
        lambda_order=[lam_key(l) for l in lambdas],
        lambda_sweep=lam_summary,
        edge_k=int(edge_k),
        max_fwd_err=max(r['checks']['max_fwd_err'] for r in recs),
        row_exhausted_total=sum(r['checks']['row_exhausted_count'] for r in recs),
    )


def evaluate_markdown(S):
    et = S['eff_token_len']
    L = [
        '# E6: Efficiency / VRAM Overhead & Ridge $\\lambda$ Sensitivity Sweep',
        '',
        f"## 1. Per-Sample Runtime & Peak GPU Memory (`N={et['n']}`, mean token len `{et['mean']:.1f}`, median `{et['median']:.1f}`, max `{et['max']}`)",
        '',
        '| method | latency (ms / sample) [95% CI] | peak GPU VRAM mean (GB) | peak GPU VRAM max (GB) |',
        '|---|---|---:|---:|',
    ]
    for m in EFF_METHODS:
        x = S['efficiency'][m]
        L.append(f"| {EFF_DISPLAY[m]} | {ci(x['ms'], 1)} | {x['peak_gb_mean']:.3f} | {x['peak_gb_max']:.3f} |")
    L += [
        '',
        f"## 2. Ridge Regularization $\\lambda$ Sensitivity (`OP-SAE (OV)`, `N={S['rows']}` dev rows; Edge-Loc `K={S['edge_k']}` on `N={S['edge_rows']}` rows)",
        '',
        '| $\\lambda$ | Comp ↑ | Suff ↓ | $\\rho$ vs `E_del` ↑ | `NAE` vs `E_del` ↓ | Edge-Loc $\\Delta R_{\\text{concept}}$ | Edge-Loc $|\\Delta R_{\\text{concept}}|$ |',
        '|---|---|---|---|---|---|---|',
    ]
    for lk in S['lambda_order']:
        x = S['lambda_sweep'][lk]
        L.append(
            f"| `{x['lam']:.0e}` | {ci(x['comp'], 4)} | {ci(x['suff'], 4)} | "
            f"{ci(x['rho'], 3)} | {ci(x['nae'], 3)} | {ci(x['edge_delta_concept'], 4)} | {ci(x['edge_abs_delta_concept'], 4)} |"
        )
    L += [
        '',
        f"- Sanity: `max_fwd_err = {sci(S['max_fwd_err'])}`, `row_exhausted_total = {S['row_exhausted_total']}`.",
    ]
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='none')
    p.add_argument('--split-run', default='deletion_split_v1')
    p.add_argument('--run-id', default='efficiency_lambda_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
    p.add_argument('--eff-rows', type=int, default=32)
    p.add_argument('--warmup-rows', type=int, default=3)
    p.add_argument('--edge-rows', type=int, default=64)
    p.add_argument('--edge-k', type=int, default=10)
    p.add_argument('--sanity-rows', type=int, default=4)
    p.add_argument('--lambdas', default='1e-6,1e-4,1e-3,1e-2,1e-1')
    p.add_argument('--exactness-tolerance', type=float, default=1e-4)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    activate_dataset(args.dataset)
    runner = Runner(args)
    say(f'===== stage {args.stage} =====')
    began = time.time()
    getattr(runner, f'stage_{args.stage}')()
    say(f'stage {args.stage} done in {time.time() - began:.0f} s')


if __name__ == '__main__':
    main()
