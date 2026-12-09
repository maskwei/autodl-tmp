#!/usr/bin/env python3
"""SST-2 test-1000 Single-Token Deletion Fidelity (NAE / Spearman rho / Mag Ratio) across all methods.

Evaluates on GLUE SST-2 test first --rows (1000) rows (aligned with test1000_orth_v1 & ALTI baseline):
  Ground truth per row (both `concept` and `margin` roots, or subset via --roots):
    - E_del:  real BERT physical single-token deletion (GR.deletion_effects)
    - E_mask: real BERT same-length key-masked single-token deletion (DS.run)

  Methods (11 method variants, computed cleanly on-the-fly with zero external cache dependency):
    - M5                           (gamma=1.0, frozen attn, zero baseline)
    - M6                           (gamma=0.0, frozen attn, zero baseline)
    - M6_orth_zero                 (P_A, frozen attn, zero baseline)
    - M6_orth_mask                 (P_A, frozen attn, [MASK] baseline)
    - AttnLRP_feat_mask            (gamma=0.0, AttnLRP half_rule, [MASK] baseline)
    - AttnLRP_full_mask            (gamma=1.0, AttnLRP half_rule, [MASK] baseline)
    - AttnLRP_orth_zero            (P_A, AttnLRP half_rule, zero baseline)
    - AttnLRP_orth_mask            (P_A, AttnLRP half_rule, [MASK] baseline)
    - AsymAttnLRP_stream_mask      (gamma_ov=0.0, gamma_qk=1.0, [MASK] baseline)
    - AsymAttnLRP_orth_stream_zero (P_A OV + gamma_qk=1.0 QK, zero baseline)
    - AsymAttnLRP_orth_stream_mask (P_A OV + gamma_qk=1.0 QK, [MASK] baseline)

Performance optimizations (100% compatible with existing cached identity.json & rows/):
  - Guards OMP_NUM_THREADS=1 / MKL_NUM_THREADS=1 before torch/numpy import to prevent OpenMP lock thrashing.
  - Precomputes & caches each layer's (D_a, K_mat) ONCE per row (12 solves instead of 72) using GPU float64 solve
    with automatic CPU fallback.
  - Supports multi-process sharding (--num-shards N --shard-idx i) + final aggregation (--summarize-only).

Stages (resumable; per-row caches):
  sanity    first --sanity-rows (10) test rows -> sanity/passed.json + sanity_summary.md.
  evaluate  all --rows (1000) test rows -> evaluate/summary.md + summary.json + complete.json.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time
import traceback

# Must be set before importing numpy / torch to avoid OpenMP thread spin-lock thrashing on tiny 64x64 solves.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import run_deletion_split as RS                       # noqa: E402
import run_qk_diagnostic as D                         # noqa: E402
import run_token_test1000 as T                        # noqa: E402
from sfc_alti.io_utils import read_json, write_json   # noqa: E402
from sfc_alti import asym_attnlrp as AA               # noqa: E402
from sfc_alti import deletion_split as DS             # noqa: E402
from sfc_alti import gate_restoration as GR           # noqa: E402
from sfc_alti import integrated_feature_path as IFP   # noqa: E402
from sfc_alti import literature_qk as LQ              # noqa: E402
from sfc_alti import orth_sae_attribution as OS       # noqa: E402

STAGES = ['sanity', 'evaluate']
ROOTS = ('concept', 'margin')
LAM = 1e-6
NOISE = D.NOISE
TOL = dict(max_fwd_err=1e-3)

METHOD_ORDER = (
    'M5',
    'M6',
    'M6_orth_zero',
    'M6_orth_mask',
    'AttnLRP_feat_mask',
    'AttnLRP_full_mask',
    'AttnLRP_orth_zero',
    'AttnLRP_orth_mask',
    'AsymAttnLRP_stream_mask',
    'AsymAttnLRP_orth_stream_zero',
    'AsymAttnLRP_orth_stream_mask',
)

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


def _solve_k_mat_fast(D_a, lam=LAM, use_gpu=True):
    """Solve K = (D_a^T D_a + lam I)^{-1} D_a^T in float64 on GPU (if available) with safe CPU fallback."""
    if use_gpu and D_a.is_cuda:
        try:
            D64 = D_a.detach().double()
            k = D64.shape[-1]
            eye = torch.eye(k, dtype=torch.float64, device=D64.device)
            gram = D64.transpose(-1, -2) @ D64 + float(lam) * eye
            K64 = torch.linalg.solve(gram, D64.transpose(-1, -2))
            return K64.to(dtype=D_a.dtype)
        except RuntimeError:
            # Fallback if deterministic algorithms forbid CUDA linalg.solve on this PyTorch build
            pass
    return OS.orth_solve_projection_matrix(D_a, lam=lam)


@contextmanager
def cached_orth_splice(fb, fb_alias=None, lam=LAM, use_gpu=True):
    """Precompute per-layer (D_a, K_mat) once for the clean row and reuse across all orth chains/roots."""
    cache = {}
    with torch.no_grad():
        for l in range(fb.L):
            D_a, _ = OS._active_da_wa(fb, l, fb.h[l])
            K_mat = _solve_k_mat_fast(D_a, lam=lam, use_gpu=use_gpu)
            cache[l] = (D_a.detach(), K_mat.detach())

    orig_fn = OS.orth_splice

    def _fast_orth_splice(fb_, l, h, lam=LAM):
        if (fb_ is fb or (fb_alias is not None and fb_ is fb_alias)) and l in cache:
            D_a, K_mat = cache[l]
            if h.ndim == 3 and D_a.ndim == 3:
                D_b = D_a.unsqueeze(0)
                K_b = K_mat.unsqueeze(0)
            else:
                D_b = D_a
                K_b = K_mat
            proj = (D_b @ (K_b @ h.unsqueeze(-1))).squeeze(-1)
            return proj + (h - proj).detach()
        return orig_fn(fb_, l, h, lam=lam)

    OS.orth_splice = _fast_orth_splice
    try:
        yield cache
    finally:
        OS.orth_splice = orig_fn


def compute_mask_deletion_effects(fb, chunk=32):
    """Real effect of masking key i (-inf) in every layer (same-length deletion): R(x) - R(mask key i)."""
    T_len = fb.T
    with torch.no_grad():
        ref = GR.real_values(fb, fb.x0[None])
    roots = [r for r in ROOTS if r in ref]
    out = {r: torch.zeros(T_len, dtype=torch.float64) for r in roots}
    qs = list(range(1, T_len - 1))
    modes = [DS.LIVE] * fb.L
    for i in range(0, len(qs), chunk):
        part = qs[i:i + chunk]
        n = len(part)
        X_rep = fb.x0[None].repeat(n, 1, 1)
        keys = torch.tensor(part, dtype=torch.long, device=fb.x0.device)
        with torch.no_grad():
            v = DS.run(fb, X_rep, modes, keys=keys)
        for r in roots:
            out[r][part] = (ref[r][0] - v[r]).double().cpu()
    return out, {r: float(ref[r][0]) for r in roots}


def compute_test1000_nae_row(fb, fb_m, tokenizer, lam=LAM, check_tol=1e-4, chunk=32, roots=ROOTS, use_gpu_solve=True):
    """Compute all 11 method scores + E_del / E_mask ground truth + per-row NAE/Spearman agreement."""
    scores = {}
    grad_l2 = {}
    max_fwd_err = 0.0
    active_roots = tuple(r for r in ROOTS if r in roots)

    # 1. Ground-truth single-token deletion effects (both roots in one batched pass each)
    e_del = GR.deletion_effects(fb, chunk=chunk)
    e_mask, root_vals = compute_mask_deletion_effects(fb, chunk=chunk)

    # 2. Method token scores
    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    G_c1 = IFP.PointGates(fb, fb.x0[None]) if 'concept' in active_roots and fb.concepts else None
    G_m1 = IFP.PointGates(fb_m, fb_m.x0[None]) if 'margin' in active_roots else None

    T_len = fb.T
    c_sl = slice(1, T_len - 1) if T_len > 2 else slice(0, T_len)

    # (chain_name, fn, emit_zero, emit_mask, zero_name_override)
    chains = [
        ('M5', lambda ff, GG, XX, root: IFP.frozen_root(ff, GG, XX, gamma=1.0, root=root, check_tol=check_tol), True, False, 'M5'),
        ('M6', lambda ff, GG, XX, root: IFP.frozen_root(ff, GG, XX, gamma=0.0, root=root, check_tol=check_tol), True, False, 'M6'),
        ('M6_orth', lambda ff, GG, XX, root: OS.m6_orth_chain_root(ff, GG, XX, root=root, lam=lam), True, True, 'M6_orth_zero'),
        ('AttnLRP_feat', lambda ff, GG, XX, root: LQ.attnlrp_chain_root(ff, GG, XX, gamma=0.0, root=root, check_tol=check_tol), False, True, None),
        ('AttnLRP_full', lambda ff, GG, XX, root: LQ.attnlrp_chain_root(ff, GG, XX, gamma=1.0, root=root, check_tol=check_tol), False, True, None),
        ('AttnLRP_orth', lambda ff, GG, XX, root: OS.attnlrp_orth_chain_root(ff, GG, XX, root=root, lam=lam), True, True, 'AttnLRP_orth_zero'),
        ('AsymAttnLRP_stream', lambda ff, GG, XX, root: AA.asym_stream_chain_root(ff, GG, XX, gamma_ov=0.0, gamma_qk=1.0, root=root, check_tol=check_tol), False, True, None),
        ('AsymAttnLRP_orth_stream', lambda ff, GG, XX, root: OS.asym_orth_stream_chain_root(ff, GG, XX, root=root, lam=lam), True, True, 'AsymAttnLRP_orth_stream_zero'),
    ]

    with cached_orth_splice(fb, fb_alias=fb_m, lam=lam, use_gpu=use_gpu_solve):
        for r, f, G1 in (('concept', fb, G_c1), ('margin', fb_m, G_m1)):
            if r not in active_roots or G1 is None:
                continue
            ref_val = root_vals[r]
            for cname, cfn, emit_zero, emit_mask, zname in chains:
                R1, g1 = OS._grad_x(cfn, f, G1, f.x0[None], r)
                max_fwd_err = max(max_fwd_err, abs(float(R1[0]) - ref_val))
                grad_l2[f'{cname}__{r}'] = float(g1[0, c_sl].norm(dim=-1).mean())
                if emit_zero:
                    scores[f'{zname}__{r}'] = LQ._zero_special((f.x0 * g1[0]).sum(-1))
                if emit_mask:
                    scores[f'{cname}_mask__{r}'] = LQ._zero_special((dx_mask * g1[0]).sum(-1))

    # 3. Compute per-row agreement (NAE, Spearman rho, magnitude ratio, sign)
    metrics = {}
    for r in active_roots:
        if r not in e_del:
            continue
        floor = NOISE * max(1.0, abs(root_vals[r]))
        ed = e_del[r].numpy()
        em = e_mask[r].numpy()
        rmap = {}
        for m in METHOD_ORDER:
            key = f'{m}__{r}'
            if key not in scores:
                continue
            arr = scores[key].numpy()
            ag_del = GR.agreement(arr, ed, floor)
            ag_msk = GR.agreement(arr, em, floor)
            rmap[m] = dict(
                del_nae=ag_del['nae'],
                del_rho=ag_del['spearman'],
                del_mag=ag_del['mag'],
                del_sign=ag_del['sign'],
                mask_nae=ag_msk['nae'],
                mask_rho=ag_msk['spearman'],
                mask_mag=ag_msk['mag'],
                mask_sign=ag_msk['sign'],
            )
        metrics[r] = rmap

    checks = dict(
        max_fwd_err=max_fwd_err,
        finite=all(bool(torch.isfinite(v).all()) for v in scores.values()),
        e_del_finite=all(bool(torch.isfinite(v).all()) for v in e_del.values()),
        e_mask_finite=all(bool(torch.isfinite(v).all()) for v in e_mask.values()),
    )
    return dict(
        root_values=root_vals,
        grad_l2=grad_l2,
        metrics=metrics,
        checks=checks,
    )


class Runner(RS.Runner):
    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='test1000_nae',
            **c,
            dataset=a.dataset,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            lam=a.lam,
            methods=METHOD_ORDER,
            tolerances=TOL,
            exactness_tolerance=a.exactness_tolerance,
            splice_tol=a.splice_tol,
        )

    def test_rows(self):
        return T.Runner.test_rows(self)

    def _active_roots(self):
        raw = getattr(self.args, 'roots', 'concept,margin')
        parts = tuple(x.strip() for x in raw.split(',') if x.strip())
        for p in parts:
            if p not in ROOTS:
                raise ValueError(f'unknown root {p!r}; expected subset of {ROOTS}')
        return parts

    def nae_row(self, row):
        fb, fb_m, _ = self.graphs(row)
        t0 = time.time()
        res = compute_test1000_nae_row(
            fb,
            fb_m,
            self.tokenizer,
            lam=self.args.lam,
            check_tol=self.args.splice_tol,
            chunk=self.args.chunk,
            roots=self._active_roots(),
            use_gpu_solve=not getattr(self.args, 'cpu_solve', False),
        )
        res.update(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            has_concepts=bool(fb.concepts),
            seconds=dict(nae=time.time() - t0),
        )
        return res

    def _shard_loop(self, set_name, rows, tag, shard_idx, num_shards):
        """Race-free loop for sharded execution: writes per-shard progress file, shared per-row record.json."""
        prog_name = f'progress_{set_name}_shard{shard_idx}of{num_shards}.json'
        for n, row in enumerate(rows, 1):
            p = self.out / set_name / 'rows' / rid(row) / 'record.json'
            t0 = time.time()
            try:
                if p.exists():
                    rec = read_json(p)
                    if rec['identity'] != self.id_hash:
                        raise ValueError(f'cache from another identity: {p}')
                else:
                    rec = self.nae_row(row)
                    write_json(p, rec)
            except Exception:
                write_json(
                    self.out / 'logs' / f'failure_{set_name}_{rid(row)}.json',
                    dict(sample_id=row['sample_id'], traceback=traceback.format_exc()),
                )
                raise
            write_json(self.out / prog_name, dict(completed=n, expected=len(rows), last=row['sample_id']))
            say(f"{tag}[{shard_idx}/{num_shards}] {n}/{len(rows)} {row['sample_id']} {time.time() - t0:.2f}s")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def stage_sanity(self):
        rows = self.test_rows()[: self.args.sanity_rows]
        self.loop('sanity', rows, self.nae_row, lambda r, rec: None, 'SANITY')
        recs = [read_json(self.out / 'sanity' / 'rows' / rid(r) / 'record.json') for r in rows]
        res = sanity_checks(recs)
        res.update(
            identity=self.id_hash,
            rows=[r['sample_id'] for r in rows],
            written_unix=time.time(),
            seconds_per_row=float(np.mean([r['seconds']['nae'] for r in recs])),
            preview=summarize(recs),
        )
        d = self.out / 'sanity'
        write_json(d / 'summary.json', res)
        (d / 'sanity_summary.md').write_text(sanity_markdown(res), encoding='utf-8')
        if res['passed']:
            write_json(d / 'passed.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f"SANITY {'PASSED' if res['passed'] else 'FAILED'} ({res['seconds_per_row']:.2f} s/row): review sanity/sanity_summary.md before evaluate")
        if not res['passed']:
            raise SystemExit('Sanity checks failed; see sanity/sanity_summary.md')

    def stage_evaluate(self):
        self.require('sanity')
        rows = self.test_rows()[: self.args.rows]
        from sfc_alti.imdb_compat import check_valid_alignment, protocol_header_lines
        align_info = check_valid_alignment(getattr(self.args, 'dataset', 'sst2'), T.BASE, rows)

        num_shards = int(getattr(self.args, 'num_shards', 1))
        shard_idx = int(getattr(self.args, 'shard_idx', 0))
        summarize_only = bool(getattr(self.args, 'summarize_only', False))

        if not summarize_only:
            if num_shards > 1:
                if not (0 <= shard_idx < num_shards):
                    raise ValueError(f'--shard-idx {shard_idx} must be in [0, {num_shards})')
                shard_rows = [r for idx, r in enumerate(rows) if idx % num_shards == shard_idx]
                self._shard_loop('evaluate', shard_rows, 'EVALUATE', shard_idx, num_shards)
                say(f'Shard {shard_idx}/{num_shards} complete ({len(shard_rows)} rows). Run --summarize-only after all shards finish.')
                return
            self.loop('evaluate', rows, self.nae_row, lambda r, rec: None, 'EVALUATE')

        missing = [r['sample_id'] for r in rows if not (self.out / 'evaluate' / 'rows' / rid(r) / 'record.json').exists()]
        if missing:
            raise SystemExit(f'{len(missing)}/{len(rows)} rows missing before summary (first: {missing[0]})')

        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        S = summarize(recs)
        S.update(
            identity=self.id_hash,
            dataset=getattr(self.args, 'dataset', 'sst2'),
            protocol=align_info,
            token_lengths=[int(r['T']) for r in recs],
            rows=len(recs),
            seconds_per_row=float(np.mean([r['seconds']['nae'] for r in recs])),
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
                rows=len(recs),
                concept_n=S['roots'].get('concept', {}).get('n_rows', 0),
                margin_n=S['roots'].get('margin', {}).get('n_rows', 0),
            ),
        )
        say(f"EVALUATE complete on {len(recs)} rows ({S['seconds_per_row']:.2f} s/row)")


def _boot_nonnull(vals):
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return D.boot(clean)


def sanity_checks(recs):
    mx = max((r['checks']['max_fwd_err'] for r in recs), default=None)
    table = [
        dict(check='forward value vs real BERT (max abs)', observed=mx, limit=TOL['max_fwd_err'], passed=mx is not None and mx <= TOL['max_fwd_err']),
        dict(check='all method scores finite', observed=all(r['checks']['finite'] for r in recs), limit=True, passed=all(r['checks']['finite'] for r in recs)),
        dict(check='E_del effects finite', observed=all(r['checks']['e_del_finite'] for r in recs), limit=True, passed=all(r['checks']['e_del_finite'] for r in recs)),
        dict(check='E_mask effects finite', observed=all(r['checks']['e_mask_finite'] for r in recs), limit=True, passed=all(r['checks']['e_mask_finite'] for r in recs)),
    ]
    return dict(table=table, passed=all(t['passed'] for t in table))


def summarize(recs):
    out_roots = {}
    for root in ROOTS:
        rr = [r for r in recs if root in r.get('metrics', {})]
        if not rr:
            continue
        methods_out = {}
        for m in METHOD_ORDER:
            m_recs = [r['metrics'][root][m] for r in rr if m in r['metrics'][root]]
            if not m_recs:
                continue
            methods_out[m] = dict(
                n_del_nae=sum(1 for x in m_recs if x['del_nae'] is not None),
                n_del_rho=sum(1 for x in m_recs if x['del_rho'] is not None),
                del_nae=_boot_nonnull([x['del_nae'] for x in m_recs]),
                del_rho=_boot_nonnull([x['del_rho'] for x in m_recs]),
                del_mag=_boot_nonnull([x['del_mag'] for x in m_recs]),
                mask_nae=_boot_nonnull([x['mask_nae'] for x in m_recs]),
                mask_rho=_boot_nonnull([x['mask_rho'] for x in m_recs]),
                mask_mag=_boot_nonnull([x['mask_mag'] for x in m_recs]),
            )
        out_roots[root] = dict(n_rows=len(rr), methods=methods_out)

    gkeys = sorted({k for r in recs for k in r.get('grad_l2', {})})
    grad_l2 = {k: _boot_nonnull([r['grad_l2'][k] for r in recs if k in r.get('grad_l2', {})]) for k in gkeys}
    return dict(roots=out_roots, grad_l2=grad_l2)


def _fmt_ci(stat, nd=3):
    return ci(stat, nd) if stat is not None else '—'


def sanity_markdown(res):
    L = [
        '# SST-2 test-1000 Single-Token Deletion Fidelity (NAE): sanity checks',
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
        f"Time per row: {res['seconds_per_row']:.2f} s.",
    ]
    if 'concept' in res.get('preview', {}).get('roots', {}):
        L += [
            '',
            '## Preview on sanity rows (concept root)',
            '',
            '| method | NAE vs E_del ↓ | ρ vs E_del ↑ | NAE vs E_mask ↓ | ρ vs E_mask ↑ |',
            '|---|---|---|---|---|',
        ]
        for m in METHOD_ORDER:
            d = res['preview']['roots']['concept']['methods'].get(m)
            if d:
                L.append(
                    f"| {m} | {_fmt_ci(d['del_nae'], 3)} | {_fmt_ci(d['del_rho'], 3)} | "
                    f"{_fmt_ci(d['mask_nae'], 3)} | {_fmt_ci(d['mask_rho'], 3)} |"
                )
    L += ['', 'STOP: review before running --stage evaluate.']
    return '\n'.join(L) + '\n'


def evaluate_markdown(S):
    L = [
        f"# SST-2 test-{S['rows']} Single-Token Deletion Fidelity (NAE / Spearman ρ)",
        '',
        f"Rows: {S['rows']} test rows. Paired bootstrap 95% CI (10,000 resamples). Time per row: {S.get('seconds_per_row', 0.0):.2f} s.",
    ]
    for root in ROOTS:
        if root not in S['roots']:
            continue
        rr = S['roots'][root]
        L += [
            '',
            f"## Single-token deletion fidelity — {root} root (N={rr['n_rows']})",
            '',
            '| method | N (NAE) | NAE vs E_del ↓ | ρ vs E_del ↑ | NAE vs E_mask ↓ | ρ vs E_mask ↑ | Mag ratio (E_del) |',
            '|---|---:|---|---|---|---|---|',
        ]
        for m in METHOD_ORDER:
            d = rr['methods'].get(m)
            if not d:
                continue
            L.append(
                f"| {m} | {d['n_del_nae']} | {_fmt_ci(d['del_nae'], 3)} | {_fmt_ci(d['del_rho'], 3)} | "
                f"{_fmt_ci(d['mask_nae'], 3)} | {_fmt_ci(d['mask_rho'], 3)} | {_fmt_ci(d['del_mag'], 3)} |"
            )

    if S.get('grad_l2'):
        L += [
            '',
            '## Input-gradient L2 norm (content tokens mean)',
            '',
            '| chain__root | ||grad_x0||_2 mean [95% CI] |',
            '|---|---|',
        ]
        for k, v in S['grad_l2'].items():
            L.append(f'| {k} | {_fmt_ci(v, 3)} |')
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2', 'imdb'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='qk_diag_v1')
    p.add_argument('--run-id', default='test1000_nae_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=1000)
    p.add_argument('--sanity-rows', type=int, default=10)
    p.add_argument('--lam', type=float, default=LAM)
    p.add_argument('--chunk', type=int, default=32)
    p.add_argument('--roots', default='concept,margin', help='Comma-separated roots to compute (concept, margin)')
    p.add_argument('--num-shards', type=int, default=1, help='Total parallel shards for evaluate stage')
    p.add_argument('--shard-idx', type=int, default=0, help='0-based shard index when --num-shards > 1')
    p.add_argument('--summarize-only', action='store_true', help='Skip compute and summarize all cached evaluate rows')
    p.add_argument('--cpu-solve', action='store_true', help='Force CPU float64 solve instead of GPU float64 solve')
    p.add_argument('--exactness-tolerance', type=float, default=1e-4)
    p.add_argument('--splice-tol', type=float, default=1e-2,
                   help='float32 冻结点拼接一致性断言的容差（仅调试守卫；正式保真度由 sanity 的 '
                        'max_fwd_err <= 1e-3 单独门控，实测单行最坏约 7.5e-04）')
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
