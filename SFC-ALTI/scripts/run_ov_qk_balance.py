#!/usr/bin/env python3
"""Plan 1 (ov_qk_balance_v1): OV/QK dual-stream energy imbalance diagnosis & leak-free calibration.

Strictly restricted to SST-2 dev-128 (concept root; NEVER touches test-1000).
OV stream stays 100% inside the 12-layer active rank-64 SAE decoder subspace col(D_A)
(zero dense residual).

Phases:
  Step 0 (sanity)   : First --sanity-rows (10) dev rows. Verifies zero NaN/Inf, forward exactness,
                      and exact dual-leaf split identity max|(s_ov + s_qk) - s_total_orig| < 1e-5
                      for both OP-SAE (OV+QK) and AttnLRP (No-SAE). STOP and review before evaluate.
  Step 1-3 (evaluate): Full --rows (128) dev rows.
      - Phase 1  : OV/QK gradient & attribution energy shares, standalone stream Comp/Suff/rho/NAE,
                   and OP-SAE vs AttnLRP stream alignment (cosine & Spearman rho).
      - Phase 2A : Input-side dual-stream scale alignment s(beta) = beta * s_ov + s_qk with
                   principled anchors (beta_match_attnlrp, beta_match_del), fine grid
                   {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0}, and scale-preserving c(beta) check.
      - Phase 2B : Layerwise linear orthogonal gain alpha * P_A on OV stream for
                   alpha in {1.00, 1.08, 1.12, 1.16, 1.20}.
      - Phase 3  : Paired Bootstrap (10,000 resamples) 95% CI + Holm-corrected p-values vs
                   baseline OP-SAE (OV+QK) and reference AttnLRP (No-SAE).

Outputs: results/bert_topk/bert_sst2/<sae-set>/token_sources/<run-id>/  (default ov_qk_balance_v1)
"""
import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np                                          # noqa: E402
import run_deletion_split as RS                             # noqa: E402
import run_qk_diagnostic as D                               # noqa: E402
import run_token_test1000 as T                              # noqa: E402
import sfc_concept_ig_workflow as wf                        # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash  # noqa: E402
from sfc_alti import gate_restoration as GR                 # noqa: E402
from sfc_alti import ov_qk_balance as OB                    # noqa: E402

STAGES = ['sanity', 'evaluate']
LAM = 1e-6
ALPHAS = OB.DEFAULT_ALPHAS
BETAS = OB.DEFAULT_BETAS
NOISE = D.NOISE
ALPHA_SIG = 0.05
TOL = dict(max_fwd_err=1e-3, split_err=1e-5)

PHASE1_STREAMS = (
    ('op_sae_ov__concept', 'OP-SAE (OV+QK): s_ov'),
    ('op_sae_qk__concept', 'OP-SAE (OV+QK): s_qk'),
    ('op_sae_total__concept', 'OP-SAE (OV+QK): s_ov + s_qk'),
    ('attnlrp_ov__concept', 'AttnLRP (No-SAE): s_ov_ref'),
    ('attnlrp_qk__concept', 'AttnLRP (No-SAE): s_qk_ref'),
    ('attnlrp_total__concept', 'AttnLRP (No-SAE): s_ov_ref + s_qk_ref'),
)

say = RS.say
rid = RS.rid
ci = D.ci
fmt = D.fmt
sci = D.sci


def _assert_dev_only(rows):
    """Hard guardrail: forbid any test-set row from ever entering ov_qk_balance_v1."""
    bad = [r['sample_id'] for r in rows if not str(r.get('sample_id', '')).startswith('sst2:token_dev:')]
    if bad:
        raise RuntimeError(f'RED-LINE VIOLATION: non-dev sample_ids detected: {bad[:5]}')


def _metric_key_for_beta(beta):
    if abs(float(beta) - 1.0) < 1e-12:
        return 'op_sae_total__concept'
    return f'op_sae_{OB.beta_key(beta)}__concept'


def _metric_key_for_alpha(alpha):
    if abs(float(alpha) - 1.0) < 1e-12:
        return 'op_sae_total__concept'
    return f'op_sae_{OB.alpha_key(alpha)}__concept'


class Runner(RS.Runner):
    def __init__(self, args, load=True):
        super().__init__(args, load)
        self.split_dir = self.set_dir / 'token_sources' / args.split_run

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='ov_qk_balance',
            **c,
            split_run=a.split_run,
            rows=a.rows,
            sanity_rows=a.sanity_rows,
            lam=a.lam,
            alphas=list(ALPHAS),
            betas=list(BETAS),
            del_ov_qk_ratio=OB.DEL_OV_QK_RATIO,
            tolerances=TOL,
            exactness_tolerance=a.exactness_tolerance,
        )

    def split_record(self, row):
        p = self.split_dir / 'split' / 'rows' / rid(row) / 'record.json'
        return read_json(p) if p.exists() else None

    def balance_row(self, row, check_orig=False):
        fb, _, _ = self.graphs(row)
        sp = self.split_record(row)
        t0 = time.time()
        scores_eval, phase1_diag, phase2b_diag, checks = OB.row_balance_data(
            fb,
            self.tokenizer,
            alphas=ALPHAS,
            betas=BETAS,
            lam=self.args.lam,
            check_orig=check_orig,
            check_tol=self.args.exactness_tolerance,
        )
        offline = {}
        if sp is not None and 'concept' in sp.get('roots', {}):
            offline['concept'] = dict(
                root_value=sp['root_values']['concept'],
                effects=sp['roots']['concept']['effects'],
            )
        return dict(
            sample_id=row['sample_id'],
            identity=self.id_hash,
            T=fb.T,
            scores=scores_eval,
            phase1=phase1_diag,
            phase2b=phase2b_diag,
            offline=offline,
            checks=checks,
            seconds=dict(scores=time.time() - t0),
        )

    def evaluate_row(self, set_name, row, rec):
        return self.evaluate(set_name, row, rec['scores'])

    def evaluate_anchors(self, set_name, rows, recs, anchors):
        """Pass 2 (resumable): run official ALTI evaluator on dataset-level principled beta anchors."""
        beta_lrp = anchors['beta_match_attnlrp']
        beta_del = anchors['beta_match_del']
        anchor_sig = canonical_hash(dict(identity=self.id_hash, beta_lrp=round(beta_lrp, 10), beta_del=round(beta_del, 10)))
        ctx = SimpleNamespace(cfg=self.cfg, model=self.model, tokenizer=self.tokenizer)
        anchor_evs = []
        for n, (row, rec) in enumerate(zip(rows, recs), 1):
            case = self.out / set_name / 'anchors' / rid(row)
            mpath = case / 'official_metrics.json'
            if mpath.exists():
                cached = read_json(mpath)
                if cached.get('anchor_sig') == anchor_sig:
                    anchor_evs.append(cached)
                    continue
            s_ov = rec['scores']['op_sae_ov__concept']
            s_qk = rec['scores']['op_sae_qk__concept']
            methods = {
                'op_sae_beta_match_attnlrp__concept': {'scores': OB.fuse_scores(s_ov, s_qk, beta_lrp, 1.0).tolist()},
                'op_sae_beta_match_del__concept': {'scores': OB.fuse_scores(s_ov, s_qk, beta_del, 1.0).tolist()},
            }
            t0 = time.time()
            ev = wf.official_evaluate(ctx, row, methods, case / 'official')
            out = dict(
                sample_id=row['sample_id'],
                anchor_sig=anchor_sig,
                evaluation=ev,
                checksum=canonical_hash(ev),
                evaluation_seconds=time.time() - t0,
                methods=sorted(methods),
            )
            write_json(mpath, out)
            anchor_evs.append(out)
            if n == 1 or n % 20 == 0 or n == len(rows):
                say(f"ANCHORS {n}/{len(rows)} {row['sample_id']} {time.time() - t0:.1f}s")
        return anchor_evs

    def stage_sanity(self):
        rows = self.rows(self.args.sanity_rows)
        _assert_dev_only(rows)
        self.loop(
            'sanity',
            rows,
            lambda row: self.balance_row(row, check_orig=True),
            lambda row, rec: self.evaluate_row('sanity', row, rec),
            'SANITY',
        )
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
        _assert_dev_only(rows)
        self.loop(
            'evaluate',
            rows,
            lambda row: self.balance_row(row, check_orig=False),
            lambda row, rec: self.evaluate_row('evaluate', row, rec),
            'EVALUATE',
        )
        recs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / 'evaluate' / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        rows_stats = [
            dict(
                op_l1_ov=r['phase1']['op_sae']['l1_ov'],
                op_l1_qk=r['phase1']['op_sae']['l1_qk'],
                ref_l1_ov=r['phase1']['attnlrp']['l1_ov'],
                ref_l1_qk=r['phase1']['attnlrp']['l1_qk'],
            )
            for r in recs
        ]
        anchors = OB.compute_principled_betas(rows_stats)
        say(
            f"Principled anchors on dev-{len(rows)}: "
            f"beta_match_attnlrp={anchors['beta_match_attnlrp']:.4f}, "
            f"beta_match_del={anchors['beta_match_del']:.4f}"
        )
        anchor_evs = self.evaluate_anchors('evaluate', rows, recs, anchors)
        S = summarize(recs, evs, anchor_evs, anchors)
        S.update(identity=self.id_hash, rows=len(evs), written_unix=time.time())
        d = self.out / 'evaluate'
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(evaluate_markdown(S), encoding='utf-8')
        write_json(
            d / 'complete.json',
            dict(
                identity=self.id_hash,
                written_unix=time.time(),
                anchors=anchors,
                verdicts_vs_base={t['key']: t['verdict'] for t in S['tests_vs_base']},
                verdicts_vs_ref={t['key']: t['verdict'] for t in S['tests_vs_ref']},
            ),
        )
        say(f"EVALUATE complete on dev-{len(evs)}: results written to {d / 'summary.md'}")


def sanity_checks(recs, evs):
    mx_fwd = max((r['checks']['max_fwd_err'] for r in recs), default=None)
    op_errs = [r['checks']['op_sae_split_err'] for r in recs if r['checks'].get('op_sae_split_err') is not None]
    lrp_errs = [r['checks']['attnlrp_split_err'] for r in recs if r['checks'].get('attnlrp_split_err') is not None]
    mx_op_split = max(op_errs) if len(op_errs) == len(recs) and recs else None
    mx_lrp_split = max(lrp_errs) if len(lrp_errs) == len(recs) and recs else None
    finite = all(r['checks']['finite'] for r in recs)
    evaluated = all(set(e['evaluation']['metrics']) == set(r['scores']) for r, e in zip(recs, evs))
    n_offline = sum(1 for r in recs if 'concept' in r.get('offline', {}))

    table = [
        dict(
            check='forward value vs real BERT (max abs)',
            observed=mx_fwd,
            limit=TOL['max_fwd_err'],
            passed=mx_fwd is not None and mx_fwd <= TOL['max_fwd_err'],
        ),
        dict(
            check='OP-SAE (OV+QK) split identity max|(s_ov + s_qk) - s_total_orig|',
            observed=mx_op_split,
            limit=TOL['split_err'],
            passed=mx_op_split is not None and mx_op_split < TOL['split_err'],
        ),
        dict(
            check='AttnLRP (No-SAE) split identity max|(s_ov_ref + s_qk_ref) - s_total_orig|',
            observed=mx_lrp_split,
            limit=TOL['split_err'],
            passed=mx_lrp_split is not None and mx_lrp_split < TOL['split_err'],
        ),
        dict(check='all gradients & scores finite (no NaN/Inf)', observed=finite, limit=True, passed=finite),
        dict(check='official evaluator on every row and method', observed=evaluated, limit=True, passed=evaluated),
    ]
    preview = dict(
        n_offline=n_offline,
        op_grad_ov_share=float(np.mean([r['phase1']['op_sae']['grad_ov_share'] for r in recs])) if recs else None,
        op_attr_ov_share=float(np.mean([r['phase1']['op_sae']['attr_ov_share'] for r in recs])) if recs else None,
        ref_grad_ov_share=float(np.mean([r['phase1']['attnlrp']['grad_ov_share'] for r in recs])) if recs else None,
        ref_attr_ov_share=float(np.mean([r['phase1']['attnlrp']['attr_ov_share'] for r in recs])) if recs else None,
    )
    return dict(table=table, preview=preview, passed=all(t['passed'] for t in table))


def sanity_markdown(res):
    L = [
        '# Plan 1 (ov_qk_balance_v1) — Sanity Checks (dev-10)',
        '',
        f"Rows: {len(res['rows'])} SST-2 development rows (strictly dev-only, concept root).",
        '',
        '| check | observed | limit | passed |',
        '|---|---|---|---|',
    ]
    for t in res['table']:
        v = t['observed']
        L.append(f"| {t['check']} | {v if isinstance(v, bool) else sci(v)} | {t['limit']} | {'yes' if t['passed'] else 'NO'} |")
    p = res.get('preview', {})
    L += [
        '',
        f"**Sanity passed: {res['passed']}**",
        '',
        '### 10-Row Energy Share Preview',
        f"- `OP-SAE (OV+QK)`: grad OV share = `{fmt(p.get('op_grad_ov_share'), 4)}`, attr L1 OV share = `{fmt(p.get('op_attr_ov_share'), 4)}`",
        f"- `AttnLRP (No-SAE)`: grad OV share = `{fmt(p.get('ref_grad_ov_share'), 4)}`, attr L1 OV share = `{fmt(p.get('ref_attr_ov_share'), 4)}`",
        f"- `deletion_split_v1` offline cache found: `{p.get('n_offline', 0)} / {len(res['rows'])}` rows",
        '',
        f"Time per row: scores {res['seconds_per_row']:.2f} s, official evaluation {res['evaluation_seconds_per_row']:.2f} s.",
        '',
        'STOP: review before running --stage evaluate.',
    ]
    return '\n'.join(L) + '\n'


def _offline_metrics_for_arrays(recs, score_arrays):
    """Compute bootstrapped Spearman rho and NAE vs E_del and E_mask for a per-row list of score arrays."""
    acc = {}
    for rec, arr in zip(recs, score_arrays):
        off = rec.get('offline', {}).get('concept')
        if off is None:
            continue
        floor = NOISE * max(1.0, abs(off['root_value']))
        eff = {k: np.asarray(v, float) for k, v in off['effects'].items()}
        a = np.asarray(arr, float)
        for tgt in ('del', 'mask'):
            if tgt in eff:
                acc.setdefault(tgt, []).append(GR.agreement(a, eff[tgt], floor))
    out = {}
    for tgt in ('del', 'mask'):
        if tgt in acc:
            out[tgt] = dict(
                rho=D.boot([x['spearman'] for x in acc[tgt]]),
                nae=D.boot([x['nae'] for x in acc[tgt]]),
            )
    return out


def _paired_tests(cs, pairs):
    """Run paired bootstrap (10,000 resamples) + Holm correction over 2*len(pairs) one-sided tests.

    pairs: list of dicts with keys ('key', 'label', 'a', 'b') testing Comp(a) > Comp(b) and Suff(a) < Suff(b).
    """
    tests = []
    for item in pairs:
        a, b = item['a'], item['b']
        if a not in cs or b not in cs or cs[a]['ids'] != cs[b]['ids']:
            raise ValueError(f"Unaligned methods for paired test: {a} vs {b}")
        dc = D.boot(list(np.asarray(cs[a]['comp']) - np.asarray(cs[b]['comp'])))
        ds = D.boot(list(np.asarray(cs[a]['suff']) - np.asarray(cs[b]['suff'])))
        tests.append(dict(
            key=item['key'],
            label=item['label'],
            a=a,
            b=b,
            n=len(cs[a]['ids']),
            d_comp=dc,
            d_suff=ds,
            p_comp=dc['p_greater'],
            p_suff=ds['p_less'],
        ))
    if not tests:
        return tests
    adj = T.holm([p for t in tests for p in (t['p_comp'], t['p_suff'])])
    for i, t in enumerate(tests):
        t['p_comp_holm'], t['p_suff_holm'] = adj[2 * i], adj[2 * i + 1]
        c_sig, s_sig = t['p_comp_holm'] < ALPHA_SIG, t['p_suff_holm'] < ALPHA_SIG
        c_bad, s_bad = t['d_comp']['p_less'] < ALPHA_SIG, t['d_suff']['p_greater'] < ALPHA_SIG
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


def summarize(recs, evs, anchor_evs, anchors):
    # Merge official ALTI metrics from Pass 1 (evs) and Pass 2 (anchor_evs)
    cs = {}
    for e, ae in zip(evs, anchor_evs):
        if e['sample_id'] != ae['sample_id']:
            raise ValueError(f"Sample ID mismatch: {e['sample_id']} != {ae['sample_id']}")
        merged = dict(e['evaluation']['metrics'])
        merged.update(ae['evaluation']['metrics'])
        for m, mv in merged.items():
            d = cs.setdefault(m, dict(ids=[], comp=[], suff=[]))
            d['ids'].append(e['sample_id'])
            d['comp'].append(float(mv['comp']))
            d['suff'].append(float(mv['suff']))

    # ---- Phase 1: Energy shares, standalone stream quality, and OP-SAE vs AttnLRP alignment ----
    energy = {}
    for tag in ('op_sae', 'attnlrp'):
        l1_ov_list = [r['phase1'][tag]['l1_ov'] for r in recs]
        l1_qk_list = [r['phase1'][tag]['l1_qk'] for r in recs]
        energy[tag] = dict(
            grad_ov_l2=D.boot([r['phase1'][tag]['grad_ov_l2'] for r in recs]),
            grad_qk_l2=D.boot([r['phase1'][tag]['grad_qk_l2'] for r in recs]),
            grad_ov_share=D.boot([r['phase1'][tag]['grad_ov_share'] for r in recs]),
            l1_ov=D.boot(l1_ov_list),
            l1_qk=D.boot(l1_qk_list),
            attr_ov_share=D.boot([r['phase1'][tag]['attr_ov_share'] for r in recs]),
            mean_l1_ratio=float(np.mean(l1_ov_list) / max(1e-30, float(np.mean(l1_qk_list)))),
        )

    streams = {}
    for k, label in PHASE1_STREAMS:
        arrs = [r['scores'][k] for r in recs]
        streams[k] = dict(
            label=label,
            n=len(cs[k]['ids']),
            comp=D.boot(cs[k]['comp']),
            suff=D.boot(cs[k]['suff']),
            offline=_offline_metrics_for_arrays(recs, arrs),
        )

    alignment = {}
    for part in ('ov', 'qk', 'total'):
        alignment[part] = dict(
            cosine=D.boot([r['phase1']['alignment'][part]['cosine'] for r in recs]),
            spearman=D.boot([r['phase1']['alignment'][part]['spearman'] for r in recs]),
        )

    # ---- Phase 2A: Input-side beta alignment (principled anchors + fine grid + scale-preserving c(beta)) ----
    s_ov_list = [r['scores']['op_sae_ov__concept'] for r in recs]
    s_qk_list = [r['scores']['op_sae_qk__concept'] for r in recs]

    beta_entries = [
        ('beta_match_attnlrp', f"Principled: match AttnLRP (β={anchors['beta_match_attnlrp']:.3f})",
         anchors['beta_match_attnlrp'], 'op_sae_beta_match_attnlrp__concept'),
        ('beta_match_del', f"Principled: match Del-Split (β={anchors['beta_match_del']:.3f})",
         anchors['beta_match_del'], 'op_sae_beta_match_del__concept'),
    ]
    for b in BETAS:
        lbl = f'Grid: β={b:.2f}' + (' (baseline)' if abs(b - 1.0) < 1e-12 else '')
        beta_entries.append((OB.beta_key(b), lbl, float(b), _metric_key_for_beta(b)))

    phase2a = []
    for entry_key, label, bval, mkey in beta_entries:
        c_beta = OB.compute_scale_factor(s_ov_list, s_qk_list, bval)
        raw_arrs = [OB.fuse_scores(sov, sqk, bval, 1.0) for sov, sqk in zip(s_ov_list, s_qk_list)]
        scaled_arrs = [OB.fuse_scores(sov, sqk, bval, c_beta) for sov, sqk in zip(s_ov_list, s_qk_list)]
        phase2a.append(dict(
            key=entry_key,
            label=label,
            beta=float(bval),
            c_beta=float(c_beta),
            metric_key=mkey,
            comp=D.boot(cs[mkey]['comp']),
            suff=D.boot(cs[mkey]['suff']),
            offline_raw=_offline_metrics_for_arrays(recs, raw_arrs),
            offline_scaled=_offline_metrics_for_arrays(recs, scaled_arrs),
        ))

    # ---- Phase 2B: Layerwise linear orthogonal gain alpha * P_A ----
    phase2b = []
    for a in ALPHAS:
        ak = OB.alpha_key(a)
        mkey = _metric_key_for_alpha(a)
        arrs = [r['scores'][mkey] for r in recs]
        g_ov_vals = [r['phase2b'][ak]['grad_ov_l2'] for r in recs]
        phase2b.append(dict(
            key=ak,
            label=f'α={a:.2f}' + (' (baseline)' if abs(a - 1.0) < 1e-12 else ''),
            alpha=float(a),
            metric_key=mkey,
            comp=D.boot(cs[mkey]['comp']),
            suff=D.boot(cs[mkey]['suff']),
            offline=_offline_metrics_for_arrays(recs, arrs),
            grad_ov_l2=D.boot(g_ov_vals),
            grad_ov_l2_max=float(np.max(g_ov_vals)),
            grad_ov_share=D.boot([r['phase2b'][ak]['grad_ov_share'] for r in recs]),
            attr_ov_share=D.boot([r['phase2b'][ak]['attr_ov_share'] for r in recs]),
        ))

    # ---- Phase 3: Paired Bootstrap (10,000) + Holm tests for key candidates ----
    grid_nonbase = [x for x in phase2a if x['key'].startswith('beta_') and abs(x['beta'] - 1.0) >= 1e-12
                    and x['key'] not in ('beta_match_attnlrp', 'beta_match_del')]
    best_grid = max(grid_nonbase, key=lambda x: x['comp']['mean'])
    alpha_nonbase = [x for x in phase2b if abs(x['alpha'] - 1.0) >= 1e-12]
    best_alpha = max(alpha_nonbase, key=lambda x: x['comp']['mean'])

    cand_list = [
        dict(key='beta_match_attnlrp', label=f"2A: β_match_attnlrp ({anchors['beta_match_attnlrp']:.3f})",
             mkey='op_sae_beta_match_attnlrp__concept'),
        dict(key='beta_match_del', label=f"2A: β_match_del ({anchors['beta_match_del']:.3f})",
             mkey='op_sae_beta_match_del__concept'),
        dict(key=f"best_grid_{best_grid['key']}", label=f"2A: best grid β={best_grid['beta']:.2f}",
             mkey=best_grid['metric_key']),
        dict(key=f"best_alpha_{best_alpha['key']}", label=f"2B: best α={best_alpha['alpha']:.2f}",
             mkey=best_alpha['metric_key']),
    ]

    pairs_vs_base = [
        dict(key=c['key'], label=f"{c['label']} vs OP-SAE (OV+QK) base", a=c['mkey'], b='op_sae_total__concept')
        for c in cand_list
    ]
    pairs_vs_ref = [
        dict(key='base_vs_attnlrp', label='OP-SAE (OV+QK) base vs AttnLRP (No-SAE)',
             a='op_sae_total__concept', b='attnlrp_total__concept'),
    ] + [
        dict(key=f"{c['key']}_vs_attnlrp", label=f"{c['label']} vs AttnLRP (No-SAE)",
             a=c['mkey'], b='attnlrp_total__concept')
        for c in cand_list
    ]

    tests_vs_base = _paired_tests(cs, pairs_vs_base)
    tests_vs_ref = _paired_tests(cs, pairs_vs_ref)

    return dict(
        energy=energy,
        streams=streams,
        alignment=alignment,
        anchors=anchors,
        phase2a=phase2a,
        phase2b=phase2b,
        best_grid=dict(key=best_grid['key'], beta=best_grid['beta'], metric_key=best_grid['metric_key']),
        best_alpha=dict(key=best_alpha['key'], alpha=best_alpha['alpha'], metric_key=best_alpha['metric_key']),
        tests_vs_base=tests_vs_base,
        tests_vs_ref=tests_vs_ref,
    )


def evaluate_markdown(S):
    anc = S['anchors']
    L = [
        '# Plan 1 (ov_qk_balance_v1): OP-SAE (OV+QK) Dual-Stream Energy Imbalance & Leak-Free Calibration (SST-2 dev-128)',
        '',
        f"Rows: {S['rows']} SST-2 development rows (strictly dev-only, `concept` root; zero dense residual in OV stream).",
        '',
        '## 1. Phase 1 — OV / QK Energy Balance Diagnosis',
        '',
        '### 1A. Gradient & Attribution Energy Shares (Content Tokens)',
        '',
        '| Method | ||∇_ov||_2 | ||∇_qk||_2 | Grad OV Share | ||s_ov||_1 | ||s_qk||_1 | Attr L1 OV Share | Mean L1 Ratio (OV/QK) |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for tag, name in (('op_sae', 'OP-SAE (OV+QK)'), ('attnlrp', 'AttnLRP (No-SAE)')):
        e = S['energy'][tag]
        L.append(
            f"| {name} | {ci(e['grad_ov_l2'], 3)} | {ci(e['grad_qk_l2'], 3)} | {ci(e['grad_ov_share'], 4)} | "
            f"{ci(e['l1_ov'], 3)} | {ci(e['l1_qk'], 3)} | {ci(e['attr_ov_share'], 4)} | {e['mean_l1_ratio']:.4f} |"
        )

    L += [
        '',
        '### 1B. Standalone Stream Quality',
        '',
        '| Stream | Comp ↑ | Suff ↓ | ρ vs E_del ↑ | NAE vs E_del ↓ | ρ vs E_mask ↑ | NAE vs E_mask ↓ |',
        '|---|---|---|---|---|---|---|',
    ]
    for k, _ in PHASE1_STREAMS:
        st = S['streams'][k]
        od = st['offline'].get('del')
        om = st['offline'].get('mask')
        L.append(
            f"| {st['label']} | {ci(st['comp'], 4)} | {ci(st['suff'], 4)} | "
            f"{ci(od['rho'], 3) if od else '—'} | {ci(od['nae'], 3) if od else '—'} | "
            f"{ci(om['rho'], 3) if om else '—'} | {ci(om['nae'], 3) if om else '—'} |"
        )

    L += [
        '',
        '### 1C. Cross-Method Stream Alignment: OP-SAE (OV+QK) vs AttnLRP (No-SAE)',
        '',
        '| Component | Cosine Similarity | Spearman ρ |',
        '|---|---|---|',
    ]
    for part, lbl in (('ov', 's_ov vs s_ov_ref'), ('qk', 's_qk vs s_qk_ref'), ('total', 's_total vs s_total_ref')):
        al = S['alignment'][part]
        L.append(f"| {lbl} | {ci(al['cosine'], 4)} | {ci(al['spearman'], 4)} |")

    L += [
        '',
        '## 2. Phase 2A — Input-Side Dual-Stream Scale Alignment: `s(β) = β · s_ov + s_qk`',
        '',
        f"- Principled anchor `beta_match_attnlrp` = `{anc['beta_match_attnlrp']:.4f}` "
        f"(matches AttnLRP mean L1 OV/QK ratio `{anc['ref_ratio']:.4f}`; OP-SAE raw ratio `{anc['op_ratio']:.4f}`).",
        f"- Principled anchor `beta_match_del` = `{anc['beta_match_del']:.4f}` "
        f"(matches physical deletion split OV/QK ratio `0.478 / 0.400 = {anc['del_target_ratio']:.3f}`).",
        '',
        '| Candidate | β | Comp ↑ | Suff ↓ | ρ vs E_del ↑ | NAE_raw (E_del) ↓ | c(β) | NAE_scaled (E_del) ↓ | NAE_scaled (E_mask) ↓ |',
        '|---|---:|---|---|---|---|---:|---|---|',
    ]
    for x in S['phase2a']:
        od_r = x['offline_raw'].get('del')
        od_s = x['offline_scaled'].get('del')
        om_s = x['offline_scaled'].get('mask')
        L.append(
            f"| {x['label']} | {x['beta']:.3f} | {ci(x['comp'], 4)} | {ci(x['suff'], 4)} | "
            f"{ci(od_r['rho'], 3) if od_r else '—'} | {ci(od_r['nae'], 3) if od_r else '—'} | "
            f"{x['c_beta']:.4f} | {ci(od_s['nae'], 3) if od_s else '—'} | {ci(om_s['nae'], 3) if om_s else '—'} |"
        )

    L += [
        '',
        '## 3. Phase 2B — Layerwise Linear Orthogonal Gain: `α · P_A` (100% Inside col(D_A))',
        '',
        '| α | Comp ↑ | Suff ↓ | ρ vs E_del ↑ | NAE (E_del) ↓ | ||∇_ov||_2 (mean) | ||∇_ov||_2 (max) | Grad OV Share | Attr L1 OV Share |',
        '|---|---|---|---|---|---|---:|---|---|',
    ]
    for x in S['phase2b']:
        od = x['offline'].get('del')
        L.append(
            f"| {x['label']} | {ci(x['comp'], 4)} | {ci(x['suff'], 4)} | "
            f"{ci(od['rho'], 3) if od else '—'} | {ci(od['nae'], 3) if od else '—'} | "
            f"{ci(x['grad_ov_l2'], 3)} | {x['grad_ov_l2_max']:.3f} | "
            f"{ci(x['grad_ov_share'], 4)} | {ci(x['attr_ov_share'], 4)} |"
        )

    L += [
        '',
        '## 4. Phase 3 — Paired Bootstrap (10,000 Resamples) + Holm-Corrected Tests',
        '',
        '### 4A. Key Candidates vs Baseline OP-SAE (OV+QK) (β=1.0, α=1.00)',
        '',
        '| Comparison | ΔComp (95% CI) | p_Comp (Holm) | ΔSuff (95% CI) | p_Suff (Holm) | Verdict |',
        '|---|---|---:|---|---:|---|',
    ]
    for t in S['tests_vs_base']:
        L.append(
            f"| {t['label']} | {ci(t['d_comp'], 4)} | {t['p_comp_holm']:.4f} | "
            f"{ci(t['d_suff'], 4)} | {t['p_suff_holm']:.4f} | **{t['verdict']}** |"
        )

    L += [
        '',
        '### 4B. Baseline & Key Candidates vs Reference AttnLRP (No-SAE)',
        '',
        '| Comparison | ΔComp (95% CI) | p_Comp (Holm) | ΔSuff (95% CI) | p_Suff (Holm) | Verdict |',
        '|---|---|---:|---|---:|---|',
    ]
    for t in S['tests_vs_ref']:
        L.append(
            f"| {t['label']} | {ci(t['d_comp'], 4)} | {t['p_comp_holm']:.4f} | "
            f"{ci(t['d_suff'], 4)} | {t['p_suff_holm']:.4f} | **{t['verdict']}** |"
        )

    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--diag-run', default='qk_diag_v1')
    p.add_argument('--split-run', default='deletion_split_v1')
    p.add_argument('--run-id', default='ov_qk_balance_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--rows', type=int, default=128)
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
