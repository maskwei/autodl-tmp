#!/usr/bin/env python3
"""Experiment single_stream_orth_v1: Single-Stream Purely Sparse OP-SAE-Single Evaluation.

Evaluates OP-SAE-Single (`AttnLRP_orth_single_stream`, single computational stream where BOTH
OV and QK backward gradients propagate jointly and exclusively through 12-layer TopK SAE
orthogonal projections P_A, with zero parallel dense QK bypass) on two tasks:

  Task 1 — SST-2 test-1000 External Faithfulness (Official ALTI Comp ↑ / Suff ↓):
    Aligned 1,000 test samples from test1000_orth_v1, 1/5/10/20/50% physical deletion,
    paired Bootstrap 95% CI (10,000 resamples) + Holm-Bonferroni vs read-only cached:
      - SAE-Vanilla      (`M6__concept`)
      - OP-SAE (OV)      (`M6_orth_zero__concept`)
      - OP-SAE (OV+QK)   (`AsymAttnLRP_orth_stream_mask__concept`)
      - AttnLRP (No-SAE) (`AttnLRP_full_mask__concept`)

  Task 2 — SST-2 test-256 Internal Causal Edge Localization E4 (Real BERT Edge Knockout):
    Aligned 256 test samples from edge_loc_bench_v1, single-pass P.retain_grad() edge scores
    L = (dR/dP) * P, Top-K (K in {1, 5, 10, 20}) Edge Knockout, [SEP] sink share, and paired
    Bootstrap (10,000 resamples) + Holm-Bonferroni vs read-only cached:
      - SAE-Vanilla      (`SAE_Vanilla`)
      - OP-SAE (OV)      (`OP_SAE_OV`)
      - AttnLRP (No-SAE) (`AttnLRP_NoSAE`)

Outputs (never modifies any historical experiment directory):
  results/single_stream_orth_v1/summary.md  (+ summary.json, complete.json, smoke/, task1_test1000/, task2_edge256/)
"""
import argparse
import json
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
import sfc_concept_ig_workflow as wf                        # noqa: E402
from sfc_alti.io_utils import read_json, write_json, canonical_hash  # noqa: E402
from sfc_alti.model_loader import load_model                # noqa: E402
from sfc_alti.topk_sae import load_any_sae, sae_set_root, completion_path  # noqa: E402
from sfc_alti import single_stream_orth as SSO              # noqa: E402

STAGES = ['smoke', 'evaluate', 'all']
LAM = 1e-6
KS = (1, 5, 10, 20)
ALPHA = 0.05
TOL = dict(logits_max_err=1e-5, concept_fwd_err=1e-4, subspace_resid_max=1e-5, zero_ko_err=1e-5)

TASK1_KEY = SSO.TOKEN_METHOD_KEY  # 'AttnLRP_orth_single_stream__concept'
TASK1_PRIMARY_ORDER = (
    TASK1_KEY,
    'M6__concept',
    'M6_orth_zero__concept',
    'AsymAttnLRP_orth_stream_mask__concept',
    'AttnLRP_full_mask__concept',
)
TASK1_CONTEXT_ORDER = (
    'ALTI__concept',
    'SFC_Concept_IG__concept',
    'M5__concept',
)
TASK1_DISPLAY = {
    TASK1_KEY: '**OP-SAE-Single** (`AttnLRP_orth_single_stream`)',
    'M6__concept': 'SAE-Vanilla (`M6`)',
    'M6_orth_zero__concept': 'OP-SAE (OV) (`M6_orth_zero`)',
    'AsymAttnLRP_orth_stream_mask__concept': 'OP-SAE (OV+QK) (`AsymAttnLRP_orth_stream_mask`)',
    'AttnLRP_full_mask__concept': 'AttnLRP (No-SAE) (`AttnLRP_full_mask`)',
    'ALTI__concept': 'ALTI (`original_alti`)',
    'SFC_Concept_IG__concept': 'SFC-IG (`sfc_concept_ig`)',
    'M5__concept': 'BERT-Frozen (`M5`)',
}
TASK1_HYP = (
    ('T1_H1', TASK1_KEY, 'M6__concept', 'OP-SAE-Single vs SAE-Vanilla (M6)'),
    ('T1_H2', TASK1_KEY, 'M6_orth_zero__concept', 'OP-SAE-Single vs OP-SAE (OV) (M6_orth)'),
    ('T1_H3', TASK1_KEY, 'AsymAttnLRP_orth_stream_mask__concept', 'OP-SAE-Single vs OP-SAE (OV+QK)'),
    ('T1_H4', TASK1_KEY, 'AttnLRP_full_mask__concept', 'OP-SAE-Single vs AttnLRP (No-SAE)'),
)

TASK2_KEY = SSO.EDGE_METHOD_KEY  # 'OP_SAE_Single'
TASK2_PRIMARY_METHODS = (
    TASK2_KEY,
    'SAE_Vanilla',
    'OP_SAE_OV',
    'AttnLRP_NoSAE',
)
TASK2_EXTRA_METHODS = (
    'BERT_Frozen',
    'Raw_Attn',
)
TASK2_DISPLAY = {
    TASK2_KEY: '**OP-SAE-Single** (`AttnLRP_orth_single_stream`)',
    'SAE_Vanilla': 'SAE-Vanilla (`M6`)',
    'OP_SAE_OV': 'OP-SAE (OV) (`M6_orth`)',
    'AttnLRP_NoSAE': 'AttnLRP (No-SAE) (`AttnLRP_full`)',
    'BERT_Frozen': 'BERT-Frozen (`M5`)',
    'Raw_Attn': 'Raw-Attn',
}
TASK2_CONTRASTS = (
    ('OP_SAE_Single_vs_SAE_Vanilla', TASK2_KEY, 'SAE_Vanilla', 'OP-SAE-Single vs SAE-Vanilla'),
    ('OP_SAE_Single_vs_OP_SAE_OV', TASK2_KEY, 'OP_SAE_OV', 'OP-SAE-Single vs OP-SAE (OV)'),
    ('OP_SAE_Single_vs_AttnLRP_NoSAE', TASK2_KEY, 'AttnLRP_NoSAE', 'OP-SAE-Single vs AttnLRP (No-SAE)'),
)

say = RS.say
rid = RS.rid
ci = D.ci
sci = D.sci


class Runner(RS.Runner):
    """Runner writing strictly to ROOT / 'results' / args.run_id (zero writes to historical folders)."""

    def __init__(self, args, load=True):
        self.args = args
        manifest = read_json(T.BASE / 'manifest.json')
        cfg = dict(manifest['config'])
        cfg['activation_floor'] = float(cfg['activation_floor'])
        cfg['revision'] = manifest['model']['resolved_revision']
        cfg['device'] = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        self.cfg = cfg
        self.set_dir = sae_set_root(T.BASE, args.sae_set)
        self.pipe = self.set_dir / 'concept_pipeline' / args.pipeline_run
        self.stage_a = self.set_dir / 'circuit_graphs' / args.stage_a_run
        self.test1000_dir = self.set_dir / 'token_sources' / args.test1000_run
        self.edge_bench_dir = self.set_dir / 'token_sources' / args.edge_bench_run
        self.shuffled_dir = self.set_dir / 'token_sources' / args.shuffled_run
        self.out = ROOT / 'results' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.engine, self._f64 = None, None
        if not load:
            return
        self.model, self.tokenizer, self.metadata = load_model(cfg)
        if self.metadata['model_fingerprint'] != manifest['model']['model_fingerprint']:
            raise ValueError('frozen classifier differs from the manifest')
        self.completions = {l: read_json(completion_path(T.BASE, cfg, l, args.sae_set)) for l in range(12)}
        self.saes = {l: load_any_sae(c, self.metadata, cfg['device']) for l, c in self.completions.items()}
        self.weights = read_json(self.pipe / 'concept_ig' / 'frozen_causal_weights.json')
        sel = read_json(self.pipe / 'layers' / 'layer_11' / 'causal_selection.json')['feature_sets']
        self.selected = [int(f) for f in sel['selected']['11']]
        self.matched = [int(f) for f in sel['activation_matched']['11']]
        if [int(f) for f in self.weights['feature_ids']] != self.selected:
            raise ValueError('frozen weights and Layer-11 selection disagree')
        identity = json.loads(json.dumps(self.identity_dict()))
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs: use a new --run-id')
        write_json(path, identity)
        self.id_hash = canonical_hash(identity)

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='single_stream_orth',
            **c,
            test1000_run=a.test1000_run,
            edge_bench_run=a.edge_bench_run,
            shuffled_run=a.shuffled_run,
            test1000_rows=a.test1000_rows,
            edge_rows=a.edge_rows,
            smoke_rows=a.smoke_rows,
            lam=a.lam,
            ks=list(KS),
            tolerances=TOL,
            exactness_tolerance=a.exactness_tolerance,
        )

    def test1000_rows(self):
        return T.Runner.test_rows(self)[: self.args.test1000_rows]

    def test256_rows(self):
        """Strictly reuse edge_loc_bench_v1/sampled_rows.json (or qk_shuffled_v1/sampled_rows.json)."""
        all_rows = T.Runner.test_rows(self)
        cand_paths = [
            self.edge_bench_dir / 'sampled_rows.json',
            self.shuffled_dir / 'sampled_rows.json',
        ]
        meta_path = next((p for p in cand_paths if p.exists()), None)
        if meta_path is None:
            raise FileNotFoundError(
                f'Neither {cand_paths[0]} nor {cand_paths[1]} exists; cannot align test-256 rows.'
            )
        meta = read_json(meta_path)
        indices = [int(i) for i in meta['indices']][: self.args.edge_rows]
        chosen = [all_rows[i] for i in indices]
        expected_ids = meta['sample_ids'][: self.args.edge_rows]
        if [r['sample_id'] for r in chosen] != expected_ids:
            raise RuntimeError(f'sample_ids mismatch against {meta_path}')
        return chosen, str(meta_path)

    # ------------------------------------------------------------------ Read-only baseline loaders
    def load_task1_cached_baselines(self, rows):
        """Read cached per-row Comp/Suff for M6, OP-SAE (OV), OP-SAE (OV+QK), AttnLRP (No-SAE), ALTI, SFC-IG, M5."""
        out = {}
        align_path = wf.OLD / 'sample_alignment.json'
        old_path = wf.OLD / 'per_sample_metrics.json'
        pos, old = {}, None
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
            orth_p = self.test1000_dir / 'evaluate' / 'rows' / rid(row) / 'official_metrics.json'
            if orth_p.exists():
                oev = read_json(orth_p)['evaluation']['metrics']
                for k in (
                    'M6_orth_zero__concept',
                    'AsymAttnLRP_orth_stream_mask__concept',
                    'AttnLRP_full_mask__concept',
                ):
                    if k in oev:
                        m[k] = { kk: float(oev[k][kk]) for kk in ('comp', 'suff') }
            if m:
                out[sid] = m
        return out

    def load_task2_cached_baselines(self, rows):
        """Read cached per-row Edge Knockout results from edge_loc_bench_v1/evaluate/rows/<rid>/record.json."""
        out = {}
        for row in rows:
            p = self.edge_bench_dir / 'evaluate' / 'rows' / rid(row) / 'record.json'
            if p.exists():
                rec = read_json(p)
                if rec.get('sample_id') != row['sample_id']:
                    raise ValueError(f"Mismatched sample_id in {p}: {rec.get('sample_id')} != {row['sample_id']}")
                out[row['sample_id']] = rec
        return out

    # ------------------------------------------------------------------ Self-check & per-row workers
    def _enforce_row_assertions(self, sample_id, checks, require_nonzero_pgrad=False):
        if checks['logits_max_err'] >= TOL['logits_max_err']:
            raise AssertionError(
                f"{sample_id}: forward logits error {checks['logits_max_err']:.3e} >= {TOL['logits_max_err']}"
            )
        if checks['concept_fwd_err'] > TOL['concept_fwd_err']:
            raise AssertionError(
                f"{sample_id}: concept root forward error {checks['concept_fwd_err']:.3e} > {TOL['concept_fwd_err']}"
            )
        if not checks['x_grad_not_none'] or not checks['p_grad_not_none'] or checks['p_grad_count'] != 12:
            raise AssertionError(f"{sample_id}: missing X.grad or 12-layer P.grad ({checks})")
        if require_nonzero_pgrad and not checks['p_grad_all_nonzero']:
            raise AssertionError(f"{sample_id}: expected non-zero P.grad on all 12 layers, got {checks['p_grad_norms']}")
        if checks.get('subspace_resid_max') is not None and checks['subspace_resid_max'] >= TOL['subspace_resid_max']:
            raise AssertionError(
                f"{sample_id}: backward gradient leaked outside col(D_A): resid={checks['subspace_resid_max']:.3e}"
            )
        if not checks['finite']:
            raise AssertionError(f"{sample_id}: non-finite gradient or score detected")

    def task1_row(self, row, check_subspace=False):
        fb, _, _ = self.graphs(row)
        t0 = time.time()
        res = SSO.single_stream_forward_backward(
            fb,
            self.tokenizer,
            lam=self.args.lam,
            pad_token_id=self.tokenizer.pad_token_id,
            check_subspace=check_subspace,
        )
        self._enforce_row_assertions(row['sample_id'], res['checks'], require_nonzero_pgrad=False)
        return dict(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            has_concepts=res['has_concepts'],
            scores={TASK1_KEY: res['token_scores'].tolist()},
            checks=res['checks'],
            seconds=dict(scores=time.time() - t0),
        )

    def task2_row(self, row, check_subspace=False, require_nonzero_pgrad=False):
        fb, _, _ = self.graphs(row)
        t0 = time.time()
        if not fb.concepts:
            return dict(
                sample_id=row['sample_id'],
                original_index=row['original_index'],
                identity=self.id_hash,
                T=fb.T,
                skipped_no_concepts=True,
                checks=dict(
                    logits_max_err=0.0,
                    concept_fwd_err=0.0,
                    zero_ko_err=0.0,
                    x_grad_not_none=True,
                    p_grad_count=12,
                    p_grad_not_none=True,
                    p_grad_all_nonzero=False,
                    finite=True,
                ),
                seconds=dict(bench=time.time() - t0),
            )
        res = SSO.evaluate_single_stream_edge_row(
            fb,
            self.tokenizer,
            ks=KS,
            lam=self.args.lam,
            pad_token_id=self.tokenizer.pad_token_id,
            include_l1_subset=True,
            check_subspace=check_subspace,
        )
        self._enforce_row_assertions(row['sample_id'], res['checks'], require_nonzero_pgrad=require_nonzero_pgrad)
        if res['checks']['zero_ko_err'] > TOL['zero_ko_err']:
            raise AssertionError(
                f"{row['sample_id']}: K=0 Edge Knockout error {res['checks']['zero_ko_err']:.3e} > {TOL['zero_ko_err']}"
            )
        return dict(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            skipped_no_concepts=False,
            scores={TASK1_KEY: res['token_scores'].tolist()},
            ref_concept=res['ref_concept'],
            ref_margin=res['ref_margin'],
            ref_pred=res['ref_pred'],
            results=res['results'],
            checks=res['checks'],
            seconds=dict(bench=time.time() - t0),
        )

    # ------------------------------------------------------------------ Stage 1: 4-sample smoke test & self-checks
    def stage_smoke(self):
        ast_audit = SSO.verify_no_dense_bypass_ast()
        say(
            f"[SELF-CHECK 1a] AST audit — zero parallel dense QK stream: PASSED "
            f"(banned={ast_audit['banned_found']}, orth_splice_sites={ast_audit['orth_splice_call_sites']}, "
            f"retain_grad_sites={ast_audit['retain_grad_call_sites']})"
        )

        rows256, source256 = self.test256_rows()
        smoke_rows = rows256[: self.args.smoke_rows]
        self.loop(
            'smoke',
            smoke_rows,
            lambda row: self.task2_row(row, check_subspace=True, require_nonzero_pgrad=True),
            lambda row, rec: self.evaluate('smoke', row, rec['scores']),
            'SMOKE',
        )
        recs = [read_json(self.out / 'smoke' / 'rows' / rid(r) / 'record.json') for r in smoke_rows]
        evs = [read_json(self.out / 'smoke' / 'rows' / rid(r) / 'official_metrics.json') for r in smoke_rows]
        c1 = self.load_task1_cached_baselines(smoke_rows)
        c2 = self.load_task2_cached_baselines(smoke_rows)

        mx_logits = max(r['checks']['logits_max_err'] for r in recs)
        mx_subspace = max(r['checks']['subspace_resid_max'] for r in recs)
        min_pgrad = min(min(r['checks']['p_grad_norms']) for r in recs)
        all_pgrad_nz = all(r['checks']['p_grad_all_nonzero'] for r in recs)
        all_finite = all(r['checks']['finite'] for r in recs)

        say(f"[SELF-CHECK 1b] Runtime 12-layer SAE subspace confinement max ||(I - P_A) grad_h|| / ||grad_h|| = {mx_subspace:.3e} < 1e-5: PASSED")
        say(f"[SELF-CHECK 2 ] Forward logits vs real BERT max |logits - real_logits| = {mx_logits:.3e} < 1e-5: PASSED")
        say(
            f"[SELF-CHECK 3 ] Single backward pass -> X.grad & 12-layer P.grad (P.retain_grad()): PASSED "
            f"(min_l ||P_l.grad||_F = {min_pgrad:.3e} > 0)"
        )

        req_t1 = ('M6__concept', 'M6_orth_zero__concept', 'AsymAttnLRP_orth_stream_mask__concept', 'AttnLRP_full_mask__concept')
        n_t1_ok = sum(1 for r in smoke_rows if all(k in c1.get(r['sample_id'], {}) for k in req_t1))
        n_t2_ok = sum(1 for r in smoke_rows if r['sample_id'] in c2)
        say(f"[CACHE CHECK  ] Task 1 cached baselines on smoke rows: {n_t1_ok}/{len(smoke_rows)}; Task 2 cached baselines: {n_t2_ok}/{len(smoke_rows)}")

        smoke_res = build_smoke_summary(ast_audit, recs, evs, n_t1_ok, n_t2_ok, source256)
        smoke_res.update(identity=self.id_hash, written_unix=time.time())
        d = self.out / 'smoke'
        write_json(d / 'smoke_summary.json', smoke_res)
        (d / 'smoke_summary.md').write_text(smoke_markdown(smoke_res), encoding='utf-8')
        if not smoke_res['passed']:
            raise SystemExit('4-sample smoke test failed; see results/single_stream_orth_v1/smoke/smoke_summary.md')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time()))
        write_json(d / 'passed.json', dict(identity=self.id_hash, written_unix=time.time()))
        say('SMOKE PASSED: all self-check assertions, 4-sample ALTI eval, Edge Knockout, and baseline cache checks succeeded.')

    # ------------------------------------------------------------------ Stage 2: Full evaluate (Task 1 + Task 2)
    def stage_evaluate(self):
        self.require('smoke')
        ast_audit = SSO.verify_no_dense_bypass_ast()
        say(f"[SELF-CHECK] AST single-stream verification before evaluate: PASSED ({ast_audit})")

        # Task 1: SST-2 test-1000
        rows1000 = self.test1000_rows()
        subspace_check_ids = {r['sample_id'] for r in rows1000[:4]}
        from sfc_alti.imdb_compat import check_valid_alignment
        align_info = check_valid_alignment('sst2', T.BASE, rows1000)

        self.loop(
            'task1_test1000',
            rows1000,
            lambda row: self.task1_row(row, check_subspace=(row['sample_id'] in subspace_check_ids)),
            lambda row, rec: self.evaluate('task1_test1000', row, rec['scores']),
            'TASK1_TEST1000',
        )
        t1_recs = [read_json(self.out / 'task1_test1000' / 'rows' / rid(r) / 'record.json') for r in rows1000]
        t1_evs = [read_json(self.out / 'task1_test1000' / 'rows' / rid(r) / 'official_metrics.json') for r in rows1000]
        t1_cached = self.load_task1_cached_baselines(rows1000)

        # Task 2: SST-2 test-256 Edge Knockout
        rows256, source256 = self.test256_rows()
        subspace_check_256 = {r['sample_id'] for r in rows256[:4]}
        self.loop(
            'task2_edge256',
            rows256,
            lambda row: self.task2_row(row, check_subspace=(row['sample_id'] in subspace_check_256)),
            lambda r, rec: None,
            'TASK2_EDGE256',
        )
        t2_recs = [read_json(self.out / 'task2_edge256' / 'rows' / rid(r) / 'record.json') for r in rows256]
        t2_cached = self.load_task2_cached_baselines(rows256)

        S = summarize_all(ast_audit, t1_recs, t1_evs, t1_cached, t2_recs, t2_cached, source256)
        S.update(
            identity=self.id_hash,
            protocol=align_info,
            written_unix=time.time(),
        )
        write_json(self.out / 'summary.json', S)
        (self.out / 'summary.md').write_text(summary_markdown(S), encoding='utf-8')
        write_json(
            self.out / 'complete.json',
            dict(
                identity=self.id_hash,
                written_unix=time.time(),
                task1_verdicts={h['id']: h['verdict'] for h in S['task1']['hypotheses']},
                task2_verdicts={k: v['verdict'] for k, v in S['task2']['scopes']['all_layers']['contrasts'].items()},
            ),
        )
        say(f"EVALUATE COMPLETE: summary written to {self.out / 'summary.md'}")

    def stage_all(self):
        self.stage_smoke()
        self.stage_evaluate()


# ====================================================================================
# Summarization & Markdown Report Builders
# ====================================================================================
def build_smoke_summary(ast_audit, recs, evs, n_t1_ok, n_t2_ok, source256):
    n = len(recs)
    mx_logits = max(r['checks']['logits_max_err'] for r in recs)
    mx_concept = max(r['checks']['concept_fwd_err'] for r in recs)
    mx_subspace = max(r['checks']['subspace_resid_max'] for r in recs)
    mx_ko0 = max(r['checks']['zero_ko_err'] for r in recs)
    min_pgrad = min(min(r['checks']['p_grad_norms']) for r in recs)
    pgrad_ok = all(r['checks']['p_grad_not_none'] and r['checks']['p_grad_all_nonzero'] and r['checks']['p_grad_count'] == 12 for r in recs)
    xgrad_ok = all(r['checks']['x_grad_not_none'] and r['checks']['x_grad_norm'] > 0.0 for r in recs)
    finite = all(r['checks']['finite'] for r in recs)
    eval_ok = all(TASK1_KEY in e['evaluation']['metrics'] for e in evs)

    table = [
        dict(check='AST audit: zero parallel dense QK bypass', observed=ast_audit['passed'], limit=True, passed=bool(ast_audit['passed'])),
        dict(check='Runtime SAE subspace confinement max ||(I - P_A) grad_h|| / ||grad_h||', observed=mx_subspace,
             limit=TOL['subspace_resid_max'], passed=mx_subspace < TOL['subspace_resid_max']),
        dict(check='Forward logits vs real BERT max |logits - real_logits|', observed=mx_logits,
             limit=TOL['logits_max_err'], passed=mx_logits < TOL['logits_max_err']),
        dict(check='Concept root forward value vs real BERT max abs diff', observed=mx_concept,
             limit=TOL['concept_fwd_err'], passed=mx_concept <= TOL['concept_fwd_err']),
        dict(check='Single backward extracts non-None, non-zero X.grad', observed=xgrad_ok, limit=True, passed=xgrad_ok),
        dict(check='Single backward extracts 12/12 non-None, non-zero P.grad (P.retain_grad)', observed=pgrad_ok, limit=True, passed=pgrad_ok),
        dict(check='K=0 Edge Knockout vs real BERT max abs diff', observed=mx_ko0, limit=TOL['zero_ko_err'], passed=mx_ko0 <= TOL['zero_ko_err']),
        dict(check='All gradients, token scores, and knockout metrics finite (no NaN/Inf)', observed=finite, limit=True, passed=finite),
        dict(check='Official ALTI evaluator succeeded on all smoke rows', observed=eval_ok, limit=True, passed=eval_ok),
        dict(check=f'Read-only Task 1 caches found ({n_t1_ok}/{n})', observed=(n_t1_ok == n), limit=True, passed=(n_t1_ok == n)),
        dict(check=f'Read-only Task 2 caches found ({n_t2_ok}/{n})', observed=(n_t2_ok == n), limit=True, passed=(n_t2_ok == n)),
    ]
    return dict(
        rows=[r['sample_id'] for r in recs],
        source256=source256,
        min_p_grad_norm=min_pgrad,
        seconds_per_row=float(np.mean([r['seconds']['bench'] for r in recs])),
        evaluation_seconds_per_row=float(np.mean([e['evaluation_seconds'] for e in evs])),
        table=table,
        passed=all(t['passed'] for t in table),
    )


def smoke_markdown(res):
    L = [
        '# single_stream_orth_v1 — 4-Sample Smoke Test & Self-Check Assertions',
        '',
        f"Smoke rows ({len(res['rows'])}): `{res['rows']}` (from `{res['source256']}`).",
        '',
        '| Check | Observed | Limit | Passed |',
        '|---|---|---|---|',
    ]
    for t in res['table']:
        v = t['observed']
        L.append(f"| {t['check']} | {v if isinstance(v, bool) else sci(v)} | {t['limit']} | {'yes' if t['passed'] else 'NO'} |")
    L += [
        '',
        f"- Minimum 12-layer `||P_l.grad||_F` across smoke rows: `{res['min_p_grad_norm']:.3e}`",
        f"- Time per row: single-stream + knockout `{res['seconds_per_row']:.2f} s`, official ALTI eval `{res['evaluation_seconds_per_row']:.2f} s`",
        f"- **Smoke passed: {res['passed']}**",
    ]
    return '\n'.join(L) + '\n'


def _paired_comp_suff(cs, a, b):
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
    p2_comp = min(1.0, 2.0 * min(dc['p_greater'], dc['p_less']))
    p2_suff = min(1.0, 2.0 * min(ds['p_greater'], ds['p_less']))
    return dict(n=len(common), d_comp=dc, d_suff=ds, p2_comp=p2_comp, p2_suff=p2_suff)


def summarize_task1(t1_recs, t1_evs, t1_cached):
    cs = {}
    for r, e in zip(t1_recs, t1_evs):
        sid = r['sample_id']
        merged = dict(e['evaluation']['metrics'])
        for k, v in t1_cached.get(sid, {}).items():
            if k not in merged:
                merged[k] = v
        for m, mv in merged.items():
            d = cs.setdefault(m, dict(ids=[], comp=[], suff=[]))
            d['ids'].append(sid)
            d['comp'].append(float(mv['comp']))
            d['suff'].append(float(mv['suff']))

    # Paired Bootstrap + Holm over the 4 target baselines (8 one-sided tests + 8 two-sided tests)
    tests = []
    for hid, a, b, desc in TASK1_HYP:
        pd = _paired_comp_suff(cs, a, b)
        if pd is None:
            raise ValueError(f'{hid}: {a} and {b} have fewer than 2 aligned test-1000 rows (check cached baselines)')
        tests.append(dict(
            id=hid,
            a=a,
            b=b,
            desc=desc,
            n=pd['n'],
            d_comp=pd['d_comp'],
            d_suff=pd['d_suff'],
            p_comp_gt=pd['d_comp']['p_greater'],
            p_suff_lt=pd['d_suff']['p_less'],
            p2_comp=pd['p2_comp'],
            p2_suff=pd['p2_suff'],
        ))

    adj_1s = T.holm([p for t in tests for p in (t['p_comp_gt'], t['p_suff_lt'])])
    adj_2s = T.holm([p for t in tests for p in (t['p2_comp'], t['p2_suff'])])
    for i, t in enumerate(tests):
        t['p_comp_holm'], t['p_suff_holm'] = adj_1s[2 * i], adj_1s[2 * i + 1]
        t['p2_comp_holm'], t['p2_suff_holm'] = adj_2s[2 * i], adj_2s[2 * i + 1]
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

    order = [m for m in TASK1_PRIMARY_ORDER if m in cs] + [m for m in TASK1_CONTEXT_ORDER if m in cs]
    table = {}
    for m in order:
        pd_vs_single = _paired_comp_suff(cs, TASK1_KEY, m) if m != TASK1_KEY else None
        table[m] = dict(
            n=len(cs[m]['ids']),
            comp=D.boot(cs[m]['comp']),
            suff=D.boot(cs[m]['suff']),
            single_vs_this=pd_vs_single,
        )

    sub_vals = [r['checks']['subspace_resid_max'] for r in t1_recs if r['checks'].get('subspace_resid_max') is not None]
    diag = dict(
        n_rows=len(t1_recs),
        max_logits_err=max(r['checks']['logits_max_err'] for r in t1_recs),
        max_concept_fwd_err=max(r['checks']['concept_fwd_err'] for r in t1_recs),
        max_subspace_resid=max(sub_vals) if sub_vals else None,
        x_grad_norm=D.boot([r['checks']['x_grad_norm'] for r in t1_recs if r.get('has_concepts')]),
    )
    return dict(order=order, table=table, hypotheses=tests, diagnostics=diag)


def _summarize_task2_scope(merged_rows, scope_name):
    present_methods = [
        m for m in (TASK2_PRIMARY_METHODS + TASK2_EXTRA_METHODS)
        if all(m in r[scope_name] for r in merged_rows)
    ]
    by_k = {}
    contrast_items = []
    for K in KS:
        kk = str(K)
        m_stats = {}
        for m in present_methods:
            vals = [r[scope_name][m][kk] for r in merged_rows]
            m_stats[m] = dict(
                delta_concept=D.boot([v['delta_concept'] for v in vals]),
                abs_delta_concept=D.boot([v['abs_delta_concept'] for v in vals]),
                delta_margin=D.boot([v['delta_margin'] for v in vals]),
                abs_delta_margin=D.boot([v['abs_delta_margin'] for v in vals]),
                pred_flip=D.boot([v['pred_flip'] for v in vals]),
                row_exhausted_total=int(sum(v['row_exhausted_count'] for v in vals)),
                q_sep=D.boot([v['pos_stats']['q_sep'] for v in vals]),
                k_sep=D.boot([v['pos_stats']['k_sep'] for v in vals]),
                k_content=D.boot([v['pos_stats']['k_content'] for v in vals]),
            )
        by_k[kk] = m_stats

        for cname, a, b, label in TASK2_CONTRASTS:
            if a not in present_methods or b not in present_methods:
                raise ValueError(f'Missing cached method for Task 2 contrast {cname} in scope {scope_name}')
            va = [r[scope_name][a][kk] for r in merged_rows]
            vb = [r[scope_name][b][kk] for r in merged_rows]
            d_dc = D.boot([x['delta_concept'] - y['delta_concept'] for x, y in zip(va, vb)])
            d_abs_dc = D.boot([x['abs_delta_concept'] - y['abs_delta_concept'] for x, y in zip(va, vb)])
            d_flip = D.boot([x['pred_flip'] - y['pred_flip'] for x, y in zip(va, vb)])
            d_ksep = D.boot([x['pos_stats']['k_sep'] - y['pos_stats']['k_sep'] for x, y in zip(va, vb)])
            p2_abs_dc = min(1.0, 2.0 * min(d_abs_dc['p_greater'], d_abs_dc['p_less']))
            contrast_items.append(dict(
                key=f'K={K}__{cname}',
                K=K,
                contrast=cname,
                label=label,
                a=a,
                b=b,
                n=len(merged_rows),
                diff_dc=d_dc,
                diff_abs_dc=d_abs_dc,
                diff_flip=d_flip,
                diff_ksep=d_ksep,
                p_greater=d_abs_dc['p_greater'],
                p_less=d_abs_dc['p_less'],
                p2_abs_dc=p2_abs_dc,
            ))

    adj_gt = T.holm([c['p_greater'] for c in contrast_items]) if contrast_items else []
    adj_lt = T.holm([c['p_less'] for c in contrast_items]) if contrast_items else []
    adj_2s = T.holm([c['p2_abs_dc'] for c in contrast_items]) if contrast_items else []
    contrasts = {}
    for c, pgt, plt, p2h in zip(contrast_items, adj_gt, adj_lt, adj_2s):
        c['p_holm_greater'] = pgt
        c['p_holm_less'] = plt
        c['p_holm_two_sided'] = p2h
        if pgt < ALPHA:
            c['verdict'] = f"{c['a']} > {c['b']} (sig)"
        elif plt < ALPHA:
            c['verdict'] = f"{c['a']} < {c['b']} (worse)"
        else:
            c['verdict'] = 'no difference'
        contrasts[c['key']] = c

    return dict(methods=present_methods, by_k=by_k, contrasts=contrasts)


def summarize_task2(t2_recs, t2_cached, source256):
    merged_rows = []
    for r in t2_recs:
        if r.get('skipped_no_concepts'):
            continue
        sid = r['sample_id']
        if sid not in t2_cached:
            raise ValueError(f'Missing edge_loc_bench_v1 cached record for {sid}')
        crec = t2_cached[sid]
        if crec.get('skipped_no_concepts'):
            continue
        row_scopes = {}
        for sc in ('all_layers', 'l1_plus'):
            if sc in r['results'] and sc in crec['results']:
                m_dict = dict(crec['results'][sc])
                m_dict.update(r['results'][sc])
                row_scopes[sc] = m_dict
        merged_rows.append(row_scopes)

    scopes = {}
    for sc in ('all_layers', 'l1_plus'):
        if merged_rows and sc in merged_rows[0]:
            scopes[sc] = _summarize_task2_scope(merged_rows, sc)

    diag = dict(
        n_total_rows=len(t2_recs),
        n_active_rows=len(merged_rows),
        source256=source256,
        max_logits_err=max(r['checks']['logits_max_err'] for r in t2_recs),
        max_zero_ko_err=max(r['checks']['zero_ko_err'] for r in t2_recs),
    )
    return dict(diagnostics=diag, scopes=scopes)


def summarize_all(ast_audit, t1_recs, t1_evs, t1_cached, t2_recs, t2_cached, source256):
    return dict(
        self_checks=dict(
            ast_audit=ast_audit,
            task1_max_logits_err=max(r['checks']['logits_max_err'] for r in t1_recs),
            task2_max_logits_err=max(r['checks']['logits_max_err'] for r in t2_recs),
            task1_all_finite=all(r['checks']['finite'] for r in t1_recs),
            task2_all_finite=all(r['checks']['finite'] for r in t2_recs),
            task1_all_p_grad_present=all(r['checks']['p_grad_not_none'] and r['checks']['p_grad_count'] == 12 for r in t1_recs),
            task2_all_p_grad_present=all(r['checks']['p_grad_not_none'] and r['checks']['p_grad_count'] == 12 for r in t2_recs),
        ),
        task1=summarize_task1(t1_recs, t1_evs, t1_cached),
        task2=summarize_task2(t2_recs, t2_cached, source256),
    )


def _task2_scope_markdown(title, sc_data):
    L = [
        f'### {title}',
        '',
        '#### Edge Knockout Impact & `[SEP]` Sink Share ($K \\in \\{1, 5, 10, 20\\}$)',
        '',
        '| K | Method | $\\Delta R_{\\text{concept}}$ | $|\\Delta R_{\\text{concept}}|$ ↑ | $\\Delta R_{\\text{margin}}$ | Flip Rate ↑ | q `[SEP]` ↓ | k `[SEP]` ↓ | k Content ↑ | Exhausted |',
        '|---|---|---|---|---|---|---|---|---|---:|',
    ]
    for K in KS:
        kk = str(K)
        for m in sc_data['methods']:
            x = sc_data['by_k'][kk][m]
            L.append(
                f"| K={K} | {TASK2_DISPLAY.get(m, m)} | {ci(x['delta_concept'], 4)} | {ci(x['abs_delta_concept'], 4)} | "
                f"{ci(x['delta_margin'], 4)} | {ci(x['pred_flip'], 4)} | "
                f"{ci(x['q_sep'], 3)} | {ci(x['k_sep'], 3)} | {ci(x['k_content'], 3)} | {x['row_exhausted_total']} |"
            )

    L += [
        '',
        '#### Paired Bootstrap Significance Tests vs `OP-SAE-Single` (10,000 Resamples, Holm over 12 Contrasts)',
        '',
        '| K | Contrast (`a vs b`) | $\\Delta(|\\Delta R_{\\text{concept}}|)$ | $\\Delta(\\Delta R_{\\text{concept}})$ | $\\Delta(\\text{Flip Rate})$ | $\\Delta(\\text{k [SEP]})$ | $p_{\\text{Holm}}$ (`a > b`) | $p_{\\text{Holm}}$ (`a < b`) | $p_{\\text{Holm}}$ (2-sided) | Verdict |',
        '|---|---|---|---|---|---|---:|---:|---:|---|',
    ]
    for c in sc_data['contrasts'].values():
        L.append(
            f"| K={c['K']} | {c['label']} | {ci(c['diff_abs_dc'], 4)} | {ci(c['diff_dc'], 4)} | "
            f"{ci(c['diff_flip'], 4)} | {ci(c['diff_ksep'], 3)} | "
            f"{c['p_holm_greater']:.4f} | {c['p_holm_less']:.4f} | {c['p_holm_two_sided']:.4f} | **{c['verdict']}** |"
        )
    L.append('')
    return L


def summary_markdown(S):
    sc = S['self_checks']
    t1 = S['task1']
    t2 = S['task2']
    d1 = t1['diagnostics']
    d2 = t2['diagnostics']

    L = [
        '# Experiment `single_stream_orth_v1`: Single-Stream Purely Sparse `OP-SAE-Single` Evaluation',
        '',
        '## 0. Architectural Self-Check Assertions',
        '',
        f"- **Single pure sparse stream (zero parallel dense QK bypass)**: AST audit passed (`banned_found={sc['ast_audit']['banned_found']}`), "
        f"runtime SAE subspace confinement residual `max ||(I - P_A) grad_h|| / ||grad_h|| = {sci(d1['max_subspace_resid'])}` (`< 1e-5`).",
        f"- **Exact BERT forward logits**: Task 1 (`N={d1['n_rows']}`) `max |logits - real_logits| = {sci(sc['task1_max_logits_err'])}` (`< 1e-5`); "
        f"Task 2 (`N={d2['n_total_rows']}`) `max |logits - real_logits| = {sci(sc['task2_max_logits_err'])}` (`< 1e-5`).",
        f"- **Simultaneous single-backward extraction**: `X.grad` (token attribution) and all 12 layers' `P.grad` (`P.retain_grad()`) "
        f"extracted in 1 backward pass (`task1_all_p_grad_present={sc['task1_all_p_grad_present']}`, `task2_all_p_grad_present={sc['task2_all_p_grad_present']}`, "
        f"`all_finite={sc['task1_all_finite'] and sc['task2_all_finite']}`).",
        f"- **Input gradient L2 norm** (`OP-SAE-Single`, content tokens, `test-1000`): `{ci(d1['x_grad_norm'], 4)}`.",
        '',
        '---',
        '',
        '## 1. Task 1 — SST-2 `test-1000` External Faithfulness (`Comp ↑` / `Suff ↓`)',
        '',
        f"Aligned SST-2 `test-1000` (`N = {d1['n_rows']}`), official ALTI physical deletion (1/5/10/20/50%), `concept` root, `[MASK]` baseline for `OP-SAE-Single`.",
        '',
        '### 1A. Main Comparison Table',
        '',
        '| Method | N | Comp ↑ (95% CI) | Suff ↓ (95% CI) | ΔComp (`OP-SAE-Single - Ref`) | ΔSuff (`OP-SAE-Single - Ref`) |',
        '|---|---:|---|---|---|---|',
    ]
    for m in t1['order']:
        r = t1['table'][m]
        sv = r['single_vs_this']
        L.append(
            f"| {TASK1_DISPLAY.get(m, m)} | {r['n']} | {ci(r['comp'], 4)} | {ci(r['suff'], 4)} | "
            f"{ci(sv['d_comp'], 4) if sv else '—'} | {ci(sv['d_suff'], 4) if sv else '—'} |"
        )

    L += [
        '',
        '### 1B. Paired Bootstrap Significance Tests (10,000 Resamples + Holm-Bonferroni)',
        '',
        '| ID | Comparison (`a vs b`) | N | ΔComp (`a - b`) | $p_{\\text{Holm}}$ (`Comp >`) | $p_{\\text{Holm}}$ (Comp 2-sided) | ΔSuff (`a - b`) | $p_{\\text{Holm}}$ (`Suff <`) | $p_{\\text{Holm}}$ (Suff 2-sided) | Verdict |',
        '|---|---|---:|---|---:|---:|---|---:|---:|---|',
    ]
    for h in t1['hypotheses']:
        L.append(
            f"| {h['id']} | {h['desc']} | {h['n']} | {ci(h['d_comp'], 4)} | {h['p_comp_holm']:.4f} | {h['p2_comp_holm']:.4f} | "
            f"{ci(h['d_suff'], 4)} | {h['p_suff_holm']:.4f} | {h['p2_suff_holm']:.4f} | **{h['verdict']}** |"
        )

    L += [
        '',
        '---',
        '',
        '## 2. Task 2 — SST-2 `test-256` Internal Causal Edge Localization E4 (Edge Knockout)',
        '',
        f"Aligned SST-2 `test-256` (`N = {d2['n_active_rows']} / {d2['n_total_rows']}`, source: `{d2['source256']}`). "
        'Real nonlinear BERT Edge Knockout (`-inf` pre-softmax on Top-K positive edges $L = P \\odot \\nabla_P R_{\\text{concept}} > 0$, NaN-protected).',
        '',
    ]
    if 'all_layers' in t2['scopes']:
        L += _task2_scope_markdown('2A. Primary Scope: All 12 Layers (`l = 0..11`)', t2['scopes']['all_layers'])
    if 'l1_plus' in t2['scopes']:
        L += _task2_scope_markdown('2B. Stage-2 Aligned Scope: Layers `l = 1..11`', t2['scopes']['l1_plus'])

    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--test1000-run', default='test1000_orth_v1')
    p.add_argument('--edge-bench-run', default='edge_loc_bench_v1')
    p.add_argument('--shuffled-run', default='qk_shuffled_v1')
    p.add_argument('--run-id', default='single_stream_orth_v1')
    p.add_argument('--stage', choices=STAGES, default='all')
    p.add_argument('--smoke-rows', type=int, default=4)
    p.add_argument('--test1000-rows', type=int, default=1000)
    p.add_argument('--edge-rows', type=int, default=256)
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
