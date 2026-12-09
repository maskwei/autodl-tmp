#!/usr/bin/env python3
"""Master Runner for unified_margin_v1: Margin-Rooted Single-Stream OP-SAE (Single) Unification.

Hard safety guardrails:
  - Never modifies any historical results/* directory; all outputs live under results/unified_margin_v1/.
  - Every new method/script passes 4-sample smoke assertions before full evaluation.
  - Main test-1000 table uses strictly root='margin' and [MASK] baseline for all methods (no dev-128 mixing).

Stages:
  smoke   : Phase 0 numerical parity + 4-sample smoke test across Tasks 1-5 -> smoke/complete.json
  task1   : GPU Efficiency & VRAM benchmark (batch_size=1 and 16, dev-128) -> 01_efficiency/
  task2   : SST-2 test-1000 main faithfulness table (margin root, [MASK]) + margin vs concept control -> 02_test1000_main/
  task3   : SST-2 dev-128 6-method rank-64 ablation + L11->L0 grad curves + P0-3 tau MVP -> 03_dev128_ablation_and_depth/
  task4   : SST-2 test-256 Edge Localization E4 (p_grad vs presoftmax_grad, l=0..11 & l=1..11, layer hist) -> 04_edge_loc_test256/
  task5   : SST-2 test-256 End-to-End 5-Arm QK Intervention (P0-4 controls A & B) -> 05_qk_intervention_test256/
  master  : Compile results/unified_margin_v1/SUMMARY_MASTER.md from Tasks 1-5
  all     : Run smoke -> task1 -> task2 -> task3 -> task4 -> task5 -> master
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import zlib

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
from sfc_alti import orth_sae_attribution as OS             # noqa: E402
from sfc_alti import qk_feature_interactions as QFI         # noqa: E402
from sfc_alti import unified_margin as UM                   # noqa: E402
from sfc_alti import wrapup_experiments as WE               # noqa: E402

STAGES = ['smoke', 'task1', 'task2', 'task3', 'task4', 'task5', 'master', 'all']
LAM = 1e-6
KS_EDGE = (1, 5, 10, 20)
KS_QK = (1, 5, 10)
TAUS = (1.0, 1.25, 1.5, 2.0)
ALPHA_SIG = 0.05
NOISE = D.NOISE

DISPLAY_NAME = {
    'BERT_Frozen': 'BERT-Frozen',
    'AttnLRP_NoSAE': 'AttnLRP (No-SAE)',
    'SAE_Vanilla': 'SAE-Vanilla',
    'OP_SAE_OV': 'OP-SAE (OV)',
    'OP_SAE_Single': '**OP-SAE (Single)**',
    'OP_SAE_Dual': 'OP-SAE (Dual)',
    'SAE_SpecNorm': 'SAE-SpecNorm',
    'PCA64_Orth': 'PCA64-Orth',
    'Top64_Neuron': 'Top64-Neuron',
    'RandOrth64': 'RandOrth64',
    'ALTI': 'ALTI (external)',
    'SFC_IG': 'SFC-IG (external)',
}

TASK1_CONFIGS = (
    ('BERT-Frozen', 'BERT_Frozen', True),
    ('AttnLRP (No-SAE)', 'AttnLRP_NoSAE', True),
    ('SAE-Vanilla', 'SAE_Vanilla', True),
    ('OP-SAE (OV) [CPU旧版]', 'OP_SAE_OV', False),
    ('OP-SAE (OV) [GPU新版]', 'OP_SAE_OV', True),
    ('OP-SAE (Single) [GPU新版]', 'OP_SAE_Single', True),
    ('OP-SAE (Dual) [GPU新版]', 'OP_SAE_Dual', True),
)

TASK2_HYP = (
    ('H1', 'OP_SAE_Single__margin', 'SAE_Vanilla__margin', 'OP-SAE (Single) vs SAE-Vanilla'),
    ('H2', 'OP_SAE_Single__margin', 'OP_SAE_OV__margin', 'OP-SAE (Single) vs OP-SAE (OV)'),
    ('H3', 'OP_SAE_Single__margin', 'OP_SAE_Dual__margin', 'OP-SAE (Single) vs OP-SAE (Dual)'),
    ('H4', 'OP_SAE_Single__margin', 'AttnLRP_NoSAE__margin', 'OP-SAE (Single) vs AttnLRP (No-SAE)'),
)

TASK4_CONTRASTS = (
    ('Single_vs_Vanilla', 'OP_SAE_Single', 'SAE_Vanilla', 'OP-SAE (Single) vs SAE-Vanilla'),
    ('Single_vs_OV', 'OP_SAE_Single', 'OP_SAE_OV', 'OP-SAE (Single) vs OP-SAE (OV)'),
    ('Single_vs_BERTFrozen', 'OP_SAE_Single', 'BERT_Frozen', 'OP-SAE (Single) vs BERT-Frozen'),
    ('Single_vs_AttnLRP', 'OP_SAE_Single', 'AttnLRP_NoSAE', 'OP-SAE (Single) vs AttnLRP (No-SAE)'),
)

TASK5_CONTRASTS = (
    ('Orig_vs_Shuffled', 'top_original', 'top_shuffled', 'Top-k Original vs Top-k Shuffled'),
    ('Orig_vs_Random', 'top_original', 'random_pairs', 'Top-k Original vs Random-k'),
    ('Orig_vs_MatchedDS_RandEdge', 'top_original', 'matched_ds_rand_edge', 'Top-k Original vs Matched-Δs Same-Layer Random-Edge (Ctrl A)'),
    ('FeatVec_Top_vs_RandNorm', 'featvec_top', 'featvec_rand_norm', 'Feature-Vector QK-Only Top vs Norm-Matched Random (Ctrl B)'),
)

say = RS.say
rid = RS.rid
ci = D.ci
fmt = D.fmt
sci = D.sci


def _tau_key(tau):
    return f'tau_{float(tau):.2f}'.replace('.', 'p')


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
    return dict(
        n=len(common),
        d_comp=dc,
        d_suff=ds,
        p2_comp=min(1.0, 2.0 * min(dc['p_greater'], dc['p_less'])),
        p2_suff=min(1.0, 2.0 * min(ds['p_greater'], ds['p_less'])),
    )


def _holm_comp_suff_tests(cs, hyp_list):
    tests = []
    for hid, a, b, desc in hyp_list:
        pd = _paired_comp_suff(cs, a, b)
        if pd is None:
            raise ValueError(f'{hid}: {a} and {b} have fewer than 2 common rows')
        tests.append(dict(
            id=hid, a=a, b=b, desc=desc, n=pd['n'],
            d_comp=pd['d_comp'], d_suff=pd['d_suff'],
            p_comp=pd['d_comp']['p_greater'], p_suff=pd['d_suff']['p_less'],
            p2_comp=pd['p2_comp'], p2_suff=pd['p2_suff'],
        ))
    adj_1s = T.holm([p for t in tests for p in (t['p_comp'], t['p_suff'])])
    adj_2s = T.holm([p for t in tests for p in (t['p2_comp'], t['p2_suff'])])
    for i, t in enumerate(tests):
        t['p_comp_holm'], t['p_suff_holm'] = adj_1s[2 * i], adj_1s[2 * i + 1]
        t['p2_comp_holm'], t['p2_suff_holm'] = adj_2s[2 * i], adj_2s[2 * i + 1]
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


class Runner(RS.Runner):
    """Master runner writing strictly under ROOT / 'results' / args.run_id (default unified_margin_v1)."""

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
        self.split_dir = self.set_dir / 'token_sources' / args.split_run
        self.pa_dir = self.set_dir / 'token_sources' / args.pa_ablation_run
        self.edge_bench_dir = self.set_dir / 'token_sources' / args.edge_bench_run
        self.shuffled_dir = self.set_dir / 'token_sources' / args.shuffled_run
        self.out = ROOT / 'results' / args.run_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.engine, self._f64, self._pca_bases = None, None, None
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
        self.parts = {l: dict(W_enc=self.saes[l].encoder.weight, b_enc=self.saes[l].encoder.bias,
                              D=self.saes[l].decoder.weight, c=self.saes[l].b_dec) for l in range(12)}
        identity = json.loads(json.dumps(self.identity_dict()))
        path = self.out / 'identity.json'
        if path.exists() and read_json(path) != identity:
            raise SystemExit(f'{path} differs: use a new --run-id')
        write_json(path, identity)
        self.id_hash = canonical_hash(identity)

    def identity_dict(self):
        a, c = self.args, self.common_identity()
        return dict(
            kind='unified_margin_v1',
            **c,
            split_run=a.split_run,
            pa_ablation_run=a.pa_ablation_run,
            edge_bench_run=a.edge_bench_run,
            shuffled_run=a.shuffled_run,
            dev_rows=a.dev_rows,
            test1000_rows=a.test1000_rows,
            edge_rows=a.edge_rows,
            smoke_rows=a.smoke_rows,
            lam=a.lam,
            taus=list(TAUS),
            ks_edge=list(KS_EDGE),
            ks_qk=list(KS_QK),
            exactness_tolerance=a.exactness_tolerance,
        )

    def test1000_rows(self):
        return T.Runner.test_rows(self)[: self.args.test1000_rows]

    def test256_rows(self):
        all_rows = T.Runner.test_rows(self)
        for p in (self.edge_bench_dir / 'sampled_rows.json', self.shuffled_dir / 'sampled_rows.json'):
            if p.exists():
                meta = read_json(p)
                indices = [int(i) for i in meta['indices']][: self.args.edge_rows]
                chosen = [all_rows[i] for i in indices]
                if [r['sample_id'] for r in chosen] != meta['sample_ids'][: self.args.edge_rows]:
                    raise RuntimeError(f'sample_ids mismatch against {p}')
                return chosen, str(p)
        raise FileNotFoundError('Missing sampled_rows.json in edge_loc_bench_v1 and qk_shuffled_v1')

    def split_record(self, row):
        p = self.split_dir / 'split' / 'rows' / rid(row) / 'record.json'
        return read_json(p) if p.exists() else None

    def ensure_pca_bases(self):
        if self._pca_bases is not None:
            return self._pca_bases
        for cand in (self.pa_dir / 'pca64_bases.pt', self.out / '03_dev128_ablation_and_depth' / 'pca64_bases.pt'):
            if cand.exists():
                self._pca_bases = torch.load(cand, map_location='cpu', weights_only=True)
                return self._pca_bases
        fit_rows = self.rows(self.args.dev_rows)
        layer_acts = {l: [] for l in range(12)}
        for row in fit_rows:
            fb, _, _ = self.graphs(row)
            for l in range(fb.L):
                layer_acts[l].append(fb.h[l].detach().cpu())
        bases, _ = WE.fit_layer_pca_bases(layer_acts, rank=64)
        out_p = self.out / '03_dev128_ablation_and_depth' / 'pca64_bases.pt'
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bases, out_p)
        self._pca_bases = bases
        return self._pca_bases

    def load_external_test1000_baselines(self, rows):
        """Read-only loader for ALTI and SFC-IG external baselines on test-1000."""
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
                m['ALTI'] = {k: float(old['ours'][k]['per_sample'][j]) for k in ('comp', 'suff')}
            ig_p = self.pipe / 'concept_ig' / 'formal' / sdir / 'official_metrics.json'
            if ig_p.exists():
                igm = read_json(ig_p)['evaluation']['metrics']['sfc_concept_ig']
                m['SFC_IG'] = {k: float(igm[k]) for k in ('comp', 'suff')}
            if m:
                out[sid] = m
        return out

    # ==================================================================================
    # Stage 0: 4-Sample Smoke Test & Phase 0 Numerical Parity Assertions
    # ==================================================================================
    def stage_smoke(self):
        dev_rows = self.rows(self.args.smoke_rows)
        rows256, _ = self.test256_rows()
        smoke_test = rows256[: self.args.smoke_rows]

        # 0.1 GPU Cholesky vs CPU float64 parity across all 12 layers on 4 rows
        max_abs_err = 0.0
        min_cos = 1.0
        max_fwd_err = 0.0
        for row in dev_rows:
            fb, _, _ = self.graphs(row)
            r_cpu = UM.unified_forward_backward(fb, self.tokenizer, 'OP_SAE_OV', root='margin', lam=self.args.lam, use_gpu_cholesky=False)
            r_gpu = UM.unified_forward_backward(fb, self.tokenizer, 'OP_SAE_OV', root='margin', lam=self.args.lam, use_gpu_cholesky=True)
            diff = float((r_cpu['grad_x'] - r_gpu['grad_x']).abs().max())
            va, vb = r_cpu['grad_x'].reshape(-1).double(), r_gpu['grad_x'].reshape(-1).double()
            cos = float((va @ vb) / (va.norm() * vb.norm()).clamp_min(1e-12))
            max_abs_err = max(max_abs_err, diff)
            min_cos = min(min_cos, cos)
            max_fwd_err = max(max_fwd_err, r_gpu['fwd_err'])
        if max_abs_err >= 1e-4 and min_cos <= 0.99999:
            raise AssertionError(f'GPU Cholesky parity failed: max_abs={max_abs_err:.3e}, min_cos={min_cos:.8f}')
        say(f'[PHASE 0.1] GPU Cholesky orth_splice vs CPU float64 (4 rows x 12 layers): max_abs={max_abs_err:.3e}, min_cos={min_cos:.8f}, fwd_err={max_fwd_err:.3e} -> PASSED')

        # 0.2 Single-head presoftmax_grad vs PyTorch autograd scores.grad
        torch.manual_seed(0)
        s_t = torch.randn(1, 1, 8, 8, requires_grad=True)
        w_t = torch.randn(1, 1, 8, 8)
        P_t = torch.softmax(s_t, dim=-1)
        P_t.retain_grad()
        (P_t * w_t).sum().backward()
        manual = QFI.compute_edge_scores_from_p_grad(P_t.detach(), P_t.grad.detach(), edge_score_mode='presoftmax_grad')
        presoft_err = float((manual - s_t.grad.detach()).abs().max())
        if presoft_err >= 1e-5:
            raise AssertionError(f'presoftmax_grad check failed: err={presoft_err:.3e}')
        say(f'[PHASE 0.2] presoftmax_grad vs autograd scores.grad: max_abs={presoft_err:.3e} < 1e-5 -> PASSED')

        # 0.3 4-sample end-to-end smoke across OP-SAE (Single) token + 12-layer P.grad + Task 4 + Task 5
        smoke_records = []
        for row in smoke_test:
            fb, _, _ = self.graphs(row)
            s_out = UM.unified_forward_backward(
                fb, self.tokenizer, 'OP_SAE_Single', root='margin', lam=self.args.lam,
                use_gpu_cholesky=True, pad_token_id=self.tokenizer.pad_token_id,
                retain_p_grad=True, record_layer_grads=True,
            )
            p_norms = [float(g.norm()) for g in s_out['p_grads']]
            if not s_out['finite'] or not all(v > 0.0 for v in p_norms):
                raise AssertionError(f"Smoke failed on {row['sample_id']}: finite={s_out['finite']}, p_norms={p_norms}")
            e4 = UM.evaluate_margin_edge_row(
                fb, self.tokenizer, methods=UM.EDGE_BENCH_METHODS, ks=(1, 5),
                lam=self.args.lam, use_gpu_cholesky=True, pad_token_id=self.tokenizer.pad_token_id,
                check_tol=self.args.exactness_tolerance,
            )
            if not e4['checks']['finite']:
                raise AssertionError(f"Task 4 smoke non-finite on {row['sample_id']}")
            e5 = UM.evaluate_qk_five_arms_row(
                fb, self.tokenizer, ks=(1, 5), top_pairs=10, n_ctrl=2,
                lam=self.args.lam, use_gpu_cholesky=True, pad_token_id=self.tokenizer.pad_token_id,
                seed=42,
            )
            if not e5['checks']['finite']:
                raise AssertionError(f"Task 5 smoke non-finite on {row['sample_id']}")
            smoke_records.append(dict(
                sample_id=row['sample_id'],
                fwd_err=s_out['fwd_err'],
                min_p_grad_norm=min(p_norms),
                e4_zero_ko_err=e4['checks']['zero_ko_err'],
                e5_zero_delta_err=e5['checks']['stage3_zero_delta_err'],
                e5_max_decomp_err=e5['checks']['stage2_max_decomp_err'],
            ))

        smoke_res = dict(
            identity=self.id_hash,
            written_unix=time.time(),
            gpu_vs_cpu_max_abs=max_abs_err,
            gpu_vs_cpu_min_cos=min_cos,
            presoftmax_grad_err=presoft_err,
            smoke_rows=smoke_records,
            passed=True,
        )
        d = self.out / 'smoke'
        write_json(d / 'smoke_summary.json', smoke_res)
        md = [
            '# unified_margin_v1 — Phase 0 Parity & 4-Sample Smoke Summary',
            '',
            f'- GPU Cholesky `orth_splice` vs CPU float64 (4 rows × 12 layers): `max_abs = {sci(max_abs_err)}`, `min_cos = {min_cos:.8f}` (**PASSED**)',
            f'- `presoftmax_grad` vs PyTorch autograd `scores.grad`: `max_abs = {sci(presoft_err)}` (`< 1e-5`, **PASSED**)',
            f'- 4-sample end-to-end smoke (OP-SAE Single + 12/12 non-zero `P.grad` + Task 4 + Task 5): **PASSED**',
        ]
        (d / 'smoke_summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time()))
        say('SMOKE PASSED: ready for Tasks 1-5.')

    # ==================================================================================
    # Task 1: GPU Efficiency & Peak VRAM Benchmark (01_efficiency/)
    # ==================================================================================
    def stage_task1(self):
        self.require('smoke')
        dev_rows = self.rows(self.args.dev_rows)
        texts = [r['text'] for r in dev_rows]
        device = self.cfg['device']
        max_len = int(self.cfg['max_length'])
        results = {}

        for bs in (1, 16):
            bs_rows = []
            for label, method, use_gpu in TASK1_CONFIGS:
                say(f'TASK1 efficiency: bs={bs} {label}')
                res = UM.benchmark_method_efficiency(
                    self.model, self.saes, self.parts, self.tokenizer,
                    texts, max_len, device, method=method,
                    batch_size=bs, warmup=5, lam=self.args.lam, use_gpu_cholesky=use_gpu,
                )
                res['label'] = label
                bs_rows.append(res)
            results[f'bs_{bs}'] = bs_rows

        d = self.out / '01_efficiency'
        d.mkdir(parents=True, exist_ok=True)
        out = dict(identity=self.id_hash, written_unix=time.time(), device=str(device), n_dev_rows=len(texts), results=results)
        write_json(d / 'summary.json', out)

        # Write CSV
        with (d / 'efficiency.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['batch_size', 'label', 'method', 'use_gpu_cholesky', 'n_samples', 'ms_per_sample', 'peak_vram_gb'])
            for bs_key in ('bs_1', 'bs_16'):
                for r in results[bs_key]:
                    w.writerow([r['batch_size'], r['label'], r['method'], r['use_gpu_cholesky'], r['n_samples'],
                                f"{r['ms_per_sample']:.3f}", f"{r['peak_vram_gb']:.4f}"])

        (d / 'summary.md').write_text(task1_markdown(out), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f'TASK1 complete -> {d / "summary.md"}')

    # ==================================================================================
    # Task 2: SST-2 test-1000 Main Table (margin root, [MASK]) + margin vs concept control
    # ==================================================================================
    def _task2_row(self, row):
        fb, fb_m, _ = self.graphs(row)
        t0 = time.time()
        scores = {}
        max_fwd_err = 0.0
        all_finite = True

        # 6 canonical methods: strictly root='margin' + [MASK] baseline
        for m in UM.CANONICAL_METHODS:
            res = UM.unified_forward_backward(
                fb_m, self.tokenizer, method=m, root='margin', lam=self.args.lam,
                use_gpu_cholesky=True, check_tol=self.args.exactness_tolerance,
            )
            scores[f'{m}__margin'] = res['token_scores'].tolist()
            max_fwd_err = max(max_fwd_err, res['fwd_err'])
            all_finite = all_finite and res['finite']

        # Consistency control sub-table: concept root ([MASK] baseline) for OP-SAE (Single) & OP-SAE (OV)
        if fb.concepts:
            for m in ('OP_SAE_Single', 'OP_SAE_OV'):
                res_c = UM.unified_forward_backward(
                    fb, self.tokenizer, method=m, root='concept', lam=self.args.lam,
                    use_gpu_cholesky=True, check_tol=self.args.exactness_tolerance,
                )
                scores[f'{m}__concept'] = res_c['token_scores'].tolist()
                max_fwd_err = max(max_fwd_err, res_c['fwd_err'])
                all_finite = all_finite and res_c['finite']

        return dict(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb.T,
            has_concepts=bool(fb.concepts),
            scores=scores,
            checks=dict(max_fwd_err=float(max_fwd_err), finite=bool(all_finite)),
            seconds=dict(scores=time.time() - t0),
        )

    def stage_task2(self):
        self.require('smoke')
        rows = self.test1000_rows()
        set_name = '02_test1000_main'
        self.loop(
            set_name,
            rows,
            self._task2_row,
            lambda row, rec: self.evaluate(set_name, row, rec['scores']),
            'TASK2_TEST1000',
        )
        recs = [read_json(self.out / set_name / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / set_name / 'rows' / rid(r) / 'official_metrics.json') for r in rows]
        ext = self.load_external_test1000_baselines(rows)
        S = summarize_task2(recs, evs, ext)
        S.update(identity=self.id_hash, rows=len(evs), written_unix=time.time())
        d = self.out / set_name
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(task2_markdown(S), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time(),
                                             verdicts={h['id']: h['verdict'] for h in S['hypotheses']}))
        say(f'TASK2 complete -> {d / "summary.md"}')

    # ==================================================================================
    # Task 3: dev-128 6-Method Ablation + L11->L0 Grad Curves + P0-3 Tau MVP
    # ==================================================================================
    def _task3_row(self, row):
        bases = self.ensure_pca_bases()
        _, fb_m, _ = self.graphs(row)
        sp = self.split_record(row)
        t0 = time.time()
        base_seed = 20261207 + (zlib.crc32(row['sample_id'].encode('utf-8')) % 100000)

        scores = {}
        layer_curves = {}
        grad_x0 = {}
        max_fwd_err = 0.0
        all_finite = True

        curve_methods = {'BERT_Frozen', 'SAE_Vanilla', 'OP_SAE_OV', 'OP_SAE_Single'}
        all_methods = tuple(dict.fromkeys(('BERT_Frozen',) + UM.ABLATION_METHODS))

        for m in all_methods:
            rec_lg = (m in curve_methods)
            res = UM.unified_forward_backward(
                fb_m, self.tokenizer, method=m, root='margin', lam=self.args.lam,
                use_gpu_cholesky=True, pca_bases=bases, rank=64, base_seed=base_seed,
                record_layer_grads=rec_lg, check_tol=self.args.exactness_tolerance,
            )
            scores[f'{m}__margin'] = res['token_scores'].tolist()
            grad_x0[m] = res['x_grad_norm']
            max_fwd_err = max(max_fwd_err, res['fwd_err'])
            all_finite = all_finite and res['finite']
            if rec_lg:
                layer_curves[m] = res['layer_grads']

        # Task 3C: P0-3 truncated energy-preserving orthogonal projection (tau > 1.0) on OP-SAE (Single)
        tau_grad_x0 = {'tau_1p00': grad_x0['OP_SAE_Single']}
        for tau in TAUS:
            if abs(tau - 1.0) < 1e-12:
                continue
            tk = _tau_key(tau)
            res_t = UM.unified_forward_backward(
                fb_m, self.tokenizer, method='OP_SAE_Single', root='margin', lam=self.args.lam,
                use_gpu_cholesky=True, tau=tau, check_tol=self.args.exactness_tolerance,
            )
            scores[f'OP_SAE_Single_{tk}__margin'] = res_t['token_scores'].tolist()
            tau_grad_x0[tk] = res_t['x_grad_norm']
            max_fwd_err = max(max_fwd_err, res_t['fwd_err'])
            all_finite = all_finite and res_t['finite']

        offline = {}
        if sp is not None and 'margin' in sp.get('roots', {}):
            offline['margin'] = dict(
                root_value=sp['root_values']['margin'],
                effects=sp['roots']['margin']['effects'],
            )
        return dict(
            sample_id=row['sample_id'],
            identity=self.id_hash,
            T=fb_m.T,
            scores=scores,
            grad_x0=grad_x0,
            tau_grad_x0=tau_grad_x0,
            layer_curves=layer_curves,
            offline=offline,
            checks=dict(max_fwd_err=float(max_fwd_err), finite=bool(all_finite)),
            seconds=dict(scores=time.time() - t0),
        )

    def stage_task3(self):
        self.require('smoke')
        self.ensure_pca_bases()
        rows = self.rows(self.args.dev_rows)
        set_name = '03_dev128_ablation_and_depth'
        self.loop(
            set_name,
            rows,
            self._task3_row,
            lambda row, rec: self.evaluate(set_name, row, rec['scores']),
            'TASK3_DEV128',
        )
        recs = [read_json(self.out / set_name / 'rows' / rid(r) / 'record.json') for r in rows]
        evs = [read_json(self.out / set_name / 'rows' / rid(r) / 'official_metrics.json') for r in rows]

        # Task 3C composite spectral norm on first 32 dev rows
        spec_path = self.out / set_name / 'dev32_spectrum.json'
        if spec_path.exists():
            spec_res = read_json(spec_path)
        else:
            say('TASK3C: computing 12-layer composite operator norm on dev-32 for tau in {1.0, 1.25, 1.5, 2.0}...')
            spec_rows = rows[: min(32, len(rows))]
            per_tau = {_tau_key(t): [] for t in TAUS}
            for i, row in enumerate(spec_rows, 1):
                _, fb_m, _ = self.graphs(row)
                for tau in TAUS:
                    val = UM.composite_spectral_norm_tau(fb_m, tau=tau, lam=self.args.lam, n_iters=25, seed=42 + i)
                    per_tau[_tau_key(tau)].append(val)
            spec_res = {tk: D.boot(vals) for tk, vals in per_tau.items()}
            write_json(spec_path, spec_res)

        S = summarize_task3(recs, evs, spec_res)
        S.update(identity=self.id_hash, rows=len(evs), written_unix=time.time())
        d = self.out / set_name
        write_json(d / 'summary.json', S)

        # Save Task 3B layerwise gradient curves CSV
        with (d / 'layer_grad_curves.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['method', 'layer', 'cls_l2_mean', 'cls_l2_lo', 'cls_l2_hi', 'content_l2_mean', 'content_l2_lo', 'content_l2_hi'])
            for m, rows_l in S['task3b_curves'].items():
                for x in rows_l:
                    w.writerow([m, x['layer_label'], f"{x['cls']['mean']:.6f}", f"{x['cls']['lo']:.6f}", f"{x['cls']['hi']:.6f}",
                                f"{x['content']['mean']:.6f}", f"{x['content']['lo']:.6f}", f"{x['content']['hi']:.6f}"])

        (d / 'summary.md').write_text(task3_markdown(S), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f'TASK3 complete -> {d / "summary.md"}')

    # ==================================================================================
    # Task 4: SST-2 test-256 Edge Localization E4 (margin root, p_grad vs presoftmax_grad)
    # ==================================================================================
    def _task4_row(self, row):
        _, fb_m, _ = self.graphs(row)
        t0 = time.time()
        res = UM.evaluate_margin_edge_row(
            fb_m,
            self.tokenizer,
            methods=UM.EDGE_BENCH_METHODS,
            ks=KS_EDGE,
            lam=self.args.lam,
            use_gpu_cholesky=True,
            pad_token_id=self.tokenizer.pad_token_id,
            check_tol=self.args.exactness_tolerance,
        )
        res.update(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb_m.T,
            seconds=dict(bench=time.time() - t0),
        )
        return res

    def stage_task4(self):
        self.require('smoke')
        rows, src = self.test256_rows()
        set_name = '04_edge_loc_test256'
        self.loop(set_name, rows, self._task4_row, lambda r, rec: None, 'TASK4_EDGE256')
        recs = [read_json(self.out / set_name / 'rows' / rid(r) / 'record.json') for r in rows]
        S = summarize_task4(recs, src)
        S.update(identity=self.id_hash, rows=len(recs), written_unix=time.time())
        d = self.out / set_name
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(task4_markdown(S), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f'TASK4 complete -> {d / "summary.md"}')

    # ==================================================================================
    # Task 5: SST-2 test-256 End-to-End 5-Arm QK Feature-Pair Intervention (P0-4)
    # ==================================================================================
    def _task5_row(self, row):
        _, fb_m, _ = self.graphs(row)
        t0 = time.time()
        seed = 20261207 + (zlib.crc32(row['sample_id'].encode('utf-8')) % 100000)
        res = UM.evaluate_qk_five_arms_row(
            fb_m,
            self.tokenizer,
            ks=KS_QK,
            top_pairs=10,
            n_ctrl=5,
            lam=self.args.lam,
            use_gpu_cholesky=True,
            pad_token_id=self.tokenizer.pad_token_id,
            seed=seed,
        )
        res.update(
            sample_id=row['sample_id'],
            original_index=row['original_index'],
            identity=self.id_hash,
            T=fb_m.T,
            seconds=dict(qk=time.time() - t0),
        )
        return res

    def stage_task5(self):
        self.require('smoke')
        rows, src = self.test256_rows()
        set_name = '05_qk_intervention_test256'
        self.loop(set_name, rows, self._task5_row, lambda r, rec: None, 'TASK5_QK256')
        recs = [read_json(self.out / set_name / 'rows' / rid(r) / 'record.json') for r in rows]
        S = summarize_task5(recs, src)
        S.update(identity=self.id_hash, rows=len(recs), written_unix=time.time())
        d = self.out / set_name
        write_json(d / 'summary.json', S)
        (d / 'summary.md').write_text(task5_markdown(S), encoding='utf-8')
        write_json(d / 'complete.json', dict(identity=self.id_hash, written_unix=time.time()))
        say(f'TASK5 complete -> {d / "summary.md"}')

    # ==================================================================================
    # Master Report Compiler: results/unified_margin_v1/SUMMARY_MASTER.md
    # ==================================================================================
    def stage_master(self):
        parts = {}
        for k, rel in (
            ('smoke', 'smoke/smoke_summary.json'),
            ('task1', '01_efficiency/summary.json'),
            ('task2', '02_test1000_main/summary.json'),
            ('task3', '03_dev128_ablation_and_depth/summary.json'),
            ('task4', '04_edge_loc_test256/summary.json'),
            ('task5', '05_qk_intervention_test256/summary.json'),
        ):
            p = self.out / rel
            if p.exists():
                parts[k] = read_json(p)
        md = build_master_markdown(parts)
        out_md = self.out / 'SUMMARY_MASTER.md'
        out_md.write_text(md, encoding='utf-8')
        say(f'MASTER SUMMARY written -> {out_md}')

    def stage_all(self):
        self.stage_smoke()
        self.stage_task1()
        self.stage_task2()
        self.stage_task3()
        self.stage_task4()
        self.stage_task5()
        self.stage_master()


# ====================================================================================
# Summarization & Markdown Functions (Tasks 1–5 + Master)
# ====================================================================================
def task1_markdown(out):
    L = [
        '# Task 1 — GPU Efficiency & Peak VRAM Benchmark (`dev-128`, `margin` root)',
        '',
        f"Device: `{out['device']}`, samples: `{out['n_dev_rows']}` (5 warmup iterations before `torch.cuda.Event` timing).",
        '',
    ]
    for bs_key, title in (('bs_1', 'batch_size = 1'), ('bs_16', 'batch_size = 16')):
        L += [f'## {title}', '', '| Config | ms / sample | Speedup vs CPU Old | Ratio vs SAE-Vanilla | Peak VRAM (GB) |', '|---|---:|---:|---:|---:|']
        rows = out['results'][bs_key]
        cpu_ms = next((r['ms_per_sample'] for r in rows if r['method'] == 'OP_SAE_OV' and not r['use_gpu_cholesky']), None)
        van_ms = next((r['ms_per_sample'] for r in rows if r['method'] == 'SAE_Vanilla'), None)
        for r in rows:
            sp = f"{cpu_ms / max(1e-9, r['ms_per_sample']):.2f}x" if cpu_ms else '—'
            vr = f"{r['ms_per_sample'] / max(1e-9, van_ms):.2f}x" if van_ms else '—'
            L.append(f"| {r['label']} | {r['ms_per_sample']:.2f} | {sp} | {vr} | {r['peak_vram_gb']:.3f} |")
        L.append('')
    return '\n'.join(L) + '\n'


def summarize_task2(recs, evs, ext):
    cs = {}
    for r, e in zip(recs, evs):
        sid = r['sample_id']
        merged = dict(e['evaluation']['metrics'])
        for ek, ev in ext.get(sid, {}).items():
            merged[ek] = ev
        for m, mv in merged.items():
            d = cs.setdefault(m, dict(ids=[], comp=[], suff=[]))
            d['ids'].append(sid)
            d['comp'].append(float(mv['comp']))
            d['suff'].append(float(mv['suff']))

    tests = _holm_comp_suff_tests(cs, TASK2_HYP)
    main_order = [f'{m}__margin' for m in UM.CANONICAL_METHODS] + [k for k in ('ALTI', 'SFC_IG') if k in cs]
    table = {}
    for k in main_order:
        table[k] = dict(
            n=len(cs[k]['ids']),
            comp=D.boot(cs[k]['comp']),
            suff=D.boot(cs[k]['suff']),
            single_vs_this=_paired_comp_suff(cs, 'OP_SAE_Single__margin', k) if k != 'OP_SAE_Single__margin' else None,
        )

    root_ctrl = {}
    for m in ('OP_SAE_Single', 'OP_SAE_OV'):
        km, kc = f'{m}__margin', f'{m}__concept'
        if km in cs and kc in cs:
            root_ctrl[m] = dict(
                margin=dict(comp=D.boot(cs[km]['comp']), suff=D.boot(cs[km]['suff'])),
                concept=dict(comp=D.boot(cs[kc]['comp']), suff=D.boot(cs[kc]['suff'])),
                diff=_paired_comp_suff(cs, km, kc),
            )
    return dict(order=main_order, table=table, hypotheses=tests, root_control=root_ctrl)


def task2_markdown(S):
    L = [
        '# Task 2 — SST-2 `test-1000` Main Faithfulness Table (`root=margin`, `[MASK]` Baseline)',
        '',
        f"Rows: {S['rows']}. Official ALTI physical word deletion (1/5/10/20/50%). Paired Bootstrap 95% CI (10,000 resamples) + Holm-Bonferroni.",
        '',
        '## 1. Main Comparison Table (Unified `margin` Root & `[MASK]` Baseline)',
        '',
        '| Method | N | Comp ↑ (95% CI) | Suff ↓ (95% CI) | ΔComp (`Single - Ref`) | ΔSuff (`Single - Ref`) |',
        '|---|---:|---|---|---|---|',
    ]
    for k in S['order']:
        r = S['table'][k]
        base_m = k.replace('__margin', '')
        sv = r['single_vs_this']
        L.append(
            f"| {DISPLAY_NAME.get(base_m, k)} | {r['n']} | {ci(r['comp'], 4)} | {ci(r['suff'], 4)} | "
            f"{ci(sv['d_comp'], 4) if sv else '—'} | {ci(sv['d_suff'], 4) if sv else '—'} |"
        )
    L += [
        '',
        '## 2. Paired Bootstrap Significance Tests (`OP-SAE (Single)` vs Baselines, Holm over 8 Tests)',
        '',
        '| ID | Comparison | N | ΔComp | $p_{\\text{Holm}}$ (>) | ΔSuff | $p_{\\text{Holm}}$ (<) | Verdict |',
        '|---|---|---:|---|---:|---|---:|---|',
    ]
    for h in S['hypotheses']:
        L.append(
            f"| {h['id']} | {h['desc']} | {h['n']} | {ci(h['d_comp'], 4)} | {h['p_comp_holm']:.4f} | "
            f"{ci(h['d_suff'], 4)} | {h['p_suff_holm']:.4f} | **{h['verdict']}** |"
        )
    if S.get('root_control'):
        L += [
            '',
            '## 3. Root Consistency Control (`margin` vs `concept`, Same `[MASK]` Baseline)',
            '',
            '| Method | Margin Comp ↑ | Concept Comp ↑ | ΔComp (`margin - concept`) | Margin Suff ↓ | Concept Suff ↓ | ΔSuff (`margin - concept`) |',
            '|---|---|---|---|---|---|---|',
        ]
        for m, rc in S['root_control'].items():
            L.append(
                f"| {DISPLAY_NAME.get(m, m)} | {ci(rc['margin']['comp'], 4)} | {ci(rc['concept']['comp'], 4)} | "
                f"{ci(rc['diff']['d_comp'], 4)} | {ci(rc['margin']['suff'], 4)} | {ci(rc['concept']['suff'], 4)} | "
                f"{ci(rc['diff']['d_suff'], 4)} |"
            )
    return '\n'.join(L) + '\n'


def summarize_task3(recs, evs, spec_res):
    cs = {}
    for e in evs:
        for m, mv in e['evaluation']['metrics'].items():
            d = cs.setdefault(m, dict(ids=[], comp=[], suff=[]))
            d['ids'].append(e['sample_id'])
            d['comp'].append(float(mv['comp']))
            d['suff'].append(float(mv['suff']))

    def _triplet_stats(score_key):
        trips = []
        for r in recs:
            off = r.get('offline', {}).get('margin')
            if off is None or 'del' not in off['effects']:
                continue
            floor = NOISE * max(1.0, abs(off['root_value']))
            trips.append(UM.anti_vanishing_triplet(
                r['scores'][score_key],
                r['scores']['AttnLRP_NoSAE__margin'],
                off['effects']['del'],
                floor,
            ))
        if not trips:
            return None
        return dict(
            rho=D.boot([x['spearman'] for x in trips]),
            mag_ratio=D.boot([x['mag_ratio'] for x in trips]),
            cosine_vs_ref=D.boot([x['cosine_vs_ref'] for x in trips]),
            nae=D.boot([x['nae'] for x in trips]),
        )

    task3a = {}
    for m in UM.ABLATION_METHODS:
        k = f'{m}__margin'
        task3a[m] = dict(
            comp=D.boot(cs[k]['comp']),
            suff=D.boot(cs[k]['suff']),
            grad_x0=D.boot([r['grad_x0'][m] for r in recs]),
            triplet=_triplet_stats(k),
        )

    # Task 3B: L11 -> L0 + x0 gradient L2 curves
    task3b = {}
    for m in ('BERT_Frozen', 'SAE_Vanilla', 'OP_SAE_OV', 'OP_SAE_Single'):
        by_layer = {}
        for r in recs:
            for item in r['layer_curves'][m]:
                by_layer.setdefault(item['layer'], dict(cls=[], content=[])).get('cls').append(item['cls_l2'])
                by_layer[item['layer']]['content'].append(item['content_l2'])
        ordered_layers = list(range(11, -1, -1)) + [-1]
        task3b[m] = [
            dict(
                layer=l,
                layer_label='x0' if l == -1 else f'L{l}',
                cls=D.boot(by_layer[l]['cls']),
                content=D.boot(by_layer[l]['content']),
            )
            for l in ordered_layers if l in by_layer
        ]

    # Task 3C: tau sweep
    task3c = []
    bert_x0_mean = float(np.mean([r['grad_x0']['BERT_Frozen'] for r in recs]))
    for tau in TAUS:
        tk = _tau_key(tau)
        k = 'OP_SAE_Single__margin' if abs(tau - 1.0) < 1e-12 else f'OP_SAE_Single_{tk}__margin'
        gx = D.boot([r['tau_grad_x0'][tk] for r in recs])
        task3c.append(dict(
            tau=float(tau),
            key=tk,
            comp=D.boot(cs[k]['comp']),
            suff=D.boot(cs[k]['suff']),
            grad_x0=gx,
            atten_vs_bert=float(bert_x0_mean / max(1e-12, gx['mean'])),
            comp_spec_dev32=spec_res.get(tk),
            triplet=_triplet_stats(k),
        ))

    return dict(task3a=task3a, task3b_curves=task3b, task3c_tau=task3c)


def task3_markdown(S):
    L = [
        '# Task 3 — SST-2 `dev-128` 6-Method Rank-64 Ablation, Depth Attenuation & P0-3 Tau MVP (`margin` root)',
        '',
        '## 3A. 6-Method Rank-64 Ablation + Single-Stream (`margin` Root, `[MASK]` Baseline)',
        '',
        '| Method | Comp ↑ | Suff ↓ | ρ vs E_del ↑ | Mag Ratio | Cosine vs AttnLRP | NAE ↓ | ||∇x0||_2 |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for m in UM.ABLATION_METHODS:
        x = S['task3a'][m]
        tr = x['triplet']
        L.append(
            f"| {DISPLAY_NAME.get(m, m)} | {ci(x['comp'], 4)} | {ci(x['suff'], 4)} | "
            f"{ci(tr['rho'], 3) if tr else '—'} | {ci(tr['mag_ratio'], 3) if tr else '—'} | "
            f"{ci(tr['cosine_vs_ref'], 3) if tr else '—'} | {ci(tr['nae'], 3) if tr else '—'} | {ci(x['grad_x0'], 3)} |"
        )

    L += [
        '',
        '## 3B. Layerwise Gradient L2 Attenuation Curves (L11 → L0 → x0, Content Token Mean)',
        '',
        '| Layer | BERT-Frozen (content) | SAE-Vanilla (content) | OP-SAE (OV) (content) | OP-SAE (Single) (content) | OP-SAE (Single) ([CLS]) |',
        '|---|---|---|---|---|---|',
    ]
    n_l = len(S['task3b_curves']['BERT_Frozen'])
    for i in range(n_l):
        lbl = S['task3b_curves']['BERT_Frozen'][i]['layer_label']
        L.append(
            f"| {lbl} | {ci(S['task3b_curves']['BERT_Frozen'][i]['content'], 4)} | "
            f"{ci(S['task3b_curves']['SAE_Vanilla'][i]['content'], 4)} | "
            f"{ci(S['task3b_curves']['OP_SAE_OV'][i]['content'], 4)} | "
            f"{ci(S['task3b_curves']['OP_SAE_Single'][i]['content'], 4)} | "
            f"{ci(S['task3b_curves']['OP_SAE_Single'][i]['cls'], 4)} |"
        )

    L += [
        '',
        '## 3C. P0-3 Truncated Energy-Preserving Orthogonal Projection MVP (`dev-128` only)',
        '',
        '| τ | Comp ↑ | Suff ↓ | Mag Ratio | Cosine vs AttnLRP | NAE ↓ | ||∇x0||_2 | Atten vs BERT | dev-32 σ_max(J) |',
        '|---:|---|---|---|---|---|---|---:|---|',
    ]
    for x in S['task3c_tau']:
        tr = x['triplet']
        L.append(
            f"| {x['tau']:.2f} | {ci(x['comp'], 4)} | {ci(x['suff'], 4)} | "
            f"{ci(tr['mag_ratio'], 3) if tr else '—'} | {ci(tr['cosine_vs_ref'], 3) if tr else '—'} | "
            f"{ci(tr['nae'], 3) if tr else '—'} | {ci(x['grad_x0'], 4)} | {x['atten_vs_bert']:.2f}x | "
            f"{ci(x['comp_spec_dev32'], 2) if x['comp_spec_dev32'] else '—'} |"
        )
    return '\n'.join(L) + '\n'


def summarize_task4(recs, src):
    out = dict(source=src, modes={}, layer_hist={})
    for mode in QFI.EDGE_SCORE_MODES:
        out['modes'][mode] = {}
        # Aggregate Top-20 layer histogram proportions
        hist_m = {}
        for m in UM.EDGE_BENCH_METHODS:
            counts = np.sum([r['layer_hist'][mode][m] for r in recs], axis=0)
            tot = max(1, int(counts.sum()))
            hist_m[m] = [float(c / tot) for c in counts]
        out['layer_hist'][mode] = hist_m

        for scope in ('all_layers', 'l1_plus'):
            by_k = {}
            contrast_items = []
            for K in KS_EDGE:
                kk = str(K)
                m_stats = {}
                for m in UM.EDGE_BENCH_METHODS:
                    vals = [r['results'][mode][scope][m][kk] for r in recs]
                    m_stats[m] = dict(
                        delta_margin=D.boot([v['delta_margin'] for v in vals]),
                        abs_delta_margin=D.boot([v['abs_delta_margin'] for v in vals]),
                        pred_flip=D.boot([v['pred_flip'] for v in vals]),
                        q_sep=D.boot([v['pos_stats']['q_sep'] for v in vals]),
                        k_sep=D.boot([v['pos_stats']['k_sep'] for v in vals]),
                        k_content=D.boot([v['pos_stats']['k_content'] for v in vals]),
                        exhausted=int(sum(v['row_exhausted_count'] for v in vals)),
                    )
                by_k[kk] = m_stats

                for cname, a, b, label in TASK4_CONTRASTS:
                    va = [r['results'][mode][scope][a][kk] for r in recs]
                    vb = [r['results'][mode][scope][b][kk] for r in recs]
                    d_abs = D.boot([x['abs_delta_margin'] - y['abs_delta_margin'] for x, y in zip(va, vb)])
                    d_dir = D.boot([x['delta_margin'] - y['delta_margin'] for x, y in zip(va, vb)])
                    d_flip = D.boot([x['pred_flip'] - y['pred_flip'] for x, y in zip(va, vb)])
                    contrast_items.append(dict(
                        key=f'K={K}__{cname}', K=K, label=label, a=a, b=b,
                        diff_abs_dm=d_abs, diff_dm=d_dir, diff_flip=d_flip,
                        p_gt=d_abs['p_greater'], p_lt=d_abs['p_less'],
                    ))
            adj_gt = T.holm([c['p_gt'] for c in contrast_items])
            adj_lt = T.holm([c['p_lt'] for c in contrast_items])
            contrasts = {}
            for c, pgt, plt in zip(contrast_items, adj_gt, adj_lt):
                c['p_holm_gt'], c['p_holm_lt'] = pgt, plt
                c['verdict'] = f"{c['a']} > {c['b']} (sig)" if pgt < ALPHA_SIG else (f"{c['a']} < {c['b']} (worse)" if plt < ALPHA_SIG else 'no difference')
                contrasts[c['key']] = c
            out['modes'][mode][scope] = dict(by_k=by_k, contrasts=contrasts)

    # Direct A/B comparison: presoftmax_grad vs p_grad for each method on all_layers
    ab_ablation = {}
    for m in UM.EDGE_BENCH_METHODS:
        ab_ablation[m] = {}
        for K in KS_EDGE:
            kk = str(K)
            vp = [r['results']['presoftmax_grad']['all_layers'][m][kk] for r in recs]
            vo = [r['results']['p_grad']['all_layers'][m][kk] for r in recs]
            ab_ablation[m][kk] = dict(
                diff_abs_dm=D.boot([x['abs_delta_margin'] - y['abs_delta_margin'] for x, y in zip(vp, vo)]),
                diff_dm=D.boot([x['delta_margin'] - y['delta_margin'] for x, y in zip(vp, vo)]),
            )
    out['presoft_vs_pgrad'] = ab_ablation
    return out


def task4_markdown(S):
    L = [
        '# Task 4 — SST-2 `test-256` Edge Localization E4 (`root=margin`, `p_grad` vs `presoftmax_grad`)',
        '',
        f"Rows: {S['rows']} (aligned with `{S['source']}`).",
        '',
    ]
    for mode in ('presoftmax_grad', 'p_grad'):
        L.append(f'## Mode: `{mode}`')
        L.append('')
        for scope, stitle in (('all_layers', 'All 12 Layers (`l = 0..11`)'), ('l1_plus', 'Excluding L0 (`l = 1..11`)')):
            sc = S['modes'][mode][scope]
            L += [
                f'### {stitle}',
                '',
                '| K | Method | $\\Delta R_{\\text{margin}}$ | $|\\Delta R_{\\text{margin}}|$ ↑ | Flip Rate ↑ | q `[SEP]` ↓ | k `[SEP]` ↓ | k Content ↑ |',
                '|---|---|---|---|---|---|---|---|',
            ]
            for K in KS_EDGE:
                kk = str(K)
                for m in UM.EDGE_BENCH_METHODS:
                    x = sc['by_k'][kk][m]
                    L.append(
                        f"| K={K} | {DISPLAY_NAME.get(m, m)} | {ci(x['delta_margin'], 4)} | {ci(x['abs_delta_margin'], 4)} | "
                        f"{ci(x['pred_flip'], 4)} | {ci(x['q_sep'], 3)} | {ci(x['k_sep'], 3)} | {ci(x['k_content'], 3)} |"
                    )
            L += ['', '| K | Contrast | Δ(|ΔR_margin|) | Δ(ΔR_margin) | p_Holm (>) | p_Holm (<) | Verdict |', '|---|---|---|---|---:|---:|---|']
            for c in sc['contrasts'].values():
                L.append(
                    f"| K={c['K']} | {c['label']} | {ci(c['diff_abs_dm'], 4)} | {ci(c['diff_dm'], 4)} | "
                    f"{c['p_holm_gt']:.4f} | {c['p_holm_lt']:.4f} | **{c['verdict']}** |"
                )
            L.append('')

        L += ['### Top-20 Edge Layer Distribution Histogram (`l = 0..11`, Share %)', '', '| Method | ' + ' | '.join(f'L{l}' for l in range(12)) + ' |', '|---|' + '---:|' * 12]
        for m in UM.EDGE_BENCH_METHODS:
            shares = S['layer_hist'][mode][m]
            L.append(f"| {DISPLAY_NAME.get(m, m)} | " + ' | '.join(f'{100.0 * v:.1f}%' for v in shares) + ' |')
        L.append('')

    L += ['## Formula A/B Summary: `presoftmax_grad` minus `p_grad` (`l = 0..11`)', '', '| Method | K=1 Δ(|ΔR|) | K=5 Δ(|ΔR|) | K=10 Δ(|ΔR|) | K=20 Δ(|ΔR|) |', '|---|---|---|---|---|']
    for m in UM.EDGE_BENCH_METHODS:
        ab = S['presoft_vs_pgrad'][m]
        L.append(f"| {DISPLAY_NAME.get(m, m)} | " + ' | '.join(ci(ab[str(K)]['diff_abs_dm'], 4) for K in KS_EDGE) + ' |')
    return '\n'.join(L) + '\n'


def summarize_task5(recs, src):
    arms = ('top_original', 'top_shuffled', 'random_pairs', 'matched_ds_rand_edge', 'featvec_top', 'featvec_rand_norm')
    by_k = {}
    contrast_items = []
    for K in KS_QK:
        kk = str(K)
        valid = [r for r in recs if kk in r['cumulative']]
        by_k[kk] = {
            arm: dict(
                delta_margin=D.boot([r['cumulative'][kk][arm]['delta_margin'] for r in valid]),
                abs_delta_margin=D.boot([r['cumulative'][kk][arm]['abs_delta_margin'] for r in valid]),
                pred_flip=D.boot([r['cumulative'][kk][arm]['pred_flip'] for r in valid]),
            )
            for arm in arms
        }
        for cname, a, b, label in TASK5_CONTRASTS:
            d_abs = D.boot([r['cumulative'][kk][a]['abs_delta_margin'] - r['cumulative'][kk][b]['abs_delta_margin'] for r in valid])
            d_dir = D.boot([r['cumulative'][kk][a]['delta_margin'] - r['cumulative'][kk][b]['delta_margin'] for r in valid])
            contrast_items.append(dict(
                key=f'K={K}__{cname}', K=K, label=label, a=a, b=b, n=len(valid),
                diff_abs_dm=d_abs, diff_dm=d_dir, p_gt=d_abs['p_greater'],
            ))
    adj = T.holm([c['p_gt'] for c in contrast_items]) if contrast_items else []
    contrasts = {}
    for c, ph in zip(contrast_items, adj):
        c['p_holm'] = ph
        c['verdict'] = 'win (sig)' if ph < ALPHA_SIG else 'no difference'
        contrasts[c['key']] = c
    return dict(source=src, by_k=by_k, contrasts=contrasts)


def task5_markdown(S):
    arm_labels = {
        'top_original': '**1. Top-k Original**',
        'top_shuffled': '2. Top-k Shuffled',
        'random_pairs': '3. Random-k',
        'matched_ds_rand_edge': '4. Matched-Δs Same-Layer Random-Edge (Ctrl A)',
        'featvec_top': '**5a. Feature-Vector QK-Only Top (Ctrl B)**',
        'featvec_rand_norm': '5b. Feature-Vector Norm-Matched Random (Ctrl B)',
    }
    L = [
        '# Task 5 — SST-2 `test-256` End-to-End 5-Arm QK Feature-Pair Intervention (`OP-SAE (Single)` → Stage 2 → Stage 3)',
        '',
        f"Rows: {S['rows']} (aligned with `{S['source']}`). Evaluation target: `ΔR_margin` (real nonlinear BERT, OV untouched).",
        '',
        '## 1. 5-Arm Causal Intervention Table',
        '',
        '| K | Arm | $\\Delta R_{\\text{margin}}$ | $|\\Delta R_{\\text{margin}}|$ ↑ | Flip Rate ↑ |',
        '|---|---|---|---|---|',
    ]
    for K in KS_QK:
        kk = str(K)
        for arm, lbl in arm_labels.items():
            x = S['by_k'][kk][arm]
            L.append(f"| K={K} | {lbl} | {ci(x['delta_margin'], 4)} | {ci(x['abs_delta_margin'], 4)} | {ci(x['pred_flip'], 4)} |")

    L += [
        '',
        '## 2. Paired Bootstrap Significance Tests (10,000 Resamples, Holm over 12 Contrasts)',
        '',
        '| K | Contrast | N | Δ(|ΔR_margin|) | Δ(ΔR_margin) | $p_{\\text{Holm}}$ (>) | Verdict |',
        '|---|---|---:|---|---|---:|---|',
    ]
    for c in S['contrasts'].values():
        L.append(
            f"| K={c['K']} | {c['label']} | {c['n']} | {ci(c['diff_abs_dm'], 4)} | {ci(c['diff_dm'], 4)} | {c['p_holm']:.4f} | **{c['verdict']}** |"
        )
    return '\n'.join(L) + '\n'


def build_master_markdown(parts):
    L = [
        '# `unified_margin_v1` — Master Experimental Summary & Red-Team Audit Verdicts',
        '',
        'All results below are strictly aligned to **`root = margin`** and **`[MASK]` baseline**, with **`OP-SAE (Single)`** as the primary single-stream purely sparse architecture.',
        '',
        '## 0. Red-Team Audit Verification Verdicts (P1-3 / P0-1 / P0-2 / P0-3 / P0-4)',
        '',
        '| Audit Item | Quantitative Outcome | Status |',
        '|---|---|---|',
    ]
    if 'smoke' in parts and 'task1' in parts:
        sm = parts['smoke']
        bs1 = parts['task1']['results']['bs_1']
        cpu_ms = next((r['ms_per_sample'] for r in bs1 if r['method'] == 'OP_SAE_OV' and not r['use_gpu_cholesky']), None)
        gpu_ms = next((r['ms_per_sample'] for r in bs1 if r['method'] == 'OP_SAE_Single' and r['use_gpu_cholesky']), None)
        sp_str = f"{cpu_ms / max(1e-9, gpu_ms):.2f}x speedup (`{cpu_ms:.1f}` -> `{gpu_ms:.1f}` ms/sample)" if (cpu_ms and gpu_ms) else 'measured'
        L.append(
            f"| **P1-3** (GPU Cholesky `orth_splice`) | Parity `max_abs={sci(sm['gpu_vs_cpu_max_abs'])}`, `min_cos={sm['gpu_vs_cpu_min_cos']:.6f}`; {sp_str} | **VERIFIED** |"
        )
    if 'task2' in parts:
        v2 = {h['id']: h['verdict'] for h in parts['task2']['hypotheses']}
        L.append(
            f"| **P0-1** (Single-Stream `OP-SAE (Single)` on `test-1000`) | H1(vs Vanilla)=`{v2.get('H1')}`, H2(vs OV)=`{v2.get('H2')}`, H3(vs Dual)=`{v2.get('H3')}`, H4(vs AttnLRP)=`{v2.get('H4')}` | **EVALUATED** |"
        )
    if 'smoke' in parts and 'task4' in parts:
        ab_s = parts['task4']['presoft_vs_pgrad']['OP_SAE_Single']
        L.append(
            f"| **P0-2** (`presoftmax_grad` vs `p_grad`) | Autograd `err={sci(parts['smoke']['presoftmax_grad_err'])}`; OP-SAE (Single) K=10 Δ(|ΔR|)={ci(ab_s['10']['diff_abs_dm'], 4)} | **VERIFIED** |"
        )
    if 'task3' in parts:
        t3c = parts['task3']['task3c_tau']
        best_t = max(t3c, key=lambda x: x['comp']['mean'])
        L.append(
            f"| **P0-3** (Depth Attenuation & τ MVP on `dev-128`) | Best τ=`{best_t['tau']:.2f}`: Comp={ci(best_t['comp'], 4)}, Atten={best_t['atten_vs_bert']:.2f}x | **EVALUATED** |"
        )
    if 'task5' in parts:
        c5 = parts['task5']['contrasts']
        v_a = c5.get('K=10__Orig_vs_MatchedDS_RandEdge', {}).get('verdict', '—')
        v_b = c5.get('K=10__FeatVec_Top_vs_RandNorm', {}).get('verdict', '—')
        L.append(
            f"| **P0-4** (5-Arm QK Controls A & B on `test-256`) | K=10 Ctrl A (Matched-Δs RandEdge)=`{v_a}`, Ctrl B (FeatVec Top vs RandNorm)=`{v_b}` | **EVALUATED** |"
        )
    L.append('')

    for title, key, fn in (
        ('Task 1 — GPU Efficiency & VRAM', 'task1', task1_markdown),
        ('Task 2 — SST-2 test-1000 Main Table', 'task2', task2_markdown),
        ('Task 3 — SST-2 dev-128 Ablation & Depth MVP', 'task3', task3_markdown),
        ('Task 4 — SST-2 test-256 Edge Localization E4', 'task4', task4_markdown),
        ('Task 5 — SST-2 test-256 5-Arm QK Intervention', 'task5', task5_markdown),
    ):
        if key in parts:
            L += ['---', '', fn(parts[key])]
        else:
            L += ['---', '', f'## {title}', '', '_Not yet executed._', '']
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default='sst2', choices=['sst2'])
    p.add_argument('--sae-set', default='topk_k64_x16')
    p.add_argument('--pipeline-run', default='v1')
    p.add_argument('--stage-a-run', default='v1')
    p.add_argument('--dev-source-rows', default='v1')
    p.add_argument('--split-run', default='deletion_split_v1')
    p.add_argument('--pa-ablation-run', default='pa_ablation_v1')
    p.add_argument('--edge-bench-run', default='edge_loc_bench_v1')
    p.add_argument('--shuffled-run', default='qk_shuffled_v1')
    p.add_argument('--run-id', default='unified_margin_v1')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--smoke-rows', type=int, default=4)
    p.add_argument('--dev-rows', type=int, default=128)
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
