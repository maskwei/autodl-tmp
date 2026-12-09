"""Unit tests for Plan 1 (ov_qk_balance_v1): dual-leaf OV/QK separation, alpha * P_A, and calibration."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

torch = pytest.importorskip('torch')
import torch.nn as nn  # noqa: E402

from sfc_alti import integrated_feature_path as IFP       # noqa: E402
from sfc_alti import literature_qk as LQ                  # noqa: E402
from sfc_alti import orth_sae_attribution as OS           # noqa: E402
from sfc_alti import ov_qk_balance as OB                  # noqa: E402
import run_ov_qk_balance as ROB                           # noqa: E402


class _TinySelfAttn(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.num_attention_heads = H
        self.attention_head_size = d // H
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)


class _TinyAttnOutput(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.dense = nn.Linear(d, d)
        self.LayerNorm = nn.LayerNorm(d)


class _TinyAttn(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.self = _TinySelfAttn(d, H)
        self.output = _TinyAttnOutput(d)


class _TinyIntermediate(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.dense = nn.Linear(d, d_ff)


class _TinyOutput(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.dense = nn.Linear(d_ff, d)
        self.LayerNorm = nn.LayerNorm(d)


class _TinyLayer(nn.Module):
    def __init__(self, d, H, d_ff):
        super().__init__()
        self.attention = _TinyAttn(d, H)
        self.intermediate = _TinyIntermediate(d, d_ff)
        self.output = _TinyOutput(d, d_ff)


class _TinyEmbeddings(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab, d)

    def forward(self, input_ids):
        return self.word_embeddings(input_ids)


class _TinyPooler(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.dense = nn.Linear(d, d)


class _TinyBert(nn.Module):
    def __init__(self, L, d, H, d_ff, vocab=64):
        super().__init__()
        self.embeddings = _TinyEmbeddings(vocab, d)
        self.encoder = SimpleNamespace(layer=nn.ModuleList([_TinyLayer(d, H, d_ff) for _ in range(L)]))
        self.pooler = _TinyPooler(d)


class _TinyModel(nn.Module):
    def __init__(self, L=3, d=16, H=2, d_ff=32, vocab=64):
        super().__init__()
        self.bert = _TinyBert(L, d, H, d_ff, vocab=vocab)
        self.classifier = nn.Linear(d, 2)


class _TinySAE:
    def __init__(self, d, F, k, seed):
        g = torch.Generator().manual_seed(seed)
        self.k_int = k
        self.W_enc = torch.randn(F, d, generator=g) * 0.5
        self.b_enc = torch.randn(F, generator=g) * 0.1
        D_raw = torch.randn(d, F, generator=g)
        self.D = D_raw / D_raw.norm(dim=0, keepdim=True).clamp_min(1e-6)
        self.c = torch.zeros(d)

    def encode(self, h):
        return (h - self.c) @ self.W_enc.T + self.b_enc


def _make_tiny_fb(L=3, T=7, d=16, H=2, F=32, k=4, seed=42):
    torch.manual_seed(seed)
    model = _TinyModel(L=L, d=d, H=H, d_ff=2 * d)
    model.eval()
    saes = {l: _TinySAE(d, F, k, seed + 100 + l) for l in range(L)}
    parts = {
        l: dict(W_enc=saes[l].W_enc, b_enc=saes[l].b_enc, D=saes[l].D, c=saes[l].c)
        for l in range(L)
    }
    input_ids = torch.tensor([[1, 5, 8, 12, 19, 23, 2]], dtype=torch.long)
    with torch.no_grad():
        x0 = model.bert.embeddings(input_ids)[0]
    fb = SimpleNamespace(
        model=model,
        saes=saes,
        parts=parts,
        L=L,
        T=T,
        d=d,
        H=H,
        x0=x0,
        batch={'input_ids': input_ids},
        target=1,
        concepts=[(0, 1.2), (3, -0.7), (5, 0.5)],
    )
    tokenizer = SimpleNamespace(mask_token_id=4, pad_token_id=0)
    return fb, tokenizer


def test_orth_splice_scaled_forward_and_subspace():
    fb, _ = _make_tiny_fb()
    h0 = torch.randn(1, fb.T, fb.d)
    lam = 1e-6

    for alpha in (1.0, 1.08, 1.16, 1.20):
        h = h0.clone().requires_grad_(True)
        out = OB.orth_splice_scaled(fb, 0, h, lam=lam, alpha=alpha)
        # Forward value preserved bit-for-bit
        assert float((out - h).abs().max()) < 1e-6

        # Backward gradient equals alpha * P_A @ u and lies 100% inside col(D_A)
        u = torch.randn_like(h)
        g = torch.autograd.grad((out * u).sum(), h)[0]
        D_a, _ = OS._active_da_wa(fb, 0, h0)
        K_mat = OS.orth_solve_projection_matrix(D_a, lam=lam)
        expected = alpha * (D_a @ (K_mat @ u.unsqueeze(-1))).squeeze(-1)
        assert float((g - expected).abs().max()) < 1e-5

        # Zero orthogonal-complement residual: ||(I - P_A) g|| / ||g|| < 1e-5
        g_proj = (D_a @ (K_mat @ g.unsqueeze(-1))).squeeze(-1)
        orth_resid = float((g - g_proj).norm() / g.norm().clamp_min(1e-12))
        assert orth_resid < 1e-5


def test_dual_leaf_split_identity_op_sae_and_attnlrp():
    fb, tokenizer = _make_tiny_fb()
    G = IFP.PointGates(fb, fb.x0[None])
    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()

    # 1. OP-SAE (OV+QK)
    res_op = OB.dual_stream_split_scores(fb, tokenizer, mode='op_sae', root='concept', lam=1e-6, alpha=1.0, G=G, dx_mask=dx_mask)
    _, g_op_orig = OS._grad_x(
        lambda ff, GG, XX, root: OS.asym_orth_stream_chain_root(ff, GG, XX, root=root, lam=1e-6),
        fb, G, fb.x0[None], 'concept',
    )
    s_op_orig = LQ._zero_special((dx_mask * g_op_orig[0]).sum(-1))
    assert res_op['finite']
    assert float((res_op['s_total'] - s_op_orig).abs().max()) < 1e-5

    # 2. AttnLRP (No-SAE)
    res_lrp = OB.dual_stream_split_scores(fb, tokenizer, mode='attnlrp', root='concept', lam=1e-6, alpha=1.0, G=G, dx_mask=dx_mask)
    _, g_lrp_orig = OS._grad_x(
        lambda ff, GG, XX, root: LQ.attnlrp_chain_root(ff, GG, XX, gamma=1.0, root=root),
        fb, G, fb.x0[None], 'concept',
    )
    s_lrp_orig = LQ._zero_special((dx_mask * g_lrp_orig[0]).sum(-1))
    assert res_lrp['finite']
    assert float((res_lrp['s_total'] - s_lrp_orig).abs().max()) < 1e-5


def test_row_balance_data_end_to_end():
    fb, tokenizer = _make_tiny_fb()
    scores_eval, phase1_diag, phase2b_diag, checks = OB.row_balance_data(
        fb, tokenizer, alphas=(1.00, 1.08, 1.16), betas=(0.5, 1.0, 2.0), lam=1e-6, check_orig=True
    )
    assert checks['finite']
    assert checks['max_fwd_err'] < 1e-4
    assert checks['op_sae_split_err'] < 1e-5
    assert checks['attnlrp_split_err'] < 1e-5
    # Deduplicated keys: beta=1.0 and alpha=1.00 alias op_sae_total__concept
    assert 'op_sae_total__concept' in scores_eval
    assert 'op_sae_beta_1p00__concept' not in scores_eval
    assert 'op_sae_alpha_1p00__concept' not in scores_eval
    assert 'op_sae_beta_2p00__concept' in scores_eval
    assert 'op_sae_alpha_1p16__concept' in scores_eval
    # Monotonic OV gradient norm increase with alpha
    assert phase2b_diag['alpha_1p16']['grad_ov_l2'] > phase2b_diag['alpha_1p00']['grad_ov_l2']


def test_principled_betas_and_scale_factor():
    rows_stats = [
        dict(op_l1_ov=0.20, op_l1_qk=1.00, ref_l1_ov=1.20, ref_l1_qk=1.00),
        dict(op_l1_ov=0.30, op_l1_qk=1.50, ref_l1_ov=1.80, ref_l1_qk=1.50),
    ]
    anc = OB.compute_principled_betas(rows_stats)
    # op_ratio = 0.20, ref_ratio = 1.20 -> beta_match_attnlrp = 6.0
    assert abs(anc['beta_match_attnlrp'] - 6.0) < 1e-12
    # del_target_ratio = 1.195 -> beta_match_del = 1.195 / 0.20 = 5.975
    assert abs(anc['beta_match_del'] - (0.478 / 0.400) / 0.20) < 1e-12

    s_ov = [[0.0, 0.2, -0.3, 0.1, 0.0], [0.0, -0.1, 0.4, 0.2, 0.0]]
    s_qk = [[0.0, 0.5, 0.2, -0.4, 0.0], [0.0, 0.6, -0.3, 0.5, 0.0]]
    for b in (0.5, 2.0, 6.0):
        c = OB.compute_scale_factor(s_ov, s_qk, b)
        base_mean = np.mean([np.abs(np.asarray(a)[1:-1] + np.asarray(q)[1:-1]).sum() for a, q in zip(s_ov, s_qk)])
        scaled_mean = np.mean([np.abs(OB.fuse_scores(a, q, b, c)[1:-1]).sum() for a, q in zip(s_ov, s_qk)])
        assert abs(scaled_mean - base_mean) < 1e-12


def test_dev_only_guardrail_and_summarize_markdown():
    with pytest.raises(RuntimeError, match='RED-LINE VIOLATION'):
        ROB._assert_dev_only([{'sample_id': 'sst2:official_test:0'}])
    ROB._assert_dev_only([{'sample_id': 'sst2:token_dev:0'}])

    # Synthetic 10-row summarize & markdown smoke test
    rng = np.random.default_rng(123)
    recs, evs, anchor_evs = [], [], []
    eval_keys = [
        'op_sae_ov__concept', 'op_sae_qk__concept', 'op_sae_total__concept',
        'attnlrp_ov__concept', 'attnlrp_qk__concept', 'attnlrp_total__concept',
    ] + [f'op_sae_{OB.beta_key(b)}__concept' for b in OB.DEFAULT_BETAS if abs(b - 1.0) >= 1e-12] + [
        f'op_sae_{OB.alpha_key(a)}__concept' for a in OB.DEFAULT_ALPHAS if abs(a - 1.0) >= 1e-12
    ]

    for i in range(10):
        sid = f'sst2:token_dev:{i}'
        s_ov = [0.0] + list(rng.normal(0.0, 0.1, 5)) + [0.0]
        s_qk = [0.0] + list(rng.normal(0.0, 0.5, 5)) + [0.0]
        scores = {k: list(np.asarray(s_ov) + np.asarray(s_qk)) for k in eval_keys}
        scores['op_sae_ov__concept'] = s_ov
        scores['op_sae_qk__concept'] = s_qk
        p1_op = dict(grad_ov_l2=0.15, grad_qk_l2=0.85, grad_ov_share=0.15, l1_ov=0.4, l1_qk=2.0, l1_total=2.1, attr_ov_share=0.167, root_val=2.0)
        p1_ref = dict(grad_ov_l2=1.10, grad_qk_l2=0.90, grad_ov_share=0.55, l1_ov=2.2, l1_qk=1.8, l1_total=3.0, attr_ov_share=0.550, root_val=2.0)
        p2b = {OB.alpha_key(a): dict(alpha=a, **p1_op) for a in OB.DEFAULT_ALPHAS}
        recs.append(dict(
            sample_id=sid,
            T=7,
            scores=scores,
            phase1=dict(op_sae=p1_op, attnlrp=p1_ref, alignment=dict(ov=dict(cosine=0.7, spearman=0.6), qk=dict(cosine=0.8, spearman=0.75), total=dict(cosine=0.75, spearman=0.7))),
            phase2b=p2b,
            offline=dict(concept=dict(
                root_value=2.0,
                effects={
                    'del': [0.0] + list(rng.normal(0.0, 0.5, 5)) + [0.0],
                    'mask': [0.0] + list(rng.normal(0.0, 0.5, 5)) + [0.0],
                },
            )),
            checks=dict(max_fwd_err=1e-5, op_sae_split_err=1e-6, attnlrp_split_err=1e-6, finite=True),
            seconds=dict(scores=0.1),
        ))
        evs.append(dict(
            sample_id=sid,
            evaluation=dict(metrics={k: dict(comp=float(0.35 + rng.normal(0, 0.02)), suff=float(0.02 + rng.normal(0, 0.005))) for k in eval_keys}),
            evaluation_seconds=0.1,
        ))
        anchor_evs.append(dict(
            sample_id=sid,
            evaluation=dict(metrics={
                'op_sae_beta_match_attnlrp__concept': dict(comp=float(0.37 + rng.normal(0, 0.02)), suff=float(0.015 + rng.normal(0, 0.005))),
                'op_sae_beta_match_del__concept': dict(comp=float(0.365 + rng.normal(0, 0.02)), suff=float(0.016 + rng.normal(0, 0.005))),
            }),
        ))

    san = ROB.sanity_checks(recs, evs)
    assert san['passed']
    san.update(rows=[r['sample_id'] for r in recs], seconds_per_row=0.1, evaluation_seconds_per_row=0.1)
    assert 'Sanity passed: True' in ROB.sanity_markdown(san)

    anchors = OB.compute_principled_betas([
        dict(op_l1_ov=0.4, op_l1_qk=2.0, ref_l1_ov=2.2, ref_l1_qk=1.8) for _ in recs
    ])
    S = ROB.summarize(recs, evs, anchor_evs, anchors)
    S['rows'] = len(recs)
    md = ROB.evaluate_markdown(S)
    assert '## 1. Phase 1' in md
    assert '## 2. Phase 2A' in md
    assert '## 3. Phase 2B' in md
    assert '## 4. Phase 3' in md
