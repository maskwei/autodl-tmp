"""Unit tests for unified_margin_v1: Phase 0.1 (GPU Cholesky), Phase 0.2 (presoftmax_grad), and Tasks 1-5."""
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

from sfc_alti import orth_sae_attribution as OS           # noqa: E402
from sfc_alti import qk_feature_interactions as QFI       # noqa: E402
from sfc_alti import unified_margin as UM                 # noqa: E402
import run_unified_margin as RUM                          # noqa: E402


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
        self.config = SimpleNamespace(num_hidden_layers=L, num_attention_heads=H)
        self.bert = _TinyBert(L, d, H, d_ff, vocab=vocab)
        self.classifier = nn.Linear(d, 2)


class _TinySAE:
    def __init__(self, d, F, k, seed):
        g = torch.Generator().manual_seed(seed)
        self.k_int = k
        self.W_enc = torch.randn(F, d, generator=g) * 0.5
        self.b_enc = torch.ones(F) * 0.5 + torch.randn(F, generator=g) * 0.1
        D_raw = torch.randn(d, F, generator=g)
        self.D = D_raw / D_raw.norm(dim=0, keepdim=True).clamp_min(1e-6)
        self.c = torch.zeros(d)

    def encode(self, h):
        return (h - self.c) @ self.W_enc.T + self.b_enc

    def decode(self, z):
        return z @ self.D.T + self.c


def _make_tiny_fb(L=3, T=7, d=16, H=2, F=32, k=4, seed=11):
    torch.manual_seed(seed)
    model = _TinyModel(L=L, d=d, H=H, d_ff=2 * d)
    model.eval()
    saes = {l: _TinySAE(d, F, k, seed + 100 + l) for l in range(L)}
    parts = {l: dict(W_enc=saes[l].W_enc, b_enc=saes[l].b_enc, D=saes[l].D, c=saes[l].c) for l in range(L)}
    input_ids = torch.tensor([[1, 5, 8, 12, 19, 23, 2]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        x0 = model.bert.embeddings(input_ids)[0]
        # Populate clean h, gate, s2, e, feats for Stage 2 decomposition
        x = x0
        h_list, gate_list, s2_list, e_list, feats_list = [], [], [], [], []
        for l in range(L):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            q = a.query(x).view(T, H, d // H).permute(1, 0, 2)
            k_t = a.key(x).view(T, H, d // H).permute(1, 0, 2)
            P = torch.softmax((q @ k_t.transpose(-1, -2)) / np.sqrt(d // H), dim=-1)
            v = a.value(x).view(T, H, d // H).permute(1, 0, 2)
            ctx = (P @ v).permute(1, 0, 2).reshape(T, d)
            h = layer.attention.output.LayerNorm(x + layer.attention.output.dense(ctx))
            z = saes[l].encode(h)
            vals, idx = torch.topk(z, k=k, dim=-1)
            z_sp = torch.zeros_like(z)
            z_sp.scatter_(-1, idx, vals.clamp_min(0.0))
            nz = (z_sp > 0).nonzero(as_tuple=False)
            feats_list.append((nz[:, 0], nz[:, 1], z_sp[nz[:, 0], nz[:, 1]]))
            e_list.append(h - saes[l].decode(z_sp))
            u = layer.intermediate.dense(h)
            g = 0.5 * (1.0 + torch.erf(u / np.sqrt(2.0)))
            r2 = h + layer.output.dense(u * g)
            ln2 = layer.output.LayerNorm
            s2 = torch.sqrt(r2.var(-1, unbiased=False, keepdim=True) + ln2.eps)
            h_list.append(h)
            gate_list.append(g)
            s2_list.append(s2)
            x = ln2(r2)
    fb = SimpleNamespace(
        model=model,
        saes=saes,
        parts=parts,
        L=L,
        T=T,
        d=d,
        H=H,
        x0=x0,
        h=h_list,
        gate=gate_list,
        s2=s2_list,
        e=e_list,
        feats=feats_list,
        batch={'input_ids': input_ids, 'attention_mask': attn_mask},
        target=1,
        concepts=[(0, 1.2), (3, -0.7), (5, 0.5)],
    )
    tokenizer = SimpleNamespace(mask_token_id=4, pad_token_id=0)
    return fb, tokenizer


def test_phase01_gpu_cholesky_vs_cpu_float64_parity():
    fb, tokenizer = _make_tiny_fb(L=3)
    r_cpu = UM.unified_forward_backward(fb, tokenizer, 'OP_SAE_OV', root='margin', lam=1e-6, use_gpu_cholesky=False)
    r_gpu = UM.unified_forward_backward(fb, tokenizer, 'OP_SAE_OV', root='margin', lam=1e-6, use_gpu_cholesky=True)
    max_abs = float((r_cpu['grad_x'] - r_gpu['grad_x']).abs().max())
    va, vb = r_cpu['grad_x'].reshape(-1).double(), r_gpu['grad_x'].reshape(-1).double()
    cos = float((va @ vb) / (va.norm() * vb.norm()).clamp_min(1e-12))
    assert r_gpu['fwd_err'] < 1e-5
    assert max_abs < 1e-4
    assert cos > 0.99999


def test_phase02_presoftmax_grad_exact_autograd_match():
    torch.manual_seed(42)
    scores = torch.randn(1, 2, 7, 7, requires_grad=True)
    weights = torch.randn(1, 2, 7, 7)
    P = torch.softmax(scores, dim=-1)
    P.retain_grad()
    (P * weights).sum().backward()
    manual = QFI.compute_edge_scores_from_p_grad(P.detach(), P.grad.detach(), edge_score_mode='presoftmax_grad')
    assert float((manual - scores.grad.detach()).abs().max()) < 1e-5


def test_energy_clipped_orth_splice_subspace_and_bound():
    fb, _ = _make_tiny_fb(L=3)
    h0 = torch.randn(1, fb.T, fb.d)
    u = torch.randn_like(h0)
    h_base = h0.clone().requires_grad_(True)
    g_base = torch.autograd.grad((OS.orth_splice_gpu(fb, 0, h_base, lam=1e-6) * u).sum(), h_base)[0]

    for tau in (1.0, 1.25, 1.5, 2.0):
        h = h0.clone().requires_grad_(True)
        out = OS.orth_splice_energy_clipped(fb, 0, h, lam=1e-6, tau=tau)
        assert float((out - h).abs().max()) < 1e-6
        g = torch.autograd.grad((out * u).sum(), h)[0]
        # Still 100% inside col(D_A)
        D_a, _ = OS._active_da_wa(fb, 0, h0)
        K_mat = OS.orth_solve_projection_matrix(D_a, lam=1e-6)
        g_proj = (D_a @ (K_mat @ g.unsqueeze(-1))).squeeze(-1)
        assert float((g - g_proj).norm() / g.norm().clamp_min(1e-12)) < 1e-5
        # Per-token norm bound: ||g|| <= tau * ||P_A u|| + tol
        assert bool((g.norm(dim=-1) <= tau * g_base.norm(dim=-1) + 1e-4).all())


def test_task4_margin_edge_localization_and_histogram():
    fb, tokenizer = _make_tiny_fb(L=3)
    res = UM.evaluate_margin_edge_row(
        fb, tokenizer, methods=UM.EDGE_BENCH_METHODS, ks=(1, 5), lam=1e-6, use_gpu_cholesky=True, pad_token_id=0
    )
    assert res['checks']['finite']
    assert res['checks']['zero_ko_err'] < 1e-5
    for mode in QFI.EDGE_SCORE_MODES:
        assert mode in res['results']
        assert 'all_layers' in res['results'][mode] and 'l1_plus' in res['results'][mode]
        for m in UM.EDGE_BENCH_METHODS:
            assert len(res['layer_hist'][mode][m]) == fb.L


def test_task5_five_arm_qk_intervention_end_to_end():
    fb, tokenizer = _make_tiny_fb(L=3)
    # Zero ablation identity check for run_with_qk_vector_ablation
    ref0 = UM.run_with_qk_vector_ablation(fb, {})
    res = UM.evaluate_qk_five_arms_row(
        fb, tokenizer, ks=(1, 5), top_pairs=4, n_ctrl=2, lam=1e-6, use_gpu_cholesky=True, pad_token_id=0, seed=42
    )
    assert res['checks']['finite']
    assert res['checks']['stage3_zero_delta_err'] < 1e-5
    assert abs(ref0['margin'] - res['ref_margin']) < 1e-5
    for k_str in res['cumulative']:
        for arm in ('top_original', 'top_shuffled', 'random_pairs', 'matched_ds_rand_edge', 'featvec_top', 'featvec_rand_norm'):
            assert arm in res['cumulative'][k_str]
            assert np.isfinite(res['cumulative'][k_str][arm]['delta_margin'])


def test_master_markdown_smoke():
    md = RUM.build_master_markdown({})
    assert 'unified_margin_v1' in md
    assert 'Red-Team Audit Verification Verdicts' in md
