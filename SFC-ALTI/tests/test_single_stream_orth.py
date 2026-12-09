"""Unit tests for single_stream_orth_v1: OP-SAE-Single (AttnLRP_orth_single_stream)."""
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
from sfc_alti import single_stream_orth as SSO            # noqa: E402
import run_single_stream_orth as RSSO                     # noqa: E402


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
    def __init__(self, L=4, d=16, H=2, d_ff=32, vocab=64):
        super().__init__()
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


def _make_tiny_fb(L=4, T=7, d=16, H=2, F=32, k=4, seed=7):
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


def test_ast_audit_zero_dense_bypass():
    audit = SSO.verify_no_dense_bypass_ast()
    assert audit['passed'] is True
    assert audit['banned_found'] == []
    assert audit['orth_splice_call_sites'] >= 1
    assert audit['retain_grad_call_sites'] >= 1


def test_single_stream_forward_backward_assertions_and_parity():
    fb, tokenizer = _make_tiny_fb(L=4)
    res = SSO.single_stream_forward_backward(fb, tokenizer, lam=1e-6, pad_token_id=0, check_subspace=True)
    chk = res['checks']

    assert res['has_concepts'] is True
    assert chk['finite'] is True
    # Assertion 1: backward gradient strictly confined to col(D_A)
    assert chk['subspace_resid_max'] < 1e-5
    # Assertion 2: exact BERT forward logits < 1e-5
    assert chk['logits_max_err'] < 1e-5
    assert chk['concept_fwd_err'] < 1e-5
    # Assertion 3: single backward extracts both X.grad and all L layers' non-zero P.grad
    assert chk['x_grad_not_none'] is True
    assert chk['x_grad_norm'] > 0.0
    assert chk['p_grad_count'] == fb.L
    assert chk['p_grad_not_none'] is True
    assert chk['p_grad_all_nonzero'] is True
    assert res['edge_scores'].shape == (fb.L, fb.H, fb.T, fb.T)
    assert res['token_scores'].shape == (fb.T,)
    assert float(res['token_scores'][0]) == 0.0
    assert float(res['token_scores'][-1]) == 0.0

    # Parity check against OS.attnlrp_orth_chain_root + [MASK] baseline
    G = IFP.PointGates(fb, fb.x0[None])
    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    _, g_ref = OS._grad_x(
        lambda ff, GG, XX, root: OS.attnlrp_orth_chain_root(ff, GG, XX, root=root, lam=1e-6),
        fb, G, fb.x0[None], 'concept',
    )
    tok_ref = LQ._zero_special((dx_mask * g_ref[0]).sum(-1))
    assert float((res['token_scores'] - tok_ref).abs().max()) < 1e-5


def test_evaluate_single_stream_edge_row():
    fb, tokenizer = _make_tiny_fb(L=4)
    res = SSO.evaluate_single_stream_edge_row(
        fb, tokenizer, ks=(1, 5, 10), lam=1e-6, pad_token_id=0, include_l1_subset=True, check_subspace=True
    )
    assert res['checks']['finite'] is True
    assert res['checks']['zero_ko_err'] < 1e-5
    assert res['checks']['logits_max_err'] < 1e-5
    assert 'all_layers' in res['results'] and 'l1_plus' in res['results']
    assert SSO.EDGE_METHOD_KEY in res['results']['all_layers']
    for K in (1, 5, 10):
        entry = res['results']['all_layers'][SSO.EDGE_METHOD_KEY][str(K)]
        assert np.isfinite(entry['delta_concept'])
        assert np.isfinite(entry['delta_margin'])
        assert 0.0 <= entry['pos_stats']['k_sep'] <= 1.0


def test_summarize_all_and_markdown_rendering():
    rng = np.random.default_rng(99)
    n1, n2 = 12, 10
    t1_recs, t1_evs, t1_cached = [], [], {}
    for i in range(n1):
        sid = f'sst2:official_test:{i}'
        t1_recs.append(dict(
            sample_id=sid,
            has_concepts=True,
            checks=dict(
                logits_max_err=1e-7,
                concept_fwd_err=1e-7,
                subspace_resid_max=1e-7 if i < 4 else None,
                x_grad_norm=0.05,
                x_grad_not_none=True,
                p_grad_count=12,
                p_grad_not_none=True,
                p_grad_all_nonzero=True,
                p_grad_norms=[0.1] * 12,
                finite=True,
            ),
        ))
        t1_evs.append(dict(
            sample_id=sid,
            evaluation=dict(metrics={
                RSSO.TASK1_KEY: dict(comp=float(0.36 + rng.normal(0, 0.01)), suff=float(0.02 + rng.normal(0, 0.005))),
            }),
        ))
        t1_cached[sid] = {
            'M6__concept': dict(comp=float(0.35 + rng.normal(0, 0.01)), suff=float(0.02 + rng.normal(0, 0.005))),
            'M6_orth_zero__concept': dict(comp=float(0.36 + rng.normal(0, 0.01)), suff=float(0.022 + rng.normal(0, 0.005))),
            'AsymAttnLRP_orth_stream_mask__concept': dict(comp=float(0.363 + rng.normal(0, 0.01)), suff=float(0.016 + rng.normal(0, 0.005))),
            'AttnLRP_full_mask__concept': dict(comp=float(0.370 + rng.normal(0, 0.01)), suff=float(0.015 + rng.normal(0, 0.005))),
        }

    def _fake_k_dict(base_dc):
        out = {}
        for K in RSSO.KS:
            dc = float(base_dc * K + rng.normal(0, 0.01))
            out[str(K)] = dict(
                n_edges=K,
                delta_concept=dc,
                abs_delta_concept=abs(dc),
                delta_margin=dc * 1.05,
                abs_delta_margin=abs(dc * 1.05),
                pred_flip=int(rng.random() < 0.05),
                row_exhausted_count=0,
                pos_stats=dict(q_sep=0.01, k_sep=0.01, k_content=0.98),
            )
        return out

    t2_recs, t2_cached = [], {}
    for i in range(n2):
        sid = f'sst2:official_test:{i}'
        t2_recs.append(dict(
            sample_id=sid,
            skipped_no_concepts=False,
            results=dict(
                all_layers={RSSO.TASK2_KEY: _fake_k_dict(-0.04)},
                l1_plus={RSSO.TASK2_KEY: _fake_k_dict(-0.045)},
            ),
            checks=dict(
                logits_max_err=1e-7,
                zero_ko_err=0.0,
                p_grad_count=12,
                p_grad_not_none=True,
                finite=True,
            ),
        ))
        t2_cached[sid] = dict(
            sample_id=sid,
            skipped_no_concepts=False,
            results=dict(
                all_layers={
                    'SAE_Vanilla': _fake_k_dict(-0.01),
                    'OP_SAE_OV': _fake_k_dict(-0.04),
                    'AttnLRP_NoSAE': _fake_k_dict(-0.05),
                },
                l1_plus={
                    'SAE_Vanilla': _fake_k_dict(-0.01),
                    'OP_SAE_OV': _fake_k_dict(-0.045),
                    'AttnLRP_NoSAE': _fake_k_dict(-0.05),
                },
            ),
        )

    ast_audit = SSO.verify_no_dense_bypass_ast()
    S = RSSO.summarize_all(ast_audit, t1_recs, t1_evs, t1_cached, t2_recs, t2_cached, 'sampled_rows.json')
    md = RSSO.summary_markdown(S)
    assert '## 0. Architectural Self-Check Assertions' in md
    assert '## 1. Task 1' in md
    assert '## 2. Task 2' in md
    assert 'OP-SAE-Single' in md
