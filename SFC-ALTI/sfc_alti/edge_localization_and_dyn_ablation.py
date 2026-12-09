"""Core algorithms for Supplementary Experiment A (Edge Localization Benchmark) and Experiment B (Dynamic Non-SAE Ablation).

Zero modifications to existing core modules (100% backward compatible).

Experiment A — Attention-Edge Localization & Fair Edge Knockout:
  - 5 edge localization methods returning [L, H, T, T] float64 CPU tensors (PAD strictly masked to 0):
      1. OP_SAE_OV       : M6_orth (frozen attention + orthogonal projection P_A), L = (dR/dP) * P
      2. SAE_Vanilla     : M6 (frozen attention + native D_A W_{e,A}), L = (dR/dP) * P
      3. BERT_Frozen     : M5 (frozen attention + gamma=1, no intermediate SAE), L = (dR/dP) * P
      4. AttnLRP_NoSAE   : AttnLRP_full (gamma=1 + half_rule on QK^T and PV), L = (dR/dP) * P via P.retain_grad()
      5. Raw_Attn        : clean attention weights P (gradient-free lower bound)
  - Fair real-model Edge Knockout (run_with_edge_knockout):
      Runs real nonlinear BERT forward (OV, V, residual, MLP, LN untouched), sets knocked-out
      (l, h, q, k) pre-softmax scores to -inf, with explicit NaN protection when an entire valid
      query row (l, h, q) is exhausted (post-softmax row set to 0.0 and counted in row_exhausted_count).

Experiment B — Dynamic Non-SAE Rank-64 Orthogonal Projections:
  - topk_neuron_splice : per-token top-k (k=64) largest |h_{l,p}| coordinate mask (diagonal orthogonal projection)
  - rand_orth_splice   : per-token deterministic Gaussian matrix + batched QR (torch.linalg.qr on [n, T, d, k])
"""
import math
import numpy as np
import torch
import torch.nn.functional as Fn

from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import literature_qk as LQ
from . import orth_sae_attribution as OS
from . import qk_feature_interactions as QFI

EDGE_METHODS = (
    'OP_SAE_OV',
    'SAE_Vanilla',
    'BERT_Frozen',
    'AttnLRP_NoSAE',
    'Raw_Attn',
)


# ====================================================================================
# Experiment A: 5 Attention-Edge Localization Methods ([L, H, T, T])
# ====================================================================================
def _attnlrp_full_edge_grads(fb, G, X, root='concept', concepts=None):
    """Run AttnLRP_full (gamma=1, half_rule on QK^T and PV) and extract local dR/dP_l via P.retain_grad().

    Does NOT alter the forward value or backward graph of AttnLRP_full.
    """
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    n, T, d = X.shape
    x = X
    h = None
    p_list = []
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self
        q = IFP._split(a, a.query(x))
        k = IFP._split(a, a.key(x))
        S = LQ.half_rule(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
        P = torch.softmax(S, dim=-1)
        P.retain_grad()
        p_list.append(P)
        v = IFP._split(a, a.value(x))
        ctx = LQ.half_rule(P @ v)
        attn_out = layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))
        r1 = x + attn_out
        h = IFP._ln(r1, G.s1[l], layer.attention.output.LayerNorm)
        if l == fb.L - 1 and root == 'concept':
            break
        if l == fb.L - 1:
            break
        u = layer.intermediate.dense(h)
        r2 = h + layer.output.dense(u * G.gate[l])
        x = IFP._ln(r2, G.s2[l], layer.output.LayerNorm)
    if root == 'concept':
        R = IFP._concept_root(fb, h[:, 0], concepts)
    else:
        R = GR.margin_head(fb, G, h, set(), value='frozen')
    R.sum().backward()
    grads = [p.grad[0].detach().double().cpu() for p in p_list]
    pats = [p[0].detach().double().cpu() for p in p_list]
    return grads, pats, float(R.detach()[0])


def compute_all_edge_scores(fb, root='concept', lam=1e-6, pad_token_id=None, check_tol=None):
    """Compute [L, H, T, T] float64 CPU edge importance tensors for all 5 methods (PAD masked to 0)."""
    if root == 'concept' and not fb.concepts:
        raise ValueError('concept root with at least one active concept required')

    with torch.no_grad():
        real_val = float(GR.real_values(fb, fb.x0[None])[root][0])

    vm = QFI._valid_mask(fb, pad_token_id=pad_token_id)
    valid_2d = (vm[:, None] & vm[None, :]).double()  # [T, T]

    scores = {}
    fwd_errs = {}

    # Helper for frozen-attention leaf-pattern gradient methods
    def _frozen_leaf_scores(chain_fn):
        G = IFP.PointGates(fb, fb.x0[None])
        P_clean = [p.detach() for p in G.P]
        leaves = [p.clone().requires_grad_(True) for p in P_clean]
        G.P = leaves
        with torch.enable_grad():
            R = chain_fn(G)
            grads = torch.autograd.grad(R.sum(), leaves)
        r_val = float(R.detach()[0])
        L_mat = torch.stack([(g[0] * p[0]).detach().double().cpu() for g, p in zip(grads, P_clean)], dim=0)
        return L_mat * valid_2d[None, None, :, :], abs(r_val - real_val), P_clean

    # 1. OP-SAE (OV) = M6_orth
    sc_orth, err_orth, P_clean = _frozen_leaf_scores(
        lambda G: OS.m6_orth_chain_root(fb, G, fb.x0[None], root=root, lam=lam)
    )
    scores['OP_SAE_OV'] = sc_orth
    fwd_errs['OP_SAE_OV'] = err_orth

    # 2. SAE-Vanilla = M6
    sc_m6, err_m6, _ = _frozen_leaf_scores(
        lambda G: GR.chain_root(fb, G, fb.x0[None], gamma=0., root=root, restore=(), check_tol=check_tol)
    )
    scores['SAE_Vanilla'] = sc_m6
    fwd_errs['SAE_Vanilla'] = err_m6

    # 3. BERT-Frozen = M5
    sc_m5, err_m5, _ = _frozen_leaf_scores(
        lambda G: GR.chain_root(fb, G, fb.x0[None], gamma=1., root=root, restore=(), check_tol=check_tol)
    )
    scores['BERT_Frozen'] = sc_m5
    fwd_errs['BERT_Frozen'] = err_m5

    # 4. AttnLRP (No-SAE) = AttnLRP_full via P.retain_grad()
    G_lrp = IFP.PointGates(fb, fb.x0[None])
    X_lrp = fb.x0[None].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        g_lrp, p_lrp, r_lrp = _attnlrp_full_edge_grads(fb, G_lrp, X_lrp, root=root)
    sc_lrp = torch.stack([g * p for g, p in zip(g_lrp, p_lrp)], dim=0)
    scores['AttnLRP_NoSAE'] = sc_lrp * valid_2d[None, None, :, :]
    fwd_errs['AttnLRP_NoSAE'] = abs(r_lrp - real_val)

    # 5. Raw-Attn (gradient-free lower bound)
    sc_raw = torch.stack([p[0].detach().double().cpu() for p in P_clean], dim=0)
    scores['Raw_Attn'] = sc_raw * valid_2d[None, None, :, :]
    fwd_errs['Raw_Attn'] = 0.0

    return scores, dict(valid_mask=vm, fwd_errs=fwd_errs, max_fwd_err=max(fwd_errs.values()))


def rank_positive_edges(L_mat, T, max_k=20, min_layer=0):
    """Rank positive supporting edges (L_{l,h,q,k} > 0) descending for layers >= min_layer."""
    L_num = L_mat.shape[0]
    sub = L_mat[min_layer:L_num]
    nz = (sub > 0).nonzero(as_tuple=False)
    if nz.numel() == 0:
        return []
    vals = sub[nz[:, 0], nz[:, 1], nz[:, 2], nz[:, 3]]
    k_take = min(int(max_k), int(vals.numel()))
    top_vals, top_idx = torch.topk(vals, k=k_take, largest=True, sorted=True)
    edges = []
    for v, idx in zip(top_vals.tolist(), top_idx.tolist()):
        l = int(nz[idx, 0]) + int(min_layer)
        h = int(nz[idx, 1])
        q = int(nz[idx, 2])
        k = int(nz[idx, 3])
        edges.append(dict(
            layer=l,
            head=h,
            q_pos=q,
            k_pos=k,
            q_kind=QFI._pos_kind(q, T),
            k_kind=QFI._pos_kind(k, T),
            score=float(v),
        ))
    return edges


def edge_position_stats(edges):
    """Compute [CLS], [SEP], and content proportions for query and key endpoints of selected edges."""
    n = len(edges)
    if n == 0:
        return dict(n=0, q_cls=0., q_sep=0., q_content=0., k_cls=0., k_sep=0., k_content=0.)
    return dict(
        n=n,
        q_cls=sum(e['q_kind'] == 'cls' for e in edges) / n,
        q_sep=sum(e['q_kind'] == 'sep' for e in edges) / n,
        q_content=sum(e['q_kind'] == 'content' for e in edges) / n,
        k_cls=sum(e['k_kind'] == 'cls' for e in edges) / n,
        k_sep=sum(e['k_kind'] == 'sep' for e in edges) / n,
        k_content=sum(e['k_kind'] == 'content' for e in edges) / n,
    )


def run_with_edge_knockout(fb, edges, valid_mask=None, record_layers=None):
    """Real nonlinear BERT forward pass knocking out exact (l, h, q, k) attention edges before softmax.

    NaN protection:
      - If a query row (l, h, q) still has >= 1 valid (non-PAD) key remaining, knocked-out keys are set to -inf
        before real softmax (probability mass renormalizes over remaining valid keys).
      - If ALL valid keys of row (l, h, q) are knocked out, softmax is NOT fed all -inf; instead the
        post-softmax probability row P[0, h, q, :] is explicitly set to 0.0 and row_exhausted_count += 1.
    """
    by_layer = {}
    for e in edges:
        if isinstance(e, dict):
            l, h, q, k = int(e['layer']), int(e['head']), int(e['q_pos']), int(e['k_pos'])
        else:
            l, h, q, k = int(e[0]), int(e[1]), int(e[2]), int(e[3])
        by_layer.setdefault(l, []).append((h, q, k))

    rec_set = set(record_layers or ())
    dev = fb.x0.device
    vm_cpu = QFI._valid_mask(fb) if valid_mask is None else valid_mask.bool().cpu()
    vm = vm_cpu.to(device=dev)  # [T] bool

    out = {}
    patterns = {}
    row_exhausted_count = 0
    x = fb.x0[None]

    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q_t = IFP._split(a, a.query(x))
            k_t = IFP._split(a, a.key(x))
            scores = (q_t @ k_t.transpose(-1, -2)) / math.sqrt(a.attention_head_size)

            exhausted = None
            if l in by_layer:
                ko = torch.zeros(fb.H, fb.T, fb.T, dtype=torch.bool, device=dev)
                for h_i, q_i, k_i in by_layer[l]:
                    ko[h_i, q_i, k_i] = True
                # A row is exhausted if no valid key remains un-knocked-out
                remaining_valid = vm[None, None, :] & (~ko)
                exhausted = ~remaining_valid.any(dim=-1)  # [H, T]
                row_exhausted_count += int(exhausted.sum())
                # Only apply -inf masking on non-exhausted rows (prevents softmax([-inf,...]) -> NaN)
                mask_inf = ko & (~exhausted[:, :, None])
                scores = scores.masked_fill(mask_inf[None], float('-inf'))

            P = torch.softmax(scores, dim=-1)
            if exhausted is not None and bool(exhausted.any()):
                P = P.masked_fill(exhausted[None, :, :, None], 0.0)

            if l in rec_set:
                patterns[l] = P[0].detach().double().cpu()

            h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, P))
            if l == fb.L - 1 and fb.concepts:
                out['concept'] = float(IFP._concept_root(fb, h[:, 0], fb.concepts)[0])
            x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))

        logits = fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0])))
        out['margin'] = float(IFP._margin(fb, logits)[0])
        out['pred_class'] = int(logits[0].argmax())

    out['patterns'] = patterns
    out['row_exhausted_count'] = int(row_exhausted_count)
    return out


def evaluate_edge_localization_row(
    fb,
    ks=(1, 5, 10, 20),
    lam=1e-6,
    pad_token_id=None,
    check_tol=None,
    include_l1_subset=True,
):
    """Run all 5 edge localization methods and fair real-model Edge Knockout on one sample."""
    score_map, info = compute_all_edge_scores(
        fb, root='concept', lam=lam, pad_token_id=pad_token_id, check_tol=check_tol
    )
    vm = info['valid_mask']
    ref = run_with_edge_knockout(fb, [], valid_mask=vm)
    with torch.no_grad():
        real_ref = GR.real_values(fb, fb.x0[None])
    zero_ko_err = abs(ref['margin'] - float(real_ref['margin'][0]))
    if 'concept' in ref and 'concept' in real_ref:
        zero_ko_err = max(zero_ko_err, abs(ref['concept'] - float(real_ref['concept'][0])))

    max_k = max(ks)
    scopes = [('all_layers', 0)] + ([('l1_plus', 1)] if include_l1_subset else [])
    results = {}
    all_finite = True

    for scope_name, min_l in scopes:
        scope_res = {}
        for m in EDGE_METHODS:
            L_mat = score_map[m]
            if not bool(torch.isfinite(L_mat).all()):
                all_finite = False
            ranked = rank_positive_edges(L_mat, fb.T, max_k=max_k, min_layer=min_l)
            m_res = {}
            for K in ks:
                sub = ranked[:K]
                ko = run_with_edge_knockout(fb, sub, valid_mask=vm)
                dc = ko['concept'] - ref['concept'] if 'concept' in ref else None
                dm = ko['margin'] - ref['margin']
                if dc is not None and not np.isfinite(dc):
                    all_finite = False
                if not np.isfinite(dm):
                    all_finite = False
                m_res[str(K)] = dict(
                    n_edges=len(sub),
                    delta_concept=dc,
                    abs_delta_concept=None if dc is None else abs(dc),
                    delta_margin=dm,
                    abs_delta_margin=abs(dm),
                    pred_flip=int(ko['pred_class'] != ref['pred_class']),
                    row_exhausted_count=ko['row_exhausted_count'],
                    pos_stats=edge_position_stats(sub),
                )
            scope_res[m] = m_res
        results[scope_name] = scope_res

    checks = dict(
        max_fwd_err=info['max_fwd_err'],
        zero_ko_err=zero_ko_err,
        finite=bool(all_finite and np.isfinite(info['max_fwd_err']) and np.isfinite(zero_ko_err)),
    )
    return dict(
        ref_concept=ref.get('concept'),
        ref_margin=ref['margin'],
        ref_pred=ref['pred_class'],
        results=results,
        checks=checks,
    )


# ====================================================================================
# Experiment B: Dynamic Non-SAE Rank-64 Orthogonal Projections (Top64-Neuron & RandOrth64)
# ====================================================================================
def topk_neuron_mask(h_ref, rank=64):
    """Per-token binary mask [..., d] selecting top-`rank` coordinates by |h_ref| (100% deterministic)."""
    d = h_ref.shape[-1]
    k = min(int(rank), d)
    idx = torch.topk(h_ref.detach().abs(), k=k, dim=-1).indices  # [..., k]
    mask = Fn.one_hot(idx, num_classes=d).sum(dim=-2).to(device=h_ref.device, dtype=h_ref.dtype)
    return mask


def topk_neuron_splice(h, rank=64):
    """Forward = h bit-for-bit; backward Jacobian = diag(m_{l,p}) (dynamic standard-basis rank-k orth projection)."""
    mask = topk_neuron_mask(h, rank=rank)
    proj = h * mask
    return proj + (h - proj).detach()


def rand_orth_basis(shape_prefix, d, rank=64, seed=42, device='cpu', dtype=torch.float32):
    """Batched deterministic orthonormal basis Q [*shape_prefix, d, rank] via CPU float64 QR (no Python loop)."""
    k = min(int(rank), int(d))
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    G_mat = torch.randn(*shape_prefix, int(d), k, generator=gen, dtype=torch.float64)
    Q64, _ = torch.linalg.qr(G_mat, mode='reduced')
    return Q64.to(device=device, dtype=dtype)


def rand_orth_splice(h, rank=64, seed=42):
    """Forward = h bit-for-bit; backward Jacobian = Q_{l,p} Q_{l,p}^T (dynamic random rank-k orth projection)."""
    Q = rand_orth_basis(h.shape[:-1], h.shape[-1], rank=rank, seed=seed, device=h.device, dtype=h.dtype)
    proj = (Q @ (Q.transpose(-1, -2) @ h.unsqueeze(-1))).squeeze(-1)
    return proj + (h - proj).detach()


def m6_top_neuron_chain_root(fb, G, X, rank=64, root='concept', concepts=None):
    """Frozen-attention chain with per-token dynamic Top-k neuron diagonal orthogonal projection."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    x, h = X, None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        h = GR.attention_block(layer, x, x, G.P[l], G.s1[l], set(), value='frozen')
        if l == fb.L - 1 and root == 'concept':
            break
        h = topk_neuron_splice(h, rank=rank)
        if l == fb.L - 1:
            break
        x = GR.mlp_block(layer, h, G.gate[l], G.s2[l], set(), value='frozen')
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def m6_rand_orth_chain_root(fb, G, X, rank=64, base_seed=42, root='concept', concepts=None):
    """Frozen-attention chain with per-token dynamic random rank-k orthogonal projection Q Q^T."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    x, h = X, None
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        h = GR.attention_block(layer, x, x, G.P[l], G.s1[l], set(), value='frozen')
        if l == fb.L - 1 and root == 'concept':
            break
        h = rand_orth_splice(h, rank=rank, seed=int(base_seed) + 1009 * l)
        if l == fb.L - 1:
            break
        x = GR.mlp_block(layer, h, G.gate[l], G.s2[l], set(), value='frozen')
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, set(), value='frozen')


def dyn_ablation_row_scores(fb, rank=64, base_seed=42):
    """Compute concept-root frozen-attention scores for Top64_Neuron and RandOrth64 on one row."""
    if not fb.concepts:
        raise ValueError('concept root with at least one active concept required')
    G = IFP.PointGates(fb, fb.x0[None])
    with torch.no_grad():
        ref_val = float(GR.real_values(fb, fb.x0[None])['concept'][0])

    T = fb.T
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)
    chains = [
        ('Top64_Neuron', lambda ff, GG, XX: m6_top_neuron_chain_root(ff, GG, XX, rank=rank, root='concept')),
        ('RandOrth64', lambda ff, GG, XX: m6_rand_orth_chain_root(ff, GG, XX, rank=rank, base_seed=base_seed, root='concept')),
    ]
    scores = {}
    grad_l2 = {}
    max_fwd_err = 0.0
    for name, fn in chains:
        X = fb.x0[None].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            R = fn(fb, G, X)
            g = torch.autograd.grad(R.sum(), X)[0]
        max_fwd_err = max(max_fwd_err, abs(float(R.detach()[0]) - ref_val))
        g0 = g[0].detach()
        grad_l2[name] = float(g0[c_sl].norm(dim=-1).mean())
        scores[f'{name}__concept'] = LQ._zero_special((fb.x0 * g0).sum(-1))

    checks = dict(
        max_fwd_err=max_fwd_err,
        finite=all(bool(torch.isfinite(v).all()) for v in scores.values()),
    )
    return scores, dict(grad_l2=grad_l2), checks
