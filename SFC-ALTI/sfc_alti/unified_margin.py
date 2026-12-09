"""Core algorithms for unified_margin_v1: margin-rooted, single-stream OP-SAE (Single) unification.

Implements:
  - Unified margin/concept forward+backward engine (`unified_forward_backward`) supporting:
      * BERT_Frozen, AttnLRP_NoSAE, SAE_Vanilla, OP_SAE_OV, OP_SAE_Single (main), OP_SAE_Dual (ablation)
      * Rank-64 ablations: SAE_SpecNorm, PCA64_Orth, Top64_Neuron, RandOrth64
      * Truncated energy-preserving orthogonal projection (tau >= 1.0, Task 3C)
      * Single-pass simultaneous X.grad ([MASK] baseline), 12-layer P.grad, and L11->L0 h_l.grad
  - Task 1 GPU efficiency & VRAM profiler (`benchmark_method_efficiency`, batch_size=1 and 16)
  - Task 3A anti-vanishing metric triplet `(Mag Ratio, Cosine vs Ref, NAE)` & Task 3C composite norm
  - Task 4 margin-rooted Edge Localization A/B (`p_grad` vs `presoftmax_grad`), `l=0..11` & `l=1..11`,
    plus Top-20 layer distribution histogram
  - Task 5 end-to-end 5-arm QK causal intervention (`Top-k Original`, `Top-k Shuffled`, `Random-k`,
    Control A `Matched-DeltaS Same-Layer Random-Edge`, and Control B `Feature-Vector QK-Only Ablation`
    vs L2-norm-matched random active feature vectors)
"""
import math
import time
import numpy as np
import torch
import torch.nn.functional as Fn

from . import edge_localization_and_dyn_ablation as EL
from . import gate_restoration as GR
from . import integrated_feature_path as IFP
from . import literature_qk as LQ
from . import orth_sae_attribution as OS
from . import qk_feature_interactions as QFI
from . import wrapup_experiments as WE


CANONICAL_METHODS = (
    'BERT_Frozen',
    'AttnLRP_NoSAE',
    'SAE_Vanilla',
    'OP_SAE_OV',
    'OP_SAE_Single',
    'OP_SAE_Dual',
)

ABLATION_METHODS = (
    'OP_SAE_Single',
    'OP_SAE_OV',
    'SAE_Vanilla',
    'SAE_SpecNorm',
    'PCA64_Orth',
    'Top64_Neuron',
    'RandOrth64',
    'AttnLRP_NoSAE',
)

EDGE_BENCH_METHODS = (
    'OP_SAE_Single',
    'OP_SAE_OV',
    'SAE_Vanilla',
    'BERT_Frozen',
    'AttnLRP_NoSAE',
)


def _half_rule_exact(z):
    half = 0.5 * z
    return half + (z - half).detach()


def _ln_lrp_exact(r, sigma, ln):
    y_bwd = IFP._ln(r, sigma, ln)
    y_fwd = ln(r.detach())
    return y_bwd + (y_fwd - y_bwd).detach()


def _gelu_lrp_exact(u, gate):
    y_bwd = u * gate
    y_fwd = Fn.gelu(u.detach())
    return y_bwd + (y_fwd - y_bwd).detach()


def _margin_head_exact(fb, G, h_last):
    """Exact BERT forward margin with AttnLRP LN-rule and pooler tanh identity-rule backward."""
    layer = fb.model.bert.encoder.layer[fb.L - 1]
    u = layer.intermediate.dense(h_last)
    r2 = h_last + layer.output.dense(_gelu_lrp_exact(u, G.gate[fb.L - 1]))
    x_last = _ln_lrp_exact(r2, G.s2[fb.L - 1], layer.output.LayerNorm)
    v = fb.model.bert.pooler.dense(x_last[:, 0])
    t_bwd = v * G.tgate
    t_fwd = torch.tanh(v.detach())
    pooled = t_bwd + (t_fwd - t_bwd).detach()
    logits = fb.model.classifier(pooled)
    return IFP._margin(fb, logits)


def _apply_layer_splice(fb, G, l, h, method, lam=1e-6, use_gpu_cholesky=True, tau=1.0,
                        pca_bases=None, rank=64, base_seed=42, check_tol=None):
    """Apply the method-specific SAE/subspace splice operator at layer l (forward == h bit-for-bit)."""
    if method in ('BERT_Frozen', 'AttnLRP_NoSAE'):
        return h
    if method == 'SAE_Vanilla':
        return IFP._splice(fb, G, l, h, 0.0, check_tol=check_tol)
    if method in ('OP_SAE_OV', 'OP_SAE_Single', 'OP_SAE_Dual'):
        if float(tau) > 1.0:
            return OS.orth_splice_energy_clipped(fb, l, h, lam=lam, tau=tau)
        return OS.orth_splice(fb, l, h, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
    if method == 'SAE_SpecNorm':
        return WE.specnorm_splice(fb, l, h)
    if method == 'PCA64_Orth':
        if pca_bases is None:
            raise ValueError('PCA64_Orth requires pca_bases')
        return WE.pca_splice(pca_bases[l], h)
    if method == 'Top64_Neuron':
        return EL.topk_neuron_splice(h, rank=rank)
    if method == 'RandOrth64':
        return EL.rand_orth_splice(h, rank=rank, seed=int(base_seed) + 1009 * l)
    raise ValueError(f'unknown method: {method!r}')


def unified_forward_backward(
    fb,
    tokenizer,
    method,
    root='margin',
    lam=1e-6,
    use_gpu_cholesky=True,
    tau=1.0,
    pca_bases=None,
    rank=64,
    base_seed=42,
    pad_token_id=None,
    retain_p_grad=False,
    record_layer_grads=False,
    check_tol=None,
):
    """Unified forward + single backward pass for token attribution ([MASK]), 12-layer P.grad, and h_l.grad.

    For `root='margin'`, every SAE method passes through ALL 12 layers (L0..L11) before margin_head.
    For `root='concept'`, L11 reads directly from L11 [CLS] Top-32 concept root (matching prior protocol).
    """
    if root not in IFP.ROOTS:
        raise ValueError(f'unknown root: {root!r}')
    if root == 'concept' and not fb.concepts:
        raise ValueError('concept root with at least one active concept required')

    with torch.no_grad():
        real_out = GR.real_values(fb, fb.x0[None])
    ref_val = float(real_out[root][0])

    G = IFP.PointGates(fb, fb.x0[None])
    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    vm = QFI._valid_mask(fb, pad_token_id=pad_token_id)

    is_live_attn = method in ('AttnLRP_NoSAE', 'OP_SAE_Single', 'OP_SAE_Dual')
    is_dual = (method == 'OP_SAE_Dual')

    X = fb.x0[None].detach().clone().requires_grad_(True)
    n, T, d = X.shape
    p_list = []
    h_pre_list = []

    if (not is_live_attn) and retain_p_grad:
        p_leaves = [p.detach().clone().requires_grad_(True) for p in G.P]
    else:
        p_leaves = [p.detach() for p in G.P]

    with torch.enable_grad():
        if not is_dual:
            x = X
            h_last = None
            for l in range(fb.L):
                layer = fb.model.bert.encoder.layer[l]
                a = layer.attention.self
                if is_live_attn:
                    q = IFP._split(a, a.query(x))
                    k = IFP._split(a, a.key(x))
                    S = _half_rule_exact(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
                    P = torch.softmax(S, dim=-1)
                    if retain_p_grad:
                        P.retain_grad()
                    p_list.append(P)
                    v = IFP._split(a, a.value(x))
                    ctx = _half_rule_exact(P @ v)
                    attn_out = layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))
                else:
                    P = p_leaves[l]
                    p_list.append(P)
                    v = IFP._split(a, a.value(x))
                    ctx = P @ v
                    attn_out = layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))

                r1 = x + attn_out
                h = _ln_lrp_exact(r1, G.s1[l], layer.attention.output.LayerNorm)
                if record_layer_grads:
                    h.retain_grad()
                    h_pre_list.append(h)

                if l == fb.L - 1 and root == 'concept':
                    h_last = h
                    break

                h_s = _apply_layer_splice(
                    fb, G, l, h, method, lam=lam, use_gpu_cholesky=use_gpu_cholesky,
                    tau=tau, pca_bases=pca_bases, rank=rank, base_seed=base_seed, check_tol=check_tol,
                )
                if l == fb.L - 1:
                    h_last = h_s
                    break

                u = layer.intermediate.dense(h_s)
                r2 = h_s + layer.output.dense(_gelu_lrp_exact(u, G.gate[l]))
                x = _ln_lrp_exact(r2, G.s2[l], layer.output.LayerNorm)
        else:
            # Asymmetric dual-stream ablation: OV stream through 12-layer P_A, QK route un-spliced
            x_feat = X
            x_route = X
            h_last = None
            for l in range(fb.L):
                layer = fb.model.bert.encoder.layer[l]
                a = layer.attention.self
                q = IFP._split(a, a.query(x_route))
                k = IFP._split(a, a.key(x_route))
                S = _half_rule_exact(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
                P = torch.softmax(S, dim=-1)
                if retain_p_grad:
                    P.retain_grad()
                p_list.append(P)

                v_feat = IFP._split(a, a.value(x_feat))
                ctx_feat = _half_rule_exact(P @ v_feat)
                r1_feat = x_feat + layer.attention.output.dense(ctx_feat.permute(0, 2, 1, 3).reshape(n, T, d))
                h_feat = _ln_lrp_exact(r1_feat, G.s1[l], layer.attention.output.LayerNorm)
                if record_layer_grads:
                    h_feat.retain_grad()
                    h_pre_list.append(h_feat)

                if l == fb.L - 1 and root == 'concept':
                    h_last = h_feat
                    break

                h_feat_s = _apply_layer_splice(
                    fb, G, l, h_feat, method, lam=lam, use_gpu_cholesky=use_gpu_cholesky, tau=tau
                )
                if l == fb.L - 1:
                    h_last = h_feat_s
                    break

                u_f = layer.intermediate.dense(h_feat_s)
                r2_f = h_feat_s + layer.output.dense(_gelu_lrp_exact(u_f, G.gate[l]))
                x_feat = _ln_lrp_exact(r2_f, G.s2[l], layer.output.LayerNorm)

                v_route = IFP._split(a, a.value(x_route))
                ctx_route = _half_rule_exact(P @ v_route)
                r1_route = x_route + layer.attention.output.dense(ctx_route.permute(0, 2, 1, 3).reshape(n, T, d))
                h_route = _ln_lrp_exact(r1_route, G.s1[l], layer.attention.output.LayerNorm)
                u_r = layer.intermediate.dense(h_route)
                r2_r = h_route + layer.output.dense(_gelu_lrp_exact(u_r, G.gate[l]))
                x_route = _ln_lrp_exact(r2_r, G.s2[l], layer.output.LayerNorm)

        if root == 'concept':
            R = IFP._concept_root(fb, h_last[:, 0], fb.concepts)
        else:
            R = _margin_head_exact(fb, G, h_last)

        R.sum().backward()

    if X.grad is None:
        raise RuntimeError(f'{method} ({root}): X.grad is None')
    g_x = X.grad[0].detach()
    token_scores = LQ._zero_special((dx_mask * g_x).sum(-1))
    fwd_err = abs(float(R.detach()[0]) - ref_val)
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)
    x_grad_norm = float(g_x[c_sl].norm(dim=-1).mean())
    x_grad_cls_norm = float(g_x[0].norm())

    p_grads = None
    p_vals = None
    if retain_p_grad:
        if any(p.grad is None for p in p_list):
            raise RuntimeError(f'{method} ({root}): one or more P.grad tensors are None')
        p_grads = [p.grad[0].detach().double().cpu() for p in p_list]
        p_vals = [p[0].detach().double().cpu() for p in p_list]

    layer_grads = None
    if record_layer_grads:
        layer_grads = []
        for l, ht in enumerate(h_pre_list):
            gh = ht.grad[0].detach()
            layer_grads.append(dict(
                layer=l,
                cls_l2=float(gh[0].norm()),
                content_l2=float(gh[c_sl].norm(dim=-1).mean()),
            ))
        layer_grads.append(dict(
            layer=-1,  # x0 input embedding
            cls_l2=x_grad_cls_norm,
            content_l2=x_grad_norm,
        ))

    finite = bool(
        np.isfinite(fwd_err)
        and torch.isfinite(g_x).all()
        and torch.isfinite(token_scores).all()
        and (p_grads is None or all(bool(torch.isfinite(g).all()) for g in p_grads))
    )
    return dict(
        token_scores=token_scores,
        grad_x=g_x.cpu(),
        p_grads=p_grads,
        p_vals=p_vals,
        valid_mask=vm,
        layer_grads=layer_grads,
        root_val=float(R.detach()[0]),
        fwd_err=float(fwd_err),
        x_grad_norm=x_grad_norm,
        x_grad_cls_norm=x_grad_cls_norm,
        finite=finite,
    )


# ====================================================================================
# Task 1: GPU Efficiency & Peak VRAM Benchmark (batch_size=1 and batch_size=16)
# ====================================================================================
def _run_batched_margin_step(model, saes, parts, batch, method, lam=1e-6, use_gpu_cholesky=True):
    """Run one batched margin-root forward+backward pass (supports batch_size >= 1 with attention_mask)."""
    input_ids = batch['input_ids']
    attn_mask = batch['attention_mask']  # [B, T]
    B, T = input_ids.shape
    L = model.config.num_hidden_layers

    # Additive attention mask [B, 1, 1, T]
    ext_mask = (1.0 - attn_mask.float())[:, None, None, :] * -10000.0

    with torch.no_grad():
        x0 = model.bert.embeddings(input_ids=input_ids)
        logits_ref = model(input_ids=input_ids, attention_mask=attn_mask).logits
        targets = logits_ref.argmax(dim=-1)

        # Collect PointGates cleanly for the batch (zero CPU-GPU sync)
        P_list, s1_list, s2_list, gate_list, e_list, mask_list = [], [], [], [], [], []
        xc = x0
        for l in range(L):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            q = IFP._split(a, a.query(xc))
            k = IFP._split(a, a.key(xc))
            S = (q @ k.transpose(-1, -2)) / math.sqrt(a.attention_head_size) + ext_mask
            P = torch.softmax(S, dim=-1)
            r1 = xc + IFP._attn_out(layer, xc, P)
            ln1 = layer.attention.output.LayerNorm
            h = ln1(r1)
            if method == 'SAE_Vanilla':
                z = saes[l].encode(h)
                e_list.append(h - saes[l].decode(z))
                mask_list.append((z > 0).to(h.dtype))
            u = layer.intermediate.dense(h)
            g = IFP._phi(u)
            r2 = h + layer.output.dense(u * g)
            ln2 = layer.output.LayerNorm
            P_list.append(P)
            s1_list.append(IFP._sigma(r1, ln1))
            s2_list.append(IFP._sigma(r2, ln2))
            gate_list.append(g)
            xc = ln2(r2)
        v_p = model.bert.pooler.dense(xc[:, 0])
        big = v_p.abs() > 1e-6
        tgate = torch.where(big, torch.tanh(v_p) / torch.where(big, v_p, torch.ones_like(v_p)), torch.ones_like(v_p))

    fb_stub = type('BatchFB', (), dict(model=model, saes=saes, parts=parts, L=L))()

    X = x0.detach().clone().requires_grad_(True)
    _, _, d = X.shape
    is_live = method in ('AttnLRP_NoSAE', 'OP_SAE_Single', 'OP_SAE_Dual')
    is_dual = (method == 'OP_SAE_Dual')

    with torch.enable_grad():
        if not is_dual:
            x = X
            h_last = None
            for l in range(L):
                layer = model.bert.encoder.layer[l]
                a = layer.attention.self
                if is_live:
                    q = IFP._split(a, a.query(x))
                    k = IFP._split(a, a.key(x))
                    S = _half_rule_exact(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size)) + ext_mask
                    P = torch.softmax(S, dim=-1)
                    v = IFP._split(a, a.value(x))
                    ctx = _half_rule_exact(P @ v)
                else:
                    P = P_list[l]
                    v = IFP._split(a, a.value(x))
                    ctx = P @ v
                r1 = x + layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(B, T, d))
                h = _ln_lrp_exact(r1, s1_list[l], layer.attention.output.LayerNorm)

                if method == 'SAE_Vanilla':
                    p_s = parts[l]
                    pre = (h - p_s['c']) @ p_s['W_enc'].T + p_s['b_enc']
                    z_sp = pre * mask_list[l]
                    h_s = saes[l].decode(z_sp) + e_list[l]
                elif method in ('OP_SAE_OV', 'OP_SAE_Single'):
                    h_s = OS.orth_splice(fb_stub, l, h, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
                else:
                    h_s = h

                if l == L - 1:
                    h_last = h_s
                    break
                u = layer.intermediate.dense(h_s)
                r2 = h_s + layer.output.dense(_gelu_lrp_exact(u, gate_list[l]))
                x = _ln_lrp_exact(r2, s2_list[l], layer.output.LayerNorm)
        else:
            x_feat, x_route = X, X
            h_last = None
            for l in range(L):
                layer = model.bert.encoder.layer[l]
                a = layer.attention.self
                q = IFP._split(a, a.query(x_route))
                k = IFP._split(a, a.key(x_route))
                S = _half_rule_exact(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size)) + ext_mask
                P = torch.softmax(S, dim=-1)

                v_f = IFP._split(a, a.value(x_feat))
                ctx_f = _half_rule_exact(P @ v_f)
                r1_f = x_feat + layer.attention.output.dense(ctx_f.permute(0, 2, 1, 3).reshape(B, T, d))
                h_f = _ln_lrp_exact(r1_f, s1_list[l], layer.attention.output.LayerNorm)
                h_fs = OS.orth_splice(fb_stub, l, h_f, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
                if l == L - 1:
                    h_last = h_fs
                    break
                u_f = layer.intermediate.dense(h_fs)
                r2_f = h_fs + layer.output.dense(_gelu_lrp_exact(u_f, gate_list[l]))
                x_feat = _ln_lrp_exact(r2_f, s2_list[l], layer.output.LayerNorm)

                v_r = IFP._split(a, a.value(x_route))
                ctx_r = _half_rule_exact(P @ v_r)
                r1_r = x_route + layer.attention.output.dense(ctx_r.permute(0, 2, 1, 3).reshape(B, T, d))
                h_r = _ln_lrp_exact(r1_r, s1_list[l], layer.attention.output.LayerNorm)
                u_r = layer.intermediate.dense(h_r)
                r2_r = h_r + layer.output.dense(_gelu_lrp_exact(u_r, gate_list[l]))
                x_route = _ln_lrp_exact(r2_r, s2_list[l], layer.output.LayerNorm)

        layer_last = model.bert.encoder.layer[L - 1]
        u_l = layer_last.intermediate.dense(h_last)
        r2_l = h_last + layer_last.output.dense(_gelu_lrp_exact(u_l, gate_list[L - 1]))
        x_last = _ln_lrp_exact(r2_l, s2_list[L - 1], layer_last.output.LayerNorm)
        v_l = model.bert.pooler.dense(x_last[:, 0])
        pooled = v_l * tgate + (torch.tanh(v_l.detach()) - (v_l * tgate).detach())
        logits = model.classifier(pooled)
        idx = torch.arange(B, device=logits.device)
        margin = logits[idx, targets] - logits[idx, 1 - targets]
        margin.sum().backward()

    if X.grad is None or not bool(torch.isfinite(X.grad).all()):
        raise RuntimeError(f'Invalid gradient during efficiency benchmark for {method}')
    return X.grad.detach()


def benchmark_method_efficiency(
    model,
    saes,
    parts,
    tokenizer,
    texts,
    max_length,
    device,
    method,
    batch_size=1,
    warmup=5,
    lam=1e-6,
    use_gpu_cholesky=True,
):
    """Measure per-sample latency (ms/sample) and peak GPU VRAM (GB) with torch.cuda.Event after warmup."""
    batches = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=int(max_length),
        )
        batches.append({k: v.to(device) for k, v in enc.items()})

    use_cuda = (torch.device(device).type == 'cuda' and torch.cuda.is_available())

    # Warmup
    for w in range(min(warmup, len(batches))):
        _run_batched_margin_step(model, saes, parts, batches[w], method, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    total_samples = 0
    total_ms = 0.0
    for b in batches:
        n_b = int(b['input_ids'].shape[0])
        if use_cuda:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            _run_batched_margin_step(model, saes, parts, b, method, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
            ev_end.record()
            torch.cuda.synchronize()
            total_ms += float(ev_start.elapsed_time(ev_end))
        else:
            t0 = time.perf_counter()
            _run_batched_margin_step(model, saes, parts, b, method, lam=lam, use_gpu_cholesky=use_gpu_cholesky)
            total_ms += (time.perf_counter() - t0) * 1000.0
        total_samples += n_b

    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
    return dict(
        method=method,
        use_gpu_cholesky=bool(use_gpu_cholesky),
        batch_size=int(batch_size),
        n_samples=int(total_samples),
        ms_per_sample=float(total_ms / max(1, total_samples)),
        total_ms=float(total_ms),
        peak_vram_gb=peak_gb,
    )


# ====================================================================================
# Task 3: Anti-Vanishing Metric Triplet & Truncated Energy-Preserving Spectrum (Task 3C)
# ====================================================================================
def anti_vanishing_triplet(score, ref_score, e_del, floor):
    """Return (mag_ratio, cosine_vs_ref, nae, spearman) on content tokens to expose vanishing gradients."""
    s = np.asarray(score, dtype=np.float64)
    r = np.asarray(ref_score, dtype=np.float64)
    e = np.asarray(e_del, dtype=np.float64)
    c_sl = slice(1, len(s) - 1) if len(s) > 2 else slice(0, len(s))
    sc, rc, ec = s[c_sl], r[c_sl], e[c_sl]

    l1_s = float(np.abs(sc).sum())
    l1_e = float(np.abs(ec).sum())
    mag_ratio = l1_s / max(1e-12, l1_e)

    ns, nr = float(np.linalg.norm(sc)), float(np.linalg.norm(rc))
    cos_ref = float(np.dot(sc, rc) / (ns * nr)) if (ns > 1e-30 and nr > 1e-30) else 0.0

    ag = GR.agreement(s, e, floor)
    return dict(
        mag_ratio=float(mag_ratio),
        cosine_vs_ref=float(cos_ref),
        nae=ag['nae'],
        spearman=ag['spearman'],
    )


def composite_spectral_norm_tau(fb, tau=1.0, lam=1e-6, n_iters=25, seed=42):
    """Estimate 12-layer composite operator norm sigma_max(J_{11->0}) for tau-clipped P_A via power iteration."""
    G = IFP.PointGates(fb, fb.x0[None])
    x0 = fb.x0[None].detach()
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    u = torch.randn(x0.shape, generator=gen, dtype=x0.dtype).to(device=x0.device)
    u = u / u.norm().clamp_min(1e-12)

    # Precompute clean active decoder matrices D_a[l] at x0 for exact forward JVP projection
    D_clean = []
    with torch.no_grad():
        xc = x0
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            hc = GR.attention_block(layer, xc, xc, G.P[l], G.s1[l], set(), value='frozen')
            D_a, _ = OS._active_da_wa(fb, l, hc)
            D_clean.append(D_a.detach())
            if l < fb.L - 1:
                xc = GR.mlp_block(layer, hc, G.gate[l], G.s2[l], set(), value='frozen')

    def _forward_bwd_graph(X_in):
        x = X_in
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            h = GR.attention_block(layer, x, x, G.P[l], G.s1[l], set(), value='frozen')
            h_s = (
                OS.orth_splice_energy_clipped(fb, l, h, lam=lam, tau=tau)
                if float(tau) > 1.0
                else OS.orth_splice_gpu(fb, l, h, lam=lam)
            )
            if l == fb.L - 1:
                return h_s
            x = GR.mlp_block(layer, h_s, G.gate[l], G.s2[l], set(), value='frozen')
        return h_s

    def _forward_jvp_orth(v_unit):
        """Exact linear forward pushforward of v_unit through frozen BERT + layerwise P_A."""
        eps = 1e-3
        with torch.no_grad():
            dx = eps * v_unit
            xc = x0
            xp = x0 + dx
            for l in range(fb.L):
                layer = fb.model.bert.encoder.layer[l]
                hc = GR.attention_block(layer, xc, xc, G.P[l], G.s1[l], set(), value='frozen')
                hp = GR.attention_block(layer, xp, xp, G.P[l], G.s1[l], set(), value='frozen')
                dh = hp - hc
                D_dev = D_clean[l].to(device=dh.device, dtype=dh.dtype)
                rhs = D_dev.transpose(-1, -2) @ dh.unsqueeze(-1)
                z = OS._solve_gram_rhs_gpu(D_dev, rhs, lam=lam)
                dh_proj = (D_dev @ z).squeeze(-1)
                if l == fb.L - 1:
                    return dh_proj / eps
                xc = GR.mlp_block(layer, hc, G.gate[l], G.s2[l], set(), value='frozen')
                xp = GR.mlp_block(layer, hc + dh_proj, G.gate[l], G.s2[l], set(), value='frozen')
        return dh_proj / eps

    sigma = 0.0
    for _ in range(int(n_iters)):
        X = x0.clone().requires_grad_(True)
        with torch.enable_grad():
            y = _forward_bwd_graph(X)
            v = torch.autograd.grad((y * u).sum(), X)[0].detach()
        v_norm = float(v.norm())
        if v_norm < 1e-30:
            return 0.0
        sigma = v_norm
        v_unit = v / v_norm
        u_next = _forward_jvp_orth(v_unit)
        u_norm = float(u_next.norm())
        if u_norm < 1e-30:
            break
        u = u_next / u_norm
    return float(sigma)


# ====================================================================================
# Task 4: Margin-Rooted Edge Localization A/B ('p_grad' vs 'presoftmax_grad') + Layer Hist
# ====================================================================================
def evaluate_margin_edge_row(
    fb,
    tokenizer,
    methods=EDGE_BENCH_METHODS,
    ks=(1, 5, 10, 20),
    lam=1e-6,
    use_gpu_cholesky=True,
    pad_token_id=None,
    check_tol=None,
):
    """Run all 5 edge localization methods (root='margin') under BOTH 'p_grad' and 'presoftmax_grad'."""
    vm = QFI._valid_mask(fb, pad_token_id=pad_token_id)
    valid_2d = (vm[:, None] & vm[None, :]).double()

    ref = EL.run_with_edge_knockout(fb, [], valid_mask=vm)
    with torch.no_grad():
        real_ref = GR.real_values(fb, fb.x0[None])
    zero_ko_err = abs(ref['margin'] - float(real_ref['margin'][0]))

    # Single backward pass per method -> extract (P_vals, P_grads)
    raw_pg = {}
    max_fwd_err = 0.0
    all_finite = True
    for m in methods:
        out = unified_forward_backward(
            fb, tokenizer, method=m, root='margin', lam=lam,
            use_gpu_cholesky=use_gpu_cholesky, pad_token_id=pad_token_id,
            retain_p_grad=True, check_tol=check_tol,
        )
        max_fwd_err = max(max_fwd_err, out['fwd_err'])
        if not out['finite']:
            all_finite = False
        raw_pg[m] = (out['p_vals'], out['p_grads'])

    max_k = max(ks)
    scopes = (('all_layers', 0), ('l1_plus', 1))
    modes = QFI.EDGE_SCORE_MODES  # ('p_grad', 'presoftmax_grad')
    results = {}
    layer_hist = {}

    for mode in modes:
        results[mode] = {}
        layer_hist[mode] = {}
        for scope_name, min_l in scopes:
            results[mode][scope_name] = {}
            if scope_name == 'all_layers':
                layer_hist[mode] = {}
            for m in methods:
                p_vals, p_grads = raw_pg[m]
                L_mat = torch.stack(
                    [QFI.compute_edge_scores_from_p_grad(p, g, edge_score_mode=mode) for p, g in zip(p_vals, p_grads)],
                    dim=0,
                ) * valid_2d[None, None, :, :]
                if not bool(torch.isfinite(L_mat).all()):
                    all_finite = False
                ranked = EL.rank_positive_edges(L_mat, fb.T, max_k=max_k, min_layer=min_l)
                if scope_name == 'all_layers':
                    hist = [0] * fb.L
                    for e in ranked[:max_k]:
                        hist[int(e['layer'])] += 1
                    layer_hist[mode][m] = hist
                m_res = {}
                for K in ks:
                    sub = ranked[:K]
                    ko = EL.run_with_edge_knockout(fb, sub, valid_mask=vm)
                    dm = ko['margin'] - ref['margin']
                    if not np.isfinite(dm):
                        all_finite = False
                    pstats = EL.edge_position_stats(sub)
                    m_res[str(K)] = dict(
                        n_edges=len(sub),
                        delta_margin=dm,
                        abs_delta_margin=abs(dm),
                        pred_flip=int(ko['pred_class'] != ref['pred_class']),
                        row_exhausted_count=ko['row_exhausted_count'],
                        pos_stats=pstats,
                    )
                results[mode][scope_name][m] = m_res

    checks = dict(
        max_fwd_err=float(max_fwd_err),
        zero_ko_err=float(zero_ko_err),
        finite=bool(all_finite and np.isfinite(max_fwd_err) and np.isfinite(zero_ko_err)),
    )
    return dict(
        ref_margin=ref['margin'],
        ref_pred=ref['pred_class'],
        results=results,
        layer_hist=layer_hist,
        checks=checks,
    )


# ====================================================================================
# Task 5: End-to-End OP-SAE (Single) -> Stage 2 C_ij -> 5-Arm Stage 3 Intervention (P0-4)
# ====================================================================================
def run_with_qk_vector_ablation(fb, ablate_specs):
    """Real nonlinear BERT forward pass ablating Q/K input vectors on specified (layer, head) pairs ONLY.

    OV paths (V, residual, MLP, LN) and all non-specified heads are 100% untouched.

    ablate_specs: dict[int, dict[int, tuple(dX_q, dX_k)]]
      where dX_q, dX_k are [T, d] tensors added ONLY to x before W_Q^h / W_K^h of head h at layer l.
    """
    out = {}
    x = fb.x0[None]  # [1, T, d]
    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            dk = a.attention_head_size
            scale = 1.0 / math.sqrt(dk)

            q = IFP._split(a, a.query(x))  # [1, H, T, dk]
            k = IFP._split(a, a.key(x))    # [1, H, T, dk]
            scores = (q @ k.transpose(-1, -2)) * scale

            if l in ablate_specs:
                scores = scores.clone()
                for h_idx, (dX_q, dX_k) in ablate_specs[l].items():
                    sl = slice(h_idx * dk, (h_idx + 1) * dk)
                    Wq = a.query.weight[sl]
                    bq = a.query.bias[sl]
                    Wk = a.key.weight[sl]
                    bk = a.key.bias[sl]
                    xq = x[0] + dX_q.to(device=x.device, dtype=x.dtype)
                    xk = x[0] + dX_k.to(device=x.device, dtype=x.dtype)
                    qh = Fn.linear(xq, Wq, bq)  # [T, dk]
                    kh = Fn.linear(xk, Wk, bk)  # [T, dk]
                    scores[0, h_idx] = (qh @ kh.T) * scale

            P = torch.softmax(scores, dim=-1)
            h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, P))
            x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))

        logits = fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0])))
        out['margin'] = float(IFP._margin(fb, logits)[0])
        out['pred_class'] = int(logits[0].argmax())
    return out


def _build_featvec_ablation_specs(fb, sub_decomps, layer_cache, mode='top', rng=None):
    """Build QK-only vector ablation specs {l: {h: (dX_q, dX_k)}} for 'top' or 'rand_norm' control."""
    dev, dt = fb.x0.device, fb.x0.dtype
    specs = {}
    for d in sub_decomps:
        l, h, q_pos, k_pos = int(d['layer']), int(d['head']), int(d['q_pos']), int(d['k_pos'])
        xd = layer_cache[l]
        vt_q = xd['v_tilde'][q_pos]  # [n_q, d]
        vt_k = xd['v_tilde'][k_pos]  # [n_k, d]
        top_pairs = d['top_pairs']
        if not top_pairs or vt_q.shape[0] == 0 or vt_k.shape[0] == 0:
            continue

        iq_top = sorted({int(p['i']) for p in top_pairs})
        jk_top = sorted({int(p['j']) for p in top_pairs})
        vq_top = vt_q[iq_top].sum(dim=0)  # [d]
        vk_top = vt_k[jk_top].sum(dim=0)  # [d]

        if mode == 'top':
            dq, dk_vec = -vq_top, -vk_top
        elif mode == 'rand_norm':
            # Sample random active features of same cardinality (preferring non-top active features)
            nq, nk = vt_q.shape[0], vt_k.shape[0]
            q_pool = [idx for idx in range(nq) if idx not in set(iq_top)]
            k_pool = [idx for idx in range(nk) if idx not in set(jk_top)]
            q_src = q_pool if len(q_pool) >= len(iq_top) else list(range(nq))
            k_src = k_pool if len(k_pool) >= len(jk_top) else list(range(nk))
            iq_r = rng.choice(q_src, size=len(iq_top), replace=False).tolist()
            jk_r = rng.choice(k_src, size=len(jk_top), replace=False).tolist()
            vq_r = vt_q[iq_r].sum(dim=0)
            vk_r = vt_k[jk_r].sum(dim=0)
            # Match exact L2 norm of vq_top / vk_top
            nq_top, nq_r = float(vq_top.norm()), float(vq_r.norm())
            nk_top, nk_r = float(vk_top.norm()), float(vk_r.norm())
            dq = -(vq_r * (nq_top / max(1e-12, nq_r))) if nq_r > 1e-12 else torch.zeros_like(vq_top)
            dk_vec = -(vk_r * (nk_top / max(1e-12, nk_r))) if nk_r > 1e-12 else torch.zeros_like(vk_top)
        else:
            raise ValueError(f'unknown mode: {mode!r}')

        h_map = specs.setdefault(l, {})
        if h not in h_map:
            h_map[h] = [torch.zeros(fb.T, fb.d, device=dev, dtype=dt), torch.zeros(fb.T, fb.d, device=dev, dtype=dt)]
        h_map[h][0][q_pos] += dq.to(device=dev, dtype=dt)
        h_map[h][1][k_pos] += dk_vec.to(device=dev, dtype=dt)
    return specs


def evaluate_qk_five_arms_row(
    fb,
    tokenizer,
    ks=(1, 5, 10),
    top_pairs=10,
    n_ctrl=5,
    lam=1e-6,
    use_gpu_cholesky=True,
    pad_token_id=None,
    seed=42,
):
    """End-to-end Stage 1 (OP-SAE Single presoftmax_grad, margin root) -> Stage 2 C_ij -> Stage 3 5-arm intervention."""
    # Stage 1: OP-SAE (Single) exact presoftmax_grad on margin root (single backward pass)
    s1 = unified_forward_backward(
        fb, tokenizer, method='OP_SAE_Single', root='margin', lam=lam,
        use_gpu_cholesky=use_gpu_cholesky, pad_token_id=pad_token_id, retain_p_grad=True,
    )
    vm = s1['valid_mask']
    valid_2d = (vm[:, None] & vm[None, :]).double()
    L_mat = torch.stack(
        [
            QFI.compute_edge_scores_from_p_grad(p, g, edge_score_mode='presoftmax_grad')
            for p, g in zip(s1['p_vals'], s1['p_grads'])
        ],
        dim=0,
    ) * valid_2d[None, None, :, :]

    max_k = max(ks)
    top_edges = EL.rank_positive_edges(L_mat, fb.T, max_k=max_k, min_layer=1)

    # Stage 2: Exact bilinear C_ij decomposition on Top edges (l >= 1)
    layer_cache = {}
    decomps = []
    max_decomp_err = 0.0
    for e in top_edges:
        dc = QFI.decompose_qk_score_pairs(
            fb, e['layer'], e['head'], e['q_pos'], e['k_pos'],
            valid_mask=vm, top_pairs=top_pairs, layer_cache=layer_cache,
        )
        max_decomp_err = max(
            max_decomp_err,
            dc['checks']['raw_decomp_err'],
            dc['checks']['centered_decomp_err'],
            dc['checks']['c_sum_err'],
        )
        decomps.append(dc)

    # Reference clean forward
    all_layers = sorted({d['layer'] for d in decomps})
    ref = QFI.run_with_score_deltas(fb, {}, record_layers=all_layers)
    ref_vec = run_with_qk_vector_ablation(fb, {})
    with torch.no_grad():
        real_ref = GR.real_values(fb, fb.x0[None])
    zero_delta_err = max(
        abs(ref['margin'] - float(real_ref['margin'][0])),
        abs(ref_vec['margin'] - float(real_ref['margin'][0])),
    )

    valid_pos = vm.nonzero(as_tuple=False).view(-1).tolist()
    top_edge_set = {(d['layer'], d['head'], d['q_pos'], d['k_pos']) for d in decomps}
    rng = np.random.default_rng(int(seed))

    def _mean_runs(runs):
        return dict(
            delta_margin=float(np.mean([x['delta_margin'] for x in runs])),
            abs_delta_margin=float(np.mean([x['abs_delta_margin'] for x in runs])),
            pred_flip=float(np.mean([x['pred_flip'] for x in runs])),
        )

    cumulative = {}
    for K in ks:
        sub = decomps[:K]
        if not sub:
            continue

        # Arm 1: Top-k Original
        orig_list = [(d['layer'], d['head'], d['q_pos'], d['k_pos'], -d['top_pairs_sum']) for d in sub]
        arm_orig = QFI._measure_intervention(fb, ref, orig_list)

        # Arm 2: Top-k Shuffled (n_ctrl seeds)
        shuf_runs = []
        for _ in range(n_ctrl):
            s_list = []
            for d in sub:
                s_sum, _ = QFI._sample_shuffled_pair_sum(d['C_ij'], d['top_pairs'], rng)
                s_list.append((d['layer'], d['head'], d['q_pos'], d['k_pos'], -s_sum))
            shuf_runs.append(QFI._measure_intervention(fb, ref, s_list))

        # Arm 3: Random-k (n_ctrl seeds)
        rand_runs = []
        for _ in range(n_ctrl):
            r_list = []
            for d in sub:
                r_sum = QFI._sample_random_pair_sum(d['C_ij'], len(d['top_pairs']), rng)
                r_list.append((d['layer'], d['head'], d['q_pos'], d['k_pos'], -r_sum))
            rand_runs.append(QFI._measure_intervention(fb, ref, r_list))

        # Arm 4 (Control A): Matched-DeltaS Same-Layer Same-Head Random-Edge (n_ctrl seeds)
        matched_re_runs = []
        for _ in range(n_ctrl):
            re_list = []
            for d in sub:
                l_i, h_i = d['layer'], d['head']
                # Sample a valid non-top (q', k') in the exact same (l, h)
                cand_q, cand_k = d['q_pos'], d['k_pos']
                for _try in range(32):
                    q_r = int(valid_pos[int(rng.integers(0, len(valid_pos)))])
                    k_r = int(valid_pos[int(rng.integers(0, len(valid_pos)))])
                    if (l_i, h_i, q_r, k_r) not in top_edge_set:
                        cand_q, cand_k = q_r, k_r
                        break
                re_list.append((l_i, h_i, cand_q, cand_k, -d['top_pairs_sum']))
            matched_re_runs.append(QFI._measure_intervention(fb, ref, re_list))

        # Arm 5 (Control B): Feature-Vector QK-Only Ablation (Top vs L2-norm-matched Random Active Features)
        specs_top = _build_featvec_ablation_specs(fb, sub, layer_cache, mode='top')
        fv_top_out = run_with_qk_vector_ablation(fb, specs_top)
        dm_fv_top = fv_top_out['margin'] - ref['margin']
        arm_fv_top = dict(
            delta_margin=float(dm_fv_top),
            abs_delta_margin=float(abs(dm_fv_top)),
            pred_flip=int(fv_top_out['pred_class'] != ref['pred_class']),
        )

        fv_rand_runs = []
        for _ in range(n_ctrl):
            specs_r = _build_featvec_ablation_specs(fb, sub, layer_cache, mode='rand_norm', rng=rng)
            fv_r_out = run_with_qk_vector_ablation(fb, specs_r)
            dm_r = fv_r_out['margin'] - ref['margin']
            fv_rand_runs.append(dict(
                delta_margin=float(dm_r),
                abs_delta_margin=float(abs(dm_r)),
                pred_flip=int(fv_r_out['pred_class'] != ref['pred_class']),
            ))

        cumulative[str(K)] = dict(
            n_edges=len(sub),
            total_abs_delta_s=float(sum(abs(d['top_pairs_sum']) for d in sub)),
            top_original=dict(
                delta_margin=float(arm_orig['delta_margin']),
                abs_delta_margin=float(arm_orig['abs_delta_margin']),
                pred_flip=int(arm_orig['pred_flip']),
            ),
            top_shuffled=_mean_runs(shuf_runs),
            random_pairs=_mean_runs(rand_runs),
            matched_ds_rand_edge=_mean_runs(matched_re_runs),
            featvec_top=arm_fv_top,
            featvec_rand_norm=_mean_runs(fv_rand_runs),
        )

    finite = bool(
        s1['finite']
        and np.isfinite(max_decomp_err)
        and np.isfinite(zero_delta_err)
        and all(
            np.isfinite(cumulative[k][arm]['delta_margin'])
            for k in cumulative
            for arm in ('top_original', 'top_shuffled', 'random_pairs', 'matched_ds_rand_edge', 'featvec_top', 'featvec_rand_norm')
        )
    )
    return dict(
        ref_margin=ref['margin'],
        ref_pred=ref['pred_class'],
        n_edges_selected=len(decomps),
        cumulative=cumulative,
        checks=dict(
            stage1_fwd_err=float(s1['fwd_err']),
            stage2_max_decomp_err=float(max_decomp_err),
            stage3_zero_delta_err=float(zero_delta_err),
            finite=finite,
        ),
    )
