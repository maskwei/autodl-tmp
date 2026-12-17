"""Experiment 0: Faithful DecompX reproduction for BERT + Equivalent Backward audit.

Implements Modarressi et al. (ACL 2023) DecompX token-vector decomposition across:
  - Multi-Head Attention (frozen attention probabilities P, exact OV propagation)
  - Residual Connections
  - LayerNorm (frozen clean denominator sigma, exact affine linear part + bias allocation)
  - FFN + GELU (official GeLU_ZO exact secant ratio Phi(u) = GELU(u)/u, NOT GELU'(u))
  - Bias Allocation ('absdot', 'norm', 'equal', 'none')
  - BERT Pooler (official tanh_ZO exact secant ratio tanh(v)/v)
  - Classification Head (both target-class logit attribution and unified margin root)

Mathematical equivalence check (Section 3.3):
  - When bias_decomp_type is 'none' or 'uniform', all local layer operators F_l are fixed
    linear operators independent of the per-token vectors c_t. Therefore, the scalar
    attribution R_t = w^T F_L ... F_1 c_t has an EXACT O(T) single-pass backward equivalent
    g = F_1^T ... F_L^T w, R_t = g^T c_t (+ constant bias share for 'uniform').
  - When bias_decomp_type in ('absdot', 'norm'), the per-token bias weights alpha_t depend
    nonlinearly on each token's intermediate vector v_{i<-t}, breaking exact single-pass
    backward equivalence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


OFFICIAL_BIAS_TYPES = ("absdot", "norm", "equal")
BIAS_DECOMP_TYPES = (*OFFICIAL_BIAS_TYPES, "none", "uniform")


@dataclass
class DecompXConfig:
    """Configuration mirroring official mohsenfayyaz/DecompX options."""

    include_biases: bool = True
    bias_decomp_type: str = "absdot"   # 'absdot' (official default), 'norm', 'equal', 'none'
    ffn_approx_type: str = "GeLU_ZO"   # exact secant ratio GELU(u)/u = Phi(u)
    tanh_approx_type: str = "ZO"       # exact secant ratio tanh(v)/v
    include_pooler: bool = True
    include_classifier: bool = True
    record_layers: Tuple[int, ...] = ()
    record_hook_contributions: bool = True  # record at attention.output.LayerNorm (SAE hook)
    record_layer_contributions: bool = True
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if self.bias_decomp_type not in BIAS_DECOMP_TYPES:
            raise ValueError(
                f"bias_decomp_type must be one of {BIAS_DECOMP_TYPES}, got {self.bias_decomp_type!r}"
            )
        if self.ffn_approx_type != "GeLU_ZO":
            raise ValueError(f"Only official ffn_approx_type='GeLU_ZO' is supported, got {self.ffn_approx_type!r}")
        if self.tanh_approx_type != "ZO":
            raise ValueError(f"Only official tanh_approx_type='ZO' is supported, got {self.tanh_approx_type!r}")


@dataclass
class DecompXResult:
    """Structured output of a single-example DecompX forward decomposition."""

    target_class: int
    logits_clean: torch.Tensor                  # [C]
    logits_reconstructed: torch.Tensor          # [C]
    token_logits: torch.Tensor                  # [T, C] per-source-token logit contribution
    bias_logits: torch.Tensor                   # [C] unallocated residual bias logit
    logit_scores: torch.Tensor                  # [T] target-class logit attribution
    margin_scores: torch.Tensor                 # [T] unified margin root attribution (target - other)
    layer_recon_errors: Dict[int, float]        # max abs reconstruction error per layer
    hook_recon_errors: Dict[int, float]         # max abs error at attention.output.LayerNorm
    final_logit_recon_error: float
    timings_sec: Dict[str, float]
    layer_relative_errors: Dict[int, float] = field(default_factory=dict)
    hook_relative_errors: Dict[int, float] = field(default_factory=dict)
    hook_contributions: Dict[int, torch.Tensor] = field(default_factory=dict)  # l -> [T, T, d] (pos, src, d)
    hook_biases: Dict[int, torch.Tensor] = field(default_factory=dict)         # l -> [T, d]
    hook_hiddens: Dict[int, torch.Tensor] = field(default_factory=dict)        # l -> [T, d]
    layer_contributions: Dict[int, torch.Tensor] = field(default_factory=dict) # l -> [T, T, d]
    layer_biases: Dict[int, torch.Tensor] = field(default_factory=dict)        # l -> [T, d]
    layer_hiddens: Dict[int, torch.Tensor] = field(default_factory=dict)       # l -> [T, d]
    ffn_gates: Dict[int, torch.Tensor] = field(default_factory=dict)           # l -> [T, m] GeLU_ZO gate


def _gelu_zo_gate(u: torch.Tensor) -> torch.Tensor:
    """Official DecompX GeLU_ZO exact secant ratio: GELU(u) / u = Phi(u) = 0.5 * (1 + erf(u / sqrt(2)))."""
    return 0.5 * (1.0 + torch.erf(u / math.sqrt(2.0)))


def _tanh_zo_gate(v: torch.Tensor) -> torch.Tensor:
    """Official DecompX tanh_ZO exact secant ratio: tanh(v) / v (limit 1 as v -> 0)."""
    big = v.abs() > 1e-6
    safe_v = torch.where(big, v, torch.ones_like(v))
    return torch.where(big, torch.tanh(v) / safe_v, torch.ones_like(v))


def _ln_sigma(x: torch.Tensor, ln: torch.nn.LayerNorm) -> torch.Tensor:
    """Clean LayerNorm denominator sqrt(Var(x) + eps), shape [..., 1]."""
    return torch.sqrt(x.var(dim=-1, unbiased=False, keepdim=True) + ln.eps)


def _ln_linear_part(C: torch.Tensor, sigma: torch.Tensor, ln: torch.nn.LayerNorm) -> torch.Tensor:
    """Apply exact linear part of LayerNorm to decomposed vectors C [..., d].

    Note: mean subtraction is linear, so sum_t (c_t - mean(c_t)) == (sum_t c_t) - mean(sum_t c_t).
    """
    centered = C - C.mean(dim=-1, keepdim=True)
    return centered * (ln.weight / sigma)


def allocate_bias_vectors(
    C: torch.Tensor,
    bias: torch.Tensor,
    bias_rem: torch.Tensor,
    mode: str,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate a bias vector across source-token components according to official DecompX rules.

    Args:
      C:        [T_pos, T_src, D] or [T_src, D] decomposed token contributions
      bias:     [T_pos, D] or [D] bias to allocate (broadcastable to C without T_src axis)
      bias_rem: [T_pos, D] or [D] running unallocated bias buffer
      mode:     'absdot', 'norm', 'equal', or 'none'
    Returns:
      (C_new, bias_rem_new) preserving sum_src C_new + bias_rem_new == sum_src C + bias_rem + bias.
    """
    if mode == "none":
        return C, bias_rem + bias

    src_dim = -2
    T_src = C.shape[src_dim]

    if bias.ndim == C.ndim - 1:
        b_exp = bias.unsqueeze(src_dim)
    elif bias.ndim == 1:
        b_exp = bias.view(*([1] * (C.ndim - 1)), -1)
    else:
        raise ValueError(f"Incompatible shapes for bias allocation: C={tuple(C.shape)}, bias={tuple(bias.shape)}")

    if mode == "uniform":
        share = b_exp / float(T_src)
        return C + share, bias_rem

    if mode == "absdot":
        weights = (C * b_exp).sum(dim=-1, keepdim=True).abs()
    elif mode == "norm":
        weights = C.norm(dim=-1, keepdim=True)
    elif mode == "equal":
        weights = (C.norm(dim=-1, keepdim=True) != 0).to(C.dtype)
    else:
        raise ValueError(f"Unknown bias_decomp_type: {mode!r}")
    weights = weights / (weights.sum(dim=src_dim, keepdim=True) + eps)
    return C + weights * b_exp, bias_rem


def _split_heads(attn_self, x: torch.Tensor) -> torch.Tensor:
    """[T, H*dk] -> [H, T, dk]."""
    return x.view(x.shape[0], attn_self.num_attention_heads, attn_self.attention_head_size).permute(1, 0, 2)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def validate_single_input(model, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    ids = batch["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2:
        raise ValueError("Expected one BERT sequence with at least two tokens")
    pad_id = model.config.pad_token_id
    if (pad_id is not None and bool((ids == pad_id).any())) or (
        "attention_mask" in batch and not bool(batch["attention_mask"].bool().all())
    ):
        raise ValueError("Expected one unpadded BERT sequence")
    if model.training or model.config.hidden_act != "gelu":
        raise ValueError("Expected eval-mode BERT with exact erf GELU")
    unsupported = set(batch) - {"input_ids", "attention_mask", "token_type_ids", "position_ids"}
    if unsupported:
        raise ValueError(f"Unsupported DecompX inputs: {sorted(unsupported)}")
    return ids


def input_activations(model, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    return model.bert.embeddings(
        input_ids=batch["input_ids"], token_type_ids=batch.get("token_type_ids"),
        position_ids=batch.get("position_ids"),
    )


def _reconstruction_error(C, bias, h, eps):
    diff = C.sum(dim=1) + bias - h
    return float(diff.abs().max()), float(diff.norm() / (h.norm() + eps))


@torch.no_grad()
def decompx_forward(
    model,
    batch: Dict[str, torch.Tensor],
    config: Optional[DecompXConfig] = None,
    layer_hook_fn=None,
    ffn_step_fn=None,
) -> DecompXResult:
    """Run faithful forward DecompX decomposition on a single unpadded BERT classification example.

    Args:
      model: BertForSequenceClassification in eval mode with exact erf GELU.
      batch: {'input_ids': [1, T], 'attention_mask': [1, T]} (single unpadded sequence).
      config: DecompXConfig (defaults to official absdot + GeLU_ZO + tanh_ZO).
      layer_hook_fn: Optional callable(layer_idx, C_hook, b_hook, h_hook) -> (C_hook', b_hook')
                     invoked at `bert.encoder.layer[l].attention.output.LayerNorm` (the exact SAE hook).
    """
    cfg = config or DecompXConfig()
    ids = validate_single_input(model, batch)
    official_rules = cfg.bias_decomp_type in OFFICIAL_BIAS_TYPES

    device = ids.device
    t_attn_total = 0.0
    t_ffn_total = 0.0
    t_other_total = 0.0
    _sync_if_cuda(device)
    t_start = time.perf_counter()

    # Clean reference logits
    ref_logits = model(**batch).logits[0]
    target_class = int(ref_logits.argmax().item())

    # Initial embedding output x0: [T, d]
    t0 = time.perf_counter()
    x_clean = input_activations(model, batch)[0]
    T, d = x_clean.shape
    # C[pos, src, d]: initial identity decomposition C[t, t, :] = x0[t, :]
    C = torch.zeros(T, T, d, device=device, dtype=x_clean.dtype)
    idx = torch.arange(T, device=device)
    C[idx, idx, :] = x_clean
    b_rem = torch.zeros(T, d, device=device, dtype=x_clean.dtype)
    _sync_if_cuda(device)
    t_other_total += time.perf_counter() - t0

    layer_recon_errors: Dict[int, float] = {}
    hook_recon_errors: Dict[int, float] = {}
    layer_relative_errors: Dict[int, float] = {}
    hook_relative_errors: Dict[int, float] = {}
    hook_contributions: Dict[int, torch.Tensor] = {}
    hook_biases: Dict[int, torch.Tensor] = {}
    hook_hiddens: Dict[int, torch.Tensor] = {}
    layer_contributions: Dict[int, torch.Tensor] = {}
    layer_biases: Dict[int, torch.Tensor] = {}
    layer_hiddens: Dict[int, torch.Tensor] = {}
    ffn_gates: Dict[int, torch.Tensor] = {}
    record_set = set(cfg.record_layers)

    L = model.config.num_hidden_layers
    for l in range(L):
        layer = model.bert.encoder.layer[l]
        attn_self = layer.attention.self
        attn_out_dense = layer.attention.output.dense
        ln1 = layer.attention.output.LayerNorm
        ffn_in = layer.intermediate.dense
        ffn_out = layer.output.dense
        ln2 = layer.output.LayerNorm

        # ---------------- 1. Multi-Head Attention ----------------
        _sync_if_cuda(device)
        t_a0 = time.perf_counter()
        q = _split_heads(attn_self, attn_self.query(x_clean))
        k = _split_heads(attn_self, attn_self.key(x_clean))
        P = torch.softmax(
            (q @ k.transpose(-1, -2)) / math.sqrt(attn_self.attention_head_size),
            dim=-1,
        )  # [H, T, T]

        # Clean attention output for exact LN1 denominator
        v_clean = _split_heads(attn_self, attn_self.value(x_clean))
        ctx_clean = (P @ v_clean).permute(1, 0, 2).reshape(T, d)
        attn_clean = attn_out_dense(ctx_clean)
        r1_clean = x_clean + attn_clean
        sigma1 = _ln_sigma(r1_clean, ln1)
        h_clean = ln1(r1_clean)

        # Decomposed OV propagation:
        # C_v = C @ W_V^T -> [T_pos, T_src, H, dk], mix over T_pos with P[H, i, j], then W_O^T
        H = attn_self.num_attention_heads
        dk = attn_self.attention_head_size
        C_v = F.linear(C, attn_self.value.weight)                       # [T, T, d]
        C_v_h = C_v.view(T, T, H, dk)
        if l == 0 and official_rules:
            # Upstream starts from one complete Value projection per source token.
            C_v_h[idx, idx] = v_clean.transpose(0, 1)
        # Out[i, s, h, dk] = sum_j P[h, i, j] * C_v_h[j, s, h, dk]
        C_ctx = torch.einsum("hij,jshk->ishk", P, C_v_h).reshape(T, T, d)
        C_attn = F.linear(C_ctx, attn_out_dense.weight)                 # [T, T, d]

        # Propagate running unallocated bias through linear OV as well
        b_v = F.linear(b_rem, attn_self.value.weight).view(T, H, dk)
        b_ctx = torch.einsum("hij,jhk->ihk", P, b_v).reshape(T, d)
        b_attn_prop = F.linear(b_ctx, attn_out_dense.weight)

        # Residual connection 1
        C_r1 = C + C_attn
        b_r1 = b_rem + b_attn_prop

        # Attention biases: W_O(b_V) + b_O (since sum_j P[h,i,j] == 1)
        if cfg.include_biases:
            attn_bias_vec = attn_out_dense.bias
            if l > 0 or not official_rules:
                attn_bias_vec = attn_bias_vec + F.linear(attn_self.value.bias, attn_out_dense.weight)
            attn_bias = attn_bias_vec.unsqueeze(0).expand(T, d)
            C_r1, b_r1 = allocate_bias_vectors(C_r1, attn_bias, b_r1, cfg.bias_decomp_type, eps=cfg.eps)

        # LayerNorm 1 (SAE hook position!)
        C_h = _ln_linear_part(C_r1, sigma1.unsqueeze(1), ln1)
        b_h = _ln_linear_part(b_r1, sigma1, ln1)
        if cfg.include_biases:
            ln1_bias = ln1.bias.unsqueeze(0).expand(T, d)
            C_h, b_h = allocate_bias_vectors(C_h, ln1_bias, b_h, cfg.bias_decomp_type, eps=cfg.eps)
        _sync_if_cuda(device)
        t_attn_total += time.perf_counter() - t_a0

        # Optional intervention / projection hook at exact SAE position
        if layer_hook_fn is not None:
            C_h, b_h = layer_hook_fn(l, C_h, b_h, h_clean)
        hook_recon_errors[l], hook_relative_errors[l] = _reconstruction_error(C_h, b_h, h_clean, cfg.eps)

        if cfg.record_hook_contributions and l in record_set:
            hook_contributions[l] = C_h.detach().clone()
            hook_biases[l] = b_h.detach().clone()
            hook_hiddens[l] = h_clean.detach().clone()

        # ---------------- 2. FFN + GELU (GeLU_ZO) ----------------
        _sync_if_cuda(device)
        t_f0 = time.perf_counter()
        u_clean = ffn_in(h_clean)                                       # [T, m]
        u_act = layer.intermediate.intermediate_act_fn(u_clean)
        gate = u_act / (u_clean + cfg.eps) if official_rules else _gelu_zo_gate(u_clean)
        ffn_clean = ffn_out(u_act)
        r2_clean = h_clean + ffn_clean
        sigma2 = _ln_sigma(r2_clean, ln2)
        x_next_clean = ln2(r2_clean)

        if ffn_step_fn is not None:
            C, b_rem, x_next_clean, _ = ffn_step_fn(l, layer, C_h, b_h, h_clean, cfg)
        else:
            # Linear W1 on C_h [T, T, d] -> [T, T, m]
            C_u = F.linear(C_h, ffn_in.weight)
            b_u = F.linear(b_h, ffn_in.weight)
            if cfg.include_biases:
                b1 = ffn_in.bias.unsqueeze(0).expand(T, -1)
                C_u, b_u = allocate_bias_vectors(C_u, b1, b_u, cfg.bias_decomp_type, eps=cfg.eps)

            # Apply exact GeLU_ZO secant gate
            C_g = C_u * gate.unsqueeze(1)
            b_g = b_u * gate

            # Linear W2: [T, T, m] -> [T, T, d]
            C_ffn = F.linear(C_g, ffn_out.weight)
            b_ffn = F.linear(b_g, ffn_out.weight)

            if cfg.include_biases:
                b2 = ffn_out.bias.unsqueeze(0).expand(T, d)
                C_ffn, b_ffn = allocate_bias_vectors(C_ffn, b2, b_ffn, cfg.bias_decomp_type, eps=cfg.eps)
            C_r2 = C_h + C_ffn
            b_r2 = b_h + b_ffn

            # LayerNorm 2
            C = _ln_linear_part(C_r2, sigma2.unsqueeze(1), ln2)
            b_rem = _ln_linear_part(b_r2, sigma2, ln2)
            if cfg.include_biases:
                ln2_bias = ln2.bias.unsqueeze(0).expand(T, d)
                C, b_rem = allocate_bias_vectors(C, ln2_bias, b_rem, cfg.bias_decomp_type, eps=cfg.eps)
        _sync_if_cuda(device)
        t_ffn_total += time.perf_counter() - t_f0

        x_clean = x_next_clean
        layer_recon_errors[l], layer_relative_errors[l] = _reconstruction_error(C, b_rem, x_clean, cfg.eps)
        if l in record_set:
            ffn_gates[l] = gate.detach().clone()
        if cfg.record_layer_contributions and l in record_set:
            layer_contributions[l] = C.detach().clone()
            layer_biases[l] = b_rem.detach().clone()
            layer_hiddens[l] = x_clean.detach().clone()

    # ---------------- 3. BERT Pooler + Classification Head ----------------
    _sync_if_cuda(device)
    t_h0 = time.perf_counter()
    C_cls = C[0]        # [T, d] contributions to [CLS]
    b_cls = b_rem[0]    # [d]
    x_cls_clean = x_clean[0]

    if cfg.include_pooler and hasattr(model.bert, "pooler") and model.bert.pooler is not None:
        pool_dense = model.bert.pooler.dense
        v_clean = pool_dense(x_cls_clean)
        tgate = torch.tanh(v_clean) / (v_clean + cfg.eps) if official_rules else _tanh_zo_gate(v_clean)

        C_p = F.linear(C_cls, pool_dense.weight)
        b_p = F.linear(b_cls, pool_dense.weight)
        if cfg.include_biases:
            C_p, b_p = allocate_bias_vectors(C_p, pool_dense.bias, b_p, cfg.bias_decomp_type, eps=cfg.eps)
        C_cls = C_p * tgate.unsqueeze(0)
        b_cls = b_p * tgate

    if cfg.include_classifier:
        clf = model.classifier
        token_logits = F.linear(C_cls, clf.weight)      # [T, num_labels]
        bias_logits = F.linear(b_cls, clf.weight)       # [num_labels]
        if cfg.include_biases and clf.bias is not None:
            token_logits, bias_logits = allocate_bias_vectors(
                token_logits, clf.bias, bias_logits, cfg.bias_decomp_type, eps=cfg.eps
            )
    else:
        token_logits = C_cls
        bias_logits = b_cls

    logits_reconstructed = token_logits.sum(dim=0) + bias_logits
    final_logit_err = float((logits_reconstructed - ref_logits).abs().max().item())

    logit_scores = token_logits[:, target_class]
    other_class = 1 - target_class
    margin_scores = token_logits[:, target_class] - token_logits[:, other_class]

    _sync_if_cuda(device)
    t_other_total += time.perf_counter() - t_h0
    t_total = time.perf_counter() - t_start

    return DecompXResult(
        target_class=target_class,
        logits_clean=ref_logits.detach().clone(),
        logits_reconstructed=logits_reconstructed.detach().clone(),
        token_logits=token_logits.detach().clone(),
        bias_logits=bias_logits.detach().clone(),
        logit_scores=logit_scores.detach().clone(),
        margin_scores=margin_scores.detach().clone(),
        layer_recon_errors=layer_recon_errors,
        hook_recon_errors=hook_recon_errors,
        final_logit_recon_error=final_logit_err,
        layer_relative_errors=layer_relative_errors,
        hook_relative_errors=hook_relative_errors,
        timings_sec={
            "total": t_total,
            "attention_decomp": t_attn_total,
            "ffn_decomp": t_ffn_total,
            "other": t_other_total,
        },
        hook_contributions=hook_contributions,
        hook_biases=hook_biases,
        hook_hiddens=hook_hiddens,
        layer_contributions=layer_contributions,
        layer_biases=layer_biases,
        layer_hiddens=layer_hiddens,
        ffn_gates=ffn_gates,
    )


def decompx_equivalent_backward(
    model,
    batch: Dict[str, torch.Tensor],
    root: str = "margin",
    bias_decomp_type: str = "none",
    include_biases: bool = True,
) -> Dict[str, Any]:
    """Exact O(T) single-pass Equivalent Backward for fixed-operator DecompX.

    Valid mathematically when bias_decomp_type is 'none' or 'uniform':
      - 'none':  R_t = g^T x_0[t], where g = F_1^T ... F_L^T w.
      - 'uniform': R_t = g^T x_0[t] + (1/T) * (R_total - sum_s g^T x_0[s]),
                 because every constant bias b^(l) distributed equally across T tokens
                 adds an identical scalar (1/T) <g^(l), b^(l)> to every token t, whose
                 sum over all layers equals (1/T) * (R(x_0) - R_linear(x_0)).

    For 'absdot' or 'norm', bias weights depend nonlinearly on intermediate token vectors
    c_{i<-t}, so no exact single-pass backward equivalent exists.
    """
    if root not in ("logit", "margin"):
        raise ValueError(f"root must be 'logit' or 'margin', got {root!r}")
    if bias_decomp_type not in ("none", "uniform"):
        raise ValueError("Equivalent backward requires 'none' or fixed 'uniform' allocation")
    ids = validate_single_input(model, batch)
    device = ids.device
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    # Step 1: record clean frozen gates in no_grad
    with torch.no_grad():
        x_clean = input_activations(model, batch)[0]
        T, d = x_clean.shape
        Ps, s1s, s2s, gates = [], [], [], []
        xc = x_clean
        for l in range(model.config.num_hidden_layers):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            q, k = _split_heads(a, a.query(xc)), _split_heads(a, a.key(xc))
            P = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(a.attention_head_size), dim=-1)
            v = _split_heads(a, a.value(xc))
            r1 = xc + layer.attention.output.dense((P @ v).permute(1, 0, 2).reshape(T, d))
            ln1 = layer.attention.output.LayerNorm
            s1 = _ln_sigma(r1, ln1)
            h = ln1(r1)
            u = layer.intermediate.dense(h)
            gate = _gelu_zo_gate(u)
            r2 = h + layer.output.dense(layer.intermediate.intermediate_act_fn(u))
            ln2 = layer.output.LayerNorm
            s2 = _ln_sigma(r2, ln2)
            xc = ln2(r2)
            Ps.append(P)
            s1s.append(s1)
            s2s.append(s2)
            gates.append(gate)
        v_pool = model.bert.pooler.dense(xc[0])
        tgate = _tanh_zo_gate(v_pool)
        ref_logits = model(**batch).logits[0]
        target_class = int(ref_logits.argmax().item())

    # Step 2: run fixed-operator affine forward with autograd w.r.t. x0
    x0_var = x_clean.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        x = x0_var
        for l in range(model.config.num_hidden_layers):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            v = _split_heads(a, F.linear(x, a.value.weight, a.value.bias if include_biases else None))
            ctx = (Ps[l] @ v).permute(1, 0, 2).reshape(T, d)
            o = layer.attention.output.dense
            r1 = x + F.linear(ctx, o.weight, o.bias if include_biases else None)
            ln1 = layer.attention.output.LayerNorm
            h = _ln_linear_part(r1, s1s[l], ln1) + (ln1.bias if include_biases else 0.0)
            w1, w2 = layer.intermediate.dense, layer.output.dense
            u = F.linear(h, w1.weight, w1.bias if include_biases else None)
            r2 = h + F.linear(u * gates[l], w2.weight, w2.bias if include_biases else None)
            ln2 = layer.output.LayerNorm
            x = _ln_linear_part(r2, s2s[l], ln2) + (ln2.bias if include_biases else 0.0)
        pool, cls = model.bert.pooler.dense, model.classifier
        pooled = F.linear(x[0], pool.weight, pool.bias if include_biases else None) * tgate
        logits = F.linear(pooled, cls.weight, cls.bias if include_biases else None)
        scalar_out = logits[target_class] if root == "logit" else (logits[target_class] - logits[1 - target_class])
        (g_x0,) = torch.autograd.grad(scalar_out, x0_var)

    linear_scores = (g_x0 * x_clean).sum(dim=-1)  # [T]
    if bias_decomp_type == "uniform" and include_biases:
        total_bias_scalar = float(scalar_out.detach().item()) - float(linear_scores.sum().item())
        scores = linear_scores + (total_bias_scalar / float(T))
    else:
        scores = linear_scores

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - t0
    return {
        "scores": scores.detach().clone(),
        "grad_x0": g_x0.detach().clone(),
        "target_class": target_class,
        "scalar_out": float(scalar_out.detach().item()),
        "runtime_sec": elapsed,
        "root": root,
        "bias_decomp_type": bias_decomp_type,
    }


def check_backward_equivalence(
    model,
    batch: Dict[str, torch.Tensor],
    root: str = "margin",
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Audit exact mathematical equivalence between forward DecompX and Equivalent Backward.

    Checks all three regimes:
      1. bias_decomp_type='none'   -> MUST be exact (max_abs_diff <= atol)
      2. bias_decomp_type='uniform' -> MUST be exact (max_abs_diff <= atol)
      3. bias_decomp_type='absdot' -> Measures divergence caused by vector-dependent bias allocation
    """
    report: Dict[str, Any] = {"root": root, "atol": float(atol), "modes": {}}
    for mode in ("none", "uniform"):
        fwd = decompx_forward(model, batch, DecompXConfig(bias_decomp_type=mode))
        bwd = decompx_equivalent_backward(model, batch, root=root, bias_decomp_type=mode)
        fwd_s = fwd.margin_scores if root == "margin" else fwd.logit_scores
        diff = (fwd_s - bwd["scores"]).abs()
        max_diff = float(diff.max().item())
        rel_diff = float(diff.norm().item() / (fwd_s.norm().item() + 1e-12))
        report["modes"][mode] = {
            "exact_equivalent": max_diff <= atol,
            "max_abs_diff": max_diff,
            "rel_l2_diff": rel_diff,
            "forward_time_sec": fwd.timings_sec["total"],
            "backward_time_sec": bwd["runtime_sec"],
            "speedup_backward_over_forward": fwd.timings_sec["total"] / max(bwd["runtime_sec"], 1e-9),
        }

    # Compare official 'absdot' against 'none' backward to quantify bias-allocation effect
    fwd_absdot = decompx_forward(model, batch, DecompXConfig(bias_decomp_type="absdot"))
    bwd_none = decompx_equivalent_backward(model, batch, root=root, bias_decomp_type="none")
    s_absdot = fwd_absdot.margin_scores if root == "margin" else fwd_absdot.logit_scores
    diff_absdot = (s_absdot - bwd_none["scores"]).abs()
    report["modes"]["absdot_vs_backward_none"] = {
        "exact_equivalent": False,
        "reason": "absdot bias weights alpha_t = |<c_t, b>| / sum |<c_s, b>| depend nonlinearly on intermediate per-token vectors",
        "max_abs_diff": float(diff_absdot.max().item()),
        "rel_l2_diff": float(diff_absdot.norm().item() / (s_absdot.norm().item() + 1e-12)),
        "forward_time_sec": fwd_absdot.timings_sec["total"],
    }
    return report


class FiniteDiffOVQKInterface:
    """Reserved interface for future unified OP-SAE (OV+QK) + DecompX finite-difference split.

    Mathematical identity (Section 7):
        Delta O = P_bar @ Delta V + Delta P @ V_bar
        where P_bar = 0.5 * (P + P'), V_bar = 0.5 * (V + V').

    This stage ONLY defines the exact identity helper and interface contract.
    Full Softmax path integration and QK scalar overlay are deliberately NOT implemented
    until Experiments 0-3 pass their acceptance gates.
    """

    @staticmethod
    def decompose_attention_delta(
        P: torch.Tensor,
        P_prime: torch.Tensor,
        V: torch.Tensor,
        V_prime: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Exact midpoint finite-difference split: O - O' == ov_term + qk_term."""
        P_bar = 0.5 * (P + P_prime)
        V_bar = 0.5 * (V + V_prime)
        dP = P - P_prime
        dV = V - V_prime
        ov_term = P_bar @ dV
        qk_term = dP @ V_bar
        total = (P @ V) - (P_prime @ V_prime)
        identity_err = float(((ov_term + qk_term) - total).abs().max().item())
        return {
            "ov_term": ov_term,
            "qk_term": qk_term,
            "total": total,
            "identity_err": torch.tensor(identity_err, dtype=torch.float64),
        }
