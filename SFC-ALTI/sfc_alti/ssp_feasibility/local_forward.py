"""Exact real-BERT local forward segments from `attention.output.LayerNorm` hooks.

Hook location (verified against `sfc_alti.sae_hooks.attention_module`):
    h_l = model.bert.encoder.layer[l].attention.output.LayerNorm(...)

Adjacent hook segment F_l (h_l -> h_{l+1}):
    1. layer[l].intermediate (Linear + exact erf GELU)
    2. layer[l].output       (Linear + Dropout[eval=noop] + Residual(+h_l) + LayerNorm) -> x_{l+1}
    3. layer[l+1].attention  (real QK^T/sqrt(d_k) + ext_mask, real Softmax, real PV,
                              output Linear + Dropout[eval=noop] + Residual(+x_{l+1}) + LayerNorm) -> h_{l+1}

Top-layer classification tail q (h_{L-1} -> logits / fixed-direction margin):
    1. layer[L-1].intermediate
    2. layer[L-1].output
    3. model.bert.pooler     (dense on position 0 + Tanh)
    4. model.dropout         (eval=noop)
    5. model.classifier      (Linear -> 2-class logits)

Never uses frozen attention, frozen LayerNorm denominators, frozen GELU secants, or OP-SAE
backward projections during coalition evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from ..sae_hooks import attention_module, output_hook


@dataclass
class DualActivationCapture:
    """Captured clean and `[MASK]`-reference activations, logits, and fixed-class margins."""

    target_class: int
    original_logits: torch.Tensor          # [2]
    reference_logits: torch.Tensor         # [2]
    original_margin: float
    reference_margin: float
    delta_margin: float
    h_orig: Dict[int, torch.Tensor]        # layer -> [T, d]
    h_ref: Dict[int, torch.Tensor]         # layer -> [T, d]
    attention_mask: torch.Tensor           # [1, T]


def assert_bert_eval_mode(model) -> None:
    """Enforce frozen eval-mode BERT so Dropout is strictly disabled."""
    if model.training:
        raise AssertionError("BERT classifier must be in eval() mode (Dropout disabled)")
    if getattr(model.config, "model_type", None) != "bert":
        raise ValueError(f"Expected BERT model_type='bert', got {getattr(model.config, 'model_type', None)!r}")
    if int(getattr(model.config, "num_labels", 0)) != 2:
        raise ValueError("SSP feasibility margin requires binary classification (num_labels=2)")


def compute_fixed_class_margin(logits: torch.Tensor, target_class: int) -> torch.Tensor:
    """Compute fixed-direction margin `z_y - z_{1-y}` without flipping on prediction changes."""
    y = int(target_class)
    if y not in (0, 1):
        raise ValueError(f"Binary target_class must be 0 or 1, got {y}")
    if logits.shape[-1] != 2:
        raise ValueError(f"Expected trailing logit dim 2, got {tuple(logits.shape)}")
    return logits[..., y] - logits[..., 1 - y]


def get_bert_extended_attention_mask(
    model,
    attention_mask: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Build HuggingFace BERT extended additive attention mask `[B, 1, 1, T]` (`0.0` valid, `-inf` pad)."""
    if attention_mask.ndim != 2:
        raise ValueError(f"Expected 2D attention_mask [B, T], got {tuple(attention_mask.shape)}")
    target_dtype = dtype or next(model.parameters()).dtype
    try:
        ext = model.bert.get_extended_attention_mask(attention_mask, attention_mask.shape)
        return ext.to(device=attention_mask.device, dtype=target_dtype)
    except TypeError:
        # Compatibility with older transformers requiring `device` positional/keyword argument
        ext = model.bert.get_extended_attention_mask(
            attention_mask, attention_mask.shape, attention_mask.device
        )
        return ext.to(device=attention_mask.device, dtype=target_dtype)


def _broadcast_extended_mask(ext_mask: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Broadcast `[1, 1, 1, T]` extended mask to `[batch_size, 1, 1, T]` as a zero-copy view."""
    if ext_mask.shape[0] == batch_size:
        return ext_mask
    if ext_mask.shape[0] == 1:
        return ext_mask.expand(batch_size, -1, -1, -1)
    raise ValueError(
        f"Cannot broadcast extended_attention_mask batch={ext_mask.shape[0]} to coalition batch={batch_size}"
    )


def forward_tail_from_last_hook_full(model, h_last: torch.Tensor) -> torch.Tensor:
    """Run top-layer (`L-1`) MLP + Pooler + Classifier on full sequence `h_last` `[B, T, d]` -> logits `[B, 2]`."""
    assert_bert_eval_mode(model)
    if h_last.ndim != 3:
        raise ValueError(f"Expected 3D h_last [B, T, d], got {tuple(h_last.shape)}")
    last_layer = model.bert.encoder.layer[model.config.num_hidden_layers - 1]
    inter = last_layer.intermediate(h_last)
    seq_out = last_layer.output(inter, h_last)
    pooled = model.bert.pooler(seq_out)
    pooled = model.dropout(pooled)
    return model.classifier(pooled)


def forward_tail_from_last_hook_cls(model, h_last_cls: torch.Tensor) -> torch.Tensor:
    """Run top-layer (`L-1`) MLP + Pooler + Classifier on `[CLS]` only `h_last_cls` `[B, d]` -> logits `[B, 2]`.

    Because BERT's FFN and LayerNorm act token-wise and `BertPooler` reads only index 0,
    evaluating `[B, 1, d]` is mathematically identical to `forward_tail_from_last_hook_full`
    while avoiding `T - 1` unused token FFN evaluations in Experiment A and the final step of B1.
    """
    assert_bert_eval_mode(model)
    if h_last_cls.ndim == 2:
        h_3d = h_last_cls.unsqueeze(1)
    elif h_last_cls.ndim == 3 and h_last_cls.shape[1] == 1:
        h_3d = h_last_cls
    else:
        raise ValueError(f"Expected h_last_cls of shape [B, d] or [B, 1, d], got {tuple(h_last_cls.shape)}")
    last_layer = model.bert.encoder.layer[model.config.num_hidden_layers - 1]
    inter = last_layer.intermediate(h_3d)
    seq_out = last_layer.output(inter, h_3d)
    pooled = model.bert.pooler(seq_out)
    pooled = model.dropout(pooled)
    return model.classifier(pooled)


def forward_hook_to_hook(
    model,
    src_layer: int,
    dst_layer: int,
    h_src: torch.Tensor,
    extended_attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run real BERT modules from `attention.output.LayerNorm` at `src_layer` to `dst_layer`.

    Preserves real QK, real Softmax, real Value, real GELU, real Residual, and real LayerNorm.
    Also serves as the reserved forward interface `z(S) = F_l(h_l(S))` for future Stage S4 (B2)
    and multi-layer propagation.
    """
    assert_bert_eval_mode(model)
    L = int(model.config.num_hidden_layers)
    src = int(src_layer)
    dst = int(dst_layer)
    if not (0 <= src < dst < L):
        raise ValueError(f"Require 0 <= src_layer < dst_layer < {L}, got src={src}, dst={dst}")
    if h_src.ndim != 3:
        raise ValueError(f"Expected 3D h_src [B, T, d], got {tuple(h_src.shape)}")

    ext_mask = _broadcast_extended_mask(extended_attention_mask, h_src.shape[0])
    h_cur = h_src
    for l in range(src, dst):
        enc_l = model.bert.encoder.layer[l]
        inter = enc_l.intermediate(h_cur)
        x_next = enc_l.output(inter, h_cur)
        enc_next = model.bert.encoder.layer[l + 1]
        attn_outputs = enc_next.attention(x_next, attention_mask=ext_mask)
        h_cur = attn_outputs[0]
    return h_cur


def forward_from_hook_to_logits(
    model,
    upstream_layer: int,
    h_upstream: torch.Tensor,
    extended_attention_mask: Optional[torch.Tensor] = None,
    use_cls_tail_fastpath: bool = True,
) -> torch.Tensor:
    """Run real BERT tail from `attention.output.LayerNorm` at `upstream_layer` to final logits `[B, 2]`."""
    assert_bert_eval_mode(model)
    L = int(model.config.num_hidden_layers)
    l = int(upstream_layer)
    if not (0 <= l < L):
        raise ValueError(f"upstream_layer {l} out of range [0, {L - 1}]")

    if l == L - 1:
        if h_upstream.ndim == 2 or (h_upstream.ndim == 3 and h_upstream.shape[1] == 1):
            return forward_tail_from_last_hook_cls(model, h_upstream)
        if use_cls_tail_fastpath:
            return forward_tail_from_last_hook_cls(model, h_upstream[:, 0, :])
        return forward_tail_from_last_hook_full(model, h_upstream)

    if extended_attention_mask is None:
        raise ValueError("extended_attention_mask is required when upstream_layer < L - 1")
    h_last = forward_hook_to_hook(model, l, L - 1, h_upstream, extended_attention_mask)
    if use_cls_tail_fastpath:
        return forward_tail_from_last_hook_cls(model, h_last[:, 0, :])
    return forward_tail_from_last_hook_full(model, h_last)


def forward_b1_from_hook(
    model,
    h_l10: torch.Tensor,
    extended_attention_mask: torch.Tensor,
    target_class: int,
    upstream_layer: Optional[int] = None,
) -> torch.Tensor:
    """Experiment B1 value function: L10 (`L-2`) full sequence `[B, T, d]` -> fixed-class margin `[B]`."""
    L = int(model.config.num_hidden_layers)
    src = (L - 2) if upstream_layer is None else int(upstream_layer)
    logits = forward_from_hook_to_logits(
        model=model,
        upstream_layer=src,
        h_upstream=h_l10,
        extended_attention_mask=extended_attention_mask,
        use_cls_tail_fastpath=True,
    )
    return compute_fixed_class_margin(logits, target_class)


def capture_multi_layer_hooks(
    model,
    batch: Dict[str, torch.Tensor],
    layers: Sequence[int],
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Run one clean full BERT forward pass and capture `attention.output.LayerNorm` at `layers`."""
    assert_bert_eval_mode(model)
    captured: Dict[int, torch.Tensor] = {}
    handles = []
    unique_layers = sorted({int(l) for l in layers})
    try:
        for l in unique_layers:
            mod = attention_module(model, l)

            def _make_hook(layer_idx: int):
                def _hook(_mod, _inp, out):
                    captured[layer_idx] = out.detach().clone()
                    return out

                return _hook

            handles.append(mod.register_forward_hook(_make_hook(l)))
        with torch.no_grad():
            logits = model(**batch).logits.detach().clone()
    finally:
        for handle in handles:
            handle.remove()

    missing = [l for l in unique_layers if l not in captured]
    if missing:
        raise RuntimeError(f"Failed to capture SAE hook activations for layers: {missing}")
    return logits, captured


def capture_dual_layer_activations(
    model,
    orig_batch: Dict[str, torch.Tensor],
    ref_batch: Dict[str, torch.Tensor],
    layers: Sequence[int],
) -> DualActivationCapture:
    """Capture original `x` and `[MASK]` reference `x0` activations & margins for a single sequence."""
    if orig_batch["input_ids"].shape[0] != 1 or ref_batch["input_ids"].shape[0] != 1:
        raise ValueError("capture_dual_layer_activations expects batch_size == 1")
    logits_x, h_x = capture_multi_layer_hooks(model, orig_batch, layers)
    logits_x0, h_x0 = capture_multi_layer_hooks(model, ref_batch, layers)

    orig_lg = logits_x[0]
    ref_lg = logits_x0[0]
    target_class = int(orig_lg.argmax(dim=-1).item())
    m_orig = float(compute_fixed_class_margin(orig_lg, target_class).item())
    m_ref = float(compute_fixed_class_margin(ref_lg, target_class).item())
    attn_mask = orig_batch.get("attention_mask", torch.ones_like(orig_batch["input_ids"])).clone()

    return DualActivationCapture(
        target_class=target_class,
        original_logits=orig_lg,
        reference_logits=ref_lg,
        original_margin=m_orig,
        reference_margin=m_ref,
        delta_margin=m_orig - m_ref,
        h_orig={l: t[0] for l, t in h_x.items()},
        h_ref={l: t[0] for l, t in h_x0.items()},
        attention_mask=attn_mask,
    )


def compute_upstream_margin_gradient(
    model,
    upstream_layer: int,
    h_orig_2d: torch.Tensor,
    attention_mask_2d: torch.Tensor,
    target_class: int,
    cls_only: bool = False,
) -> torch.Tensor:
    """Compute real-model gradient `g = d m(x) / d h_upstream` (`[T, d]`) at original `h` for Top-M ranking."""
    assert_bert_eval_mode(model)
    if h_orig_2d.ndim != 2:
        raise ValueError(f"Expected 2D h_orig_2d [T, d], got {tuple(h_orig_2d.shape)}")
    L = int(model.config.num_hidden_layers)
    l = int(upstream_layer)

    if cls_only:
        if l != L - 1:
            raise ValueError("cls_only gradient is valid only at top layer L - 1")
        h_cls_var = h_orig_2d[0:1, :].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            lg = forward_tail_from_last_hook_cls(model, h_cls_var)
            m = compute_fixed_class_margin(lg, target_class).sum()
            (g_cls,) = torch.autograd.grad(m, h_cls_var)
        grad_full = torch.zeros_like(h_orig_2d)
        grad_full[0] = g_cls[0].detach()
        return grad_full

    ext_mask = get_bert_extended_attention_mask(model, attention_mask_2d, dtype=h_orig_2d.dtype)
    h_var = h_orig_2d.detach().unsqueeze(0).clone().requires_grad_(True)
    with torch.enable_grad():
        lg = forward_from_hook_to_logits(
            model=model,
            upstream_layer=l,
            h_upstream=h_var,
            extended_attention_mask=ext_mask,
            use_cls_tail_fastpath=True,
        )
        m = compute_fixed_class_margin(lg, target_class).sum()
        (g_3d,) = torch.autograd.grad(m, h_var)
    return g_3d[0].detach()
