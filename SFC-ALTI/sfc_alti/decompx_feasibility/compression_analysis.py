"""Experiment 1: Compression fidelity of existing SAE active subspaces on DecompX token contributions.

Evaluates whether an SAE that accurately reconstructs aggregated hidden states h_i^(l)
also preserves the individual per-token contribution vectors c_{i<-t}^(l).

Metrics (Section 4.4):
  - E_vector: ||C - C_hat||_F / (||C||_F + eps)
  - ER:       1 - ||C - C_hat||_F^2 / (||C||_F^2 + eps)
  - E_hidden: ||h - P_A h||_2 / (||h||_2 + eps)
  - E_target: sum_t |g^T (c_t - c_hat_t)| / (sum_t |g^T c_t| + eps)
  - Per-token cosine similarity, rank correlation (Spearman), token-type breakdown,
    and active decoder matrix rank / condition number.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from .metrics_and_eval import compute_spearman
from .sae_subspace import (
    SUBSPACE_METHODS,
    SubspaceOperator,
    active_decoder_ranks,
    extract_active_sae_subspace,
    apply_subspace_to_contributions,
    apply_subspace_to_hidden,
    build_subspace_operator,
)


def _token_type_mask(input_ids: Sequence[int], tokenizer) -> Dict[str, np.ndarray]:
    """Partition token positions into special ([CLS]/[SEP]) vs content tokens."""
    T = len(input_ids)
    special_ids = {
        getattr(tokenizer, "cls_token_id", None),
        getattr(tokenizer, "sep_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
    }
    is_special = np.array([int(tid) in special_ids for tid in input_ids], dtype=bool)
    is_cls = np.zeros(T, dtype=bool)
    is_cls[0] = True
    is_sep = np.zeros(T, dtype=bool)
    is_sep[-1] = True
    is_content = ~is_special
    return {
        "all": np.ones(T, dtype=bool),
        "cls": is_cls,
        "sep": is_sep,
        "content": is_content,
    }


def evaluate_operator_compression(
    op: SubspaceOperator,
    C: torch.Tensor,
    h_clean: torch.Tensor,
    g_target: Optional[torch.Tensor] = None,
    input_ids: Optional[Sequence[int]] = None,
    tokenizer=None,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Compute full Experiment 1 compression diagnostics for one subspace operator at one layer.

    Args:
      op:        SubspaceOperator built for this layer.
      C:         [T_pos, T_src, d] DecompX contribution tensor at hook site.
      h_clean:   [T_pos, d] clean aggregated hidden state at hook site.
      g_target:  Optional [T_pos, d] downstream target sensitivity (dR / dh^(l)) for E_target.
      input_ids: Optional token IDs for token-type breakdown.
      tokenizer: Optional tokenizer for special-token identification.
    """
    with torch.no_grad():
        C64 = C.detach().double()
        h64 = h_clean.detach().double()
        C_hat_raw, _ = apply_subspace_to_contributions(op, C)
        C_hat64 = C_hat_raw.detach().double()
        h_hat64 = apply_subspace_to_hidden(op, h_clean).detach().double()

        diff_C = C64 - C_hat64
        norm_C = float(C64.norm().item())
        norm_diff_C = float(diff_C.norm().item())
        e_vector = norm_diff_C / (norm_C + eps)
        er = 1.0 - (norm_diff_C ** 2) / ((norm_C ** 2) + eps)

        diff_h = h64 - h_hat64
        e_hidden = float(diff_h.norm().item() / (h64.norm().item() + eps))

        # Per-(pos, src) cosine similarity on non-negligible vectors
        c_norms = C64.norm(dim=-1)
        chat_norms = C_hat64.norm(dim=-1)
        valid_vec = c_norms > 1e-8
        if bool(valid_vec.any()):
            cos_all = (C64 * C_hat64).sum(dim=-1) / (c_norms * chat_norms + eps)
            mean_cos = float(cos_all[valid_vec].mean().item())
        else:
            mean_cos = 1.0

        # Per-source-token norm ranking correlation (aggregated over positions)
        src_norm_orig = C64.norm(dim=-1).sum(dim=0).cpu().numpy()
        src_norm_hat = C_hat64.norm(dim=-1).sum(dim=0).cpu().numpy()
        norm_spearman = compute_spearman(src_norm_orig, src_norm_hat)

        # Target-relevant contribution error E_target
        e_target = None
        target_spearman = None
        if g_target is not None:
            g64 = g_target.detach().double()  # [T_pos, d]
            # Per source token t: scalar target contribution sum_i g_i^T c_{i<-t}
            s_orig = torch.einsum("id,itd->t", g64, C64)
            s_hat = torch.einsum("id,itd->t", g64, C_hat64)
            num_t = float((s_orig - s_hat).abs().sum().item())
            den_t = float(s_orig.abs().sum().item())
            e_target = num_t / (den_t + eps)
            target_spearman = compute_spearman(s_orig.cpu().numpy(), s_hat.cpu().numpy())

        # Token-type breakdown (by target position i)
        token_type_errors: Dict[str, float] = {}
        if input_ids is not None and tokenizer is not None:
            masks = _token_type_mask(input_ids, tokenizer)
            for ttype, mask_np in masks.items():
                if mask_np.any():
                    m_idx = torch.as_tensor(np.where(mask_np)[0], device=C64.device)
                    c_sub = C64[m_idx]
                    d_sub = diff_C[m_idx]
                    token_type_errors[ttype] = float(d_sub.norm().item() / (c_sub.norm().item() + eps))

    return {
        "method": op.method,
        "rank": int(op.rank),
        "effective_rank_by_position": (None if op.effective_ranks is None else op.effective_ranks.tolist()),
        "discarded_sum_rel": float(diff_C.sum(dim=1).norm() / (h64.norm() + eps)),
        "seq_len": int(C.shape[0]),
        "E_vector": float(e_vector),
        "ER": float(er),
        "E_hidden": float(e_hidden),
        "E_target": None if e_target is None else float(e_target),
        "mean_vector_cosine": float(mean_cos),
        "norm_rank_spearman": float(norm_spearman),
        "target_rank_spearman": None if target_spearman is None else float(target_spearman),
        "token_type_E_vector": token_type_errors,
        "decoder_stats": op.diagnostics or {},
    }


def evaluate_layer_compression(
    layer_idx: int,
    C: torch.Tensor,
    h_clean: torch.Tensor,
    sae,
    rank: int,
    g_target: Optional[torch.Tensor] = None,
    pca_basis: Optional[torch.Tensor] = None,
    lam: float = 1e-6,
    methods: Sequence[str] = SUBSPACE_METHODS,
    input_ids: Optional[Sequence[int]] = None,
    tokenizer=None,
    seed: int = 42,
    downstream_check: Optional[Callable] = None,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate all requested subspace methods on one layer of one example."""
    results: Dict[str, Dict[str, Any]] = {}
    ranks = active_decoder_ranks(extract_active_sae_subspace(sae, h_clean)["D_a"])
    for m in methods:
        op = build_subspace_operator(
            method=m,
            h_clean=h_clean,
            rank=rank,
            sae=sae,
            lam=lam,
            pca_basis=pca_basis,
            contributions_for_oracle=C if m == "Oracle-SVD" else None,
            seed=int(seed) + 1009 * int(layer_idx),
            rank_by_position=ranks,
        )
        rec = evaluate_operator_compression(
            op=op,
            C=C,
            h_clean=h_clean,
            g_target=g_target,
            input_ids=input_ids,
            tokenizer=tokenizer,
        )
        if downstream_check is not None:
            rec.update(downstream_check(op))
        rec["layer"] = int(layer_idx)
        results[m] = rec
    return results


def summarize_compression_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-sample, per-layer Experiment 1 records by (layer, method)."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        key = f"L{rec['layer']:02d}__{rec['method']}"
        grouped.setdefault(key, []).append(rec)

    summary: Dict[str, Any] = {}
    scalar_keys = (
        "E_vector",
        "ER",
        "E_hidden",
        "E_target",
        "mean_vector_cosine",
        "norm_rank_spearman",
        "target_rank_spearman",
        "downstream_score_nae",
        "downstream_score_spearman",
        "discarded_sum_rel",
    )
    for key, rows in sorted(grouped.items()):
        agg: Dict[str, Any] = {
            "layer": rows[0]["layer"],
            "method": rows[0]["method"],
            "rank": rows[0]["rank"],
            "n_samples": len(rows),
        }
        for sk in scalar_keys:
            vals = [r[sk] for r in rows if r.get(sk) is not None and np.isfinite(r[sk])]
            agg[f"{sk}_n_valid"] = len(vals)
            if vals:
                arr = np.asarray(vals, dtype=float)
                agg[sk] = {
                    "mean": float(arr.mean()),
                    "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                    "median": float(np.median(arr)),
                }
            else:
                agg[sk] = None
        summary[key] = agg
    return summary
