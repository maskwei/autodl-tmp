"""Online numerical-risk and propagation diagnostics for SSP Phase 2 (Section 9).

Tracks:
  9.1 Small-denominator amplification & cancellation diagnostics
  9.2 SAE transient (mid-coalition out-of-endpoint-support) activations
  9.3 Reconstruction residual vector projection & orthogonal remainder diagnostics

All accumulators run online over coalition batches without retaining all coalition hidden states,
and never modify or mask non-finite values in the mathematical propagation path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def _safe_quantiles(arr: np.ndarray, qs: List[float]) -> Dict[str, Optional[float]]:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {f"q{int(round(q * 100)):02d}": None for q in qs}
    vals = np.quantile(finite, qs)
    return {f"q{int(round(q * 100)):02d}": float(v) for q, v in zip(qs, vals)}


@dataclass
class SmallDenominatorDiagnostics:
    """Diagnostics for `b_j(S) = (a_j(S) - a_j(0)) / Delta_a_j` and scalarized weights `w_j = R_j / Delta_a_j`."""

    near_zero_threshold: float = 1e-5
    dummy_player_tol: float = 1e-6

    # Static endpoint statistics (populated once when target is constructed)
    total_active_propagated_nodes: int = 0
    zero_delta_nodes_with_nonzero_top_contrib: int = 0
    zero_delta_dummy_violation: bool = False
    unassigned_signed_mass: float = 0.0
    unassigned_absolute_mass: float = 0.0
    unassigned_abs_share: Optional[float] = None
    top_total_signed_mass: float = 0.0
    top_total_abs_mass: float = 0.0

    minimum_nonzero_abs_delta: Optional[float] = None
    delta_quantiles: Dict[str, Optional[float]] = field(default_factory=dict)
    near_zero_denominator_count: int = 0
    maximum_abs_multiplier: Optional[float] = None
    multiplier_quantiles: Dict[str, Optional[float]] = field(default_factory=dict)

    # Online coalition-batch statistics
    evaluated_states: int = 0
    maximum_abs_normalized_activation: float = 0.0
    maximum_abs_weighted_term: float = 0.0
    sum_propagated_abs_mass: float = 0.0
    max_propagated_abs_mass: float = 0.0
    sum_abs_net_scalar: float = 0.0
    max_cancellation_ratio: float = 0.0
    nonfinite_count: int = 0

    def init_from_endpoints(
        self,
        deltas: np.ndarray,
        top_contribs: np.ndarray,
        *,
        unassigned_signed: float = 0.0,
        unassigned_abs: float = 0.0,
        zero_delta_nonzero_top_count: int = 0,
    ) -> None:
        """Populate static endpoint denominator and multiplier distributions."""
        d64 = np.asarray(deltas, dtype=np.float64)
        r64 = np.asarray(top_contribs, dtype=np.float64)
        abs_d = np.abs(d64)
        nz_mask = abs_d > 0.0

        self.total_active_propagated_nodes = int(nz_mask.sum())
        self.zero_delta_nodes_with_nonzero_top_contrib = int(zero_delta_nonzero_top_count)
        self.zero_delta_dummy_violation = bool(
            zero_delta_nonzero_top_count > 0 and abs(unassigned_abs) > float(self.dummy_player_tol)
        )
        self.unassigned_signed_mass = float(unassigned_signed)
        self.unassigned_absolute_mass = float(unassigned_abs)
        self.top_total_signed_mass = float(r64.sum() + unassigned_signed)
        self.top_total_abs_mass = float(np.abs(r64).sum() + unassigned_abs)
        self.unassigned_abs_share = (
            float(unassigned_abs / self.top_total_abs_mass) if self.top_total_abs_mass > 0.0 else 0.0
        )

        qs = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        if bool(nz_mask.any()):
            nz_d = abs_d[nz_mask]
            mult = np.abs(r64[nz_mask] / d64[nz_mask])
            self.minimum_nonzero_abs_delta = float(nz_d.min())
            self.delta_quantiles = _safe_quantiles(nz_d, qs)
            self.near_zero_denominator_count = int((nz_d < float(self.near_zero_threshold)).sum())
            finite_mult = mult[np.isfinite(mult)]
            self.maximum_abs_multiplier = float(finite_mult.max()) if finite_mult.size > 0 else None
            self.multiplier_quantiles = _safe_quantiles(mult, qs)
            self.nonfinite_count += int((~np.isfinite(mult)).sum())
        else:
            self.minimum_nonzero_abs_delta = None
            self.delta_quantiles = {f"q{int(round(q * 100)):02d}": None for q in qs}
            self.near_zero_denominator_count = 0
            self.maximum_abs_multiplier = None
            self.multiplier_quantiles = {f"q{int(round(q * 100)):02d}": None for q in qs}

    def update_batch(
        self,
        b_terms: torch.Tensor,
        weighted_terms: torch.Tensor,
        g_vals: torch.Tensor,
    ) -> None:
        """Update online statistics from a batch of normalized activations `b_j(S)` and weighted terms."""
        with torch.no_grad():
            bsz = int(g_vals.shape[0])
            if bsz == 0:
                return
            self.evaluated_states += bsz

            nf_b = int((~torch.isfinite(b_terms)).sum().item()) if b_terms.numel() > 0 else 0
            nf_w = int((~torch.isfinite(weighted_terms)).sum().item()) if weighted_terms.numel() > 0 else 0
            nf_g = int((~torch.isfinite(g_vals)).sum().item())
            self.nonfinite_count += nf_b + nf_w + nf_g

            if b_terms.numel() > 0:
                abs_b = b_terms.abs()
                fin_b = abs_b[torch.isfinite(abs_b)]
                if fin_b.numel() > 0:
                    self.maximum_abs_normalized_activation = max(
                        self.maximum_abs_normalized_activation, float(fin_b.max().item())
                    )

            if weighted_terms.numel() > 0:
                abs_w = weighted_terms.abs()
                fin_w = abs_w[torch.isfinite(abs_w)]
                if fin_w.numel() > 0:
                    self.maximum_abs_weighted_term = max(
                        self.maximum_abs_weighted_term, float(fin_w.max().item())
                    )
                per_state_abs_mass = abs_w.sum(dim=-1)
                fin_mask = torch.isfinite(per_state_abs_mass) & torch.isfinite(g_vals)
                if bool(fin_mask.any()):
                    pm = per_state_abs_mass[fin_mask]
                    gv = g_vals[fin_mask].abs()
                    self.sum_propagated_abs_mass += float(pm.sum().item())
                    self.max_propagated_abs_mass = max(self.max_propagated_abs_mass, float(pm.max().item()))
                    self.sum_abs_net_scalar += float(gv.sum().item())
                    # Per-state cancellation ratio: sum_j |R_j b_j(S)| / (|sum_j R_j b_j(S)| + 1e-12)
                    ratios = pm / (gv + 1e-12)
                    self.max_cancellation_ratio = max(self.max_cancellation_ratio, float(ratios.max().item()))

    def to_dict(self) -> Dict[str, Any]:
        mean_abs_mass = (
            self.sum_propagated_abs_mass / self.evaluated_states if self.evaluated_states > 0 else 0.0
        )
        mean_abs_net = self.sum_abs_net_scalar / self.evaluated_states if self.evaluated_states > 0 else 0.0
        global_cancel_ratio = (
            self.sum_propagated_abs_mass / (self.sum_abs_net_scalar + 1e-12)
            if self.evaluated_states > 0
            else None
        )
        return {
            "near_zero_threshold": float(self.near_zero_threshold),
            "dummy_player_tol": float(self.dummy_player_tol),
            "total_active_propagated_nodes": int(self.total_active_propagated_nodes),
            "zero_delta_nodes_with_nonzero_top_contrib": int(self.zero_delta_nodes_with_nonzero_top_contrib),
            "zero_delta_dummy_violation": bool(self.zero_delta_dummy_violation),
            "minimum_nonzero_abs_delta": self.minimum_nonzero_abs_delta,
            "delta_quantiles": dict(self.delta_quantiles),
            "near_zero_denominator_count": int(self.near_zero_denominator_count),
            "maximum_abs_multiplier": self.maximum_abs_multiplier,
            "multiplier_quantiles": dict(self.multiplier_quantiles),
            "evaluated_states": int(self.evaluated_states),
            "maximum_abs_normalized_activation": float(self.maximum_abs_normalized_activation),
            "maximum_abs_weighted_term": float(self.maximum_abs_weighted_term),
            "propagated_absolute_mass_mean": float(mean_abs_mass),
            "propagated_absolute_mass_max": float(self.max_propagated_abs_mass),
            "net_scalar_abs_mean": float(mean_abs_net),
            "cancellation_ratio_definition": "sum_states(sum_j |R_j b_j(S)|) / (sum_states(|g(S)|) + 1e-12)",
            "cancellation_ratio": float(global_cancel_ratio) if global_cancel_ratio is not None else None,
            "max_state_cancellation_ratio": float(self.max_cancellation_ratio),
            "unassigned_signed_mass": float(self.unassigned_signed_mass),
            "unassigned_absolute_mass": float(self.unassigned_absolute_mass),
            "unassigned_abs_share": self.unassigned_abs_share,
            "top_total_signed_mass": float(self.top_total_signed_mass),
            "top_total_abs_mass": float(self.top_total_abs_mass),
            "nonfinite_count": int(self.nonfinite_count),
        }


@dataclass
class TransientActivationDiagnostics:
    """Diagnostics for SAE features activated during intermediate L10 coalitions outside endpoint support."""

    endpoint_support_size: int = 0
    endpoint_equal_active_size: int = 0  # features active at endpoints but Delta_a == 0
    evaluated_states: int = 0
    states_with_transient: int = 0
    sum_transient_feature_count: float = 0.0
    max_transient_feature_count: int = 0
    sum_transient_activation_l1: float = 0.0
    max_transient_activation_l1: float = 0.0
    sum_transient_decoded_norm: float = 0.0
    max_transient_decoded_norm: float = 0.0
    sum_transient_decoded_norm_ratio: float = 0.0
    max_transient_decoded_norm_ratio: float = 0.0
    sum_endpoint_equal_interior_changed_count: float = 0.0
    max_endpoint_equal_interior_changed_count: int = 0

    def update_batch(
        self,
        a_batch: torch.Tensor,
        endpoint_support_mask: torch.Tensor,
        endpoint_equal_mask: torch.Tensor,
        a_ref_1d: torch.Tensor,
        z_batch: torch.Tensor,
        decoder_weight: torch.Tensor,
        input_scale: float,
    ) -> None:
        """Accumulate transient activation statistics for a batch of encoded L11 features `[B, dict_size]`."""
        with torch.no_grad():
            bsz = int(a_batch.shape[0])
            if bsz == 0:
                return
            self.evaluated_states += bsz

            active_mask = a_batch != 0.0
            trans_mask = active_mask & (~endpoint_support_mask.unsqueeze(0))
            trans_counts = trans_mask.sum(dim=-1)  # [B]
            has_trans = trans_counts > 0
            self.states_with_transient += int(has_trans.sum().item())
            self.sum_transient_feature_count += float(trans_counts.sum().item())
            self.max_transient_feature_count = max(
                self.max_transient_feature_count, int(trans_counts.max().item())
            )

            trans_acts = a_batch * trans_mask.to(a_batch.dtype)
            trans_l1 = trans_acts.abs().sum(dim=-1)
            self.sum_transient_activation_l1 += float(trans_l1.sum().item())
            self.max_transient_activation_l1 = max(
                self.max_transient_activation_l1, float(trans_l1.max().item())
            )

            # Decoded hidden increment attributable to transient features: (trans_acts @ W_dec^T) / input_scale
            # decoder_weight has shape [d, dict_size]
            if bool(has_trans.any()):
                trans_dec = torch.matmul(trans_acts, decoder_weight.t()) / float(input_scale)
                trans_norm = trans_dec.norm(dim=-1)
                z_norm = z_batch.norm(dim=-1).clamp_min(1e-12)
                ratio = trans_norm / z_norm
                self.sum_transient_decoded_norm += float(trans_norm.sum().item())
                self.max_transient_decoded_norm = max(
                    self.max_transient_decoded_norm, float(trans_norm.max().item())
                )
                self.sum_transient_decoded_norm_ratio += float(ratio.sum().item())
                self.max_transient_decoded_norm_ratio = max(
                    self.max_transient_decoded_norm_ratio, float(ratio.max().item())
                )

            # Features where a(N) == a(0) != 0 (so Delta_a == 0) yet a(S) != a(0) inside coalitions
            if bool(endpoint_equal_mask.any()):
                eq_idx = torch.nonzero(endpoint_equal_mask, as_tuple=False).squeeze(-1)
                diff_eq = (a_batch.index_select(1, eq_idx) != a_ref_1d.index_select(0, eq_idx).unsqueeze(0)).sum(dim=-1)
                self.sum_endpoint_equal_interior_changed_count += float(diff_eq.sum().item())
                self.max_endpoint_equal_interior_changed_count = max(
                    self.max_endpoint_equal_interior_changed_count, int(diff_eq.max().item())
                )

    def to_dict(self) -> Dict[str, Any]:
        n = self.evaluated_states
        return {
            "endpoint_support_size": int(self.endpoint_support_size),
            "endpoint_equal_active_size": int(self.endpoint_equal_active_size),
            "evaluated_states": int(n),
            "states_with_transient": int(self.states_with_transient),
            "transient_feature_rate": float(self.states_with_transient / n) if n > 0 else 0.0,
            "transient_feature_count_mean": float(self.sum_transient_feature_count / n) if n > 0 else 0.0,
            "transient_feature_count_max": int(self.max_transient_feature_count),
            "transient_activation_l1_mean": float(self.sum_transient_activation_l1 / n) if n > 0 else 0.0,
            "transient_activation_l1_max": float(self.max_transient_activation_l1),
            "transient_decoded_increment_norm_mean": float(self.sum_transient_decoded_norm / n) if n > 0 else 0.0,
            "transient_decoded_increment_norm_max": float(self.max_transient_decoded_norm),
            "transient_decoded_norm_ratio_mean": float(self.sum_transient_decoded_norm_ratio / n) if n > 0 else 0.0,
            "transient_decoded_norm_ratio_max": float(self.max_transient_decoded_norm_ratio),
            "endpoint_equal_but_interior_changed_count_mean": (
                float(self.sum_endpoint_equal_interior_changed_count / n) if n > 0 else 0.0
            ),
            "endpoint_equal_but_interior_changed_count_max": int(self.max_endpoint_equal_interior_changed_count),
        }


@dataclass
class ResidualProjectionDiagnostics:
    """Diagnostics for L11 reconstruction error projection `b_e(S) = <e(S)-e(0), Delta_e> / ||Delta_e||^2`."""

    delta_e_norm: float = 0.0
    delta_e_norm_sq: float = 0.0
    error_top_contrib: float = 0.0
    error_top_abs_share: Optional[float] = None
    error_propagated_contrib: Optional[float] = None
    error_propagated_abs_share: Optional[float] = None
    error_small_denom_event: bool = False
    error_zero_denom_event: bool = False

    evaluated_states: int = 0
    sum_proj_coeff: float = 0.0
    min_proj_coeff: Optional[float] = None
    max_proj_coeff: Optional[float] = None
    max_abs_proj_coeff: float = 0.0
    sum_orth_norm: float = 0.0
    max_orth_norm: float = 0.0
    sum_orth_norm_ratio: float = 0.0
    max_orth_norm_ratio: float = 0.0
    nonfinite_count: int = 0

    def update_batch(
        self,
        de_s: torch.Tensor,
        delta_e: torch.Tensor,
        b_e: torch.Tensor,
    ) -> None:
        """Accumulate projection coefficient and orthogonal residual component statistics."""
        with torch.no_grad():
            bsz = int(b_e.shape[0])
            if bsz == 0:
                return
            self.evaluated_states += bsz
            nf = int((~torch.isfinite(b_e)).sum().item())
            self.nonfinite_count += nf
            fin_mask = torch.isfinite(b_e)
            if bool(fin_mask.any()):
                be_f = b_e[fin_mask]
                self.sum_proj_coeff += float(be_f.sum().item())
                bmin = float(be_f.min().item())
                bmax = float(be_f.max().item())
                self.min_proj_coeff = bmin if self.min_proj_coeff is None else min(self.min_proj_coeff, bmin)
                self.max_proj_coeff = bmax if self.max_proj_coeff is None else max(self.max_proj_coeff, bmax)
                self.max_abs_proj_coeff = max(self.max_abs_proj_coeff, float(be_f.abs().max().item()))

                # Orthogonal remainder: r_orth(S) = (e(S) - e(0)) - b_e(S) * Delta_e
                de_f = de_s[fin_mask]
                orth = de_f - be_f.unsqueeze(-1) * delta_e.unsqueeze(0)
                orth_norm = orth.norm(dim=-1)
                de_norm = de_f.norm(dim=-1)
                # Ratio defined where ||e(S) - e(0)|| > 1e-12
                ratio = torch.where(de_norm > 1e-12, orth_norm / de_norm.clamp_min(1e-12), torch.zeros_like(orth_norm))
                self.sum_orth_norm += float(orth_norm.sum().item())
                self.max_orth_norm = max(self.max_orth_norm, float(orth_norm.max().item()))
                self.sum_orth_norm_ratio += float(ratio.sum().item())
                self.max_orth_norm_ratio = max(self.max_orth_norm_ratio, float(ratio.max().item()))

    def to_dict(self) -> Dict[str, Any]:
        n = self.evaluated_states
        return {
            "modeling_assumption": (
                "Scalar projection b_e(S) = <e(S)-e(0), Delta_e> / ||Delta_e||^2 projects the 768-dim "
                "intermediate reconstruction residual trajectory onto the endpoint residual direction Delta_e; "
                "orthogonal residual excursions r_orth(S) are measured below but not propagated."
            ),
            "delta_e_norm": float(self.delta_e_norm),
            "delta_e_norm_sq": float(self.delta_e_norm_sq),
            "error_top_contrib": float(self.error_top_contrib),
            "error_top_abs_share": self.error_top_abs_share,
            "error_propagated_contrib": self.error_propagated_contrib,
            "error_propagated_abs_share": self.error_propagated_abs_share,
            "error_small_denom_event": bool(self.error_small_denom_event),
            "error_zero_denom_event": bool(self.error_zero_denom_event),
            "evaluated_states": int(n),
            "proj_coeff_mean": float(self.sum_proj_coeff / n) if n > 0 else None,
            "proj_coeff_min": self.min_proj_coeff,
            "proj_coeff_max": self.max_proj_coeff,
            "proj_coeff_max_abs": float(self.max_abs_proj_coeff),
            "orthogonal_residual_norm_mean": float(self.sum_orth_norm / n) if n > 0 else 0.0,
            "orthogonal_residual_norm_max": float(self.max_orth_norm),
            "orthogonal_residual_ratio_mean": float(self.sum_orth_norm_ratio / n) if n > 0 else 0.0,
            "orthogonal_residual_ratio_max": float(self.max_orth_norm_ratio),
            "nonfinite_count": int(self.nonfinite_count),
        }


__all__ = [
    "ResidualProjectionDiagnostics",
    "SmallDenominatorDiagnostics",
    "TransientActivationDiagnostics",
]
