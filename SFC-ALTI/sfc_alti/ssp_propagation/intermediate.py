"""Intermediate-layer scalarized propagation targets for SSP Phase 2 (Section 8 & 9).

Implements three mathematically exact scalarized targets evaluated on L11 `[CLS]` hidden states `z(S) = F(h10(S))`:
  1. `SAEIntermediateTarget`:
       a(S) = Encoder_11(z(S))                 (real TopK re-encoding on every coalition!)
       e(S) = z(S) - Decoder_11(a(S))          (real reconstruction residual using ALL active features!)
       b_j(S) = (a_j(S) - a_j(0)) / Delta_a_j  (exact, no unconditional epsilon / clamping)
       b_e(S) = <e(S) - e(0), Delta_e> / ||Delta_e||^2
       g(S)   = sum_j R_j^11 * b_j(S) + R_e^11 * b_e(S)
     (Also supports `error_mode="coordinate_split"` for small-scale residual projection ablation.)
  2. `DenseIntermediateTarget`:
       b_j(S) = (z_j(S) - z_j(0)) / Delta_z_j
       g_dense(S) = sum_j R_j^11 * b_j(S)
  3. `IdentityIntermediateTarget`:
       g_identity(S) = q(z(S)) - q(z(0))
     (Exact identity intermediate layer verifying `Shapley(g_identity) == Shapley(v_B1)`.)

R3 additions:
  - Strict top-layer A <-> B2 intermediate endpoint & per-player alignment verification (R3-03),
    aligning strictly by unique player identity `(player_type, position, feature_id)` rather than array index.
  - CUDA Event stage timing on GPU (with bounded event flushing and explicit timing semantics) and
    `time.perf_counter()` on CPU (R3-08), plus minimal-vs-full diagnostics separation where core
    non-finite safety checks are never disabled.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..ssp_feasibility.representations import (
    FEATURE_ID_ERROR,
    PLAYER_TYPE_ERROR,
    PLAYER_TYPE_FEATURE,
)
from ..topk_sae import TopKSAE
from .diagnostics import (
    ResidualProjectionDiagnostics,
    SmallDenominatorDiagnostics,
    TransientActivationDiagnostics,
)

TIMING_SEMANTICS_NOTE: Dict[str, Any] = {
    "additive_intermediate_stages": [
        "intermediate_sae_encoding_time",
        "intermediate_sae_decoding_time",
        "residual_computation_time",
        "scalarization_time",
        "diagnostics_time",
    ],
    "overlapping_note": (
        "Intermediate stage timings occur inside `local_forward_time` of the outer Shapley loop; "
        "do NOT add intermediate stage timings on top of `local_forward_time` or `total_wall_clock_time`. "
        "`sync_wait_time` is host synchronization wait during periodic CUDA event flushes."
    ),
}


class _IntermediateStageTimer:
    """CUDA Event stage timer on GPU (batched flush, bounded memory) and perf_counter on CPU."""

    def __init__(self, device: torch.device, stage_names: Sequence[str], *, flush_interval: int = 64) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda" and torch.cuda.is_available()
        self.stage_names = tuple(stage_names)
        self.flush_interval = max(1, int(flush_interval))
        self.timings: Dict[str, float] = {k: 0.0 for k in self.stage_names}
        self.timings["sync_wait_time"] = 0.0
        self._pending: List[Tuple[Tuple[str, Any, Any], ...]] = []

    @property
    def backend(self) -> str:
        return "cuda_events" if self.is_cuda else "cpu_perf_counter"

    def record_point(self) -> Any:
        if self.is_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def add_batch_spans(self, spans: Sequence[Tuple[str, Any, Any]]) -> None:
        if not spans:
            return
        if not self.is_cuda:
            for name, t0, t1 in spans:
                self.timings[name] += float(t1 - t0)
            return
        self._pending.append(tuple(spans))
        if len(self._pending) >= self.flush_interval:
            self.flush()

    def flush(self) -> None:
        if not self.is_cuda or not self._pending:
            return
        t_s0 = time.perf_counter()
        torch.cuda.synchronize(self.device)
        self.timings["sync_wait_time"] += time.perf_counter() - t_s0
        for batch_spans in self._pending:
            for name, ev0, ev1 in batch_spans:
                self.timings[name] += float(ev0.elapsed_time(ev1)) / 1000.0
        self._pending.clear()

    def snapshot(self) -> Dict[str, float]:
        self.flush()
        return dict(self.timings)


def _is_finite_float(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


class SAEIntermediateTarget:
    """Scalarized L11 SAE propagation target `g(S)` with real re-encoding, strict A-B2 alignment, and online diagnostics."""

    def __init__(
        self,
        sae_11: TopKSAE,
        z_orig: torch.Tensor,
        z_ref: torch.Tensor,
        top_layer_records: Sequence[Dict[str, Any]],
        *,
        near_zero_threshold: float = 1e-5,
        dummy_player_tol: float = 1e-6,
        collect_full_diagnostics: bool = True,
        error_mode: str = "vector_projection",  # or "coordinate_split" for ablation
        alignment_tol: float = 1e-4,
        require_full_metadata: bool = False,
        expected_delta_e: Optional[Sequence[float] | np.ndarray | torch.Tensor] = None,
    ) -> None:
        if z_orig.ndim != 1 or z_ref.ndim != 1 or z_orig.shape != z_ref.shape:
            raise ValueError(f"Expected 1D z_orig/z_ref [d], got {tuple(z_orig.shape)} vs {tuple(z_ref.shape)}")
        if error_mode not in ("vector_projection", "coordinate_split"):
            raise ValueError(f"Unknown error_mode: {error_mode!r}")

        self.sae_11 = sae_11
        self.device = z_orig.device
        self.dtype = z_orig.dtype
        self.hidden_dim = int(z_orig.shape[0])
        self.dict_size = int(sae_11.dict_size)
        self.input_scale = float(sae_11.input_scale.detach().cpu().item())
        self.collect_full_diagnostics = bool(collect_full_diagnostics)
        self.diagnostics_mode = "full_diagnostics" if self.collect_full_diagnostics else "minimal_diagnostics"
        self.error_mode = str(error_mode)
        self.alignment_tol = float(alignment_tol)

        with torch.inference_mode():
            z_pair = torch.stack([z_ref, z_orig], dim=0).to(device=self.device, dtype=self.dtype)
            a_pair = sae_11.encode(z_pair)
            z_hat_pair = sae_11.decode(a_pair)
            e_pair = z_pair - z_hat_pair

            self.a_ref = a_pair[0].detach()   # [dict_size]
            self.a_orig = a_pair[1].detach()  # [dict_size]
            self.e_ref = e_pair[0].detach()   # [d]
            self.e_orig = e_pair[1].detach()  # [d]

            self.delta_a_full = self.a_orig.to(torch.float64) - self.a_ref.to(torch.float64)
            self.delta_e64 = self.e_orig.to(torch.float64) - self.e_ref.to(torch.float64)
            self.delta_e_norm_sq = float(torch.dot(self.delta_e64, self.delta_e64).item())
            self.delta_e_norm = math.sqrt(self.delta_e_norm_sq) if self.delta_e_norm_sq >= 0.0 else float("nan")

            # Endpoint support & endpoint-equal active mask for transient diagnostics
            supp_orig = self.a_orig != 0.0
            supp_ref = self.a_ref != 0.0
            self.endpoint_support_mask = supp_orig | supp_ref
            self.endpoint_equal_mask = self.endpoint_support_mask & (self.delta_a_full == 0.0)

        a_orig_cpu = self.a_orig.detach().cpu().to(torch.float64).numpy()
        a_ref_cpu = self.a_ref.detach().cpu().to(torch.float64).numpy()
        delta_a_cpu = self.delta_a_full.detach().cpu().numpy()
        e_orig_norm = float(self.e_orig.detach().to(torch.float64).norm().item())
        e_ref_norm = float(self.e_ref.detach().to(torch.float64).norm().item())
        w_dec_col_norms = (
            self.sae_11.decoder.weight.detach().to(torch.float64).norm(dim=0).cpu().numpy() / float(self.input_scale)
        )

        # --- Strict top-layer A <-> B2 intermediate player alignment (R3-03) ---
        alignment_errors: List[str] = []
        duplicate_players: List[str] = []
        value_mismatches: List[str] = []
        missing_active_players: List[str] = []
        extra_zero_delta_players: List[str] = []
        reordered = False

        if not (
            bool(np.all(np.isfinite(a_orig_cpu)))
            and bool(np.all(np.isfinite(a_ref_cpu)))
            and bool(np.all(np.isfinite(delta_a_cpu)))
            and bool(torch.isfinite(self.delta_e64).all().item())
            and math.isfinite(self.delta_e_norm_sq)
        ):
            alignment_errors.append("nonfinite_recomputed_sae_endpoints")

        if expected_delta_e is not None:
            exp_de = np.asarray(
                expected_delta_e.detach().cpu().numpy()
                if isinstance(expected_delta_e, torch.Tensor)
                else expected_delta_e,
                dtype=np.float64,
            ).reshape(-1)
            recomp_de = self.delta_e64.detach().cpu().numpy().reshape(-1)
            if exp_de.shape != recomp_de.shape or not bool(np.all(np.isfinite(exp_de))):
                alignment_errors.append("expected_delta_e_shape_or_nonfinite_mismatch")
            else:
                de_vec_err = float(np.max(np.abs(exp_de - recomp_de))) if exp_de.size > 0 else 0.0
                if de_vec_err > self.alignment_tol:
                    value_mismatches.append(f"delta_e_vector_mismatch(max_abs={de_vec_err:.3e})")

        seen_keys: set[Tuple[str, int, int]] = set()
        parsed_entries: List[Tuple[Tuple[int, int, int], Dict[str, Any]]] = []
        input_sort_keys: List[Tuple[int, int, int]] = []

        for idx_rec, rec in enumerate(top_layer_records):
            ptype = str(rec.get("player_type", ""))
            if ptype not in (PLAYER_TYPE_FEATURE, PLAYER_TYPE_ERROR):
                alignment_errors.append(f"unexpected_player_type[{idx_rec}]:{ptype!r}")
                continue
            if "feature_id" not in rec or "shapley_value" not in rec:
                alignment_errors.append(f"missing_required_fields[{idx_rec}]")
                continue
            fid = int(rec["feature_id"])
            pos = int(rec.get("position", 0))
            if pos != 0:
                alignment_errors.append(f"invalid_intermediate_cls_position[{idx_rec}]:pos={pos}")
                continue

            if not _is_finite_float(rec["shapley_value"]):
                alignment_errors.append(f"nonfinite_shapley_value[{idx_rec}]:({ptype},{fid})")
                continue

            if ptype == PLAYER_TYPE_FEATURE and not (0 <= fid < self.dict_size):
                alignment_errors.append(f"feature_id_out_of_range[{idx_rec}]:fid={fid},dict_size={self.dict_size}")
                continue
            if ptype == PLAYER_TYPE_ERROR:
                if self.error_mode == "vector_projection" and fid != FEATURE_ID_ERROR:
                    alignment_errors.append(f"invalid_error_feature_id[{idx_rec}]:fid={fid}")
                    continue
                if self.error_mode == "coordinate_split" and fid != FEATURE_ID_ERROR and not (0 <= fid < self.hidden_dim):
                    alignment_errors.append(f"error_coord_out_of_range[{idx_rec}]:fid={fid}")
                    continue

            ident = (ptype, pos, fid)
            if ident in seen_keys:
                duplicate_players.append(f"{ptype}:pos{pos}:fid{fid}")
                continue
            seen_keys.add(ident)

            if require_full_metadata:
                for req_k in ("position", "original_activation", "reference_activation", "endpoint_delta", "decoded_increment_norm"):
                    if req_k not in rec or not _is_finite_float(rec[req_k]):
                        alignment_errors.append(f"missing_or_nonfinite_metadata[{idx_rec}]:{req_k}")

            # Verify per-player endpoint metadata against recomputed SAE values when present
            if ptype == PLAYER_TYPE_FEATURE:
                if "original_activation" in rec:
                    if not _is_finite_float(rec["original_activation"]):
                        value_mismatches.append(f"nonfinite_orig_act:feat:{fid}")
                    elif abs(float(rec["original_activation"]) - float(a_orig_cpu[fid])) > self.alignment_tol:
                        value_mismatches.append(
                            f"orig_act_mismatch:feat:{fid}(rec={float(rec['original_activation']):.5g},recomp={float(a_orig_cpu[fid]):.5g})"
                        )
                if "reference_activation" in rec:
                    if not _is_finite_float(rec["reference_activation"]):
                        value_mismatches.append(f"nonfinite_ref_act:feat:{fid}")
                    elif abs(float(rec["reference_activation"]) - float(a_ref_cpu[fid])) > self.alignment_tol:
                        value_mismatches.append(
                            f"ref_act_mismatch:feat:{fid}(rec={float(rec['reference_activation']):.5g},recomp={float(a_ref_cpu[fid]):.5g})"
                        )
                if "endpoint_delta" in rec:
                    if not _is_finite_float(rec["endpoint_delta"]):
                        value_mismatches.append(f"nonfinite_endpoint_delta:feat:{fid}")
                    elif abs(float(rec["endpoint_delta"]) - float(delta_a_cpu[fid])) > self.alignment_tol:
                        value_mismatches.append(
                            f"endpoint_delta_mismatch:feat:{fid}(rec={float(rec['endpoint_delta']):.5g},recomp={float(delta_a_cpu[fid]):.5g})"
                        )
                if "decoded_increment_norm" in rec:
                    exp_inc_norm = abs(float(delta_a_cpu[fid])) * float(w_dec_col_norms[fid])
                    if not _is_finite_float(rec["decoded_increment_norm"]):
                        value_mismatches.append(f"nonfinite_decoded_increment_norm:feat:{fid}")
                    elif abs(float(rec["decoded_increment_norm"]) - exp_inc_norm) > max(self.alignment_tol, 1e-4 * (1.0 + exp_inc_norm)):
                        value_mismatches.append(
                            f"decoded_increment_norm_mismatch:feat:{fid}(rec={float(rec['decoded_increment_norm']):.5g},recomp={exp_inc_norm:.5g})"
                        )
            elif ptype == PLAYER_TYPE_ERROR and fid == FEATURE_ID_ERROR:
                if "original_activation" in rec:
                    if not _is_finite_float(rec["original_activation"]):
                        value_mismatches.append("nonfinite_orig_act:err")
                    elif abs(float(rec["original_activation"]) - e_orig_norm) > self.alignment_tol:
                        value_mismatches.append(
                            f"orig_act_mismatch:err(rec={float(rec['original_activation']):.5g},recomp={e_orig_norm:.5g})"
                        )
                if "reference_activation" in rec:
                    if not _is_finite_float(rec["reference_activation"]):
                        value_mismatches.append("nonfinite_ref_act:err")
                    elif abs(float(rec["reference_activation"]) - e_ref_norm) > self.alignment_tol:
                        value_mismatches.append(
                            f"ref_act_mismatch:err(rec={float(rec['reference_activation']):.5g},recomp={e_ref_norm:.5g})"
                        )
                if "endpoint_delta" in rec:
                    if not _is_finite_float(rec["endpoint_delta"]):
                        value_mismatches.append("nonfinite_endpoint_delta:err")
                    elif abs(float(rec["endpoint_delta"]) - self.delta_e_norm) > self.alignment_tol:
                        value_mismatches.append(
                            f"endpoint_delta_mismatch:err(rec={float(rec['endpoint_delta']):.5g},recomp={self.delta_e_norm:.5g})"
                        )
                if "decoded_increment_norm" in rec:
                    if not _is_finite_float(rec["decoded_increment_norm"]):
                        value_mismatches.append("nonfinite_decoded_increment_norm:err")
                    elif abs(float(rec["decoded_increment_norm"]) - self.delta_e_norm) > self.alignment_tol:
                        value_mismatches.append(
                            f"decoded_increment_norm_mismatch:err(rec={float(rec['decoded_increment_norm']):.5g},recomp={self.delta_e_norm:.5g})"
                        )

            sort_key = (0 if ptype == PLAYER_TYPE_FEATURE else 1, pos, fid)
            input_sort_keys.append(sort_key)
            parsed_entries.append((sort_key, rec))

        if input_sort_keys != sorted(input_sort_keys):
            reordered = True
        parsed_entries.sort(key=lambda item: item[0])

        # Build aligned propagation arrays strictly by canonical identity
        feat_ids: List[int] = []
        feat_R: List[float] = []
        feat_da: List[float] = []
        error_R_val = 0.0
        has_error_record = False
        error_coord_R: Dict[int, float] = {}

        unassigned_signed = 0.0
        unassigned_abs = 0.0
        zero_delta_nonzero_top = 0

        for _, rec in parsed_entries:
            ptype = str(rec["player_type"])
            fid = int(rec["feature_id"])
            r_val = float(rec["shapley_value"])

            if ptype == PLAYER_TYPE_FEATURE:
                da_val = float(delta_a_cpu[fid])
                if da_val == 0.0:
                    extra_zero_delta_players.append(f"feature:pos0:fid{fid}")
                    if abs(r_val) > 0.0:
                        zero_delta_nonzero_top += 1
                        unassigned_signed += r_val
                        unassigned_abs += abs(r_val)
                    continue
                feat_ids.append(fid)
                feat_R.append(r_val)
                feat_da.append(da_val)
            elif ptype == PLAYER_TYPE_ERROR:
                if fid == FEATURE_ID_ERROR:
                    error_R_val += r_val
                    has_error_record = True
                else:
                    error_coord_R[fid] = error_coord_R.get(fid, 0.0) + r_val

        # Check support completeness: every recomputed nonzero delta_a feature (and nonzero delta_e) MUST exist in top_layer_records
        recomp_nz_fids = set(np.flatnonzero(delta_a_cpu != 0.0).tolist())
        provided_feat_fids = {fid for (pt, _, fid) in seen_keys if pt == PLAYER_TYPE_FEATURE}
        for miss_fid in sorted(recomp_nz_fids - provided_feat_fids):
            missing_active_players.append(f"feature:pos0:fid{miss_fid}(delta_a={float(delta_a_cpu[miss_fid]):.3e})")
        if self.error_mode == "vector_projection" and self.delta_e_norm_sq > 0.0 and not has_error_record:
            missing_active_players.append(f"reconstruction_error:pos0:fid{FEATURE_ID_ERROR}(delta_e_norm={self.delta_e_norm:.3e})")

        # Handle error player denominator
        self.error_R = float(error_R_val)
        self.has_error_propagated = False
        self.error_coord_ids_dev: Optional[torch.Tensor] = None
        self.error_coord_R_dev: Optional[torch.Tensor] = None
        self.error_coord_de_dev: Optional[torch.Tensor] = None

        if self.error_mode == "vector_projection":
            if has_error_record:
                if self.delta_e_norm_sq == 0.0:
                    extra_zero_delta_players.append(f"reconstruction_error:pos0:fid{FEATURE_ID_ERROR}")
                    if abs(self.error_R) > 0.0:
                        zero_delta_nonzero_top += 1
                        unassigned_signed += self.error_R
                        unassigned_abs += abs(self.error_R)
                else:
                    self.has_error_propagated = True
        else:
            de_cpu = self.delta_e64.detach().cpu().numpy()
            c_ids, c_R, c_de = [], [], []
            for d_idx, r_val in sorted(error_coord_R.items()):
                dv = float(de_cpu[d_idx])
                if dv == 0.0:
                    extra_zero_delta_players.append(f"reconstruction_error_coord:pos0:fid{d_idx}")
                    if abs(r_val) > 0.0:
                        zero_delta_nonzero_top += 1
                        unassigned_signed += r_val
                        unassigned_abs += abs(r_val)
                    continue
                c_ids.append(d_idx)
                c_R.append(r_val)
                c_de.append(dv)
            if c_ids:
                self.error_coord_ids_dev = torch.tensor(c_ids, device=self.device, dtype=torch.long)
                self.error_coord_R_dev = torch.tensor(c_R, device=self.device, dtype=torch.float64)
                self.error_coord_de_dev = torch.tensor(c_de, device=self.device, dtype=torch.float64)

        support_set_changed = bool(missing_active_players or extra_zero_delta_players)
        if duplicate_players:
            alignment_errors.append(f"duplicate_top_players({len(duplicate_players)}):{duplicate_players[:5]}")
        if value_mismatches:
            alignment_errors.append(f"endpoint_value_mismatches({len(value_mismatches)}):{value_mismatches[:5]}")
        if missing_active_players:
            alignment_errors.append(f"missing_active_top_players({len(missing_active_players)}):{missing_active_players[:5]}")
        if extra_zero_delta_players:
            alignment_errors.append(f"zero_delta_support_change({len(extra_zero_delta_players)}):{extra_zero_delta_players[:5]}")

        self.alignment_report: Dict[str, Any] = {
            "representation": "SAE",
            "alignment_ok": len(alignment_errors) == 0,
            "alignment_errors": alignment_errors,
            "reordered": bool(reordered),
            "support_set_changed": bool(support_set_changed),
            "provided_record_count": len(top_layer_records),
            "aligned_feature_count": len(feat_ids),
            "aligned_error_propagated": bool(self.has_error_propagated),
            "recomputed_nonzero_feature_count": len(recomp_nz_fids),
            "duplicate_players": duplicate_players[:20],
            "missing_active_players": missing_active_players[:20],
            "extra_zero_delta_players": extra_zero_delta_players[:20],
            "value_mismatches": value_mismatches[:20],
            "alignment_tol": self.alignment_tol,
        }

        self.feat_ids_dev = torch.tensor(feat_ids, device=self.device, dtype=torch.long)
        self.feat_R_dev = torch.tensor(feat_R, device=self.device, dtype=torch.float64)
        self.feat_da_dev = torch.tensor(feat_da, device=self.device, dtype=torch.float64)
        self.a_ref_sel64 = (
            self.a_ref.index_select(0, self.feat_ids_dev).to(torch.float64)
            if len(feat_ids) > 0
            else torch.zeros(0, device=self.device, dtype=torch.float64)
        )
        self.e_ref64 = self.e_ref.to(torch.float64)

        self.expected_propagated_sum = float(
            sum(feat_R)
            + (self.error_R if self.has_error_propagated else 0.0)
            + (float(self.error_coord_R_dev.sum().item()) if self.error_coord_R_dev is not None else 0.0)
        )
        self.total_top_sum = float(self.expected_propagated_sum + unassigned_signed)

        # Initialize diagnostics
        all_deltas = list(feat_da)
        all_contribs = list(feat_R)
        if self.has_error_propagated:
            all_deltas.append(self.delta_e_norm)
            all_contribs.append(self.error_R)

        self.denom_diag = SmallDenominatorDiagnostics(
            near_zero_threshold=near_zero_threshold,
            dummy_player_tol=dummy_player_tol,
        )
        self.denom_diag.init_from_endpoints(
            deltas=np.asarray(all_deltas, dtype=np.float64),
            top_contribs=np.asarray(all_contribs, dtype=np.float64),
            unassigned_signed=unassigned_signed,
            unassigned_abs=unassigned_abs,
            zero_delta_nonzero_top_count=zero_delta_nonzero_top,
        )

        self.transient_diag = TransientActivationDiagnostics(
            endpoint_support_size=int(self.endpoint_support_mask.sum().item()),
            endpoint_equal_active_size=int(self.endpoint_equal_mask.sum().item()),
        )

        total_top_abs = float(sum(abs(x) for x in feat_R) + abs(self.error_R) + unassigned_abs)
        self.residual_diag = ResidualProjectionDiagnostics(
            delta_e_norm=self.delta_e_norm,
            delta_e_norm_sq=self.delta_e_norm_sq,
            error_top_contrib=self.error_R,
            error_top_abs_share=(abs(self.error_R) / total_top_abs) if total_top_abs > 0.0 else 0.0,
            error_small_denom_event=bool(has_error_record and 0.0 < self.delta_e_norm < near_zero_threshold),
            error_zero_denom_event=bool(has_error_record and self.delta_e_norm_sq == 0.0),
        )

        self._stage_timer = _IntermediateStageTimer(
            self.device,
            stage_names=(
                "intermediate_sae_encoding_time",
                "intermediate_sae_decoding_time",
                "residual_computation_time",
                "scalarization_time",
                "diagnostics_time",
            ),
        )
        self.timings: Dict[str, float] = self._stage_timer.timings

    def flush_timings(self) -> Dict[str, float]:
        self.timings = self._stage_timer.snapshot()
        return self.timings

    def evaluate_from_z(self, z_batch: torch.Tensor) -> torch.Tensor:
        """Evaluate scalarized target `g(S)` (`[B]` FP64) from L11 `[CLS]` hidden states `z_batch [B, d]`."""
        bsz = int(z_batch.shape[0])
        if bsz == 0:
            return torch.zeros(0, device=self.device, dtype=torch.float64)

        with torch.inference_mode():
            p0 = self._stage_timer.record_point()
            # 1. Real L11 SAE encode (NO fixed support!)
            a_batch = self.sae_11.encode(z_batch)
            p1 = self._stage_timer.record_point()

            # 2. Real L11 SAE decode using ALL active features
            z_hat_batch = self.sae_11.decode(a_batch)
            p2 = self._stage_timer.record_point()

            # 3. Real L11 reconstruction error e(S) = z(S) - Decoder_11(Encoder_11(z(S)))
            e_batch64 = z_batch.to(torch.float64) - z_hat_batch.to(torch.float64)
            de_s64 = e_batch64 - self.e_ref64.unsqueeze(0)
            p3 = self._stage_timer.record_point()

            # 4. Scalarized propagation g(S) in FP64 (exact mathematical definition, no epsilon / clamp)
            b_terms_list: List[torch.Tensor] = []
            w_terms_list: List[torch.Tensor] = []

            if self.feat_ids_dev.numel() > 0:
                a_sel64 = a_batch.index_select(1, self.feat_ids_dev).to(torch.float64)
                b_feat = (a_sel64 - self.a_ref_sel64.unsqueeze(0)) / self.feat_da_dev.unsqueeze(0)
                w_feat = b_feat * self.feat_R_dev.unsqueeze(0)
                g_vals = w_feat.sum(dim=-1)
                b_terms_list.append(b_feat)
                w_terms_list.append(w_feat)
            else:
                g_vals = torch.zeros(bsz, device=self.device, dtype=torch.float64)

            b_e_vec: Optional[torch.Tensor] = None
            if self.error_mode == "vector_projection" and self.has_error_propagated:
                b_e_vec = torch.matmul(de_s64, self.delta_e64) / self.delta_e_norm_sq  # [B]
                w_e = b_e_vec * self.error_R
                g_vals = g_vals + w_e
                b_terms_list.append(b_e_vec.unsqueeze(-1))
                w_terms_list.append(w_e.unsqueeze(-1))
            elif self.error_mode == "coordinate_split" and self.error_coord_ids_dev is not None:
                assert self.error_coord_R_dev is not None and self.error_coord_de_dev is not None
                de_sel = de_s64.index_select(1, self.error_coord_ids_dev)
                b_ec = de_sel / self.error_coord_de_dev.unsqueeze(0)
                w_ec = b_ec * self.error_coord_R_dev.unsqueeze(0)
                g_vals = g_vals + w_ec.sum(dim=-1)
                b_terms_list.append(b_ec)
                w_terms_list.append(w_ec)

            p4 = self._stage_timer.record_point()

            # 5. Online diagnostics (core non-finite safety check ALWAYS runs even in minimal_diagnostics mode)
            if self.collect_full_diagnostics:
                b_all = (
                    torch.cat(b_terms_list, dim=-1)
                    if b_terms_list
                    else torch.zeros((bsz, 0), device=self.device, dtype=torch.float64)
                )
                w_all = (
                    torch.cat(w_terms_list, dim=-1)
                    if w_terms_list
                    else torch.zeros((bsz, 0), device=self.device, dtype=torch.float64)
                )
                self.denom_diag.update_batch(b_all, w_all, g_vals)
                self.transient_diag.update_batch(
                    a_batch=a_batch,
                    endpoint_support_mask=self.endpoint_support_mask,
                    endpoint_equal_mask=self.endpoint_equal_mask,
                    a_ref_1d=self.a_ref,
                    z_batch=z_batch,
                    decoder_weight=self.sae_11.decoder.weight.detach(),
                    input_scale=self.input_scale,
                )
                if b_e_vec is not None:
                    self.residual_diag.update_batch(de_s64, self.delta_e64, b_e_vec)
            else:
                # Minimal safety check: track nonfinite outputs without expensive transient/residual norms
                nf_g = int((~torch.isfinite(g_vals)).sum().item())
                if nf_g > 0:
                    self.denom_diag.nonfinite_count += nf_g
                if b_e_vec is not None:
                    nf_be = int((~torch.isfinite(b_e_vec)).sum().item())
                    if nf_be > 0:
                        self.residual_diag.nonfinite_count += nf_be

            p5 = self._stage_timer.record_point()
            self._stage_timer.add_batch_spans(
                (
                    ("intermediate_sae_encoding_time", p0, p1),
                    ("intermediate_sae_decoding_time", p1, p2),
                    ("residual_computation_time", p2, p3),
                    ("scalarization_time", p3, p4),
                    ("diagnostics_time", p4, p5),
                )
            )

        return g_vals

    def evaluate_vector_components_from_z(self, z_batch: torch.Tensor) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Return individual intermediate node trajectories `[B, K]` for explicit edge-matrix equivalence verification."""
        with torch.inference_mode():
            a_batch = self.sae_11.encode(z_batch)
            z_hat_batch = self.sae_11.decode(a_batch)
            e_batch64 = z_batch.to(torch.float64) - z_hat_batch.to(torch.float64)
            de_s64 = e_batch64 - self.e_ref64.unsqueeze(0)

            cols: List[torch.Tensor] = []
            meta: List[Dict[str, Any]] = []
            if self.feat_ids_dev.numel() > 0:
                a_sel64 = a_batch.index_select(1, self.feat_ids_dev).to(torch.float64)
                cols.append(a_sel64)
                fids = self.feat_ids_dev.detach().cpu().tolist()
                rs = self.feat_R_dev.detach().cpu().tolist()
                das = self.feat_da_dev.detach().cpu().tolist()
                for fid, r_v, da_v in zip(fids, rs, das):
                    meta.append(
                        {
                            "player_type": PLAYER_TYPE_FEATURE,
                            "feature_id": int(fid),
                            "top_contrib": float(r_v),
                            "delta": float(da_v),
                            "multiplier": float(r_v / da_v),
                        }
                    )
            if self.error_mode == "vector_projection" and self.has_error_propagated:
                b_e_vec = torch.matmul(de_s64, self.delta_e64) / self.delta_e_norm_sq
                cols.append(b_e_vec.unsqueeze(-1))
                meta.append(
                    {
                        "player_type": PLAYER_TYPE_ERROR,
                        "feature_id": FEATURE_ID_ERROR,
                        "top_contrib": float(self.error_R),
                        "delta": 1.0,
                        "multiplier": float(self.error_R),
                    }
                )
            if not cols:
                return torch.zeros((int(z_batch.shape[0]), 0), device=self.device, dtype=torch.float64), []
            return torch.cat(cols, dim=-1), meta

    def get_diagnostics(self) -> Dict[str, Any]:
        timings = self.flush_timings()
        return {
            "intermediate_representation": "SAE",
            "error_mode": self.error_mode,
            "diagnostics_mode": self.diagnostics_mode,
            "timing_backend": self._stage_timer.backend,
            "timing_semantics": TIMING_SEMANTICS_NOTE,
            "expected_propagated_sum": float(self.expected_propagated_sum),
            "total_top_sum": float(self.total_top_sum),
            "top_layer_alignment": dict(self.alignment_report),
            "small_denominator": self.denom_diag.to_dict(),
            "transient_activations": self.transient_diag.to_dict(),
            "residual_projection": self.residual_diag.to_dict(),
            "timings": timings,
        }


class DenseIntermediateTarget:
    """Scalarized L11 Dense propagation target `g_dense(S) = sum_j R_j^11 * (z_j(S) - z_j(0)) / Delta_z_j`."""

    def __init__(
        self,
        z_orig: torch.Tensor,
        z_ref: torch.Tensor,
        top_layer_records: Sequence[Dict[str, Any]],
        *,
        near_zero_threshold: float = 1e-5,
        dummy_player_tol: float = 1e-6,
        collect_full_diagnostics: bool = True,
        alignment_tol: float = 1e-4,
        require_full_metadata: bool = False,
    ) -> None:
        if z_orig.ndim != 1 or z_ref.ndim != 1 or z_orig.shape != z_ref.shape:
            raise ValueError(f"Expected 1D z_orig/z_ref [d], got {tuple(z_orig.shape)} vs {tuple(z_ref.shape)}")

        self.device = z_orig.device
        self.dtype = z_orig.dtype
        self.hidden_dim = int(z_orig.shape[0])
        self.collect_full_diagnostics = bool(collect_full_diagnostics)
        self.diagnostics_mode = "full_diagnostics" if self.collect_full_diagnostics else "minimal_diagnostics"
        self.alignment_tol = float(alignment_tol)

        self.z_ref64 = z_ref.detach().to(torch.float64)
        self.z_orig64 = z_orig.detach().to(torch.float64)
        self.delta_z_full = self.z_orig64 - self.z_ref64
        z_orig_cpu = self.z_orig64.detach().cpu().numpy()
        z_ref_cpu = self.z_ref64.detach().cpu().numpy()
        delta_z_cpu = self.delta_z_full.detach().cpu().numpy()

        alignment_errors: List[str] = []
        duplicate_players: List[str] = []
        value_mismatches: List[str] = []
        missing_active_players: List[str] = []
        extra_zero_delta_players: List[str] = []
        reordered = False

        if not (
            bool(np.all(np.isfinite(z_orig_cpu)))
            and bool(np.all(np.isfinite(z_ref_cpu)))
            and bool(np.all(np.isfinite(delta_z_cpu)))
        ):
            alignment_errors.append("nonfinite_recomputed_dense_endpoints")

        seen_keys: set[Tuple[str, int, int]] = set()
        parsed_entries: List[Tuple[Tuple[int, int], Dict[str, Any]]] = []
        input_sort_keys: List[Tuple[int, int]] = []

        for idx_rec, rec in enumerate(top_layer_records):
            ptype = str(rec.get("player_type", ""))
            if ptype != PLAYER_TYPE_FEATURE:
                alignment_errors.append(f"unexpected_dense_player_type[{idx_rec}]:{ptype!r}")
                continue
            if "feature_id" not in rec or "shapley_value" not in rec:
                alignment_errors.append(f"missing_required_fields[{idx_rec}]")
                continue
            did = int(rec["feature_id"])
            pos = int(rec.get("position", 0))
            if pos != 0:
                alignment_errors.append(f"invalid_intermediate_cls_position[{idx_rec}]:pos={pos}")
                continue
            if not (0 <= did < self.hidden_dim):
                alignment_errors.append(f"dense_dim_out_of_range[{idx_rec}]:did={did},hidden_dim={self.hidden_dim}")
                continue
            if not _is_finite_float(rec["shapley_value"]):
                alignment_errors.append(f"nonfinite_shapley_value[{idx_rec}]:dim={did}")
                continue

            ident = (ptype, pos, did)
            if ident in seen_keys:
                duplicate_players.append(f"{ptype}:pos{pos}:dim{did}")
                continue
            seen_keys.add(ident)

            if require_full_metadata:
                for req_k in ("position", "original_activation", "reference_activation", "endpoint_delta", "decoded_increment_norm"):
                    if req_k not in rec or not _is_finite_float(rec[req_k]):
                        alignment_errors.append(f"missing_or_nonfinite_metadata[{idx_rec}]:{req_k}")

            if "original_activation" in rec:
                if not _is_finite_float(rec["original_activation"]):
                    value_mismatches.append(f"nonfinite_orig_act:dim:{did}")
                elif abs(float(rec["original_activation"]) - float(z_orig_cpu[did])) > self.alignment_tol:
                    value_mismatches.append(f"orig_act_mismatch:dim:{did}")
            if "reference_activation" in rec:
                if not _is_finite_float(rec["reference_activation"]):
                    value_mismatches.append(f"nonfinite_ref_act:dim:{did}")
                elif abs(float(rec["reference_activation"]) - float(z_ref_cpu[did])) > self.alignment_tol:
                    value_mismatches.append(f"ref_act_mismatch:dim:{did}")
            if "endpoint_delta" in rec:
                if not _is_finite_float(rec["endpoint_delta"]):
                    value_mismatches.append(f"nonfinite_endpoint_delta:dim:{did}")
                elif abs(float(rec["endpoint_delta"]) - float(delta_z_cpu[did])) > self.alignment_tol:
                    value_mismatches.append(f"endpoint_delta_mismatch:dim:{did}")
            if "decoded_increment_norm" in rec:
                if not _is_finite_float(rec["decoded_increment_norm"]):
                    value_mismatches.append(f"nonfinite_decoded_increment_norm:dim:{did}")
                elif abs(float(rec["decoded_increment_norm"]) - abs(float(delta_z_cpu[did]))) > self.alignment_tol:
                    value_mismatches.append(f"decoded_increment_norm_mismatch:dim:{did}")

            sort_key = (pos, did)
            input_sort_keys.append(sort_key)
            parsed_entries.append((sort_key, rec))

        if input_sort_keys != sorted(input_sort_keys):
            reordered = True
        parsed_entries.sort(key=lambda item: item[0])

        dim_ids: List[int] = []
        dim_R: List[float] = []
        dim_dz: List[float] = []
        unassigned_signed = 0.0
        unassigned_abs = 0.0
        zero_delta_nonzero_top = 0

        for _, rec in parsed_entries:
            did = int(rec["feature_id"])
            r_val = float(rec["shapley_value"])
            dz_val = float(delta_z_cpu[did])
            if dz_val == 0.0:
                extra_zero_delta_players.append(f"feature:pos0:dim{did}")
                if abs(r_val) > 0.0:
                    zero_delta_nonzero_top += 1
                    unassigned_signed += r_val
                    unassigned_abs += abs(r_val)
                continue
            dim_ids.append(did)
            dim_R.append(r_val)
            dim_dz.append(dz_val)

        recomp_nz_dims = set(np.flatnonzero(delta_z_cpu != 0.0).tolist())
        provided_dims = {did for (_, _, did) in seen_keys}
        for miss_d in sorted(recomp_nz_dims - provided_dims):
            missing_active_players.append(f"feature:pos0:dim{miss_d}(delta_z={float(delta_z_cpu[miss_d]):.3e})")

        support_set_changed = bool(missing_active_players or extra_zero_delta_players)
        if duplicate_players:
            alignment_errors.append(f"duplicate_top_players({len(duplicate_players)}):{duplicate_players[:5]}")
        if value_mismatches:
            alignment_errors.append(f"endpoint_value_mismatches({len(value_mismatches)}):{value_mismatches[:5]}")
        if missing_active_players:
            alignment_errors.append(f"missing_active_top_players({len(missing_active_players)}):{missing_active_players[:5]}")
        if extra_zero_delta_players:
            alignment_errors.append(f"zero_delta_support_change({len(extra_zero_delta_players)}):{extra_zero_delta_players[:5]}")

        self.alignment_report: Dict[str, Any] = {
            "representation": "Dense",
            "alignment_ok": len(alignment_errors) == 0,
            "alignment_errors": alignment_errors,
            "reordered": bool(reordered),
            "support_set_changed": bool(support_set_changed),
            "provided_record_count": len(top_layer_records),
            "aligned_feature_count": len(dim_ids),
            "recomputed_nonzero_feature_count": len(recomp_nz_dims),
            "duplicate_players": duplicate_players[:20],
            "missing_active_players": missing_active_players[:20],
            "extra_zero_delta_players": extra_zero_delta_players[:20],
            "value_mismatches": value_mismatches[:20],
            "alignment_tol": self.alignment_tol,
        }

        self.dim_ids_dev = torch.tensor(dim_ids, device=self.device, dtype=torch.long)
        self.dim_R_dev = torch.tensor(dim_R, device=self.device, dtype=torch.float64)
        self.dim_dz_dev = torch.tensor(dim_dz, device=self.device, dtype=torch.float64)
        self.z_ref_sel64 = (
            self.z_ref64.index_select(0, self.dim_ids_dev)
            if len(dim_ids) > 0
            else torch.zeros(0, device=self.device, dtype=torch.float64)
        )

        self.expected_propagated_sum = float(sum(dim_R))
        self.total_top_sum = float(self.expected_propagated_sum + unassigned_signed)

        self.denom_diag = SmallDenominatorDiagnostics(
            near_zero_threshold=near_zero_threshold,
            dummy_player_tol=dummy_player_tol,
        )
        self.denom_diag.init_from_endpoints(
            deltas=np.asarray(dim_dz, dtype=np.float64),
            top_contribs=np.asarray(dim_R, dtype=np.float64),
            unassigned_signed=unassigned_signed,
            unassigned_abs=unassigned_abs,
            zero_delta_nonzero_top_count=zero_delta_nonzero_top,
        )

        self._stage_timer = _IntermediateStageTimer(
            self.device,
            stage_names=(
                "intermediate_sae_encoding_time",
                "intermediate_sae_decoding_time",
                "residual_computation_time",
                "scalarization_time",
                "diagnostics_time",
            ),
        )
        self.timings: Dict[str, float] = self._stage_timer.timings

    def flush_timings(self) -> Dict[str, float]:
        self.timings = self._stage_timer.snapshot()
        return self.timings

    def evaluate_from_z(self, z_batch: torch.Tensor) -> torch.Tensor:
        """Evaluate `g_dense(S)` (`[B]` FP64) from L11 `[CLS]` hidden states `z_batch [B, d]`."""
        bsz = int(z_batch.shape[0])
        if bsz == 0:
            return torch.zeros(0, device=self.device, dtype=torch.float64)
        with torch.inference_mode():
            p0 = self._stage_timer.record_point()
            if self.dim_ids_dev.numel() > 0:
                z_sel64 = z_batch.index_select(1, self.dim_ids_dev).to(torch.float64)
                b_terms = (z_sel64 - self.z_ref_sel64.unsqueeze(0)) / self.dim_dz_dev.unsqueeze(0)
                w_terms = b_terms * self.dim_R_dev.unsqueeze(0)
                g_vals = w_terms.sum(dim=-1)
            else:
                b_terms = torch.zeros((bsz, 0), device=self.device, dtype=torch.float64)
                w_terms = torch.zeros((bsz, 0), device=self.device, dtype=torch.float64)
                g_vals = torch.zeros(bsz, device=self.device, dtype=torch.float64)
            p1 = self._stage_timer.record_point()

            if self.collect_full_diagnostics:
                self.denom_diag.update_batch(b_terms, w_terms, g_vals)
            else:
                nf_g = int((~torch.isfinite(g_vals)).sum().item())
                if nf_g > 0:
                    self.denom_diag.nonfinite_count += nf_g
            p2 = self._stage_timer.record_point()
            self._stage_timer.add_batch_spans(
                (
                    ("scalarization_time", p0, p1),
                    ("diagnostics_time", p1, p2),
                )
            )
        return g_vals

    def evaluate_vector_components_from_z(self, z_batch: torch.Tensor) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Return individual Dense intermediate coordinates `[B, K]` and multipliers `R_j / Delta_z_j`."""
        with torch.inference_mode():
            if self.dim_ids_dev.numel() == 0:
                return torch.zeros((int(z_batch.shape[0]), 0), device=self.device, dtype=torch.float64), []
            z_sel64 = z_batch.index_select(1, self.dim_ids_dev).to(torch.float64)
            dids = self.dim_ids_dev.detach().cpu().tolist()
            rs = self.dim_R_dev.detach().cpu().tolist()
            dzs = self.dim_dz_dev.detach().cpu().tolist()
            meta = [
                {
                    "player_type": PLAYER_TYPE_FEATURE,
                    "feature_id": int(did),
                    "top_contrib": float(r_v),
                    "delta": float(dz_v),
                    "multiplier": float(r_v / dz_v),
                }
                for did, r_v, dz_v in zip(dids, rs, dzs)
            ]
            return z_sel64, meta

    def get_diagnostics(self) -> Dict[str, Any]:
        timings = self.flush_timings()
        return {
            "intermediate_representation": "Dense",
            "diagnostics_mode": self.diagnostics_mode,
            "timing_backend": self._stage_timer.backend,
            "timing_semantics": TIMING_SEMANTICS_NOTE,
            "expected_propagated_sum": float(self.expected_propagated_sum),
            "total_top_sum": float(self.total_top_sum),
            "top_layer_alignment": dict(self.alignment_report),
            "small_denominator": self.denom_diag.to_dict(),
            "transient_activations": None,
            "residual_projection": None,
            "timings": timings,
        }


class IdentityIntermediateTarget:
    """Identity intermediate layer `g_identity(S) = q(z(S)) - q(z(0))` for Section 8.4 verification."""

    def __init__(
        self,
        tail_margin_fn: Callable[[torch.Tensor], torch.Tensor],
        z_ref: torch.Tensor,
        z_orig: torch.Tensor,
    ) -> None:
        self.tail_margin_fn = tail_margin_fn
        self.device = z_orig.device
        with torch.inference_mode():
            ep = tail_margin_fn(torch.stack([z_ref, z_orig], dim=0)).reshape(-1).to(torch.float64)
            self.q_ref = float(ep[0].cpu().item())
            self.q_orig = float(ep[1].cpu().item())
        self.expected_propagated_sum = float(self.q_orig - self.q_ref)
        self.total_top_sum = self.expected_propagated_sum
        self._stage_timer = _IntermediateStageTimer(
            self.device,
            stage_names=(
                "intermediate_sae_encoding_time",
                "intermediate_sae_decoding_time",
                "residual_computation_time",
                "scalarization_time",
                "diagnostics_time",
            ),
        )
        self.timings: Dict[str, float] = self._stage_timer.timings

    def flush_timings(self) -> Dict[str, float]:
        self.timings = self._stage_timer.snapshot()
        return self.timings

    def evaluate_from_z(self, z_batch: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            p0 = self._stage_timer.record_point()
            q_vals = self.tail_margin_fn(z_batch).reshape(-1).to(torch.float64)
            out = q_vals - self.q_ref
            p1 = self._stage_timer.record_point()
            self._stage_timer.add_batch_spans((("scalarization_time", p0, p1),))
        return out

    def get_diagnostics(self) -> Dict[str, Any]:
        timings = self.flush_timings()
        return {
            "intermediate_representation": "Identity",
            "timing_backend": self._stage_timer.backend,
            "timing_semantics": TIMING_SEMANTICS_NOTE,
            "q_ref": float(self.q_ref),
            "q_orig": float(self.q_orig),
            "expected_propagated_sum": float(self.expected_propagated_sum),
            "total_top_sum": float(self.total_top_sum),
            "top_layer_alignment": {"representation": "Identity", "alignment_ok": True, "alignment_errors": []},
            "small_denominator": None,
            "transient_activations": None,
            "residual_projection": None,
            "timings": timings,
        }


__all__ = [
    "DenseIntermediateTarget",
    "IdentityIntermediateTarget",
    "SAEIntermediateTarget",
    "TIMING_SEMANTICS_NOTE",
]
