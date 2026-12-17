"""Unified dual-reference increment players for Dense and TopK SAE hidden representations.

All representations instantiate the unified local game (SSP_FEASIBILITY_PLAN_v1 Section 3):
    h(S) = h^0 + sum_{i in S} u_i,    with  sum_{i in N} u_i = h - h^0  on target positions.

Player types are strictly separated:
  - `feature`              (feature_id >= 0): single Dense coordinate or single SAE dictionary atom
  - `reconstruction_error` (feature_id == -1): per-position SAE error difference Delta_e_t = e_t - e^0_t
  - `screening_remainder`  (feature_id == -2): per-position sum of unselected candidate features r_t

Exact zero-increment players are omitted (lossless by the Shapley Dummy Player axiom).
Top-M selection ranks all candidate `feature` players across target positions by:
    score_i = |grad_h[pos_i] . u_i|
with deterministic lexicographical tie-breaking `( -score_i, token_position, feature_id )`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..topk_sae import TopKSAE

PLAYER_TYPE_FEATURE = "feature"
PLAYER_TYPE_ERROR = "reconstruction_error"
PLAYER_TYPE_REMAINDER = "screening_remainder"

_CODE_TO_TYPE = {
    0: PLAYER_TYPE_FEATURE,
    1: PLAYER_TYPE_ERROR,
    2: PLAYER_TYPE_REMAINDER,
}
_TYPE_TO_CODE = {v: k for k, v in _CODE_TO_TYPE.items()}

FEATURE_ID_ERROR = -1
FEATURE_ID_REMAINDER = -2

S1_METHODS: Tuple[str, ...] = (
    "Dense_Full",
    "SAE_Full",
    "Dense_Top32",
    "SAE_Top32",
)

_METHOD_ALIASES = {
    "Dense Full": "Dense_Full",
    "Dense_Full": "Dense_Full",
    "SAE Full": "SAE_Full",
    "SAE_Full": "SAE_Full",
    "Dense Top-32": "Dense_Top32",
    "Dense_Top32": "Dense_Top32",
    "SAE Top-32": "SAE_Top32",
    "SAE_Top32": "SAE_Top32",
}


def canonical_method_name(method: str) -> str:
    """Normalize method label (accepts space/hyphen or underscore forms)."""
    if method in _METHOD_ALIASES:
        return _METHOD_ALIASES[method]
    # Also support parameterized Top-M names such as Dense_Top16 / SAE_Top64 for S0/future stages
    norm = method.strip().replace(" ", "_").replace("-", "")
    for prefix in ("Dense_Top", "SAE_Top"):
        if norm.startswith(prefix) and norm[len(prefix) :].isdigit():
            return norm
    raise ValueError(f"Unsupported SSP representation method: {method!r}")


def parse_method_spec(method: str, default_top_m: int = 32) -> Tuple[str, bool, Optional[int]]:
    """Return `(family, is_top_m, m_budget)` where `family in ('Dense', 'SAE')`."""
    canon = canonical_method_name(method)
    if canon == "Dense_Full":
        return "Dense", False, None
    if canon == "SAE_Full":
        return "SAE", False, None
    if canon.startswith("Dense_Top"):
        m_val = int(canon[len("Dense_Top") :]) if canon[len("Dense_Top") :] else int(default_top_m)
        return "Dense", True, m_val
    if canon.startswith("SAE_Top"):
        m_val = int(canon[len("SAE_Top") :]) if canon[len("SAE_Top") :] else int(default_top_m)
        return "SAE", True, m_val
    raise AssertionError(f"Unhandled canonical method: {canon}")


@dataclass(frozen=True)
class Player:
    """Single player view in the unified local hidden-increment game."""

    player_index: int
    token_position: int
    feature_id: int
    player_type: str
    activation_difference: float
    hidden_increment: torch.Tensor     # [d]
    ranking_score: Optional[float]


class PlayerSet:
    """Compact GPU-friendly player set avoiding `[n, T, d]` or `[n_dense, d]` blowups.

    Supports two storage backends:
      - `storage_mode == 'dense_coord'`: feature players store scalar coordinate diffs `(pos, coord, delta)`,
        while up to `T` screening remainder vectors are stored in `vector_increments [n_vec, d]`.
      - `storage_mode == 'dense_vectors'`: each player stores its `[d]` increment row in `dense_increments [n, d]`.
    """

    def __init__(
        self,
        method: str,
        layer: int,
        cls_only: bool,
        h_orig: torch.Tensor,
        h_ref: torch.Tensor,
        target_positions: Sequence[int],
        positions: torch.Tensor,
        feature_ids: torch.Tensor,
        type_codes: torch.Tensor,
        activation_diffs: torch.Tensor,
        ranking_scores: Optional[torch.Tensor],
        storage_mode: str,
        dense_increments: Optional[torch.Tensor] = None,
        vector_increments: Optional[torch.Tensor] = None,
        vector_slots: Optional[torch.Tensor] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> None:
        if h_orig.shape != h_ref.shape or h_orig.ndim != 2:
            raise ValueError(
                f"h_orig and h_ref must have identical 2D shape [T, d], got {tuple(h_orig.shape)} vs {tuple(h_ref.shape)}"
            )
        self.method = canonical_method_name(method)
        self.layer = int(layer)
        self.cls_only = bool(cls_only)
        self.h_orig = h_orig.detach()
        self.h_ref = h_ref.detach()
        self.seq_len, self.hidden_dim = int(h_orig.shape[0]), int(h_orig.shape[1])
        self.device = h_orig.device
        self.dtype = h_orig.dtype
        self.target_positions = tuple(int(p) for p in target_positions)

        n = int(positions.numel())
        if not (feature_ids.numel() == n and type_codes.numel() == n and activation_diffs.numel() == n):
            raise ValueError("Mismatched player metadata vector lengths in PlayerSet")
        if ranking_scores is not None and int(ranking_scores.numel()) != n:
            raise ValueError("ranking_scores length does not match number of players")

        self.positions = positions.to(device=self.device, dtype=torch.long)
        self.feature_ids = feature_ids.to(device=self.device, dtype=torch.long)
        self.type_codes = type_codes.to(device=self.device, dtype=torch.long)
        self.activation_diffs = activation_diffs.to(device=self.device, dtype=self.dtype)
        self.ranking_scores = (
            ranking_scores.to(device=self.device, dtype=torch.float64) if ranking_scores is not None else None
        )

        if storage_mode not in ("dense_coord_pure", "dense_coord", "dense_vectors"):
            raise ValueError(f"Unknown storage_mode: {storage_mode!r}")
        self.storage_mode = storage_mode
        if storage_mode == "dense_vectors":
            if dense_increments is None or tuple(dense_increments.shape) != (n, self.hidden_dim):
                raise ValueError(
                    f"dense_vectors requires dense_increments of shape ({n}, {self.hidden_dim})"
                )
            self.dense_increments = dense_increments.to(device=self.device, dtype=self.dtype)
            self.vector_increments = None
            self.vector_slots = None
        elif storage_mode == "dense_coord_pure":
            self.dense_increments = None
            self.vector_increments = None
            self.vector_slots = None
        else:
            self.dense_increments = None
            self.vector_increments = (
                vector_increments.to(device=self.device, dtype=self.dtype)
                if vector_increments is not None
                else torch.zeros((0, self.hidden_dim), device=self.device, dtype=self.dtype)
            )
            self.vector_slots = (
                vector_slots.to(device=self.device, dtype=torch.long)
                if vector_slots is not None
                else torch.full((n,), -1, device=self.device, dtype=torch.long)
            )

        self.diagnostics: Dict[str, Any] = dict(diagnostics or {})

    @property
    def num_players(self) -> int:
        return int(self.positions.numel())

    @property
    def num_feature_players(self) -> int:
        return int((self.type_codes == 0).sum().item()) if self.num_players > 0 else 0

    @property
    def num_error_players(self) -> int:
        return int((self.type_codes == 1).sum().item()) if self.num_players > 0 else 0

    @property
    def num_remainder_players(self) -> int:
        return int((self.type_codes == 2).sum().item()) if self.num_players > 0 else 0

    def gather_increments(
        self,
        player_indices: torch.Tensor,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Gather `[B, d]` hidden-state increments for a 1D tensor of player indices."""
        target_dtype = out_dtype or self.dtype
        idx = player_indices.to(device=self.device, dtype=torch.long)
        b = int(idx.numel())
        if b == 0:
            return torch.zeros((0, self.hidden_dim), device=self.device, dtype=target_dtype)

        if self.storage_mode == "dense_vectors":
            assert self.dense_increments is not None
            return self.dense_increments.index_select(0, idx).to(dtype=target_dtype)

        if self.storage_mode == "dense_coord_pure":
            # Zero-branch, zero-host-sync coordinate scatter for Dense_Full
            out = torch.zeros((b, self.hidden_dim), device=self.device, dtype=target_dtype)
            cols = self.feature_ids.index_select(0, idx).unsqueeze(1)
            vals = self.activation_diffs.index_select(0, idx).to(dtype=target_dtype).unsqueeze(1)
            out.scatter_(1, cols, vals)
            return out

        # storage_mode == 'dense_coord' (fallback for mixed coordinate + vector sets)
        out = torch.zeros((b, self.hidden_dim), device=self.device, dtype=target_dtype)
        codes = self.type_codes.index_select(0, idx)
        feat_mask = codes == 0
        if bool(feat_mask.any()):
            rows = torch.nonzero(feat_mask, as_tuple=False).squeeze(-1)
            f_idx = idx.index_select(0, rows)
            cols = self.feature_ids.index_select(0, f_idx)
            vals = self.activation_diffs.index_select(0, f_idx).to(dtype=target_dtype)
            out[rows, cols] = vals
        vec_mask = ~feat_mask
        if bool(vec_mask.any()):
            assert self.vector_increments is not None and self.vector_slots is not None
            rows = torch.nonzero(vec_mask, as_tuple=False).squeeze(-1)
            v_idx = idx.index_select(0, rows)
            slots = self.vector_slots.index_select(0, v_idx)
            out[rows] = self.vector_increments.index_select(0, slots).to(dtype=target_dtype)
        return out

    def get_player(self, index: int) -> Player:
        """Return structured `Player` record for player `index`."""
        i = int(index)
        if not (0 <= i < self.num_players):
            raise IndexError(f"Player index {i} out of range [0, {self.num_players})")
        inc = self.gather_increments(torch.tensor([i], device=self.device, dtype=torch.long))[0]
        score = float(self.ranking_scores[i].item()) if self.ranking_scores is not None else None
        return Player(
            player_index=i,
            token_position=int(self.positions[i].item()),
            feature_id=int(self.feature_ids[i].item()),
            player_type=_CODE_TO_TYPE[int(self.type_codes[i].item())],
            activation_difference=float(self.activation_diffs[i].item()),
            hidden_increment=inc,
            ranking_score=score,
        )

    def iter_players(self) -> Iterable[Player]:
        """Yield `Player` objects sequentially without allocating `[n, T, d]`."""
        for i in range(self.num_players):
            yield self.get_player(i)

    def to_metadata_records(self, max_records: Optional[int] = None) -> List[Dict[str, Any]]:
        """Export lightweight serializable player metadata (without dumping 768-dim vectors)."""
        limit = self.num_players if max_records is None else min(self.num_players, int(max_records))
        pos_list = self.positions[:limit].detach().cpu().tolist()
        fid_list = self.feature_ids[:limit].detach().cpu().tolist()
        code_list = self.type_codes[:limit].detach().cpu().tolist()
        adiff_list = self.activation_diffs[:limit].detach().cpu().tolist()
        rscore_list = (
            self.ranking_scores[:limit].detach().cpu().tolist() if self.ranking_scores is not None else [None] * limit
        )
        records = []
        for i in range(limit):
            records.append(
                {
                    "player_index": i,
                    "token_position": int(pos_list[i]),
                    "feature_id": int(fid_list[i]),
                    "player_type": _CODE_TO_TYPE[int(code_list[i])],
                    "activation_difference": float(adiff_list[i]),
                    "ranking_score": float(rscore_list[i]) if rscore_list[i] is not None else None,
                }
            )
        return records


def reconstruct_hidden_from_coalition(
    player_set: PlayerSet,
    coalition_indices: Sequence[int] | torch.Tensor,
    accumulate_fp64: bool = True,
) -> torch.Tensor:
    """Evaluate `h(S) = h^0 + sum_{i in S} u_i` (`[T, d]`, or `[1, d]` viewable via index 0 for A)."""
    work_dtype = torch.float64 if accumulate_fp64 else player_set.dtype
    out = player_set.h_ref.to(dtype=work_dtype).clone()
    if isinstance(coalition_indices, torch.Tensor):
        idx = coalition_indices.to(device=player_set.device, dtype=torch.long).reshape(-1)
    else:
        idx = torch.tensor(list(coalition_indices), device=player_set.device, dtype=torch.long)
    if idx.numel() == 0:
        return out.to(dtype=player_set.dtype)

    pos = player_set.positions.index_select(0, idx)
    inc = player_set.gather_increments(idx, out_dtype=work_dtype)
    out.index_add_(0, pos, inc)
    return out.to(dtype=player_set.dtype)


def _deterministic_top_m_indices(
    scores_1d: torch.Tensor,
    positions_1d: torch.Tensor,
    feature_ids_1d: torch.Tensor,
    m_budget: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically rank by `(-score, token_position, feature_id)` and split selected/unselected."""
    n_cand = int(scores_1d.numel())
    if n_cand == 0 or m_budget <= 0:
        return np.empty(0, dtype=np.int64), np.arange(n_cand, dtype=np.int64)
    sc_np = scores_1d.detach().cpu().to(torch.float64).numpy()
    pos_np = positions_1d.detach().cpu().to(torch.int64).numpy()
    fid_np = feature_ids_1d.detach().cpu().to(torch.int64).numpy()
    # np.lexsort sorts by last key primary, second-to-last secondary, etc.
    order = np.lexsort((fid_np, pos_np, -sc_np))
    take = min(int(m_budget), n_cand)
    return order[:take], order[take:]


def _build_dense_players(
    method_canon: str,
    layer: int,
    cls_only: bool,
    h_orig: torch.Tensor,
    h_ref: torch.Tensor,
    target_positions: Sequence[int],
    is_top_m: bool,
    m_budget: Optional[int],
    grad_h: Optional[torch.Tensor],
) -> PlayerSet:
    """Construct `Dense_Full` or `Dense_TopM` player set with exact per-position remainder completion."""
    if is_top_m and grad_h is None:
        raise ValueError(f"{method_canon} requires upstream gradient `grad_h` for |g . u_i| ranking")

    device, dtype = h_orig.device, h_orig.dtype
    T, d = h_orig.shape
    t_pos = sorted({int(p) for p in target_positions})
    t_mask = torch.zeros(T, device=device, dtype=torch.bool)
    t_mask[t_pos] = True

    delta_h = (h_orig - h_ref) * t_mask.unsqueeze(-1).to(dtype)  # zero outside target_positions
    nz = torch.nonzero(delta_h != 0.0, as_tuple=False)            # [N_cand, 2] sorted by (pos, coord)
    cand_pos = nz[:, 0]
    cand_fid = nz[:, 1]
    cand_diff = delta_h[cand_pos, cand_fid]
    n_cand = int(cand_pos.numel())

    cand_scores: Optional[torch.Tensor] = None
    if grad_h is not None:
        # For standard basis increment u = delta_h[t, c] * e_c, |g_t . u| == |g[t, c] * delta_h[t, c]|
        cand_scores = (grad_h[cand_pos, cand_fid].to(torch.float64) * cand_diff.to(torch.float64)).abs()

    if not is_top_m:
        type_codes = torch.zeros(n_cand, device=device, dtype=torch.long)
        diag = {
            "representation": "Dense",
            "is_top_m": False,
            "m_budget": None,
            "raw_coordinate_candidates": len(t_pos) * d,
            "nonzero_feature_candidates": n_cand,
            "selected_feature_count": n_cand,
            "error_player_count": 0,
            "remainder_player_count": 0,
        }
        return PlayerSet(
            method=method_canon,
            layer=layer,
            cls_only=cls_only,
            h_orig=h_orig,
            h_ref=h_ref,
            target_positions=t_pos,
            positions=cand_pos,
            feature_ids=cand_fid,
            type_codes=type_codes,
            activation_diffs=cand_diff,
            ranking_scores=cand_scores,
            storage_mode="dense_coord_pure",
            diagnostics=diag,
        )

    assert cand_scores is not None and m_budget is not None
    sel_np, unsel_np = _deterministic_top_m_indices(cand_scores, cand_pos, cand_fid, int(m_budget))
    sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.long)
    unsel_t = torch.from_numpy(unsel_np).to(device=device, dtype=torch.long)

    sel_pos = cand_pos.index_select(0, sel_t)
    sel_fid = cand_fid.index_select(0, sel_t)
    sel_diff = cand_diff.index_select(0, sel_t)
    sel_scores = cand_scores.index_select(0, sel_t)

    # Materialize compact [n_sel + n_rem, d] increments (n <= m + T <= 232) so Dense_TopM uses
    # the exact same single index_select path as SAE_TopM with zero branching per chunk.
    n_sel = int(sel_pos.numel())
    sel_u = torch.zeros((n_sel, d), device=device, dtype=dtype)
    if n_sel > 0:
        sel_u.scatter_(1, sel_fid.unsqueeze(1), sel_diff.unsqueeze(1))

    # Per-position screening remainder r_t = sum_{unselected at t} u_j
    rem_mat = torch.zeros((T, d), device=device, dtype=torch.float64)
    if unsel_t.numel() > 0:
        u_pos = cand_pos.index_select(0, unsel_t)
        u_fid = cand_fid.index_select(0, unsel_t)
        u_val = cand_diff.index_select(0, unsel_t).to(torch.float64)
        rem_mat[u_pos, u_fid] = u_val

    rem_pos_list: List[int] = []
    rem_vecs_list: List[torch.Tensor] = []
    rem_norms_list: List[float] = []
    rem_scores_list: List[float] = []
    for p in t_pos:
        r_vec = rem_mat[p].to(dtype=dtype)
        if bool((r_vec != 0.0).any()):
            rem_pos_list.append(p)
            rem_vecs_list.append(r_vec)
            rem_norms_list.append(float(r_vec.norm().item()))
            rem_scores_list.append(
                float(torch.dot(grad_h[p].to(torch.float64), r_vec.to(torch.float64)).abs().item())
            )

    n_rem = len(rem_pos_list)
    if n_rem > 0:
        rem_pos_t = torch.tensor(rem_pos_list, device=device, dtype=torch.long)
        rem_fid_t = torch.full((n_rem,), FEATURE_ID_REMAINDER, device=device, dtype=torch.long)
        rem_code_t = torch.full((n_rem,), 2, device=device, dtype=torch.long)
        rem_diff_t = torch.tensor(rem_norms_list, device=device, dtype=dtype)
        rem_score_t = torch.tensor(rem_scores_list, device=device, dtype=torch.float64)
        vec_incs = torch.stack(rem_vecs_list, dim=0)
        all_pos = torch.cat([sel_pos, rem_pos_t], dim=0)
        all_fid = torch.cat([sel_fid, rem_fid_t], dim=0)
        all_codes = torch.cat([torch.zeros(n_sel, device=device, dtype=torch.long), rem_code_t], dim=0)
        all_diffs = torch.cat([sel_diff, rem_diff_t], dim=0)
        all_scores = torch.cat([sel_scores, rem_score_t], dim=0)
        all_incs = torch.cat([sel_u, vec_incs], dim=0)
    else:
        all_pos = sel_pos
        all_fid = sel_fid
        all_codes = torch.zeros(n_sel, device=device, dtype=torch.long)
        all_diffs = sel_diff
        all_scores = sel_scores
        all_incs = sel_u

    diag = {
        "representation": "Dense",
        "is_top_m": True,
        "m_budget": int(m_budget),
        "raw_coordinate_candidates": len(t_pos) * d,
        "nonzero_feature_candidates": n_cand,
        "selected_feature_count": n_sel,
        "error_player_count": 0,
        "remainder_player_count": n_rem,
    }
    return PlayerSet(
        method=method_canon,
        layer=layer,
        cls_only=cls_only,
        h_orig=h_orig,
        h_ref=h_ref,
        target_positions=t_pos,
        positions=all_pos,
        feature_ids=all_fid,
        type_codes=all_codes,
        activation_diffs=all_diffs,
        ranking_scores=all_scores,
        storage_mode="dense_vectors",
        dense_increments=all_incs,
        diagnostics=diag,
    )


def compute_sae_decomposition_stats(
    sae: TopKSAE,
    h_orig: torch.Tensor,
    h_ref: torch.Tensor,
    target_positions: Sequence[int],
    cls_position: int = 0,
    sep_position: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Encode/decode `(h_orig, h_ref)` with `TopKSAE` and record full support & error statistics.

    Uses the exact TopKSAE equations:
        a = sae.encode(h),    x_hat = sae.decode(a) = (W_dec a + b_dec) / input_scale,    e = h - x_hat.
    """
    with torch.no_grad():
        T, d = h_orig.shape
        M = int(sae.dict_size)
        t_pos = sorted({int(p) for p in target_positions})
        idx_t = torch.tensor(t_pos, device=h_orig.device, dtype=torch.long)

        # Encode & decode strictly on `target_positions` (e.g. [1, d] for Slice A [CLS],
        # [T_valid, d] for Slice B1) so actual SAE compute matches theoretical scope exactly.
        h_orig_sub = h_orig.index_select(0, idx_t)
        h_ref_sub = h_ref.index_select(0, idx_t)

        a_sub = sae.encode(h_orig_sub)
        x_hat_sub = sae.decode(a_sub)
        e_sub = h_orig_sub - x_hat_sub

        a0_sub = sae.encode(h_ref_sub)
        x_hat0_sub = sae.decode(a0_sub)
        e0_sub = h_ref_sub - x_hat0_sub

        a = torch.zeros((T, M), device=h_orig.device, dtype=a_sub.dtype)
        a0 = torch.zeros((T, M), device=h_orig.device, dtype=a0_sub.dtype)
        e = torch.zeros((T, d), device=h_orig.device, dtype=e_sub.dtype)
        e0 = torch.zeros((T, d), device=h_orig.device, dtype=e0_sub.dtype)
        a.index_copy_(0, idx_t, a_sub)
        a0.index_copy_(0, idx_t, a0_sub)
        e.index_copy_(0, idx_t, e_sub)
        e0.index_copy_(0, idx_t, e0_sub)

        delta_a = a - a0
        delta_e = e - e0

        supp_orig = a_sub != 0.0
        supp_ref = a0_sub != 0.0
        supp_inter = supp_orig & supp_ref
        supp_union = supp_orig | supp_ref
        supp_diff = (a_sub - a0_sub) != 0.0

        special_set = {int(cls_position)}
        if sep_position is not None:
            special_set.add(int(sep_position))
        special_local = [i for i, p in enumerate(t_pos) if p in special_set]
        content_local = [i for i, p in enumerate(t_pos) if p not in special_set]

        def _subset_stats(local_indices: List[int]) -> Dict[str, Any]:
            if not local_indices:
                return {
                    "num_positions": 0,
                    "orig_active_total": 0,
                    "ref_active_total": 0,
                    "support_intersection_total": 0,
                    "support_union_total": 0,
                    "nonzero_diff_total": 0,
                    "orig_error_l2_mean": 0.0,
                    "ref_error_l2_mean": 0.0,
                    "delta_error_l2_mean": 0.0,
                }
            li = torch.tensor(local_indices, device=h_orig.device, dtype=torch.long)
            orig_pos = torch.tensor([t_pos[i] for i in local_indices], device=h_orig.device, dtype=torch.long)
            return {
                "num_positions": len(local_indices),
                "orig_active_total": int(supp_orig.index_select(0, li).sum().item()),
                "ref_active_total": int(supp_ref.index_select(0, li).sum().item()),
                "support_intersection_total": int(supp_inter.index_select(0, li).sum().item()),
                "support_union_total": int(supp_union.index_select(0, li).sum().item()),
                "nonzero_diff_total": int(supp_diff.index_select(0, li).sum().item()),
                "orig_error_l2_mean": float(e.index_select(0, orig_pos).norm(dim=-1).mean().item()),
                "ref_error_l2_mean": float(e0.index_select(0, orig_pos).norm(dim=-1).mean().item()),
                "delta_error_l2_mean": float(delta_e.index_select(0, orig_pos).norm(dim=-1).mean().item()),
            }

        stats = {
            "input_scale": float(sae.input_scale.detach().cpu().item()),
            "dict_size": int(sae.dict_size),
            "nominal_k": int(sae.k_int),
            "target_positions_count": len(t_pos),
            "orig_active_total": int(supp_orig.sum().item()),
            "ref_active_total": int(supp_ref.sum().item()),
            "orig_active_per_pos": supp_orig.sum(dim=-1).detach().cpu().tolist(),
            "ref_active_per_pos": supp_ref.sum(dim=-1).detach().cpu().tolist(),
            "max_active_single_pos_orig": int(supp_orig.sum(dim=-1).max().item()) if len(t_pos) > 0 else 0,
            "max_active_single_pos_ref": int(supp_ref.sum(dim=-1).max().item()) if len(t_pos) > 0 else 0,
            "support_intersection_total": int(supp_inter.sum().item()),
            "support_union_total": int(supp_union.sum().item()),
            "nonzero_diff_total": int(supp_diff.sum().item()),
            "nonzero_diff_per_pos": supp_diff.sum(dim=-1).detach().cpu().tolist(),
            "orig_error_l2_total": float(e.index_select(0, idx_t).norm().item()),
            "ref_error_l2_total": float(e0.index_select(0, idx_t).norm().item()),
            "delta_error_l2_total": float(delta_e.index_select(0, idx_t).norm().item()),
            "delta_error_l2_per_pos": delta_e.index_select(0, idx_t).norm(dim=-1).detach().cpu().tolist(),
            "special_positions": _subset_stats(special_local),
            "content_positions": _subset_stats(content_local),
        }
    return a, a0, delta_a, delta_e, stats


def _build_sae_players(
    method_canon: str,
    layer: int,
    cls_only: bool,
    h_orig: torch.Tensor,
    h_ref: torch.Tensor,
    sae: TopKSAE,
    target_positions: Sequence[int],
    is_top_m: bool,
    m_budget: Optional[int],
    grad_h: Optional[torch.Tensor],
    precomputed_sae: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]] = None,
    cls_position: int = 0,
    sep_position: Optional[int] = None,
) -> PlayerSet:
    """Construct `SAE_Full` or `SAE_TopM` keeping `reconstruction_error` and `screening_remainder` separate."""
    if is_top_m and grad_h is None:
        raise ValueError(f"{method_canon} requires upstream gradient `grad_h` for |g . u_i| ranking")

    device, dtype = h_orig.device, h_orig.dtype
    T, d = h_orig.shape
    t_pos = sorted({int(p) for p in target_positions})

    if precomputed_sae is not None:
        _, _, delta_a, delta_e, sae_stats = precomputed_sae
    else:
        _, _, delta_a, delta_e, sae_stats = compute_sae_decomposition_stats(
            sae=sae,
            h_orig=h_orig,
            h_ref=h_ref,
            target_positions=t_pos,
            cls_position=cls_position,
            sep_position=sep_position,
        )

    t_mask = torch.zeros(T, device=device, dtype=torch.bool)
    t_mask[t_pos] = True
    masked_delta_a = delta_a * t_mask.unsqueeze(-1).to(delta_a.dtype)

    nz = torch.nonzero(masked_delta_a != 0.0, as_tuple=False)   # [N_cand, 2] -> (pos, feat_id)
    cand_pos = nz[:, 0]
    cand_fid = nz[:, 1]
    cand_da = masked_delta_a[cand_pos, cand_fid]
    n_cand = int(cand_pos.numel())

    # Exact TopKSAE feature decoded increment: u_{(t,f)} = (Delta_a[t,f] / input_scale) * D[:, f]
    # Perform scaling in float64 before casting to model dtype to minimize float32 rounding drift.
    scale64 = float(sae.input_scale.detach().cpu().item())
    D_cols64 = sae.decoder.weight.detach()[:, cand_fid].T.to(torch.float64)   # [N_cand, d]
    cand_u64 = D_cols64 * (cand_da.to(torch.float64).unsqueeze(-1) / scale64)
    cand_u = cand_u64.to(dtype=dtype)

    cand_scores: Optional[torch.Tensor] = None
    if grad_h is not None and n_cand > 0:
        g_pos64 = grad_h.index_select(0, cand_pos).to(torch.float64)
        cand_scores = (g_pos64 * cand_u64).sum(dim=-1).abs()
    elif grad_h is not None:
        cand_scores = torch.zeros(0, device=device, dtype=torch.float64)

    if not is_top_m:
        sel_pos = cand_pos
        sel_fid = cand_fid
        sel_da = cand_da.to(dtype=dtype)
        sel_u = cand_u
        sel_scores = cand_scores
        rem_pos_list: List[int] = []
        rem_vecs_list: List[torch.Tensor] = []
        rem_norms_list: List[float] = []
        rem_scores_list: List[float] = []
    else:
        assert cand_scores is not None and m_budget is not None
        sel_np, unsel_np = _deterministic_top_m_indices(cand_scores, cand_pos, cand_fid, int(m_budget))
        sel_t = torch.from_numpy(sel_np).to(device=device, dtype=torch.long)
        unsel_t = torch.from_numpy(unsel_np).to(device=device, dtype=torch.long)

        sel_pos = cand_pos.index_select(0, sel_t)
        sel_fid = cand_fid.index_select(0, sel_t)
        sel_da = cand_da.index_select(0, sel_t).to(dtype=dtype)
        sel_u = cand_u.index_select(0, sel_t)
        sel_scores = cand_scores.index_select(0, sel_t)

        # Accumulate unselected feature increments per position in FP64 (strictly separate from Delta_e!)
        rem_mat64 = torch.zeros((T, d), device=device, dtype=torch.float64)
        if unsel_t.numel() > 0:
            u_pos = cand_pos.index_select(0, unsel_t)
            u_inc64 = cand_u64.index_select(0, unsel_t)
            rem_mat64.index_add_(0, u_pos, u_inc64)

        rem_pos_list = []
        rem_vecs_list = []
        rem_norms_list = []
        rem_scores_list = []
        for p in t_pos:
            r_vec = rem_mat64[p].to(dtype=dtype)
            if bool((r_vec != 0.0).any()):
                rem_pos_list.append(p)
                rem_vecs_list.append(r_vec)
                rem_norms_list.append(float(r_vec.norm().item()))
                rem_scores_list.append(
                    float(torch.dot(grad_h[p].to(torch.float64), rem_mat64[p]).abs().item())
                )

    # Per-position SAE reconstruction error players Delta_e_t = e_t - e^0_t (strictly separate!)
    err_pos_list: List[int] = []
    err_vecs_list: List[torch.Tensor] = []
    err_norms_list: List[float] = []
    err_scores_list: List[float] = []
    for p in t_pos:
        de_vec = delta_e[p].to(dtype=dtype)
        if bool((de_vec != 0.0).any()):
            err_pos_list.append(p)
            err_vecs_list.append(de_vec)
            err_norms_list.append(float(de_vec.norm().item()))
            if grad_h is not None:
                err_scores_list.append(
                    float(torch.dot(grad_h[p].to(torch.float64), de_vec.to(torch.float64)).abs().item())
                )

    pos_parts = [sel_pos]
    fid_parts = [sel_fid]
    code_parts = [torch.zeros(int(sel_pos.numel()), device=device, dtype=torch.long)]
    diff_parts = [sel_da]
    inc_parts = [sel_u]
    score_parts = [sel_scores] if grad_h is not None and sel_scores is not None else []

    n_err = len(err_pos_list)
    if n_err > 0:
        pos_parts.append(torch.tensor(err_pos_list, device=device, dtype=torch.long))
        fid_parts.append(torch.full((n_err,), FEATURE_ID_ERROR, device=device, dtype=torch.long))
        code_parts.append(torch.ones(n_err, device=device, dtype=torch.long))
        diff_parts.append(torch.tensor(err_norms_list, device=device, dtype=dtype))
        inc_parts.append(torch.stack(err_vecs_list, dim=0))
        if grad_h is not None:
            score_parts.append(torch.tensor(err_scores_list, device=device, dtype=torch.float64))

    n_rem = len(rem_pos_list)
    if n_rem > 0:
        pos_parts.append(torch.tensor(rem_pos_list, device=device, dtype=torch.long))
        fid_parts.append(torch.full((n_rem,), FEATURE_ID_REMAINDER, device=device, dtype=torch.long))
        code_parts.append(torch.full((n_rem,), 2, device=device, dtype=torch.long))
        diff_parts.append(torch.tensor(rem_norms_list, device=device, dtype=dtype))
        inc_parts.append(torch.stack(rem_vecs_list, dim=0))
        if grad_h is not None:
            score_parts.append(torch.tensor(rem_scores_list, device=device, dtype=torch.float64))

    all_pos = torch.cat(pos_parts, dim=0)
    all_fid = torch.cat(fid_parts, dim=0)
    all_codes = torch.cat(code_parts, dim=0)
    all_diffs = torch.cat(diff_parts, dim=0)
    all_incs = torch.cat(inc_parts, dim=0) if int(all_pos.numel()) > 0 else torch.zeros((0, d), device=device, dtype=dtype)
    all_scores = torch.cat(score_parts, dim=0) if grad_h is not None else None

    diag = {
        "representation": "SAE",
        "is_top_m": bool(is_top_m),
        "m_budget": int(m_budget) if is_top_m and m_budget is not None else None,
        "raw_dictionary_candidates": len(t_pos) * int(sae.dict_size),
        "nonzero_feature_candidates": n_cand,
        "selected_feature_count": int(sel_pos.numel()),
        "error_player_count": n_err,
        "remainder_player_count": n_rem,
        "sae_stats": sae_stats,
    }
    return PlayerSet(
        method=method_canon,
        layer=layer,
        cls_only=cls_only,
        h_orig=h_orig,
        h_ref=h_ref,
        target_positions=t_pos,
        positions=all_pos,
        feature_ids=all_fid,
        type_codes=all_codes,
        activation_diffs=all_diffs,
        ranking_scores=all_scores,
        storage_mode="dense_vectors",
        dense_increments=all_incs,
        diagnostics=diag,
    )


def build_player_set(
    method: str,
    layer: int,
    h_orig: torch.Tensor,
    h_ref: torch.Tensor,
    target_positions: Sequence[int],
    cls_only: bool = False,
    sae: Optional[TopKSAE] = None,
    grad_h: Optional[torch.Tensor] = None,
    default_top_m: int = 32,
    precomputed_sae: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]] = None,
    cls_position: int = 0,
    sep_position: Optional[int] = None,
) -> PlayerSet:
    """Unified entry point constructing `Dense_Full`, `SAE_Full`, `Dense_Top32`, or `SAE_Top32`."""
    canon = canonical_method_name(method)
    family, is_top_m, m_budget = parse_method_spec(canon, default_top_m=default_top_m)
    if cls_only and tuple(target_positions) != (int(cls_position),):
        raise ValueError(f"cls_only=True requires target_positions=({cls_position},), got {target_positions}")

    if family == "Dense":
        return _build_dense_players(
            method_canon=canon,
            layer=layer,
            cls_only=cls_only,
            h_orig=h_orig,
            h_ref=h_ref,
            target_positions=target_positions,
            is_top_m=is_top_m,
            m_budget=m_budget,
            grad_h=grad_h,
        )

    if sae is None:
        raise ValueError(f"Method {canon!r} requires a loaded TopKSAE")
    return _build_sae_players(
        method_canon=canon,
        layer=layer,
        cls_only=cls_only,
        h_orig=h_orig,
        h_ref=h_ref,
        sae=sae,
        target_positions=target_positions,
        is_top_m=is_top_m,
        m_budget=m_budget,
        grad_h=grad_h,
        precomputed_sae=precomputed_sae,
        cls_position=cls_position,
        sep_position=sep_position,
    )
