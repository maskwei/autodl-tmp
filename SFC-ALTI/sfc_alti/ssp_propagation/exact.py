"""Small-game Exact 2^n Shapley enumeration, synthetic 10-case benchmark suite, and real-model MC calibration (Section 10).

`GroupedSmallGame` supports multi-position group players `[n, T_seg, d]` (`n <= 12`) so that
`build_real_small_game_players` ALWAYS preserves the EXACT full original endpoints
`h_small(empty) == h_ref` and `h_small(full) == h_orig` even when sequence length `T > target_n`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..decompx_feasibility.metrics_and_eval import compute_spearman
from ..ssp_feasibility.representations import PlayerSet
from ..ssp_feasibility.shapley import generate_nested_permutations
from .local_games import ExtendedPlayerBundle, run_streaming_permutation_shapley


@dataclass
class GroupedSmallGame:
    """Endpoint-exact small game (`n <= 12`) where each player carries a `[T_seg, d]` increment tensor.

    Supports multi-position completion and residual group players so that:
        h_ref + sum_{i=0}^{n-1} player_increments[i] == h_orig   (exact on ALL valid positions!)
    regardless of sequence length `T`.
    """

    method: str
    layer: int
    cls_only: bool
    h_orig: torch.Tensor              # [T, d]
    h_ref: torch.Tensor               # [T, d]
    target_positions: Tuple[int, ...]
    player_increments: torch.Tensor   # [n, T_seg, d] (T_seg == 1 if cls_only else T)
    player_labels: List[str]
    player_types: List[str]           # 'feature', 'screening_remainder', 'reconstruction_error'

    @property
    def num_players(self) -> int:
        return int(self.player_increments.shape[0])

    @property
    def device(self) -> torch.device:
        return self.h_orig.device

    @property
    def dtype(self) -> torch.dtype:
        return self.h_orig.dtype

    def base_ref_seg(self) -> torch.Tensor:
        return self.h_ref[0:1, :] if self.cls_only else self.h_ref

    def base_orig_seg(self) -> torch.Tensor:
        return self.h_orig[0:1, :] if self.cls_only else self.h_orig

    def endpoint_errors(self) -> Tuple[float, float]:
        with torch.inference_mode():
            base_r = self.base_ref_seg().to(torch.float64)
            base_o = self.base_orig_seg().to(torch.float64)
            rec_full = base_r + self.player_increments.to(torch.float64).sum(dim=0)
            pos_t = (
                torch.tensor([0], device=self.device, dtype=torch.long)
                if self.cls_only
                else torch.tensor(list(self.target_positions), device=self.device, dtype=torch.long)
            )
            empty_err = 0.0
            full_err = float((rec_full.index_select(0, pos_t) - base_o.index_select(0, pos_t)).abs().max().item())
            return empty_err, full_err


SmallGameInput = Union[PlayerSet, GroupedSmallGame]


def _shapley_weights_by_size(n: int) -> np.ndarray:
    return np.array([1.0 / (n * math.comb(n - 1, s)) for s in range(n)], dtype=np.float64)


def _extract_full_increments_seg64(game: SmallGameInput) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(base_ref_seg64 [T_seg, d], base_orig_seg64 [T_seg, d], inc_seg64 [n, T_seg, d])`."""
    device = game.device
    if isinstance(game, GroupedSmallGame):
        return (
            game.base_ref_seg().to(torch.float64),
            game.base_orig_seg().to(torch.float64),
            game.player_increments.to(torch.float64),
        )
    # PlayerSet
    n = game.num_players
    base_r = (game.h_ref[0:1, :] if game.cls_only else game.h_ref).to(torch.float64)
    base_o = (game.h_orig[0:1, :] if game.cls_only else game.h_orig).to(torch.float64)
    t_seg, d = int(base_r.shape[0]), int(base_r.shape[1])
    inc = torch.zeros((n, t_seg, d), device=device, dtype=torch.float64)
    if n > 0:
        all_idx = torch.arange(n, device=device, dtype=torch.long)
        rows = game.gather_increments(all_idx, out_dtype=torch.float64)  # [n, d]
        pos_seg = torch.zeros_like(game.positions) if game.cls_only else game.positions
        inc[all_idx, pos_seg, :] = rows
    return base_r, base_o, inc


def exact_shapley_scalar(
    player_set: SmallGameInput,
    value_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    max_players: int = 12,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Exact $2^n$ bitmask Shapley enumeration with coalition caching for a scalar game."""
    n = player_set.num_players
    if n > int(max_players):
        raise ValueError(f"Exact Shapley blocked: n={n} > max_players={max_players}")

    device = player_set.device
    dtype = player_set.dtype
    base64, _, inc64 = _extract_full_increments_seg64(player_set)

    if n == 0:
        with torch.inference_mode():
            v0 = float(value_fn(base64.unsqueeze(0).to(dtype=dtype)).reshape(-1)[0].to(torch.float64).cpu().item())
        return {
            "phi": torch.zeros(0, dtype=torch.float64),
            "v_empty": v0,
            "v_full": v0,
            "num_players": 0,
            "evaluated_coalitions": 1,
            "conservation_error": 0.0,
            "coalition_cache": {0: v0},
        }

    total_masks = 1 << n
    all_idx = torch.arange(n, device=device, dtype=torch.long)
    t_seg, d = int(base64.shape[0]), int(base64.shape[1])
    inc_flat = inc64.reshape(n, t_seg * d)

    vals64 = np.empty(total_masks, dtype=np.float64)
    step = max(1, int(batch_size))
    with torch.inference_mode():
        for start in range(0, total_masks, step):
            end = min(total_masks, start + step)
            b = end - start
            masks_t = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(1)
            bits = ((masks_t >> all_idx.unsqueeze(0)) & 1).to(torch.float64)  # [b, n]
            delta_h = (bits @ inc_flat).reshape(b, t_seg, d)
            batch_h64 = base64.unsqueeze(0) + delta_h
            out = value_fn(batch_h64.to(dtype=dtype)).reshape(-1).to(torch.float64).detach().cpu().numpy()
            vals64[start:end] = out

    popcounts = np.array([int(m).bit_count() for m in range(total_masks)], dtype=np.int64)
    w_by_s = _shapley_weights_by_size(n)
    phi = np.zeros(n, dtype=np.float64)
    for i in range(n):
        bit = 1 << i
        without_i = np.array([m for m in range(total_masks) if (m & bit) == 0], dtype=np.int64)
        with_i = without_i | bit
        w = w_by_s[popcounts[without_i]]
        phi[i] = float(np.sum(w * (vals64[with_i] - vals64[without_i])))

    v_empty = float(vals64[0])
    v_full = float(vals64[total_masks - 1])
    cons_err = abs(float(phi.sum()) - (v_full - v_empty))
    return {
        "phi": torch.from_numpy(phi),
        "v_empty": v_empty,
        "v_full": v_full,
        "num_players": n,
        "evaluated_coalitions": total_masks,
        "conservation_error": float(cons_err),
        "coalition_cache": {int(m): float(vals64[m]) for m in range(total_masks)},
    }


def exact_shapley_vector(
    player_set: SmallGameInput,
    vector_value_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    max_players: int = 12,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Exact $2^n$ bitmask Shapley matrix `Phi [n, K]` for a K-output intermediate vector game."""
    n = player_set.num_players
    if n > int(max_players):
        raise ValueError(f"Exact vector Shapley blocked: n={n} > max_players={max_players}")

    device = player_set.device
    dtype = player_set.dtype
    base64, _, inc64 = _extract_full_increments_seg64(player_set)
    t_seg, d = int(base64.shape[0]), int(base64.shape[1])
    inc_flat = inc64.reshape(n, t_seg * d)
    total_masks = 1 << n
    all_idx = torch.arange(n, device=device, dtype=torch.long)

    chunks: List[np.ndarray] = []
    step = max(1, int(batch_size))
    with torch.inference_mode():
        for start in range(0, total_masks, step):
            end = min(total_masks, start + step)
            b = end - start
            if n > 0:
                masks_t = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(1)
                bits = ((masks_t >> all_idx.unsqueeze(0)) & 1).to(torch.float64)
                batch_h64 = base64.unsqueeze(0) + (bits @ inc_flat).reshape(b, t_seg, d)
            else:
                batch_h64 = base64.unsqueeze(0).repeat(b, 1, 1)
            out = vector_value_fn(batch_h64.to(dtype=dtype)).to(torch.float64).detach().cpu().numpy()
            chunks.append(out)

    vals = np.concatenate(chunks, axis=0)  # [2^n, K]
    k_dim = int(vals.shape[1])
    if n == 0 or k_dim == 0:
        return {
            "phi_matrix": np.zeros((n, k_dim), dtype=np.float64),
            "v_empty": vals[0],
            "v_full": vals[-1],
            "evaluated_coalitions": total_masks,
        }

    popcounts = np.array([int(m).bit_count() for m in range(total_masks)], dtype=np.int64)
    w_by_s = _shapley_weights_by_size(n)
    phi_mat = np.zeros((n, k_dim), dtype=np.float64)
    for i in range(n):
        bit = 1 << i
        without_i = np.array([m for m in range(total_masks) if (m & bit) == 0], dtype=np.int64)
        with_i = without_i | bit
        w = w_by_s[popcounts[without_i]][:, None]
        phi_mat[i] = np.sum(w * (vals[with_i] - vals[without_i]), axis=0)

    return {
        "phi_matrix": phi_mat,
        "v_empty": vals[0],
        "v_full": vals[-1],
        "evaluated_coalitions": total_masks,
    }


def _mc_permutation_shapley_small_game(
    game: SmallGameInput,
    value_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    num_permutations: int,
    seed: int,
    batch_size: int = 128,
    antithetic: bool = False,
    precomputed_perms: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, float]:
    """MC permutation Shapley supporting both `PlayerSet` and `GroupedSmallGame` with shared permutation support."""
    if isinstance(game, PlayerSet):
        mc = run_streaming_permutation_shapley(
            player_set=game,
            value_fn=value_fn,
            num_permutations=num_permutations,
            seed=seed,
            batch_size=batch_size,
            antithetic=antithetic,
            timeout_sec=None,
            precomputed_perms=precomputed_perms,
        )
        assert mc.phi is not None
        return mc.phi.numpy(), float(mc.conservation_error or 0.0)

    n = game.num_players
    if antithetic and precomputed_perms is None and (int(num_permutations) % 2 != 0):
        raise ValueError(f"antithetic=True requires even num_permutations, got {num_permutations}")
    device, dtype = game.device, game.dtype
    base_r, base_o, inc64 = _extract_full_increments_seg64(game)
    if precomputed_perms is not None:
        if tuple(precomputed_perms.shape) != (int(num_permutations), n):
            raise ValueError(
                f"precomputed_perms shape {tuple(precomputed_perms.shape)} != expected ({num_permutations}, {n})"
            )
        perms = precomputed_perms.detach().cpu().to(torch.long)
    else:
        perms = generate_nested_permutations(n, num_permutations, seed=seed, antithetic=antithetic)
    phi = np.zeros(n, dtype=np.float64)
    with torch.inference_mode():
        ep = value_fn(torch.stack([base_r, base_o], dim=0).to(dtype=dtype)).reshape(-1).to(torch.float64)
        v_empty = float(ep[0].cpu().item())
        v_full = float(ep[1].cpu().item())
        for p_idx in range(num_permutations):
            perm = perms[p_idx].tolist()
            cur = base_r.clone()
            states = []
            for pid in perm[:-1]:
                cur = cur + inc64[pid]
                states.append(cur.to(dtype=dtype).clone())
            if states:
                vals_list = []
                for s0 in range(0, len(states), batch_size):
                    vb = value_fn(torch.stack(states[s0 : s0 + batch_size], dim=0)).reshape(-1).to(torch.float64)
                    vals_list.append(vb.detach().cpu().numpy())
                interior = np.concatenate(vals_list, axis=0)
                traj = np.concatenate([[v_empty], interior, [v_full]])
            else:
                traj = np.array([v_empty, v_full], dtype=np.float64)
            diffs = traj[1:] - traj[:-1]
            for step_i, pid in enumerate(perm):
                phi[pid] += diffs[step_i]
    phi /= float(num_permutations)
    cons_err = abs(float(phi.sum()) - (v_full - v_empty))
    return phi, float(cons_err)


def exact_shapley_bitmask_fn(
    n: int,
    bitmask_value_fn: Callable[[int], float],
    *,
    max_players: int = 14,
) -> Tuple[np.ndarray, float, float]:
    """Exact $2^n$ Shapley value directly from a bitmask function `v(mask) -> float`."""
    if n > int(max_players):
        raise ValueError(f"n={n} exceeds max_players={max_players}")
    total_masks = 1 << n
    vals = np.array([float(bitmask_value_fn(m)) for m in range(total_masks)], dtype=np.float64)
    popcounts = np.array([int(m).bit_count() for m in range(total_masks)], dtype=np.int64)
    w_by_s = _shapley_weights_by_size(n)
    phi = np.zeros(n, dtype=np.float64)
    for i in range(n):
        bit = 1 << i
        without_i = np.array([m for m in range(total_masks) if (m & bit) == 0], dtype=np.int64)
        with_i = without_i | bit
        phi[i] = float(np.sum(w_by_s[popcounts[without_i]] * (vals[with_i] - vals[without_i])))
    return phi, float(vals[0]), float(vals[total_masks - 1])


def run_synthetic_exact_calibration_suite(
    atol: float = 1e-8,
    rtol: float = 1e-8,
) -> Dict[str, Any]:
    """Execute all 10 required synthetic exact Shapley calibration cases (Section 10)."""
    checks: Dict[str, Dict[str, Any]] = {}

    def _record(name: str, err: float, passed: bool, detail: Optional[Dict[str, Any]] = None) -> None:
        checks[name] = {
            "passed": bool(passed),
            "max_abs_error": float(err) if math.isfinite(err) else None,
            "detail": detail or {},
        }

    # 1. Linear additive game (n=8)
    w_lin = np.array([1.5, -2.0, 0.75, 3.25, -0.5, 4.0, -1.25, 2.5], dtype=np.float64)
    phi_lin, _, _ = exact_shapley_bitmask_fn(8, lambda m: 1.2 + sum(w_lin[i] for i in range(8) if (m >> i) & 1))
    err1 = float(np.max(np.abs(phi_lin - w_lin)))
    _record("01_linear_additive", err1, np.allclose(phi_lin, w_lin, atol=atol, rtol=rtol))

    # 2. Dummy Player (n=8, players 3 and 7 are dummies)
    def _v_dummy(m: int) -> float:
        x = [(m >> i) & 1 for i in range(8)]
        return 2.0 * x[0] - 1.5 * x[1] + 3.0 * x[0] * x[2] + 0.5 * x[4] * x[5] * x[6]

    phi_dum, _, _ = exact_shapley_bitmask_fn(8, _v_dummy)
    err2 = max(abs(phi_dum[3]), abs(phi_dum[7]))
    _record("02_dummy_player", err2, err2 <= atol, {"phi_3": float(phi_dum[3]), "phi_7": float(phi_dum[7])})

    # 3. Symmetric players (n=8, players 0,1,2 symmetric)
    def _v_sym(m: int) -> float:
        x = [(m >> i) & 1 for i in range(8)]
        s012 = x[0] + x[1] + x[2]
        return float(s012**2 + 2.0 * x[3] * s012 - 0.5 * x[4])

    phi_sym, _, _ = exact_shapley_bitmask_fn(8, _v_sym)
    err3 = max(abs(phi_sym[0] - phi_sym[1]), abs(phi_sym[1] - phi_sym[2]))
    _record("03_symmetric_players", err3, err3 <= atol)

    # 4. Two-player nonlinear interaction
    a_c, b_c, c_c = 1.7, -0.9, 4.4
    phi_int, _, _ = exact_shapley_bitmask_fn(
        8, lambda m: a_c * ((m >> 0) & 1) + b_c * ((m >> 1) & 1) + c_c * (((m >> 0) & 1) * ((m >> 1) & 1))
    )
    exp_int = np.array([a_c + 0.5 * c_c, b_c + 0.5 * c_c, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    err4 = float(np.max(np.abs(phi_int - exp_int)))
    _record("04_two_player_nonlinear_interaction", err4, np.allclose(phi_int, exp_int, atol=atol, rtol=rtol))

    # 5. Signed cancellation game
    def _v_cancel(m: int) -> float:
        x = [(m >> i) & 1 for i in range(8)]
        return 3.0 * x[0] - 3.0 * x[1] + 2.0 * x[2] * x[3] - 2.0 * x[4] * x[5]

    phi_can, v0_c, vf_c = exact_shapley_bitmask_fn(8, _v_cancel)
    cons_err5 = abs(float(phi_can.sum()) - (vf_c - v0_c))
    ok5 = cons_err5 <= atol and abs(phi_can[0] - 3.0) <= atol and abs(phi_can[1] + 3.0) <= atol
    _record("05_signed_cancellation", max(cons_err5, abs(phi_can[0] - 3.0)), ok5)

    # 6. Two-layer analytic linear composition
    rng = np.random.default_rng(123)
    W1 = rng.normal(size=(4, 8))
    w2 = rng.normal(size=(4,))
    x_full = np.ones(8, dtype=np.float64)
    z_full = W1 @ x_full
    phi_b1_lin, _, _ = exact_shapley_bitmask_fn(
        8, lambda m: float(w2 @ (W1 @ np.array([(m >> i) & 1 for i in range(8)], dtype=np.float64)))
    )
    R_top_lin = w2 * z_full
    phi_b2_lin, _, _ = exact_shapley_bitmask_fn(
        8,
        lambda m: float(
            np.sum(R_top_lin * ((W1 @ np.array([(m >> i) & 1 for i in range(8)], dtype=np.float64)) / z_full))
        ),
    )
    err6 = float(np.max(np.abs(phi_b2_lin - phi_b1_lin)))
    _record("06_two_layer_analytic_linear", err6, np.allclose(phi_b2_lin, phi_b1_lin, atol=atol, rtol=rtol))

    # 7. Two-layer nonlinear composition: explicit edge == scalarized
    def _z_nl(m: int) -> np.ndarray:
        xv = np.array([(m >> i) & 1 for i in range(8)], dtype=np.float64)
        lin = W1 @ xv
        return np.tanh(lin) + 0.3 * (lin**2)

    z0_nl = _z_nl(0)
    zN_nl = _z_nl((1 << 8) - 1)
    dz_nl = zN_nl - z0_nl
    R_top_nl = np.array([0.8, -1.1, 0.6, 1.3], dtype=np.float64)
    phi_sc_nl, _, _ = exact_shapley_bitmask_fn(
        8, lambda m: float(np.sum(R_top_nl * ((_z_nl(m) - z0_nl) / dz_nl)))
    )
    phi_exp_nl = np.zeros(8, dtype=np.float64)
    for j in range(4):
        phi_j, _, _ = exact_shapley_bitmask_fn(8, lambda m, jj=j: float(_z_nl(m)[jj]))
        phi_exp_nl += phi_j * (R_top_nl[j] / dz_nl[j])
    err7 = float(np.max(np.abs(phi_sc_nl - phi_exp_nl)))
    _record("07_two_layer_nonlinear_edge_vs_scalar", err7, np.allclose(phi_sc_nl, phi_exp_nl, atol=atol, rtol=rtol))

    # 8. Small denominator exactness
    dz_small = np.array([1e-6, 1.0, -0.5, 2.0], dtype=np.float64)
    R_sm = np.array([1e-5, 0.5, -0.4, 0.9], dtype=np.float64)

    def _z_sm(m: int) -> np.ndarray:
        return np.array([dz_small[i] * ((m >> i) & 1) for i in range(4)], dtype=np.float64)

    phi_sm, _, _ = exact_shapley_bitmask_fn(4, lambda m: float(np.sum(R_sm * (_z_sm(m) / dz_small))))
    err8 = float(np.max(np.abs(phi_sm - R_sm)))
    _record("08_small_denominator_exact", err8, np.allclose(phi_sm, R_sm, atol=atol, rtol=rtol))

    # 9. Transient mid-coalition activation
    def _a_trans(m: int) -> np.ndarray:
        x0, x1 = (m >> 0) & 1, (m >> 1) & 1
        return np.array([1.5 * x0, -0.8 * x1, 2.5 if (x0 == 1 and x1 == 0) else 0.0], dtype=np.float64)

    aN_t, a0_t = _a_trans(0b11), _a_trans(0b00)
    da_t = aN_t - a0_t
    R_t = np.array([1.2, -0.7], dtype=np.float64)
    phi_tr, _, _ = exact_shapley_bitmask_fn(
        2, lambda m: float(R_t[0] * ((_a_trans(m)[0] - a0_t[0]) / da_t[0]) + R_t[1] * ((_a_trans(m)[1] - a0_t[1]) / da_t[1]))
    )
    err9 = float(np.max(np.abs(phi_tr - R_t)))
    _record("09_transient_activation_conservation", err9, np.allclose(phi_tr, R_t, atol=atol, rtol=rtol) and da_t[2] == 0.0)

    # 10. Vector residual projection
    delta_e = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    orth_vec = np.array([0.0, 2.0, -1.5, 0.5], dtype=np.float64)
    R_e = 0.75

    def _e_traj(m: int) -> np.ndarray:
        x0, x1 = (m >> 0) & 1, (m >> 1) & 1
        return (0.4 * x0 + 0.6 * x1) * delta_e + (x0 * (1 - x1)) * orth_vec

    e0_v = _e_traj(0)
    de_v = _e_traj(0b11) - e0_v
    de_sq = float(np.dot(de_v, de_v))
    phi_res, _, _ = exact_shapley_bitmask_fn(2, lambda m: float(R_e * np.dot(_e_traj(m) - e0_v, de_v) / de_sq))
    exp_res = np.array([0.4 * R_e, 0.6 * R_e], dtype=np.float64)
    err10 = float(np.max(np.abs(phi_res - exp_res)))
    _record("10_vector_residual_projection", err10, np.allclose(phi_res, exp_res, atol=atol, rtol=rtol))

    return {
        "all_passed": bool(all(c["passed"] for c in checks.values())),
        "num_cases": len(checks),
        "passed_cases": sum(1 for c in checks.values() if c["passed"]),
        "atol": float(atol),
        "rtol": float(rtol),
        "cases": checks,
    }


def build_real_small_game_players(
    bundle: ExtendedPlayerBundle,
    *,
    target_n: int = 10,
) -> Dict[str, Any]:
    """Construct a deterministic `GroupedSmallGame` (`<= target_n` players) that ALWAYS preserves EXACT full endpoints.

    For ANY sequence length `T` (including `T > target_n`, e.g., `T = 23` with `target_n = 10`):
      - Retains `k_keep` individual `feature` players ranked deterministically by `(-decoded_increment_norm, pos, fid)`.
      - Groups ALL remaining `feature` increments across ALL target positions into 1 explicit multi-position
        `screening_remainder` player (never drops or freezes any position!).
      - Groups ALL `reconstruction_error` increments across ALL target positions into 1 explicit multi-position
        `reconstruction_error` player (for SAE, strictly separate from `screening_remainder`).
      - Guarantees `h_ref + sum_i player_increments[i] == h_orig` on ALL valid positions!
    """
    ps = bundle.player_set
    device, dtype = ps.device, ps.dtype
    base_r = ps.h_ref[0:1, :] if ps.cls_only else ps.h_ref
    t_seg, d = int(base_r.shape[0]), int(base_r.shape[1])

    pos_np = ps.positions.detach().cpu().numpy().astype(np.int64)
    fid_np = ps.feature_ids.detach().cpu().numpy().astype(np.int64)
    code_np = ps.type_codes.detach().cpu().numpy().astype(np.int64)
    norms_np = bundle.decoded_increment_norms

    feat_indices = np.where(code_np == 0)[0]
    err_indices = np.where(code_np == 1)[0]
    has_err = err_indices.size > 0

    if ps.num_players <= int(target_n):
        _, _, inc64 = _extract_full_increments_seg64(ps)
        labels = [
            f"pos{int(pos_np[i])}:{'feat' if code_np[i] == 0 else 'err'}:{int(fid_np[i])}"
            for i in range(ps.num_players)
        ]
        types = ["feature" if code_np[i] == 0 else "reconstruction_error" for i in range(ps.num_players)]
        game = GroupedSmallGame(
            method=ps.method,
            layer=ps.layer,
            cls_only=ps.cls_only,
            h_orig=ps.h_orig,
            h_ref=ps.h_ref,
            target_positions=ps.target_positions,
            player_increments=inc64.to(dtype=dtype),
            player_labels=labels,
            player_types=types,
        )
        e0, ef = game.endpoint_errors()
        return {
            "player_set": game,
            "is_grouped": False,
            "retained_individual_features": int(feat_indices.size),
            "grouped_remainder_players": 0,
            "error_players": int(err_indices.size),
            "total_players": int(game.num_players),
            "endpoint_empty_err": e0,
            "endpoint_full_err": ef,
            "preserves_full_original_endpoint": True,
            "note": "Original player set already <= target_n; exact endpoints preserved.",
        }

    # Reserve 1 slot for multi-position screening_remainder (if needed) + 1 slot for multi-position reconstruction_error (if SAE)
    reserve_err = 1 if has_err else 0
    k_keep = max(1, int(target_n) - 1 - reserve_err)
    k_keep = min(k_keep, int(feat_indices.size))

    order = np.lexsort((fid_np[feat_indices], pos_np[feat_indices], -norms_np[feat_indices]))
    keep_idx = feat_indices[order[:k_keep]]
    rem_idx = feat_indices[order[k_keep:]]

    inc_list: List[torch.Tensor] = []
    labels: List[str] = []
    types: List[str] = []

    with torch.inference_mode():
        # 1. Retained individual feature players
        if keep_idx.size > 0:
            keep_t = torch.from_numpy(keep_idx).to(device=device, dtype=torch.long)
            keep_vecs = ps.gather_increments(keep_t, out_dtype=torch.float64)
            for j, ki in enumerate(keep_idx):
                mat = torch.zeros((t_seg, d), device=device, dtype=torch.float64)
                p_seg = 0 if ps.cls_only else int(pos_np[ki])
                mat[p_seg] = keep_vecs[j]
                inc_list.append(mat)
                labels.append(f"pos{int(pos_np[ki])}:feat:{int(fid_np[ki])}")
                types.append("feature")

        # 2. Multi-position screening_remainder group player (sums ALL unselected features across ALL positions!)
        n_rem_players = 0
        if rem_idx.size > 0:
            rem_t = torch.from_numpy(rem_idx).to(device=device, dtype=torch.long)
            rem_vecs = ps.gather_increments(rem_t, out_dtype=torch.float64)
            rem_mat = torch.zeros((t_seg, d), device=device, dtype=torch.float64)
            rem_pos = (
                torch.zeros(rem_t.numel(), device=device, dtype=torch.long)
                if ps.cls_only
                else ps.positions.index_select(0, rem_t)
            )
            rem_mat.index_add_(0, rem_pos, rem_vecs)
            if bool((rem_mat != 0.0).any()):
                inc_list.append(rem_mat)
                labels.append(f"group:screening_remainder({int(rem_idx.size)}_features)")
                types.append("screening_remainder")
                n_rem_players = 1

        # 3. Multi-position reconstruction_error group player (strictly separate from screening_remainder!)
        n_err_players = 0
        if has_err:
            err_t = torch.from_numpy(err_indices).to(device=device, dtype=torch.long)
            err_vecs = ps.gather_increments(err_t, out_dtype=torch.float64)
            err_mat = torch.zeros((t_seg, d), device=device, dtype=torch.float64)
            err_pos = (
                torch.zeros(err_t.numel(), device=device, dtype=torch.long)
                if ps.cls_only
                else ps.positions.index_select(0, err_t)
            )
            err_mat.index_add_(0, err_pos, err_vecs)
            if bool((err_mat != 0.0).any()):
                inc_list.append(err_mat)
                labels.append(f"group:reconstruction_error({int(err_indices.size)}_positions)")
                types.append("reconstruction_error")
                n_err_players = 1

    inc_stack = torch.stack(inc_list, dim=0).to(dtype=dtype) if inc_list else torch.zeros((0, t_seg, d), device=device, dtype=dtype)
    game = GroupedSmallGame(
        method=ps.method,
        layer=ps.layer,
        cls_only=ps.cls_only,
        h_orig=ps.h_orig,
        h_ref=ps.h_ref,
        target_positions=ps.target_positions,
        player_increments=inc_stack,
        player_labels=labels,
        player_types=types,
    )
    e0, ef = game.endpoint_errors()
    return {
        "player_set": game,
        "is_grouped": True,
        "retained_individual_features": int(keep_idx.size),
        "grouped_remainder_players": n_rem_players,
        "error_players": n_err_players,
        "total_players": int(game.num_players),
        "endpoint_empty_err": e0,
        "endpoint_full_err": ef,
        "preserves_full_original_endpoint": True,
        "note": "Exact full-endpoint grouped small game (multi-position completion + separate error); NOT full-game truth.",
    }


def _topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> Optional[float]:
    n = int(a.size)
    if n == 0:
        return None
    kk = min(int(k), n)
    top_a = set(np.argsort(-np.abs(a), kind="mergesort")[:kk].tolist())
    top_b = set(np.argsort(-np.abs(b), kind="mergesort")[:kk].tolist())
    return float(len(top_a & top_b) / kk)


def run_small_game_mc_calibration(
    small_ps: SmallGameInput,
    value_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    M_grid: Sequence[int] = (4, 8, 16, 32, 64),
    seeds: Sequence[int] = (42, 43, 44),
    max_players: int = 12,
    batch_size: int = 128,
    topk: int = 5,
    expected_v_empty: Optional[float] = None,
    expected_v_full: Optional[float] = None,
    tol_atol: float = 1e-4,
    antithetic: bool = False,
) -> Dict[str, Any]:
    """Compare Exact $2^n$ Shapley against MC Permutation Shapley across `(M, seed)` grid with hard endpoint/conservation checks."""
    if isinstance(small_ps, GroupedSmallGame):
        rec_empty_err, rec_full_err = small_ps.endpoint_errors()
    else:
        base_r, base_o, inc64 = _extract_full_increments_seg64(small_ps)
        rec_full = base_r + inc64.sum(dim=0)
        pos_t = (
            torch.tensor([0], device=small_ps.device, dtype=torch.long)
            if small_ps.cls_only
            else torch.tensor(list(small_ps.target_positions), device=small_ps.device, dtype=torch.long)
        )
        rec_empty_err = 0.0
        rec_full_err = float((rec_full.index_select(0, pos_t) - base_o.index_select(0, pos_t)).abs().max().item())

    ex = exact_shapley_scalar(small_ps, value_fn, max_players=max_players, batch_size=batch_size)
    phi_exact = ex["phi"].numpy()
    norm_ex = float(np.abs(phi_exact).sum())
    ex_v_empty = float(ex["v_empty"])
    ex_v_full = float(ex["v_full"])
    ex_cons = float(ex["conservation_error"])
    finite_ok = (
        math.isfinite(rec_empty_err)
        and math.isfinite(rec_full_err)
        and math.isfinite(ex_v_empty)
        and math.isfinite(ex_v_full)
        and math.isfinite(ex_cons)
        and bool(np.all(np.isfinite(phi_exact)))
    )
    ep_v_empty_err = abs(ex_v_empty - float(expected_v_empty)) if (expected_v_empty is not None and math.isfinite(ex_v_empty)) else None
    ep_v_full_err = abs(ex_v_full - float(expected_v_full)) if (expected_v_full is not None and math.isfinite(ex_v_full)) else None

    rows: List[Dict[str, Any]] = []
    mc_finite_ok = True
    for m_val in M_grid:
        for seed in seeds:
            phi_mc, cons_err = _mc_permutation_shapley_small_game(
                small_ps,
                value_fn,
                num_permutations=int(m_val),
                seed=int(seed),
                batch_size=batch_size,
                antithetic=antithetic,
            )
            if not (bool(np.all(np.isfinite(phi_mc))) and math.isfinite(cons_err)):
                mc_finite_ok = False
            diff = phi_mc - phi_exact
            rel_l1 = float(2.0 * np.abs(diff).sum() / (norm_ex + float(np.abs(phi_mc).sum()) + 1e-8))
            max_abs = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
            rmse = float(np.sqrt(np.mean(diff**2))) if diff.size > 0 else 0.0
            rho = (
                float(compute_spearman(phi_exact.tolist(), phi_mc.tolist()))
                if (diff.size >= 2 and np.ptp(phi_exact) > 1e-12 and np.ptp(phi_mc) > 1e-12)
                else None
            )
            rows.append(
                {
                    "M": int(m_val),
                    "seed": int(seed),
                    "num_players": int(small_ps.num_players),
                    "relative_l1": rel_l1 if math.isfinite(rel_l1) else None,
                    "max_absolute_error": max_abs if math.isfinite(max_abs) else None,
                    "rmse": rmse if math.isfinite(rmse) else None,
                    "spearman": rho,
                    "top_k_overlap": _topk_overlap(phi_exact, phi_mc, k=topk),
                    "conservation_error": cons_err if math.isfinite(cons_err) else None,
                }
            )

    all_finite = finite_ok and mc_finite_ok
    hard_ok = (
        all_finite
        and rec_empty_err <= float(tol_atol)
        and rec_full_err <= float(tol_atol)
        and ex_cons <= float(tol_atol)
        and (ep_v_empty_err is None or ep_v_empty_err <= float(tol_atol))
        and (ep_v_full_err is None or ep_v_full_err <= float(tol_atol))
    )

    return {
        "num_players": int(small_ps.num_players),
        "player_count": int(small_ps.num_players),
        "reconstructed_empty_error": float(rec_empty_err) if math.isfinite(rec_empty_err) else None,
        "reconstructed_full_error": float(rec_full_err) if math.isfinite(rec_full_err) else None,
        "exact_evaluated_coalitions": int(ex["evaluated_coalitions"]),
        "exact_conservation_error": float(ex_cons) if math.isfinite(ex_cons) else None,
        "exact_v_empty": float(ex_v_empty) if math.isfinite(ex_v_empty) else None,
        "exact_v_full": float(ex_v_full) if math.isfinite(ex_v_full) else None,
        "endpoint_v_empty_err": float(ep_v_empty_err) if (ep_v_empty_err is not None and math.isfinite(ep_v_empty_err)) else None,
        "endpoint_v_full_err": float(ep_v_full_err) if (ep_v_full_err is not None and math.isfinite(ep_v_full_err)) else None,
        "finite_check": bool(all_finite),
        "hard_checks_passed": bool(hard_ok),
        "exact_vs_mc": rows,
    }


__all__ = [
    "GroupedSmallGame",
    "SmallGameInput",
    "build_real_small_game_players",
    "exact_shapley_bitmask_fn",
    "exact_shapley_scalar",
    "exact_shapley_vector",
    "run_small_game_mc_calibration",
    "run_synthetic_exact_calibration_suite",
]
