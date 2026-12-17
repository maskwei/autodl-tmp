"""Exact bitmask Shapley enumeration and low-overhead GPU-chunked Permutation Shapley estimator.

Key guarantees:
  1. Never materializes `[num_coalitions, T, dict_size]` or `[num_players, T, d]`.
  2. Fair, symmetric GPU coalition construction for both `Dense_Full` and `SAE_Full`:
       - `Dense_Full` (`dense_coord_pure`) scatters scalar coordinate deltas directly into the
         chunk workspace `[b, T_seg, d]` with zero Python booleans, zero `torch.nonzero`, and
         zero intermediate `[b, d]` allocation.
       - `SAE_Full`, `SAE_Top32`, and `Dense_Top32` (`dense_vectors`) use a single `index_select`.
  3. Uses an $O(\\log_2 b)$ elementwise doubling prefix scan (`deterministic_prefix_sum`) instead
     of CUDA floating-point `torch.cumsum`, guaranteeing 100% compatibility with
     `torch.use_deterministic_algorithms(True)` across all PyTorch/CUDA versions.
  4. Accumulates chunk marginal contributions on-device (`perm_marginals_dev`) and measures GPU
     sub-stage durations via asynchronous CUDA Events (queried once at permutation completion),
     eliminating per-chunk CPU/GPU synchronizations that would disproportionately penalize
     larger-player baselines.
  5. Separates mathematical completeness (`is_complete_estimate`) from budget compliance
     (`within_time_budget` / `is_on_time_complete`) using total elapsed wall-clock time
     (including preprocessing), with an injectable `clock_fn` for deterministic boundary tests.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .representations import PlayerSet

BatchValueFn = Callable[[torch.Tensor], torch.Tensor]
ClockFn = Callable[[], float]


@dataclass
class ExactShapleyResult:
    """Output of exact $2^n$ bitmask Shapley value enumeration."""

    phi: torch.Tensor                  # [n] float64 on CPU
    v_empty: float
    v_full: float
    num_players: int
    evaluated_coalitions: int
    conservation_error: float
    coalition_cache: Dict[int, float]


@dataclass
class PermutationShapleyResult:
    """Output of GPU-chunked Permutation Shapley estimation."""

    phi: Optional[torch.Tensor]        # [n] float64 on CPU if completed_permutations >= 1, else None
    phi_std_error: Optional[torch.Tensor]
    v_empty: float
    v_full: float
    num_players: int
    requested_permutations: int
    completed_permutations: int
    completed_permutations_within_budget: int
    aborted_perm_prefix_length: int    # interior states evaluated in an aborted permutation (0 if none)
    is_complete_estimate: bool         # completed_permutations == requested_permutations
    within_time_budget: bool           # total elapsed <= per_sample_timeout_sec (when set)
    is_on_time_complete: bool          # is_complete_estimate and within_time_budget
    completion_status: str             # 'completed_on_time', 'completed_over_budget', 'timeout_partial', 'over_budget_zero_perm', 'oom_failed'
    timeout_status: bool
    oom_status: bool
    oom_retry_count: int
    initial_batch_size: int
    effective_batch_size: int
    theoretical_coalition_space_size: Optional[int]  # 2^n if n <= 60 else None
    theoretical_coalition_space_log2: float          # n
    coalition_state_count: int                       # M_done * (n + 1) trajectory states for completed perms
    shared_endpoint_coalition_upper_bound: int       # 2 + M_done * max(0, n - 1) + aborted_prefix (1 when n == 0)
    completed_perms_unique_coalition_count: Optional[int]
    exact_unique_coalition_count: Optional[int]      # exact unique logical subsets across ALL evaluated states (incl. aborted prefix)
    unique_coalition_count: int                      # exact if available else upper bound
    unique_coalition_is_exact: bool
    unique_coalition_scope: str                      # 'all_evaluated_including_aborted_prefix' or 'upper_bound_including_aborted_prefix'
    physical_forward_states: int                     # actual physical rows fed into value_fn
    evaluated_coalition_count: int                   # alias of physical_forward_states for backward compatibility
    actual_forward_batches: int
    shapley_sum: Optional[float]
    conservation_error: Optional[float]
    max_perm_telescoping_error: float
    coalition_construction_time: float               # CUDA Event GPU time (or CPU time on CPU)
    local_forward_time: float                        # CUDA Event GPU time (or CPU time on CPU)
    gpu_aggregation_time: float                      # CUDA Event GPU scatter/diff time
    host_reduction_time: float                       # Post-sync CPU reduction/Welford time (excludes GPU wait)
    aggregation_time: float                          # gpu_aggregation_time + host_reduction_time (non-overlapping with sync_wait)
    sync_wait_time: float                            # Host time waiting in cuda.synchronize() (overlaps GPU events)
    per_permutation_sums: List[float]


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def deterministic_prefix_sum(x: torch.Tensor) -> torch.Tensor:
    """Compute exact prefix sum along `dim=0` via $O(\\log_2 B)$ elementwise doubling additions.

    Unlike `torch.cumsum` on floating-point CUDA tensors, slice views + elementwise `+` + `torch.cat`
    are strictly deterministic under `torch.use_deterministic_algorithms(True)` across all PyTorch
    and CUDA versions.
    """
    b = int(x.shape[0])
    if b <= 1:
        return x.clone()
    out = x.clone()
    shift = 1
    while shift < b:
        out = torch.cat([out[:shift], out[shift:] + out[:-shift]], dim=0)
        shift <<= 1
    return out


def generate_nested_permutations(
    num_players: int,
    num_permutations: int,
    seed: int = 42,
    antithetic: bool = False,
) -> torch.Tensor:
    """Generate `[M, n]` permutations on CPU with nested prefixes across `M in {4, 8, 16, 32, 64}`."""
    n = int(num_players)
    m = int(num_permutations)
    if n < 0 or m < 1:
        raise ValueError(f"Invalid (num_players={n}, num_permutations={m})")
    if n == 0:
        return torch.zeros((m, 0), dtype=torch.long)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    rows: List[torch.Tensor] = []
    if not antithetic:
        for _ in range(m):
            rows.append(torch.randperm(n, generator=gen, dtype=torch.long))
    else:
        while len(rows) < m:
            p = torch.randperm(n, generator=gen, dtype=torch.long)
            rows.append(p)
            if len(rows) < m:
                rows.append(torch.flip(p, dims=[0]))
    return torch.stack(rows, dim=0)


def compute_exact_unique_coalitions(
    perms_cpu: torch.Tensor,
    completed_permutations: int,
    max_exact_players: int = 512,
    aborted_perm: Optional[torch.Tensor] = None,
    aborted_prefix_len: int = 0,
) -> Optional[int]:
    """Count exact unique coalition subsets visited across completed perms plus any aborted prefix."""
    n = int(perms_cpu.shape[1]) if perms_cpu.ndim == 2 else 0
    if n == 0:
        return 1
    if n == 1:
        return 2
    if n > int(max_exact_players):
        return None
    if completed_permutations <= 0 and aborted_prefix_len <= 0:
        # Only shared endpoints {empty, full} were evaluated
        return 2

    full_mask = (1 << n) - 1
    visited = {0, full_mask}
    if completed_permutations > 0:
        perms_list = perms_cpu[:completed_permutations].tolist()
        for row in perms_list:
            mask = 0
            # Only steps 0 .. n-2 are interior; step n-1 reaches full_mask already in visited
            for p_i in row[:-1]:
                mask |= 1 << int(p_i)
                visited.add(mask)
    if aborted_perm is not None and aborted_prefix_len > 0:
        mask = 0
        ab_list = aborted_perm.tolist()[: min(int(aborted_prefix_len), max(0, n - 1))]
        for p_i in ab_list:
            mask |= 1 << int(p_i)
            visited.add(mask)
    return len(visited)


def exact_shapley(
    player_set: PlayerSet,
    value_fn: BatchValueFn,
    max_players: int = 14,
    batch_size: int = 128,
) -> ExactShapleyResult:
    """Compute exact Shapley values via $2^n$ bitmask coalition enumeration and caching."""
    n = player_set.num_players
    if n > int(max_players):
        raise ValueError(
            f"Exact Shapley enumeration blocked: num_players={n} exceeds safety cap max_players={max_players}"
        )
    device = player_set.device
    dtype = player_set.dtype

    if n == 0:
        base_in = (
            player_set.h_ref[0:1, :].unsqueeze(0)
            if player_set.cls_only
            else player_set.h_ref.unsqueeze(0)
        )
        with torch.no_grad():
            v0 = float(value_fn(base_in).reshape(-1)[0].to(torch.float64).cpu().item())
        return ExactShapleyResult(
            phi=torch.zeros(0, dtype=torch.float64),
            v_empty=v0,
            v_full=v0,
            num_players=0,
            evaluated_coalitions=1,
            conservation_error=0.0,
            coalition_cache={0: v0},
        )

    total_masks = 1 << n
    all_idx = torch.arange(n, device=device, dtype=torch.long)
    all_inc64 = player_set.gather_increments(all_idx, out_dtype=torch.float64)  # [n, d]
    all_pos = player_set.positions
    base64 = (
        player_set.h_ref[0:1, :].to(torch.float64)
        if player_set.cls_only
        else player_set.h_ref.to(torch.float64)
    )
    t_seg = base64.shape[0]
    pos_seg = torch.zeros_like(all_pos) if player_set.cls_only else all_pos

    vals64 = np.empty(total_masks, dtype=np.float64)
    step = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, total_masks, step):
            end = min(total_masks, start + step)
            b = end - start
            masks_t = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(1)
            bits = ((masks_t >> all_idx.unsqueeze(0)) & 1).to(torch.float64)
            batch_h64 = base64.unsqueeze(0).repeat(b, 1, 1)
            if t_seg == 1:
                batch_h64[:, 0, :] += bits @ all_inc64
            else:
                for p_i in range(n):
                    pos_i = int(pos_seg[p_i].item())
                    batch_h64[:, pos_i, :] += bits[:, p_i : p_i + 1] * all_inc64[p_i : p_i + 1, :]
            out = value_fn(batch_h64.to(dtype=dtype)).reshape(-1).to(torch.float64).detach().cpu().numpy()
            vals64[start:end] = out

    popcounts = np.array([int(mask).bit_count() for mask in range(total_masks)], dtype=np.int64)
    weights_by_size = np.array(
        [1.0 / (n * math.comb(n - 1, s)) for s in range(n)],
        dtype=np.float64,
    )

    phi = np.zeros(n, dtype=np.float64)
    all_masks = np.arange(total_masks, dtype=np.int64)
    for i in range(n):
        bit = 1 << i
        without_i = all_masks[(all_masks & bit) == 0]
        with_i = without_i | bit
        sizes = popcounts[without_i]
        w = weights_by_size[sizes]
        phi[i] = np.sum(w * (vals64[with_i] - vals64[without_i]))

    v_empty = float(vals64[0])
    v_full = float(vals64[total_masks - 1])
    cons_err = abs(float(phi.sum()) - (v_full - v_empty))
    cache = {int(m): float(vals64[m]) for m in range(total_masks)}

    return ExactShapleyResult(
        phi=torch.from_numpy(phi),
        v_empty=v_empty,
        v_full=v_full,
        num_players=n,
        evaluated_coalitions=total_masks,
        conservation_error=cons_err,
        coalition_cache=cache,
    )


def _fallback_next_batch_size(current_bs: int, fallback_ladder: Sequence[int]) -> Optional[int]:
    smaller = [int(b) for b in fallback_ladder if int(b) < int(current_bs) and int(b) >= 1]
    if smaller:
        return max(smaller)
    if current_bs > 1:
        return max(1, current_bs // 2)
    return None


def _build_chunk_batch_hidden(
    player_set: PlayerSet,
    running_h64: torch.Tensor,
    chunk_players: torch.Tensor,
    pos_seg: torch.Tensor,
    act_diffs64: Optional[torch.Tensor],
    row_arange: torch.Tensor,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build `[b, T_seg, d]` coalition batch and updated `next_running64` with zero host syncs."""
    b = int(chunk_players.numel())
    t_seg, d = int(running_h64.shape[0]), int(running_h64.shape[1])

    if player_set.storage_mode == "dense_coord_pure":
        # Direct GPU coordinate scatter without intermediate [b, d] tensor or nonzero/bool branches
        assert act_diffs64 is not None
        cols = player_set.feature_ids.index_select(0, chunk_players)
        vals = act_diffs64.index_select(0, chunk_players)
        if t_seg == 1:
            inc_2d = torch.zeros((b, d), device=running_h64.device, dtype=torch.float64)
            inc_2d[row_arange[:b], cols] = vals
            prefix64 = deterministic_prefix_sum(inc_2d)
            next_running64 = running_h64 + prefix64[-1:, :]
            batch_h = (running_h64 + prefix64).to(dtype=out_dtype).unsqueeze(1)
            return batch_h, next_running64

        pos_c = pos_seg.index_select(0, chunk_players)
        delta_buf64 = torch.zeros((b, t_seg, d), device=running_h64.device, dtype=torch.float64)
        delta_buf64[row_arange[:b], pos_c, cols] = vals
        prefix3d = deterministic_prefix_sum(delta_buf64)
        del delta_buf64
        next_running64 = running_h64 + prefix3d[-1]
        batch_h = (prefix3d + running_h64.unsqueeze(0)).to(dtype=out_dtype)
        return batch_h, next_running64

    # storage_mode in ('dense_vectors', 'dense_coord'): single index_select for dense_vectors
    inc_c64 = player_set.gather_increments(chunk_players, out_dtype=torch.float64)
    if t_seg == 1:
        prefix64 = deterministic_prefix_sum(inc_c64)
        next_running64 = running_h64 + prefix64[-1:, :]
        batch_h = (running_h64 + prefix64).to(dtype=out_dtype).unsqueeze(1)
        return batch_h, next_running64

    pos_c = pos_seg.index_select(0, chunk_players)
    delta_buf64 = torch.zeros((b, t_seg, d), device=running_h64.device, dtype=torch.float64)
    delta_buf64[row_arange[:b], pos_c] = inc_c64
    prefix3d = deterministic_prefix_sum(delta_buf64)
    del delta_buf64
    next_running64 = running_h64 + prefix3d[-1]
    batch_h = (prefix3d + running_h64.unsqueeze(0)).to(dtype=out_dtype)
    return batch_h, next_running64


def permutation_shapley(
    player_set: PlayerSet,
    value_fn: BatchValueFn,
    num_permutations: int = 4,
    seed: int = 42,
    antithetic: bool = False,
    batch_size: int = 128,
    oom_fallback_batch_sizes: Sequence[int] = (256, 128, 64, 32, 16, 8, 4, 2, 1),
    per_sample_timeout_sec: Optional[float] = 60.0,
    first_perm_hard_abort_multiplier: float = 3.0,
    telescoping_atol: float = 1e-4,
    permutations_override: Optional[torch.Tensor] = None,
    wall_start_time: Optional[float] = None,
    clock_fn: ClockFn = time.perf_counter,
    sync_every_chunk: bool = False,
    max_exact_unique_players: int = 512,
) -> PermutationShapleyResult:
    """Estimate Shapley values via low-overhead GPU chunked trajectories with strict budget accounting."""
    n = player_set.num_players
    m_req = int(num_permutations)
    if m_req < 1:
        raise ValueError(f"num_permutations must be >= 1, got {m_req}")

    device = player_set.device
    dtype = player_set.dtype
    use_cuda_events = (device.type == "cuda") and (not sync_every_chunk)
    init_bs = max(1, int(batch_size))
    eff_bs = init_bs

    t_coal = 0.0
    t_fwd = 0.0
    t_gpu_agg = 0.0
    t_host_red = 0.0
    t_sync_wait = 0.0
    t_origin = float(wall_start_time) if wall_start_time is not None else float(clock_fn())
    theo_space_size: Optional[int] = (1 << n) if n <= 60 else None
    theo_space_log2 = float(n)

    timeout_sec = (
        float(per_sample_timeout_sec)
        if per_sample_timeout_sec is not None and per_sample_timeout_sec > 0
        else None
    )
    hard_abort_sec = (
        timeout_sec * max(1.0, float(first_perm_hard_abort_multiplier))
        if timeout_sec is not None
        else None
    )

    base64 = (
        player_set.h_ref[0:1, :].to(torch.float64)
        if player_set.cls_only
        else player_set.h_ref.to(torch.float64)
    )
    t_seg, d = int(base64.shape[0]), int(base64.shape[1])
    pos_seg = (
        torch.zeros_like(player_set.positions)
        if player_set.cls_only
        else player_set.positions
    )
    act_diffs64 = (
        player_set.activation_diffs.to(torch.float64)
        if player_set.storage_mode == "dense_coord_pure"
        else None
    )

    # 1. Build endpoint batch: for n == 0, empty == full so evaluate ONLY 1 physical row!
    _sync_device(device)
    tc0 = clock_fn()
    if n == 0:
        endpoints_batch = base64.to(dtype=dtype).unsqueeze(0)  # [1, T_seg, d]
        ep_physical_rows = 1
    else:
        full64 = base64.clone()
        all_idx = torch.arange(n, device=device, dtype=torch.long)
        ep_chunk = 2048
        for s in range(0, n, ep_chunk):
            sub = all_idx[s : min(n, s + ep_chunk)]
            full64.index_add_(0, pos_seg.index_select(0, sub), player_set.gather_increments(sub, torch.float64))
        endpoints_batch = torch.stack([base64.to(dtype=dtype), full64.to(dtype=dtype)], dim=0)  # [2, T_seg, d]
        ep_physical_rows = 2
    _sync_device(device)
    t_coal += clock_fn() - tc0

    # 2. Evaluate shared endpoints once
    oom_status = False
    oom_retries = 0
    actual_batches = 0
    with torch.no_grad():
        try:
            _sync_device(device)
            tf0 = clock_fn()
            ep_vals_dev = value_fn(endpoints_batch).reshape(-1).to(torch.float64)
            _sync_device(device)
            t_fwd += clock_fn() - tf0
            actual_batches += 1
        except BaseException as exc:
            if not _is_cuda_oom(exc) or ep_physical_rows == 1:
                raise
            oom_status = True
            oom_retries += 1
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _sync_device(device)
            tf0 = clock_fn()
            v0_t = value_fn(endpoints_batch[0:1]).reshape(-1).to(torch.float64)
            v1_t = value_fn(endpoints_batch[1:2]).reshape(-1).to(torch.float64)
            ep_vals_dev = torch.cat([v0_t, v1_t], dim=0)
            _sync_device(device)
            t_fwd += clock_fn() - tf0
            actual_batches += 2

    if n == 0:
        v_empty_dev = ep_vals_dev[0:1]
        v_full_dev = ep_vals_dev[0:1]
        v_empty = float(ep_vals_dev[0].cpu().item())
        v_full = v_empty
    else:
        v_empty_dev = ep_vals_dev[0:1]
        v_full_dev = ep_vals_dev[1:2]
        v_empty = float(ep_vals_dev[0].cpu().item())
        v_full = float(ep_vals_dev[1].cpu().item())
    target_diff = v_full - v_empty

    # Trivial n == 0 or n == 1 games (still strictly checked against wall-clock budget!)
    if n <= 1:
        elapsed_trivial = clock_fn() - t_origin
        in_budget = True if timeout_sec is None else (elapsed_trivial <= timeout_sec)
        status_triv = "completed_on_time" if in_budget else "completed_over_budget"
        if n == 0:
            phi_triv = torch.zeros(0, dtype=torch.float64)
            se_triv = torch.zeros(0, dtype=torch.float64)
            s_sum = 0.0
            c_err = 0.0
            c_states = m_req
            u_states = 1
            ev_states = 1
            p_sums = [0.0] * m_req
        else:
            phi_triv = torch.tensor([target_diff], dtype=torch.float64)
            se_triv = torch.zeros(1, dtype=torch.float64)
            s_sum = target_diff
            c_err = 0.0
            c_states = 2 * m_req
            u_states = 2
            ev_states = 2
            p_sums = [target_diff] * m_req

        return PermutationShapleyResult(
            phi=phi_triv,
            phi_std_error=se_triv,
            v_empty=v_empty,
            v_full=v_full,
            num_players=n,
            requested_permutations=m_req,
            completed_permutations=m_req,
            completed_permutations_within_budget=m_req if in_budget else 0,
            aborted_perm_prefix_length=0,
            is_complete_estimate=True,
            within_time_budget=in_budget,
            is_on_time_complete=in_budget,
            completion_status=status_triv,
            timeout_status=(not in_budget),
            oom_status=oom_status,
            oom_retry_count=oom_retries,
            initial_batch_size=init_bs,
            effective_batch_size=eff_bs,
            theoretical_coalition_space_size=theo_space_size,
            theoretical_coalition_space_log2=theo_space_log2,
            coalition_state_count=c_states,
            shared_endpoint_coalition_upper_bound=u_states,
            completed_perms_unique_coalition_count=u_states,
            exact_unique_coalition_count=u_states,
            unique_coalition_count=u_states,
            unique_coalition_is_exact=True,
            unique_coalition_scope="all_evaluated_including_aborted_prefix",
            physical_forward_states=ev_states,
            evaluated_coalition_count=ev_states,
            actual_forward_batches=actual_batches,
            shapley_sum=s_sum,
            conservation_error=c_err,
            max_perm_telescoping_error=c_err,
            coalition_construction_time=t_coal,
            local_forward_time=t_fwd,
            gpu_aggregation_time=0.0,
            host_reduction_time=0.0,
            aggregation_time=0.0,
            sync_wait_time=0.0,
            per_permutation_sums=p_sums,
        )

    if permutations_override is not None:
        if tuple(permutations_override.shape) != (m_req, n):
            raise ValueError(
                f"permutations_override shape {tuple(permutations_override.shape)} != ({m_req}, {n})"
            )
        perms_cpu = permutations_override.to(device="cpu", dtype=torch.long)
    else:
        perms_cpu = generate_nested_permutations(n, m_req, seed=seed, antithetic=antithetic)

    row_arange = torch.arange(eff_bs, device=device, dtype=torch.long)

    # Online Welford accumulator across COMPLETED permutations only (CPU FP64)
    mean_phi = torch.zeros(n, dtype=torch.float64)
    m2_phi = torch.zeros(n, dtype=torch.float64)
    completed_perms = 0
    completed_in_budget = 0
    evaluated_interior = 0
    aborted_perm_prefix_len = 0
    aborted_perm_cpu: Optional[torch.Tensor] = None
    max_tele_err = 0.0
    perm_sums: List[float] = []
    stopped_due_to_budget = False
    oom_failed = False

    with torch.no_grad():
        for p_idx in range(m_req):
            if timeout_sec is not None and (clock_fn() - t_origin) >= timeout_sec:
                stopped_due_to_budget = True
                break

            perm_dev = perms_cpu[p_idx].to(device=device, dtype=torch.long)
            running_h64 = base64.clone()
            prev_val_dev = v_empty_dev.clone()
            perm_marginals_dev = torch.zeros(n, device=device, dtype=torch.float64)
            k_start = 0
            aborted_mid_perm = False
            event_quads: List[Tuple[Any, Any, Any, Any]] = []

            while k_start < n - 1:
                elapsed_now = clock_fn() - t_origin
                if timeout_sec is not None and completed_perms == 0 and elapsed_now >= timeout_sec:
                    stopped_due_to_budget = True
                    aborted_mid_perm = True
                    break
                if hard_abort_sec is not None and elapsed_now >= hard_abort_sec:
                    stopped_due_to_budget = True
                    aborted_mid_perm = True
                    break

                b = min(eff_bs, (n - 1) - k_start)
                chunk_players = perm_dev[k_start : k_start + b]

                try:
                    if use_cuda_events:
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev2 = torch.cuda.Event(enable_timing=True)
                        ev3 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        batch_h, next_running64 = _build_chunk_batch_hidden(
                            player_set, running_h64, chunk_players, pos_seg, act_diffs64, row_arange, dtype
                        )
                        ev1.record()
                        vals_chunk = value_fn(batch_h).reshape(-1).to(torch.float64)
                        ev2.record()
                        del batch_h
                    else:
                        if sync_every_chunk:
                            _sync_device(device)
                        tc_c = clock_fn()
                        batch_h, next_running64 = _build_chunk_batch_hidden(
                            player_set, running_h64, chunk_players, pos_seg, act_diffs64, row_arange, dtype
                        )
                        if sync_every_chunk:
                            _sync_device(device)
                        t_coal += clock_fn() - tc_c

                        tf_c = clock_fn()
                        vals_chunk = value_fn(batch_h).reshape(-1).to(torch.float64)
                        if sync_every_chunk:
                            _sync_device(device)
                        t_fwd += clock_fn() - tf_c
                        del batch_h
                except BaseException as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    oom_status = True
                    oom_retries += 1
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    next_bs = _fallback_next_batch_size(eff_bs, oom_fallback_batch_sizes)
                    if next_bs is None:
                        oom_failed = True
                        aborted_mid_perm = True
                        break
                    eff_bs = next_bs
                    # Retry from exact same `k_start` without mutating `running_h64`, `prev_val_dev`, or `perm_marginals_dev`
                    continue

                # On-device marginal accumulation (zero GPU->CPU sync!)
                ta_c = clock_fn() if not use_cuda_events else 0.0
                seq_vals = torch.cat([prev_val_dev, vals_chunk], dim=0)
                diffs_dev = seq_vals[1:] - seq_vals[:-1]
                perm_marginals_dev.scatter_(0, chunk_players, diffs_dev)
                prev_val_dev = vals_chunk[-1:]
                running_h64 = next_running64
                actual_batches += 1
                evaluated_interior += b
                k_start += b
                if use_cuda_events:
                    ev3.record()
                    event_quads.append((ev0, ev1, ev2, ev3))
                else:
                    t_gpu_agg += clock_fn() - ta_c

            if aborted_mid_perm:
                aborted_perm_prefix_len = int(k_start)
                aborted_perm_cpu = perms_cpu[p_idx]
                ts_a = clock_fn()
                _sync_device(device)
                t_sync_wait += clock_fn() - ts_a
                if use_cuda_events and event_quads:
                    for e0, e1, e2, e3 in event_quads:
                        t_coal += float(e0.elapsed_time(e1)) * 1e-3
                        t_fwd += float(e1.elapsed_time(e2)) * 1e-3
                        t_gpu_agg += float(e2.elapsed_time(e3)) * 1e-3
                break

            # Final transition k = n - 1 -> full coalition N (on device), then synchronize separately
            perm_marginals_dev[perm_dev[n - 1]] = v_full_dev[0] - prev_val_dev[0]
            ts0 = clock_fn()
            _sync_device(device)
            t_sync_wait += clock_fn() - ts0

            if use_cuda_events and event_quads:
                for e0, e1, e2, e3 in event_quads:
                    t_coal += float(e0.elapsed_time(e1)) * 1e-3
                    t_fwd += float(e1.elapsed_time(e2)) * 1e-3
                    t_gpu_agg += float(e2.elapsed_time(e3)) * 1e-3

            # Host reduction timing starts STRICTLY AFTER _sync_device(device) so GPU wait is never mixed in!
            tr0 = clock_fn()
            perm_marginals = perm_marginals_dev.detach().cpu()
            perm_done_elapsed = clock_fn() - t_origin

            p_sum = float(perm_marginals.sum().item())
            tele_err = abs(p_sum - target_diff)
            if not math.isfinite(p_sum) or tele_err > float(telescoping_atol):
                raise AssertionError(
                    f"Permutation {p_idx} telescoping conservation failed: sum={p_sum}, "
                    f"target_diff={target_diff}, err={tele_err} > atol={telescoping_atol}"
                )
            max_tele_err = max(max_tele_err, tele_err)
            perm_sums.append(p_sum)

            completed_perms += 1
            if timeout_sec is None or perm_done_elapsed <= timeout_sec:
                completed_in_budget += 1

            delta_w = perm_marginals - mean_phi
            mean_phi = mean_phi + delta_w / float(completed_perms)
            delta_w2 = perm_marginals - mean_phi
            m2_phi = m2_phi + delta_w * delta_w2
            t_host_red += clock_fn() - tr0

            if timeout_sec is not None and perm_done_elapsed >= timeout_sec:
                stopped_due_to_budget = True
                break

    total_elapsed = clock_fn() - t_origin
    is_complete = completed_perms == m_req
    within_budget = (not stopped_due_to_budget) and (
        True if timeout_sec is None else (total_elapsed <= timeout_sec)
    )
    timeout_flag = not within_budget

    if oom_failed:
        status = "oom_failed"
    elif is_complete and within_budget:
        status = "completed_on_time"
    elif is_complete and not within_budget:
        status = "completed_over_budget"
    elif completed_perms == 0:
        status = "over_budget_zero_perm"
    else:
        status = "timeout_partial"

    is_on_time_complete = (status == "completed_on_time")

    completed_only_unique = (
        compute_exact_unique_coalitions(
            perms_cpu, completed_perms, max_exact_players=max_exact_unique_players
        )
        if completed_perms > 0
        else None
    )
    ex_unique = compute_exact_unique_coalitions(
        perms_cpu,
        completed_perms,
        max_exact_players=max_exact_unique_players,
        aborted_perm=aborted_perm_cpu,
        aborted_prefix_len=aborted_perm_prefix_len,
    )
    ub_unique = 2 + completed_perms * (n - 1) + aborted_perm_prefix_len
    uniq_val = ex_unique if ex_unique is not None else ub_unique
    uniq_exact = ex_unique is not None
    uniq_scope = (
        "all_evaluated_including_aborted_prefix"
        if uniq_exact
        else "upper_bound_including_aborted_prefix"
    )
    phys_states = ep_physical_rows + evaluated_interior

    if completed_perms >= 1:
        phi_out: Optional[torch.Tensor] = mean_phi
        if completed_perms >= 2:
            var_phi = m2_phi / float(completed_perms - 1)
            se_out: Optional[torch.Tensor] = torch.sqrt(var_phi.clamp_min(0.0) / float(completed_perms))
        else:
            se_out = torch.zeros(n, dtype=torch.float64)
        shap_sum: Optional[float] = float(mean_phi.sum().item())
        cons_err: Optional[float] = abs(shap_sum - target_diff)
        coal_count = completed_perms * (n + 1)
    else:
        phi_out = None
        se_out = None
        shap_sum = None
        cons_err = None
        coal_count = 0

    return PermutationShapleyResult(
        phi=phi_out,
        phi_std_error=se_out,
        v_empty=v_empty,
        v_full=v_full,
        num_players=n,
        requested_permutations=m_req,
        completed_permutations=completed_perms,
        completed_permutations_within_budget=completed_in_budget,
        aborted_perm_prefix_length=aborted_perm_prefix_len,
        is_complete_estimate=is_complete,
        within_time_budget=within_budget,
        is_on_time_complete=is_on_time_complete,
        completion_status=status,
        timeout_status=timeout_flag,
        oom_status=oom_status,
        oom_retry_count=oom_retries,
        initial_batch_size=init_bs,
        effective_batch_size=eff_bs,
        theoretical_coalition_space_size=theo_space_size,
        theoretical_coalition_space_log2=theo_space_log2,
        coalition_state_count=coal_count,
        shared_endpoint_coalition_upper_bound=ub_unique,
        completed_perms_unique_coalition_count=completed_only_unique,
        exact_unique_coalition_count=ex_unique,
        unique_coalition_count=uniq_val,
        unique_coalition_is_exact=uniq_exact,
        unique_coalition_scope=uniq_scope,
        physical_forward_states=phys_states,
        evaluated_coalition_count=phys_states,
        actual_forward_batches=actual_batches,
        shapley_sum=shap_sum,
        conservation_error=cons_err,
        max_perm_telescoping_error=max_tele_err,
        coalition_construction_time=t_coal,
        local_forward_time=t_fwd,
        gpu_aggregation_time=t_gpu_agg,
        host_reduction_time=t_host_red,
        aggregation_time=t_gpu_agg + t_host_red,
        sync_wait_time=t_sync_wait,
        per_permutation_sums=perm_sums,
    )
