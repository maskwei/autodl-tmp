"""Local BERT forward hops, player-set construction, and streaming Permutation Shapley for SSP Phase 2.

Reuses verified Phase 1 building blocks (`local_forward`, `representations`, `deterministic_prefix_sum`)
while adding:
  - `forward_l10_to_l11_cls` with optional mathematically-equivalent `[CLS]`-only attention query path
    (shared identically by Dense and SAE when enabled)
  - Full player metadata & activation records (`orig_act`, `ref_act`, `decoded_increment_norm`,
    `player_manifest_hash`)
  - Streaming Permutation Shapley with Welford per-player `marginal_variance` and `standard_error`,
    `permutation_prefix_sha256`, `torch.inference_mode()`, and decomposed stage timings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..io_utils import canonical_hash
from ..ssp_feasibility.local_forward import (
    DualActivationCapture,
    assert_bert_eval_mode,
    capture_dual_layer_activations,
    compute_fixed_class_margin,
    forward_b1_from_hook,
    forward_hook_to_hook,
    forward_tail_from_last_hook_cls,
    get_bert_extended_attention_mask,
)
from ..ssp_feasibility.representations import (
    FEATURE_ID_ERROR,
    PLAYER_TYPE_ERROR,
    PLAYER_TYPE_FEATURE,
    PlayerSet,
    build_player_set,
    compute_sae_decomposition_stats,
    reconstruct_hidden_from_coalition,
)
from ..ssp_feasibility.shapley import (
    _is_cuda_oom,
    _sync_device,
    compute_exact_unique_coalitions,
    deterministic_prefix_sum,
    generate_nested_permutations,
)
from ..topk_sae import TopKSAE

BatchScalarFn = Callable[[torch.Tensor], torch.Tensor]
ClockFn = Callable[[], float]


def forward_cls_attention_only(
    attn_module,
    hidden_states: torch.Tensor,
    extended_attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute BERT self-attention + output LayerNorm strictly for position 0 (`[CLS]`).

    Mathematically identical to `attn_module(hidden_states, attention_mask=extended_attention_mask)[0][:, 0, :]`
    because `[CLS]` attention depends only on `Q_0` against all `K_0..T-1, V_0..T-1`, and the output
    projection + residual + LayerNorm act token-wise.
    """
    self_attn = attn_module.self
    B, T, d = hidden_states.shape
    num_heads = int(self_attn.num_attention_heads)
    head_dim = int(self_attn.attention_head_size)

    cls_in = hidden_states[:, 0:1, :]  # [B, 1, d]
    q = self_attn.query(cls_in).view(B, 1, num_heads, head_dim).permute(0, 2, 1, 3)         # [B, H, 1, hd]
    k = self_attn.key(hidden_states).view(B, T, num_heads, head_dim).permute(0, 2, 1, 3)    # [B, H, T, hd]
    v = self_attn.value(hidden_states).view(B, T, num_heads, head_dim).permute(0, 2, 1, 3)  # [B, H, T, hd]

    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)  # [B, H, 1, T]
    if extended_attention_mask.shape[0] == 1 and B > 1:
        ext_mask = extended_attention_mask.expand(B, -1, -1, -1)
    else:
        ext_mask = extended_attention_mask
    scores = scores + ext_mask  # [B, 1, 1, T] broadcasts over H and Q=1
    probs = torch.softmax(scores, dim=-1)
    probs = self_attn.dropout(probs)  # noop in eval mode

    ctx = torch.matmul(probs, v).permute(0, 2, 1, 3).contiguous().view(B, 1, d)  # [B, 1, d]
    out_cls = attn_module.output(ctx, cls_in)  # [B, 1, d]
    return out_cls[:, 0, :]


def forward_l10_to_l11_cls(
    model,
    h_src: torch.Tensor,
    extended_attention_mask: torch.Tensor,
    *,
    source_layer: int = 10,
    intermediate_layer: int = 11,
    use_cls_query_opt: bool = False,
) -> torch.Tensor:
    """Real BERT local forward `F(h_src) -> z_cls [B, d]` at `intermediate_layer` `attention.output.LayerNorm`."""
    assert_bert_eval_mode(model)
    src = int(source_layer)
    dst = int(intermediate_layer)
    if h_src.ndim != 3:
        raise ValueError(f"Expected 3D h_src [B, T, d], got {tuple(h_src.shape)}")

    if not use_cls_query_opt:
        h_dst = forward_hook_to_hook(model, src, dst, h_src, extended_attention_mask)
        return h_dst[:, 0, :]

    # Optional verified [CLS]-query optimization on the final hop (dst - 1 -> dst).
    # Shared identically between Dense and SAE when enabled.
    h_cur = h_src
    if dst - 1 > src:
        h_cur = forward_hook_to_hook(model, src, dst - 1, h_cur, extended_attention_mask)
    enc_prev = model.bert.encoder.layer[dst - 1]
    inter = enc_prev.intermediate(h_cur)
    x_dst = enc_prev.output(inter, h_cur)
    enc_dst = model.bert.encoder.layer[dst]
    return forward_cls_attention_only(enc_dst.attention, x_dst, extended_attention_mask)


def compute_player_manifest_hash(player_set: PlayerSet) -> str:
    """Deterministic SHA-256 hash uniquely identifying player ordering, positions, feature IDs, and types."""
    h = hashlib.sha256()
    h.update(f"method={player_set.method}|layer={player_set.layer}|cls={player_set.cls_only}|n={player_set.num_players}".encode("utf-8"))
    if player_set.num_players > 0:
        h.update(player_set.positions.detach().cpu().to(torch.int64).numpy().tobytes())
        h.update(player_set.feature_ids.detach().cpu().to(torch.int64).numpy().tobytes())
        h.update(player_set.type_codes.detach().cpu().to(torch.int64).numpy().tobytes())
    return h.hexdigest()


@dataclass
class ExtendedPlayerBundle:
    """`PlayerSet` paired with exact original/reference activations, increment norms, and support stats."""

    player_set: PlayerSet
    representation: str                    # 'Dense' or 'SAE'
    player_manifest_hash: str
    orig_activations: np.ndarray           # [n] float64
    ref_activations: np.ndarray            # [n] float64
    endpoint_deltas: np.ndarray            # [n] float64
    decoded_increment_norms: np.ndarray    # [n] float64
    support_stats: Dict[str, Any]
    approx_zero_filtered_count: int = 0
    approx_endpoint_drift_l2: float = 0.0
    # Optional cached SAE tensors for layer (when representation == 'SAE')
    sae_a_orig: Optional[torch.Tensor] = None
    sae_a_ref: Optional[torch.Tensor] = None
    sae_e_orig: Optional[torch.Tensor] = None
    sae_e_ref: Optional[torch.Tensor] = None


def build_ssp2_player_bundle(
    representation: str,
    layer: int,
    cls_only: bool,
    h_orig: torch.Tensor,
    h_ref: torch.Tensor,
    target_positions: Sequence[int],
    *,
    sae: Optional[TopKSAE] = None,
    cls_position: int = 0,
    sep_position: Optional[int] = None,
    zero_delta_approx_threshold: Optional[float] = None,
) -> ExtendedPlayerBundle:
    """Build Full Dense or Full SAE `ExtendedPlayerBundle` adhering strictly to Section 5.2–5.4."""
    rep = str(representation)
    if rep not in ("Dense", "SAE"):
        raise ValueError(f"Unsupported representation: {rep!r}")
    method_canon = "Dense_Full" if rep == "Dense" else "SAE_Full"
    t_pos = sorted({int(p) for p in target_positions})

    sae_a_orig = sae_a_ref = sae_e_orig = sae_e_ref = None
    precomputed_sae = None

    if rep == "SAE":
        if sae is None:
            raise ValueError("SAE representation requires a TopKSAE module")
        a, a0, delta_a, delta_e, sae_stats = compute_sae_decomposition_stats(
            sae=sae,
            h_orig=h_orig,
            h_ref=h_ref,
            target_positions=t_pos,
            cls_position=cls_position,
            sep_position=sep_position,
        )
        with torch.no_grad():
            idx_t = torch.tensor(t_pos, device=h_orig.device, dtype=torch.long)
            sae_e_orig = torch.zeros_like(h_orig)
            sae_e_ref = torch.zeros_like(h_ref)
            if idx_t.numel() > 0:
                sae_e_orig.index_copy_(0, idx_t, h_orig.index_select(0, idx_t) - sae.decode(a.index_select(0, idx_t)))
                sae_e_ref.index_copy_(0, idx_t, h_ref.index_select(0, idx_t) - sae.decode(a0.index_select(0, idx_t)))
        sae_a_orig = a
        sae_a_ref = a0
        precomputed_sae = (a, a0, delta_a, delta_e, sae_stats)

    ps = build_player_set(
        method=method_canon,
        layer=layer,
        cls_only=cls_only,
        h_orig=h_orig,
        h_ref=h_ref,
        target_positions=t_pos,
        sae=sae,
        grad_h=None,
        precomputed_sae=precomputed_sae,
        cls_position=cls_position,
        sep_position=sep_position,
    )

    # Optional near-zero approximation filter (default None => strictly lossless exact != 0)
    approx_filtered = 0
    approx_drift = 0.0
    if zero_delta_approx_threshold is not None and float(zero_delta_approx_threshold) > 0.0 and ps.num_players > 0:
        thr = float(zero_delta_approx_threshold)
        keep_mask = (ps.type_codes != 0) | (ps.activation_diffs.abs() >= thr)
        approx_filtered = int((~keep_mask).sum().item())
        if approx_filtered > 0:
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
            new_dense_inc = (
                ps.dense_increments.index_select(0, keep_idx)
                if ps.storage_mode == "dense_vectors" and ps.dense_increments is not None
                else None
            )
            ps = PlayerSet(
                method=ps.method,
                layer=ps.layer,
                cls_only=ps.cls_only,
                h_orig=ps.h_orig,
                h_ref=ps.h_ref,
                target_positions=ps.target_positions,
                positions=ps.positions.index_select(0, keep_idx),
                feature_ids=ps.feature_ids.index_select(0, keep_idx),
                type_codes=ps.type_codes.index_select(0, keep_idx),
                activation_diffs=ps.activation_diffs.index_select(0, keep_idx),
                ranking_scores=ps.ranking_scores.index_select(0, keep_idx) if ps.ranking_scores is not None else None,
                storage_mode=ps.storage_mode,
                dense_increments=new_dense_inc,
                diagnostics=dict(ps.diagnostics),
            )
            h_rec = reconstruct_hidden_from_coalition(ps, torch.arange(ps.num_players, device=ps.device))
            idx_t = torch.tensor(t_pos, device=ps.device, dtype=torch.long)
            approx_drift = float((h_rec.index_select(0, idx_t) - h_orig.index_select(0, idx_t)).norm().item())

    n = ps.num_players
    pos_np = ps.positions.detach().cpu().numpy().astype(np.int64)
    fid_np = ps.feature_ids.detach().cpu().numpy().astype(np.int64)
    code_np = ps.type_codes.detach().cpu().numpy().astype(np.int64)
    endpoint_deltas = ps.activation_diffs.detach().cpu().to(torch.float64).numpy()

    orig_act = np.zeros(n, dtype=np.float64)
    ref_act = np.zeros(n, dtype=np.float64)
    inc_norms = np.zeros(n, dtype=np.float64)

    if n > 0:
        if rep == "Dense":
            h_orig_cpu = h_orig.detach().cpu().to(torch.float64).numpy()
            h_ref_cpu = h_ref.detach().cpu().to(torch.float64).numpy()
            orig_act = h_orig_cpu[pos_np, fid_np]
            ref_act = h_ref_cpu[pos_np, fid_np]
            inc_norms = np.abs(endpoint_deltas)
        else:
            assert sae_a_orig is not None and sae_a_ref is not None
            assert sae_e_orig is not None and sae_e_ref is not None
            a_o_cpu = sae_a_orig.detach().cpu().to(torch.float64).numpy()
            a_r_cpu = sae_a_ref.detach().cpu().to(torch.float64).numpy()
            e_o_norm = sae_e_orig.detach().cpu().to(torch.float64).norm(dim=-1).numpy()
            e_r_norm = sae_e_ref.detach().cpu().to(torch.float64).norm(dim=-1).numpy()
            feat_m = code_np == 0
            err_m = code_np == 1
            if bool(feat_m.any()):
                orig_act[feat_m] = a_o_cpu[pos_np[feat_m], fid_np[feat_m]]
                ref_act[feat_m] = a_r_cpu[pos_np[feat_m], fid_np[feat_m]]
            if bool(err_m.any()):
                orig_act[err_m] = e_o_norm[pos_np[err_m]]
                ref_act[err_m] = e_r_norm[pos_np[err_m]]
            if ps.dense_increments is not None:
                inc_norms = ps.dense_increments.detach().cpu().to(torch.float64).norm(dim=-1).numpy()

    # Exact zero player counts and per-position active counts
    if rep == "Dense":
        nominal_total = len(t_pos) * int(h_orig.shape[1])
        exact_zero_players = int(nominal_total - ps.num_feature_players)
        per_pos_counts = {int(p): int((pos_np == p).sum()) for p in t_pos}
        dyn_stats: Dict[str, Any] = {
            "representation": "Dense",
            "hidden_dim": int(h_orig.shape[1]),
            "target_positions_count": len(t_pos),
            "nominal_total_coords": int(nominal_total),
            "nonzero_diff_total": int(ps.num_feature_players),
        }
    else:
        assert precomputed_sae is not None
        sae_stats = precomputed_sae[4]
        nominal_total = len(t_pos) * int(sae_stats["dict_size"])
        exact_zero_players = int(nominal_total - ps.num_feature_players)
        per_pos_counts = {int(p): int(((pos_np == p) & (code_np == 0)).sum()) for p in t_pos}
        dyn_stats = {
            "representation": "SAE",
            **sae_stats,
        }

    support_stats = {
        "number_of_feature_players": int(ps.num_feature_players),
        "number_of_error_players": int(ps.num_error_players),
        "number_of_total_players": int(ps.num_players),
        "number_of_exact_zero_players": int(exact_zero_players),
        "number_of_active_per_position": per_pos_counts,
        "dynamic_support_statistics": dyn_stats,
        "approx_zero_filtered_count": int(approx_filtered),
        "approx_endpoint_drift_l2": float(approx_drift),
    }

    return ExtendedPlayerBundle(
        player_set=ps,
        representation=rep,
        player_manifest_hash=compute_player_manifest_hash(ps),
        orig_activations=orig_act,
        ref_activations=ref_act,
        endpoint_deltas=endpoint_deltas,
        decoded_increment_norms=inc_norms,
        support_stats=support_stats,
        approx_zero_filtered_count=approx_filtered,
        approx_endpoint_drift_l2=approx_drift,
        sae_a_orig=sae_a_orig,
        sae_a_ref=sae_a_ref,
        sae_e_orig=sae_e_orig,
        sae_e_ref=sae_e_ref,
    )


def build_top_layer_player_records(
    bundle: ExtendedPlayerBundle,
    phi_cpu: torch.Tensor,
    marginal_variance_cpu: Optional[torch.Tensor],
    std_error_cpu: Optional[torch.Tensor],
) -> List[Dict[str, Any]]:
    """Build Section 6 structured top-layer player records."""
    ps = bundle.player_set
    n = ps.num_players
    phi_np = phi_cpu.detach().cpu().to(torch.float64).numpy()
    var_np = (
        marginal_variance_cpu.detach().cpu().to(torch.float64).numpy()
        if marginal_variance_cpu is not None
        else np.zeros(n, dtype=np.float64)
    )
    se_np = (
        std_error_cpu.detach().cpu().to(torch.float64).numpy()
        if std_error_cpu is not None
        else np.zeros(n, dtype=np.float64)
    )
    pos_np = ps.positions.detach().cpu().numpy().astype(np.int64)
    fid_np = ps.feature_ids.detach().cpu().numpy().astype(np.int64)
    code_np = ps.type_codes.detach().cpu().numpy().astype(np.int64)

    records: List[Dict[str, Any]] = []
    for i in range(n):
        ptype = PLAYER_TYPE_FEATURE if code_np[i] == 0 else PLAYER_TYPE_ERROR
        records.append(
            {
                "player_id": int(i),
                "player_type": ptype,
                "position": int(pos_np[i]),
                "feature_id": int(fid_np[i]),
                "endpoint_delta": float(bundle.endpoint_deltas[i]),
                "decoded_increment_norm": float(bundle.decoded_increment_norms[i]),
                "shapley_value": float(phi_np[i]),
                "marginal_variance": float(var_np[i]),
                "standard_error": float(se_np[i]),
                "reference_activation": float(bundle.ref_activations[i]),
                "original_activation": float(bundle.orig_activations[i]),
            }
        )
    return records


def permutation_prefix_digest(perms_cpu: torch.Tensor, count: int) -> str:
    """SHA-256 digest of the first `count` permutation rows for strict cross-method verification."""
    m = min(int(count), int(perms_cpu.shape[0]))
    h = hashlib.sha256()
    h.update(f"rows={m}|cols={int(perms_cpu.shape[1])}".encode("utf-8"))
    if m > 0 and perms_cpu.shape[1] > 0:
        h.update(perms_cpu[:m].detach().cpu().to(torch.int64).numpy().tobytes())
    return h.hexdigest()


@dataclass
class StreamingShapleyResult:
    """Output of streaming GPU-chunked Permutation Shapley estimation for SSP Phase 2."""

    phi: Optional[torch.Tensor]                  # [n] float64 CPU
    marginal_variance: Optional[torch.Tensor]    # [n] float64 CPU (sample variance across completed perms)
    standard_error: Optional[torch.Tensor]       # [n] float64 CPU
    v_empty: float
    v_full: float
    num_players: int
    requested_permutations: int
    completed_permutations: int
    completed_permutations_within_budget: int
    aborted_perm_prefix_length: int
    is_complete_estimate: bool
    within_time_budget: bool
    is_on_time_complete: bool
    completion_status: str
    timeout_status: bool
    oom_status: bool
    oom_retry_count: int
    failed_oom_forward_states: int
    failed_oom_batches: int
    initial_batch_size: int
    effective_batch_size: int
    theoretical_coalition_space_size: Optional[int]
    theoretical_coalition_space_log2: float
    coalition_state_count: int
    shared_endpoint_coalition_upper_bound: int
    unique_coalition_count: int
    unique_coalition_is_exact: bool
    physical_forward_states: int
    actual_forward_batches: int
    shapley_sum: Optional[float]
    conservation_error: Optional[float]
    max_perm_telescoping_error: float
    per_permutation_sums: List[float]
    permutation_prefix_sha256: str
    permutation_generation_time: float
    coalition_construction_time: float
    local_forward_time: float
    gpu_aggregation_time: float
    host_reduction_time: float
    aggregation_time: float
    sync_wait_time: float
    nonfinite_value_count: int
    antithetic: bool = False
    antithetic_pairing_rule: str = "none"
    se_unit_count: int = 0


def run_streaming_permutation_shapley(
    player_set: PlayerSet,
    value_fn: BatchScalarFn,
    *,
    num_permutations: int = 32,
    seed: int = 42,
    batch_size: int = 128,
    oom_fallback_batch_sizes: Sequence[int] = (128, 64, 32, 16, 8, 4, 2, 1),
    antithetic: bool = False,
    timeout_sec: Optional[float] = 60.0,
    elapsed_offset_sec: float = 0.0,
    first_perm_hard_abort_multiplier: float = 3.0,
    max_exact_unique_players: int = 512,
    precomputed_perms: Optional[torch.Tensor] = None,
    clock_fn: Optional[ClockFn] = None,
) -> StreamingShapleyResult:
    """GPU-chunked streaming Permutation Shapley estimator with Welford variance & fair OOM/timeout accounting."""
    now_fn: ClockFn = clock_fn if clock_fn is not None else time.perf_counter
    t_run_start = now_fn()

    def _total_elapsed() -> float:
        return float(elapsed_offset_sec) + (now_fn() - t_run_start)

    n = player_set.num_players
    m_req = int(num_permutations)
    if antithetic and (m_req % 2 != 0):
        raise ValueError(
            f"antithetic=True requires an even num_permutations so consecutive pairs (2k, 2k+1) "
            f"form independent units for standard error; got num_permutations={m_req}"
        )
    device = player_set.device
    dtype = player_set.dtype
    is_cuda = device.type == "cuda"
    init_bs = max(1, int(batch_size))
    theo_size = (1 << n) if n <= 60 else None
    theo_log2 = float(n)

    t_perm0 = now_fn()
    if precomputed_perms is not None:
        if tuple(precomputed_perms.shape) != (m_req, n):
            raise ValueError(
                f"precomputed_perms shape {tuple(precomputed_perms.shape)} != expected ({m_req}, {n})"
            )
        perms_cpu = precomputed_perms.detach().cpu().to(torch.long)
    else:
        perms_cpu = generate_nested_permutations(n, m_req, seed=seed, antithetic=antithetic)
    perm_gen_time = now_fn() - t_perm0

    base_ref = player_set.h_ref[0:1, :] if player_set.cls_only else player_set.h_ref
    base_orig = player_set.h_orig[0:1, :] if player_set.cls_only else player_set.h_orig
    t_seg = int(base_ref.shape[0])
    d = player_set.hidden_dim
    pos_seg = torch.zeros_like(player_set.positions) if player_set.cls_only else player_set.positions

    # Evaluate shared endpoints once
    coalition_construction_time = 0.0
    local_forward_time = 0.0
    gpu_aggregation_time = 0.0
    host_reduction_time = 0.0
    sync_wait_time = 0.0
    nonfinite_count = 0

    with torch.inference_mode():
        if n == 0:
            t0 = now_fn()
            v0_t = value_fn(base_ref.unsqueeze(0).to(dtype=dtype)).reshape(-1).to(torch.float64)
            _sync_device(device)
            local_forward_time += now_fn() - t0
            v0 = float(v0_t[0].cpu().item())
            if not math.isfinite(v0):
                nonfinite_count += 1
            within_budget = timeout_sec is None or _total_elapsed() <= float(timeout_sec)
            return StreamingShapleyResult(
                phi=torch.zeros(0, dtype=torch.float64),
                marginal_variance=torch.zeros(0, dtype=torch.float64),
                standard_error=torch.zeros(0, dtype=torch.float64),
                v_empty=v0,
                v_full=v0,
                num_players=0,
                requested_permutations=m_req,
                completed_permutations=m_req,
                completed_permutations_within_budget=m_req if within_budget else 0,
                aborted_perm_prefix_length=0,
                is_complete_estimate=True,
                within_time_budget=within_budget,
                is_on_time_complete=within_budget,
                completion_status="completed_on_time" if within_budget else "completed_over_budget",
                timeout_status=not within_budget,
                oom_status=False,
                oom_retry_count=0,
                failed_oom_forward_states=0,
                failed_oom_batches=0,
                initial_batch_size=init_bs,
                effective_batch_size=init_bs,
                theoretical_coalition_space_size=1,
                theoretical_coalition_space_log2=0.0,
                coalition_state_count=m_req,
                shared_endpoint_coalition_upper_bound=1,
                unique_coalition_count=1,
                unique_coalition_is_exact=True,
                physical_forward_states=1,
                actual_forward_batches=1,
                shapley_sum=0.0,
                conservation_error=0.0,
                max_perm_telescoping_error=0.0,
                per_permutation_sums=[0.0] * m_req,
                permutation_prefix_sha256=permutation_prefix_digest(perms_cpu, m_req),
                permutation_generation_time=float(perm_gen_time),
                coalition_construction_time=0.0,
                local_forward_time=float(local_forward_time),
                gpu_aggregation_time=0.0,
                host_reduction_time=0.0,
                aggregation_time=0.0,
                sync_wait_time=0.0,
                nonfinite_value_count=nonfinite_count,
            )

        endpoints_batch = torch.stack([base_ref, base_orig], dim=0).to(dtype=dtype)
        t0 = now_fn()
        ep_vals = value_fn(endpoints_batch).reshape(-1).to(torch.float64)
        _sync_device(device)
        local_forward_time += now_fn() - t0
        v_empty = float(ep_vals[0].cpu().item())
        v_full = float(ep_vals[1].cpu().item())
        if not math.isfinite(v_empty):
            nonfinite_count += 1
        if not math.isfinite(v_full):
            nonfinite_count += 1

    physical_forward_states = 2
    actual_forward_batches = 1
    failed_oom_states = 0
    failed_oom_batches = 0

    if n == 1:
        diff = v_full - v_empty
        within_budget = timeout_sec is None or _total_elapsed() <= float(timeout_sec)
        return StreamingShapleyResult(
            phi=torch.tensor([diff], dtype=torch.float64),
            marginal_variance=torch.zeros(1, dtype=torch.float64),
            standard_error=torch.zeros(1, dtype=torch.float64),
            v_empty=v_empty,
            v_full=v_full,
            num_players=1,
            requested_permutations=m_req,
            completed_permutations=m_req,
            completed_permutations_within_budget=m_req if within_budget else 0,
            aborted_perm_prefix_length=0,
            is_complete_estimate=True,
            within_time_budget=within_budget,
            is_on_time_complete=within_budget,
            completion_status="completed_on_time" if within_budget else "completed_over_budget",
            timeout_status=not within_budget,
            oom_status=False,
            oom_retry_count=0,
            failed_oom_forward_states=0,
            failed_oom_batches=0,
            initial_batch_size=init_bs,
            effective_batch_size=init_bs,
            theoretical_coalition_space_size=2,
            theoretical_coalition_space_log2=1.0,
            coalition_state_count=m_req * 2,
            shared_endpoint_coalition_upper_bound=2,
            unique_coalition_count=2,
            unique_coalition_is_exact=True,
            physical_forward_states=2,
            actual_forward_batches=1,
            shapley_sum=float(diff),
            conservation_error=0.0,
            max_perm_telescoping_error=0.0,
            per_permutation_sums=[float(diff)] * m_req,
            permutation_prefix_sha256=permutation_prefix_digest(perms_cpu, m_req),
            permutation_generation_time=float(perm_gen_time),
            coalition_construction_time=0.0,
            local_forward_time=float(local_forward_time),
            gpu_aggregation_time=0.0,
            host_reduction_time=0.0,
            aggregation_time=0.0,
            sync_wait_time=0.0,
            nonfinite_value_count=nonfinite_count,
        )

    fallback_chain = sorted({int(x) for x in oom_fallback_batch_sizes if 1 <= int(x) <= init_bs}, reverse=True)
    if init_bs not in fallback_chain:
        fallback_chain.insert(0, init_bs)
    if 1 not in fallback_chain:
        fallback_chain.append(1)

    cur_bs_idx = 0
    eff_bs = fallback_chain[cur_bs_idx]
    oom_status = False
    oom_retry_count = 0

    # Online Welford accumulators on CPU FP64
    mean_phi = torch.zeros(n, dtype=torch.float64)
    m2_phi = torch.zeros(n, dtype=torch.float64)
    # Paired Welford accumulators for antithetic=True (each independent unit is the mean of pair (2k, 2k+1))
    pair_mean_phi = torch.zeros(n, dtype=torch.float64)
    pair_m2_phi = torch.zeros(n, dtype=torch.float64)
    pair_units = 0
    pending_first_of_pair: Optional[torch.Tensor] = None
    completed_perms = 0
    completed_perms_within_budget = 0
    per_perm_sums: List[float] = []
    max_telescoping_err = 0.0
    timeout_hit = False
    oom_fatal = False
    aborted_perm_row: Optional[torch.Tensor] = None
    aborted_prefix_len = 0

    interior_steps = n - 1
    base_ref64 = base_ref.to(torch.float64)
    v_empty_dev = torch.tensor([v_empty], device=device, dtype=torch.float64)
    v_full_dev = torch.tensor([v_full], device=device, dtype=torch.float64)
    perm_marginals_dev = torch.empty(n, device=device, dtype=torch.float64)
    is_pure_dense_coord = player_set.storage_mode == "dense_coord_pure"

    hard_abort_limit = (
        float(timeout_sec) * float(first_perm_hard_abort_multiplier)
        if timeout_sec is not None and float(first_perm_hard_abort_multiplier) > 0.0
        else None
    )

    with torch.inference_mode():
        for p_idx in range(m_req):
            if timeout_sec is not None and _total_elapsed() >= float(timeout_sec):
                timeout_hit = True
                break

            perm_cpu = perms_cpu[p_idx]
            perm_dev = perm_cpu.to(device=device, dtype=torch.long)
            perm_pos_dev = pos_seg.index_select(0, perm_dev)
            cur_state64 = base_ref64.clone()
            prev_val_dev = v_empty_dev.clone()
            perm_aborted_timeout = False
            chunk_events: List[Tuple[Any, Any, Any, Any]] = []

            step_start = 0
            while step_start < interior_steps:
                elapsed_now = _total_elapsed()
                if timeout_sec is not None:
                    if completed_perms >= 1 and elapsed_now >= float(timeout_sec):
                        timeout_hit = True
                        perm_aborted_timeout = True
                        aborted_perm_row = perm_cpu
                        aborted_prefix_len = step_start
                        break
                    if completed_perms == 0 and hard_abort_limit is not None and elapsed_now >= hard_abort_limit:
                        timeout_hit = True
                        perm_aborted_timeout = True
                        aborted_perm_row = perm_cpu
                        aborted_prefix_len = step_start
                        break

                cur_bs = min(eff_bs, interior_steps - step_start)
                chunk_idx_dev = perm_dev[step_start : step_start + cur_bs]
                chunk_pos_dev = perm_pos_dev[step_start : step_start + cur_bs]

                try:
                    if is_cuda:
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev2 = torch.cuda.Event(enable_timing=True)
                        ev3 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                    else:
                        t_c0 = now_fn()

                    delta_buf64 = torch.zeros((cur_bs, t_seg, d), device=device, dtype=torch.float64)
                    row_idx = torch.arange(cur_bs, device=device, dtype=torch.long)
                    if is_pure_dense_coord:
                        chunk_fids = player_set.feature_ids.index_select(0, chunk_idx_dev)
                        chunk_vals64 = player_set.activation_diffs.index_select(0, chunk_idx_dev).to(torch.float64)
                        delta_buf64[row_idx, chunk_pos_dev, chunk_fids] = chunk_vals64
                    else:
                        chunk_inc64 = player_set.gather_increments(chunk_idx_dev, out_dtype=torch.float64)
                        delta_buf64[row_idx, chunk_pos_dev, :] = chunk_inc64

                    prefix_buf64 = deterministic_prefix_sum(delta_buf64)
                    prefix_buf64.add_(cur_state64.unsqueeze(0))
                    chunk_inputs = prefix_buf64.to(dtype=dtype)

                    if is_cuda:
                        ev1.record()
                    else:
                        t_c1 = now_fn()
                        coalition_construction_time += t_c1 - t_c0

                    chunk_vals_dev = value_fn(chunk_inputs).reshape(-1).to(torch.float64)

                    if is_cuda:
                        ev2.record()
                    else:
                        t_c2 = now_fn()
                        local_forward_time += t_c2 - t_c1

                    all_vals_dev = torch.cat([prev_val_dev, chunk_vals_dev], dim=0)
                    chunk_margs_dev = all_vals_dev[1:] - all_vals_dev[:-1]
                    perm_marginals_dev.index_copy_(0, chunk_idx_dev, chunk_margs_dev)

                    prev_val_dev = chunk_vals_dev[-1:].clone()
                    cur_state64 = prefix_buf64[-1].clone()
                    del delta_buf64, prefix_buf64, chunk_inputs, all_vals_dev, chunk_margs_dev

                    if is_cuda:
                        ev3.record()
                        chunk_events.append((ev0, ev1, ev2, ev3))
                    else:
                        gpu_aggregation_time += now_fn() - t_c2

                    physical_forward_states += cur_bs
                    actual_forward_batches += 1
                    step_start += cur_bs

                except Exception as exc:
                    if _is_cuda_oom(exc):
                        oom_status = True
                        oom_retry_count += 1
                        failed_oom_states += cur_bs
                        failed_oom_batches += 1
                        if is_cuda:
                            torch.cuda.empty_cache()
                        if cur_bs_idx + 1 < len(fallback_chain):
                            cur_bs_idx += 1
                            eff_bs = fallback_chain[cur_bs_idx]
                            continue
                        oom_fatal = True
                        break
                    raise

            if oom_fatal or perm_aborted_timeout:
                if is_cuda and chunk_events:
                    t_s0 = now_fn()
                    _sync_device(device)
                    sync_wait_time += now_fn() - t_s0
                    for ev0, ev1, ev2, ev3 in chunk_events:
                        coalition_construction_time += ev0.elapsed_time(ev1) / 1000.0
                        local_forward_time += ev1.elapsed_time(ev2) / 1000.0
                        gpu_aggregation_time += ev2.elapsed_time(ev3) / 1000.0
                break

            # Final marginal contribution: player perm[n-1] brings coalition to full state
            last_idx_dev = perm_dev[-1:]
            last_marg_dev = v_full_dev - prev_val_dev
            perm_marginals_dev.index_copy_(0, last_idx_dev, last_marg_dev)

            t_sync0 = now_fn()
            _sync_device(device)
            if is_cuda:
                sync_wait_time += now_fn() - t_sync0
                for ev0, ev1, ev2, ev3 in chunk_events:
                    coalition_construction_time += ev0.elapsed_time(ev1) / 1000.0
                    local_forward_time += ev1.elapsed_time(ev2) / 1000.0
                    gpu_aggregation_time += ev2.elapsed_time(ev3) / 1000.0

            t_red0 = now_fn()
            perm_margs_cpu = perm_marginals_dev.detach().cpu()
            nf_p = int((~torch.isfinite(perm_margs_cpu)).sum().item())
            nonfinite_count += nf_p

            p_sum = float(perm_margs_cpu.sum().item())
            per_perm_sums.append(p_sum)
            tele_err = abs(p_sum - (v_full - v_empty)) if math.isfinite(p_sum) else float("nan")
            if math.isfinite(tele_err):
                max_telescoping_err = max(max_telescoping_err, tele_err)

            completed_perms += 1
            if timeout_sec is None or _total_elapsed() <= float(timeout_sec):
                completed_perms_within_budget += 1

            delta_w = perm_margs_cpu - mean_phi
            mean_phi.add_(delta_w / float(completed_perms))
            delta_w2 = perm_margs_cpu - mean_phi
            m2_phi.add_(delta_w * delta_w2)
            if antithetic:
                if pending_first_of_pair is None:
                    pending_first_of_pair = perm_margs_cpu.clone()
                else:
                    pair_avg = 0.5 * (pending_first_of_pair + perm_margs_cpu)
                    pending_first_of_pair = None
                    pair_units += 1
                    dp1 = pair_avg - pair_mean_phi
                    pair_mean_phi.add_(dp1 / float(pair_units))
                    dp2 = pair_avg - pair_mean_phi
                    pair_m2_phi.add_(dp1 * dp2)
            host_reduction_time += now_fn() - t_red0

    is_complete_estimate = (not oom_fatal) and (completed_perms == m_req)
    within_time_budget = (timeout_sec is None) or (_total_elapsed() <= float(timeout_sec))
    is_on_time_complete = is_complete_estimate and within_time_budget

    if oom_fatal:
        completion_status = "oom_failed"
    elif is_on_time_complete:
        completion_status = "completed_on_time"
    elif is_complete_estimate and not within_time_budget:
        completion_status = "completed_over_budget"
    elif completed_perms > 0:
        completion_status = "timeout_partial"
    else:
        completion_status = "over_budget_zero_perm"

    timeout_status = (not oom_fatal) and (not within_time_budget or timeout_hit)

    if completed_perms >= 1:
        phi_out: Optional[torch.Tensor] = mean_phi.clone()
        if antithetic:
            se_units = pair_units
            if pair_units >= 2:
                var_out: Optional[torch.Tensor] = (pair_m2_phi / float(pair_units - 1)).clamp_min(0.0)
                se_out: Optional[torch.Tensor] = torch.sqrt(var_out / float(pair_units))
            else:
                var_out = torch.zeros(n, dtype=torch.float64)
                se_out = torch.zeros(n, dtype=torch.float64)
        else:
            se_units = completed_perms
            if completed_perms >= 2:
                var_out = (m2_phi / float(completed_perms - 1)).clamp_min(0.0)
                se_out = torch.sqrt(var_out / float(completed_perms))
            else:
                var_out = torch.zeros(n, dtype=torch.float64)
                se_out = torch.zeros(n, dtype=torch.float64)
        s_sum = float(phi_out.sum().item())
        cons_err: Optional[float] = (
            abs(s_sum - (v_full - v_empty))
            if (math.isfinite(s_sum) and math.isfinite(v_full) and math.isfinite(v_empty))
            else None
        )
    else:
        se_units = 0
        phi_out = None
        var_out = None
        se_out = None
        s_sum = None
        cons_err = None

    exact_unique = compute_exact_unique_coalitions(
        perms_cpu,
        completed_perms,
        max_exact_players=max_exact_unique_players,
        aborted_perm=aborted_perm_row,
        aborted_prefix_len=aborted_prefix_len,
    )
    shared_ub = 2 + completed_perms * max(0, n - 1) + int(aborted_prefix_len)
    if exact_unique is not None:
        unique_cnt = int(exact_unique)
        unique_is_exact = True
    else:
        unique_cnt = int(shared_ub)
        unique_is_exact = False

    return StreamingShapleyResult(
        phi=phi_out,
        marginal_variance=var_out,
        standard_error=se_out,
        v_empty=v_empty,
        v_full=v_full,
        num_players=n,
        requested_permutations=m_req,
        completed_permutations=completed_perms,
        completed_permutations_within_budget=completed_perms_within_budget,
        aborted_perm_prefix_length=int(aborted_prefix_len),
        is_complete_estimate=is_complete_estimate,
        within_time_budget=within_time_budget,
        is_on_time_complete=is_on_time_complete,
        completion_status=completion_status,
        timeout_status=timeout_status,
        oom_status=oom_status,
        oom_retry_count=oom_retry_count,
        failed_oom_forward_states=failed_oom_states,
        failed_oom_batches=failed_oom_batches,
        initial_batch_size=init_bs,
        effective_batch_size=eff_bs,
        theoretical_coalition_space_size=theo_size,
        theoretical_coalition_space_log2=theo_log2,
        coalition_state_count=int(completed_perms * (n + 1)),
        shared_endpoint_coalition_upper_bound=int(shared_ub),
        unique_coalition_count=unique_cnt,
        unique_coalition_is_exact=unique_is_exact,
        physical_forward_states=int(physical_forward_states),
        actual_forward_batches=int(actual_forward_batches),
        shapley_sum=s_sum if (s_sum is not None and math.isfinite(s_sum)) else None,
        conservation_error=cons_err,
        max_perm_telescoping_error=float(max_telescoping_err) if math.isfinite(max_telescoping_err) else -1.0,
        per_permutation_sums=[float(x) for x in per_perm_sums if math.isfinite(x)],
        permutation_prefix_sha256=permutation_prefix_digest(perms_cpu, completed_perms),
        permutation_generation_time=float(perm_gen_time),
        coalition_construction_time=float(coalition_construction_time),
        local_forward_time=float(local_forward_time),
        gpu_aggregation_time=float(gpu_aggregation_time),
        host_reduction_time=float(host_reduction_time),
        aggregation_time=float(gpu_aggregation_time + host_reduction_time),
        sync_wait_time=float(sync_wait_time),
        nonfinite_value_count=int(nonfinite_count),
        antithetic=bool(antithetic),
        antithetic_pairing_rule="consecutive_pairs_even_M" if antithetic else "none",
        se_unit_count=int(se_units),
    )


__all__ = [
    "DualActivationCapture",
    "ExtendedPlayerBundle",
    "StreamingShapleyResult",
    "assert_bert_eval_mode",
    "build_ssp2_player_bundle",
    "build_top_layer_player_records",
    "capture_dual_layer_activations",
    "compute_fixed_class_margin",
    "compute_player_manifest_hash",
    "forward_b1_from_hook",
    "forward_cls_attention_only",
    "forward_hook_to_hook",
    "forward_l10_to_l11_cls",
    "forward_tail_from_last_hook_cls",
    "get_bert_extended_attention_mask",
    "permutation_prefix_digest",
    "run_streaming_permutation_shapley",
]
