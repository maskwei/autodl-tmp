"""CUDA-synchronized GPU wall-clock & peak-memory profiler plus theoretical FLOPs analysis."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, Optional

import torch

from .local_forward import (
    forward_b1_from_hook,
    forward_tail_from_last_hook_cls,
    get_bert_extended_attention_mask,
)


def sync_cuda(device: torch.device) -> None:
    """Synchronize CUDA stream before/after timing boundaries."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class MethodTimingRecord:
    """Decomposed wall-clock & GPU-event timings and peak GPU memory for one `(sample, slice, method)` run.

    Note: `total_wall_clock_time` is the sole authoritative end-to-end synchronized cost metric.
    `coalition_construction_time`, `local_forward_time`, and `gpu_aggregation_time` are measured
    via asynchronous CUDA Events on GPU (and CPU perf_counter on CPU) and may overlap with CPU
    preparation or `sync_wait_time`; they must NOT be summed as an alternative to `total_wall_clock_time`.
    """

    reference_forward_time: float = 0.0
    sae_encoding_time: float = 0.0
    ranking_time: float = 0.0
    player_construction_time: float = 0.0
    coalition_construction_time: float = 0.0
    local_forward_time: float = 0.0
    gpu_aggregation_time: float = 0.0
    host_reduction_time: float = 0.0
    aggregation_time: float = 0.0       # gpu_aggregation_time + host_reduction_time (excludes pre-sync GPU wait)
    sync_wait_time: float = 0.0         # host time spent inside cuda.synchronize() waiting on queued kernels
    total_wall_clock_time: float = 0.0
    gpu_baseline_memory_bytes: Optional[int] = None
    gpu_peak_memory_bytes: Optional[int] = None
    gpu_incremental_peak_bytes: Optional[int] = None


class StageTimer:
    """Context-managed CUDA-synchronized timer and peak VRAM tracker."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.record = MethodTimingRecord()
        self._wall_start: Optional[float] = None

    def begin_total(self) -> None:
        sync_cuda(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            self.record.gpu_baseline_memory_bytes = int(torch.cuda.memory_allocated(self.device))
        self._wall_start = time.perf_counter()

    def end_total(self) -> MethodTimingRecord:
        sync_cuda(self.device)
        if self._wall_start is not None:
            self.record.total_wall_clock_time = time.perf_counter() - self._wall_start
        if self.device.type == "cuda":
            peak = int(torch.cuda.max_memory_allocated(self.device))
            base = int(self.record.gpu_baseline_memory_bytes or 0)
            self.record.gpu_peak_memory_bytes = peak
            self.record.gpu_incremental_peak_bytes = max(0, peak - base)
        return self.record

    def measure_into(self, field_name: str, fn):
        """Synchronize, run `fn()`, synchronize, and add elapsed seconds to `record.<field_name>`."""
        sync_cuda(self.device)
        t0 = time.perf_counter()
        result = fn()
        sync_cuda(self.device)
        elapsed = time.perf_counter() - t0
        setattr(self.record, field_name, float(getattr(self.record, field_name)) + elapsed)
        return result


def run_gpu_warmup(
    model,
    device: torch.device,
    warmup_batches: int = 3,
    batch_size: int = 32,
    seq_len: int = 24,
) -> Dict[str, Any]:
    """Run dummy local-forward warmup batches before S1 timing to exclude CUDA kernel init overhead."""
    d = int(model.config.hidden_size)
    L = int(model.config.num_hidden_layers)
    dtype = next(model.parameters()).dtype
    n_warm = max(0, int(warmup_batches))
    if n_warm == 0:
        return {"warmup_batches": 0, "warmup_wall_sec": 0.0}

    b = max(1, min(int(batch_size), 64))
    t = max(4, int(seq_len))
    sync_cuda(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        dummy_cls = torch.zeros((b, d), device=device, dtype=dtype)
        dummy_seq = torch.zeros((b, t, d), device=device, dtype=dtype)
        dummy_mask = torch.ones((1, t), device=device, dtype=torch.long)
        ext_mask = get_bert_extended_attention_mask(model, dummy_mask, dtype=dtype)
        for _ in range(n_warm):
            _ = forward_tail_from_last_hook_cls(model, dummy_cls)
            if L >= 2:
                _ = forward_b1_from_hook(model, dummy_seq, ext_mask, target_class=0)
    sync_cuda(device)
    elapsed = time.perf_counter() - t0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return {
        "warmup_batches": n_warm,
        "warmup_batch_size": b,
        "warmup_seq_len": t,
        "warmup_wall_sec": float(elapsed),
    }


def estimate_segment_forward_flops(
    slice_name: str,
    seq_len: int,
    evaluated_coalitions: int,
    hidden_size: int = 768,
    intermediate_size: int = 3072,
    dict_size: int = 12288,
    include_sae_encode: bool = False,
) -> Dict[str, int]:
    """Leading-order theoretical FLOPs (1 MAC = 2 FLOPs) to report separately from GPU wall-clock time."""
    T = int(seq_len)
    C = max(0, int(evaluated_coalitions))
    d = int(hidden_size)
    m = int(intermediate_size)
    M = int(dict_size)

    # Top-layer [CLS] MLP + Pooler + Classifier per state:
    # W1 [d -> m] (2 d m) + W2 [m -> d] (2 m d) + Pooler [d -> d] (2 d^2) + Classifier [d -> 2] (4 d)
    cls_tail_per_state = 4 * d * m + 2 * (d**2) + 4 * d

    if slice_name == "A":
        per_state = cls_tail_per_state
        # Dual input (x and x0) on 1 [CLS] row: encode (2 * 2 d M) + decode (2 * 2 M d) = 8 d M
        sae_encode_decode_flops = 8 * d * M if include_sae_encode else 0
    elif slice_name == "B1":
        # L10 FFN across T tokens: 4 T d m
        # L11 Self-Attention across T tokens: Q,K,V,O projections (8 T d^2) + QK^T & PV (4 T^2 d)
        # Plus L11 [CLS] tail: cls_tail_per_state
        per_state = 4 * T * d * m + 8 * T * (d**2) + 4 * (T**2) * d + cls_tail_per_state
        # Dual input (x and x0) across T valid tokens: encode (4 T d M) + decode (4 T M d) = 8 T d M
        sae_encode_decode_flops = 8 * T * d * M if include_sae_encode else 0
    else:
        raise ValueError(f"Unknown slice_name for FLOPs estimate: {slice_name!r}")

    local_fwd_flops = C * per_state
    return {
        "per_coalition_state_flops": int(per_state),
        "sae_dual_encode_decode_flops": int(sae_encode_decode_flops),
        "total_local_forward_flops": int(local_fwd_flops),
        "total_estimated_flops": int(local_fwd_flops + sae_encode_decode_flops),
    }
