"""Batched local residual Shapley. B counts non-endpoint evaluations."""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch


def credit_sum(x):
    """Accurately sum signed credits even when large terms nearly cancel."""
    return math.fsum(x.detach().cpu().double().tolist())


@dataclass
class M2Result:
    """Fully-auditable M2 output with decomposed timings and conservation checks."""

    phi: torch.Tensor                 # [M] float64 CPU
    proxy_c: torch.Tensor             # [M] float64 CPU  (frozen control variate)
    bias_b: float                     # scalar residual bias
    residual_mean: torch.Tensor       # [M] float64 CPU mean of X
    v_empty: float
    v_full: float
    num_players: int
    budget: int                       # non-endpoint evaluations
    num_sampled_coalitions: int       # sampled S count (each complement unit = 2)
    num_independent_units: int
    sampling: str                     # "independent" | "complement"
    proxy: str                        # "none" | "grad" | "ig4"
    conservation_error: float | None
    residual_conservation_error: float | None
    max_residual_endpoint_error: float
    mean_standard_error: float | None
    physical_forward_states: int
    local_forward_time: float
    coalition_construction_time: float
    aggregation_time: float
    nonfinite_value_count: int
    oom_retry_count: int
    effective_batch_size: int
    completion_status: str
    seed: int
    batches: int
    failed_states: int
    extended_retry: bool = False
    initial_gap: float = 0.


def size_distribution_tensor(m: int, device: torch.device) -> torch.Tensor:
    """Normalized q(k) for k=1..M-1 (CPU float64), matching estimators.size_distribution."""
    if m < 2:
        raise ValueError("q is defined for M>=2")
    k = np.arange(1, m, dtype=np.float64)
    q = 1.0 / np.sqrt(k * (m - k))
    q /= q.sum()
    return torch.from_numpy(q).to(device=device, dtype=torch.float64)


def sample_size_sequence(m: int, num_units: int, seed: int, complement: bool) -> torch.Tensor:
    """Deterministic sizes k drawn from q(k), one per independent unit.

    For complement mode each unit is a pair (S, N\\S), so we draw ``num_units``
    sizes and later pair each with its complement; the complement's own size is
    ``m - k`` (which satisfies q(k) = q(m-k), the symmetry the estimator relies on).
    """
    if m < 2:
        raise ValueError("M2 sampling requires M>=2")
    q = size_distribution_tensor(m, torch.device("cpu"))
    rng = np.random.default_rng(seed)
    sizes = rng.choice(np.arange(1, m, dtype=np.int64), size=num_units, p=q.numpy())
    return torch.from_numpy(sizes.astype(np.int64))



def projector(ps):
    """Pack by position once. [T,B,K] @ [T,K,d] avoids [B,M,d]."""
    m, t = ps.num_players, len(ps.h_ref)
    pos = ps.positions.long()
    order = pos.argsort(stable=True)
    counts = torch.bincount(pos.cpu(), minlength=t)
    width = max(1, int(counts.max()))
    slot = torch.arange(width)[None, :]
    index = torch.where(slot < counts[:, None],
                        (counts.cumsum(0)-counts)[:, None] + slot, m).to(ps.device)
    rows = torch.cat([order, order.new_tensor([m])])[index]
    inc = ps.gather_increments(order, out_dtype=torch.float64) if m else ps.h_ref.new_empty((0, ps.h_ref.size(1))).double()
    packed = torch.cat([inc, inc.new_zeros((1, inc.size(1)))])[index]
    base = ps.h_ref.double()

    def project(mask):
        padded = torch.nn.functional.pad(mask.double(), (0, 1))
        weights = padded[:, rows].transpose(0, 1)
        return (base + torch.bmm(weights, packed).transpose(0, 1)).to(ps.dtype)
    return project


def masks(m, units, seed, paired, device):
    """Fixed RNG blocks independent of the forward batch size and OOM retries."""
    sizes = sample_size_sequence(m, units, seed, paired)
    gen = torch.Generator(device=device).manual_seed(seed ^ 0x5F3759DF)
    for ks in sizes.split(64):
        keys = torch.rand((len(ks), m), device=device, generator=gen, dtype=torch.float64)
        mask = keys.argsort(1).argsort(1) < ks.to(device)[:, None]
        yield torch.stack((mask, ~mask), 1).flatten(0, 1) if paired else mask


def extended_reduction(c, empty, full, q, blocks, outputs, units, paired):
    """Replay the identical estimator on AutoDL Linux with extended precision."""
    ld = np.longdouble
    c = c.detach().cpu().numpy().astype(ld)
    m = len(c)
    q = q.cpu().numpy().astype(ld)
    empty, full = ld(float(empty)), ld(float(full))
    bias = (full-empty-c.sum())/m
    total = np.zeros_like(c)
    squares = np.zeros_like(c)
    count = 0
    for mask, values in zip(blocks, outputs, strict=True):
        f = mask.cpu().numpy().astype(ld)
        k = f.sum(axis=1).astype(np.int64)
        r = values.cpu().numpy().astype(ld)-empty-(f @ c)-k*bias
        terms = (r/q[k-1])[:, None]*(f/k[:, None]-(1-f)/(m-k)[:, None])
        u = terms.reshape(-1, 2, m).mean(axis=1) if paired else terms
        count += len(u)
        total += u.sum(axis=0)
        squares += (u*u).sum(axis=0)
    if count != units:
        raise RuntimeError("Incomplete extended precision replay")
    mean = total/units
    phi = c+bias+mean
    se = None
    if units > 1:
        var = np.maximum(0, (squares-units*mean**2)/(units-1))
        se = float(np.sqrt(var/units).mean())
    return (torch.from_numpy(phi.astype(np.float64)), torch.from_numpy(mean.astype(np.float64)),
            float(bias), float(abs(full-empty-c.sum()-m*bias)), se)


@torch.no_grad()
def run_m2(player_set, value_fn, *, proxy_c, budget=512, sampling="independent",
           seed=0, batch_size=128, proxy="none"):
    ps = player_set
    m, device = ps.num_players, ps.device
    paired = sampling == "complement"
    if sampling not in ("independent", "complement") or budget < 1 or batch_size < 1 or (paired and budget % 2):
        raise ValueError("Bad sampling budget")
    c = proxy_c.detach().to(device, torch.float64)
    if c.shape != (m,) or not torch.isfinite(c).all():
        raise ValueError("Bad proxy")
    batch, retries, batches, failed = batch_size, 0, 0, 0
    forward = construction = reduction = 0.

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    t = clock()
    project = projector(ps)
    construction += clock()-t

    def evaluate(block, endpoints=False):
        nonlocal batch, retries, batches, failed, forward, construction
        offset, vals = 0, []
        while offset < len(block):
            # Match the separate original/reference captures, including the
            # matrix shapes used by the next BERT block and dynamic SAE TopK.
            width = 1 if endpoints else batch
            chunk = block[offset:offset+width]
            start = clock()
            try:
                h = project(chunk)
                if endpoints:
                    target = torch.stack((ps.h_ref, ps.h_orig))[offset:offset+len(chunk)]
                    torch.testing.assert_close(h, target, atol=1e-4, rtol=1e-5)
                    h = target
                mid = clock()
                construction += mid-start
                y = value_fn(h).reshape(len(chunk)).double()
                if not torch.isfinite(y).all():
                    raise FloatingPointError("Nonfinite local game")
                forward += clock()-mid
                vals.append(y)
                batches += 1
                offset += len(chunk)
                del h, y
            except torch.cuda.OutOfMemoryError:
                if width == 1:
                    raise
                failed += len(chunk)
                retries += 1
                batch //= 2
                h = y = None
        return torch.cat(vals)

    empty, full = evaluate(torch.arange(2, device=device)[:, None].expand(2, m), True)
    delta = full-empty
    proxy_total = credit_sum(c)
    b = (delta-proxy_total)/max(m, 1)
    ep_err = abs(float(delta-proxy_total-m*b))
    if ep_err > 1e-7 and m < 2:
        raise ValueError("Inconsistent residual endpoints")
    n = budget if m >= 2 else 0
    units = n//(2 if paired else 1)
    sums, squares = torch.zeros_like(c), torch.zeros_like(c)
    compensation = torch.zeros_like(c)
    sampled_masks, outputs = [], []
    if units:
        q = size_distribution_tensor(m, device)
        before = clock()
        for mask in masks(m, units, seed, paired, device):
            construction += clock()-before
            values = evaluate(mask)
            sampled_masks.append(mask)
            outputs.append(values)
            start = clock()
            k = mask.sum(1)
            f = mask.double()
            e = values-empty-(f@c)-k.double()*b
            x = (e/q[k-1])[:, None] * (f/k[:, None]-(1-f)/(m-k)[:, None])
            u = x.reshape(-1, 2, m).mean(1) if paired else x
            # Neumaier accumulation across independent blocks. No rescaling
            # or adjustment of the output to force a conservation check.
            block = u.sum(0)
            updated = sums + block
            compensation += torch.where(sums.abs() >= block.abs(),
                                        (sums-updated)+block, (block-updated)+sums)
            sums = updated
            squares += u.square().sum(0)
            before = clock()
            reduction += before-start
    mean = (sums+compensation)/max(units, 1)
    phi = c+b+mean
    if not torch.isfinite(phi).all():
        raise FloatingPointError("Nonfinite M2")
    se = None
    if units > 1:
        var = ((squares-units*mean.square())/(units-1)).clamp_min(0)
        se = float((var/units).sqrt().mean())
    initial_gap = credit_sum(phi)-float(delta)
    retry = bool(units and (abs(initial_gap)>1e-4 or ep_err>1e-7 or abs(credit_sum(mean))>1e-4))
    if retry:
        start = clock()
        phi, mean, b, ep_err, se = extended_reduction(
            c, empty, full, q, sampled_masks, outputs, units, paired)
        reduction += clock()-start
        if not torch.isfinite(phi).all() or ep_err > 1e-7:
            raise FloatingPointError(f"Extended M2 reduction failed, endpoint error={ep_err}")
    return M2Result(phi.cpu(), c.cpu(), float(b), mean.cpu(), float(empty), float(full),
                    m, budget, n, units, sampling, proxy, abs(credit_sum(phi)-float(delta)),
                    abs(credit_sum(mean)), ep_err, se, n+2, forward, construction,
                    reduction, 0, retries, batch, "complete", seed, batches, failed, retry, initial_gap)


@torch.enable_grad()
def grad_proxy(bundle, downstream_scalarizer, value_fn, *, ig4=False, ig_steps=4):
    ps = bundle.player_set
    ref, orig = ps.h_ref.detach(), ps.h_orig.detach()
    steps = ig_steps if ig4 else 1
    acc = torch.zeros_like(ref, dtype=torch.float64)
    for i in range(steps):
        h = torch.lerp(ref, orig, (i+.5)/steps).requires_grad_(True)
        y = value_fn(h.unsqueeze(0)).sum()
        acc += torch.autograd.grad(y, h)[0].detach().double()/steps
    inc = ps.gather_increments(torch.arange(ps.num_players, device=ps.device), out_dtype=torch.float64)
    return (acc[ps.positions.long()]*inc).sum(-1).cpu()
