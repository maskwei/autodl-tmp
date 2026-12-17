"""Production local estimators shared by checkpoint calibration and D12."""
import time
import torch
from sfc_alti.ssp_propagation.local_games import run_streaming_permutation_shapley
from sfc_alti.ssp_feasibility.local_forward import (
    forward_hook_to_hook, forward_from_hook_to_logits, compute_fixed_class_margin)
from sfc_alti.ssp_input.games import close
from .methods import method
from .sampling import credit_sum, grad_proxy, run_m2


def sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def make_value_fn(model, layer, mask, cap, downstream, top: bool):
    """Return the fixed local game scalarizer ``h -> [B]`` for this layer."""
    if top:
        def v(h):
            return compute_fixed_class_margin(
                forward_from_hook_to_logits(model, layer, h, mask), cap.target_class)
    else:
        def v(h):
            out = forward_hook_to_hook(model, layer, layer + 1, h, mask)
            return downstream(out)
    return v



def estimate(bundle, value, name, seed, batch, expected, top=False):
    ps = bundle.player_set
    spec = method(name)
    t = sync_time()
    audit = dict(name=name, seed=seed, players=ps.num_players, manifest=bundle.player_manifest_hash,
                 backward=0, proxy_s=0., failed_states=0, retries=0, endpoints=list(expected))
    if top or spec.family == "M0":
        p = 64 if top else spec.permutations
        with torch.no_grad():
            res = run_streaming_permutation_shapley(ps, value, num_permutations=p, seed=seed,
                    antithetic=False if top else spec.antithetic, batch_size=batch, timeout_sec=None,
                    max_exact_unique_players=0)
        if (not res.is_complete_estimate or res.completed_permutations != p or
                res.nonfinite_value_count or res.max_perm_telescoping_error>1e-3):
            raise RuntimeError(f"Incomplete permutation estimate: {res.completion_status}")
        phi = res.phi
        audit.update(permutations=p, batches=res.actual_forward_batches, failed_states=res.failed_oom_forward_states,
                     se_units=res.se_unit_count)
    else:
        steps = {"none":0, "grad":1, "ig4":4}[spec.proxy]
        c = (grad_proxy(bundle, None, value, ig4=steps==4) if steps else
             torch.zeros(ps.num_players, dtype=torch.float64))
        audit.update(proxy_s=sync_time()-t, backward=steps, proxy=spec.proxy)
        if spec.family == "M1":
            with torch.no_grad():
                ends = value(torch.stack([ps.h_ref, ps.h_orig])).double().cpu().tolist()
            close(ends, expected, "M1 endpoints")
            phi, res = c, None
            audit.update(states=steps+2, batches=steps+1)
        else:
            draw_seed = seed + spec.budget*1000003 + int(spec.sampling=="complement")
            res = run_m2(ps, value, proxy_c=c, budget=spec.budget, sampling=spec.sampling,
                         seed=draw_seed, batch_size=batch, proxy=spec.proxy)
            phi = res.phi
            audit.update(draw_seed=draw_seed, sampled=res.num_sampled_coalitions, sampling=spec.sampling,
                         se_units=res.num_independent_units, mean_se=res.mean_standard_error,
                         bias_b=res.bias_b, batches=res.batches+steps, failed_states=res.failed_states,
                         endpoint_error=res.max_residual_endpoint_error,
                         residual_sum_error=res.residual_conservation_error,
                         extended_retry=res.extended_retry, initial_gap=res.initial_gap,
                         measured_gap=res.conservation_error)
    if res is not None:
        audit.update(measured_endpoints=[res.v_empty, res.v_full],
                     endpoint_max_abs_error=max(abs(res.v_empty-expected[0]), abs(res.v_full-expected[1])))
        audit.update(states=res.physical_forward_states+audit["backward"], retries=res.oom_retry_count,
                     construction_s=res.coalition_construction_time, forward_s=res.local_forward_time,
                     reduction_s=res.aggregation_time)
    phi = phi.detach().cpu().double()
    if not torch.isfinite(phi).all():
        raise FloatingPointError(name)
    total = credit_sum(phi)
    gap = total-(expected[1]-expected[0])
    audit.update(raw_gap=gap, credit_l1=float(phi.abs().sum()), credit_max=float(phi.abs().max()) if phi.numel() else 0.,
                 naive_sum=float(phi.sum()), accurate_sum=total)
    if res is not None:
        try:
            close([res.v_empty, res.v_full], expected, "local endpoints")
            close(gap, 0., "credit conservation", 2e-3)
        except AssertionError as exc:
            raise FloatingPointError(f"{exc}\nLayer audit: {audit}") from exc
    share = phi[ps.type_codes.cpu()!=0].abs().sum()/phi.abs().sum().clamp_min(1e-30)
    audit.update(raw_gap=gap, residual_share=float(share), wall_s=sync_time()-t)
    return phi, audit
