"""41 raw game. One streaming call per permutation, with shared endpoint values."""
import hashlib
import time
import numpy as np
import torch
from sfc_alti.ssp_propagation import runner as r
from sfc_alti.ssp_propagation.local_games import (
    build_ssp2_player_bundle, run_streaming_permutation_shapley)
from sfc_alti.ssp_feasibility.local_forward import (
    forward_hook_to_hook, forward_from_hook_to_logits, compute_fixed_class_margin)
from .samples import encode
from .checkpoint import Journal

def scalarizer(bundle, phi, sae, profile=None):
    """Fixed downstream multipliers. Project residuals independently per position."""
    ps = bundle.player_set
    n = 1 if ps.cls_only else ps.seq_len
    ref = ps.h_ref[:n]
    pos, fid = ps.positions, ps.feature_ids
    credit = phi.to(ref.device, torch.float64)
    feat = ps.type_codes == 0
    p, f = pos[feat], fid[feat]
    source = ps.h_orig if sae is None else bundle.sae_a_orig
    baseline = ps.h_ref if sae is None else bundle.sae_a_ref
    delta = source[p, f].double() - baseline[p, f].double()
    if (delta == 0).any():
        raise ValueError("Zero feature delta in Full player set")
    weights = credit[feat] / delta
    if sae is None:
        w = torch.zeros_like(ref, dtype=torch.float64)
        w[p, f] = weights
        def dense(z):
            return ((z[:, :n].double() - ref) * w).sum((1, 2))
        return dense

    a0 = bundle.sae_a_ref[:n]
    e0 = bundle.sae_e_ref[:n]
    de = bundle.sae_e_orig[:n].double() - e0.double()
    q = pos[~feat]
    proj = torch.zeros_like(de)
    proj[q] = de[q] * (credit[~feat] / de[q].square().sum(1))[:, None]
    if not torch.isfinite(proj).all():
        raise ValueError("Invalid residual projection")

    def sparse(z):
        z = z[:, :n]
        if profile is None:
            a = sae.encode(z)
        else:
            t = sync_time()
            pre = sae.pre_activation(z)
            u = sync_time()
            a = sae.keep_top(pre, sae.k_int)
            v = sync_time()
            profile["encoding_s"] += u-t
            profile["topk_s"] += v-u
        # Dynamic TopK on every coalition, including transient features.
        residual = z - sae.decode(a)
        return (((a[:, p, f].double() - a0[p, f]) * weights).sum(1)
                + ((residual.double() - e0) * proj).sum((1, 2)))
    return sparse


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()




class InterruptedTest(Exception):
    """Controlled interruption for server preflight."""


class Exhausted(RuntimeError):
    """Sampler exhausted its fallback chain including batch one."""


def check(values, expected, name):
    np.testing.assert_allclose(values, expected, atol=1e-3, rtol=0, equal_nan=False, err_msg=name)


def sample_layer(ps, game, expected, step, journal, partial, interrupt, progress):
    """Use the exact CPU randperm stream and online mean of the full estimator."""
    n = ps.num_players
    if n < 2:
        raise ValueError("Unexpected degenerate BERT player set")
    rng = torch.Generator(device="cpu").manual_seed(step["seed"])
    mean = torch.zeros(n, dtype=torch.float64)
    path = f'perm{step["layer"]}'
    prev = journal.load(path) if partial else None
    endpoints = None
    if prev:
        step_base = step["base_s"]
        assert all(step[k] == prev["step"][k] for k in ("manifest","seed","requested","players"))
        step.update(prev["step"])
        step["base_s"] = step_base
        rng.set_state(prev["rng"])
        mean = prev["mean"]
        endpoints = prev["endpoints"].to(ps.device)
        check(endpoints.cpu().numpy(), expected, path)
        assert len(step["orders"]) == step["completed"] == len(step["permutation_s"])
        assert mean.numel() == n and torch.isfinite(mean).all()
    start = sync_time()
    io = journal.io
    carry = step["sampling_s"]
    for i in range(step["completed"], step["requested"]):
        t = sync_time()
        progress["perm_start"] = t
        progress["lower_s"] = step["base_s"] + step["sampling_s"]
        order = torch.randperm(n, generator=rng).unsqueeze(0)
        # The sampler calls value_fn on [empty,full] first, then the interior chunks.
        first = True
        cached = endpoints is not None

        def value(h):
            nonlocal endpoints, first
            if first:
                first = False
                assert len(h) == 2
                if endpoints is None:
                    endpoints = game(h).detach().clone().reshape(-1)
                return endpoints
            return game(h)

        res = run_streaming_permutation_shapley(
            ps, value, num_permutations=1, precomputed_perms=order, seed=step["seed"],
            timeout_sec=None, batch_size=step["batch"], max_exact_unique_players=0)
        if res.oom_retry_count:
            step["fallback"].append(dict(permutation=i,initial=step["batch"],
                attempted=[b for b in (128,64,32,16,8,4,2,1) if res.effective_batch_size<=b<=step["batch"]],
                failed_states=res.failed_oom_forward_states, retries=res.oom_retry_count))
        step["batch"] = res.effective_batch_size
        step["retries"] += res.oom_retry_count
        step["states"] += res.physical_forward_states - 2*int(cached)
        if res.completion_status == "oom_failed":
            assert step["batch"] == 1
            raise Exhausted(path)
        if not res.is_complete_estimate or res.nonfinite_value_count or res.max_perm_telescoping_error > 1e-3:
            raise FloatingPointError(path)
        check([res.v_empty,res.v_full], expected, path)
        mean.add_((res.phi.double()-mean)/(i+1))
        step["completed"] = i+1
        step["orders"].append(res.permutation_prefix_sha256)
        step["forward_s"] += res.local_forward_time
        step["construction_s"] += res.coalition_construction_time
        step["aggregation_s"] += res.aggregation_time
        step["permutation_s"].append(sync_time()-t)
        step["sampling_s"] = sync_time()-start+carry-(journal.io-io)
        step["peak_mb"] = max(step["peak_mb"], torch.cuda.max_memory_allocated()/2**20)
        progress["lower_s"] = step["base_s"] + step["sampling_s"]
        progress.pop("perm_start",None)
        if partial:
            journal.put(path, dict(mean=mean, rng=rng.get_state(), step=step, endpoints=endpoints.cpu()))
            if interrupt and step["layer"]==10 and i == 0:
                raise InterruptedTest()
    assert step["states"] == 2 + (n-1)*step["requested"]
    step["endpoints"] = endpoints.cpu().tolist()
    return mean


def evaluate(a, cap, mask, layer, scores, cuts, batch):
    start = sync_time()
    effects, inserted = [], []
    for dest, base, other, sign, margin in (
        (effects, cap.h_orig, cap.h_ref, -1, cap.original_margin),
        (inserted, cap.h_ref, cap.h_orig, 1, cap.reference_margin)):
        i = 0
        while i < len(cuts):
            chunk = cuts[i:i+batch]
            try:
                h = base[layer].repeat(len(chunk),1,1)
                for j, pos in enumerate(chunk):
                    h[j,pos] = other[layer][pos]
                logits = forward_from_hook_to_logits(a.model,layer,h,mask)
                dest.extend((sign*(compute_fixed_class_margin(logits,cap.target_class)-margin)).tolist())
                i += len(chunk)
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch //= 2
                torch.cuda.empty_cache()
    pred = np.array([scores[s].sum() for s in cuts])
    assert np.isfinite([effects, inserted, pred]).all()
    scale = float(np.mean(np.abs(effects)))
    mae = float(np.mean(np.abs(pred-effects)))
    return dict(effects=effects, insertions=inserted, predictions=pred.tolist(), effect_scale=scale,
                mae=mae, nmae=mae/scale if scale else None, insertion_mae=float(np.mean(np.abs(pred-inserted))),
                evaluation_s=sync_time()-start)


@torch.inference_mode()
def measure(a, sample, text, rep, depth, seed, cfg, progress, emit, *,
            root=None, token="", resume=True, mode="full", interrupt=False,
            force_partial=False, partial_ok=True, batch=None):
    journal = Journal(root, token, resume)
    n, first = sample["length"], 12-depth
    batch = batch or cfg.batch
    torch.cuda.reset_peak_memory_stats()
    start = sync_time()
    x, ref = encode(a, sample, text)
    cap = r.capture_dual_layer_activations(a.model,x,ref,layers=list(range(first,12)))
    mask = r.get_bert_extended_attention_mask(a.model,cap.attention_mask,dtype=torch.float32)
    capture = sync_time()-start
    initial_capture = capture
    assert np.isfinite([cap.original_margin,cap.reference_margin]).all()
    steps, downstream, cumulative = [], None, capture
    profile_target = {}
    profiling = mode == "profile"
    for layer in range(11, first-1, -1):
        top = layer == 11
        sae = a.saes[layer] if rep == "SAE" else None
        count = (cfg.top if top else cfg.inner) if mode=="full" else (2 if top or mode=="smoke" else 1)
        expected = (cap.reference_margin,cap.original_margin) if top else (0.0,cap.delta_margin)
        previous = journal.load(f"layer{layer}")
        t = sync_time()
        bundle = build_ssp2_player_bundle(rep,layer,top,cap.h_orig[layer],cap.h_ref[layer],
                                         [0] if top else range(n),sae=sae,sep_position=n-1)
        ps = bundle.player_set
        step = dict(layer=layer, players=ps.num_players, manifest=bundle.player_manifest_hash,
                    seed=1043+seed if top else 42+seed+10000*(10-layer), requested=count,
                    completed=0, orders=[], permutation_s=[], states=0, retries=0, batch=batch, fallback=[],
                    player_s=sync_time()-t, sampling_s=0.0, construction_s=0.0, forward_s=0.0,
                    aggregation_s=0.0, transformer_s=0.0, encoding_s=0.0, topk_s=0.0,
                    scalar_s=0.0, peak_mb=0.0, base_s=cumulative)
        progress["active"] = step
        if mode=="smoke":
            restored = ps.h_ref.double().cpu().clone()
            if sae is None:
                restored[ps.positions.cpu(),ps.feature_ids.cpu()] += ps.activation_diffs.double().cpu()
            else:
                restored.index_add_(0,ps.positions.cpu(),ps.dense_increments.double().cpu())
            size = 1 if top else n
            np.testing.assert_allclose(restored[:size].numpy(),ps.h_orig[:size].cpu().numpy(),
                                       atol=2e-5,rtol=1e-5)

        def game(h):
            if profiling:
                before = sync_time()
            if top:
                out = compute_fixed_class_margin(forward_from_hook_to_logits(a.model,layer,h,mask),cap.target_class)
            else:
                out = forward_hook_to_hook(a.model,layer,layer+1,h,mask)
            if profiling:
                mid = sync_time()
                step["transformer_s"] += mid-before
            if not top:
                if profiling:
                    profile_target.update(encoding_s=0.0, topk_s=0.0)
                out = downstream(out)
                if profiling:
                    for k in ("encoding_s","topk_s"):
                        step[k] += profile_target[k]
            if profiling:
                step["scalar_s"] += sync_time()-mid
            return out

        if previous:
            assert previous["step"]["manifest"] == step["manifest"]
            step, phi = previous["step"], previous["phi"]
            assert hashlib.sha256(phi.numpy().tobytes()).hexdigest() == step["phi_hash"]
            assert step["completed"] == count and step["requested"] == count
            assert not steps or abs(step["base_s"]-step["player_s"]-cumulative)<1e-6
            capture = previous["capture"]
            check(step["endpoints"],expected,f"L{layer} restored")
            cumulative = step["cumulative_s"]
        else:
            if mode in ("probe","profile"):
                small = torch.stack([ps.h_ref,ps.h_orig])
                check(game(small[:,:1] if top else small).cpu().reshape(-1).tolist(),expected,"mini")
                for k in ("transformer_s","encoding_s","topk_s","scalar_s"):
                    step[k] = 0.0
            step["base_s"] = cumulative + step["player_s"]
            partial = partial_ok and (force_partial or (n>=256 and mode=="full"))
            phi = sample_layer(ps,game,expected,step,journal,partial,interrupt,progress)
            t = sync_time()
        feature = ps.type_codes.cpu()==0
        scores = np.bincount(ps.positions.cpu().numpy(),weights=phi.numpy(),minlength=n)
        assert np.isfinite(scores).all() and torch.isfinite(phi).all()
        check([phi.sum().item(),scores.sum()], [cap.delta_margin]*2, f"L{layer} conservation")
        if layer > first:
            downstream = scalarizer(bundle,phi,sae,profile_target if profiling else None)
            if mode=="smoke":
                size = 1 if top else n
                mixed = ps.h_ref[:size].repeat(size,1,1)
                ids = torch.arange(size,device=mixed.device)
                mixed[ids,ids] = ps.h_orig[:size]
                check(downstream(mixed).cpu().numpy(), scores[:size], "position")
        if not previous:
            step.update(residual_abs_share=float(phi[~feature].abs().sum()/phi.abs().sum().clamp_min(1e-12)),
                        conservation_error=abs(phi.sum().item()-cap.delta_margin),
                        endpoint_error=float(np.max(np.abs(np.subtract(step["endpoints"],expected)))),
                        near_zero_count=int((ps.activation_diffs[ps.type_codes==0].abs()<1e-5).sum()),
                        phi_hash=hashlib.sha256(phi.numpy().tobytes()).hexdigest())
            cumulative = step["base_s"]+step["sampling_s"]+(sync_time()-t)
            step.update(cumulative_s=cumulative, layer_s=cumulative-(steps[-1]["cumulative_s"] if steps else capture))
            journal.put(f"layer{layer}", dict(step=step,phi=phi,positions=ps.positions.cpu(),
                        feature_ids=ps.feature_ids.cpu(),types=ps.type_codes.cpu(),capture=capture))
        if previous and layer>first:
            # Validate the reconstructed downstream map against the saved endpoint game.
            check(downstream(torch.stack([ps.h_ref,ps.h_orig])).cpu().tolist(),
                  [0,cap.delta_margin], f"L{layer} restored scalarizer")
        if previous:
            journal.restore += sync_time()-t + (initial_capture if top else 0)
        steps.append(step)
        progress["lower_s"] = cumulative
        d = 12-layer
        if d == depth or (d%2==0 and mode in ("full","smoke") and cfg.shared and progress.get("shared",True)):
            rec = dict(depth=d, rep=rep, seed_index=seed, target_class=cap.target_class,
                       scores=scores.tolist(), seconds=cumulative, capture_s=capture,
                       layers=list(steps), status="complete", peak_mb=max(s["peak_mb"] for s in steps),
                       write_s=journal.io, restore_s=journal.restore, restored_snapshots=journal.resumed)
            if mode=="full":
                rec.update(evaluate(a,cap,mask,layer,scores,sample["subsets"],batch))
            emit(rec)
            torch.cuda.reset_peak_memory_stats()
    return steps
