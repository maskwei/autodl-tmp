"""Run from SFC-ALTI root on AutoDL. See --help. No changes to v2 runs."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sfc_alti.ssp_propagation import runner as r
from sfc_alti.ssp_propagation.config import load_ssp2_config
from sfc_alti.ssp_propagation.local_games import (
    build_ssp2_player_bundle, run_streaming_permutation_shapley,
)
from sfc_alti.ssp_feasibility.local_forward import (
    forward_hook_to_hook, forward_from_hook_to_logits, compute_fixed_class_margin,
)

BUDGET = 60.0
OLD = ROOT / "results/ssp_propagation_v2/research"
GROUPS = {k: OLD / f"ssp_v2_{k}_k64_ma64_mi32_sa1043_si42_r5"
          for k in ("p2", "p4_long8")}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def scalarizer(bundle, phi, sae):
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
        a = sae.encode(z)
        # Dynamic TopK on every coalition, including transient features.
        residual = z - sae.decode(a)
        return (((a[:, p, f].double() - a0[p, f]) * weights).sum(1)
                + ((residual.double() - e0) * proj).sum((1, 2)))
    return sparse


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def measure(assets, row, rep, depth, seed, record, smoke=False):
    model = assets.model
    first = 12 - depth
    torch.cuda.reset_peak_memory_stats()
    start = sync_time()
    orig = r.encode_single_row(assets.tokenizer, row, assets.base_cfg, assets.device)
    ref, _ = r._single_mask_reference(orig, assets.tokenizer)
    cap = r.capture_dual_layer_activations(model, orig, ref, layers=list(range(first, 12)))
    mask = r.get_bert_extended_attention_mask(model, cap.attention_mask, dtype=torch.float32)
    length = len(cap.h_orig[first])
    if length != record["length"]:
        raise ValueError("Token length changed")
    downstream = None
    for layer in range(11, first - 1, -1):
        top = layer == 11
        sae = assets.saes[layer] if rep == "SAE" else None
        bundle = build_ssp2_player_bundle(
            rep, layer, top, cap.h_orig[layer], cap.h_ref[layer],
            [0] if top else range(length), sae=sae, sep_position=length-1)
        ps = bundle.player_set
        def game(h, l=layer, target=downstream):
            if l == 11:
                logits = forward_from_hook_to_logits(model, l, h, mask)
                return compute_fixed_class_margin(logits, cap.target_class)
            return target(forward_hook_to_hook(model, l, l+1, h, mask))

        count = (64 if top else 32) if not smoke else 2
        offset = sync_time() - start
        if not smoke and offset >= BUDGET:
            record.update(status="timeout", seconds=offset)
            return
        res = run_streaming_permutation_shapley(
            ps, game, num_permutations=count, batch_size=128,
            seed=1043+seed if top else 42+seed+10000*(10-layer),
            timeout_sec=None if smoke else BUDGET, elapsed_offset_sec=offset,
            first_perm_hard_abort_multiplier=1.0)
        elapsed = sync_time()-start
        step = dict(layer=layer, players=ps.num_players, states=res.physical_forward_states,
                    completed=res.completed_permutations, requested=count, cumulative_s=elapsed,
                    retries=res.oom_retry_count, batch=res.effective_batch_size)
        record["layers"].append(step)
        if not res.is_complete_estimate:
            status = "oom" if res.completion_status == "oom_failed" else ("timeout" if res.timeout_status else "incomplete")
            record.update(status=status, seconds=elapsed)
            return
        phi = res.phi.double()
        feature = ps.type_codes == 0
        step["near_zero_count"] = int((ps.activation_diffs[feature].abs() < 1e-5).sum())
        step["residual_abs_share"] = float(phi[~feature.cpu()].abs().sum() / phi.abs().sum().clamp_min(1e-12))
        err = max(abs(res.v_empty - (cap.reference_margin if top else 0)),
                  abs(res.v_full - (cap.original_margin if top else cap.delta_margin)),
                  abs(phi.sum().item()-cap.delta_margin))
        step["endpoint_error"] = err
        if not torch.isfinite(phi).all() or not math.isfinite(err) or err > 1e-3:
            raise ValueError(f"Invalid endpoint or conservation at L{layer}: {err}")
        if layer > first:
            downstream = scalarizer(bundle, phi, sae)
    elapsed = sync_time()-start
    record.update(seconds=elapsed, status="complete" if elapsed <= BUDGET or smoke else "timeout",
                  peak_mb=torch.cuda.max_memory_allocated()/2**20)
    if record["status"] != "complete":
        return
    # Evaluation outside attribution budget. Freeze the same position subsets across depths.
    scores = np.bincount(ps.positions.cpu().numpy(), weights=phi.cpu().numpy(), minlength=length)
    subsets = record["subsets"]
    effects = []
    for i in range(0, len(subsets), 128):
        chunk = subsets[i:i+128]
        h = cap.h_orig[first].repeat(len(chunk), 1, 1)
        for j, positions in enumerate(chunk):
            h[j, positions] = cap.h_ref[first][positions]
        logits = forward_from_hook_to_logits(model, first, h, mask)
        effects.extend((cap.original_margin-compute_fixed_class_margin(logits, cap.target_class)).tolist())
    pred = [float(scores[s].sum()) for s in subsets]
    record.update(scores=scores.tolist(), effects=effects,
                  mae=float(np.mean(np.abs(np.subtract(effects, pred)))))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="After checks, run all 16 x 3 x 2 tasks")
    parser.add_argument("--seed-index", type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = load_ssp2_config()
    r.configure_strict_determinism(seed=42, device="cuda")
    assets = r.load_ssp_assets(fcfg=r.build_phase1_compatible_fcfg(cfg), device="cuda",
                               sae_set=cfg["model"]["sae_set"], layers=[8, 9, 10, 11])
    pool = {x["sample_id"]: x for x in assets.dev_rows}
    cases = []
    for group, folder in GROUPS.items():
        samples = read(folder / "sample_ids.json")["samples"]
        if len(samples) != 8:
            raise ValueError(group)
        for sample in samples:
            sid = sample["sample_id"]
            row = pool[sid]
            if r.text_hash(row["text"]) != sample["text_sha256"]:
                raise ValueError(sid)
            old = {}
            for rep in ["Dense", "SAE"]:
                task, = (folder / "tasks").glob(sid.replace(":", "_")+f"__B2_{rep}_Full__*.json")
                old[rep] = read(task)["intervention_eval"]
            subsets = [s["positions"] for s in old["Dense"]["subsets"] if s["size"] > 1]
            if not subsets or subsets != [s["positions"] for s in old["SAE"]["subsets"] if s["size"] > 1]:
                raise ValueError("Missing joint interventions")
            cases.append((row, dict(group=group, sample_id=sid, length=sample["valid_token_length"],
                                    subsets=subsets), old))
    if len({meta["sample_id"] for _, meta, _ in cases}) != 16:
        raise ValueError("Overlapping samples")
    row, meta, old = min(cases, key=lambda x: x[1]["length"])
    for rep in ["Dense", "SAE"]:
        probe = dict(meta, layers=[])
        measure(assets, row, rep, 4, 0, probe, smoke=True)
        if probe["status"] != "complete":
            raise RuntimeError(probe)
        check = dict(meta, layers=[])
        measure(assets, row, rep, 2, 0, check)
        np.testing.assert_allclose(check["scores"], old[rep]["per_position_contributions"]["total"],
                                   atol=1e-3, rtol=1e-3)
        print(rep, "SSP-4 smoke and SSP-2 replay passed", flush=True)
    if not args.run:
        return

    out = ROOT / "results/ssp_depth_boundary" / f"{time.time_ns()}_seed{args.seed_index}"
    out.mkdir(parents=True)
    print(out, flush=True)
    info = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                sae_hashes=assets.sae_checkpoint_hashes, budget=BUDGET, seed_index=args.seed_index,
                samples=[meta for _, meta, _ in cases], depths=[2,3,4], M_A=64, M_inner=32)
    (out/"plan.json").write_text(json.dumps(info, indent=2))
    summary = []
    for depth in (2, 3, 4):
        for i, (row, meta, _) in enumerate(cases):
            pair = {}
            for rep in (["Dense","SAE"] if i%2 == 0 else ["SAE","Dense"]):
                rec = dict(meta, depth=depth, rep=rep, layers=[])
                try:
                    measure(assets, row, rep, depth, args.seed_index, rec)
                except torch.cuda.OutOfMemoryError:
                    rec.update(status="oom_unclassified")
                pair[rep] = rec
                (out/f"d{depth}_{i}_{rep}.json").write_text(json.dumps(rec, allow_nan=False))
                print(depth, i, rep, rec["status"], rec.get("seconds"), flush=True)
            d, s = pair["Dense"], pair["SAE"]
            if d["status"] == s["status"] == "complete":
                np.testing.assert_allclose(d["effects"], s["effects"], atol=1e-4)
            summary.append(dict(depth=depth, group=meta["group"], sample=meta["sample_id"],
                                dense=d["status"], sae=s["status"], dense_mae=d.get("mae"),
                                sae_mae=s.get("mae"), dense_s=d.get("seconds"), sae_s=s.get("seconds")))
            (out/"pairs.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        for group in GROUPS:
            rows = [x for x in summary if x["depth"] == depth and x["group"] == group]
            for a,b in [("dense","sae"), ("sae","dense")]:
                print(depth, group, a, "timeout and", b, "complete:",
                      sum(x[a]=="timeout" and x[b]=="complete" for x in rows), "/8", flush=True)


if __name__ == "__main__":
    main()
