"""One sentence, one independent checkpoint. No test labels."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import sys
import numpy as np
import torch

from sfc_alti.ssp_scalability.config import ROOT, digest, read
from sfc_alti.ssp_scalability.samples import tokenizer, encode
from sfc_alti.ssp_scalability.measurement import scalarizer
from sfc_alti.ssp_propagation import runner as r
from sfc_alti.ssp_propagation.local_games import build_ssp2_player_bundle
from sfc_alti.ssp_input import games, evaluation
from .config import NOTE44_RATIOS
from .local import sync_time, estimate, make_value_fn
from .sampling import credit_sum


def panel(a, split, seed):
    from datasets import Dataset
    if split not in ("validation", "test"):
        raise ValueError(split)
    paths = sorted((ROOT/"cache/datasets/glue/sst2").rglob(f"glue-{split}.arrow"))
    if len(paths) != 1:
        raise ValueError(f"Need one unambiguous GLUE {split} Arrow file: {paths}")
    sentences = Dataset.from_file(str(paths[0])).select_columns(["sentence"])
    tok = tokenizer(a)
    rows = []
    for i in range(1000 if split=="test" else len(sentences)):
        text = sentences[i]["sentence"]
        ids = tok(text)["input_ids"]
        n = len(ids)
        if n > 200:
            continue
        if n < 3:
            raise ValueError(f"Empty sentence {i}")
        rows.append(dict(sample_id=f"sst2:official_{split}:{i}", original_index=i,
                         group="history", text=text, text_hash=r.text_hash(text), length=n,
                         token_hash=digest(ids), reference_hash=digest([ids[0]]+[tok.mask_token_id]*(n-2)+[ids[-1]])))
    if split == "validation":
        rng = np.random.default_rng(seed)
        strata = np.array_split(np.argsort([m["length"] for m in rows], kind="stable"), 4)
        ids = np.stack([rng.choice(s, 8, replace=False) for s in strata], axis=1).ravel()
        rows = [rows[i] for i in ids]
    if not rows:
        raise ValueError("No eligible sentences")
    return rows


@torch.no_grad()
def capture(a, row, layers):
    x, ref = encode(a, row, row["text"])
    cap = r.capture_dual_layer_activations(a.model, x, ref, layers=list(layers))
    mask = r.get_bert_extended_attention_mask(a.model, cap.attention_mask, dtype=torch.float32)
    return x, ref, cap, mask


def propagate(a, cap, mask, n, name, seed, batch):
    downstream, total, logs = None, cap.delta_margin, []
    for layer in reversed(range(12)):
        start = sync_time()
        top = layer == 11
        with torch.no_grad():
            bundle = build_ssp2_player_bundle("SAE", layer, top, cap.h_orig[layer], cap.h_ref[layer],
                       [0] if top else range(n), sae=a.saes[layer], sep_position=n-1)
        value = make_value_fn(a.model, layer, mask, cap, downstream, top)
        expected = (cap.reference_margin, cap.original_margin) if top else (0., total)
        try:
            phi, log = estimate(bundle, value, "M0_P32" if top else name,
                                1043+seed if top else 42+seed+10000*(10-layer), batch, expected, top)
        except FloatingPointError as exc:
            raise FloatingPointError(f"{name} L{layer} length={n} seed={seed} expected={expected}\n{exc}") from exc
        except AssertionError as exc:
            raise AssertionError(f"{name} L{layer} length={n} seed={seed} expected={expected}\n{exc}") from exc
        if not top and name.startswith("M2_"):
            log["endpoint_batch"] = 1
        if top:
            log["name"] = "M0_P64_CLS"
        total = credit_sum(phi)
        with torch.no_grad():
            downstream = scalarizer(bundle, phi, a.saes[layer])
        log.update(layer=layer, credit_sum=total, layer_s=sync_time()-start)
        logs.append(log)
    return bundle, phi, logs


def historical(a, x, cap):
    from sfc_alti.attribution_graph import FrozenBert
    from sfc_alti import integrated_feature_path as ip, literature_qk as lq
    from sfc_alti.orth_sae_attribution import _grad_x
    fb = FrozenBert(a.model, a.saes, x, concepts=None)
    if fb.target != cap.target_class:
        raise ValueError("Historical baseline target mismatch")
    dx = (fb.x0-ip.baseline_x0(fb, a.tokenizer, "mask")).detach()
    gates = ip.PointGates(fb, fb.x0[None])
    def chain(f, g, z, root):
        return lq.attnlrp_chain_root(f, g, z, gamma=1., root=root, check_tol=1e-4)
    root, grad = _grad_x(chain, fb, gates, fb.x0[None], "margin")
    games.close(float(root[0]), cap.original_margin, "historical margin", 1e-4)
    return (dx*grad[0]).sum(-1).cpu().numpy()


def baselines(a, cfg, x, ref, cap, seed):
    rng = np.random.default_rng(31415+seed)
    scores = {f"Random_{i}":rng.random(x["input_ids"].size(1)) for i in range(10)}
    timings = {}
    t = sync_time()
    scores["AttnLRP_NoSAE"], _ = games.attnlrp(a, x, cap)
    timings["AttnLRP_NoSAE"] = sync_time()-t
    if cfg.include_historical_attnlrp:
        t = sync_time()
        scores["AttnLRP_full_mask__margin"] = historical(a, x, cap)
        timings["AttnLRP_full_mask__margin"] = sync_time()-t
    t = sync_time()
    scores["Gradient_x_Input"], scores["IG"] = games.gradients(a.model,x,ref,cap.target_class,cfg.ig_steps)
    timings["gradient_and_ig"] = sync_time()-t
    if cfg.include_alti:
        t = sync_time()
        scores["ALTI"] = games.alti(a,x,cap,cfg.alti_root)
        timings["ALTI"] = sync_time()-t
    return scores, timings


@torch.no_grad()
def official(a, cfg, row, scores):
    if str(ROOT/"scripts") not in sys.path:
        sys.path.insert(0, str(ROOT/"scripts"))
    import sfc_concept_ig_workflow as wf
    ctx = SimpleNamespace(cfg={"alti_root":cfg.alti_root}, model=a.model, tokenizer=tokenizer(a))
    with tempfile.TemporaryDirectory() as tmp:
        return wf.official_evaluate(ctx, row, {k:dict(scores=v) for k,v in scores.items()}, Path(tmp))


def protocol_check(a, cfg):
    """Fixed historical regression only. Never use old means to fill the baseline table."""
    path = ROOT/"results/bert_topk/bert_sst2/topk_k64_x16/circuit_graphs/v1/tokens/sample_00000"
    if not (path/"scores.json").exists() or not (path/"official_metrics.json").exists():
        return dict(status="missing_history",path=str(path))
    row = panel(a,"test",cfg.validation_seed)[0]
    old = read(path/"scores.json")
    if row["original_index"]!=0 or digest(old["input_ids"])!=row["token_hash"]:
        raise ValueError("Protocol check row mismatch")
    _,_,cap,_ = capture(a,row,[0])
    if old["target_class"]!=cap.target_class:
        raise ValueError("Protocol check target mismatch")
    scores = {k:old["methods"][k]["scores"] for k in ("graph_total","graph_feature_paths")}
    previous = read(path/"official_metrics.json")["evaluation"]["metrics"]
    current = official(a,cfg,row,scores)["metrics"]
    error = max(abs(current[k][v]-previous[k][v]) for k in scores for v in ("comp","suff"))
    if not error < 1e-6:
        raise ValueError("Historical official evaluation mismatch")
    return dict(status="verified", max_error=error, score_hash=digest(scores))


def separate_input_endpoints(value, x, ref):
    """Run the empty/full token pair with the original capture batch shape."""
    endpoints = torch.cat((ref["input_ids"], x["input_ids"]), dim=0)

    def evaluate(batch):
        ids = batch["input_ids"]
        if ids.shape == endpoints.shape and torch.equal(ids, endpoints):
            return torch.cat([value(games.batch_for(x, part)).reshape(1) for part in ids.split(1)])
        return value(batch)

    return evaluate


def one(a, cfg, row, name, seed, batch, pilot=False):
    torch.cuda.reset_peak_memory_stats()
    start = sync_time()
    x, ref, cap, mask = capture(a, row, [0] if name=="baselines" else range(12))
    layers, details, internal = [], {}, []
    if name == "baselines":
        scores, details = baselines(a,cfg,x,ref,cap,seed)
    else:
        bundle, phi, layers = propagate(a, cap, mask, row["length"], name, seed, batch)
        t = sync_time()
        with torch.no_grad():
            value = games.proxy(a,x,ref,cap,0,bundle,phi,"SAE")
            if name.startswith("M2_"):
                value = separate_input_endpoints(value, x, ref)
            z, details = games.shapley(value,x,ref,(0.,credit_sum(phi)),8201+seed,
                                       cfg.input_permutations,min(batch,cfg.input_batch))
        scores = {name:z}
        details["input_s"] = sync_time()-t
        details["total_gap"] = credit_sum(phi)-cap.delta_margin
    attr = sync_time()-start
    for key, raw in scores.items():
        z = np.array(raw, dtype=np.float64, copy=True).reshape(-1)
        if len(z)!=row["length"] or not np.isfinite(z).all():
            raise ValueError(key)
        z[[0,-1]] = 0
        scores[key] = z.tolist()
    off = official(a,cfg,row,scores)
    prob = float(cap.original_logits.softmax(-1)[cap.target_class])
    for curve in off["curves"].values():
        games.close(curve["comp"][0], prob, "official prediction", 1e-4)
        if len(curve["comp"])!=6 or len(curve["suff"])!=6:
            raise ValueError("Official bins changed")
    rows = evaluation.evaluate_tokens(a,x,cap,scores,NOTE44_RATIOS,min(batch,cfg.input_batch),
                                      {"mask":tokenizer(a).mask_token_id})
    main = sync_time()-start
    if pilot and name!="baselines":
        internal = evaluation.internal(a,x,cap,0,bundle,phi,(1,5,10,20,100),2,1901+seed)
        # The existing evaluator floors k at one. Obtain k=0 by exchanging
        # deletion and retention at k=all, with the same residual context.
        endpoints = []
        for row100 in internal:
            if row100["pct"]==100:
                clean = [row100["context_margin"],row100["context_prob"]]
                empty = [row100["deleted_margin"],row100["deleted_prob"]]
                kept = [row100["kept_margin"],row100["kept_prob"]]
                games.close(kept,clean,"keep all")
                games.close(empty[0],row100["empty_margin"],"delete all")
                endpoints.append({**row100,"pct":0,"k":0,**evaluation.measures(clean,clean,empty)})
        internal.extend(endpoints)
    return dict(sample=row, method=name, seed=seed, target=cap.target_class, margin=cap.original_margin,
                probability=prob, layers=layers, details=details, scores=scores, official=off, mask=rows,
                internal=internal, attribution_s=attr, main_s=main, wall_s=sync_time()-start,
                peak_mb=torch.cuda.max_memory_allocated()/2**20)
