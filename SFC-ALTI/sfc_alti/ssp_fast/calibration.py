"""Enumerated truth and conditional checks with verified Note 43 snapshots."""
import numpy as np
import torch

from sfc_alti.ssp_input import sources, games
from sfc_alti.ssp_scalability.config import ROOT
from sfc_alti.ssp_scalability.measurement import scalarizer
from .estimators import exact_m2, exact_shapley, shapley_from_values, comparison_metrics
from .local import estimate, make_value_fn
from .pipeline import capture
from .sampling import projector, masks, run_m2


def exact(seeds):
    results = {}
    for m in (0, 1, 2, 8, 12, 16):
        c = np.arange(m, dtype=float)
        def game(idx):
            return sum(idx) + 4*int(0 in idx and 1 in idx)
        truth, table = exact_shapley(game, m)
        want = c.copy()
        if m>=2:
            want[:2] += 2
        np.testing.assert_allclose(truth, want, atol=1e-8)
        np.testing.assert_allclose(exact_m2(table, c), want, atol=1e-8)
        results[str(m)] = truth.tolist()
    np.testing.assert_allclose(shapley_from_values([5,5,6,6]), [0,1])
    # Exercise the production sampler on an additive game and an interaction.
    from types import SimpleNamespace
    eye = torch.eye(8, dtype=torch.float64)
    ps = SimpleNamespace(num_players=8, positions=torch.zeros(8,dtype=torch.long),
                         h_ref=eye.new_zeros((1,8)), h_orig=eye.new_ones((1,8)),
                         dtype=eye.dtype, device=eye.device,
                         gather_increments=lambda idx,out_dtype:eye[idx].to(out_dtype))
    coef = torch.arange(8,dtype=torch.float64)
    def linear(h):
        return h[:,0]@coef
    def joint(h):
        return linear(h)+4*h[:,0,0]*h[:,0,1]
    stats = {}
    for mode in ("independent","complement"):
        perfect = run_m2(ps,linear,proxy_c=coef,sampling=mode)
        torch.testing.assert_close(perfect.phi,coef)
        estimates = np.stack([run_m2(ps,joint,proxy_c=coef,sampling=mode,seed=s).phi.numpy() for s in seeds])
        stats[mode] = dict(bias=(estimates.mean(0)-results["8"]).tolist(),
                           variance=estimates.var(0,ddof=1).tolist())
    return dict(truth=results, sampled=stats)


@torch.no_grad()
def validation(bundle, value, batch, count, seed):
    ps = bundle.player_set
    project = projector(ps)
    design = torch.cat(list(masks(ps.num_players,count,seed,False,ps.device)))
    y = torch.cat([value(project(b)).double().cpu() for b in design.split(batch)])
    y -= value(ps.h_ref[None]).double().cpu()[0]
    return design.double().cpu(), y


@torch.no_grad()
def real_subgame(bundle, value, batch):
    ps = bundle.player_set
    project = projector(ps)
    # Select by increment norm, with every other player fixed at reference.
    ids = ps.gather_increments(torch.arange(ps.num_players,device=ps.device)).norm(dim=1).topk(8).indices
    table = []
    for chunk in torch.arange(256,device=ps.device).split(batch):
        mask = torch.zeros(len(chunk),ps.num_players,dtype=torch.bool,device=ps.device)
        mask[:,ids] = ((chunk[:,None] >> torch.arange(8,device=ps.device)) & 1).bool()
        table.extend(value(project(mask)).double().cpu().tolist())
    truth = shapley_from_values(table)
    np.testing.assert_allclose(exact_m2(table,np.zeros(8)),truth,atol=1e-8)
    return dict(ids=ids.tolist(), table=table, truth=truth.tolist())


def local_checks(a, fp, cfg, names, checkpoint):
    root = ROOT/"results/ssp_scalability_43"/cfg.source_run_name
    key = "p0_128"
    rows, lookup, history = sources.existing(root,fp,(key,),"depth",(0,),12)
    row = dict(rows[key], text=sources.resolve(a,rows)[key])
    _, _, cap, mask = capture(a,row,[6,7,9,10])
    cp, token, rec = lookup[key,0,"SAE"]
    def restore(layer):
        part = dict(rec,depth=12-layer,layers=rec["layers"][:12-layer])
        if part["layers"][-1]["layer"] != layer:
            raise ValueError("Invalid snapshot order")
        return sources.restore(a,cap,row,"SAE",layer,(cp,token,part))[:2]
    result = {}
    for layer in (9,6):
        upper, credit = restore(layer+1)
        bundle, ref = restore(layer)
        with torch.no_grad():
            downstream = scalarizer(upper,credit,a.saes[layer+1])
        value = make_value_fn(a.model,layer,mask,cap,downstream,False)
        sub = real_subgame(bundle,value,cfg.batch)
        design, y = validation(bundle,value,cfg.batch,cfg.local_validation_states,91377+layer)
        def fit(phi):
            error = y-design@phi.double()
            return dict(mae=float(error.abs().mean()), variance=float(error.var()),
                        r2=float(1-error.square().sum()/(y-y.mean()).square().sum().clamp_min(1e-20)))
        layer_stats = {}
        for name in names:
            records = []
            for seed in cfg.local_seeds:
                def compute():
                    phi, audit = estimate(bundle,value,name,42+seed+10000*(10-layer),cfg.batch,(0.,float(credit.sum())))
                    return dict(metrics=comparison_metrics(phi.numpy(),ref.numpy()), fit=fit(phi),
                                audit=audit, phi=phi.tolist())
                item = checkpoint(f"L{layer}_{name}_{seed}",compute)
                records.append(item)
            mat = np.array([z["phi"] for z in records])
            layer_stats[name] = dict(mean_variance=float(mat.var(0,ddof=1).mean()),
                runs=[{k:v for k,v in z.items() if k!="phi"} for z in records])
        result[str(layer)] = dict(subgame=sub, reference=fit(ref), methods=layer_stats)
    return dict(layers=result,source=history)
