"""Input coalitions use original WordPieces or the fixed mask reference."""
from itertools import permutations
import math
import numpy as np
import torch
from sfc_alti.ssp_feasibility.local_forward import (
    compute_fixed_class_margin as margin, forward_hook_to_hook, get_bert_extended_attention_mask)
from sfc_alti.ssp_scalability.measurement import scalarizer


def close(actual, expected, label, atol=1e-3):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False, err_msg=label)


def batch_for(x, ids):
    return {**{k:v.expand(len(ids),-1) for k,v in x.items() if k!="input_ids"},
            "input_ids":ids}


def prefix(model, batch, layer):
    emb = model.bert.embeddings(**{k:v for k,v in batch.items() if k!="attention_mask"})
    mask = get_bert_extended_attention_mask(model,batch["attention_mask"],dtype=emb.dtype)
    h0 = model.bert.encoder.layer[0].attention(emb,attention_mask=mask)[0]
    if layer==0:
        return h0
    return forward_hook_to_hook(model,0,layer,h0,mask)


def proxy(a, x, ref, cap, layer, bundle, phi, rep):
    g = scalarizer(bundle,phi,a.saes[layer] if rep=="SAE" else None)
    for b,h in ((x,cap.h_orig[layer]),(ref,cap.h_ref[layer])):
        torch.testing.assert_close(prefix(a.model,b,layer)[0],h,atol=3e-5,rtol=1e-5)
    def value(b):
        return g(prefix(a.model,b,layer))
    return value


@torch.no_grad()
def shapley(value, x, ref, endpoints, seed, count, batch_size, exact=False):
    """Batch complete permutation paths in bounded chunks. Share only empty/full endpoints."""
    ids = x["input_ids"][0]
    n = len(ids)-2
    if n<1 or count<1 or batch_size<1 or (exact and n>6):
        raise ValueError("Invalid token game size or budget")
    pos = torch.arange(1,n+1,device=ids.device)
    base = ref["input_ids"][0]
    assert torch.equal(ids[[0,-1]],base[[0,-1]]) and x["attention_mask"].all()
    edge = value(batch_for(x,torch.stack((base,ids)))).double().reshape(2).cpu().numpy()
    close(edge,endpoints,"input endpoints")
    rng = np.random.default_rng(seed)
    orders = (permutations(range(n)) if exact else (rng.permutation(n) for _ in range(count)))
    m = math.factorial(n) if exact else count
    samples = np.empty((m,n),dtype=np.float64)
    for j,order in enumerate(orders):
        order = np.asarray(order,dtype=int)
        rank = torch.as_tensor(np.argsort(order),device=ids.device)
        vals = [edge[0]]
        for lo in range(1,n,batch_size):
            size = torch.arange(lo,min(lo+batch_size,n),device=ids.device)
            coalition = base.repeat(len(size),1)
            coalition[:,1:-1] = torch.where(rank[None,:]<size[:,None],ids[pos],base[pos])
            vals.extend(value(batch_for(x,coalition)).reshape(-1).double().cpu().tolist())
        vals.append(edge[1])
        samples[j,order] = np.diff(vals)
    if not np.isfinite(samples).all():
        raise FloatingPointError("Nonfinite token contributions")
    close(samples.sum(1),np.full(m,endpoints[1]-endpoints[0]),"permutation conservation",2e-3)
    scores = np.pad(samples.mean(0),1)
    return scores,dict(endpoint_values=edge.tolist(),n_permutations=m,
                       conservation_error=abs(float(scores.sum()-(endpoints[1]-endpoints[0]))),
                       exact=exact,states=2+m*(n-1),
                       mean_se=float(samples.std(0,ddof=1).mean()/np.sqrt(m)) if m>1 and not exact else None)


def gradients(model,x,ref,target,steps):
    word = model.get_input_embeddings()(x["input_ids"]).detach()
    base = model.get_input_embeddings()(ref["input_ids"]).detach()
    kwargs = {k:v for k,v in x.items() if k!="input_ids"}
    def out(z):
        return model(inputs_embeds=z,**kwargs).logits
    torch.testing.assert_close(out(word),model(**x).logits,atol=3e-5,rtol=0)
    torch.testing.assert_close(out(base),model(**ref).logits,atol=3e-5,rtol=0)
    def grad(z):
        leaf = z.detach().requires_grad_(True)
        return torch.autograd.grad(margin(out(leaf),target).sum(),leaf)[0]
    with torch.enable_grad():
        gx = (grad(word)*word)[0].sum(-1)
        total = torch.zeros_like(word)
        for i in range(steps):
            total.add_(grad(base+(i+.5)/steps*(word-base)))
    ig = ((word-base)*(total/steps))[0].sum(-1)
    return gx.detach().cpu().numpy(),ig.detach().cpu().numpy()


def attnlrp(a,x,cap):
    from sfc_alti.attribution_graph import FrozenBert
    from sfc_alti.unified_margin import unified_forward_backward
    with torch.enable_grad():
        fb = FrozenBert(a.model,a.saes,x,concepts=None)
        if fb.target!=cap.target_class:
            raise ValueError("AttnLRP target mismatch")
        result = unified_forward_backward(fb,a.tokenizer,method="AttnLRP_NoSAE",
                                          root="margin",check_tol=1e-4)
    if not result["finite"]:
        raise FloatingPointError("AttnLRP nonfinite")
    close(result["root_val"],cap.original_margin,"AttnLRP forward",1e-4)
    return result["token_scores"].detach().cpu().numpy(),dict(forward_error=result["fwd_err"])


@torch.no_grad()
def alti(a,x,cap,root):
    from sfc_alti.alti_baseline import compute_alti
    result = compute_alti(a.model,x,root)
    close(result.logits.reshape(-1).numpy(),cap.original_logits.cpu().numpy(),"ALTI forward",1e-4)
    return result.scores.cpu().numpy()


def sanity():
    # An exactly enumerable interaction, one null player, and a negative main effect.
    x = dict(input_ids=torch.tensor([[9,1,1,1,1,9]]),attention_mask=torch.ones(1,6))
    ref = dict(input_ids=torch.tensor([[9,0,0,0,0,9]]))
    def f(b):
        t = b["input_ids"]
        return 3*t[:,1]-t[:,2]+4*t[:,1]*t[:,3]
    scores,_ = shapley(f,x,ref,(0,6),42,1,2,exact=True)
    close(scores,[0,5,-1,2,0,0],"exact toy game")
