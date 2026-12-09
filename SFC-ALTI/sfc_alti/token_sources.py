"""Where does the token-attribution gain come from?  Token scores for the Comp/Suff ablation
table (scripts/run_token_sources.py): freezing, target definition, feature paths, pruning.

All graph-side scores live in the same space as Stage A: the embedding-LayerNorm output x0 (one
row per token) and the concept root of the attribution graph,
    R(x0) = sum_{active concepts c} w_c * pre_c(h_{L-1}[CLS]),
which equals the causally weighted concept metric at the clean input (TopK code = pre-activation
for active features).  A chain from x0 to R is built with any subset of the nonlinearities live:
    attention patterns (attn), GELU gates (gates), LayerNorm (ln: 'frozen' clean denominators |
    'first_order' clean-point full LN Jacobian on the increment | 'live'),
and either the plain residual stream (mode 'residual': all paths, errors implicit) or the
graph-linear SAE model (mode 'linear': active features linear in their pre-activation, errors
fixed = the feature paths of Stage A).
    frozen + residual    -> A.total_frozen_token_scores (graph all paths)
    frozen + linear      -> A.replacement_token_scores (feature paths)
    all live + residual  -> the real model
Baseline of IG / gradient x (input - baseline) / deletion predictions: content tokens replaced by
[MASK] (CLS / SEP unchanged), the Concept IG baseline.  The official evaluator DELETES tokens
(shorter sequence, positions shift); a fixed-length model cannot represent deletion, so the
check against real effects reports both the [MASK] replacement and the real deletion.
With attention / gates frozen and LN frozen or first-order, the chain is affine in x0: the
predicted effect of replacing one token is exactly gradient x (x0 - x0_base) at that token.
"""
import math
import numpy as np
import torch
from . import attribution_graph as A


def chain_root(fb, x0, attn=False, gates=False, ln='frozen', mode='residual', frozen=None, readout=None):
    """Concept root R(x0) of the chain described in the module docstring (differentiable).
    ln 'detach': LN computed live in the forward pass, its denominator treated as a constant in the
    backward pass (LN-frozen IG).  frozen: optional {'P', 's1', 's2', 'gate'} lists replacing the clean
    frozen values (secant / DeepLIFT-style linearisation).  readout: optional callable(h_in of the
    last layer) -> scalar replacing the concept root (default: active concepts, pre-activations)."""
    if readout is None and (fb.concepts is None or not fb.concepts):
        raise ValueError('concept root with at least one active concept required')
    if ln not in ('frozen', 'first_order', 'live', 'detach') or mode not in ('residual', 'linear'):
        raise ValueError((ln, mode))
    clean = A.clean_ln_inputs(fb) if ln == 'first_order' else None
    fz = {'P': fb.P, 's1': fb.s1, 's2': fb.s2, 'gate': fb.gate, **(frozen or {})}
    L, T = fb.L, fb.T

    def norm(site, r, lnm, sigma):
        if ln == 'live':
            return lnm(r)
        if ln == 'detach':
            s = torch.sqrt(r.var(-1, unbiased=False, keepdim=True) + lnm.eps).detach()
            return fb._ln(r, s, lnm)
        if clean is not None:
            rc = clean[site]
            return fb._ln(rc, sigma, lnm) + A.ln_delta(rc, r - rc, lnm, sigma)
        return fb._ln(r, sigma, lnm)
    x = x0
    h = None
    for l in range(L):
        layer = fb.model.bert.encoder.layer[l]
        P = fb._probs(layer, x) if attn else fz['P'][l]
        h = norm(('ln1', l), x + fb._attn_out(layer, x, P), layer.attention.output.LayerNorm, fz['s1'][l])
        if l == L - 1:
            break
        if mode == 'linear':
            pos, feat, _ = fb.feats[l]
            a = fb.preact(l, h)[pos, feat]
            Z = torch.zeros(T, fb.z[l].shape[1], device=a.device, dtype=a.dtype).index_put((pos, feat), a)
            h = Z @ fb.parts[l]['D'].T + fb.parts[l]['c'] + fb.e[l].detach()
        u = layer.intermediate.dense(h)
        gate = 0.5 * (1 + torch.erf(u / math.sqrt(2))) if gates else fz['gate'][l]
        x = norm(('ln2', l), h + layer.output.dense(u * gate), layer.output.LayerNorm, fz['s2'][l])
    if readout is not None:
        return readout(h)
    pre = fb.preact(L - 1, h)[0]
    return sum(w * pre[c] for c, w in fb.concepts)


def _gelu(u):
    return u * 0.5 * (1 + torch.erf(u / math.sqrt(2)))


def _gelu_derivative(u):
    return 0.5 * (1 + torch.erf(u / math.sqrt(2))) + u * torch.exp(-u * u / 2) / math.sqrt(2 * math.pi)


def forward_stats(fb, x0):
    """Live forward from x0 (no SAE, no edits): per layer attention patterns P, LN denominators s1, s2
    (incl. eps, as FrozenBert) and the MLP pre-activation u."""
    out = {'P': [], 's1': [], 's2': [], 'u': []}
    with torch.no_grad():
        x = x0
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            ln1, ln2 = layer.attention.output.LayerNorm, layer.output.LayerNorm
            P = fb._probs(layer, x)
            r1 = x + fb._attn_out(layer, x, P)
            h = ln1(r1)
            u = layer.intermediate.dense(h)
            r2 = h + layer.output.dense(_gelu(u))
            for k, v in (('P', P), ('s1', fb._sigma(r1, ln1)), ('s2', fb._sigma(r2, ln2)), ('u', u)):
                out[k].append(v)
            x = ln2(r2)
    return out


def secant_frozen(fb, base, eps=1e-6):
    """DeepLIFT-style frozen values between the baseline and the clean input: attention patterns and LN
    denominators = mean of the two forwards; GELU multiplier = secant slope (gelu(u) - gelu(u_b)) /
    (u - u_b), the derivative where |u - u_b| <= eps.  (The clean-point graph's gate Phi(u) is the secant
    from u_b = 0; with base = x0 the multipliers become the GELU derivative.)"""
    c, b = forward_stats(fb, fb.x0), forward_stats(fb, base)
    gate = []
    for u, ub in zip(c['u'], b['u']):
        d = u - ub
        small = d.abs() <= eps
        gate.append(torch.where(small, _gelu_derivative(u), (_gelu(u) - _gelu(ub)) / torch.where(small, torch.ones_like(d), d)))
    return {'P': [(p + q) / 2 for p, q in zip(c['P'], b['P'])], 's1': [(p + q) / 2 for p, q in zip(c['s1'], b['s1'])],
            's2': [(p + q) / 2 for p, q in zip(c['s2'], b['s2'])], 'gate': gate}


# ====================================================================================
# conservative secant linearisation (exact-difference rules between baseline and input)
# ====================================================================================
def endpoint_stats(fb, x0, sae=False):
    """One live forward from x0 (no edits), keeping what the exact-difference rules need per layer:
    layer input x, q / k / v [H, T, dk], attention scores S and patterns P, LN1 input r1 and output h, MLP
    pre-activation u, LN2 input r2; with sae=True also the SAE pre-activation, TopK code z and error e at h."""
    out = []
    with torch.no_grad():
        x = x0
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q, k, v = fb._split(a, a.query(x)), fb._split(a, a.key(x)), fb._split(a, a.value(x))
            S = q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size)
            P = torch.softmax(S, dim=-1)
            r1 = x + layer.attention.output.dense((P @ v).permute(1, 0, 2).reshape(fb.T, -1))
            h = layer.attention.output.LayerNorm(r1)
            rec = dict(x=x, q=q, k=k, v=v, S=S, P=P, r1=r1, h=h)
            if l < fb.L - 1:
                if sae:
                    z = fb.saes[l].encode(h)
                    rec.update(pre=fb.preact(l, h), z=z, e=h - fb.saes[l].decode(z))
                u = layer.intermediate.dense(h)
                r2 = h + layer.output.dense(_gelu(u))
                rec.update(u=u, r2=r2)
                x = layer.output.LayerNorm(r2)
            out.append(rec)
    return out


def ln_exact_delta(r, rb, dr, ln):
    """Exact-difference rule of LayerNorm y = gamma * r_c / sqrt(var + eps) + beta, linear in the increment dr:
    product rule with arithmetic means, Δ(r_c rho) = mean(r_c) Δrho + mean(rho) Δr_c; difference of squares,
    Δvar = mean((r_c + r_c,b) Δr_c); secant of rho = 1/sqrt(var + eps).  For dr = r - rb it returns LN(r) - LN(rb)."""
    rc, rbc = r - r.mean(-1, keepdim=True), rb - rb.mean(-1, keepdim=True)
    v, vb = (rc * rc).mean(-1, keepdim=True), (rbc * rbc).mean(-1, keepdim=True)
    rho, rhob = 1 / torch.sqrt(v + ln.eps), 1 / torch.sqrt(vb + ln.eps)
    dvar = v - vb
    small = dvar.abs() <= 1e-12 * (v.abs() + 1.)
    s = torch.where(small, -0.5 * (v + ln.eps) ** -1.5, (rho - rhob) / torch.where(small, torch.ones_like(dvar), dvar))
    drc = dr - dr.mean(-1, keepdim=True)
    drho = s * ((rc + rbc) * drc).mean(-1, keepdim=True)
    return ln.weight * ((rho + rhob) / 2 * drc + (rc + rbc) / 2 * drho)


def softmax_path(S, Sb, nodes=16):
    """Gauss-Legendre weights and patterns along the straight segment of the scores, for the average Jacobian."""
    a, w = np.polynomial.legendre.leggauss(nodes)
    return [(float(wk) / 2, torch.softmax(Sb + float((ak + 1) / 2) * (S - Sb), dim=-1)) for ak, wk in zip(a, w)]


def softmax_avg_jvp(path, dS):
    """∫ J_softmax(S_b + a ΔS) dS da (row-wise J = diag(p) - p p^T); exact up to the quadrature for dS = S - S_b."""
    return sum(w * (P * dS - P * (P * dS).sum(-1, keepdim=True)) for w, P in path)


def conservative_delta(fb, sc, sb, paths, dx0, mode='residual', de=None):
    """Concept-root change predicted by the conservative secant linearisation, LINEAR in the input increment dx0
    (and in the error increments de of the feature-path mode).  Every operation uses an exact-difference rule
    between the two forwards: linear maps as they are; bilinear products (q k^T, P v) with arithmetic means;
    softmax with its average Jacobian on the segment; LayerNorm with ln_exact_delta; GELU with its secant;
    feature-path mode: TopK codes with the per-coordinate secant of the code w.r.t. the pre-activation, the
    SAE error increment entering as the separate leaf de[l] (None = 0: feature paths only)."""
    L, T = fb.L, fb.T
    dx = dx0
    dh = None
    for l in range(L):
        c, b = sc[l], sb[l]
        layer = fb.model.bert.encoder.layer[l]
        a = layer.attention.self
        dk = a.attention_head_size
        dq = fb._split(a, dx @ a.query.weight.T)
        dkk = fb._split(a, dx @ a.key.weight.T)
        dv = fb._split(a, dx @ a.value.weight.T)
        dS = ((c['q'] + b['q']) / 2 @ dkk.transpose(-1, -2) + dq @ ((c['k'] + b['k']) / 2).transpose(-1, -2)) / math.sqrt(dk)
        dP = softmax_avg_jvp(paths[l], dS)
        dctx = (c['P'] + b['P']) / 2 @ dv + dP @ (c['v'] + b['v']) / 2
        dr1 = dx + dctx.permute(1, 0, 2).reshape(T, -1) @ layer.attention.output.dense.weight.T
        dh = ln_exact_delta(c['r1'], b['r1'], dr1, layer.attention.output.LayerNorm)
        if l == L - 1:
            break
        if mode == 'linear':
            W, D = fb.parts[l]['W_enc'], fb.parts[l]['D']
            dpre_true = c['pre'] - b['pre']
            dz_true = c['z'] - b['z']
            big = dpre_true.abs() > 1e-8
            m = torch.where(big, dz_true / torch.where(big, dpre_true, torch.ones_like(dpre_true)), (c['z'] > 0).to(dz_true.dtype))
            dh = (m * (dh @ W.T)) @ D.T + (de[l] if de is not None else 0.)
        du = dh @ layer.intermediate.dense.weight.T
        u, ub = c['u'], b['u']
        d = u - ub
        small = d.abs() <= 1e-6
        sg = torch.where(small, _gelu_derivative(u), (_gelu(u) - _gelu(ub)) / torch.where(small, torch.ones_like(d), d))
        dmlp = (sg * du) @ layer.output.dense.weight.T
        dx = ln_exact_delta(c['r2'], b['r2'], dh + dmlp, layer.output.LayerNorm)
    W = fb.parts[L - 1]['W_enc']
    return sum(w * (dh[0] @ W[cid]) for cid, w in fb.concepts)


def conservative_scores(fb, base, mode='residual', nodes=16):
    """Token scores of the conservative secant linearisation: gradient of the linear map conservative_delta x
    (x0 - base), summed over the hidden dimension.  Returns (scores [T], info) with the completeness checks:
    chain = predicted ΔR (= Σ scores + error bucket), error_bucket = share of the SAE error increments (feature
    paths), completeness_tokens = |Σ scores - ΔR_real|, completeness_with_errors = |Σ scores + errors - ΔR_real|."""
    sae = mode == 'linear'
    sc, sb = endpoint_stats(fb, fb.x0, sae), endpoint_stats(fb, base, sae)
    paths = [softmax_path(sc[l]['S'], sb[l]['S'], nodes) for l in range(fb.L)]
    dx0 = (fb.x0 - base).detach().clone().requires_grad_(True)
    de = [(sc[l]['e'] - sb[l]['e']).detach().clone().requires_grad_(True) for l in range(fb.L - 1)] if sae else None
    with torch.enable_grad():
        out = conservative_delta(fb, sc, sb, paths, dx0, mode, de)
        grads = torch.autograd.grad(out, [dx0] + (de or []))
    scores = (grads[0] * dx0).sum(-1).detach()
    err = float(sum((g * e).sum() for g, e in zip(grads[1:], de))) if sae else 0.
    with torch.no_grad():
        dR = float(chain_root(fb, fb.x0, attn=True, gates=True, ln='live') - chain_root(fb, base, attn=True, gates=True, ln='live'))
    tot = float(scores.sum())
    return scores, dict(chain=float(out), error_bucket=err, delta_R=dR, completeness_tokens=abs(tot - dR),
                        completeness_with_errors=abs(tot + err - dR))


def error_readout(fb, beta, margin_grad):
    """A4(i) root, in margin units: sum_{active c} beta_raw[c] * pre_c(h[CLS]) + <dmargin/dh_{L-1}[CLS] (frozen,
    clean), e_{L-1}(h)[CLS]>, where e_{L-1}(h) = h - (D z_lin(h) + c) with the active features linear in their
    pre-activation: the concepts' share of the margin plus the share of what the last SAE does not reconstruct."""
    L = fb.L
    pos, feat, _ = fb.feats[L - 1]
    sel = (pos == 0)
    f0 = feat[sel]
    D, c = fb.parts[L - 1]['D'], fb.parts[L - 1]['c']

    def fn(h):
        pre = fb.preact(L - 1, h)[0]
        recon = (pre[f0][None, :] * D[:, f0]).sum(-1) + c
        return sum(beta[cid] * pre[cid] for cid, _ in fb.concepts) + (margin_grad * (h[0] - recon)).sum()
    return fn


def margin_gradient_last(fb):
    """d margin / d h_{L-1}[CLS] of the frozen model at the clean point (a constant vector)."""
    h = fb.h[-1].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        g = torch.autograd.grad(fb.margin_from_h(h), h)[0]
    return g[0].detach()


def baseline_x0(fb, tokenizer):
    """x0 of the [MASK] baseline: content tokens -> [MASK], CLS / SEP unchanged, same positions."""
    ids = fb.batch['input_ids'].clone()
    ids[:, 1:-1] = tokenizer.mask_token_id
    with torch.no_grad():
        return fb.model.bert.embeddings(input_ids=ids)[0]


def gradient(fb, x0=None, **kw):
    x = (fb.x0 if x0 is None else x0).detach().clone().requires_grad_(True)
    with torch.enable_grad():
        return torch.autograd.grad(chain_root(fb, x, **kw), x)[0].detach()


def gxi(fb, base=None, **kw):
    """Gradient x input (base=None) or gradient x (input - base), per token, at the clean input."""
    g = gradient(fb, **kw)
    return (g * (fb.x0 if base is None else fb.x0 - base)).sum(-1)


def integrated_gradients(fb, base, steps=64, **kw):
    """IG of the chain from base to x0 (Gauss-Legendre, `steps` nodes); returns (scores, completeness
    error |sum - (R(x0) - R(base))|)."""
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    total = torch.zeros_like(fb.x0)
    for a, w in zip((nodes + 1) / 2, weights / 2):
        total += float(w) * gradient(fb, base + float(a) * (fb.x0 - base), **kw)
    scores = (total * (fb.x0 - base)).sum(-1)
    with torch.no_grad():
        diff = float(chain_root(fb, fb.x0, **kw) - chain_root(fb, base, **kw))
    return scores, abs(float(scores.sum()) - diff)


def replacement_predictions(fb, base, **kw):
    """Predicted root change when token q alone is replaced by its baseline row, for every q:
    R(x0) - R(x0 with row q = base[q]) (special tokens: 0).  One forward per token."""
    out = torch.zeros(fb.T, dtype=fb.x0.dtype)
    with torch.no_grad():
        r0 = float(chain_root(fb, fb.x0, **kw))
        for q in range(1, fb.T - 1):
            x = fb.x0.clone()
            x[q] = base[q]
            out[q] = r0 - float(chain_root(fb, x, **kw))
    return out


def real_root(fb, input_ids):
    """Causally weighted concept metric of the REAL model on `input_ids` (TopK codes of the clean
    input's active concepts at the last-layer CLS)."""
    from .sae_hooks import attention_module, output_hook
    store = {}
    last = fb.L - 1

    def fn(out):
        store['z'] = fb.saes[last].encode(out)[0, 0]
        return out
    ids = torch.as_tensor(input_ids, device=fb.x0.device).view(1, -1)
    with torch.no_grad(), output_hook(attention_module(fb.model, last), fn):
        fb.model(input_ids=ids, attention_mask=torch.ones_like(ids))
    return sum(w * float(store['z'][c]) for c, w in fb.concepts)


def real_effects(fb, tokenizer):
    """Real root change per content token: [MASK] replacement and deletion (as the evaluator)."""
    ids = fb.batch['input_ids'][0].tolist()
    r0 = real_root(fb, ids)
    mask, delete = [0.] * fb.T, [0.] * fb.T
    for q in range(1, fb.T - 1):
        m = list(ids); m[q] = tokenizer.mask_token_id
        mask[q] = r0 - real_root(fb, m)
        delete[q] = r0 - real_root(fb, ids[:q] + ids[q + 1:])
    return {'root_real': r0, 'mask': mask, 'delete': delete}


def spearman_content(a, b):
    """Spearman over content tokens (special tokens excluded); None if undefined."""
    from .adaptive_circuit import spearman
    return spearman(list(a)[1:-1], list(b)[1:-1])
