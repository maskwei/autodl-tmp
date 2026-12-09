"""Integrated Feature-Path attribution (Idea 4).

The existing graph methods (sfc_alti.attribution_graph) linearise BERT + per-layer SAEs at ONE point,
the actual input x: a clean pass records the gates (attention probabilities, LayerNorm denominators,
GELU gate Phi(u) = GELU(u)/u, pooler tanh(v)/v, TopK active set, SAE error), and a frozen pass reusing
them is affine in the input.  M6 (graph_feature_paths) keeps the feature paths only (errors are
constants), M5 (graph_total) propagates through everything.

Idea 4 re-linearises along a path.  At m points x(alpha) = b + alpha (x - b) it runs a fresh clean
pass of the REAL model (SAEs only read, never spliced) at x(alpha), re-freezes every gate there, takes
the gradient of the root through that frozen graph, averages the m gradients and multiplies by (x - b):
Integrated Gradients over a SEQUENCE of frozen feature graphs.

Input space (as M5 / M6): x0 = model.bert.embeddings(input_ids), the embedding-layer output (word +
position + segment embeddings, then the embedding LayerNorm).  Only CONTENT rows are interpolated; the
[CLS] / [SEP] rows of every baseline are x0 itself, so they stay at x0 for every alpha and score 0.

Error paths (gamma).  At every spliced layer
    h_out = (1 - gamma) (D a_A(h) + c + e_const) + gamma h,
a_A(h) the active codes linear in their pre-activation, e_const the error of the clean pass at the same
point.  At the freezing point D a_A + c + e_const = h, so the value is h for every gamma (asserted);
the Jacobian is (1 - gamma) D W_A + gamma I: gamma = 0 -> feature paths only (M6), gamma = 1 -> no SAE in
the chain (M5).

Root (fixed by the actual input x, identical at every alpha).
    concept: sum_{c active at x, w_c != 0} w_c * pre_c(h_{L-1}[CLS])   (SAE PRE-activation, linear;
             exactly FrozenBert.root_from_h).  A concept inactive at some x(alpha) still has a
             well-defined pre-activation, so nothing has to be decided for it; how often it happens
             is reported (PointGates.concept_inactive).
    margin:  logit margin of the predicted class at x (layer L-1 MLP, LN, pooler tanh frozen, as
             FrozenBert.margin_from_h; in the feature-path mode the layer L-1 SAE is spliced, as M6).

m = 1 means alpha = 1 (the frozen graph at the actual input: the current method), NOT alpha = 0.5 and
not alpha = 0, whatever the quadrature rule.
"""
import math
import torch

RULES = ('midpoint', 'left_riemann', 'right_riemann')
BASELINES = ('zero', 'pad', 'mask')
ROOTS = ('concept', 'margin')


# ====================================================================================
# quadrature, baselines
# ====================================================================================
def alphas(m, rule='midpoint'):
    """Interpolation coefficients (uniform weights 1/m).

    m = 1 -> [1.0] for EVERY rule: one frozen graph at the actual input x, i.e. the current method
    (M6 for gamma = 0, M5 for gamma = 1).  It is deliberately not the midpoint 0.5 (nor the left point 0).
    m >= 2: midpoint (j - 0.5) / m, left_riemann (j - 1) / m, right_riemann j / m, j = 1..m."""
    if rule not in RULES:
        raise ValueError(f'rule must be one of {RULES}: {rule!r}')
    m = int(m)
    if m < 1:
        raise ValueError('m >= 1 required')
    if m == 1:
        return [1.0]
    if rule == 'midpoint':
        return [(j - .5) / m for j in range(1, m + 1)]
    if rule == 'left_riemann':
        return [(j - 1) / m for j in range(1, m + 1)]
    return [j / m for j in range(1, m + 1)]


def baseline_x0(fb, tokenizer, kind='zero'):
    """Baseline b in x0 space.  Content rows: 0 ('zero'; M5 / M6 use gradient x x0, i.e. this baseline),
    or the embedding-layer output of [PAD] / [MASK] at that position ('pad' / 'mask'; 'mask' is the C-8
    baseline, token_sources.baseline_x0).  [CLS] / [SEP] rows are x0 exactly for every kind."""
    if kind not in BASELINES:
        raise ValueError(f'baseline must be one of {BASELINES}: {kind!r}')
    if kind == 'zero':
        b = torch.zeros_like(fb.x0)
    else:
        ids = fb.batch['input_ids'].clone()
        ids[:, 1:-1] = tokenizer.mask_token_id if kind == 'mask' else tokenizer.pad_token_id
        with torch.no_grad():
            b = fb.model.bert.embeddings(input_ids=ids)[0].clone()
    b[0], b[-1] = fb.x0[0], fb.x0[-1]
    return b.detach()


def path_points(x0, base, al):
    """x(alpha) = b + alpha (x0 - b) for a list of alphas -> [n, T, d].  alpha == 1 gives x0 bit for bit
    (so m = 1 runs the frozen graph at exactly the input of the existing method)."""
    pts = []
    for a in al:
        pts.append(x0 if float(a) == 1. else base + float(a) * (x0 - base))
    return torch.stack(pts).detach()


# ====================================================================================
# batched pieces of BERT (same arithmetic as FrozenBert, leading batch axis = points)
# ====================================================================================
def _split(a, y):                     # [n, T, H*dk] -> [n, H, T, dk]
    n, T, _ = y.shape
    return y.view(n, T, a.num_attention_heads, a.attention_head_size).permute(0, 2, 1, 3)


def _probs(layer, x):
    a = layer.attention.self
    q, k = _split(a, a.query(x)), _split(a, a.key(x))
    return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size), dim=-1)


def _attn_out(layer, x, P):
    a = layer.attention.self
    v = _split(a, a.value(x))
    n, T = x.shape[:2]
    return layer.attention.output.dense((P @ v).permute(0, 2, 1, 3).reshape(n, T, -1))


def _sigma(r, ln):
    return torch.sqrt(r.var(-1, unbiased=False, keepdim=True) + ln.eps)


def _ln(r, sigma, ln):
    return ln.weight * (r - r.mean(-1, keepdim=True)) / sigma + ln.bias


def _phi(u):
    return 0.5 * (1 + torch.erf(u / math.sqrt(2)))


def _gelu(u):
    return u * _phi(u)


def _concept_root(fb, h_cls, concepts):
    """sum_c w_c pre_c(h_{L-1}[CLS]) for a batch of CLS rows [n, d] (pre-activation, linear)."""
    p = fb.parts[fb.L - 1]
    ids = [c for c, _ in concepts]
    w = torch.tensor([w for _, w in concepts], device=h_cls.device, dtype=h_cls.dtype)
    pre = (h_cls - p['c']) @ p['W_enc'][ids].T + p['b_enc'][ids]
    return (pre * w).sum(-1)


def _margin(fb, logits):
    return logits[:, fb.target] - logits[:, 1 - fb.target]


# ====================================================================================
# clean pass at a batch of points: the gates
# ====================================================================================
class PointGates:
    """Clean pass of the REAL model at points X [n, T, d] (SAEs read only, never spliced); every gate is
    recorded exactly as FrozenBert records it at x:
        P[l] [n,H,T,T] softmax probabilities;  s1[l], s2[l] [n,T,1] LN denominators sqrt(var + eps)
        (the LN mean, gamma and beta stay live: they are linear);  gate[l] [n,T,4d] Phi(u) = GELU(u)/u;
        tgate [n,d] pooler tanh(v)/v;  active[l] = (point, position, feature) of TopK codes > 0;
        e[l] [n,T,d] SAE error h - decode(z).
    Root values of the real model at the points: root_preact (concept root, pre-activation readout, the
    frozen root), root_topk (post-TopK codes), margin.  concept_inactive [n, n_concepts]: z_c(x(alpha))
    at CLS == 0 for the concepts fixed by x."""

    def __init__(self, fb, X, concepts=None, keep_h=False):
        model, saes, L = fb.model, fb.saes, fb.L
        self.n, self.T, self.d = X.shape
        self.P, self.s1, self.s2, self.gate, self.active, self.e, self.h = ([] for _ in range(7))
        concepts = fb.concepts if concepts is None else concepts
        with torch.no_grad():
            x = X
            for l in range(L):
                layer = model.bert.encoder.layer[l]
                ln1, ln2 = layer.attention.output.LayerNorm, layer.output.LayerNorm
                P = _probs(layer, x)
                r1 = x + _attn_out(layer, x, P)
                h = ln1(r1)
                z = saes[l].encode(h)
                u = layer.intermediate.dense(h)
                g = _phi(u)
                r2 = h + layer.output.dense(u * g)
                nz = (z > 0).nonzero()
                self.active.append((nz[:, 0], nz[:, 1], nz[:, 2]))
                self.e.append(h - saes[l].decode(z))
                self.P.append(P); self.s1.append(_sigma(r1, ln1)); self.s2.append(_sigma(r2, ln2)); self.gate.append(g)
                if keep_h:
                    self.h.append(h)
                if l == L - 1:
                    self.z_cls_last = z[:, 0]
                    self.h_last = h
                x = ln2(r2)
            v = model.bert.pooler.dense(x[:, 0])
            big = v.abs() > 1e-6
            self.tgate = torch.where(big, torch.tanh(v) / torch.where(big, v, torch.ones_like(v)), torch.ones_like(v))
            self.margin = _margin(fb, model.classifier(torch.tanh(v)))
            if concepts:
                ids = [c for c, _ in concepts]
                w = torch.tensor([w for _, w in concepts], device=X.device, dtype=X.dtype)
                self.root_preact = _concept_root(fb, self.h_last[:, 0], concepts)
                self.root_topk = (self.z_cls_last[:, ids] * w).sum(-1)
                self.concept_inactive = self.z_cls_last[:, ids] <= 0
            else:
                self.root_preact = self.root_topk = self.concept_inactive = None

    def root(self, kind):
        return self.root_preact if kind == 'concept' else self.margin


def secant_gates(fb, base):
    """C-8's frozen values (token_sources.secant_frozen: attention patterns and LN denominators = mean of
    the real-model forwards at x0 and at the baseline, GELU multiplier = secant slope), plus a pooler
    tanh secant (needed only by the margin root, which C-8 never had), with the TopK active set and the
    SAE errors of the clean input x (fb).  Returned in PointGates layout with n = 1."""
    from . import token_sources as TS
    F = TS.secant_frozen(fb, base)
    G = PointGates.__new__(PointGates)
    G.n, G.T, G.d = 1, fb.T, fb.d
    G.P = [p[None] for p in F['P']]
    G.s1 = [s[None] for s in F['s1']]
    G.s2 = [s[None] for s in F['s2']]
    G.gate = [g[None] for g in F['gate']]
    G.active = [(torch.zeros_like(pos), pos, feat) for pos, feat, _ in fb.feats]
    G.e = [e[None] for e in fb.e]
    with torch.no_grad():                               # pooler pre-activation at both endpoints
        v1 = _pooler_pre(fb, fb.x0)
        v0 = _pooler_pre(fb, base)
        d = v1 - v0
        small = d.abs() <= 1e-6
        G.tgate = torch.where(small, 1 - torch.tanh(v1) ** 2,
                              (torch.tanh(v1) - torch.tanh(v0)) / torch.where(small, torch.ones_like(d), d))[None]
    return G


def _pooler_pre(fb, x0):
    with torch.no_grad():
        x = x0[None]
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            h = layer.attention.output.LayerNorm(x + _attn_out(layer, x, _probs(layer, x)))
            x = layer.output.LayerNorm(h + layer.output.dense(_gelu(layer.intermediate.dense(h))))
        return fb.model.bert.pooler.dense(x[0, 0])


# ====================================================================================
# frozen forward (differentiable in X), live forward (the real model, for IG)
# ====================================================================================
def _splice(fb, G, l, h, gamma, check_tol=None):
    """(1 - gamma) (D a_A(h) + c + e_const) + gamma h with the active set / errors of G at layer l."""
    if gamma == 1:
        return h                                        # all paths: no SAE in the chain (exactly M5)
    p = fb.parts[l]
    pt, pos, feat = G.active[l]
    pre = (h - p['c']) @ p['W_enc'].T + p['b_enc']      # [n, T, F]
    a = pre[pt, pos, feat]
    Z = torch.zeros_like(pre).index_put((pt, pos, feat), a)
    rec = Z @ p['D'].T + p['c'] + G.e[l].detach()
    out = rec if gamma == 0 else (1 - gamma) * rec + gamma * h
    if check_tol is not None:
        err = float((out - h).detach().abs().max())
        scale = max(1., float(h.detach().abs().max()))
        assert err <= check_tol * scale, f'splice value differs from h at the freezing point (layer {l}, gamma {gamma}): {err:.3e}'
    return out


def frozen_root(fb, G, X, gamma=0., root='concept', concepts=None, check_tol=None):
    """Root of the frozen chain with the gates of G (one set per point), differentiable in X [n, T, d].
    gamma: weight of the error paths (0 = feature paths, as M6; 1 = all paths, as M5).
    check_tol: assert (at the freezing points only) that every splice returns h."""
    if root not in ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    L = fb.L
    x, h = X, None
    for l in range(L):
        layer = fb.model.bert.encoder.layer[l]
        h = _ln(x + _attn_out(layer, x, G.P[l]), G.s1[l], layer.attention.output.LayerNorm)
        if l == L - 1 and root == 'concept':
            break
        h = _splice(fb, G, l, h, gamma, check_tol)
        if l == L - 1:
            break
        x = _ln(h + layer.output.dense(layer.intermediate.dense(h) * G.gate[l]), G.s2[l], layer.output.LayerNorm)
    if root == 'concept':
        return _concept_root(fb, h[:, 0], concepts)
    layer = fb.model.bert.encoder.layer[L - 1]
    out = _ln(h + layer.output.dense(layer.intermediate.dense(h) * G.gate[L - 1]), G.s2[L - 1], layer.output.LayerNorm)
    return _margin(fb, fb.model.classifier(fb.model.bert.pooler.dense(out[:, 0]) * G.tgate))


def live_root(fb, X, root='concept', concepts=None):
    """Root of the REAL model (no SAE in the chain, every nonlinearity live) from x0-space points X;
    concept root = the pre-activation readout of the fixed concepts (as the frozen root)."""
    concepts = fb.concepts if concepts is None else concepts
    L = fb.L
    x = X
    for l in range(L):
        layer = fb.model.bert.encoder.layer[l]
        h = layer.attention.output.LayerNorm(x + _attn_out(layer, x, _probs(layer, x)))
        if l == L - 1 and root == 'concept':
            return _concept_root(fb, h[:, 0], concepts)
        x = layer.output.LayerNorm(h + layer.output.dense(_gelu(layer.intermediate.dense(h))))
    return _margin(fb, fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0]))))


# ====================================================================================
# attribution
# ====================================================================================
def _chunks(seq, size):
    size = max(1, int(size))
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def ifp_scores(fb, base, m=16, gamma=0., rule='midpoint', root='concept', chunk=32, check_tol=1e-3, diagnostics=True):
    """Integrated feature-path token scores.  For each alpha: clean pass of the real model at x(alpha)
    (fresh gates), frozen forward with those gates (error paths weighted by gamma), gradient of the root
    w.r.t. x(alpha).  Score_q = <mean_alpha grad_q, (x0 - b)_q>.  Points run in batches of `chunk`.
    Returns (scores [T] on CPU, info)."""
    if root == 'concept' and not fb.concepts:
        raise ValueError('no active concept at CLS')
    al = alphas(m, rule)
    delta = (fb.x0 - base).detach()
    gsum = torch.zeros_like(fb.x0)
    info = dict(alphas=al, m=len(al), gamma=float(gamma), rule=rule, root=root, max_value_error=0.)
    inactive, n_pts = None, 0
    for part in _chunks(al, chunk):
        X = path_points(fb.x0, base, part)
        G = PointGates(fb, X)
        Xg = X.clone().requires_grad_(True)
        with torch.enable_grad():
            R = frozen_root(fb, G, Xg, gamma, root, check_tol=check_tol)
            grad = torch.autograd.grad(R.sum(), Xg)[0]
        ref = G.root(root)
        err = float((R.detach() - ref).abs().max())
        if check_tol is not None:
            assert err <= check_tol * max(1., float(ref.abs().max())), \
                f'frozen root differs from the real model at its own freezing point: {err:.3e}'
        info['max_value_error'] = max(info['max_value_error'], err)
        gsum += grad.sum(0)
        if diagnostics and root == 'concept':
            c = G.concept_inactive.sum(0).to(torch.float64)
            inactive = c if inactive is None else inactive + c
        n_pts += len(part)
        del G, X, Xg, grad, R
    scores = (gsum / len(al) * delta).sum(-1).detach()
    if diagnostics and root == 'concept':
        info['concept_inactive_rate'] = float(inactive.sum() / (n_pts * len(fb.concepts)))
    return scores.cpu(), info


def ig_scores(fb, base, m=16, rule='midpoint', root='concept', chunk=32):
    """Standard IG of the REAL model to the same root, in the same x0 space, same baseline, same alphas
    and weights as ifp_scores (only difference: no frozen feature graphs)."""
    if root == 'concept' and not fb.concepts:
        raise ValueError('no active concept at CLS')
    al = alphas(m, rule)
    delta = (fb.x0 - base).detach()
    gsum = torch.zeros_like(fb.x0)
    for part in _chunks(al, chunk):
        Xg = path_points(fb.x0, base, part).clone().requires_grad_(True)
        with torch.enable_grad():
            gsum += torch.autograd.grad(live_root(fb, Xg, root).sum(), Xg)[0].sum(0)
    return (gsum / len(al) * delta).sum(-1).detach().cpu(), dict(alphas=al, m=len(al), rule=rule, root=root)


def secant_scores(fb, base, root='concept'):
    """C-8 in this module's frozen chain: secant gates (secant_gates), feature paths (gamma 0), gradient x
    (x0 - base).  For the concept root it equals the existing C-8 (token_sources.secant_frozen + gradient,
    checked in tests); the margin-root version is defined here (C-8 never had one)."""
    G = secant_gates(fb, base)
    Xg = fb.x0[None].clone().requires_grad_(True)
    with torch.enable_grad():
        g = torch.autograd.grad(frozen_root(fb, G, Xg, 0., root).sum(), Xg)[0][0]
    return (g * (fb.x0 - base)).sum(-1).detach().cpu()


def real_roots(fb, base, root='concept'):
    """Real-model roots at x and at the baseline: preact readout (primary, = the frozen root) and the
    post-TopK readout (concept root only)."""
    G = PointGates(fb, torch.stack([fb.x0, base]))
    if root == 'concept':
        return dict(preact=(float(G.root_preact[0]), float(G.root_preact[1])), topk=(float(G.root_topk[0]), float(G.root_topk[1])))
    return dict(margin=(float(G.margin[0]), float(G.margin[1])))


def integrated_feature_path(ctx, ids, root_spec='concept', m=16, baseline='zero', gamma=0., rule='midpoint', chunk=32):
    """Convenience entry: ctx has model, tokenizer, saes, cfg and (for the concept root) concept_ids and
    coefficients {target_class: [w per concept]}.  root_spec: 'concept' | 'margin'.  Returns (scores, info)."""
    from .attribution_graph import FrozenBert
    t = torch.as_tensor(ids, device=next(ctx.model.parameters()).device).view(1, -1)
    batch = {'input_ids': t, 'attention_mask': torch.ones_like(t)}
    with torch.no_grad():
        target = int(ctx.model(**batch).logits.argmax(-1))
    concepts = list(zip(ctx.concept_ids, ctx.coefficients[str(target)])) if root_spec == 'concept' else None
    fb = FrozenBert(ctx.model, ctx.saes, batch, concepts)
    base = baseline_x0(fb, ctx.tokenizer, baseline)
    return ifp_scores(fb, base, m, gamma, rule, root_spec, chunk)
