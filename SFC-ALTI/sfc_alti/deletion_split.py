"""Deletion split of token effects into OV / attention renormalisation / score change / position shift
(Step 1 of the bilinear-QK plan; real model, forward passes plus one pattern-space backward pass).

Why: every "real QK effect" of Notebook 27 zeroes a row of x0.  A zeroed row keeps a key (b_K) and drives the LayerNorm of
that position to a near-zero variance; the official evaluator instead DELETES the token, which removes its key from every
softmax.  This module measures what deletion does to attention, with the length and positions fixed where possible.

For content token t of one unpadded row (CLS / SEP never removed), four interventions:

    cut      every layer's CLEAN pattern with column t set to 0 (t's value is no longer read; rows sum to 1 - P[., t])
    renorm   the same, rows renormalised: P'[q, j] = P[q, j] / (1 - P[q, t])  -- what a softmax over the other keys gives
             when the other keys' scores do not change (closed form, no QK computation)
    mask     the real model with key t masked (-inf) in every layer, attention live: t leaves the context, positions and
             every other token unchanged.  Nothing reads position t any more (checked: its row can be anything)
    delete   the official perturbation, token removed from the ids (shorter sequence, positions shift):
             gate_restoration.deletion_effects

Effects E_k = R(x) - R(k) for both roots (concept: SAE pre-activation readout at CLS of layer L-1, as Notebook 27;
margin: logit margin of the predicted class).  Telescoping split, exact by construction:

    E_del = E_cut                  'ov'        t's value removed; LN / GELU / tanh live, patterns otherwise clean
          + (E_ren  - E_cut)       'renorm'    t's attention mass redistributed over the other keys
          + (E_mask - E_ren)       'score'     the other keys' scores change because upstream streams changed (QK proper)
          + (E_del  - E_mask)      'position'  position shift of physical deletion

Per layer: E_l = R(x) - R(renorm everywhere except layer l live-masked); score_l = E_l - E_ren.
interaction = score - sum_l score_l.  score_0 = 0 exactly in exact arithmetic (layer-0 inputs of the other tokens are
unchanged, so their softmax over the remaining keys IS the renormalised pattern): a check.

Pattern-space linear readouts (real model with every layer's pattern an input; LN, GELU, tanh live).
G(A) = dR/dP at patterns A.  From state A to state B:  R(A) - R(B) ~= -sum_l <G_l(A), P_B,l - P_A,l>.

    cut_lin          = sum_l <G(clean), P - C>       predicts E_cut          (a cheap token score in its own right)
    ren_lin          = sum_l <G(clean), C - Rn>      predicts renorm part    (closed form: no QK computation)
    score_lin_clean  = -sum_l <G(clean), Pm - Rn>    predicts score part     ORACLE: uses the TRUE masked patterns Pm
    score_lin_ren    = -sum_l <G(Rn), Pm - Rn>       predicts score part     ORACLE, gradient at each token's own state

The oracles bound what a perfect prediction of the pattern change (e.g. by a bilinear QK decomposition) could achieve
with a linear readout: if they fail, predicting the scores better cannot rescue the token-level QK term.
"""
import math
import torch
from . import integrated_feature_path as IFP
from . import gate_restoration as GR

LIVE = 'live'
PARTS = ('ov', 'renorm', 'score', 'position')
EFFECTS = ('cut', 'ren', 'mask', 'del')
PREDS = ('cut_lin', 'ren_lin', 'score_lin_clean', 'score_lin_ren')


# ====================================================================================
# patterns
# ====================================================================================
def _key_mask(n, T, keys, device):
    """[n, T] bool, True at key keys[i] of item i (keys: LongTensor [n] or None)."""
    m = torch.zeros(n, T, dtype=torch.bool, device=device)
    if keys is not None:
        m[torch.arange(n, device=device), keys.to(device)] = True
    return m


def cut_pattern(P, keys):
    """P [n, H, T, T]: column keys[i] of item i set to 0 (rows no longer sum to 1)."""
    n, _, T, _ = P.shape
    return P.masked_fill(_key_mask(n, T, keys, P.device)[:, None, None, :], 0.)


def renorm_pattern(P, keys, eps=1e-12):
    """cut_pattern with every row renormalised to sum 1 (eps guards the unread query row t when P[t, t] ~ 1)."""
    C = cut_pattern(P, keys)
    return C / C.sum(-1, keepdim=True).clamp_min(eps)


def masked_probs(layer, x, keys=None):
    """softmax(Q K^T / sqrt(d_k)) of a BERT layer with key keys[i] masked (-inf) for item i; keys None = IFP._probs."""
    a = layer.attention.self
    q, k = IFP._split(a, a.query(x)), IFP._split(a, a.key(x))
    s = q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size)
    if keys is not None:
        s = s.masked_fill(_key_mask(x.shape[0], x.shape[1], keys, x.device)[:, None, None, :], float('-inf'))
    return torch.softmax(s, dim=-1)


# ====================================================================================
# real model with per-layer pattern modes
# ====================================================================================
def run(fb, X, modes, keys=None, record=False):
    """REAL BERT from x0-space points X [n, T, d] (same arithmetic as gate_restoration.real_values).
    modes: per layer LIVE (softmax over the keys not masked by `keys`) or a pattern [n or 1, H, T, T] (pinned).
    Differentiable; the caller chooses no_grad / enable_grad.  Returns dict(concept [n] if fb.concepts, margin [n],
    patterns (record: the pattern used at every layer))."""
    if len(modes) != fb.L:
        raise ValueError(f'one mode per layer required ({len(modes)} != {fb.L})')
    out, rec = {}, []
    x, n = X, X.shape[0]
    for l in range(fb.L):
        layer = fb.model.bert.encoder.layer[l]
        m = modes[l]
        if isinstance(m, str):
            if m != LIVE:
                raise ValueError(f'unknown mode {m!r}')
            P = masked_probs(layer, x, keys)
        else:
            P = m.expand(n, -1, -1, -1)
        if record:
            rec.append(P)
        h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, P))
        if l == fb.L - 1 and fb.concepts:
            out['concept'] = IFP._concept_root(fb, h[:, 0], fb.concepts)
        x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))
    out['margin'] = IFP._margin(fb, fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0]))))
    if record:
        out['patterns'] = rec
    return out


def roots_of(out):
    return [r for r in ('concept', 'margin') if r in out]


def pattern_grads(fb, X, patterns):
    """G = dR/dP_l of the real model with every layer's pattern an input, at patterns [n, H, T, T] (one set per item;
    items are independent, so the gradient of the summed root is the per-item gradient).  {root: [L x [n, H, T, T]]}."""
    leaves = [p.detach().clone().requires_grad_(True) for p in patterns]
    with torch.enable_grad():
        out = run(fb, X.detach(), leaves)
        rs = roots_of(out)
        res = {}
        for i, r in enumerate(rs):
            g = torch.autograd.grad(out[r].sum(), leaves, retain_graph=i < len(rs) - 1)
            res[r] = [t.detach() for t in g]
    return res


def _dot(G, D):
    """sum_l <G_l, D_l> per item: G, D lists of [n or 1, H, T, T] -> [n]."""
    return sum((g * d).sum((1, 2, 3)) for g, d in zip(G, D))


# ====================================================================================
# the split of one row
# ====================================================================================
def deletion_split(fb, chunk=16, per_layer=True, deletion=None):
    """Effects, parts, per-layer score parts and pattern-space readouts for every content token of one row.
    deletion: optional precomputed gate_restoration.deletion_effects(fb) (else computed here).
    All outputs float64 CPU [T] ([CLS] / [SEP] entries 0); layer [L, T]."""
    T, L, dev = fb.T, fb.L, fb.x0.device
    X0 = fb.x0[None]
    clean = [p[None] for p in fb.P]
    with torch.no_grad():
        ref = run(fb, X0, [LIVE] * L)
        pin = run(fb, X0, clean)
    rs = roots_of(ref)
    Gc = pattern_grads(fb, X0, clean)
    z = lambda: torch.zeros(T, dtype=torch.float64)
    eff = {r: {k: z() for k in EFFECTS} for r in rs}
    pred = {r: {k: z() for k in PREDS} for r in rs}
    layer = {r: torch.zeros(L, T, dtype=torch.float64) for r in rs}
    checks = dict(pin_vs_live=max(abs(float(ref[r][0] - pin[r][0])) for r in rs), layer0_pattern=0.)
    qs = list(range(1, T - 1))
    for i in range(0, len(qs), chunk):
        part = qs[i:i + chunk]
        n = len(part)
        keys = torch.tensor(part, device=dev)
        X = X0.expand(n, -1, -1)
        Pc = [p.expand(n, -1, -1, -1) for p in clean]
        C = [cut_pattern(p, keys) for p in Pc]
        Rn = [renorm_pattern(p, keys) for p in Pc]
        with torch.no_grad():
            v_cut = run(fb, X, C)
            v_ren = run(fb, X, Rn)
            v_mask = run(fb, X, [LIVE] * L, keys, record=True)
            v_lay = []
            if per_layer:
                for l in range(L):
                    modes = list(Rn)
                    modes[l] = LIVE
                    v_lay.append(run(fb, X, modes, keys))
        Pm = v_mask.pop('patterns')
        checks['layer0_pattern'] = max(checks['layer0_pattern'], float((Pm[0] - Rn[0]).abs().max()))
        Gr = pattern_grads(fb, X, Rn)
        dP = [a - b for a, b in zip(Pm, Rn)]
        for r in rs:
            R0 = ref[r][0]
            for k, v in (('cut', v_cut), ('ren', v_ren), ('mask', v_mask)):
                eff[r][k][part] = (R0 - v[r]).double().cpu()
            for l, v in enumerate(v_lay):
                layer[r][l, part] = (v_ren[r] - v[r]).double().cpu()          # E_l - E_ren
            with torch.no_grad():
                pred[r]['cut_lin'][part] = _dot(Gc[r], [a - b for a, b in zip(Pc, C)]).double().cpu()
                pred[r]['ren_lin'][part] = _dot(Gc[r], [a - b for a, b in zip(C, Rn)]).double().cpu()
                pred[r]['score_lin_clean'][part] = (-_dot(Gc[r], dP)).double().cpu()
                pred[r]['score_lin_ren'][part] = (-_dot(Gr[r], dP)).double().cpu()
        del v_cut, v_ren, v_mask, v_lay, Pm, Gr, dP, C, Rn
    dele = GR.deletion_effects(fb, chunk) if deletion is None else deletion
    for r in rs:
        eff[r]['del'] = torch.as_tensor(dele[r], dtype=torch.float64).clone()
    parts = {r: split_parts(eff[r]) for r in rs}
    inter = {r: parts[r]['score'] - layer[r].sum(0) for r in rs}
    checks['layer0_score'] = max(float(layer[r][0].abs().max()) / max(1., abs(float(ref[r][0]))) for r in rs) if per_layer else None
    checks['finite'] = all(bool(torch.isfinite(t).all()) for r in rs for d in (eff[r], pred[r]) for t in d.values()) and \
        all(bool(torch.isfinite(layer[r]).all()) for r in rs)
    return dict(effects=eff, parts=parts, layer=layer, interaction=inter, preds=pred,
                root_values={r: float(ref[r][0]) for r in rs}, checks=checks)


def split_parts(e):
    """Telescoping parts from the four effects (dict of [T] tensors or arrays)."""
    return dict(ov=e['cut'], renorm=e['ren'] - e['cut'], score=e['mask'] - e['ren'], position=e['del'] - e['mask'])


# ====================================================================================
# checks used by the sanity stage and the tests
# ====================================================================================
def unread_check(fb, t, seed=0):
    """Masking key t in every layer makes position t unread: replacing x0[t] by noise must leave both roots unchanged.
    Returns max |difference| over roots."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    X = fb.x0[None].clone()
    X2 = X.clone()
    X2[0, t] = torch.randn(X.shape[-1], generator=g).to(X) * X[0, t].std() * 3
    keys = torch.tensor([t], device=X.device)
    with torch.no_grad():
        a, b = run(fb, X, [LIVE] * fb.L, keys), run(fb, X2, [LIVE] * fb.L, keys)
    return max(float((a[r] - b[r]).abs().max()) for r in roots_of(a))


def readout_fd_check(fb, t, eps=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6)):
    """Finite-difference check of the pattern-space gradient at the renormalised state of token t along the true
    pattern change D = Pm - Rn:  (R(Rn + eps D) - R(Rn)) / eps  vs  <G(Rn), D>.  Best relative error over eps per root
    (meaningful in float64)."""
    X = fb.x0[None]
    keys = torch.tensor([t], device=X.device)
    Rn = [renorm_pattern(p[None], keys) for p in fb.P]
    with torch.no_grad():
        Pm = run(fb, X, [LIVE] * fb.L, keys, record=True)['patterns']
        D = [a - b for a, b in zip(Pm, Rn)]
        base = run(fb, X, Rn)
    G = pattern_grads(fb, X, Rn)
    out = {}
    for r in roots_of(base):
        lin = float(_dot(G[r], D)[0])
        best = math.inf
        for e in eps:
            with torch.no_grad():
                v = run(fb, X, [a + e * d for a, d in zip(Rn, D)])
            fd = float(v[r][0] - base[r][0]) / e
            best = min(best, abs(fd - lin) / max(1e-6, abs(lin)))    # floor: a near-zero readout is not a relative test
        out[r] = dict(rel_error=best, linear=lin)
    return out
