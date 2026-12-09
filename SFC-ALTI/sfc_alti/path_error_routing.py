"""Path-specific SAE reconstruction-error propagation for OV vs QK (QK diagnostic, Notebook 27, Experiment 3).

Where OV and QK branch (BERT, SAE at attention.output.LayerNorm = h_l):

    h_l -splice-> MLP_l + residual -> LN2 -> x_{l+1} --+--> W_Q, W_K -> P_{l+1}        (QK edges)
                                                       +--> W_V -> values              (OV edges)
                                                       +--> residual into r1_{l+1}     (OV edges)

MLP_l and LN2 are shared; the branch is the projection of layer l+1 that consumes x_{l+1}.  Layer 0 has no SAE upstream
(tokens feed Q / K / V directly).  Concept root: read from h_{L-1} before any splice.  Margin root: the last splice feeds
MLP_{L-1} -> pooler -> classifier (no attention: OV-type).

Splice with error weight gamma:  s_gamma(h) = (1 - gamma) (D a(h) + c + e_const) + gamma h;  Jacobian J_f + gamma J_e
(J_f: active features, J_e = I - J_f: the error path).

(E) LOCAL EDGE-LEVEL ROUTING  (routed_root).  At every splice two copies with identical values are formed,
    h^ov = s_{gamma_ov}(h_l),  h^qk = s_{gamma_qk}(h_l);  x^ov_{l+1} = LN2-MLP(h^ov) feeds W_V and the residual,
    x^qk_{l+1} = LN2-MLP(h^qk) feeds W_Q and W_K;  h_{l+1} = LN1(x^ov + O(P(x^qk), V(x^ov))).
    Rule: the error factor at splice l is gamma_qk if the backward signal leaves x_{l+1} through the Q / K projections,
    gamma_ov if it leaves through V or the residual.  The shared MLP_l / LN2 belong to the copy they feed.  A path is
    gated per splice by its own immediate downstream edge (a path entering V at l+1 and Q at l+3 gets gamma_ov at
    splices l, l+1 and gamma_qk at splice l+2).  LOCAL: it is not a global OV / QK path decomposition.

(G) GLOBAL PATH-CLASS ROUTING  (global_specs).  In the linearised graph the gradient is a sum over paths of products of
    edge Jacobians.  A path is QK-class if it contains at least one attention-pattern edge anywhere.  gamma_ov on every
    splice of OV-class paths, gamma_qk on every splice of QK-class paths.  Because the classes partition the sum and the
    factor is uniform within a class, exactly
        s_G(gamma_ov, gamma_qk) = OV(gamma_ov) + [Total(gamma_qk) - OV(gamma_qk)]
    (OV = every pattern frozen, Total = every pattern live): algebraically a combination of component scores with
    weights fixed by path identity (no tuning).

Reductions (tests): E(g, g) = chain with error weight g (E(0,0) = M6+QK, E(1,1) = M5+QK); E without the QK factor =
OV(gamma_ov) (M6 / M5), because x^qk is then unused; G(g, g) = the same; all configurations share the forward value.
"""
import torch
from . import integrated_feature_path as IFP
from . import gate_restoration as GR


def routed_root(fb, G, X, gamma_ov, gamma_qk, root='concept', restore=('qk',), value='frozen', concepts=None,
                check_tol=None, share_equal=True):
    """(E) root of the dual-copy chain from x0-space points X [n, T, d].  restore: gate factors restored as in
    gate_restoration.chain_root (the QK factor is what makes the Q / K copy matter).  share_equal: when
    gamma_ov == gamma_qk use one copy (bit-identical to chain_root); False forces two copies (tests)."""
    if root not in IFP.ROOTS:
        raise ValueError(root)
    concepts = fb.concepts if concepts is None else concepts
    if root == 'concept' and not concepts:
        raise ValueError('concept root with at least one active concept required')
    rs = GR.restore_set(restore)
    L = fb.L
    x_ov = x_qk = X
    h = None
    for l in range(L):
        layer = fb.model.bert.encoder.layer[l]
        h = GR.attention_block(layer, x_ov, x_qk, G.P[l], G.s1[l], rs, value)
        if l == L - 1 and root == 'concept':
            break
        h_ov = IFP._splice(fb, G, l, h, gamma_ov, check_tol)
        if l == L - 1:
            h = h_ov
            break
        x_ov = GR.mlp_block(layer, h_ov, G.gate[l], G.s2[l], rs, value)
        if 'qk' not in rs:
            x_qk = x_ov                                     # unused by frozen patterns
        elif share_equal and gamma_qk == gamma_ov:
            x_qk = x_ov
        else:
            h_qk = IFP._splice(fb, G, l, h, gamma_qk, check_tol)
            x_qk = GR.mlp_block(layer, h_qk, G.gate[l], G.s2[l], rs, value)
    if root == 'concept':
        return IFP._concept_root(fb, h[:, 0], concepts)
    return GR.margin_head(fb, G, h, rs, value)


def routed_spec(gamma_ov, gamma_qk, restore=('qk',), share_equal=True):
    """Spec for gate_restoration.path_scores (kind 'fn')."""
    rs = tuple(sorted(GR.restore_set(restore)))

    def fn(fb, G, X, root, check_tol):
        return routed_root(fb, G, X, gamma_ov, gamma_qk, root, rs, check_tol=check_tol, share_equal=share_equal)
    return dict(kind='fn', fn=fn, gamma_ov=float(gamma_ov), gamma_qk=float(gamma_qk), restore=rs)


def global_scores(ov, total, gamma_ov, gamma_qk):
    """(G) from component scores: ov[g] / total[g] = OV / Total scores of the chain with error weight g (same gates,
    same restore set apart from the QK factor).  Returns (total_G, ov_part, qk_part)."""
    qk = total[gamma_qk] - ov[gamma_qk]
    return ov[gamma_ov] + qk, ov[gamma_ov], qk


def splice_conservation(fb, G, l, h, g):
    """<g, h> = sum_f a_f <g[p], d_f> + sum_p <g[p], c> + sum_p <g[p], e[p]> at splice l (h = D a + c + e at the point).
    Returns the absolute conservation error (per point)."""
    p = fb.parts[l]
    pt, pos, feat = G.active[l]
    with torch.no_grad():
        a = ((h[pt, pos] - p['c']) * p['W_enc'][feat]).sum(-1) + p['b_enc'][feat]
        fv = a * (g[pt, pos] * p['D'][:, feat].T).sum(-1)
        feats = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype).index_add(0, pt, fv)
        rest = (g * p['c']).sum((-1, -2)) + (g * G.e[l]).sum((-1, -2))
        return ((g * h).sum((-1, -2)) - feats - rest).abs()
