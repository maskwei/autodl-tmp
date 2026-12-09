"""Challenge 1: concept-rooted, module-aware ADAPTIVE circuits on the frozen local model.

Built on attribution_graph.FrozenBert: the same node space, frozen rules (attention patterns, LN
denominators, GELU gate, pooler tanh), clean-activation baseline and graph-linear model as the v0
full graph, so the exhaustive configuration reproduces v0 exactly (tests).  The explicit operator
graph of bert_module_graph / adaptive_tracing (mean reference, real-model gradients) is NOT used
here; it stays for Challenge 2 (path patching).

Graph-linear model (as v0).  Active SAE features are linear in their pre-activation (frozen TopK
gate); errors and decoder biases are fixed leaves.  From h_{m-1} (SAE output side) to the SAE
input of layer m:

    y = h + MLP_{m-1}(h)            MLP node (m-1, p): MLP_{m-1}(h)[p]              (vector)
    r = LN2(y)                      structural, frozen, not budgeted
    z = r + sum_k O_{m,k} + b_O     head node (m, k, q): O_{m,k}[q] (after W_O)     (vector)
    h_m^in = LN1(z)                 structural;  pre_t = W_enc[t].(h_m^in[q] - c_m) + b_enc[t]

Node score (clean baseline) = <G_n, value_n>, G_n = d root / d value_n in the graph-linear model
RESTRICTED TO THE CIRCUIT: the gradient reaches n only through downstream nodes that were kept
(pruned nodes stop it).  The score is the linear prediction of minus the zero-ablation effect of
n given the kept circuit.  Without the restriction (v0 / one-shot attribution) the ranking inside
a position equals the one-shot ranking - the degeneracy of adaptive_tracing.py.

Adaptive trace (top-down, one transition per layer, every step one batched pass):
    cot(h_m^in) = sum_{kept t in layer m} G_t W_enc[t]
    gz  = LN1^T cot            head scores <gz[q], O_{m,k}[q]>      -> keep (tau_head, k_head)
    g_r = gz + sum_{kept heads} (d O_{m,k}[q] / d r)^T gz[q]
    g_y = LN2^T g_r            MLP scores <g_y[p], MLP[p]>          -> keep (tau_mlp, k_mlp)
    g_h = g_y + sum_{kept MLPs} J_MLP^T g_y
    G_f = <g_h[p], d_f>, score a_f G_f; error <g_h[p], e[p]>; decoder bias <g_h[p], c>
                                                                  -> keep (tau_feat, caps)
Layer 0: heads of layer 0, then tokens (score <g_r[q], x0[q]>).

Exhaustive configuration (tau = 1, no caps, no floor): every node kept; feature / token scores
equal v0's -graph_effects (structural consistency, tests).

Mass accounting (exact in the graph-linear model), per transition into m:
    sum_{kept t at m} a_t G_t = sum_{all features at m-1} a G + errors + decoder biases
                                + pruned heads + pruned MLPs + intrinsic bias,
    intrinsic = sum_t G_t (b_enc[t] - W_enc[t].c_m) + <cot, b_LN1> + <sum_q gz[q], b_O>
                + sum_{kept heads} <gz[q], b_V,k W_O,k^T> + <sum_p g_r[p], b_LN2>
                + sum_{kept MLPs} <g_y[p], W_out(b_in * Phi) + b_out>;
so the root telescopes into tokens + errors + decoder biases + pruned nodes + intrinsic biases.

Edges (between kept nodes only), two weights each:
    local  v0 semantics.  Feature target: contribution to pre_t (= v0 route 'res>res' for
           feature sources).  Vector module target: contribution projected on the unit
           direction of the module's clean value (all sources + bias = |value|).
    flow   contribution to the root, G_t^T J_{t<-s} a_s (feature target: G_t * local).
Flow conservation: inflow of a kept node (kept + pruned sources + errors + decoder bias +
intrinsic bias) = its score = its outflow to the kept downstream nodes.  The intrinsic bias of
every target is computed twice (by subtraction and from the bias parameters) and compared.
These are algebraic properties of the frozen graph-linear model with explicit biases; they do
NOT carry over to the spliced TopK model or to the real BERT.

Attention patterns (QK) are constants of the frozen graph.  They enter as a correction measured
in the SAME intervention: the real model's patterns P_int are recorded and
    dR_QK ~= sum_m <dR/dP_m (frozen chain, clean point), P_int,m - P_clean,m>   (first order),
plus the exact plug-in (frozen chain run with P_int).  Factor sensitivity: the chain with live
attention / live LN / live gates one at a time and all together (= the real model); the
interaction term is (all live - frozen) - sum of the single-factor changes.
"""
import math
import time
from dataclasses import dataclass, asdict
import torch
from . import attribution_graph as A


# ====================================================================================
# small linear-algebra helpers (frozen local model)
# ====================================================================================
def _sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def _layer(fb, l):
    return fb.model.bert.encoder.layer[l]


def _lnT(g, sigma, ln):
    """Transpose of the frozen LayerNorm Jacobian (y = w (x - mean x) / sigma) applied to g."""
    y = ln.weight * g / sigma
    return y - y.mean(-1, keepdim=True)


def _linln(v, sigma, ln):
    """Bias-free frozen LayerNorm of a constant vector v [d] with per-row sigma [B, 1] -> [B, d]."""
    return (ln.weight * (v - v.mean()))[None] / sigma


def _head_weights(fb, m):
    layer = _layer(fb, m)
    a = layer.attention.self
    dk = a.attention_head_size
    Wo = layer.attention.output.dense.weight.view(fb.d, fb.H, dk)      # [d, H, dk]
    Wv = a.value.weight.view(fb.H, dk, fb.d)                           # [H, dk, d]
    bV = a.value.bias.view(fb.H, dk)                                   # [H, dk]
    return Wo, Wv, bV


def _heads_back(fb, m, gz, keep):
    """sum over kept heads (k, q) of (d O_{m,k}[q] / d x)^T gz[q]  ->  [T, d] (x: input of layer m)."""
    Wo, Wv, _ = _head_weights(fb, m)
    U = torch.einsum('td,dhk->htk', gz, Wo) * keep[:, :, None].to(gz.dtype)    # d/d context
    Gv = torch.einsum('hqp,hqk->hpk', fb.P[m], U)                               # d/d value rows
    return torch.einsum('hpk,hkd->pd', Gv, Wv)


def _mlpT(fb, l, g, rows=None):
    """J_MLP^T g with the frozen gate; g [T, d] (rows=None) or [B, d] at positions `rows`."""
    layer = _layer(fb, l)
    gate = fb.gate[l] if rows is None else fb.gate[l][rows]
    return ((g @ layer.output.dense.weight) * gate) @ layer.intermediate.dense.weight


def _mlp_intrinsic(fb, l):
    """W_out (b_in * Phi) + b_out: the part of the MLP output that does not depend on h  [T, d]."""
    layer = _layer(fb, l)
    return layer.output.dense(layer.intermediate.dense.bias * fb.gate[l])


def _mask(n, idx):
    m = torch.zeros(n, dtype=torch.bool)
    if idx is not None and len(idx):
        m[torch.as_tensor(idx, dtype=torch.long)] = True
    return m


# ====================================================================================
# configuration and selection
# ====================================================================================
@dataclass
class Config:
    name: str = 'adaptive'
    tau_feat: float = .9          # |score| mass kept per SAE layer
    tau_head: float = .9          # per head-node site (layer)
    tau_mlp: float = .9           # per MLP-node site (layer)
    k_feat_pos: object = None     # max features per (layer, position)
    k_feat_layer: object = None   # max features per layer
    k_head: object = None         # max head nodes (head, query) per layer
    k_mlp: object = None          # max MLP nodes (positions) per layer
    min_share: float = 0.         # absolute floor: |score| >= min_share * |root|
    module_nodes: bool = True     # False: modules are not selectable (all pass the gradient)

    @classmethod
    def gold(cls):
        return cls(name='exhaustive', tau_feat=1., tau_head=1., tau_mlp=1.)

    @property
    def exhaustive(self):
        return (min(self.tau_feat, self.tau_head, self.tau_mlp) >= 1 and self.min_share == 0 and
                all(v is None for v in (self.k_feat_pos, self.k_feat_layer, self.k_head, self.k_mlp)))

    def as_dict(self):
        return dict(asdict(self), exhaustive=self.exhaustive)


def _choose(score, tau, cap=None, floor=0., groups=None, group_cap=None, everything=False):
    """CPU indices into the 1-D `score`: the smallest set of largest-|score| candidates covering
    `tau` of the total |score|, then the absolute floor, the per-group cap and the overall cap.
    Zero-score candidates are never chosen unless everything=True (exhaustive)."""
    s = score.detach().double().cpu().abs()
    if everything:
        return torch.arange(len(s))
    idx = (s > 0).nonzero().squeeze(1)
    if idx.numel() == 0:
        return idx
    vals = s[idx]
    order = vals.argsort(descending=True, stable=True)
    idx, vals = idx[order], vals[order]
    if tau < 1:
        need = int((vals.cumsum(0) < tau * float(vals.sum())).sum()) + 1
        idx, vals = idx[:need], vals[:need]
    if floor > 0:
        ok = vals >= floor
        idx, vals = idx[ok], vals[ok]
    if groups is not None and group_cap is not None:
        g = groups.cpu()
        count, out = {}, []
        for i in idx.tolist():
            k = int(g[i])
            if count.get(k, 0) < int(group_cap):
                count[k] = count.get(k, 0) + 1
                out.append(i)
        idx = torch.tensor(out, dtype=torch.long)
    if cap is not None:
        idx = idx[:int(cap)]
    return idx


def _sae_site(fb, l, g_h, cfg, floor):
    pos, feat, act = fb.feats[l]
    p = fb.parts[l]
    G = (g_h[pos] * p['D'][:, feat].T).sum(-1)              # d root / d a_f, aligned with fb.feats[l]
    score = act * G
    idx = _choose(score, cfg.tau_feat, cfg.k_feat_layer, 0. if cfg.exhaustive else floor, pos, cfg.k_feat_pos,
                  everything=cfg.exhaustive)
    return {'idx': idx, 'G': G, 'score': score, 'err': (g_h * fb.e[l]).sum(-1), 'cbias': g_h @ p['c']}


# ====================================================================================
# the adaptive trace
# ====================================================================================
def trace(fb, cfg, feat_override=None):
    """Top-down adaptive trace (module docstring).  feat_override (optional) {layer: indices into
    fb.feats[layer]} replaces the selected features of those layers (the concept seeds are never
    overridden); the propagation below is unchanged (selection-rule controls).  Returns a dict:
    feat[l]  {'idx': kept indices into fb.feats[l] (CPU), 'G', 'score' (all active, device)}
    err[l], cbias[l]   error / decoder-bias scores per position (device)
    head[m]  {'keep': [H, T] bool (CPU), 'score': [H, T] (CPU), 'G': gz [T, d] (device)}
    mlp[l]   {'keep': [T] bool (CPU), 'score': [T] (CPU), 'G': g_y [T, d] (device)}
    token    [T] token scores;  accounting: one exact mass balance per transition;  seconds."""
    dev = fb.x0.device
    L, T, H = fb.L, fb.T, fb.H
    mods = A.module_outputs(fb)
    mod_all = cfg.exhaustive or not cfg.module_nodes
    R = float(fb.root)
    floor = cfg.min_share * abs(R)
    tr = {'config': cfg.as_dict(), 'root_value': R, 'root_kind': 'margin' if fb.concepts is None else 'concept',
          'feat': {}, 'err': {}, 'cbias': {}, 'head': {}, 'mlp': {}, 'token': None, 'accounting': []}
    g_root = A.root_gradient(fb) if fb.concepts is None else None        # autograd: outside no_grad
    _sync(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        if fb.concepts is not None:
            pos, feat, act = fb.feats[L - 1]
            w = dict(fb.concepts)
            G = torch.tensor([w.get(int(f), 0.) if int(p) == 0 else 0. for p, f in zip(pos.tolist(), feat.tolist())],
                             dtype=act.dtype).to(dev)
            tr['feat'][L - 1] = {'idx': (G != 0).nonzero().squeeze(1).cpu(), 'G': G, 'score': act * G}
        else:
            s = _sae_site(fb, L - 1, g_root, cfg, floor)
            if feat_override is not None and (L - 1) in feat_override:
                s['idx'] = torch.as_tensor(feat_override[L - 1], dtype=torch.long).cpu()
            tr['feat'][L - 1] = s
            tr['err'][L - 1], tr['cbias'][L - 1] = s['err'], s['cbias']
            out_bias = float(fb.margin_from_h(torch.zeros_like(fb.h[-1])))
            parts = dict(features_all=float(s['score'].sum()), errors=float(s['err'].sum()),
                         decoder_bias=float(s['cbias'].sum()), intrinsic_bias=out_bias)
            tr['accounting'].append(dict(transition='out', target=R, **parts, residual=R - sum(parts.values())))
        for m in range(L - 1, -1, -1):
            site = tr['feat'][m]
            pos, feat, act = fb.feats[m]
            pm = fb.parts[m]
            Gk = torch.zeros(len(pos), dtype=act.dtype)
            if site['idx'].numel():
                Gk[site['idx']] = site['G'].detach().cpu()[site['idx']]
            Z = torch.zeros(T, pm['W_enc'].shape[0], dtype=act.dtype)
            Z[pos.cpu(), feat.cpu()] = Gk                       # CPU: no CUDA index_put
            Gk, Z = Gk.to(dev), Z.to(dev)
            cot = Z @ pm['W_enc']                               # d root / d h_m^in   [T, d]
            target = float((act * Gk).sum())
            enc_bias = float((Gk * (pm['b_enc'][feat] - pm['W_enc'][feat] @ pm['c'])).sum())
            layer = _layer(fb, m)
            ln1 = layer.attention.output.LayerNorm
            gz = _lnT(cot, fb.s1[m], ln1)
            Sh = (mods['O'][m] * gz[None]).sum(-1)              # [H, T]
            if mod_all:
                keep_h = torch.ones(H, T, dtype=torch.bool)
            else:
                keep_h = torch.zeros(H * T, dtype=torch.bool)
                keep_h[_choose(Sh.flatten(), cfg.tau_head, cfg.k_head, floor)] = True
                keep_h = keep_h.view(H, T)
            kh = keep_h.to(dev)
            g_r = gz + _heads_back(fb, m, gz, kh)
            Wo, _, bV = _head_weights(fb, m)
            hv = torch.einsum('hk,dhk->hd', bV, Wo)              # b_V,k W_O,k^T   [H, d]
            khf = kh.to(Sh.dtype)
            intrinsic = (enc_bias + float((cot * ln1.bias).sum()) + float(gz.sum(0) @ layer.attention.output.dense.bias)
                         + float(((gz[None] * hv[:, None, :]).sum(-1) * khf).sum()))
            pruned_heads = float((Sh * (1 - khf)).sum())
            tr['head'][m] = {'keep': keep_h, 'score': Sh.cpu(), 'G': gz}
            acc = dict(transition=m, target=target, pruned_heads=pruned_heads, kept_heads=int(keep_h.sum()),
                       head_abs=float(Sh.abs().sum()), kept_head_abs=float((Sh.abs() * khf).sum()))
            if m == 0:
                tok = (g_r * fb.x0).sum(-1)
                tr['token'] = tok
                acc.update(tokens=float(tok.sum()), intrinsic_bias=intrinsic)
                acc['residual'] = target - (acc['tokens'] + pruned_heads + intrinsic)
                tr['accounting'].append(acc)
                break
            l = m - 1
            lay = _layer(fb, l)
            ln2 = lay.output.LayerNorm
            g_y = _lnT(g_r, fb.s2[l], ln2)
            intrinsic += float(g_r.sum(0) @ ln2.bias)
            Sm = (g_y * mods['MLP'][l]).sum(-1)                 # [T]
            if mod_all:
                keep_m = torch.ones(T, dtype=torch.bool)
            else:
                keep_m = torch.zeros(T, dtype=torch.bool)
                keep_m[_choose(Sm, cfg.tau_mlp, cfg.k_mlp, floor)] = True
            kmf = keep_m.to(dev).to(g_y.dtype)
            g_h = g_y + kmf[:, None] * _mlpT(fb, l, g_y)
            intrinsic += float(((g_y * _mlp_intrinsic(fb, l)).sum(-1) * kmf).sum())
            pruned_mlp = float((Sm * (1 - kmf)).sum())
            tr['mlp'][l] = {'keep': keep_m, 'score': Sm.cpu(), 'G': g_y}
            s = _sae_site(fb, l, g_h, cfg, floor)
            if feat_override is not None and l in feat_override:
                s['idx'] = torch.as_tensor(feat_override[l], dtype=torch.long).cpu()
            tr['feat'][l] = s
            tr['err'][l], tr['cbias'][l] = s['err'], s['cbias']
            kept_src = float(s['score'][s['idx'].to(dev)].sum()) if s['idx'].numel() else 0.
            feats_all = float(s['score'].sum())
            acc.update(pruned_mlp=pruned_mlp, kept_mlp=int(keep_m.sum()), mlp_abs=float(Sm.abs().sum()),
                       kept_mlp_abs=float((Sm.abs() * kmf).sum()), features_kept=kept_src, features_pruned=feats_all - kept_src,
                       errors=float(s['err'].sum()), decoder_bias=float(s['cbias'].sum()), intrinsic_bias=intrinsic)
            acc['residual'] = target - (feats_all + acc['errors'] + acc['decoder_bias'] + pruned_heads + pruned_mlp + intrinsic)
            tr['accounting'].append(acc)
    _sync(dev)
    tr['seconds'] = time.perf_counter() - t0
    tr['transitions'] = L
    return tr


def sets_of(tr):
    """Node sets of a trace: {'feat': {l: idx}, 'head': {m: [H, T] bool}, 'mlp': {l: [T] bool}}."""
    return {'feat': {l: s['idx'] for l, s in tr['feat'].items()},
            'head': {m: h['keep'] for m, h in tr['head'].items()},
            'mlp': {l: v['keep'] for l, v in tr['mlp'].items()}}


def prefix_sets(fb, tr, tau):
    """Nested-by-construction node sets: at every site the smallest |score| prefix (scores of
    the larger trace `tr`) covering `tau` of the site's candidate mass, caps of tr's config."""
    cfg = tr['config']
    seed = fb.L - 1 if fb.concepts is not None else None
    out = {'feat': {}, 'head': {}, 'mlp': {}}
    for l, s in tr['feat'].items():
        if l == seed:
            out['feat'][l] = s['idx']
            continue
        idx = _choose(s['score'], tau, cfg['k_feat_layer'], 0., fb.feats[l][0], cfg['k_feat_pos'])
        out['feat'][l] = idx[_mask(len(s['score']), s['idx'])[idx]] if idx.numel() else idx
    for m, h in tr['head'].items():
        k = torch.zeros(h['score'].numel(), dtype=torch.bool)
        k[_choose(h['score'].flatten(), tau, cfg['k_head'])] = True
        out['head'][m] = k.view(h['score'].shape) & h['keep']
    for l, v in tr['mlp'].items():
        k = torch.zeros(v['score'].numel(), dtype=torch.bool)
        k[_choose(v['score'], tau, cfg['k_mlp'])] = True
        out['mlp'][l] = k & v['keep']
    if not cfg['module_nodes']:
        out['head'] = {m: torch.ones_like(h['keep']) for m, h in tr['head'].items()}
        out['mlp'] = {l: torch.ones_like(v['keep']) for l, v in tr['mlp'].items()}
    return out


def set_sizes(sets):
    return {'feat': {str(l): int(len(i)) for l, i in sets['feat'].items()},
            'head': {str(m): int(k.sum()) for m, k in sets['head'].items()},
            'mlp': {str(l): int(k.sum()) for l, k in sets['mlp'].items()}}


def summary(fb, tr):
    """JSON-ready summary of a trace (no tensors)."""
    R = tr['root_value']
    acc = tr['accounting']
    res = max(abs(a['residual']) for a in acc) if acc else 0.
    return {'config': tr['config'], 'root_kind': tr['root_kind'], 'root_value': R, 'seconds_trace': tr['seconds'],
            'sizes': set_sizes(sets_of(tr)),
            'nodes_total': sum(len(s['idx']) for s in tr['feat'].values()) + sum(int(h['keep'].sum()) for h in tr['head'].values())
            + sum(int(v['keep'].sum()) for v in tr['mlp'].values()),
            'accounting_max_abs_residual': res, 'accounting_max_rel_residual': res / max(abs(R), 1e-12),
            'accounting': acc}


# ====================================================================================
# edges between kept nodes, exact checks, edge recall
# ====================================================================================
def circuit_edges(fb, tr, emit=True, recall_sets=None, batch=64):
    """Edges between the kept nodes of `tr` (module docstring) and their exact checks.

    emit=False   no Python edge list (exhaustive graphs): statistics only.
    recall_sets  list of node sets (sets_of / prefix_sets); for each, the share of this graph's
                 total |flow| on edges whose source AND target are in the set is accumulated
                 (edge-influence recall when `tr` is the exhaustive trace).  Errors and tokens
                 count as always kept (leaves).
    Returns {'edges': [(source, target, local, flow)] or None, 'targets': [rows] or None,
             'stats': {...}}."""
    dev = fb.x0.device
    L, T, H = fb.L, fb.T, fb.H
    mods = A.module_outputs(fb)
    S0 = sets_of(tr)
    stats = dict(targets=0, edges=0, bias_gap_abs=0., bias_gap_rel=0., outflow_gap_abs=0., outflow_gap_rel=0.)
    edges = [] if emit else None
    rows = [] if emit else None
    rec = None
    if recall_sets:
        rec = {'num': [0.] * len(recall_sets), 'den': 0.}
        rmask = [{'feat': {l: _mask(len(fb.feats[l][0]), s['feat'].get(l)) for l in range(L)},
                  'head': {m: s['head'].get(m, torch.zeros(H, T, dtype=torch.bool)) for m in range(L)},
                  'mlp': {l: s['mlp'].get(l, torch.zeros(T, dtype=torch.bool)) for l in range(L - 1)}} for s in recall_sets]
    out_feat = {l: torch.zeros(len(fb.feats[l][0]), dtype=torch.float64) for l in range(L)}
    out_err = {l: torch.zeros(T, dtype=torch.float64) for l in range(L)}
    out_mlp = {l: torch.zeros(T, dtype=torch.float64) for l in range(L)}
    out_head = {m: torch.zeros(H, T, dtype=torch.float64) for m in range(L)}
    out_tok = torch.zeros(T, dtype=torch.float64)
    plist = {l: fb.feats[l][0].tolist() for l in range(L)}
    flist = {l: fb.feats[l][1].tolist() for l in range(L)}
    fid = lambda l, i: f'F{l}_{plist[l][i]}_{flist[l][i]}'

    def gap(value, other):
        d = (value - other).abs()
        stats['bias_gap_abs'] = max(stats['bias_gap_abs'], float(d.max()) if d.numel() else 0.)
    _sync(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        # ---- root edges (seeds or kept last-layer features -> ROOT)
        top = tr['feat'][L - 1]
        for i in S0['feat'][L - 1].tolist():
            v = float(top['score'][i])
            if emit:
                edges.append((fid(L - 1, i), 'ROOT', v, v))
        stats['edges'] += len(S0['feat'][L - 1])
        for m in range(L - 1, -1, -1):
            if m not in tr['head']:
                continue
            lay = _layer(fb, m)
            ln1 = lay.attention.output.LayerNorm
            pm = fb.parts[m]
            pos_m, feat_m, _ = fb.feats[m]
            O = mods['O'][m]
            keep_h = S0['head'][m]
            keep_h_d = keep_h.to(dev)
            gz_sel = tr['head'][m]['G']
            Wo, Wv, bV = _head_weights(fb, m)
            bO = lay.attention.output.dense.bias
            prev = m > 0
            if prev:
                l = m - 1
                lay_l = _layer(fb, l)
                ln2 = lay_l.output.LayerNorm
                pl = fb.parts[l]
                pos_l, feat_l, act_l = fb.feats[l]
                keep_m = S0['mlp'][l]
                keep_m_d = keep_m.to(dev)
                MLP = mods['MLP'][l]
                src = S0['feat'][l]
                src_d = src.to(dev)
                sp, sf, sa = pos_l[src_d], feat_l[src_d], act_l[src_d]
                Ds = pl['D'][:, sf]                                   # [d, S]
                hsum = fb.h[l] - fb.e[l] - pl['c']                     # sum of all active a_f d_f per position
                b2 = ln2.bias
            # ================= feature targets in layer m
            tidx = S0['feat'][m]
            Gfull = tr['feat'][m]['G']
            for b0 in range(0, len(tidx), 4 * batch):
                ti = tidx[b0:b0 + 4 * batch]
                tid = ti.to(dev)
                q, f, Gt = pos_m[tid], feat_m[tid], Gfull[tid]
                B = len(ti)
                c = pm['W_enc'][f]                                     # [B, d]
                gz = _lnT(c, fb.s1[m][q], ln1)
                head_loc = torch.einsum('hbd,bd->bh', O[:, q, :], gz)  # [B, H]
                pre = fb.pre[m][q, f]
                if prev:
                    gy = _lnT(gz, fb.s2[l][q], ln2)
                    mlp_loc = (gy * MLP[q]).sum(-1)
                    err_loc = (gy * fb.e[l][q]).sum(-1)
                    cb_loc = gy @ pl['c']
                    sae_all = (gy * hsum[q]).sum(-1)
                    same = (sp[None, :] == q[:, None]).to(gy.dtype)
                    src_loc = (gy @ Ds) * sa[None] * same                 # [B, S]
                    total = sae_all + err_loc + cb_loc + mlp_loc + head_loc.sum(1)
                    intrinsic = (c * (_linln(b2 + bO, fb.s1[m][q], ln1) + ln1.bias - pm['c'])).sum(-1) + pm['b_enc'][f]
                else:
                    tok_loc = (gz * fb.x0[q]).sum(-1)
                    total = tok_loc + head_loc.sum(1)
                    intrinsic = (c * (_linln(bO, fb.s1[m][q], ln1) + ln1.bias - pm['c'])).sum(-1) + pm['b_enc'][f]
                bias = pre - total
                gap(bias, intrinsic)
                stats['bias_gap_rel'] = max(stats['bias_gap_rel'], float(((bias - intrinsic).abs() / pre.abs().clamp_min(1e-6)).max()))
                stats['targets'] += B
                kh = keep_h_d[:, q].t().to(gz.dtype)                   # [B, H] kept heads at the target's position
                hflow = Gt[:, None] * head_loc * kh
                out_head[m].index_put_((torch.arange(H)[None, :].expand(B, H).reshape(-1),
                                        q.cpu()[:, None].expand(B, H).reshape(-1)), hflow.double().cpu().reshape(-1), accumulate=True)
                if prev:
                    kmq = keep_m_d[q].to(gz.dtype)
                    if len(src):
                        out_feat[l].index_add_(0, src, (Gt[:, None] * src_loc).sum(0).double().cpu())
                    out_err[l].index_add_(0, q.cpu(), (Gt * err_loc).double().cpu())
                    out_mlp[l].index_add_(0, q.cpu(), (Gt * mlp_loc * kmq).double().cpu())
                    n_src = same.sum(1)
                    stats['edges'] += int(n_src.sum()) + B + int(kmq.sum()) + int(kh.sum())
                else:
                    out_tok.index_add_(0, q.cpu(), (Gt * tok_loc).double().cpu())
                    stats['edges'] += B + int(kh.sum())
                if rec is not None:
                    af = (Gt[:, None] * head_loc).abs()                 # gold: every head kept
                    den = af.sum(1)
                    if prev:
                        fs = (Gt[:, None] * src_loc).abs()
                        fe, fm = (Gt * err_loc).abs(), (Gt * mlp_loc).abs()
                        den = den + fs.sum(1) + fe + fm
                    else:
                        fe = (Gt * tok_loc).abs()
                        den = den + fe
                    rec['den'] += float(den.sum())
                    for j, rm in enumerate(rmask):
                        tk = rm['feat'][m][ti].to(dev).to(gz.dtype)
                        hk = rm['head'][m].to(dev)[:, q].t().to(gz.dtype)
                        num = (af * hk).sum(1) + fe
                        if prev:
                            sk = rm['feat'][l][src].to(dev).to(gz.dtype)
                            num = num + (fs * sk[None]).sum(1) + fm * rm['mlp'][l].to(dev)[q].to(gz.dtype)
                        rec['num'][j] += float((num * tk).sum())
                if emit:
                    C = {k: v.detach().cpu() for k, v in dict(Gt=Gt, pre=pre, head_loc=head_loc, kh=kh, bias=bias,
                                                                intrinsic=intrinsic, total=total).items()}
                    if prev:
                        C.update({k: v.detach().cpu() for k, v in dict(mlp_loc=mlp_loc, err_loc=err_loc, cb_loc=cb_loc,
                                                                        sae_all=sae_all, src_loc=src_loc, same=same, kmq=kmq).items()})
                    else:
                        C['tok_loc'] = tok_loc.detach().cpu()
                    qs, fs_ = q.cpu().tolist(), f.cpu().tolist()
                    src_list = src.tolist() if prev else []
                    for b in range(B):
                        t_id = f'F{m}_{qs[b]}_{fs_[b]}'
                        g = float(C['Gt'][b])
                        kept_in = 0.
                        if prev:
                            for j in C['same'][b].nonzero().squeeze(1).tolist():
                                v = float(C['src_loc'][b, j])
                                kept_in += v
                                edges.append((fid(l, src_list[j]), t_id, v, g * v))
                            v = float(C['err_loc'][b])
                            edges.append((f'R{l}_{qs[b]}', t_id, v, g * v))
                            kept_in += v
                            if C['kmq'][b] > 0:
                                v = float(C['mlp_loc'][b])
                                edges.append((f'M{l}_{qs[b]}', t_id, v, g * v))
                                kept_in += v
                        else:
                            v = float(C['tok_loc'][b])
                            edges.append((f'E{qs[b]}', t_id, v, g * v))
                            kept_in += v
                        for k in C['kh'][b].nonzero().squeeze(1).tolist():
                            v = float(C['head_loc'][b, k])
                            edges.append((f'A{m}_{k}_{qs[b]}', t_id, v, g * v))
                            kept_in += v
                        cb = float(C['cb_loc'][b]) if prev else 0.
                        rows.append(dict(id=t_id, kind='feature', layer=m, position=qs[b], value=float(C['pre'][b]), G=g,
                                         score=g * float(C['pre'][b]), kept_in=kept_in,
                                         pruned_in=float(C['total'][b]) - kept_in - cb, decoder_bias_in=cb,
                                         bias=float(C['bias'][b]), intrinsic_bias=float(C['intrinsic'][b])))
            # ================= head targets in layer m
            hk_idx = keep_h.nonzero()
            for b0 in range(0, len(hk_idx), batch):
                ks, qs_ = hk_idx[b0:b0 + batch, 0].to(dev), hk_idx[b0:b0 + batch, 1].to(dev)
                B = len(ks)
                o = O[ks, qs_]                                          # [B, d]
                Pq = fb.P[m][ks, qs_]                                   # [B, T] attention row of the target
                Wo_b = Wo[:, ks, :]                                     # [d, B, dk]
                Wv_b = Wv[ks]                                           # [B, dk, d]
                vb = (torch.einsum('d,bkd->bk', b2, Wv_b) if prev else 0.) + bV[ks]
                hb = torch.einsum('bk,dbk->bd', vb, Wo_b)                # intrinsic part of the head output
                res = {}
                for kind, w in (('flow', gz_sel[qs_]), ('local', o / o.norm(dim=-1, keepdim=True).clamp_min(1e-30))):
                    u = torch.einsum('bd,dbk->bk', w, Wo_b)
                    vec = torch.einsum('bk,bkd->bd', u, Wv_b)            # d<w, O>/d x[p] = P[q, p] vec
                    value = (w * o).sum(-1)
                    intrinsic = (w * hb).sum(-1)
                    if prev:
                        wl = ln2.weight * vec
                        psi = wl - wl.mean(-1, keepdim=True)            # LN2^T up to 1/sigma_p
                        coef = Pq / fb.s2[l][:, 0][None]                # [B, T]
                        r = dict(mlp=coef * (psi @ MLP.T), err=coef * (psi @ fb.e[l].T), cb=coef * (psi @ pl['c'])[:, None],
                                 sae_all=coef * (psi @ hsum.T), src=coef[:, sp] * (psi @ Ds) * sa[None])
                        total = r['sae_all'].sum(1) + r['err'].sum(1) + r['cb'].sum(1) + r['mlp'].sum(1)
                    else:
                        r = dict(tok=Pq * (vec @ fb.x0.T))
                        total = r['tok'].sum(1)
                    r.update(value=value, intrinsic=intrinsic, bias=value - total, total=total)
                    gap(r['bias'], r['intrinsic'])
                    stats['bias_gap_rel'] = max(stats['bias_gap_rel'], float(((r['bias'] - r['intrinsic']).abs() /
                                                                             value.abs().clamp_min(1e-6)).max()))
                    res[kind] = r
                stats['targets'] += B
                F_ = res['flow']
                if prev:
                    kmT = keep_m_d.to(o.dtype)[None]
                    if len(src):
                        out_feat[l].index_add_(0, src, F_['src'].sum(0).double().cpu())
                    out_err[l] += F_['err'].sum(0).double().cpu()
                    out_mlp[l] += (F_['mlp'] * kmT).sum(0).double().cpu()
                    stats['edges'] += B * (len(src) + T) + B * int(keep_m.sum())
                else:
                    out_tok += F_['tok'].sum(0).double().cpu()
                    stats['edges'] += B * T
                if rec is not None:
                    if prev:
                        fs, fe, fm = F_['src'].abs(), F_['err'].abs(), F_['mlp'].abs()
                        rec['den'] += float(fs.sum() + fe.sum() + fm.sum())
                    else:
                        fe = F_['tok'].abs()
                        rec['den'] += float(fe.sum())
                    for j, rm in enumerate(rmask):
                        tk = rm['head'][m].to(dev)[ks, qs_].to(o.dtype)
                        num = fe.sum(1)
                        if prev:
                            sk = rm['feat'][l][src].to(dev).to(o.dtype)
                            num = num + (fs * sk[None]).sum(1) + (fm * rm['mlp'][l].to(dev).to(o.dtype)[None]).sum(1)
                        rec['num'][j] += float((num * tk).sum())
                if emit:
                    Fc = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in res['flow'].items()}
                    Lc = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in res['local'].items()}
                    kl, ql = ks.cpu().tolist(), qs_.cpu().tolist()
                    src_list = src.tolist() if prev else []
                    mk = keep_m.tolist() if prev else []
                    for b in range(B):
                        t_id = f'A{m}_{kl[b]}_{ql[b]}'
                        kept_in = 0.
                        if prev:
                            for j in range(len(src_list)):
                                fv = float(Fc['src'][b, j])
                                if fv != 0. or float(Lc['src'][b, j]) != 0.:
                                    edges.append((fid(l, src_list[j]), t_id, float(Lc['src'][b, j]), fv))
                                kept_in += fv
                            for p in range(T):
                                edges.append((f'R{l}_{p}', t_id, float(Lc['err'][b, p]), float(Fc['err'][b, p])))
                                kept_in += float(Fc['err'][b, p])
                                if mk[p]:
                                    edges.append((f'M{l}_{p}', t_id, float(Lc['mlp'][b, p]), float(Fc['mlp'][b, p])))
                                    kept_in += float(Fc['mlp'][b, p])
                            cb = float(Fc['cb'][b].sum())
                        else:
                            for p in range(T):
                                edges.append((f'E{p}', t_id, float(Lc['tok'][b, p]), float(Fc['tok'][b, p])))
                                kept_in += float(Fc['tok'][b, p])
                            cb = 0.
                        rows.append(dict(id=t_id, kind='head', layer=m, head=kl[b], position=ql[b],
                                         value_norm=float(Lc['value'][b]), score=float(Fc['value'][b]), kept_in_flow=kept_in,
                                         pruned_in_flow=float(Fc['total'][b]) - kept_in - cb, decoder_bias_in_flow=cb,
                                         bias_flow=float(Fc['bias'][b]), intrinsic_bias_flow=float(Fc['intrinsic'][b]),
                                         bias_local=float(Lc['bias'][b]), intrinsic_bias_local=float(Lc['intrinsic'][b])))
            # ================= MLP targets in layer m-1
            if prev:
                mk_idx = keep_m.nonzero().squeeze(1)
                mintr = _mlp_intrinsic(fb, l)
                gy_sel = tr['mlp'][l]['G']
                for b0 in range(0, len(mk_idx), 4 * batch):
                    ps = mk_idx[b0:b0 + 4 * batch].to(dev)
                    B = len(ps)
                    val = MLP[ps]
                    same = (sp[None, :] == ps[:, None]).to(val.dtype)
                    res = {}
                    for kind, w in (('flow', gy_sel[ps]), ('local', val / val.norm(dim=-1, keepdim=True).clamp_min(1e-30))):
                        gh = _mlpT(fb, l, w, rows=ps)
                        r = dict(value=(w * val).sum(-1), intrinsic=(w * mintr[ps]).sum(-1), err=(gh * fb.e[l][ps]).sum(-1),
                                 cb=gh @ pl['c'], sae_all=(gh * hsum[ps]).sum(-1), src=(gh @ Ds) * sa[None] * same)
                        r['total'] = r['sae_all'] + r['err'] + r['cb']
                        r['bias'] = r['value'] - r['total']
                        gap(r['bias'], r['intrinsic'])
                        stats['bias_gap_rel'] = max(stats['bias_gap_rel'], float(((r['bias'] - r['intrinsic']).abs() /
                                                                                 r['value'].abs().clamp_min(1e-6)).max()))
                        res[kind] = r
                    stats['targets'] += B
                    F_ = res['flow']
                    if len(src):
                        out_feat[l].index_add_(0, src, F_['src'].sum(0).double().cpu())
                    out_err[l].index_add_(0, ps.cpu(), F_['err'].double().cpu())
                    stats['edges'] += int(same.sum()) + B
                    if rec is not None:
                        fs, fe = F_['src'].abs(), F_['err'].abs()
                        rec['den'] += float(fs.sum() + fe.sum())
                        for j, rm in enumerate(rmask):
                            tk = rm['mlp'][l].to(dev)[ps].to(val.dtype)
                            sk = rm['feat'][l][src].to(dev).to(val.dtype)
                            rec['num'][j] += float((((fs * sk[None]).sum(1) + fe) * tk).sum())
                    if emit:
                        Fc = {k: v.detach().cpu() for k, v in res['flow'].items()}
                        Lc = {k: v.detach().cpu() for k, v in res['local'].items()}
                        pl_ = ps.cpu().tolist()
                        src_list = src.tolist()
                        same_c = same.cpu()
                        for b in range(B):
                            t_id = f'M{l}_{pl_[b]}'
                            kept_in = 0.
                            for j in same_c[b].nonzero().squeeze(1).tolist():
                                edges.append((fid(l, src_list[j]), t_id, float(Lc['src'][b, j]), float(Fc['src'][b, j])))
                                kept_in += float(Fc['src'][b, j])
                            edges.append((f'R{l}_{pl_[b]}', t_id, float(Lc['err'][b]), float(Fc['err'][b])))
                            kept_in += float(Fc['err'][b])
                            rows.append(dict(id=t_id, kind='mlp', layer=l, position=pl_[b], value_norm=float(Lc['value'][b]),
                                             score=float(Fc['value'][b]), kept_in_flow=kept_in,
                                             pruned_in_flow=float(Fc['total'][b]) - kept_in - float(Fc['cb'][b]),
                                             decoder_bias_in_flow=float(Fc['cb'][b]), bias_flow=float(Fc['bias'][b]),
                                             intrinsic_bias_flow=float(Fc['intrinsic'][b]), bias_local=float(Lc['bias'][b]),
                                             intrinsic_bias_local=float(Lc['intrinsic'][b])))
    _sync(dev)
    stats['seconds'] = time.perf_counter() - t0
    # ---- outflow conservation: every kept source sends exactly its score to the kept downstream nodes
    gaps = []
    for l in range(L - 1):                                      # last layer: its outflow is the root edge
        idx = S0['feat'].get(l)
        if idx is None or not len(idx):
            continue
        sc = tr['feat'][l]['score'].detach().double().cpu()[idx]
        d = (out_feat[l][idx] - sc).abs().max()
        stats['outflow_gap_abs'] = max(stats['outflow_gap_abs'], float(d))
        gaps.append(d / max(float(sc.abs().max()), 1e-12))
    for m, hd in tr['head'].items():
        k = S0['head'][m]
        if k.any():
            sc = hd['score'].double()[k]
            d = (out_head[m][k] - sc).abs().max()
            stats['outflow_gap_abs'] = max(stats['outflow_gap_abs'], float(d))
            gaps.append(d / max(float(sc.abs().max()), 1e-12))
    for l, md in tr['mlp'].items():
        k = S0['mlp'][l]
        if k.any():
            sc = md['score'].double()[k]
            d = (out_mlp[l][k] - sc).abs().max()
            stats['outflow_gap_abs'] = max(stats['outflow_gap_abs'], float(d))
            gaps.append(d / max(float(sc.abs().max()), 1e-12))
    for l, e in tr['err'].items():
        if l == L - 1:
            continue
        sc = e.detach().double().cpu()
        d = (out_err[l] - sc).abs().max()
        stats['outflow_gap_abs'] = max(stats['outflow_gap_abs'], float(d))
        gaps.append(d / max(float(sc.abs().max()), 1e-12))
    if tr['token'] is not None:
        sc = tr['token'].detach().double().cpu()
        d = (out_tok - sc).abs().max()
        stats['outflow_gap_abs'] = max(stats['outflow_gap_abs'], float(d))
        gaps.append(d / max(float(sc.abs().max()), 1e-12))
    stats['outflow_gap_rel'] = max([float(g) for g in gaps] + [0.])
    if rec is not None:
        stats['edge_flow_recall'] = [n / rec['den'] if rec['den'] > 0 else None for n in rec['num']]
    return {'edges': edges, 'targets': rows, 'stats': stats}


# ====================================================================================
# comparisons: recall against the exhaustive trace, overlap with v0
# ====================================================================================
def node_recall(fb, tr, gold, sets=None):
    """Per layer and family: weighted recall (share of the exhaustive |score| mass covered) and
    recall at size (overlap with the exhaustive top-n, n = number kept)."""
    S = sets or sets_of(tr)
    seed = fb.L - 1 if fb.concepts is not None else None
    out = {'feature': {}, 'head': {}, 'mlp': {}}
    fam = {k: [0., 0.] for k in out}

    def one(g, kept, key, layer):
        g = g.double().abs().flatten()
        kept = kept.flatten()
        n, tot = int(kept.sum()), float(g.sum())
        top = set(g.argsort(descending=True, stable=True)[:n].tolist()) if n else set()
        mine = set(kept.nonzero().squeeze(1).tolist())
        out[key][str(layer)] = dict(kept=n, candidates=int(g.numel()), weighted=float(g[kept].sum()) / tot if tot > 0 else None,
                                    at_size=len(top & mine) / n if n else None)
        fam[key][0] += tot
        fam[key][1] += float(g[kept].sum())
    for l, idx in S['feat'].items():
        if l == seed:
            continue
        one(gold['feat'][l]['score'].detach().cpu(), _mask(len(gold['feat'][l]['score']), idx), 'feature', l)
    for m, k in S['head'].items():
        one(gold['head'][m]['score'], k, 'head', m)
    for l, k in S['mlp'].items():
        one(gold['mlp'][l]['score'], k, 'mlp', l)
    out['family_weighted'] = {k: (v[1] / v[0] if v[0] > 0 else None) for k, v in fam.items()}
    return out


def v0_overlap(fb, sets, keep_v0, infl_v0):
    """Feature-node overlap with a v0 pruned graph (same indexing as fb.feats)."""
    seed = fb.L - 1 if fb.concepts is not None else None
    out = {}
    for l in range(fb.L):
        if l == seed:
            continue
        a = _mask(len(fb.feats[l][0]), sets['feat'].get(l))
        k = keep_v0[l].cpu()
        inf = infl_v0['feature'][l].cpu().double()
        u = int((a | k).sum())
        out[str(l)] = dict(adaptive=int(a.sum()), v0=int(k.sum()), jaccard=int((a & k).sum()) / u if u else None,
                           v0_influence_covered=float(inf[a].sum() / inf.sum()) if float(inf.sum()) > 0 else None)
    return out


# ====================================================================================
# equal-budget baseline node sets
# ====================================================================================
def baseline_sets(fb, gold, sets, rng, infl_v0=None):
    """Node sets with the same number of nodes per layer and family as `sets`.
    oneshot        top |score| of the exhaustive (unrestricted) attribution
    top_activation features by activation, modules by the norm of their clean value
    random         uniform among the candidates (seeded rng)
    v0             features by v0 influence (modules: same as `sets`; feature-only comparisons)
    The concept seeds (last layer, concept root) are kept identical in every set."""
    mods = A.module_outputs(fb)
    seed = fb.L - 1 if fb.concepts is not None else None
    names = ['oneshot', 'top_activation', 'random'] + (['v0'] if infl_v0 is not None else [])
    out = {k: {'feat': {}, 'head': {}, 'mlp': {}} for k in names}
    for l, idx in sets['feat'].items():
        n = len(idx)
        if l == seed:
            for k in names:
                out[k]['feat'][l] = idx
            continue
        nl = len(fb.feats[l][0])
        out['oneshot']['feat'][l] = gold['feat'][l]['score'].detach().abs().cpu().argsort(descending=True, stable=True)[:n]
        out['top_activation']['feat'][l] = fb.feats[l][2].cpu().argsort(descending=True, stable=True)[:n]
        out['random']['feat'][l] = torch.tensor(sorted(rng.sample(range(nl), min(n, nl))), dtype=torch.long)
        if infl_v0 is not None:
            out['v0']['feat'][l] = infl_v0['feature'][l].cpu().argsort(descending=True, stable=True)[:n]

    def top_mask(score, n):
        k = torch.zeros(score.numel(), dtype=torch.bool)
        k[score.flatten().argsort(descending=True, stable=True)[:n]] = True
        return k.view(score.shape)

    def rand_mask(shape, n):
        k = torch.zeros(int(torch.tensor(shape).prod()), dtype=torch.bool)
        k[torch.tensor(rng.sample(range(k.numel()), min(n, k.numel())), dtype=torch.long)] = True
        return k.view(shape)
    for m, keep in sets['head'].items():
        n = int(keep.sum())
        out['oneshot']['head'][m] = top_mask(gold['head'][m]['score'].abs(), n)
        out['top_activation']['head'][m] = top_mask(mods['O'][m].norm(dim=-1).cpu(), n)
        out['random']['head'][m] = rand_mask(tuple(keep.shape), n)
        if infl_v0 is not None:
            out['v0']['head'][m] = keep
    for l, keep in sets['mlp'].items():
        n = int(keep.sum())
        out['oneshot']['mlp'][l] = top_mask(gold['mlp'][l]['score'].abs(), n)
        out['top_activation']['mlp'][l] = top_mask(mods['MLP'][l].norm(dim=-1).cpu(), n)
        out['random']['mlp'][l] = rand_mask(tuple(keep.shape), n)
        if infl_v0 is not None:
            out['v0']['mlp'][l] = keep
    return out


# ====================================================================================
# module mean references and SFC faithfulness / completeness with module nodes
# ====================================================================================
def module_reference(model, tokenizer, rows, cfg, roles_for, batch_size=4):
    """Position/role means (bert_figure3_validation.roles_for, the rule of make_reference) of every
    head's context slice (attention.self output) and every MLP output (output.dense), over the
    same reference rows as the Part-1 SAE references.  Accumulated on CPU in float64."""
    from .model_loader import encode
    M, dev = cfg['max_length'], cfg['device']
    L = model.config.num_hidden_layers
    sums, counts, store, handles = {}, torch.zeros(M + 1, dtype=torch.float64), {}, []
    for l in range(L):
        layer = model.bert.encoder.layer[l]
        handles.append(layer.attention.self.register_forward_hook(lambda mod, i, o, l=l: store.__setitem__(('ctx', l), o[0].detach())))
        handles.append(layer.output.dense.register_forward_hook(lambda mod, i, o, l=l: store.__setitem__(('mlp', l), o.detach())))
    try:
        with torch.no_grad():
            for off in range(0, len(rows), batch_size):
                batch = encode(tokenizer, [r['text'] for r in rows[off:off + batch_size]], cfg, dev)
                model(**batch)
                roles, active, content = (t.cpu() for t in roles_for(batch, tokenizer, M))
                counts += torch.bincount(roles[active], minlength=M + 1).double()
                counts[-1] += float(content.sum())
                for l in range(L):
                    for kind in ('ctx', 'mlp'):
                        x = store[(kind, l)].double().cpu()
                        s = sums.setdefault((kind, l), torch.zeros(M + 1, x.shape[-1], dtype=torch.float64))
                        s.index_add_(0, roles[active], x[active])
                        s[-1] += x[content].sum(0)
    finally:
        for h in handles:
            h.remove()
    if min(float(counts[0]), float(counts[-2]), float(counts[-1])) == 0:
        raise ValueError('missing CLS, SEP or content reference positions')
    out = {}
    for (kind, l), total in sums.items():
        mean = total / counts.clamp_min(1)[:, None]
        mean = torch.where((counts == 0)[:, None], mean[-1:].expand_as(mean), mean)
        if not torch.isfinite(mean).all():
            raise ValueError('nonfinite module reference')
        out.setdefault(l, {})[kind] = mean.float()
    return {'layers': out, 'counts': counts.float(), 'rows': len(rows)}


def module_refs_for(fb, mref, tokenizer, max_length):
    """Per-sample module references, roles exactly as attribution_graph.references_for."""
    ids = fb.batch['input_ids'][0]
    roles = torch.arange(fb.T)
    roles[ids.cpu() == tokenizer.cls_token_id] = 0
    roles[ids.cpu() == tokenizer.sep_token_id] = max_length - 1
    dev = fb.x0.device
    return {'ctx': {l: mref['layers'][l]['ctx'][roles].to(dev) for l in range(fb.L)},
            'mlp': {l: mref['layers'][l]['mlp'][roles].to(dev) for l in range(fb.L)}}


def span_module_layers(fb, s):
    """Module nodes inside the span of SAE layers s..end (end = A.span_layers(fb, s)[-1]: L-2 for
    the concept root, L-1 for the margin root): heads of layers s+1..end and MLPs of layers
    s..end-1, i.e. only the modules between two SAE layers of the span.  Modules after `end`
    (for the concept root: the heads feeding the Layer-11 read-out) are never masked, so the
    concepts are always recomputed by the real model."""
    end = A.span_layers(fb, s)[-1]
    return list(range(s + 1, end + 1)), list(range(s, end))


def pairs(fb, l, idx):
    if idx is None:
        return []
    pos, feat = fb.feats[l][0], fb.feats[l][1]
    return [(int(pos[i]), int(feat[i])) for i in torch.as_tensor(idx, dtype=torch.long).tolist()]


def fc_conditions(fb, s, sets, refs, mrefs, mode='features', error_mode='default', empty=None):
    """SFC conditions m(M), m(empty), m(C), m(M \\ C) on the span starting at SAE layer s.
    The span is A.span_layers(fb, s): SAE layers s..L-2 for the concept root (the read-out layer
    L-1 is never masked, otherwise the empty / complement conditions would read mean concepts and
    F/C become trivial), s..L-1 for the margin root.  Both read-outs (concept, margin) of one call
    share the same conditions.
    mode 'features': SAE coordinates of the span layers masked (modules untouched; = v0 protocol);
         'modules' : module nodes of the span masked (SAE untouched; span_module_layers);
         'joint'   : both.  Not-kept nodes take their position/role mean; errors as in v0.
    `empty` (optional) reuses a previously computed m(empty) of the same (s, mode, error_mode)."""
    dev = fb.x0.device
    T, H = fb.T, fb.H
    layers = A.span_layers(fb, s)
    hl, ml = span_module_layers(fb, s)
    use_f, use_m = mode in ('features', 'joint'), mode in ('modules', 'joint')
    if mode not in ('features', 'modules', 'joint'):
        raise ValueError(mode)
    C = A.feature_mask(fb, layers, {l: pairs(fb, l, sets['feat'].get(l)) for l in layers})
    nof = {l: torch.zeros_like(v) for l, v in C.items()}
    alle = {l: torch.ones(T, dtype=torch.bool, device=dev) for l in layers}
    noe = {l: torch.zeros_like(v) for l, v in alle.items()}
    errC = alle if error_mode == 'keep' else noe
    errComp = noe if error_mode == 'keep' else alle

    def mspec(which):
        if not use_m:
            return None
        out = {'head': {}, 'mlp': {}}
        for m in hl:
            k = sets['head'].get(m, torch.zeros(H, T, dtype=torch.bool)).to(dev)
            out['head'][m] = ({'none': torch.zeros_like(k), 'circuit': k, 'complement': ~k}[which], mrefs['ctx'][m])
        for l in ml:
            k = sets['mlp'].get(l, torch.zeros(T, dtype=torch.bool)).to(dev)
            out['mlp'][l] = ({'none': torch.zeros_like(k), 'circuit': k, 'complement': ~k}[which], mrefs['mlp'][l])
        return out
    lay = layers if use_f else []
    full = {'margin': fb.margin, 'concept': None if fb.concepts is None else float(fb.root)}
    if empty is None:
        empty = A.masked_root(fb, lay, nof, noe, refs, True, mspec('none'))
    circuit = A.masked_root(fb, lay, C, errC, refs, True, mspec('circuit'))
    complement = A.masked_root(fb, lay, {l: ~C[l] for l in layers}, errComp, refs, True, mspec('complement'))
    return {'full': full, 'empty': empty, 'circuit': circuit, 'complement': complement}


# ====================================================================================
# interventions: frozen-graph predictions vs partially live chains vs the real model
# ====================================================================================
VARIANTS = {'frozen': {}, 'spliced': {'splice': True}, 'live_attn': {'live': ('attn',)}, 'live_ln': {'live': ('ln',)},
            'live_gates': {'live': ('gates',)}, 'live_all': {'live': A.LIVE_FACTORS}}


def node_id(n):
    if n['kind'] == 'feature':
        return f"F{n['layer']}_{n['position']}_{n['feature_id']}"
    if n['kind'] == 'mlp':
        return f"M{n['layer']}_{n['position']}"
    return f"A{n['layer']}_{n['head']}_{n['position']}"


def edits_of(nodes):
    e = {}
    for n in nodes:
        if n['kind'] == 'feature':
            e.setdefault(('feature', n['layer']), []).append((n['position'], n['feature_id']))
        elif n['kind'] == 'mlp':
            e.setdefault(('mlp', n['layer']), []).append(n['position'])
        else:
            e.setdefault(('head', n['layer']), []).append((n['head'], n['position']))
    return e


def kept_nodes(fb, tr, gold, sets=None):
    """Every kept non-seed node with its circuit and exhaustive scores."""
    S = sets or sets_of(tr)
    seed = fb.L - 1 if fb.concepts is not None else None
    out = []
    for l, idx in S['feat'].items():
        if l == seed:
            continue
        for i in torch.as_tensor(idx, dtype=torch.long).tolist():
            out.append(dict(kind='feature', layer=l, position=int(fb.feats[l][0][i]), feature_id=int(fb.feats[l][1][i]),
                            activation=float(fb.feats[l][2][i]), circuit_score=float(tr['feat'][l]['score'][i]),
                            gold_score=float(gold['feat'][l]['score'][i])))
    for m, k in S['head'].items():
        for h, q in k.nonzero().tolist():
            out.append(dict(kind='head', layer=m, head=h, position=q, circuit_score=float(tr['head'][m]['score'][h, q]),
                            gold_score=float(gold['head'][m]['score'][h, q])))
    for l, k in S['mlp'].items():
        for p in k.nonzero().squeeze(1).tolist():
            out.append(dict(kind='mlp', layer=l, position=p, circuit_score=float(tr['mlp'][l]['score'][p]),
                            gold_score=float(gold['mlp'][l]['score'][p])))
    for n in out:
        n['id'] = node_id(n)
    return out


def gap_picks(fb, tr, gold, rng, n_feat=10, n_mod=10, n_rand=10):
    return picks_from_nodes(kept_nodes(fb, tr, gold), rng, n_feat, n_mod, n_rand)


def picks_from_nodes(nodes, rng, n_feat=10, n_mod=10, n_rand=10):
    """gap_picks on a ready kept-node list (kept_nodes order; e.g. a saved export): same choice and
    same rng consumption, so the v1 picks and the following groups can be replayed exactly."""
    feats = sorted([n for n in nodes if n['kind'] == 'feature'], key=lambda n: -abs(n['circuit_score']))[:n_feat]
    mods = sorted([n for n in nodes if n['kind'] != 'feature'], key=lambda n: -abs(n['circuit_score']))[:n_mod]
    chosen = {n['id'] for n in feats + mods}
    rest = [n for n in nodes if n['id'] not in chosen]
    rnd = rng.sample(rest, min(n_rand, len(rest)))
    return ([dict(n, pick='top_feature') for n in feats] + [dict(n, pick='top_module') for n in mods]
            + [dict(n, pick='random_kept') for n in rnd])


def gap_groups(fb, tr, gold, rng, layers):
    """Per layer: all kept heads (resp. MLPs) as one group, and a random group of the same size."""
    out = []
    for g in group_members(fb, sets_of(tr), rng, layers):
        fam = g['kind']
        gold_sum = float(gold[fam][g['layer']]['score'][g['mask']].sum())
        circ = None if g['random'] else float(tr[fam][g['layer']]['score'][g['mask']].sum())
        out.append(dict(group=g['group'], layer=g['layer'], kind=fam, nodes=g['nodes'], gold_sum=gold_sum, circuit_sum=circ))
    return out


def group_members(fb, S, rng, layers):
    """Members of the gap groups from node sets S (no scores): same order and rng use as gap_groups."""
    out = []
    for m in layers:
        if m in S['head'] and S['head'][m].any():
            k = S['head'][m]
            mem = [dict(kind='head', layer=m, head=h, position=q) for h, q in k.nonzero().tolist()]
            out.append(dict(group=f'kept_heads_L{m}', layer=m, kind='head', nodes=mem, mask=k, random=False))
            allp = [(h, q) for h in range(fb.H) for q in range(fb.T)]
            pick = rng.sample(allp, len(mem))
            rk = torch.zeros(fb.H, fb.T, dtype=torch.bool)
            for h, q in pick:
                rk[h, q] = True
            out.append(dict(group=f'random_heads_L{m}', layer=m, kind='head',
                            nodes=[dict(kind='head', layer=m, head=h, position=q) for h, q in pick], mask=rk, random=True))
        l = m - 1
        if l in S['mlp'] and S['mlp'][l].any():
            k = S['mlp'][l]
            mem = [dict(kind='mlp', layer=l, position=p) for p in k.nonzero().squeeze(1).tolist()]
            out.append(dict(group=f'kept_mlps_L{l}', layer=l, kind='mlp', nodes=mem, mask=k, random=False))
            pick = sorted(rng.sample(range(fb.T), len(mem)))
            out.append(dict(group=f'random_mlps_L{l}', layer=l, kind='mlp', nodes=[dict(kind='mlp', layer=l, position=p) for p in pick],
                            mask=_mask(fb.T, pick), random=True))
    return out


def sets_from_nodes(fb, nodes):
    """Node sets (sets_of format, every site present) from saved node dicts (build export: kept
    features incl. seeds, heads, MLPs; tokens ignored).  Raises if a feature is not active here."""
    L, T, H = fb.L, fb.T, fb.H
    look = {l: {(p, f): i for i, (p, f) in enumerate(zip(fb.feats[l][0].tolist(), fb.feats[l][1].tolist()))} for l in range(L)}
    feat = {l: [] for l in range(L)}
    head = {m: torch.zeros(H, T, dtype=torch.bool) for m in range(L)}
    mlp = {l: torch.zeros(T, dtype=torch.bool) for l in range(L - 1)}
    for n in nodes:
        k = n['kind']
        if k == 'feature':
            key = (int(n['position']), int(n['feature_id']))
            if key not in look[n['layer']]:
                raise ValueError(f"saved feature {n['id']} is not active in this forward")
            feat[n['layer']].append(look[n['layer']][key])
        elif k == 'head':
            head[n['layer']][int(n['head']), int(n['position'])] = True
        elif k == 'mlp':
            mlp[n['layer']][int(n['position'])] = True
    return {'feat': {l: torch.tensor(sorted(v), dtype=torch.long) for l, v in feat.items()}, 'head': head, 'mlp': mlp}


def nodes_of_sets(fb, S):
    """JSON-ready node list of a node set (inverse of sets_from_nodes), with node ids."""
    out = []
    for l, idx in S['feat'].items():
        for i in torch.as_tensor(idx, dtype=torch.long).tolist():
            out.append(dict(kind='feature', layer=int(l), position=int(fb.feats[l][0][i]), feature_id=int(fb.feats[l][1][i])))
    for m, k in S['head'].items():
        out += [dict(kind='head', layer=int(m), head=h, position=q) for h, q in k.nonzero().tolist()]
    for l, k in S['mlp'].items():
        out += [dict(kind='mlp', layer=int(l), position=p) for p in k.nonzero().squeeze(1).tolist()]
    for n in out:
        n['id'] = node_id(n)
    return out


def id_jaccard(fb, S1, S2):
    a, b = {n['id'] for n in nodes_of_sets(fb, S1)}, {n['id'] for n in nodes_of_sets(fb, S2)}
    return len(a & b) / len(a | b) if a | b else 1.


def gap_baseline(fb):
    """Every variant without edits (= clean up to rounding), and the real model."""
    base = {k: A.chain_partial(fb, **kw) for k, kw in VARIANTS.items()}
    base['real'] = A.real_edits(fb, {})
    return base


def gap_measure(fb, edits, base, GP):
    """Changes of every read-out under one edit set: frozen chain, spliced model, single live
    factors, all live, real model, first-order QK correction and plug-in of the real patterns."""
    keys = ['margin'] + (['concept'] if fb.concepts is not None else [])
    out = {}
    for k, kw in VARIANTS.items():
        v = A.chain_partial(fb, edits=edits, **kw)
        out[k] = {r: v[r] - base[k][r] for r in keys}
    real = A.real_edits(fb, edits, attentions=True)
    out['real'] = {r: real[r] - base['real'][r] for r in keys}
    dP = [real['P'][m] - fb.P[m] for m in range(fb.L)]
    out['qk_first_order'] = {r: out['frozen'][r] + sum(float((GP[r][m] * dP[m]).sum()) for m in range(fb.L)) for r in keys}
    plug = A.chain_partial(fb, edits=edits, P_override={m: real['P'][m] for m in range(fb.L)})
    out['plug_real_patterns'] = {r: plug[r] - base['frozen'][r] for r in keys}
    out['pattern_change_l1'] = float(sum(float(d.abs().sum()) for d in dP))
    out['interaction'] = {r: (out['live_all'][r] - out['frozen'][r])
                          - sum(out[k][r] - out['frozen'][r] for k in ('live_attn', 'live_ln', 'live_gates')) for r in keys}
    return out


# ====================================================================================
# diagnostics (v1_diag): LayerNorm corrections of the frozen-chain predictions
# ====================================================================================
def ln_variants(fb, ln_layers=(7, 8, 9, 10, 11)):
    """Chain variants that need no real forward: the deployable first-order LN correction, LN live
    together with attention / gates, and LN live at one site family or one layer only."""
    L = fb.L
    v = {'ln_first_order': {'ln_first_order': True},
         'live_ln_attn': {'live': ('ln', 'attn')},
         'live_ln_gates': {'live': ('ln', 'gates')},
         'live_ln1': {'live_ln': [('ln1', l) for l in range(L)]},
         'live_ln2': {'live_ln': [('ln2', l) for l in range(L)]}}
    for l in ln_layers:
        if 0 <= l < L:
            v[f'live_ln_L{l}'] = {'live_ln': [('ln1', l), ('ln2', l)]}
    return v


def _real_plugins(real):
    sig = {site: ms[1] for site, ms in real['ln'].items()}
    P = dict(enumerate(real['P']))
    return {'ln_real_sigma': dict(ln_sigma=sig),                                   # diagnostic: real sigma only
            'ln_real_sigma_patterns': dict(ln_sigma=sig, P_override=P),            # + real attention patterns
            'ln_real_sigma_patterns_gates': dict(live=('gates',), ln_sigma=sig, P_override=P)}   # + live gates = real (check)


def gap_baseline_diag(fb, ln_layers=(7, 8, 9, 10, 11)):
    """No-edit values of the diagnostic variants (the clean point up to rounding)."""
    base = {k: A.chain_partial(fb, **kw) for k, kw in ln_variants(fb, ln_layers).items()}
    r0 = A.real_edits(fb, {}, attentions=True, ln_stats=True)
    for k, kw in _real_plugins(r0).items():
        base[k] = A.chain_partial(fb, **kw)
    base['real'] = {k: r0[k] for k in ('margin', 'concept')}
    return base


def gap_measure_diag(fb, edits, base, base_diag, GP, ln_layers=(7, 8, 9, 10, 11)):
    """gap_measure plus the LayerNorm diagnostics for the same edit set:
    ln_first_order                 frozen chain with the clean-point LN Jacobian on the increment
                                   (deployable: no real forward)
    ln_real_sigma                  frozen chain with the real sigma of THIS intervention (diagnostic;
                                   patterns and gates clean), + _patterns (real patterns too),
                                   + _patterns_gates (and live gates: must equal the real change)
    ln_first_order+qk_first_order  ln_first_order + the first-order QK term of gap_measure
    live_ln_attn / live_ln_gates   two live factors; live_ln1 / live_ln2 / live_ln_L{l}: LN live
                                   at one site family / one layer only
    interaction_ln_attn / _gates   (both live - frozen) - single-factor changes (sensitivity
                                   analysis, not an additive decomposition)."""
    keys = ['margin'] + (['concept'] if fb.concepts is not None else [])
    out = gap_measure(fb, edits, base, GP)
    for k, kw in ln_variants(fb, ln_layers).items():
        v = A.chain_partial(fb, edits=edits, **kw)
        out[k] = {r: v[r] - base_diag[k][r] for r in keys}
    real = A.real_edits(fb, edits, attentions=True, ln_stats=True)
    for k, kw in _real_plugins(real).items():
        v = A.chain_partial(fb, edits=edits, **kw)
        out[k] = {r: v[r] - base_diag[k][r] for r in keys}
    out['real_rerun_gap'] = max(abs((real[r] - base_diag['real'][r]) - out['real'][r]) for r in keys)
    out['ln_first_order+qk_first_order'] = {r: out['ln_first_order'][r] + out['qk_first_order'][r] - out['frozen'][r] for r in keys}
    for pair, single in (('live_ln_attn', 'live_attn'), ('live_ln_gates', 'live_gates')):
        out['interaction_' + pair[5:]] = {r: (out[pair][r] - out['frozen'][r]) - (out['live_ln'][r] - out['frozen'][r])
                                          - (out[single][r] - out['frozen'][r]) for r in keys}
    return out


# ====================================================================================
# diagnostics (v1_diag): joint (features + modules) ablation
# ====================================================================================
def circuit_spec(fb, s, sets, mrefs, mode='features', error_mode='default', which='circuit'):
    """Arguments of A.masked_root for one condition of fc_conditions (which: 'circuit',
    'complement', 'empty'): (layers, keep_feat, keep_err, modules).  Tested against fc_conditions."""
    dev = fb.x0.device
    T, H = fb.T, fb.H
    layers = A.span_layers(fb, s)
    hl, ml = span_module_layers(fb, s)
    use_f, use_m = mode in ('features', 'joint'), mode in ('modules', 'joint')
    C = A.feature_mask(fb, layers, {l: pairs(fb, l, sets['feat'].get(l)) for l in layers})
    alle = {l: torch.ones(T, dtype=torch.bool, device=dev) for l in layers}
    noe = {l: torch.zeros_like(v) for l, v in alle.items()}
    if which == 'circuit':
        kf, ke = C, (alle if error_mode == 'keep' else noe)
    elif which == 'complement':
        kf, ke = {l: ~C[l] for l in layers}, (noe if error_mode == 'keep' else alle)
    else:
        kf, ke = {l: torch.zeros_like(v) for l, v in C.items()}, noe
    mods = None
    if use_m:
        sel = {'circuit': lambda k: k, 'complement': lambda k: ~k, 'empty': torch.zeros_like}[which]
        mods = {'head': {m: (sel(sets['head'].get(m, torch.zeros(H, T, dtype=torch.bool)).to(dev)), mrefs['ctx'][m]) for m in hl},
                'mlp': {l: (sel(sets['mlp'].get(l, torch.zeros(T, dtype=torch.bool)).to(dev)), mrefs['mlp'][l]) for l in ml}}
    return (layers if use_f else []), kf, ke, mods


def condition_states(fb, layers, keep_feat, keep_err, refs, modules=None):
    """A.masked_root (both read-outs) plus what every site computes BEFORE its own masking: the SAE
    codes of the SAE input z[l] [T, F] (what kept features read), head contexts ctx[l] [T, H*dk]
    and MLP outputs mlp[l] [T, d].  The recording hooks are registered first, so they see the
    values before masked_root replaces them (forward order: heads of layer m and the MLP of layer
    m-1 act before the SAE of layer m reads h_m)."""
    from .sae_hooks import attention_module
    rec = {'z': {}, 'ctx': {}, 'mlp': {}}
    hs = []
    for l in range(fb.L):
        layer = _layer(fb, l)
        hs.append(attention_module(fb.model, l).register_forward_hook(
            lambda mod, i, o, l=l: rec['z'].__setitem__(l, fb.saes[l].encode(o)[0].detach())))
        hs.append(layer.attention.self.register_forward_hook(lambda mod, i, o, l=l: rec['ctx'].__setitem__(l, o[0][0].detach().clone())))
        hs.append(layer.output.dense.register_forward_hook(lambda mod, i, o, l=l: rec['mlp'].__setitem__(l, o[0].detach().clone())))
    try:
        v = A.masked_root(fb, layers, keep_feat, keep_err, refs, True, modules)
    finally:
        for h in hs:
            h.remove()
    return v, rec


def _rel(a, b):
    nb = float(b.norm())
    return None if nb == 0 else float((a - b).norm()) / nb


def kept_drift(fb, sets, states, clean):
    """Relative L2 change (vs clean) of the kept nodes' values per layer: kept feature activations
    (codes of the SAE input), kept head context slices, kept MLP output rows."""
    dk = fb.model.bert.encoder.layer[0].attention.self.attention_head_size
    out = []
    for l in range(fb.L):
        idx = sets['feat'].get(l)
        if idx is not None and len(idx):
            i = torch.as_tensor(idx, dtype=torch.long).to(fb.x0.device)
            p, f = fb.feats[l][0][i], fb.feats[l][1][i]
            out.append(dict(layer=l, kind='feature', n=len(i), rel_l2=_rel(states['z'][l][p, f], clean['z'][l][p, f])))
        k = sets['head'].get(l)
        if k is not None and k.any():
            hq = k.nonzero().tolist()
            a = torch.stack([states['ctx'][l][q, h * dk:(h + 1) * dk] for h, q in hq])
            b = torch.stack([clean['ctx'][l][q, h * dk:(h + 1) * dk] for h, q in hq])
            out.append(dict(layer=l, kind='head', n=len(hq), rel_l2=_rel(a, b)))
        k = sets['mlp'].get(l)
        if k is not None and k.any():
            rows = k.nonzero().squeeze(1).to(fb.x0.device)
            out.append(dict(layer=l, kind='mlp', n=len(rows), rel_l2=_rel(states['mlp'][l][rows], clean['mlp'][l][rows])))
    return out


def closure_sets(fb, s, sets, tau=.9):
    """Add to the kept modules every span module that feeds a kept span feature.  The module
    sources of a feature target (m, q, f) are the H heads (m, k, q) and the MLP (m-1, q) with the
    local edge weights of circuit_edges (contribution to pre_t through the frozen LN1 / LN2);
    per target the smallest set covering `tau` of the summed |local weight| is added.  Only modules
    inside span_module_layers(fb, s) can be added.  Returns (new sets, {'head': n, 'mlp': n})."""
    dev = fb.x0.device
    hl, ml = set(span_module_layers(fb, s)[0]), set(span_module_layers(fb, s)[1])
    mods = A.module_outputs(fb)
    out = {'feat': dict(sets['feat']), 'head': {m: k.clone() for m, k in sets['head'].items()},
           'mlp': {l: k.clone() for l, k in sets['mlp'].items()}}
    added = {'head': 0, 'mlp': 0}
    with torch.no_grad():
        for m in A.span_layers(fb, s):
            idx = sets['feat'].get(m)
            use_h, use_m = m in hl, (m - 1) in ml
            if idx is None or not len(idx) or not (use_h or use_m):
                continue
            tid = torch.as_tensor(idx, dtype=torch.long).to(dev)
            q, f = fb.feats[m][0][tid], fb.feats[m][1][tid]
            gz = _lnT(fb.parts[m]['W_enc'][f], fb.s1[m][q], _layer(fb, m).attention.output.LayerNorm)
            cols = [torch.einsum('hbd,bd->bh', mods['O'][m][:, q, :], gz) if use_h else torch.zeros(len(q), fb.H, device=dev)]
            if use_m:
                gy = _lnT(gz, fb.s2[m - 1][q], _layer(fb, m - 1).output.LayerNorm)
                cols.append((gy * mods['MLP'][m - 1][q]).sum(-1, keepdim=True))
            else:
                cols.append(torch.zeros(len(q), 1, device=dev))
            W = torch.cat(cols, 1).cpu()                                   # [B, H + 1]
            if not use_h:
                W[:, :fb.H] = 0.
            for b, qb in enumerate(q.cpu().tolist()):
                for j in _choose(W[b], tau).tolist():
                    if j < fb.H:
                        k = out['head'].setdefault(m, torch.zeros(fb.H, fb.T, dtype=torch.bool))
                        if not k[j, qb]:
                            k[j, qb] = True; added['head'] += 1
                    else:
                        k = out['mlp'].setdefault(m - 1, torch.zeros(fb.T, dtype=torch.bool))
                        if not k[qb]:
                            k[qb] = True; added['mlp'] += 1
    return out, added


def all_active_sets(fb):
    """Every active feature, every head node and every MLP node (the 'upper bound' circuit)."""
    return {'feat': {l: torch.arange(len(fb.feats[l][0])) for l in range(fb.L)},
            'head': {m: torch.ones(fb.H, fb.T, dtype=torch.bool) for m in range(fb.L)},
            'mlp': {l: torch.ones(fb.T, dtype=torch.bool) for l in range(fb.L - 1)}}


def joint_diag(fb, s, sets, refs, mrefs, closure_tau=.9):
    """D1/D4/D5 conditions (raw read-outs) for one span and one circuit, D2 drift of the kept nodes.
    Keys of 'conditions': features|default, features|keep, modules|default, joint|default,
    joint|keep, joint_closure|default, joint_closure|keep, and the upper bound (circuit = every
    active node, default error mode) upper_features|default, upper_modules|default,
    upper_joint|default (each: full / empty / circuit / complement).
    Modules after the span's last SAE layer (for the concept root: the MLP of L10 and the heads
    of L11) are never ablated (span_module_layers), in any mode."""
    closed, added = closure_sets(fb, s, sets, closure_tau)
    cond = {}
    for mode, em in (('features', 'default'), ('features', 'keep'), ('modules', 'default'), ('joint', 'default'), ('joint', 'keep')):
        cond[f'{mode}|{em}'] = fc_conditions(fb, s, sets, refs, mrefs, mode, em)
    for em in ('default', 'keep'):          # m(empty) does not depend on the node sets
        cond[f'joint_closure|{em}'] = fc_conditions(fb, s, closed, refs, mrefs, 'joint', em, empty=cond[f'joint|{em}']['empty'])
    upper = all_active_sets(fb)
    for mode in ('features', 'modules', 'joint'):
        cond[f'upper_{mode}|default'] = fc_conditions(fb, s, upper, refs, mrefs, mode, 'default', empty=cond[f'{mode}|default']['empty'])
    _, clean = condition_states(fb, [], {}, {}, refs, None)
    drift = {}
    for name, (S, mode) in {'features': (sets, 'features'), 'joint': (sets, 'joint'), 'joint_closure': (closed, 'joint')}.items():
        lay, kf, ke, mods = circuit_spec(fb, s, S, mrefs, mode, 'default')
        _, st = condition_states(fb, lay, kf, ke, refs, mods)
        drift[name] = kept_drift(fb, S, st, clean)
    sizes = {'head': sum(int(sets['head'][m].sum()) for m in span_module_layers(fb, s)[0] if m in sets['head']),
             'mlp': sum(int(sets['mlp'][l].sum()) for l in span_module_layers(fb, s)[1] if l in sets['mlp'])}
    return {'conditions': cond, 'closure_added': added, 'span_modules_kept': sizes, 'drift': drift,
            'closure_nodes': [n for n in nodes_of_sets(fb, closed) if n['kind'] != 'feature']}


# ====================================================================================
# diagnostics (v1_diag2): module selection rules with the feature set fixed
# ====================================================================================
SELECTION_RULES = {'C': 'meanref', 'D': 'supply', 'E': 'norm', 'F': 'random'}


def module_scores(fb, tr, mrefs, S):
    """Per-site SELECTION scores of every module node, the feature set fixed to S['feat'].
    Only the selection changes; edges and the graph keep the clean-activation baseline.
      flow     <G, value>        A: the trace's own score (clean-activation baseline)
      meanref  <G, value - ref>  C: mean-reference score, ref = module reference mean (refs stage),
                                 G = the circuit-restricted gradient of the same trace `tr`
      supply   sum over kept feature targets of |local edge|   D: head (m, k, q) -> kept features
               (m, q, .); MLP (l, p) -> kept features (l+1, p, .); local edges as circuit_edges
               (the concept root reads the kept last-layer seeds, so 'and the root' is included)
      norm     |value|           E
    Returns {'head': {m: {rule: [H, T] CPU}}, 'mlp': {l: {rule: [T] CPU}}}."""
    dev = fb.x0.device
    L, T, H = fb.L, fb.T, fb.H
    mods = A.module_outputs(fb)
    dk = _layer(fb, 0).attention.self.attention_head_size
    out = {'head': {}, 'mlp': {}}
    with torch.no_grad():
        for m in range(L):
            O = mods['O'][m]                                                   # [H, T, d]
            Wo = _layer(fb, m).attention.output.dense.weight.view(fb.d, H, dk)
            Oref = torch.einsum('thk,dhk->htd', mrefs['ctx'][m].to(dev).view(T, H, dk), Wo)
            gz = tr['head'][m]['G']
            sup = torch.zeros(H, T, dtype=torch.float64)
            idx = S['feat'].get(m)
            if idx is not None and len(idx):
                tid = torch.as_tensor(idx, dtype=torch.long).to(dev)
                q, f = fb.feats[m][0][tid], fb.feats[m][1][tid]
                g = _lnT(fb.parts[m]['W_enc'][f], fb.s1[m][q], _layer(fb, m).attention.output.LayerNorm)
                loc = torch.einsum('hbd,bd->bh', O[:, q, :], g).abs().double().cpu()     # [B, H]
                sup.index_put_((torch.arange(H)[None, :].expand(len(q), H).reshape(-1), q.cpu()[:, None].expand(len(q), H).reshape(-1)),
                               loc.reshape(-1), accumulate=True)
            out['head'][m] = {'flow': (gz[None] * O).sum(-1).cpu(), 'meanref': (gz[None] * (O - Oref)).sum(-1).cpu(),
                              'supply': sup.float(), 'norm': O.norm(dim=-1).cpu()}
        for l in range(L - 1):
            M = mods['MLP'][l]
            gy = tr['mlp'][l]['G']
            sup = torch.zeros(T, dtype=torch.float64)
            idx = S['feat'].get(l + 1)
            if idx is not None and len(idx):
                tid = torch.as_tensor(idx, dtype=torch.long).to(dev)
                q, f = fb.feats[l + 1][0][tid], fb.feats[l + 1][1][tid]
                g = _lnT(fb.parts[l + 1]['W_enc'][f], fb.s1[l + 1][q], _layer(fb, l + 1).attention.output.LayerNorm)
                g = _lnT(g, fb.s2[l][q], _layer(fb, l).output.LayerNorm)
                sup.index_add_(0, q.cpu(), (g * M[q]).sum(-1).abs().double().cpu())
            out['mlp'][l] = {'flow': (gy * M).sum(-1).cpu(), 'meanref': (gy * (M - mrefs['mlp'][l].to(dev))).sum(-1).cpu(),
                             'supply': sup.float(), 'norm': M.norm(dim=-1).cpu()}
    return out


def _topk_mask(score, k, rng=None):
    n = score.numel()
    k = max(0, min(int(k), n))
    keep = torch.zeros(n, dtype=torch.bool)
    if k:
        idx = rng.sample(range(n), k) if rng is not None else score.flatten().abs().double().argsort(descending=True, stable=True)[:k].tolist()
        keep[torch.as_tensor(idx, dtype=torch.long)] = True
    return keep.view(score.shape)


def select_modules(S, scores, rule, budget, rng=None):
    """Feature set of S, module set = top-`budget` |score| per site (rule 'random': uniform sample
    with `rng`).  budget: {'head': {m: K}, 'mlp': {l: K}} (sites not listed keep S's modules)."""
    out = {'feat': S['feat'], 'head': {m: k.clone() for m, k in S['head'].items()}, 'mlp': {l: k.clone() for l, k in S['mlp'].items()}}
    for fam in ('head', 'mlp'):
        for site, K in budget[fam].items():
            sc = scores[fam][site]['flow' if rule == 'random' else rule]
            out[fam][site] = _topk_mask(sc, K, rng if rule == 'random' else None)
    return out


def site_budget(S):
    return {'head': {m: int(k.sum()) for m, k in S['head'].items()}, 'mlp': {l: int(k.sum()) for l, k in S['mlp'].items()}}


def selection_diag(fb, s, S_A, scores, refs, mrefs, rng, closure_tau=.9, empty=None):
    """Module-selection rules on one span (features fixed to S_A): A (S_A), B (closure of S_A), and
    C/D/E/F at the per-site budgets of A (K_A) and of B (K_B).  joint and modules modes, default
    error mode.  `empty` ({mode: m(empty)}) is filled / reused across calls of the same span."""
    B, _ = closure_sets(fb, s, S_A, closure_tau)
    sets = {'A': S_A, 'B': B}
    for tag, bud in (('KA', site_budget(S_A)), ('KB', site_budget(B))):
        for letter, rule in SELECTION_RULES.items():
            sets[f'{letter}@{tag}'] = select_modules(S_A, scores, rule, bud, rng)
    empty = {} if empty is None else empty
    hl, ml = span_module_layers(fb, s)
    out = {}
    for name, Sx in sets.items():
        cond = {}
        for mode in ('joint', 'modules'):
            cond[mode] = fc_conditions(fb, s, Sx, refs, mrefs, mode, 'default', empty.get(mode))
            empty[mode] = cond[mode]['empty']
        out[name] = {'conditions': cond, 'heads': sum(int(Sx['head'][m].sum()) for m in hl),
                     'mlps': sum(int(Sx['mlp'][l].sum()) for l in ml),
                     'modules': [n for n in nodes_of_sets(fb, Sx) if n['kind'] != 'feature' and
                                 ((n['kind'] == 'head' and n['layer'] in hl) or (n['kind'] == 'mlp' and n['layer'] in ml))]}
    return out


# ====================================================================================
# diagnostics (v1_diag2): graph-level predictors with LayerNorm corrections
# ====================================================================================
def graph_chain(fb, edits=None, mode='linear', ln='frozen', live=()):
    """Explicit chain x0 -> logits at the SAE level, with node edits (as chain_partial; plus
    ('feature_scale', l): [(p, f, s)] multiplying one activation by s, for derivative tests).
    mode 'linear'   graph-linear model of the attribution graph: at every SAE site the ACTIVE
                    features take their pre-activation (frozen TopK gate, inactive stay 0), errors
                    fixed at the clean value: h = D z + c + e_clean.  With ln='frozen' a feature
                    zero-ablation changes the root by exactly -score (gold trace).
         'spliced'  spliced SAE model: h = D(TopK(encode(h_in))) + e_clean (= chain_partial(splice=True)).
    ln   'frozen' (clean denominators) | 'first_order' (clean-point full LN Jacobian on the increment,
         A.ln_delta; prediction of intervention effects only) | 'live' (LN recomputed).
    live subset of ('attn', 'gates'): patterns / GELU gates and pooler tanh recomputed.
    Returns margin and concept (linear: active-concept pre-activations = graph root; spliced:
    TopK codes of the last layer)."""
    live = set(live)
    edits = edits or {}
    model, L, T = fb.model, fb.L, fb.T
    clean = A.clean_ln_inputs(fb) if ln == 'first_order' else None

    def norm(site, r, lnm, sigma):
        if ln == 'live':
            return lnm(r)
        if clean is not None:
            rc = clean[site]
            return fb._ln(rc, sigma, lnm) + A.ln_delta(rc, r - rc, lnm, sigma)
        return fb._ln(r, sigma, lnm)
    out = {}
    with torch.no_grad():
        x = fb.x0
        for l in range(L):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            P = fb._probs(layer, x) if 'attn' in live else fb.P[l]
            ctx = P @ fb._split(a, a.value(x))
            heads = edits.get(('head', l), ())
            if heads:
                ctx = ctx.clone()
                for k, q in heads:
                    ctx[int(k), int(q)] = 0.
            r1 = x + layer.attention.output.dense(ctx.permute(1, 0, 2).reshape(T, -1))
            h_in = norm(('ln1', l), r1, layer.attention.output.LayerNorm, fb.s1[l])
            scale = {(int(p), int(f)): 0. for p, f in edits.get(('feature', l), ())}
            scale.update({(int(p), int(f)): float(sv) for p, f, sv in edits.get(('feature_scale', l), ())})
            if mode == 'linear':
                pos, feat, _ = fb.feats[l]
                act = fb.preact(l, h_in)[pos, feat]
                if scale:
                    mult = torch.tensor([scale.get((pp, ff), 1.) for pp, ff in zip(pos.tolist(), feat.tolist())], dtype=act.dtype, device=act.device)
                    act = act * mult
                Z = torch.zeros(T, fb.parts[l]['W_enc'].shape[0], dtype=act.dtype)
                Z[pos.cpu(), feat.cpu()] = act.cpu()                           # CPU: no CUDA index_put
                Z = Z.to(act.device)
            elif mode == 'spliced':
                Z = fb.saes[l].encode(h_in)
                if scale:
                    Z = Z.clone()
                    for (p, f), sv in scale.items():
                        Z[p, f] = Z[p, f] * sv
            else:
                raise ValueError(mode)
            if l == L - 1 and fb.concepts is not None:
                out['concept'] = sum(w * float(Z[0, c]) for c, w in fb.concepts)
            h = fb.saes[l].decode(Z) + fb.e[l]
            u = layer.intermediate.dense(h)
            gate = 0.5 * (1 + torch.erf(u / math.sqrt(2))) if 'gates' in live else fb.gate[l]
            mlp = layer.output.dense(u * gate)
            rows = edits.get(('mlp', l), ())
            if rows:
                mlp = mlp.clone()
                for p in rows:
                    mlp[int(p)] = 0.
            x = norm(('ln2', l), h + mlp, layer.output.LayerNorm, fb.s2[l])
        v = model.bert.pooler.dense(x[0])
        logits = model.classifier(torch.tanh(v) if 'gates' in live else v * fb.tgate)
        out['margin'] = float(logits[fb.target] - logits[1 - fb.target])
    return out


def real_spliced(fb, edits=None):
    """The spliced SAE model under REAL computation: the real model with every SAE site replaced by
    D(TopK(encode(h))) + e_clean (feature edits zero the code; head / MLP edits as real_edits)."""
    from .sae_hooks import attention_module
    edits = edits or {}
    model, last = fb.model, fb.L - 1
    dk = _layer(fb, 0).attention.self.attention_head_size
    store, hs = {}, []

    def sae_hook(l):
        def fn(mod, inp, out):
            z = fb.saes[l].encode(out)[0]
            feats = edits.get(('feature', l), ())
            if feats:
                z = z.clone()
                for p, f in feats:
                    z[int(p), int(f)] = 0.
            if l == last:
                store['z'] = z[None]
            return (fb.saes[l].decode(z) + fb.e[l])[None]
        return fn

    def head_hook(l):
        def fn(mod, inp, out):
            ctx = out[0].clone()
            for k, q in edits[('head', l)]:
                ctx[0, int(q), int(k) * dk:(int(k) + 1) * dk] = 0.
            return (ctx,) + tuple(out[1:])
        return fn

    def mlp_hook(l):
        def fn(mod, inp, out):
            new = out.clone()
            for p in edits[('mlp', l)]:
                new[0, int(p)] = 0.
            return new
        return fn
    try:
        for l in range(fb.L):
            layer = _layer(fb, l)
            hs.append(attention_module(model, l).register_forward_hook(sae_hook(l)))
            if edits.get(('head', l)):
                hs.append(layer.attention.self.register_forward_hook(head_hook(l)))
            if edits.get(('mlp', l)):
                hs.append(layer.output.dense.register_forward_hook(mlp_hook(l)))
        with torch.no_grad():
            logits = model(**fb.batch).logits
    finally:
        for h in hs:
            h.remove()
    return A._metrics(fb, logits, store['z'])


GRAPH_VARIANTS = {'graph_linear': dict(mode='linear', ln='frozen'),
                  'graph_linear_ln_first_order': dict(mode='linear', ln='first_order'),
                  'graph_linear_live_ln': dict(mode='linear', ln='live'),
                  'spliced': dict(mode='spliced', ln='frozen'),
                  'spliced_ln_first_order': dict(mode='spliced', ln='first_order'),
                  'spliced_live_ln': dict(mode='spliced', ln='live'),
                  'spliced_live_all': dict(mode='spliced', ln='live', live=('attn', 'gates'))}


def graph_baseline(fb):
    base = {k: graph_chain(fb, **kw) for k, kw in GRAPH_VARIANTS.items()}
    base['frozen'] = A.chain_partial(fb)
    base['ln_first_order'] = A.chain_partial(fb, ln_first_order=True)
    base['real'] = A.real_edits(fb, {})
    base['real_spliced'] = real_spliced(fb, {})
    return base


def graph_measure(fb, edits, base):
    """Changes of both read-outs under one edit set: graph-linear and spliced SAE-level chains with
    frozen / first-order / live LN, the frozen residual chain with frozen / first-order LN, the real
    model and the spliced model under real computation (spliced_live_all must equal it)."""
    keys = ['margin'] + (['concept'] if fb.concepts is not None else [])
    out = {}
    for k, kw in GRAPH_VARIANTS.items():
        v = graph_chain(fb, edits, **kw)
        out[k] = {r: v[r] - base[k][r] for r in keys}
    for k, v in (('frozen', A.chain_partial(fb, edits=edits)), ('ln_first_order', A.chain_partial(fb, edits=edits, ln_first_order=True)),
                 ('real', A.real_edits(fb, edits)), ('real_spliced', real_spliced(fb, edits))):
        out[k] = {r: v[r] - base[k][r] for r in keys}
    return out


# ====================================================================================
# input-token coverage
# ====================================================================================
def _ranks(x):
    import numpy as np
    x = np.asarray(x, float)
    order = x.argsort(kind='stable')
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(a, b):
    import numpy as np
    if len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def token_coverage(fb, tr, gold, k=5):
    """How much of the root reaches the input tokens through the circuit (non-error paths), and
    whether the important tokens are connected.  Reference token scores: the exact frozen total
    (all paths, errors included) and the exhaustive feature-path scores (= v0 replacement)."""
    tok = tr['token'].detach().double().cpu()
    total = A.total_frozen_token_scores(fb).double().cpu()
    feat_paths = gold['token'].detach().double().cpu()
    R = tr['root_value']
    S = sets_of(tr)
    absmass = {'tokens': float(tok.abs().sum()), 'errors': sum(float(e.abs().sum()) for e in tr['err'].values()),
               'decoder_bias': sum(float(c.abs().sum()) for c in tr['cbias'].values()),
               'intrinsic_bias': sum(abs(a.get('intrinsic_bias', 0.)) for a in tr['accounting'])}
    pr = 0.
    for l, s in tr['feat'].items():
        if l == fb.L - 1 and fb.concepts is not None:
            continue
        sc = s['score'].detach().abs().double().cpu()
        pr += float(sc.sum() - sc[S['feat'][l]].sum()) if len(S['feat'][l]) else float(sc.sum())
    pr += sum(float(h['score'].abs()[~h['keep']].sum()) for h in tr['head'].values())
    pr += sum(float(v['score'].abs()[~v['keep']].sum()) for v in tr['mlp'].values())
    absmass['pruned'] = pr
    den = sum(absmass.values())
    kk = min(k, fb.T)
    top_total = set(total.abs().argsort(descending=True, stable=True)[:kk].tolist())
    top_circ = set(tok.abs().argsort(descending=True, stable=True)[:kk].tolist())
    thr = 1e-6 * max(abs(R), 1e-12)
    return {'signed_token_share': float(tok.sum()) / R if abs(R) > 1e-12 else None,
            'abs_token_share': absmass['tokens'] / den if den > 0 else None, 'abs_mass': absmass,
            f'top{kk}_overlap_with_frozen_total': len(top_total & top_circ) / kk,
            f'top{kk}_connected': sum(1 for q in top_total if abs(float(tok[q])) > thr) / kk,
            'spearman_vs_frozen_total': spearman(tok.tolist(), total.tolist()),
            'spearman_vs_feature_paths': spearman(tok.tolist(), feat_paths.tolist()),
            'circuit_scores': tok.tolist(), 'frozen_total_scores': total.tolist()}
