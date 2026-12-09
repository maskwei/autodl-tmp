"""Concept-rooted, module-aware attribution graphs for BERT with per-layer SAEs.

Ideas borrowed from "Circuit Tracing" (Ameisen et al., 2025): a local replacement model
in which the non-feature nonlinearities are frozen so that edges are exactly additive,
error nodes, influence-based pruning, structural scores and three-level intervention
checks.  Differences: per-layer TopK SAEs (no transcoders; MLPs are linearised, not
decomposed), the root is the causally weighted Layer-11 concept metric (margin optional),
every edge is split exactly into module routes, attention-pattern (QK) effects are
analysed separately, circuit quality is measured with SFC faithfulness / completeness,
and the graph is propagated to the input tokens.

Frozen local model (one input).  Attention patterns, LayerNorm denominators, the GELU
gate Phi(u) and the pooler tanh gate are fixed at their clean values; SAE errors are
nodes.  BERT is post-LN and an SAE sits at every attention.output.LayerNorm (h_l), so
h_l -> h_{l+1} (MLP_l, LN, attention_{l+1}, LN), x0 -> h_0 and h_{L-1} -> root are
exactly affine.  The frozen maps reproduce the clean forward (checked).

Nodes: tokens (embedding-LayerNorm output x0[q]), active SAE features (l, q, f) with
activation a > 0, error nodes (l, q), the root.
Edges (A_{s->t} = a_s w_{s->t}), target pre_t = W_enc[f].(h_l[p] - c) + b_enc[f]:
    feature  a_s <d_s, d pre_t / d h_{l-1}[q]>,   error <e_{l-1}[q], .>,   token <x0[q], .>
so pre_t = sum of incoming edges + bias_t exactly (checked).  Edges join adjacent
layers only.  Root: M_C = sum_c w_c z_c over the active concepts at the last layer,
CLS (edges w_c a_c from the concept nodes), or the original-class margin.

Module routes.  The linear part of h_{l-1} -> h_l is a sum over routes
{residual, MLP} x {residual, head_1..head_H}; every edge splits exactly into these.

Circuit quality.  Faithfulness F and completeness C (SFC, Figure-3 normalisation) by
real-model mean ablation of all non-circuit SAE coordinates (position-matched means),
errors ablated ('default') or kept as part of the circuit ('keep').
"""
import contextlib
import math
import torch
import torch.nn.functional as Fn


def sae_parts(sae):
    if hasattr(sae, 'b_dec'):                       # TopKSAE (sfc_alti.topk_sae)
        if float(sae.input_scale) != 1.:
            raise ValueError('TopK SAE input scale must be folded into the weights')
        return dict(W_enc=sae.encoder.weight, b_enc=sae.encoder.bias, D=sae.decoder.weight, c=sae.b_dec, topk=int(sae.k))
    return dict(W_enc=sae.encoder.weight, b_enc=sae.encoder.bias, D=sae.decoder.weight, c=sae.bias, topk=None)


# ====================================================================================
# frozen local model
# ====================================================================================
class FrozenBert:
    def __init__(self, model, saes, batch, concepts=None):
        cfg = model.config
        if cfg.hidden_act != 'gelu':
            raise ValueError('frozen GELU gate assumes the exact (erf) GELU')
        if model.training:
            raise ValueError('model must be in eval mode')
        ids = batch['input_ids']
        if ids.shape[0] != 1 or not bool(batch['attention_mask'].bool().all()):
            raise ValueError('one unpadded example expected')
        self.model, self.saes, self.batch, self.L, self.H = model, saes, batch, cfg.num_hidden_layers, cfg.num_attention_heads
        self.parts = {l: sae_parts(saes[l]) for l in range(self.L)}
        with torch.no_grad():
            x = model.bert.embeddings(input_ids=ids)[0]
            self.x0 = x
            self.T, self.d = x.shape
            self.P, self.s1, self.s2, self.gate, self.h, self.z, self.e, self.pre = ([] for _ in range(8))
            for l in range(self.L):
                layer = model.bert.encoder.layer[l]
                P = self._probs(layer, x)
                r1 = x + self._attn_out(layer, x, P)
                ln1 = layer.attention.output.LayerNorm
                h = ln1(r1)
                z = saes[l].encode(h)
                u = layer.intermediate.dense(h)
                gate = 0.5 * (1 + torch.erf(u / math.sqrt(2)))
                r2 = h + layer.output.dense(u * gate)
                for lst, v in ((self.P, P), (self.s1, self._sigma(r1, ln1)), (self.s2, self._sigma(r2, layer.output.LayerNorm)),
                               (self.gate, gate), (self.h, h), (self.z, z), (self.e, h - saes[l].decode(z)), (self.pre, self.preact(l, h))):
                    lst.append(v)
                x = layer.output.LayerNorm(r2)
            v = model.bert.pooler.dense(x[0])
            big = v.abs() > 1e-6
            self.tgate = torch.where(big, torch.tanh(v) / torch.where(big, v, torch.ones_like(v)), torch.ones_like(v))
            logits = model.classifier(v * self.tgate)
            ref = model(**batch).logits[0]
        self.target = int(ref.argmax())
        self.margin = float(ref[self.target] - ref[1 - self.target])
        self.forward_error = float((logits - ref).abs().max())
        self.concepts = None
        if concepts is not None:     # keep the ACTIVE concepts only (an inactive one has no upstream circuit)
            self.all_concepts = [(int(c), float(w)) for c, w in concepts]
            self.concepts = [(c, w) for c, w in self.all_concepts if float(self.z[-1][0, c]) > 0 and w != 0]
        self._active()

    # --- clean-forward pieces -----------------------------------------------------------
    def _sigma(self, r, ln):
        return torch.sqrt(r.var(-1, unbiased=False, keepdim=True) + ln.eps)

    def _split(self, a, y):            # [T, H*dk] -> [H, T, dk] (no dependence on transpose_for_scores)
        return y.view(y.shape[0], a.num_attention_heads, a.attention_head_size).permute(1, 0, 2)

    def _probs(self, layer, x):
        a = layer.attention.self
        q, k = self._split(a, a.query(x)), self._split(a, a.key(x))
        return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size), dim=-1)

    def _attn_out(self, layer, x, P):
        a = layer.attention.self
        v = self._split(a, a.value(x))
        return layer.attention.output.dense((P @ v).permute(1, 0, 2).reshape(x.shape[0], -1))

    @staticmethod
    def _ln(x, sigma, ln):
        return ln.weight * (x - x.mean(-1, keepdim=True)) / sigma + ln.bias

    @staticmethod
    def _lin_ln(x, sigma, ln):
        return ln.weight * (x - x.mean(-1, keepdim=True)) / sigma

    def _active(self):
        self.feats, self.groups = [], []
        for l in range(self.L):
            nz = (self.z[l] > 0).nonzero()
            pos, feat = nz[:, 0], nz[:, 1]
            self.feats.append((pos, feat, self.z[l][pos, feat]))
            counts = torch.bincount(pos.cpu(), minlength=self.T).tolist()
            bounds, lo = [], 0
            for c in counts:
                bounds.append((lo, lo + c)); lo += c
            self.groups.append(bounds)

    # --- frozen affine maps -------------------------------------------------------------
    def attn_block(self, l, x, P=None):
        layer = self.model.bert.encoder.layer[l]
        return self._ln(x + self._attn_out(layer, x, self.P[l] if P is None else P), self.s1[l], layer.attention.output.LayerNorm)

    def mlp_block(self, l, h):
        layer = self.model.bert.encoder.layer[l]
        return self._ln(h + layer.output.dense(layer.intermediate.dense(h) * self.gate[l]), self.s2[l], layer.output.LayerNorm)

    def next_h(self, l, h, P=None):
        return self.attn_block(l + 1, self.mlp_block(l, h), P)

    def preact(self, l, h):
        p = self.parts[l]
        return (h - p['c']) @ p['W_enc'].T + p['b_enc']

    def margin_from_h(self, h):
        out = self.mlp_block(self.L - 1, h)
        logits = self.model.classifier(self.model.bert.pooler.dense(out[0]) * self.tgate)
        return logits[self.target] - logits[1 - self.target]

    def root_from_h(self, h):
        """Root as a function of h_{L-1} in the graph-linear model (active concepts pass through)."""
        if self.concepts is None:
            return self.margin_from_h(h)
        pre = self.preact(self.L - 1, h)[0]
        return sum(w * pre[c] for c, w in self.concepts)

    @property
    def root(self):
        return self.margin if self.concepts is None else sum(w * float(self.z[-1][0, c]) for c, w in self.concepts)

    def chain_to_root(self, start, state, P_override=None):
        """Frozen chain from layer `start` (state = x0 if start == 0 else h_{start-1})."""
        P_override = P_override or {}
        h = self.attn_block(0, state, P_override.get(0)) if start == 0 else self.next_h(start - 1, state, P_override.get(start))
        for l in range(start, self.L - 1):
            h = self.next_h(l, h, P_override.get(l + 1))
        return self.root_from_h(h)

    # --- route-wise linear parts ----------------------------------------------------------
    def _mlp_lin(self, l, h):
        layer = self.model.bert.encoder.layer[l]
        return Fn.linear(Fn.linear(h, layer.intermediate.dense.weight) * self.gate[l], layer.output.dense.weight)

    def _head_lin(self, l, x, k):
        layer = self.model.bert.encoder.layer[l]
        dk = layer.attention.self.attention_head_size
        v = x @ layer.attention.self.value.weight[k * dk:(k + 1) * dk].T
        return (self.P[l][k] @ v) @ layer.attention.output.dense.weight[:, k * dk:(k + 1) * dk].T

    def routes(self, target_layer):
        """Route names of the linear map into h_{target_layer} (or 'out' for the root)."""
        if target_layer == 0:
            return ['res'] + [f'head{k}' for k in range(self.H)]
        if target_layer == 'out':
            return ['res', 'mlp']
        return [f'{m}>{a}' for m in ('res', 'mlp') for a in ['res'] + [f'head{k}' for k in range(self.H)]]

    def route_map(self, target_layer, state, route):
        """Linear (bias-free) contribution of the source state to h_target along one route."""
        if target_layer == 0:
            ln = self.model.bert.encoder.layer[0].attention.output.LayerNorm
            x = state if route == 'res' else self._head_lin(0, state, int(route[4:]))
            return self._lin_ln(x, self.s1[0], ln)
        if target_layer == 'out':
            l = self.L - 1
            layer = self.model.bert.encoder.layer[l]
            y = self._lin_ln(state if route == 'res' else self._mlp_lin(l, state), self.s2[l], layer.output.LayerNorm)
            logits = Fn.linear(Fn.linear(y[0], self.model.bert.pooler.dense.weight) * self.tgate, self.model.classifier.weight)
            return logits[self.target] - logits[1 - self.target]
        l, m = target_layer - 1, target_layer
        mr, ar = route.split('>')
        y = self._lin_ln(state if mr == 'res' else self._mlp_lin(l, state), self.s2[l], self.model.bert.encoder.layer[l].output.LayerNorm)
        x = y if ar == 'res' else self._head_lin(m, y, int(ar[4:]))
        return self._lin_ln(x, self.s1[m], self.model.bert.encoder.layer[m].attention.output.LayerNorm)

    def exactness(self):
        with torch.no_grad():
            err = {'logits_vs_model': self.forward_error, 'h0': float((self.attn_block(0, self.x0) - self.h[0]).abs().max())}
            for l in range(self.L - 1):
                err[f'h{l + 1}'] = float((self.next_h(l, self.h[l]) - self.h[l + 1]).abs().max())
            err['margin'] = abs(float(self.margin_from_h(self.h[-1])) - self.margin)
            err['root'] = abs(float(self.root_from_h(self.h[-1])) - float(self.root))
            for l in range(self.L):
                p = self.parts[l]
                err[f'sae{l}'] = float((self.z[l] @ p['D'].T + p['c'] + self.e[l] - self.h[l]).abs().max())
        err['max'] = max(err.values())
        return err


# ====================================================================================
# graph construction
# ====================================================================================
class Graph:
    """W[l]: edges INTO layer-l features, [n_l, sources]; sources = tokens (l = 0) or the
    active features of layer l-1 followed by its T error nodes.  out_w: edges into the root
    from layer-(L-1) features followed by its errors."""


def _source_edges(fb, l, G):
    if l == 0:
        return (G * fb.x0[None]).sum(-1)
    pos, feat, act = fb.feats[l - 1]
    D = fb.parts[l - 1]['D']
    cols = [(G[:, q, :] @ D[:, feat[lo:hi]]) * act[lo:hi][None] for q, (lo, hi) in enumerate(fb.groups[l - 1]) if hi > lo]
    err = (G * fb.e[l - 1][None]).sum(-1)
    return torch.cat(cols + [err], 1) if cols else err


def _state(fb, l):
    return fb.x0 if l == 0 else fb.h[l - 1]


def target_gradients(fb, l, pos, feat, batch=256, fn=None):
    """d pre_t / d (source state of layer l), batched VJP of the frozen (or a route) map.
    Generator of [batch, T, d] blocks (memory: one block at a time).  Must not be called
    under torch.no_grad (the VJP needs the forward graph)."""
    state = _state(fb, l)
    fn = fn or ((lambda s: fb.attn_block(0, s)) if l == 0 else (lambda s: fb.next_h(l - 1, s)))
    _, vjp_fn = torch.func.vjp(fn, state)
    W_enc = fb.parts[l]['W_enc']
    for i in range(0, len(pos), batch):
        pb, fbat = pos[i:i + batch].cpu(), feat[i:i + batch]
        U = torch.zeros(len(pb), fb.T, fb.d)
        U[torch.arange(len(pb)), pb] = W_enc[fbat].detach().cpu()       # CPU: no CUDA index_put
        yield torch.func.vmap(vjp_fn)(U.to(state.device))[0].detach()


def bias_terms(fb, l, pos, feat):
    with torch.no_grad():
        h = fb.attn_block(0, torch.zeros_like(fb.x0)) if l == 0 else fb.next_h(l - 1, fb.parts[l - 1]['c'].expand(fb.T, fb.d))
        return fb.preact(l, h)[pos, feat]


def root_gradient(fb, route=None):
    h = fb.h[-1].detach().clone().requires_grad_(True)
    val = fb.root_from_h(h) if route is None else fb.route_map('out', h, route)
    return torch.autograd.grad(val, h)[0].detach()


def build_graph(fb, batch=256):
    g = Graph()
    g.W, g.bias, g.residual = [], [], []
    for l in range(fb.L):
        pos, feat, _ = fb.feats[l]
        nsrc = fb.T if l == 0 else len(fb.feats[l - 1][0]) + fb.T
        if len(pos) == 0:
            g.W.append(torch.zeros(0, nsrc, device=fb.x0.device)); g.bias.append(torch.zeros(0, device=fb.x0.device))
            g.residual.append(0.); continue
        blocks = []
        for G in target_gradients(fb, l, pos, feat, batch):
            with torch.no_grad():
                blocks.append(_source_edges(fb, l, G))
            del G
        W = torch.cat(blocks)
        b = bias_terms(fb, l, pos, feat)
        g.W.append(W); g.bias.append(b)
        g.residual.append(float((fb.pre[l][pos, feat] - W.sum(1) - b).abs().max()))
    pos, feat, act = fb.feats[-1]
    gr = root_gradient(fb) if fb.concepts is None else None
    with torch.no_grad():
        if fb.concepts is None:
            fe = act * (gr[pos] * fb.parts[fb.L - 1]['D'][:, feat].T).sum(-1)
            g.out_w = torch.cat([fe, (gr * fb.e[-1]).sum(-1)])
            g.out_bias = float(fb.margin_from_h(fb.parts[fb.L - 1]['c'].expand(fb.T, fb.d)))
        else:
            w = dict(fb.concepts)
            fe = torch.tensor([w.get(int(f), 0.) * float(a) if int(p) == 0 else 0.
                               for p, f, a in zip(pos.tolist(), feat.tolist(), act.tolist())], device=fb.x0.device)
            g.out_w = torch.cat([fe, torch.zeros(fb.T, device=fb.x0.device)])
            g.out_bias = 0.
    g.out_value = float(fb.root)
    g.out_residual = abs(g.out_value - float(g.out_w.sum()) - g.out_bias)
    g.T, g.L, g.n_feat = fb.T, fb.L, [len(fb.feats[l][0]) for l in range(fb.L)]
    return g


# ====================================================================================
# influence, pruning, structural scores
# ====================================================================================
def _normalise(W):
    A = W.abs()
    s = A.sum(1, keepdim=True)
    return torch.where(s > 0, A / s.clamp_min(1e-30), torch.zeros_like(A))


def influence(g, keep=None):
    """Root influence of every node (sum over paths of products of normalised |edges|).
    Features outside `keep` absorb influence like error nodes."""
    dev = g.out_w.device
    feat = [torch.zeros(n, device=dev, dtype=torch.float64) for n in g.n_feat]
    err = [torch.zeros(g.T, device=dev, dtype=torch.float64) for _ in range(g.L)]
    emb = torch.zeros(g.T, device=dev, dtype=torch.float64)
    a = g.out_w.abs().double()
    src = a / a.sum() if float(a.sum()) > 0 else a
    n = g.n_feat[-1]
    feat[-1] += src[:n]; err[-1] += src[n:]
    for l in range(g.L - 1, -1, -1):
        t = feat[l] if keep is None else torch.where(keep[l], feat[l], torch.zeros_like(feat[l]))
        if len(t) == 0 or float(t.sum()) == 0:
            continue
        s = t @ _normalise(g.W[l]).double()
        if l == 0:
            emb += s
        else:
            m = g.n_feat[l - 1]
            feat[l - 1] += s[:m]; err[l - 1] += s[m:]
    return {'feature': feat, 'error': err, 'embedding': emb}


def structural_scores(g, infl, keep=None):
    """'replacement_share': share of root path mass that starts at tokens rather than errors (or
    pruned features); 'nonerror_input_share': influence-weighted share of input-edge weight from
    tokens / (kept) features.  Diagnostics after Circuit Tracing; NOT SFC faithfulness/completeness."""
    emb = float(infl['embedding'].sum())
    errm = sum(float(e.sum()) for e in infl['error'])
    pruned = 0. if keep is None else sum(float(f[~k].sum()) for f, k in zip(infl['feature'], keep))
    tot = emb + errm + pruned
    num = den = 0.
    a = g.out_w.abs(); m = g.n_feat[-1]
    if float(a.sum()) > 0:
        good = a[:m] if keep is None else a[:m][keep[-1]]
        num += float(good.sum() / a.sum()); den += 1.
    for l in range(g.L):
        if g.n_feat[l] == 0:
            continue
        A = g.W[l].abs(); s = A.sum(1)
        if l == 0:
            share = torch.ones_like(s)
        else:
            mm = g.n_feat[l - 1]
            good = A[:, :mm] if keep is None else A[:, :mm][:, keep[l - 1]]
            share = good.sum(1) / s.clamp_min(1e-30)
        w = infl['feature'][l].float()
        if keep is not None:
            w = torch.where(keep[l], w, torch.zeros_like(w))
        num += float((w * share).sum()); den += float(w.sum())
    return {'replacement_share': emb / tot if tot > 0 else None, 'nonerror_input_share': num / den if den > 0 else None,
            'token_mass': emb, 'error_mass': errm, 'pruned_feature_mass': pruned}


def prune(g, infl, node_threshold=.8, edge_threshold=.98):
    # ranking on CPU: cumsum has no deterministic CUDA kernel
    flat = torch.cat([f.cpu() for f in infl['feature']]) if sum(g.n_feat) else torch.zeros(0, dtype=torch.float64)
    keep_cpu = [torch.zeros(n, dtype=torch.bool) for n in g.n_feat]
    if len(flat) and float(flat.sum()) > 0:
        order = flat.argsort(descending=True, stable=True)
        csum = flat[order].cumsum(0)
        need = int((csum < node_threshold * float(flat.sum())).sum()) + 1
        chosen = order[:min(need, len(order))]
        offs = [0]
        for n in g.n_feat:
            offs.append(offs[-1] + n)
        for l in range(g.L):
            keep_cpu[l][chosen[(chosen >= offs[l]) & (chosen < offs[l + 1])] - offs[l]] = True
    keep = [k.to(g.out_w.device) for k in keep_cpu]
    cand = []                         # (score, target layer or 'out', target idx, source idx, signed weight)
    dev = g.out_w.device
    a = g.out_w.abs()
    an = a / a.sum() if float(a.sum()) > 0 else a
    ok = torch.cat([keep[-1], torch.ones(g.T, dtype=torch.bool, device=dev)])
    for j in (ok & (an > 0)).nonzero().squeeze(1).tolist():
        cand.append((float(an[j]), 'out', 0, j, float(g.out_w[j])))
    for l in range(g.L):
        tk = keep[l].nonzero().squeeze(1)
        if g.n_feat[l] == 0 or len(tk) == 0:
            continue
        sok = torch.ones(g.T, dtype=torch.bool, device=dev) if l == 0 else torch.cat([keep[l - 1], torch.ones(g.T, dtype=torch.bool, device=dev)])
        sidx = sok.nonzero().squeeze(1)
        sub = _normalise(g.W[l])[tk][:, sidx] * infl['feature'][l][tk].float()[:, None]
        nz = (sub > 0).nonzero()
        vals = sub[nz[:, 0], nz[:, 1]].tolist()
        tl, sl = tk[nz[:, 0]].tolist(), sidx[nz[:, 1]].tolist()
        wl = g.W[l][tk[nz[:, 0]], sidx[nz[:, 1]]].tolist()
        cand += [(v, l, t, s, w) for v, t, s, w in zip(vals, tl, sl, wl)]
    cand.sort(key=lambda c: -c[0])
    total = sum(c[0] for c in cand)
    kept, acc = [], 0.
    for c in cand:
        if acc >= edge_threshold * total:
            break
        kept.append(c); acc += c[0]
    return keep, kept


# ====================================================================================
# module routes of kept edges
# ====================================================================================
def route_decomposition(fb, g, kept_edges, batch=256):
    """Exact split of every kept edge into module routes; returns {edge index: {route: value}}."""
    by_layer = {}
    for i, (_, l, t, s, _) in enumerate(kept_edges):
        by_layer.setdefault(l, []).append(i)
    out = {}
    for l, idx in by_layer.items():
        if l == 'out':
            for r in fb.routes('out'):
                gr = root_gradient(fb, r) if fb.concepts is None else None
                for i in idx:
                    s = kept_edges[i][3]
                    m = g.n_feat[-1]
                    if fb.concepts is not None:            # concept root reads features directly
                        out.setdefault(i, {})['direct'] = kept_edges[i][4]
                        continue
                    if s < m:
                        p, f, a = fb.feats[-1][0][s], fb.feats[-1][1][s], fb.feats[-1][2][s]
                        v = float(a * (gr[p] @ fb.parts[fb.L - 1]['D'][:, f]))
                    else:
                        v = float(gr[s - m] @ fb.e[-1][s - m])
                    out.setdefault(i, {})[r] = v
            continue
        targets = sorted({kept_edges[i][2] for i in idx})
        trow = {t: j for j, t in enumerate(targets)}
        pos = fb.feats[l][0][targets]; feat = fb.feats[l][1][targets]
        for r in fb.routes(l):
            G = torch.cat(list(target_gradients(fb, l, pos, feat, batch, fn=lambda s, r=r: fb.route_map(l, s, r))))
            with torch.no_grad():
                for i in idx:
                    _, _, t, s, _ = kept_edges[i]
                    Gt = G[trow[t]]
                    if l == 0:
                        v = float(Gt[s] @ fb.x0[s])
                    else:
                        m = g.n_feat[l - 1]
                        if s < m:
                            p, f, a = fb.feats[l - 1][0][s], fb.feats[l - 1][1][s], fb.feats[l - 1][2][s]
                            v = float(a * (Gt[p] @ fb.parts[l - 1]['D'][:, f]))
                        else:
                            v = float(Gt[s - m] @ fb.e[l - 1][s - m])
                    out.setdefault(i, {})[r] = v
    return out


def route_summary(kept_edges, routes):
    """Mean share of |route value| per module stage over kept edges, by target layer.
    Stage 1 (MLP_{l-1} block): 'mlp' vs 'residual'; stage 2 (attention_l block): 'attention'
    (per head) vs 'residual'.  Layer-0 targets have only stage 2; root edges only stage 1."""
    agg = {}
    for i, (_, l, *_rest) in enumerate(kept_edges):
        rs = routes.get(i, {})
        tot = sum(abs(v) for v in rs.values())
        if tot == 0 or 'direct' in rs:
            continue
        a = agg.setdefault(str(l), {'edges': 0, 'mlp': 0., 'mlp_stage_residual': 0., 'attention': 0., 'attention_stage_residual': 0., 'heads': {}})
        a['edges'] += 1
        for r, v in rs.items():
            w = abs(v) / tot
            if l == 0:
                mr, ar = None, r
            elif l == 'out':
                mr, ar = r, None
            else:
                mr, ar = r.split('>')
            if mr is not None:
                a['mlp' if mr == 'mlp' else 'mlp_stage_residual'] += w
            if ar is not None:
                if ar.startswith('head'):
                    a['attention'] += w; a['heads'][ar] = a['heads'].get(ar, 0.) + w
                else:
                    a['attention_stage_residual'] += w
    for a in agg.values():
        n = max(a['edges'], 1)
        for k in ('mlp', 'mlp_stage_residual', 'attention', 'attention_stage_residual'):
            a[k] /= n
        a['heads'] = dict(sorted(((h, v / n) for h, v in a['heads'].items()), key=lambda x: -x[1])[:5])
    return agg


# ====================================================================================
# signed predictions, interventions
# ====================================================================================
def graph_effects(g, fb, keep=None):
    """Predicted root change when a node is ablated, in the graph-linear model (paths through
    active (kept) features; errors fixed).  Token effects too (x0[q] -> 0)."""
    L = g.L
    act = [fb.feats[l][2] for l in range(L)]
    k = keep or [torch.ones(n, dtype=torch.bool, device=g.out_w.device) for n in g.n_feat]
    n = g.n_feat[-1]
    eff = [torch.zeros(m, device=g.out_w.device) for m in g.n_feat]
    eff[-1] = -g.out_w[:n]
    S = [None] * L
    S[-1] = torch.where(k[-1], g.out_w[:n] / act[-1].clamp_min(1e-30), torch.zeros_like(act[-1]))
    emb = torch.zeros(g.T, device=g.out_w.device)
    for l in range(L - 1, -1, -1):
        if g.n_feat[l] == 0 or S[l] is None:
            if l > 0:
                S[l - 1] = torch.zeros(g.n_feat[l - 1], device=g.out_w.device)
            continue
        back = S[l] @ g.W[l]
        if l == 0:
            emb = -back
        else:
            m = g.n_feat[l - 1]
            eff[l - 1] = -back[:m]
            S[l - 1] = torch.where(k[l - 1], back[:m] / act[l - 1].clamp_min(1e-30), torch.zeros_like(act[l - 1]))
    return {'feature': eff, 'embedding': emb}


def total_frozen_token_scores(fb):
    """Exact frozen decomposition: root = sum_q <x0[q], d root / d x0[q]> + bias (all paths, incl. errors)."""
    x = fb.x0.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(fb.chain_to_root(0, x), x)[0]
    return (g * fb.x0).sum(-1).detach()


def replacement_token_scores(fb, keep=None):
    """Token contributions through the feature paths of the graph-linear replacement model, by
    one backward pass: every layer's output is c + D_A a_A + e with the active (kept) feature
    coefficients a_A = pre_A(h) linear and the error e held constant.  Equals
    -graph_effects(g, fb, keep)['embedding'] (gradient x input of that chain)."""
    x = fb.x0.detach().clone().requires_grad_(True)
    h = fb.attn_block(0, x)
    for l in range(fb.L):
        if l > 0:
            h = fb.next_h(l - 1, h)
        pos, feat, _ = fb.feats[l]
        a = fb.preact(l, h)[pos, feat]
        if keep is not None:
            a = a * keep[l].to(a.dtype)
        if l == fb.L - 1 and fb.concepts is not None:
            w = dict(fb.concepts)
            coef = torch.tensor([w.get(int(f), 0.) if int(p) == 0 else 0. for p, f in zip(pos.tolist(), feat.tolist())],
                                device=a.device, dtype=a.dtype)
            root = (coef * a).sum()
            break
        Z = torch.zeros(fb.T, fb.z[l].shape[1], device=a.device, dtype=a.dtype).index_put((pos, feat), a)
        h = Z @ fb.parts[l]['D'].T + fb.parts[l]['c'] + fb.e[l].detach()
    else:
        root = fb.margin_from_h(h)
    g = torch.autograd.grad(root, x)[0]
    return (g * fb.x0).sum(-1).detach()


def local_ablation(fb, layer, pos, feat):
    """Local replacement model: frozen attention / LN / gates, downstream SAE features recomputed
    with their activation function, errors fixed."""
    with torch.no_grad():
        h = fb.attn_block(0, fb.x0)
        z = None
        for l in range(fb.L):
            if l > 0:
                h = fb.next_h(l - 1, h)
            z = fb.saes[l].encode(h)
            if l == layer:
                z = z.clone(); z[pos, feat] = 0.
            h = fb.saes[l].decode(z) + fb.e[l]
        if fb.concepts is None:
            new = float(fb.margin_from_h(h))
        else:
            new = sum(w * float(z[0, c]) for c, w in fb.concepts)
        return new - float(fb.root)


# Terminology: there is no trained replacement model here; the "local replacement model" is the
# frozen-SAE spliced model (frozen attention / LN / gates, every layer re-encoded by its SAE,
# errors fixed).  New name, same computation; the old name is kept for existing callers.
spliced_ablation = local_ablation


def _metrics(fb, logits, z_last):
    """Both read-outs of a (possibly intervened) forward: original-class margin and the
    causally weighted concept metric (active concepts of the clean input, as the root)."""
    m = float(logits[0, fb.target] - logits[0, 1 - fb.target])
    c = None if fb.concepts is None else sum(w * float(z_last[0, 0, f]) for f, w in fb.concepts)
    return {'margin': m, 'concept': c}


def _root_metric(fb, logits, z_last):
    v = _metrics(fb, logits, z_last)
    return v['margin'] if fb.concepts is None else v['concept']


def real_ablation(fb, layer, pos, feat):
    """Real model: the coordinate's decoder contribution removed at one position (error kept),
    attention / LN / GELU / pooler recomputed downstream."""
    from .sae_hooks import attention_module, output_hook
    model, saes, last = fb.model, fb.saes, fb.L - 1
    D = fb.parts[layer]['D']
    store = {}

    def run(edit):
        def hook(l):
            def fn(out):
                new = out
                if edit and l == layer:
                    a = saes[layer].encode(out)[0, pos, feat]
                    new = out.clone(); new[0, pos] = out[0, pos] - a * D[:, feat]
                if l == last:
                    store['z'] = saes[last].encode(new)
                return new
            return fn
        with torch.no_grad(), contextlib.ExitStack() as stack:
            for l in sorted({layer, last}):
                stack.enter_context(output_hook(attention_module(model, l), hook(l)))
            return _root_metric(fb, model(**fb.batch).logits, store['z'])
    return run(True) - run(False)


# ====================================================================================
# module nodes, partially frozen chains, real-model node edits (used by adaptive_circuit.py)
# ====================================================================================
LIVE_FACTORS = ('attn', 'ln', 'gates')


def module_outputs(fb):
    """Clean values of the module nodes (cached on fb).

    X[m]   input of layer m: x0 (m = 0) or the output of layer m-1                  [T, d]
    O[m]   output of head k of layer m at query q, after W_O, WITHOUT b_O           [H, T, d]
           (it contains the head's b_V share: rows of P sum to 1);
           sum_k O[m][k] + b_O = attention.output.dense(context)
    MLP[l] MLP output of layer l, output.dense(u * Phi(u)) including its bias      [T, d]
    """
    cache = getattr(fb, '_module_cache', None)
    if cache is not None:
        return cache
    X, O, M = [], [], []
    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            dk = a.attention_head_size
            x = fb.x0 if l == 0 else fb.mlp_block(l - 1, fb.h[l - 1])
            ctx = fb.P[l] @ fb._split(a, a.value(x))                                  # [H, T, dk]
            Wo = layer.attention.output.dense.weight.view(fb.d, fb.H, dk)            # [d, H, dk]
            X.append(x)
            O.append(torch.einsum('htk,dhk->htd', ctx, Wo))
            M.append(layer.output.dense(layer.intermediate.dense(fb.h[l]) * fb.gate[l]))
    fb._module_cache = {'X': X, 'O': O, 'MLP': M}
    return fb._module_cache


LN_SITES = ('ln1', 'ln2')        # attention.output.LayerNorm, output.LayerNorm of every layer


def ln_delta(x_clean, dx, ln, sigma):
    """First-order LayerNorm increment: the FULL LN Jacobian at the clean input x_clean applied to
    an increment dx (rows = positions):
        dy = gamma * (dx_c - yhat * <yhat, dx_c> / d) / sigma,
        dx_c = dx - mean(dx),  yhat = (x_clean - mu) / sigma  (clean statistics, sigma incl. eps).

    ONLY for predicting intervention effects (increments).  Never use it to build the graph or the
    a*g edges: LN is scale invariant, so the full Jacobian applied to the clean activation itself is
    exactly 0 (J(x) x = 0), which would bring back the degenerate Add->LN edges (~1e-7) seen before.
    The graph keeps the frozen-denominator LN (FrozenBert._ln)."""
    mu = x_clean.mean(-1, keepdim=True)
    yhat = (x_clean - mu) / sigma
    dxc = dx - dx.mean(-1, keepdim=True)
    return ln.weight.to(dx.dtype) * (dxc - yhat * (yhat * dxc).sum(-1, keepdim=True) / x_clean.shape[-1]) / sigma


def clean_ln_inputs(fb):
    """Clean inputs of every LN site of the encoder, {('ln1' | 'ln2', l): [T, d]} (frozen chain =
    clean forward; cached on fb).  The embedding LN is not needed: x0 (its output) is fixed and every
    node edit is downstream of it, so its increment is always 0."""
    cache = getattr(fb, '_ln_inputs', None)
    if cache is not None:
        return cache
    out = {}
    with torch.no_grad():
        x = fb.x0
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            r1 = x + fb._attn_out(layer, x, fb.P[l])
            h = fb._ln(r1, fb.s1[l], layer.attention.output.LayerNorm)
            r2 = h + layer.output.dense(layer.intermediate.dense(h) * fb.gate[l])
            out[('ln1', l)], out[('ln2', l)] = r1, r2
            x = fb._ln(r2, fb.s2[l], layer.output.LayerNorm)
    fb._ln_inputs = out
    return out


def chain_partial(fb, live=(), edits=None, splice=False, P_override=None, live_ln=None, ln_first_order=False, ln_sigma=None):
    """One forward of the explicit chain x0 -> logits with a chosen set of LIVE nonlinearities.

    live   subset of ('attn', 'ln', 'gates'): attention patterns recomputed from the current
           input / LayerNorm statistics recomputed / GELU gate and pooler tanh recomputed;
           everything not live stays at its clean value.  live = () is the frozen (affine) chain,
           live = all three is the real model (checked in tests).
    edits  {('feature', l): [(p, f)]  decoder contribution of the coordinate removed at p (as
                                     real_ablation; activation read from the current h),
            ('mlp', l): [p]           MLP output row set to 0,
            ('head', m): [(k, q)]     head k's context (hence output) at query q set to 0}
    splice every layer is re-encoded by its SAE with errors fixed at the clean value (the frozen
           SAE spliced model of spliced_ablation); feature edits then zero the coefficient.
    P_override {m: [H, T, T]} attention patterns used instead of the clean ones (not with 'attn').
    Optional LayerNorm variants (diagnostics of the frozen-LN gap; all off = unchanged behaviour,
    precedence: 'ln' in live > live_ln > ln_sigma > ln_first_order > frozen):
    live_ln        iterable of LN sites (('ln1' | 'ln2', l)) recomputed live, the others frozen
    ln_first_order frozen LN replaced by the clean-point full Jacobian on the increment
                   (ln_delta; prediction of intervention effects only, never for graph edges)
    ln_sigma       {site: sigma [T, 1]} denominators used instead of the clean ones (e.g. the real
                   sigma of the same intervention); the mean subtraction stays linear in the input
    Returns margin and, with a concept root, the concept metric read from the last-layer SAE
    ('concept', TopK coefficients) and from its pre-activations ('concept_pre', graph root)."""
    live = set(live)
    if live - set(LIVE_FACTORS):
        raise ValueError(f'unknown live factors {live - set(LIVE_FACTORS)}')
    edits = edits or {}
    model, L, T = fb.model, fb.L, fb.T
    live_ln = set(live_ln or ())
    ln_sigma = ln_sigma or {}
    ln_clean = clean_ln_inputs(fb) if ln_first_order else None

    def norm(site, r, ln, sigma):
        if 'ln' in live or site in live_ln:
            return ln(r)
        if site in ln_sigma:
            return fb._ln(r, ln_sigma[site], ln)
        if ln_clean is not None:
            rc = ln_clean[site]
            return fb._ln(rc, sigma, ln) + ln_delta(rc, r - rc, ln, sigma)
        return fb._ln(r, sigma, ln)
    with torch.no_grad():
        x = fb.x0
        h_last = z_last = None
        for l in range(L):
            layer = model.bert.encoder.layer[l]
            a = layer.attention.self
            if 'attn' in live:
                P = fb._probs(layer, x)
            elif P_override is not None and l in P_override:
                P = P_override[l]
            else:
                P = fb.P[l]
            ctx = P @ fb._split(a, a.value(x))
            heads = edits.get(('head', l), ())
            if heads:
                ctx = ctx.clone()
                for k, q in heads:
                    ctx[int(k), int(q)] = 0.
            r1 = x + layer.attention.output.dense(ctx.permute(1, 0, 2).reshape(T, -1))
            ln1 = layer.attention.output.LayerNorm
            h = norm(('ln1', l), r1, ln1, fb.s1[l])
            feats = edits.get(('feature', l), ())
            z = None
            if splice:
                z = fb.saes[l].encode(h)
                if feats:
                    z = z.clone()
                    for p, f in feats:
                        z[int(p), int(f)] = 0.
                h = fb.saes[l].decode(z) + fb.e[l]
            elif feats:
                zz = fb.saes[l].encode(h)
                D = fb.parts[l]['D']
                h = h.clone()
                for p, f in feats:
                    h[int(p)] = h[int(p)] - zz[int(p), int(f)] * D[:, int(f)]
            if l == L - 1:
                h_last = h
                z_last = z if z is not None else fb.saes[l].encode(h)
            u = layer.intermediate.dense(h)
            gate = 0.5 * (1 + torch.erf(u / math.sqrt(2))) if 'gates' in live else fb.gate[l]
            mlp = layer.output.dense(u * gate)
            rows = edits.get(('mlp', l), ())
            if rows:
                mlp = mlp.clone()
                for p in rows:
                    mlp[int(p)] = 0.
            ln2 = layer.output.LayerNorm
            x = norm(('ln2', l), h + mlp, ln2, fb.s2[l])
        v = model.bert.pooler.dense(x[0])
        logits = model.classifier(torch.tanh(v) if 'gates' in live else v * fb.tgate)
        out = {'margin': float(logits[fb.target] - logits[1 - fb.target])}
        if fb.concepts is not None:
            pre = fb.preact(L - 1, h_last)[0]
            out['concept_pre'] = sum(w * float(pre[c]) for c, w in fb.concepts)
            out['concept'] = sum(w * float(z_last[0, c]) for c, w in fb.concepts)
    return out


def real_edits(fb, edits=None, attentions=False, ln_stats=False):
    """Real model forward with the node edits of chain_partial (feature: decoder contribution
    removed at its position, error kept - exactly real_ablation; mlp: output.dense row set to 0;
    head: the head's slice of attention.self's context at query q set to 0).  Returns both
    read-outs ({'margin', 'concept'}) and, with attentions=True, 'P': the attention
    probabilities of every layer ([H, T, T] each); with ln_stats=True, 'ln':
    {('ln1' | 'ln2', l): (mu [T, 1], sigma [T, 1])} of the real input of every encoder LN
    (sigma includes eps, as FrozenBert.s1 / s2)."""
    from .sae_hooks import attention_module
    edits = edits or {}
    model, last = fb.model, fb.L - 1
    dk = model.bert.encoder.layer[0].attention.self.attention_head_size
    store, handles = {}, []
    lnst = {}

    def ln_hook(site):
        def fn(mod, inp, out):
            r = inp[0][0]
            lnst[site] = (r.mean(-1, keepdim=True).detach(), torch.sqrt(r.var(-1, unbiased=False, keepdim=True) + mod.eps).detach())
        return fn

    def sae_hook(l):
        def fn(mod, inp, out):
            new = out
            feats = edits.get(('feature', l), ())
            if feats:
                z = fb.saes[l].encode(out)[0]
                D = fb.parts[l]['D']
                new = out.clone()
                for p, f in feats:
                    new[0, int(p)] = new[0, int(p)] - z[int(p), int(f)] * D[:, int(f)]
            if l == last:
                store['z'] = fb.saes[last].encode(new)
            return new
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
            layer = model.bert.encoder.layer[l]
            if edits.get(('feature', l)) or l == last:
                handles.append(attention_module(model, l).register_forward_hook(sae_hook(l)))
            if edits.get(('head', l)):
                handles.append(layer.attention.self.register_forward_hook(head_hook(l)))
            if edits.get(('mlp', l)):
                handles.append(layer.output.dense.register_forward_hook(mlp_hook(l)))
            if ln_stats:
                handles.append(layer.attention.output.LayerNorm.register_forward_hook(ln_hook(('ln1', l))))
                handles.append(layer.output.LayerNorm.register_forward_hook(ln_hook(('ln2', l))))
        with torch.no_grad():
            out = model(**fb.batch, output_attentions=attentions)
    finally:
        for hd in handles:
            hd.remove()
    res = _metrics(fb, out.logits, store['z'])
    if attentions:
        if out.attentions is None:
            raise RuntimeError('the model returned no attention probabilities (eager attention expected)')
        res['P'] = [p[0].detach() for p in out.attentions]
    if ln_stats:
        res['ln'] = lnst
    return res


def pattern_gradients(fb):
    """d read-out / d P_m of the FROZEN chain at the clean point, every layer (list of [H, T, T]),
    for 'margin' and (concept root) 'concept' (the graph root, pre-activation read-out).
    First-order QK term of an intervention: sum_m <G_m, P_m(intervened, real) - P_m(clean)>.
    Must not be called under torch.no_grad."""
    Ps = [fb.P[m].detach().clone().requires_grad_(True) for m in range(fb.L)]
    h = fb.attn_block(0, fb.x0, Ps[0])
    for l in range(fb.L - 1):
        h = fb.next_h(l, h, Ps[l + 1])
    targets = {'margin': fb.margin_from_h(h)}
    if fb.concepts is not None:
        pre = fb.preact(fb.L - 1, h)[0]
        targets['concept'] = sum(w * pre[c] for c, w in fb.concepts)
    out = {}
    for k, v in targets.items():
        grads = torch.autograd.grad(v, Ps, retain_graph=True, allow_unused=True)
        out[k] = [torch.zeros_like(P) if g is None else g.detach() for P, g in zip(Ps, grads)]
    return out


# ====================================================================================
# attention patterns (QK) - what frozen-pattern graphs cannot show
# ====================================================================================
def head_pattern_importance(fb):
    """Root change in the frozen model when one head's pattern is replaced by a uniform one."""
    out = torch.zeros(fb.L, fb.H)
    base = float(fb.root)
    with torch.no_grad():
        for m in range(fb.L):
            for k in range(fb.H):
                P = fb.P[m].clone(); P[k] = 1. / fb.T
                out[m, k] = float(fb.chain_to_root(m, _state(fb, m), {m: P})) - base
    return out


def real_head_pattern_importance(fb, heads):
    """Same in the real model (uniform pattern written into the attention probabilities)."""
    model = fb.model
    res = {}
    for m, k in heads:
        a = model.bert.encoder.layer[m].attention.self
        store = {}

        def probs(out, k=k):
            store['fired'] = True
            new = out.clone(); new[:, k] = 1. / out.shape[-1]; return new

        def cap(out):
            store['z'] = fb.saes[fb.L - 1].encode(out); return out
        from .sae_hooks import attention_module
        with torch.no_grad():
            h1 = a.dropout.register_forward_hook(lambda mod, i, o: probs(o))
            h2 = attention_module(model, fb.L - 1).register_forward_hook(lambda mod, i, o: cap(o))
            try:
                changed = _root_metric(fb, model(**fb.batch).logits, store['z'])
            finally:
                h1.remove(); h2.remove()
        if not store.get('fired'):
            raise RuntimeError('attention.self.dropout was not called: eager attention with the dropout module expected')
        res[f'L{m}.head{k}'] = changed - float(fb.root)
    return res


def qk_feature_attribution(fb, m, k, top=10):
    """First-order: which upstream nodes move head (m, k)'s attention pattern in a direction
    that changes the root.  G_P = d root / d P_mk (frozen chain); contribution of a source s =
    a_s <d_s, d <G_P, softmax(q k^T)> / d h_{m-1}[q]>."""
    a = fb.model.bert.encoder.layer[m].attention.self
    dk = a.attention_head_size
    Pk = fb.P[m][k].detach().clone().requires_grad_(True)
    P = torch.cat([fb.P[m][:k], Pk[None], fb.P[m][k + 1:]])
    GP = torch.autograd.grad(fb.chain_to_root(m, _state(fb, m), {m: P}), Pk)[0].detach()
    state = _state(fb, m).detach().clone().requires_grad_(True)
    x = state if m == 0 else fb.mlp_block(m - 1, state)
    q = a.query(x)[:, k * dk:(k + 1) * dk]; kk = a.key(x)[:, k * dk:(k + 1) * dk]
    live = torch.softmax(q @ kk.T / math.sqrt(dk), -1)
    gq = torch.autograd.grad((GP * live).sum(), state)[0].detach()
    rows = []
    with torch.no_grad():
        if m == 0:
            vals = (gq * fb.x0).sum(-1)
            rows = [{'kind': 'token', 'position': q_, 'qk_contribution': float(vals[q_])} for q_ in range(fb.T)]
        else:
            pos, feat, act = fb.feats[m - 1]
            fv = act * (gq[pos] * fb.parts[m - 1]['D'][:, feat].T).sum(-1)
            rows = [{'kind': 'feature', 'layer': m - 1, 'position': int(p), 'feature_id': int(f), 'activation': float(a_),
                     'qk_contribution': float(v)} for p, f, a_, v in zip(pos.tolist(), feat.tolist(), act.tolist(), fv.tolist())]
            ev = (gq * fb.e[m - 1]).sum(-1)
            rows += [{'kind': 'error', 'layer': m - 1, 'position': q_, 'qk_contribution': float(ev[q_])} for q_ in range(fb.T)]
    tot = sum(abs(r['qk_contribution']) for r in rows)
    err = sum(abs(r['qk_contribution']) for r in rows if r['kind'] == 'error')
    rows.sort(key=lambda r: -abs(r['qk_contribution']))
    return {'layer': m, 'head': k, 'pattern_gradient_norm': float(GP.norm()), 'top': rows[:top],
            'error_share': err / tot if tot > 0 else None, 'semantics': 'first order (softmax linearised); frozen elsewhere'}


# ====================================================================================
# inactive concepts (Circuit-Tracing limitation: why did a feature NOT fire?)
# ====================================================================================
def inactive_explanations(fb, feature_ids, layer=None, position=0, top=8):
    layer = fb.L - 1 if layer is None else layer
    z, pre = fb.z[layer][position], fb.pre[layer][position]
    k = fb.parts[layer]['topk']
    thr = float(pre.topk(k).values[-1]) if k else 0.
    ids = [int(f) for f in feature_ids if not float(z[int(f)]) > 0]
    if not ids:
        return []
    pos = torch.full((len(ids),), position, dtype=torch.long, device=fb.x0.device)
    feat = torch.tensor(ids, device=fb.x0.device)
    blocks = []
    for G in target_gradients(fb, layer, pos, feat):
        with torch.no_grad():
            blocks.append(_source_edges(fb, layer, G))
    W = torch.cat(blocks)
    b = bias_terms(fb, layer, pos, feat)
    m = 0 if layer == 0 else len(fb.feats[layer - 1][0])

    def name(j):
        if layer == 0:
            return {'kind': 'token', 'position': j}
        if j < m:
            return {'kind': 'feature', 'layer': layer - 1, 'position': int(fb.feats[layer - 1][0][j]),
                    'feature_id': int(fb.feats[layer - 1][1][j]), 'activation': float(fb.feats[layer - 1][2][j])}
        return {'kind': 'error', 'layer': layer - 1, 'position': j - m}
    out = []
    for i, f in enumerate(ids):
        row = W[i]; order = row.argsort()
        out.append({'feature_id': f, 'layer': layer, 'position': position, 'preactivation': float(pre[f]), 'topk_threshold': thr,
                    'gap_to_fire': thr - float(pre[f]), 'residual': abs(float(pre[f]) - float(row.sum()) - float(b[i])),
                    'error_share': float(row[m:].abs().sum() / row.abs().sum().clamp_min(1e-30)) if layer > 0 else 0.,
                    'most_suppressing': [name(j) | {'edge': float(row[j])} for j in order[:top].tolist()],
                    'most_supporting': [name(j) | {'edge': float(row[j])} for j in order.flip(0)[:top].tolist()]})
    return out


# ====================================================================================
# SFC faithfulness / completeness of feature circuits (real model, mean ablation)
# ====================================================================================
def masked_root(fb, layers, keep_feat, keep_err, refs, both=False, modules=None):
    """Real forward; on each layer in `layers`: z = E(h), e = h - D(z); coordinates not kept take
    their position-matched mean (refs[l] = (z_ref [T,F], e_ref [T,d])); output D(z') + e'.
    Mirrors feature-circuits ablation.run_with_ablations, with position-specific masks.

    modules (optional, module nodes of adaptive_circuit.py; None = unchanged behaviour):
      {'head': {m: (keep [H, T] bool, ref_context [T, H*dk])},   head k at query q not kept: its
                                                                 context slice (hence its output) -> mean
       'mlp':  {l: (keep [T] bool, ref [T, d])}}                MLP output row not kept -> mean"""
    from .sae_hooks import attention_module, output_hook
    model, saes, last = fb.model, fb.saes, fb.L - 1
    store = {}
    modules = modules or {}

    def head_fn(keep, ref):
        dk = ref.shape[-1] // keep.shape[0]
        full = keep.t().repeat_interleave(dk, dim=1)                 # [T, H*dk]

        def fn(out):
            return (torch.where(full, out[0][0], ref)[None],) + tuple(out[1:])
        return fn

    def mlp_fn(keep, ref):
        return lambda out: torch.where(keep[:, None], out[0], ref)[None]

    def hook(l):
        def fn(out):
            new = out
            if l in layers:
                z = saes[l].encode(out)[0]
                e = out[0] - saes[l].decode(z)
                zr, er = refs[l]
                z2 = torch.where(keep_feat[l], z, zr)
                e2 = torch.where(keep_err[l][:, None], e, er)
                new = (saes[l].decode(z2) + e2)[None]
                if l == last:
                    store['z'] = z2[None]
            if l == last and 'z' not in store:
                store['z'] = saes[last].encode(new)
            return new
        return fn
    with torch.no_grad(), contextlib.ExitStack() as stack:
        for l in sorted(set(layers) | {last}):
            stack.enter_context(output_hook(attention_module(model, l), hook(l)))
        for m, (keep, ref) in modules.get('head', {}).items():
            stack.enter_context(output_hook(model.bert.encoder.layer[m].attention.self, head_fn(keep, ref)))
        for l, (keep, ref) in modules.get('mlp', {}).items():
            stack.enter_context(output_hook(model.bert.encoder.layer[l].output.dense, mlp_fn(keep, ref)))
        v = _metrics(fb, model(**fb.batch).logits, store['z'])
        return v if both else (v['margin'] if fb.concepts is None else v['concept'])


def feature_mask(fb, layers, chosen):
    """chosen[l]: iterable of (pos, feat) (position-specific) or of feature ids (int; kept at
    every position, as the official feature-circuits masks do); returns {l: bool [T, F]}."""
    out = {}
    for l in layers:
        m = torch.zeros(fb.T, fb.z[l].shape[1], dtype=torch.bool, device=fb.x0.device)
        for item in chosen.get(l, []):
            if isinstance(item, (tuple, list)):
                m[int(item[0]), int(item[1])] = True
            else:
                m[:, int(item)] = True
        out[l] = m
    return out


def span_layers(fb, s):
    """SAE layers masked in a cross-layer span starting at s.  Concept root: s..L-2 (the read-out
    layer L-1 is never masked, so every condition recomputes the concepts from the real model);
    margin root: s..L-1.

    Why: the concept metric reads z_c at layer L-1.  Masking that layer too would set the concepts
    to their means in the empty / complement conditions (C == 0 trivially) and make F compare a mean
    read-out with a recomputed one, which is meaningless."""
    end = fb.L - 2 if fb.concepts is not None else fb.L - 1
    if s > end:
        raise ValueError(f'span start {s} beyond last maskable layer {end}')
    return list(range(s, end + 1))


def circuit_conditions(fb, layers, chosen, refs, error_mode='default'):
    """m(M), m(empty), m(C), m(M \\ C) for one circuit (SFC protocol)."""
    T = fb.T
    allf = {l: torch.ones(T, fb.z[l].shape[1], dtype=torch.bool, device=fb.x0.device) for l in layers}
    nof = {l: torch.zeros_like(v) for l, v in allf.items()}
    alle = {l: torch.ones(T, dtype=torch.bool, device=fb.x0.device) for l in layers}
    noe = {l: torch.zeros_like(v) for l, v in alle.items()}
    C = feature_mask(fb, layers, chosen)
    comp = {l: ~C[l] for l in layers}
    errC = alle if error_mode == 'keep' else noe
    errComp = noe if error_mode == 'keep' else alle
    full = {'margin': fb.margin, 'concept': None if fb.concepts is None else float(fb.root)}
    return {'full': full, 'empty': masked_root(fb, layers, nof, noe, refs, True),
            'circuit': masked_root(fb, layers, C, errC, refs, True), 'complement': masked_root(fb, layers, comp, errComp, refs, True)}


def references_for(fb, reference, tokenizer, max_length, layers):
    """Position/role means of figure3.make_reference for this input: CLS -> 0, content -> its
    position, SEP -> max_length - 1 (exactly bert_figure3_validation.roles_for)."""
    ids = fb.batch['input_ids'][0]
    roles = torch.arange(fb.T)
    roles[ids.cpu() == tokenizer.cls_token_id] = 0
    roles[ids.cpu() == tokenizer.sep_token_id] = max_length - 1
    dev = fb.x0.device
    return {l: (reference['layers'][l]['z'][roles].to(dev), reference['layers'][l]['error'][roles].to(dev)) for l in layers}


def sfc_scores(records, key='margin'):
    """Figure-3 normalisation on sample means (figure3.aggregate): F = (m(C)-m(0))/(m(M)-m(0)),
    C = (m(M\\C)-m(0))/(m(M)-m(0))."""
    import numpy as np
    rec = [r for r in records if r['full'][key] is not None]
    if not rec:
        return {'n': 0, 'faithfulness': None, 'completeness': None}
    mean = {c: float(np.mean([r[c][key] for r in rec])) for c in ('full', 'empty', 'circuit', 'complement')}
    den = mean['full'] - mean['empty']
    unstable = abs(den) < max(1e-6, 1e-4 * max(1, abs(mean['full']), abs(mean['empty'])))
    out = {'n': len(rec), 'denominator': den, 'denominator_unstable': unstable, **{f'm_{k}': v for k, v in mean.items()}}
    out['faithfulness'] = None if unstable else (mean['circuit'] - mean['empty']) / den
    out['completeness'] = None if unstable else (mean['complement'] - mean['empty']) / den
    return out


# ====================================================================================
# export
# ====================================================================================
def node_table(g, fb, infl, keep, tokens, effects=None):
    nodes = [{'id': 'ROOT', 'kind': 'root', 'value': g.out_value, 'root': 'concept' if fb.concepts is not None else 'margin'}]
    for q in range(g.T):
        nodes.append({'id': f'E{q}', 'kind': 'token', 'position': q, 'token': tokens[q], 'influence': float(infl['embedding'][q]),
                      'graph_effect': None if effects is None else float(effects['embedding'][q])})
    for l in range(g.L):
        pos, feat, act = fb.feats[l]
        for i in keep[l].nonzero().squeeze(1).tolist():
            nodes.append({'id': f'F{l}_{int(pos[i])}_{int(feat[i])}', 'kind': 'feature', 'layer': l, 'position': int(pos[i]),
                          'token': tokens[int(pos[i])], 'feature_id': int(feat[i]), 'activation': float(act[i]),
                          'influence': float(infl['feature'][l][i]),
                          'graph_effect': None if effects is None else float(effects['feature'][l][i])})
        for q in range(g.T):
            nodes.append({'id': f'R{l}_{q}', 'kind': 'error', 'layer': l, 'position': q, 'influence': float(infl['error'][l][q])})
    return nodes


def edge_id(g, fb, l_target, s):
    if l_target == 0:
        return f'E{s}'
    l = g.L - 1 if l_target == 'out' else l_target - 1
    m = g.n_feat[l]
    return f'F{l}_{int(fb.feats[l][0][s])}_{int(fb.feats[l][1][s])}' if s < m else f'R{l}_{s - m}'


def edge_table(g, fb, kept_edges, routes=None):
    rows = []
    for i, (sc, l, t, s, w) in enumerate(kept_edges):
        tid = 'ROOT' if l == 'out' else f'F{l}_{int(fb.feats[l][0][t])}_{int(fb.feats[l][1][t])}'
        r = {'source': edge_id(g, fb, l, s), 'target': tid, 'weight': w, 'score': sc}
        if routes is not None and i in routes:
            r['routes'] = {k: v for k, v in routes[i].items() if v != 0}
        rows.append(r)
    return rows
