"""Concept-guided adaptive (lazy) backward tracing on the explicit Module-Aware graph.

Stage 2 of the research plan.  The node-set experiment showed that choosing an
independent Top-K per layer by output effect does not reconstruct the Layer-11
concepts once the circuit starts below Layer 11.  Here the circuit is grown
BACKWARDS from the concepts instead, one operator at a time, so only what
actually feeds the concepts is expanded.

Metric.  M_C = sum_c w_c z_c over the active Layer-11 concept coordinates at the
target position (default CLS); w_c defaults to the clean margin gradient
dM/dz_c, so M_C is the first-order concept-mediated margin.

Edges.  Same semantics as ``bert_module_attribution.direct_edges`` (reference =
the configured reference state, exact local patch of the source slice with
co-parents clean, projected on the clean downstream gradient of the metric),
only the metric is M_C:

    a(u->v) = < dM_C/dv (clean),  f_v(u <- r_u) - f_v(clean) >

For operators affine in the patched parent this equals the first-order value.
Every nonlinear operator of the graph (LayerNorm, GELU, softmax, SAE encoder /
error, tanh) has one parent and is slice-local, so all its source slices are
patched in ONE evaluation; that is exactly the per-slice patch because no
output slice reads another input slice.  ``tests/test_adaptive_tracing.py``
checks the values against ``direct_edges`` edge by edge.

Influence (as in circuit-tracer pruning).  With normalised weights
A(u->v) = |a(u->v)| / sum_u' |a(u'->v)| over ALL structural sources u' of v,

    I(seed c) = |w_c (r_c - z_c)| / sum_c' |w_c' (r_c' - z_c')|
    I(u)      = sum_v I(v) A(u->v)

Each unit of influence is split among the parents, never duplicated, so in the
exhaustive mode the mass reaching the boundary plus the "dead" mass (targets
whose incoming edges are all exactly zero) equals 1.

Lazy expansion.  Operators are visited in reverse topological order.  When a
site is reached all its consumers have been processed, so its influence is
complete; it is truncated (smallest set covering ``tau`` of the arriving mass,
capped) and only the kept slices are expanded further.  Feature sites are
handled densely over the whole dictionary (49,152 coordinates per position) -
features are materialised as explicit nodes only if they survive truncation.
The truncated mass is logged per site ("rest"); edges from pruned sources to
kept targets are aggregated into one rest edge per (target, parent site).

``qk_mode='frozen'`` treats attention patterns as constants (only the OV path
through V is traced); ``'native'`` also traces Q/K through the softmax.

Exhaustive mode (tau = 1, no caps, no influence floor) is the gold standard the
adaptive trace is compared with.
"""
from collections import defaultdict
from dataclasses import dataclass, asdict
import time
import torch
from .bert_module_graph import MODULE_TYPE, NODE_ROLE
from .bert_module_attribution import select, edge_category

LOCAL_NONLINEAR = ('layernorm', 'mlp_gelu', 'feature', 'error', 'attention_probability', 'pooler')
CROSS = (('attention_scores', 'k'), ('attention_head', 'v'))


@dataclass
class TraceConfig:
    tau_site: float = .98          # mass kept at every non-feature site
    tau_feat: float = .9           # mass kept at every SAE feature site
    k_site: object = 64            # max slices kept per non-feature site (None = no cap)
    k_feat: object = 8             # max features kept per position
    k_feat_site: object = 96       # max features kept per feature site (all positions)
    min_influence: float = 1e-4    # absolute floor (seed mass = 1)
    qk_mode: str = 'native'        # 'native' | 'frozen'
    exhaustive: bool = False

    @classmethod
    def gold(cls, qk_mode='native'):
        return cls(tau_site=1., tau_feat=1., k_site=None, k_feat=None, k_feat_site=None,
                   min_influence=0., qk_mode=qk_mode, exhaustive=True)

    def as_dict(self):
        return asdict(self)

    def label(self):
        if self.exhaustive:
            return f'exhaustive_{self.qk_mode}'
        return f'{self.qk_mode}_tf{self.tau_feat:g}_ts{self.tau_site:g}_kf{self.k_feat}_ks{self.k_site}'


# ----------------------------------------------------------------------------
# grids: one entry per explicit slice of a site
# ----------------------------------------------------------------------------
def grid_shape(op, value):
    if op.layout == 'global':
        return (1,)
    if op.layout in ('head', 'feature'):
        return (int(value.shape[1]), int(value.shape[2]))
    return (int(value.shape[1]),)


def slice_sums(C, layout):
    """Sum an elementwise contribution tensor within every slice of its site."""
    if layout == 'global':
        return C.reshape(1, -1).sum(-1)
    if layout == 'feature':
        return C[0]
    return C[0].sum(-1)            # position [T]  or  head [H, T]


def node_for(sample, op, idx):
    """Node dict for grid index ``idx`` of ``op``; ids identical to ``make_nodes``."""
    idx = [int(i) for i in idx]
    h = p = f = None
    kind = op.kind
    if op.layout == 'feature':
        p, f = idx; kind = 'feature'
    elif op.layout == 'head':
        h, p = idx
    elif op.layout == 'position':
        p = idx[0]
    return {'node_id': f'{sample}|{op.name}|p{p}|h{h}|{kind}|f{f}', 'sample_id': sample, 'site': op.name,
            'layer': op.layer, 'position': p, 'head_id': h, 'feature_id': f, 'node_type': kind,
            'module_type': MODULE_TYPE[kind], 'node_role': NODE_ROLE.get(kind, 'activation'),
            'module_name': op.module_name, 'layout': op.layout, 'excluded_feature_ids': [],
            'branch_id': 'skip' if op.kind == 'residual_skip' else 'main' if op.kind in ('attention_projection', 'mlp_output') else None}


def source_mask(op, parent, src_layout, shape, tgt_layout, tidx, device):
    """Boolean grid over the parent's slices: structural sources of target ``tidx``.

    Mirrors ``bert_module_attribution.depends`` exactly (checked in the tests)."""
    if src_layout == 'global':
        return torch.ones(shape, dtype=torch.bool, device=device)
    T = shape[1] if src_layout == 'head' else shape[0]
    pos = torch.arange(T, device=device)
    if tgt_layout == 'global':
        pmask = pos == 0
        head_t = None
    else:
        head_t = int(tidx[0]) if tgt_layout == 'head' else None
        p_t = int(tidx[1]) if tgt_layout == 'head' else int(tidx[0])      # head (h, p); feature (p, f); position (p,)
        pmask = torch.ones(T, dtype=torch.bool, device=device) if (op.kind, parent.split('.')[-1]) in CROSS else pos == p_t
    if src_layout == 'head':
        hmask = torch.ones(shape[0], dtype=torch.bool, device=device)
        if head_t is not None:
            hmask = torch.arange(shape[0], device=device) == head_t
        return hmask[:, None] & pmask[None, :]
    if src_layout == 'feature':
        return pmask[:, None].expand(shape).clone()
    return pmask


def _matching_source(src_layout, tgt_layout, tidx):
    """Single structural source of a target of a slice-local single-parent operator."""
    if src_layout == 'global':
        return (0,)
    p = int(tidx[1]) if tgt_layout == 'head' else int(tidx[0])
    if src_layout == 'head':
        return (int(tidx[0]), p)
    return (p,)


def _to_cpu(blocks):
    return [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in b.items()} for b in blocks]


class Cost:
    def __init__(self):
        self.local_backward = 0; self.patch_forward = 0; self.jvp = 0
        self.edges_evaluated = 0; self.edges_nonzero = 0; self.targets = 0
        self.seconds = 0.; self.seconds_by_layer = defaultdict(float)

    def as_dict(self):
        d = {k: v for k, v in vars(self).items() if k != 'seconds_by_layer'}
        d['seconds_by_layer'] = {str(k): v for k, v in sorted(self.seconds_by_layer.items(), key=lambda x: (x[0] is None, x[0] or 0))}
        return d


# ----------------------------------------------------------------------------
# metric
# ----------------------------------------------------------------------------
def concept_metric(values, concepts, layer, position=0):
    site = values[f'L{layer}.features']
    return sum(float(c['weight']) * site[0, position, int(c['feature_id'])] for c in concepts)


def metric_gradients(values, scalar):
    names = list(values)
    grads = torch.autograd.grad(scalar, [values[n] for n in names], retain_graph=True, allow_unused=True)
    return {n: torch.zeros_like(values[n]) if g is None else g.detach() for n, g in zip(names, grads)}


def select_concepts(values, margin_grads, reference, feature_ids, layer, position=0, weighting='grad', graph=None, top=None):
    """Active target coordinates and their metric weights.

    grad    : w = dM/dz_c (clean)  -> M_C is the first-order concept-mediated margin
    secant  : w = (M(z_c <- r_c) - M) / (r_c - z_c), measured by a full replacement
    uniform : w = 1
    Inactive coordinates (z = 0) have no upstream circuit and are excluded."""
    site = f'L{layer}.features'
    z = values[site].detach()[0, position]; r = reference[site][0, position]
    g = margin_grads[site][0, position]
    out = []
    for f in feature_ids:
        f = int(f)
        if not z[f] > 0:
            continue
        rec = {'feature_id': f, 'layer': layer, 'position': position, 'activation': float(z[f]),
               'reference': float(r[f]), 'margin_gradient': float(g[f])}
        if weighting == 'grad':
            rec['weight'] = float(g[f])
        elif weighting == 'uniform':
            rec['weight'] = 1.
        elif weighting == 'secant':
            if graph is None:
                raise ValueError('secant weighting needs the graph')
            def patch(x, f=f):
                y = x.detach().clone(); y[0, position, f] = r[f]; return y
            changed = graph.run({site: patch}, grad=False)
            delta = float(changed['margin']) - float(values['margin'])
            rec['measured_patch_effect'] = delta
            d = float(r[f] - z[f])
            rec['weight'] = delta / d if abs(d) > 1e-12 else 0.
        else:
            raise ValueError(weighting)
        rec['seed_ie'] = rec['weight'] * float(r[f] - z[f])
        out.append(rec)
    out.sort(key=lambda c: -abs(c['seed_ie']))
    return out[:top] if top else out


# ----------------------------------------------------------------------------
# incoming edges of one operator, for a set of kept targets
# ----------------------------------------------------------------------------
def _incoming(graph, op, tidx, values, grads, reference, qk_mode, cost):
    """Edge blocks into the kept targets ``tidx`` ([n, k] grid indices) of ``op``.

    Block: parent, tgt [m] (row in tidx), src [m, k'] (parent grid index),
    exact [m], first [m] (None if unavailable).  Exactly-zero edges are dropped
    (they carry no influence) but counted in ``cost.edges_evaluated``."""
    device = values[op.name].device
    parents = [p for p in op.parents
               if not (qk_mode == 'frozen' and op.kind == 'attention_head' and p.split('.')[-1] == 'probabilities')]
    tidx = tidx.to(device)
    n = int(tidx.shape[0])
    cost.targets += n
    gout = grads[op.name]
    X = {p: values[p].detach() for p in op.parents}
    blocks = []

    if op.kind == 'feature':                                   # SAE encoder: dense over the dictionary
        p = op.parents[0]
        with torch.no_grad():
            d_out = op.function(reference[p]) - values[op.name].detach()
        cost.patch_forward += 1
        try:
            _, jv = torch.autograd.functional.jvp(op.function, X[p], reference[p] - X[p])
            cost.jvp += 1
        except Exception:          # first order is a diagnostic only
            jv = None
        P, F = tidx[:, 0], tidx[:, 1]
        g = gout[0]
        exact = (g * d_out[0])[P, F]
        first = None if jv is None else (g * jv[0])[P, F]
        cost.edges_evaluated += n
        keep = exact != 0
        blocks.append({'parent': p, 'tgt': torch.arange(n, device=device)[keep], 'src': P[keep][:, None],
                       'exact': exact[keep], 'first': None if first is None else first[keep]})
        return _to_cpu(blocks)

    tnodes = [node_for('', op, i) for i in tidx.tolist()]
    weights = [select(gout, t) for t in tnodes]
    sensitive = [bool(torch.any(w != 0)) for w in weights]

    if not op.linear:                                          # slice-local nonlinear, single parent
        if len(op.parents) != 1 or op.kind not in LOCAL_NONLINEAR:
            raise NotImplementedError(f'non-local nonlinear operator {op.name}')
        p = op.parents[0]
        src_layout = graph.by_name[p].layout
        with torch.no_grad():
            d_out = op.function(reference[p]) - values[op.name].detach()
        cost.patch_forward += 1
        try:
            _, jv = torch.autograd.functional.jvp(op.function, X[p], reference[p] - X[p])
            cost.jvp += 1
        except Exception:
            jv = None
        rows, srcs, ex, fo = [], [], [], []
        for i, (t, w) in enumerate(zip(tnodes, weights)):
            cost.edges_evaluated += 1
            if not sensitive[i]:
                continue
            e = float((select(d_out, t) * w).sum())
            if e == 0:
                continue
            rows.append(i); srcs.append(_matching_source(src_layout, op.layout, tidx[i].tolist())); ex.append(e)
            fo.append(None if jv is None else float((select(jv, t) * w).sum()))
        if rows:
            blocks.append({'parent': p, 'tgt': torch.tensor(rows, device=device), 'src': torch.tensor(srcs, device=device),
                           'exact': torch.tensor(ex, dtype=torch.float32, device=device),
                           'first': None if jv is None else torch.tensor(fo, dtype=torch.float32, device=device)})
        return _to_cpu(blocks)

    # linear in each parent: first order == exact local patch
    leaves = [X[p].clone().requires_grad_(True) for p in op.parents]
    out = op.function(*leaves)
    meta = {}
    batched = True
    for p in parents:
        pop = graph.by_name[p]
        shape = grid_shape(pop, values[p])
        mask = lambda i, p=p, pop=pop, shape=shape: source_mask(op, p, pop.layout, shape, op.layout, tidx[i].tolist(), device)
        meta[p] = (pop.layout, shape, mask)
        # batching one backward over all targets is exact iff no source slice feeds two targets
        count = None
        for i in range(n):
            m = mask(i)
            m = m[:, 0] if pop.layout == 'feature' else m       # feature masks are whole rows
            count = m.long() if count is None else count + m.long()
        if count is not None and bool((count > 1).any()):
            batched = False
    live = [i for i in range(n) if sensitive[i]]

    def contributions(vjps):
        return {p: slice_sums(vjps[op.parents.index(p)] * (reference[p] - X[p]), meta[p][0])
                for p in parents if vjps[op.parents.index(p)] is not None}

    sums = {}
    if live and batched:
        scalar = sum((select(out, tnodes[i]) * weights[i]).sum() for i in live)
        vjps = torch.autograd.grad(scalar, leaves, allow_unused=True)
        cost.local_backward += 1
        shared = contributions(vjps)
        sums = {i: shared for i in live}
    elif live:
        for i in live:
            vjps = torch.autograd.grad((select(out, tnodes[i]) * weights[i]).sum(), leaves, retain_graph=True, allow_unused=True)
            cost.local_backward += 1
            sums[i] = contributions(vjps)
    for p in parents:
        layout, shape, mask = meta[p]
        tg, sr, ex = [], [], []
        for i in range(n):
            m = mask(i)
            cost.edges_evaluated += int(m.sum())
            if i not in sums or p not in sums[i]:
                continue
            vals = sums[i][p][m]
            idx = m.nonzero()
            nz = vals != 0
            if not bool(nz.any()):
                continue
            tg.append(torch.full((int(nz.sum()),), i, device=device, dtype=torch.long))
            sr.append(idx[nz]); ex.append(vals[nz])
        if tg:
            e = torch.cat(ex)
            blocks.append({'parent': p, 'tgt': torch.cat(tg), 'src': torch.cat(sr), 'exact': e, 'first': e})
    return _to_cpu(blocks)


# ----------------------------------------------------------------------------
# truncation
# ----------------------------------------------------------------------------
def _truncate(grid, layout, cfg):
    flat = grid.flatten()
    nz = (flat > 0).nonzero().squeeze(1)
    if nz.numel() == 0:
        return torch.zeros((0, grid.dim()), dtype=torch.long, device=grid.device)
    vals = flat[nz]
    order = vals.argsort(descending=True)
    chosen = nz[order]
    feature = layout == 'feature'
    tau = cfg.tau_feat if feature else cfg.tau_site
    if not cfg.exhaustive:
        if tau < 1:
            csum = vals[order].cumsum(0)
            need = int((csum < tau * float(vals.sum())).sum()) + 1
            chosen = chosen[:min(need, chosen.numel())]
        if cfg.min_influence > 0:
            chosen = chosen[flat[chosen] >= cfg.min_influence]
        if feature and cfg.k_feat is not None:
            F = grid.shape[1]
            counts = defaultdict(int); keep = []
            for c in chosen.tolist():
                p = c // F
                if counts[p] < cfg.k_feat:
                    counts[p] += 1; keep.append(c)
            chosen = torch.tensor(keep, dtype=torch.long, device=grid.device)
        cap = cfg.k_feat_site if feature else cfg.k_site
        if cap is not None:
            chosen = chosen[:cap]
    if grid.dim() == 1:
        return chosen[:, None]
    B = grid.shape[1]
    return torch.stack([chosen // B, chosen % B], 1)


# ----------------------------------------------------------------------------
# the trace
# ----------------------------------------------------------------------------
def trace(graph, values, reference, metric_grads, concepts, cfg, sample='', position=0):
    """Backward expansion from the concept coordinates; returns a plain dict."""
    started = time.perf_counter()
    cost = Cost()
    last = graph.last
    seed_site = f'L{last}.features'
    device = torch.device('cpu')          # influence bookkeeping: CPU, float64, deterministic accumulation
    order = {op.name: i for i, op in enumerate(graph.operations)}
    shapes = {op.name: grid_shape(op, values[op.name]) for op in graph.operations}
    infl = {}
    seed = torch.zeros(shapes[seed_site], dtype=torch.float64, device=device)
    total = sum(abs(c['seed_ie']) for c in concepts)
    if not concepts or total == 0:
        raise ValueError('no active concept with a nonzero seed attribution')
    for c in concepts:
        seed[position, int(c['feature_id'])] += abs(c['seed_ie']) / total
    infl[seed_site] = seed
    kept, kept_mass, sites, store, finals, rest = {}, {}, {}, defaultdict(list), [], []
    dead = 0.
    for i in range(order[seed_site], -1, -1):
        op = graph.operations[i]
        if op.name not in infl:
            continue
        t0 = time.perf_counter()
        grid = infl[op.name]
        arrived = float(grid.sum())
        if op.name == seed_site:
            nzs = (grid > 0).nonzero()
            tidx = nzs[grid[nzs[:, 0], nzs[:, 1]].argsort(descending=True)]
        else:
            tidx = _truncate(grid, op.layout, cfg)
        tinf = grid[tuple(tidx.t())] if tidx.numel() else torch.zeros(0, dtype=torch.float64, device=device)
        kept[op.name] = tidx
        kept_mass[op.name] = tinf
        sites[op.name] = {'layer': op.layer, 'kind': op.kind, 'layout': op.layout, 'grid_shape': list(shapes[op.name]),
                          'arrived': arrived, 'kept': float(tinf.sum()), 'dropped': arrived - float(tinf.sum()),
                          'candidates': int((grid > 0).sum()), 'kept_slices': int(tidx.shape[0])}
        # finalise the edges whose SOURCE is this site (all its consumers are done)
        kmask = torch.zeros(shapes[op.name], dtype=torch.bool, device=device)
        if tidx.numel():
            kmask[tuple(tidx.t())] = True
        for b in store.pop(op.name, []):
            ks = kmask[tuple(b['src'].t())]
            b['source_kept'] = ks
            finals.append(b)
            if bool((~ks).any()):
                drop = ~ks
                agg = defaultdict(lambda: [0., 0., 0., 0])
                for t, e, c in zip(b['tgt_grid'][drop].tolist(), b['exact'][drop].tolist(), b['influence'][drop].tolist()):
                    a = agg[tuple(t)]; a[0] += e; a[1] += abs(e); a[2] += c; a[3] += 1
                for t, (s, ab, c, k) in agg.items():
                    rest.append({'source_site': op.name, 'target_site': b['target_site'], 'target_index': list(t),
                                 'exact_sum': s, 'abs_sum': ab, 'influence': c, 'pruned_sources': k})
        if op.parents and tidx.numel():
            blocks = _incoming(graph, op, tidx, values, metric_grads, reference, cfg.qk_mode, cost)
            denom = torch.zeros(tidx.shape[0], dtype=torch.float64, device=device)
            for b in blocks:
                denom.scatter_add_(0, b['tgt'], b['exact'].abs().double())
            dead += float(tinf[denom == 0].sum())
            for b in blocks:
                cost.edges_nonzero += int(b['exact'].numel())
                A = b['exact'].abs().double() / denom[b['tgt']]
                contrib = tinf[b['tgt']] * A
                p = b['parent']
                if p not in infl:
                    infl[p] = torch.zeros(shapes[p], dtype=torch.float64, device=device)
                infl[p].index_put_(tuple(b['src'].t()), contrib, accumulate=True)
                b.update(target_site=op.name, tgt_grid=tidx[b['tgt']], weight=A, influence=contrib)
                store[p].append(b)
        cost.seconds_by_layer[op.layer] += time.perf_counter() - t0
    assert not store, f'unfinalised edge blocks: {list(store)}'
    cost.seconds = time.perf_counter() - started
    boundary = sites.get('boundary', {}).get('arrived', 0.)
    return {'config': cfg.as_dict(), 'label': cfg.label(), 'sample_id': sample, 'seed_site': seed_site,
            'first_layer': graph.first, 'last_layer': last, 'position': position, 'concepts': concepts,
            'sites': sites, 'kept': kept, 'kept_influence': kept_mass, 'influence': infl, 'blocks': finals,
            'rest_edges': rest, 'dead_influence': dead, 'boundary_influence': boundary,
            'conservation_residual': (1. - boundary - dead) if cfg.exhaustive else None, 'cost': cost.as_dict()}


# ----------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------
def circuit_records(result, graph, values, metric_grads, reference, include_rest=True):
    """Kept nodes and kept->kept edges as JSON-ready records (node ids as make_nodes)."""
    sample = result['sample_id']
    nodes = []
    for site, tidx in result['kept'].items():
        if not tidx.numel():
            continue
        op = graph.by_name[site]
        x = values[site].detach(); r = reference[site]; g = metric_grads[site]
        at = tuple(tidx.t().to(x.device))
        ie = slice_sums(g * (r - x), op.layout)[at].cpu()
        act = slice_sums(x * x, op.layout)[at].sqrt().cpu()
        for k, (idx, inf) in enumerate(zip(tidx.tolist(), result['kept_influence'][site].tolist())):
            n = node_for(sample, op, idx)
            n.update(influence=inf, attribution_value=float(ie[k]), activation_norm=float(act[k]),
                     attribution_method='first-order <dM_C/du, r_u - u> (concept metric)')
            nodes.append(n)
    edges = []
    for b in result['blocks']:
        sop, top = graph.by_name[b['parent']], graph.by_name[b['target_site']]
        src, tgt, exl = b['src'].tolist(), b['tgt_grid'].tolist(), b['exact'].tolist()
        fol = None if b['first'] is None else b['first'].tolist()
        wl, il = b['weight'].tolist(), b['influence'].tolist()
        for j in b['source_kept'].nonzero().squeeze(1).tolist():
            s = node_for(sample, sop, src[j]); t = node_for(sample, top, tgt[j])
            ex = exl[j]; fo = None if fol is None else fol[j]
            edges.append({'edge_id': f'e{len(edges):06d}', 'sample_id': sample,
                          'source_node_id': s['node_id'], 'target_node_id': t['node_id'],
                          'source_site': sop.name, 'target_site': top.name,
                          'source_layer': s['layer'], 'target_layer': t['layer'],
                          'source_position': s['position'], 'target_position': t['position'],
                          'source_head': s['head_id'], 'target_head': t['head_id'],
                          'source_type': s['node_type'], 'target_type': t['node_type'],
                          'source_feature': s['feature_id'], 'target_feature': t['feature_id'],
                          'edge_kind': f'{edge_category(s)}_to_{edge_category(t)}',
                          'edge_ie_signed': ex, 'edge_ie_abs': abs(ex), 'edge_ie_first_order': fo,
                          'linearization_gap': None if fo is None else ex - fo,
                          'operator_linear_in_parent': top.linear, 'normalized_weight': wl[j],
                          'edge_influence': il[j], 'metric': 'concept M_C',
                          'path_semantics': 'direct_dependency; other parent inputs detached clean leaves'})
    out = {'nodes': nodes, 'edges': edges}
    if include_rest:
        out['rest_edges'] = result['rest_edges']
    return out


def summary(result):
    """Small JSON summary (no tensors)."""
    s = result['sites']
    feat = {k: v for k, v in s.items() if v['kind'] == 'feature'}
    err = {k: v for k, v in s.items() if v['kind'] == 'error'}
    n_edges = sum(int(b['source_kept'].sum()) for b in result['blocks'])
    return {'label': result['label'], 'config': result['config'], 'first_layer': result['first_layer'],
            'concepts': [c['feature_id'] for c in result['concepts']],
            'kept_features': sum(v['kept_slices'] for k, v in feat.items() if k != result['seed_site']),
            'kept_features_by_layer': {str(v['layer']): v['kept_slices'] for k, v in feat.items() if k != result['seed_site']},
            'feature_mass_kept_by_layer': {str(v['layer']): v['kept'] for k, v in feat.items() if k != result['seed_site']},
            'feature_mass_arrived_by_layer': {str(v['layer']): v['arrived'] for k, v in feat.items() if k != result['seed_site']},
            'error_mass_by_layer': {str(v['layer']): v['arrived'] for v in err.values()},
            'kept_slices': sum(v['kept_slices'] for v in s.values()), 'kept_edges': n_edges,
            'rest_edges': len(result['rest_edges']), 'dead_influence': result['dead_influence'],
            'boundary_influence': result['boundary_influence'], 'conservation_residual': result['conservation_residual'],
            'cost': result['cost']}


# ----------------------------------------------------------------------------
# comparison with the exhaustive gold standard
# ----------------------------------------------------------------------------
def _edge_keys(result):
    keys = {}
    for b in result['blocks']:
        src, tgt, inf = b['src'].tolist(), b['tgt_grid'].tolist(), b['influence'].tolist()
        for j in b['source_kept'].nonzero().squeeze(1).tolist():
            keys[(b['parent'], tuple(src[j]), b['target_site'], tuple(tgt[j]))] = inf[j]
    return keys


def compare_to_gold(result, gold):
    """Influence / edge recall of an adaptive trace against the exhaustive one (same graph)."""
    assert result['first_layer'] == gold['first_layer'] and result['config']['qk_mode'] == gold['config']['qk_mode']
    per_site = {}
    fam = defaultdict(lambda: [0., 0.])
    for site, G in gold['influence'].items():
        tot = float(G.sum())
        if tot <= 0 or site == gold['seed_site']:
            continue
        tidx = result['kept'].get(site)
        got = float(G[tuple(tidx.t())].sum()) if tidx is not None and tidx.numel() else 0.
        info = gold['sites'][site]
        rec = {'layer': info['layer'], 'kind': info['kind'], 'gold_mass': tot, 'recalled_mass': got, 'recall': got / tot,
               'gold_slices': int((G > 0).sum()), 'adaptive_slices': 0 if tidx is None else int(tidx.shape[0])}
        if info['kind'] == 'feature' and tidx is not None and tidx.numel():
            k = int(tidx.shape[0])
            top = set(G.flatten().topk(min(k, int((G > 0).sum()))).indices.tolist())
            F = G.shape[1]
            mine = {int(p) * F + int(f) for p, f in tidx.tolist()}
            rec['top_k_jaccard'] = len(top & mine) / len(top | mine) if top | mine else None
        per_site[site] = rec
        key = 'feature' if info['kind'] == 'feature' else 'error' if info['kind'] == 'error' else 'module'
        fam[key][0] += tot; fam[key][1] += got
    gk = _edge_keys(gold); mk = _edge_keys(result)
    g_total = sum(gk.values())
    e_rec = sum(v for k, v in gk.items() if k in mk)
    gc, mc = gold['cost'], result['cost']
    ratio = lambda k: mc[k] / gc[k] if gc[k] else None
    return {'feature_layers': {str(v['layer']): v for k, v in per_site.items() if v['kind'] == 'feature'},
            'error_layers': {str(v['layer']): v for k, v in per_site.items() if v['kind'] == 'error'},
            'family_recall': {k: (v[1] / v[0] if v[0] else None) for k, v in fam.items()},
            'sites': per_site,
            'edge_influence_recall': e_rec / g_total if g_total else None,
            'gold_edges': len(gk), 'adaptive_edges': len(mk), 'edge_fraction': len(mk) / len(gk) if gk else None,
            'boundary_recall': result['boundary_influence'] / gold['boundary_influence'] if gold['boundary_influence'] else None,
            'cost_ratio': {k: ratio(k) for k in ['local_backward', 'patch_forward', 'edges_evaluated', 'targets', 'seconds']}}


# ----------------------------------------------------------------------------
# feature-node circuit faithfulness (SFC protocol, all SAE layers at once)
# ----------------------------------------------------------------------------
def keep_from_trace(result, layers):
    """{layer: {position: [feature ids]}} kept by the trace on the given layers."""
    out = {}
    for l in layers:
        tidx = result['kept'].get(f'L{l}.features')
        if tidx is None or not tidx.numel():
            continue
        d = defaultdict(list)
        for p, f in tidx.tolist():
            d[int(p)].append(int(f))
        out[l] = {p: sorted(v) for p, v in d.items()}
    return out


def errors_from_trace(result, layers):
    out = {}
    for l in layers:
        tidx = result['kept'].get(f'L{l}.error')
        out[l] = set() if tidx is None else {int(p) for (p,) in tidx.tolist()}
    return out


def run_feature_circuit(graph, values, reference, layers, keep, error_keep=None):
    """Every SAE coordinate of ``layers`` NOT in ``keep`` takes its reference value,
    simultaneously, and the change propagates through the whole model.  Errors stay
    as computed (SFC default) except on the layers that are keys of ``error_keep``:
    there only the listed positions keep their error, the others take the reference."""
    overrides = {}
    for l in layers:
        s = f'L{l}.features'
        x = values[s]
        patch = torch.ones(x.shape, dtype=torch.bool, device=x.device)
        for p, fs in keep.get(l, {}).items():
            if fs:
                patch[0, int(p), torch.as_tensor(list(fs), dtype=torch.long, device=x.device)] = False
        overrides[s] = lambda v, m=patch, r=reference[s]: torch.where(m, r, v)
        if error_keep is not None and l in error_keep:
            e = f'L{l}.error'
            pm = torch.ones(values[e].shape[:2], dtype=torch.bool, device=x.device)
            for p in error_keep.get(l, ()):
                pm[0, int(p)] = False
            overrides[e] = lambda v, m=pm[..., None], r=reference[e]: torch.where(m, r, v)
    return graph.run(overrides, grad=False)


def _top_per_position(score, budget):
    out = {}
    for p, n in budget.items():
        if n <= 0:
            continue
        out[p] = sorted(int(i) for i in score[p].topk(min(n, score.shape[1])).indices.tolist())
    return out


def baseline_keeps(values, reference, margin_grads, metric_grads, budget, layers, gold=None, seed=0, repeats=5):
    """Equal-budget feature sets per (layer, position) for the comparison."""
    out = {'top_ie_concept': {}, 'top_ie_margin': {}, 'top_ie_margin_layer': {}}
    if gold is not None:
        out['gold_budget'] = {}
    rnd = [dict() for _ in range(repeats)]
    gen = torch.Generator(device='cpu').manual_seed(seed)
    for l in layers:
        s = f'L{l}.features'
        b = budget.get(l, {})
        if not b:
            continue
        d = (reference[s] - values[s].detach())[0]
        out['top_ie_concept'][l] = _top_per_position((metric_grads[s][0] * d).abs(), b)
        sm = (margin_grads[s][0] * d).abs()
        out['top_ie_margin'][l] = _top_per_position(sm, b)
        k = sum(b.values()); F = sm.shape[1]
        flat = sm.flatten().topk(min(k, sm.numel())).indices.tolist()
        lay = defaultdict(list)
        for i in flat:
            lay[i // F].append(i % F)
        out['top_ie_margin_layer'][l] = {p: sorted(v) for p, v in lay.items()}
        if gold is not None and s in gold['influence']:
            out['gold_budget'][l] = _top_per_position(gold['influence'][s], b)
        cand = {p: (d[p] != 0).nonzero().squeeze(1).cpu() for p in b}
        for r in rnd:
            r[l] = {}
            for p, n in b.items():
                c = cand[p]
                if n <= 0 or c.numel() == 0:
                    continue
                pick = c[torch.randperm(c.numel(), generator=gen)[:n]]
                r[l][p] = sorted(int(i) for i in pick.tolist())
    for i, r in enumerate(rnd):
        out[f'random_{i}'] = r
    return out


def evaluate_circuits(graph, values, reference, concepts, keeps, layers, error_keep=None, norm_rel=.1, norm_abs=1e-6, position=0):
    """Concept retention F_C and margin faithfulness F_M of feature-node circuits.

    The last layer is a fixed bottleneck in every run: its concept coordinates are
    kept (computed from whatever reaches them), all its other coordinates take
    the reference.  Lower ``layers``:

      full    : every lower coordinate kept (lower layers untouched)
      empty   : every lower coordinate at its reference (errors: as computed, or
                - when ``error_keep`` is given - every lower error at its reference)
      circuit : the circuit's lower coordinates kept, the rest at reference
                (errors: as computed, or only ``error_keep`` positions kept)

    F = (M(circuit) - M(empty)) / (M(full) - M(empty)), so "no lower feature" is 0
    and "every lower feature" is 1 by construction; valid only when
    |M(full) - M(empty)| >= max(norm_rel |M(full)|, norm_abs).  M_C(full) equals the
    clean concept metric exactly; margin(full) is the bottlenecked margin and the
    clean margin is reported next to it."""
    last = graph.last
    layers = sorted(l for l in layers if l != last)
    every = layers + [last]
    ids = [int(c['feature_id']) for c in concepts]
    top = {position: ids}
    m_c = lambda v: float(concept_metric(v, concepts, last, position))
    z_c = lambda v: v[f'L{last}.features'][0, position, ids].detach().double()
    err = None if error_keep is None else {l: set(error_keep.get(l, ())) for l in layers}

    def measure(v):
        return {'M_C': m_c(v), 'margin': float(v['margin']), 'z': z_c(v)}
    full = measure(run_feature_circuit(graph, values, reference, [last], {last: top}))
    empty = measure(run_feature_circuit(graph, values, reference, every, {last: top},
                                        None if err is None else {l: set() for l in layers}))

    def frac(k, x):
        den = full[k] - empty[k]
        ok = abs(den) >= max(norm_rel * abs(full[k]), norm_abs)
        return ((x - empty[k]) / den if ok else None), ok
    zden = full['z'] - empty['z']
    okz = zden.abs() > 1e-9
    res = {'clean': {'M_C': m_c(values), 'margin': float(values['margin'])},
           'full': {k: v for k, v in full.items() if k != 'z'}, 'empty': {k: v for k, v in empty.items() if k != 'z'},
           'normalization_valid': {'M_C': frac('M_C', 0.)[1], 'margin': frac('margin', 0.)[1]},
           'error_mode': 'as computed' if err is None else 'traced positions kept, other lower-layer errors at reference',
           'circuits': {}}
    for name, keep in keeps.items():
        k = {l: keep.get(l, {}) for l in layers}
        k[last] = top
        v = measure(run_feature_circuit(graph, values, reference, every, k, err))
        res['circuits'][name] = {'M_C': v['M_C'], 'margin': v['margin'], 'F_C': frac('M_C', v['M_C'])[0],
                                 'F_margin': frac('margin', v['margin'])[0],
                                 'concept_recovery_mean': float(((v['z'] - empty['z'])[okz] / zden[okz]).mean()) if bool(okz.any()) else None,
                                 'features': sum(len(fs) for l in layers for fs in keep.get(l, {}).values())}
    return res
