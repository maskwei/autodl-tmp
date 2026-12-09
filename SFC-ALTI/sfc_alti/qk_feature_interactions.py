"""Two-stage QK Feature Interaction Attribution & QK-only Causal Intervention (Kamath et al., 2025).

Stage 1 (m6_orth_edge_loadings):
  Uses M6_orth (orthogonal-projection SAE backward Jacobian P_A, ||P_A||_2 <= 1) to compute
  per-edge OV loadings L_{l,h,q,k} = (dR / dP_{l,h,q,k}) * P_{l,h,q,k} for all (layer, head, q, k),
  filtering [PAD] tokens, ranking positive supporting edges (L > 0), and recording [CLS]/[SEP]/content
  position statistics.

Stage 2 (decompose_qk_score_pairs):
  For any layer l >= 1, maps upstream active TopK SAE decoder vectors v_i = a_i d_i (NO encoder W_e)
  and reconstruction errors e_{l-1} through the strictly linear part M_{l-1,p} of frozen MLP_{l-1}+LN2_{l-1}
  (strictly zero biases: c, b_1, b_2, beta_2 all absorbed into b_eff). Expands both raw pre-softmax score
  s_h(q, k) and row-centered score s_tilde_h(q, k) = s_h(q, k) - mean_{k'} s_h(q, k') exactly into:
    - Feature-Feature interaction matrix C_{ij} = (W_Q^h v_tilde_{q,i})^T (W_K^h v_tilde_{k,j}) / sqrt(d_h)
    - Feature-Error (fe), Error-Feature (ef), Feature-Bias (fb), Error-Error (ee), and Bias/Error residual (res).

Stage 3 (run_with_score_deltas / intervene_qk_feature_pairs):
  Real-model QK-only causal intervention: leaves OV paths (V, residual, MLP, LN) untouched and subtracts
  Top-p positive C_{ij} pairs from pre-softmax scores s_h(q, k) before real softmax, for both single-edge
  and cumulative Top-K multi-edge sets (K = 1, 5, 10), paired against matched random feature-pair controls.
"""
import math
import numpy as np
import torch
import torch.nn.functional as Fn

from . import integrated_feature_path as IFP
from . import gate_restoration as GR
from . import orth_sae_attribution as OS


def _valid_mask(fb, pad_token_id=None):
    """[T] bool CPU mask excluding [PAD] positions."""
    m = fb.batch['attention_mask'][0].bool().detach().cpu()
    if pad_token_id is not None:
        m = m & (fb.batch['input_ids'][0].detach().cpu() != int(pad_token_id))
    return m


def _pos_kind(pos, T):
    if pos == 0:
        return 'cls'
    if pos == T - 1:
        return 'sep'
    return 'content'


EDGE_SCORE_MODES = ('p_grad', 'presoftmax_grad')


def compute_edge_scores_from_p_grad(P, grad_P, edge_score_mode='p_grad'):
    """Compute attention-edge importance from attention weights P and pattern gradient dR/dP.

    Args:
      P: [..., T, T] post-softmax attention weights
      grad_P: [..., T, T] gradient dR/dP
      edge_score_mode:
        - 'p_grad'         : legacy P * (dR/dP)
        - 'presoftmax_grad': exact pre-softmax derivative dR/ds = P * (dR/dP - sum_{k'} P_{k'} dR/dP_{k'})
    """
    if edge_score_mode == 'p_grad':
        return P * grad_P
    if edge_score_mode == 'presoftmax_grad':
        row_dot = (P * grad_P).sum(dim=-1, keepdim=True)
        return P * (grad_P - row_dot)
    raise ValueError(f'unknown edge_score_mode: {edge_score_mode!r}; expected one of {EDGE_SCORE_MODES}')


# ====================================================================================
# Stage 1: Per-Head & Per-Edge OV Localization via M6_orth
# ====================================================================================
def m6_orth_edge_loadings(
    fb,
    root='concept',
    lam=1e-6,
    top_k_edges=10,
    top_k_heads=5,
    pad_token_id=None,
    min_layer=1,
    edge_score_mode='p_grad',
    use_gpu_cholesky=False,
):
    """Compute M6_orth edge loadings in one backward pass ('p_grad' or exact 'presoftmax_grad').

    Filters [PAD] tokens, ranks Top-K positive supporting edges (L > 0) for layers >= min_layer,
    and reports [CLS]/[SEP]/content position proportions.
    """
    if edge_score_mode not in EDGE_SCORE_MODES:
        raise ValueError(f'unknown edge_score_mode: {edge_score_mode!r}')
    if root == 'concept' and not fb.concepts:
        raise ValueError('concept root with at least one active concept required')
    G = IFP.PointGates(fb, fb.x0[None])
    P_clean = [p.detach() for p in G.P]
    leaves = [p.clone().requires_grad_(True) for p in P_clean]
    G.P = leaves
    with torch.enable_grad():
        R = OS.m6_orth_chain_root(
            fb, G, fb.x0[None], root=root, lam=lam, use_gpu_cholesky=use_gpu_cholesky
        )
        grads = torch.autograd.grad(R.sum(), leaves)
    root_val = float(R.detach()[0])

    with torch.no_grad():
        real_val = float(GR.real_values(fb, fb.x0[None])[root][0])
    fwd_err = abs(root_val - real_val)

    loadings = torch.stack(
        [
            compute_edge_scores_from_p_grad(
                p[0].detach().double().cpu(),
                g[0].detach().double().cpu(),
                edge_score_mode=edge_score_mode,
            )
            for g, p in zip(grads, P_clean)
        ],
        dim=0,
    )
    T = fb.T
    vm = _valid_mask(fb, pad_token_id=pad_token_id)
    valid_2d = vm[:, None] & vm[None, :]
    loadings = loadings * valid_2d[None, None, :, :].double()

    pos_edges = []
    head_rows = []
    for l in range(min_layer, fb.L):
        for h in range(fb.H):
            mat = loadings[l, h]
            pos_sum = float(mat.clamp_min(0.).sum())
            signed_sum = float(mat.sum())
            abs_sum = float(mat.abs().sum())
            head_rows.append(dict(layer=l, head=h, pos_loading=pos_sum, signed_loading=signed_sum, abs_loading=abs_sum))
            nz = (mat > 0).nonzero(as_tuple=False)
            for idx in range(nz.shape[0]):
                q = int(nz[idx, 0])
                k = int(nz[idx, 1])
                pos_edges.append(dict(
                    layer=l,
                    head=h,
                    q_pos=q,
                    k_pos=k,
                    q_kind=_pos_kind(q, T),
                    k_kind=_pos_kind(k, T),
                    loading=float(mat[q, k]),
                    pattern_grad=float(grads[l][0, h, q, k].detach().cpu()),
                    attn_weight=float(P_clean[l][0, h, q, k].detach().cpu()),
                ))

    pos_edges.sort(key=lambda e: -e['loading'])
    head_rows.sort(key=lambda r: -r['pos_loading'])
    top_edges = pos_edges[:top_k_edges]
    top_heads = head_rows[:top_k_heads]

    n_top = len(top_edges)
    if n_top > 0:
        pos_stats = dict(
            n_top=n_top,
            q_cls=sum(e['q_kind'] == 'cls' for e in top_edges) / n_top,
            q_sep=sum(e['q_kind'] == 'sep' for e in top_edges) / n_top,
            q_content=sum(e['q_kind'] == 'content' for e in top_edges) / n_top,
            k_cls=sum(e['k_kind'] == 'cls' for e in top_edges) / n_top,
            k_sep=sum(e['k_kind'] == 'sep' for e in top_edges) / n_top,
            k_content=sum(e['k_kind'] == 'content' for e in top_edges) / n_top,
        )
    else:
        pos_stats = dict(n_top=0, q_cls=0., q_sep=0., q_content=0., k_cls=0., k_sep=0., k_content=0.)

    return dict(
        root=root,
        root_val=root_val,
        fwd_err=fwd_err,
        loadings=loadings,
        top_edges=top_edges,
        top_heads=top_heads,
        pos_stats=pos_stats,
        valid_mask=vm,
    )


# ====================================================================================
# Stage 2: Exact Bilinear QK Feature-Pair Decomposition (C_ij)
# ====================================================================================
def _mlp_ln2_linear(prev_layer, gate_p, s2_p, V):
    """Strictly linear part M_{m,p}(V) of frozen MLP_m + LN2_m at position p.

    Contains ZERO biases: SAE decoder bias c, MLP biases b_1/b_2, and LN2 bias beta_2 are all excluded.
    V: [..., d] -> [..., d].
    """
    u_lin = Fn.linear(V, prev_layer.intermediate.dense.weight, None)
    mlp_lin = Fn.linear(u_lin * gate_p, prev_layer.output.dense.weight, None)
    r2_lin = V + mlp_lin
    ln2 = prev_layer.output.LayerNorm
    return ln2.weight * (r2_lin - r2_lin.mean(-1, keepdim=True)) / s2_p


def _layer_x_decomposition(fb, layer):
    """Map layer-1 active SAE decoder vectors v_i = a_i d_i and errors e_{l-1} linearly to x_l space.

    Returns dict with per-position x_clean, feat_ids, acts, v_tilde, e_tilde, b_eff, and exactness check x_recon_err.
    """
    if layer < 1 or layer >= fb.L:
        raise ValueError(f'Stage 2 requires layer in [1, {fb.L - 1}], got {layer}')
    m = layer - 1
    prev = fb.model.bert.encoder.layer[m]
    ln2 = prev.output.LayerNorm
    p_sae = fb.parts[m]
    pos_all, feat_all, act_all = fb.feats[m]
    T = fb.T

    with torch.no_grad():
        h_m = fb.h[m]
        u_clean = prev.intermediate.dense(h_m)
        r2_clean = h_m + prev.output.dense(u_clean * fb.gate[m])
        x_clean = IFP._ln(r2_clean, fb.s2[m], ln2)

        feat_ids = []
        acts = []
        v_tilde = []
        e_tilde = []
        b_eff = []
        x_recon_err = 0.

        for p in range(T):
            sel = pos_all == p
            f_p = feat_all[sel]
            a_p = act_all[sel]
            g_p = fb.gate[m][p]
            s2_p = fb.s2[m][p]
            if f_p.numel() > 0:
                V_feat = a_p[:, None] * p_sae['D'][:, f_p].T
                vt = _mlp_ln2_linear(prev, g_p, s2_p, V_feat)
            else:
                vt = torch.zeros(0, fb.d, device=h_m.device, dtype=h_m.dtype)
            et = _mlp_ln2_linear(prev, g_p, s2_p, fb.e[m][p])
            be = x_clean[p] - vt.sum(0) - et

            # Independent analytic bias check: c, b_1, b_2, beta_2 must account for b_eff exactly
            c_lin = _mlp_ln2_linear(prev, g_p, s2_p, p_sae['c'])
            b_mlp = Fn.linear(prev.intermediate.dense.bias * g_p, prev.output.dense.weight, prev.output.dense.bias)
            b_mlp_ln = ln2.weight * (b_mlp - b_mlp.mean(-1, keepdim=True)) / s2_p + ln2.bias
            be_analytic = c_lin + b_mlp_ln
            scale = max(1., float(x_clean[p].abs().max()))
            x_recon_err = max(x_recon_err, float((be - be_analytic).abs().max()) / scale)

            feat_ids.append(f_p.detach().cpu())
            acts.append(a_p.detach().double().cpu())
            v_tilde.append(vt.detach())
            e_tilde.append(et.detach())
            b_eff.append(be.detach())

    return dict(
        layer=layer,
        x_clean=x_clean.detach(),
        feat_ids=feat_ids,
        acts=acts,
        v_tilde=v_tilde,
        e_tilde=e_tilde,
        b_eff=b_eff,
        x_recon_err=x_recon_err,
    )


def decompose_qk_score_pairs(
    fb,
    layer,
    head,
    q_pos,
    k_pos,
    valid_mask=None,
    top_pairs=10,
    layer_cache=None,
):
    """Exact bilinear decomposition of raw s_h(q, k) and row-centered s_tilde_h(q, k) into SAE feature pairs C_ij."""
    if layer_cache is not None and layer in layer_cache:
        xd = layer_cache[layer]
    else:
        xd = _layer_x_decomposition(fb, layer)
        if layer_cache is not None:
            layer_cache[layer] = xd

    vm = _valid_mask(fb) if valid_mask is None else valid_mask.bool().cpu()
    valid_keys = vm.nonzero(as_tuple=False).view(-1).tolist()
    if k_pos not in valid_keys or not bool(vm[q_pos]):
        raise ValueError(f'(q_pos={q_pos}, k_pos={k_pos}) includes invalid/PAD position')

    a = fb.model.bert.encoder.layer[layer].attention.self
    dk = a.attention_head_size
    scale = 1.0 / math.sqrt(dk)
    sl = slice(head * dk, (head + 1) * dk)

    with torch.no_grad():
        Wq = a.query.weight[sl].double()
        bq = a.query.bias[sl].double()
        Wk = a.key.weight[sl].double()
        bk = a.key.bias[sl].double()

        # Clean pre-softmax scores for row q_pos across all valid keys
        x_clean = xd['x_clean'].double()
        q_clean = x_clean[q_pos] @ Wq.T + bq
        k_clean_all = x_clean[valid_keys] @ Wk.T + bk
        s_row_clean = scale * (k_clean_all @ q_clean)
        k_idx_in_valid = valid_keys.index(k_pos)
        s_clean = float(s_row_clean[k_idx_in_valid])
        s_row_mean = float(s_row_clean.mean())
        s_centered_clean = s_clean - s_row_mean

        # Query-side components at q_pos
        qf = xd['v_tilde'][q_pos].double() @ Wq.T if xd['v_tilde'][q_pos].numel() > 0 else torch.zeros(0, dk, device=Wq.device, dtype=torch.float64)
        qf_sum = qf.sum(0)
        qe = xd['e_tilde'][q_pos].double() @ Wq.T
        qb = xd['b_eff'][q_pos].double() @ Wq.T + bq

        # Key-side components across all valid keys (for exact row-centering)
        kf_sums = []
        ke_all = []
        kb_all = []
        kf_target = None
        for kp in valid_keys:
            kfp = xd['v_tilde'][kp].double() @ Wk.T if xd['v_tilde'][kp].numel() > 0 else torch.zeros(0, dk, device=Wk.device, dtype=torch.float64)
            if kp == k_pos:
                kf_target = kfp
            kf_sums.append(kfp.sum(0))
            ke_all.append(xd['e_tilde'][kp].double() @ Wk.T)
            kb_all.append(xd['b_eff'][kp].double() @ Wk.T + bk)

        kf_sums_t = torch.stack(kf_sums, dim=0)
        ke_all_t = torch.stack(ke_all, dim=0)
        kb_all_t = torch.stack(kb_all, dim=0)

        kf_mean = kf_sums_t.mean(0)
        ke_mean = ke_all_t.mean(0)
        kb_mean = kb_all_t.mean(0)

        kf_sum_k = kf_sums_t[k_idx_in_valid]
        ke_k = ke_all_t[k_idx_in_valid]
        kb_k = kb_all_t[k_idx_in_valid]

        # Feature-feature matrix C_ij [n_q, n_k]
        if qf.shape[0] > 0 and kf_target.shape[0] > 0:
            C_ij = (scale * (qf @ kf_target.T)).cpu()
        else:
            C_ij = torch.zeros(qf.shape[0], kf_target.shape[0], dtype=torch.float64)

        def _parts(kf_v, ke_v, kb_v):
            ff = float(scale * (qf_sum @ kf_v))
            fe = float(scale * (qf_sum @ ke_v))
            ef = float(scale * (qe @ kf_v))
            fb_term = float(scale * (qf_sum @ kb_v + qb @ kf_v))
            ee = float(scale * (qe @ ke_v))
            res = float(scale * (qe @ kb_v + qb @ ke_v + qb @ kb_v))
            return dict(ff=ff, fe=fe, ef=ef, fb=fb_term, ee=ee, res=res)

        raw = _parts(kf_sum_k, ke_k, kb_k)
        centered = _parts(kf_sum_k - kf_mean, ke_k - ke_mean, kb_k - kb_mean)

        raw_sum = sum(raw.values())
        centered_sum = sum(centered.values())
        raw_decomp_err = abs(raw_sum - s_clean)
        centered_decomp_err = abs(centered_sum - s_centered_clean)
        c_sum_err = abs(float(C_ij.sum()) - raw['ff'])

        def _shares(d, target):
            denom = sum(abs(v) for v in d.values())
            out = {f'{k}_abs_share': abs(v) / denom if denom > 1e-12 else 0. for k, v in d.items()}
            out['fe_ef_abs_share'] = (abs(d['fe']) + abs(d['ef'])) / denom if denom > 1e-12 else 0.
            out['ee_res_abs_share'] = (abs(d['ee']) + abs(d['res'])) / denom if denom > 1e-12 else 0.
            out['ff_signed_ratio'] = d['ff'] / target if abs(target) > 1e-6 else None
            return out

        raw_shares = _shares(raw, s_clean)
        centered_shares = _shares(centered, s_centered_clean)

        # Positive supporting feature pairs sorted descending by C_ij
        q_fids = xd['feat_ids'][q_pos].tolist()
        k_fids = xd['feat_ids'][k_pos].tolist()
        q_acts = xd['acts'][q_pos].tolist()
        k_acts = xd['acts'][k_pos].tolist()
        flat_pos = []
        if C_ij.numel() > 0:
            nz = (C_ij > 0).nonzero(as_tuple=False)
            for idx in range(nz.shape[0]):
                i = int(nz[idx, 0])
                j = int(nz[idx, 1])
                flat_pos.append(dict(
                    i=i,
                    j=j,
                    q_feat=int(q_fids[i]),
                    k_feat=int(k_fids[j]),
                    q_act=float(q_acts[i]),
                    k_act=float(k_acts[j]),
                    c_ij=float(C_ij[i, j]),
                ))
        flat_pos.sort(key=lambda x: -x['c_ij'])
        top_pos_pairs = flat_pos[:top_pairs]
        top_sum = sum(x['c_ij'] for x in top_pos_pairs)

    return dict(
        layer=layer,
        head=head,
        q_pos=q_pos,
        k_pos=k_pos,
        s_clean=s_clean,
        s_row_mean=s_row_mean,
        s_centered_clean=s_centered_clean,
        raw=raw,
        centered=centered,
        raw_shares=raw_shares,
        centered_shares=centered_shares,
        n_q_feats=len(q_fids),
        n_k_feats=len(k_fids),
        n_pos_pairs=len(flat_pos),
        top_pairs=top_pos_pairs,
        top_pairs_sum=top_sum,
        top1_sum=sum(x['c_ij'] for x in flat_pos[:1]),
        top5_sum=sum(x['c_ij'] for x in flat_pos[:5]),
        top10_sum=sum(x['c_ij'] for x in flat_pos[:10]),
        C_ij=C_ij,
        checks=dict(
            x_recon_err=xd['x_recon_err'],
            raw_decomp_err=raw_decomp_err,
            centered_decomp_err=centered_decomp_err,
            c_sum_err=c_sum_err,
        ),
    )


# ====================================================================================
# Stage 3: Real-Model QK-only Feature-Pair Causal Intervention
# ====================================================================================
def run_with_score_deltas(fb, score_deltas, record_layers=None):
    """Real BERT forward pass adding score_deltas[l] ([1, H, T, T]) to pre-softmax scores at layer l.

    OV paths (V, residual, MLP, LN) are completely untouched; only pre-softmax QK scores change.
    """
    rec_set = set(record_layers or ())
    out = {}
    patterns = {}
    x = fb.x0[None]
    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q = IFP._split(a, a.query(x))
            k = IFP._split(a, a.key(x))
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(a.attention_head_size)
            if l in score_deltas:
                scores = scores + score_deltas[l]
            P = torch.softmax(scores, dim=-1)
            if l in rec_set:
                patterns[l] = P[0].detach().double().cpu()
            h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, P))
            if l == fb.L - 1 and fb.concepts:
                out['concept'] = float(IFP._concept_root(fb, h[:, 0], fb.concepts)[0])
            x = layer.output.LayerNorm(h + layer.output.dense(IFP._gelu(layer.intermediate.dense(h))))
        logits = fb.model.classifier(torch.tanh(fb.model.bert.pooler.dense(x[:, 0])))
        out['margin'] = float(IFP._margin(fb, logits)[0])
        out['pred_class'] = int(logits[0].argmax())
    out['patterns'] = patterns
    return out


def _apply_edge_deltas(fb, edge_delta_list):
    """Build {layer: [1, H, T, T]} score delta tensors from list of (layer, head, q_pos, k_pos, delta)."""
    dev, dt = fb.x0.device, fb.x0.dtype
    deltas = {}
    for l, h, q, k, d in edge_delta_list:
        if l not in deltas:
            deltas[l] = torch.zeros(1, fb.H, fb.T, fb.T, device=dev, dtype=dt)
        deltas[l][0, h, q, k] += float(d)
    return deltas


def _measure_intervention(fb, ref, edge_delta_list):
    """Run one QK-only intervention and measure delta_P, row TV, delta_concept, delta_margin, and flip."""
    affected_layers = sorted({e[0] for e in edge_delta_list})
    deltas = _apply_edge_deltas(fb, edge_delta_list)
    res = run_with_score_deltas(fb, deltas, record_layers=affected_layers)

    dp_list = []
    tv_list = []
    non_target_err = 0.
    touched_rows_by_layer = {}
    for l, h, q, k, _ in edge_delta_list:
        touched_rows_by_layer.setdefault(l, set()).add((h, q))
        p_ref = ref['patterns'][l][h, q]
        p_int = res['patterns'][l][h, q]
        dp_list.append(float(p_int[k] - p_ref[k]))
        tv_list.append(float(0.5 * (p_int - p_ref).abs().sum()))

    # Verify non-target (h, q) rows at the earliest intervened layer are bit-for-bit untouched
    if affected_layers:
        l0 = affected_layers[0]
        diff = (res['patterns'][l0] - ref['patterns'][l0]).abs()
        for h, q in touched_rows_by_layer[l0]:
            diff[h, q] = 0.
        non_target_err = float(diff.max())

    d_concept = res['concept'] - ref['concept'] if 'concept' in ref else None
    d_margin = res['margin'] - ref['margin']
    return dict(
        mean_delta_p=float(np.mean(dp_list)) if dp_list else 0.,
        mean_abs_delta_p=float(np.mean(np.abs(dp_list))) if dp_list else 0.,
        mean_row_tv=float(np.mean(tv_list)) if tv_list else 0.,
        delta_concept=d_concept,
        abs_delta_concept=None if d_concept is None else abs(d_concept),
        delta_margin=d_margin,
        abs_delta_margin=abs(d_margin),
        pred_flip=int(res['pred_class'] != ref['pred_class']),
        non_target_row_err=non_target_err,
    )


def _sample_random_pair_sum(C_ij, count, rng):
    """Sample `count` entries from C_ij (without replacement if possible) and return their sum."""
    n = C_ij.numel()
    if n == 0 or count <= 0:
        return 0.
    flat = C_ij.reshape(-1).numpy()
    idx = rng.choice(n, size=min(count, n), replace=False)
    return float(flat[idx].sum())


def intervene_qk_feature_pairs(fb, edge_decomps, top_pairs=10, ks=(1, 5, 10), n_rand=5, seed=42):
    """Run single-edge (Top-1) and cumulative multi-edge (K=1, 5, 10) QK-only interventions vs random controls."""
    all_layers = sorted({d['layer'] for d in edge_decomps})
    ref = run_with_score_deltas(fb, {}, record_layers=all_layers)
    with torch.no_grad():
        real_ref = GR.real_values(fb, fb.x0[None])
    zero_delta_err = abs(ref['margin'] - float(real_ref['margin'][0]))
    if 'concept' in ref and 'concept' in real_ref:
        zero_delta_err = max(zero_delta_err, abs(ref['concept'] - float(real_ref['concept'][0])))

    rng = np.random.default_rng(seed)
    cumulative = {}
    max_non_target_err = 0.

    for K in ks:
        sub = edge_decomps[:K]
        if not sub:
            continue
        top_list = [(d['layer'], d['head'], d['q_pos'], d['k_pos'], -d['top_pairs_sum']) for d in sub]
        top_res = _measure_intervention(fb, ref, top_list)
        max_non_target_err = max(max_non_target_err, top_res['non_target_row_err'])

        rand_runs = []
        for _ in range(n_rand):
            r_list = []
            for d in sub:
                cnt = len(d['top_pairs'])
                r_sum = _sample_random_pair_sum(d['C_ij'], cnt, rng)
                r_list.append((d['layer'], d['head'], d['q_pos'], d['k_pos'], -r_sum))
            rr = _measure_intervention(fb, ref, r_list)
            max_non_target_err = max(max_non_target_err, rr['non_target_row_err'])
            rand_runs.append(rr)

        def _mean_key(key):
            vals = [x[key] for x in rand_runs if x[key] is not None]
            return float(np.mean(vals)) if vals else None

        rand_mean = dict(
            mean_delta_p=_mean_key('mean_delta_p'),
            mean_abs_delta_p=_mean_key('mean_abs_delta_p'),
            mean_row_tv=_mean_key('mean_row_tv'),
            delta_concept=_mean_key('delta_concept'),
            abs_delta_concept=_mean_key('abs_delta_concept'),
            delta_margin=_mean_key('delta_margin'),
            abs_delta_margin=_mean_key('abs_delta_margin'),
            pred_flip=_mean_key('pred_flip'),
        )
        cumulative[str(K)] = dict(
            n_edges=len(sub),
            total_abs_delta_s=float(sum(abs(d['top_pairs_sum']) for d in sub)),
            top=top_res,
            rand=rand_mean,
        )

    return dict(
        ref_concept=ref.get('concept'),
        ref_margin=ref['margin'],
        ref_pred=ref['pred_class'],
        cumulative=cumulative,
        checks=dict(
            stage3_zero_delta_err=zero_delta_err,
            stage3_non_target_row_err=max_non_target_err,
        ),
    )


# ====================================================================================
# Full Row Entry Point (Stages 1 -> 2 -> 3)
# ====================================================================================
def row_analysis(
    fb,
    root='concept',
    lam=1e-6,
    top_edges=10,
    top_heads=5,
    top_pairs=10,
    ks=(1, 5, 10),
    n_rand=5,
    pad_token_id=None,
    seed=42,
):
    """Run Stage 1 (M6_orth edge loadings) -> Stage 2 (C_ij decomposition) -> Stage 3 (QK-only intervention)."""
    s1 = m6_orth_edge_loadings(
        fb,
        root=root,
        lam=lam,
        top_k_edges=top_edges,
        top_k_heads=top_heads,
        pad_token_id=pad_token_id,
        min_layer=1,
    )
    layer_cache = {}
    edge_decomps = []
    edge_summaries = []
    for e in s1['top_edges']:
        dc = decompose_qk_score_pairs(
            fb,
            layer=e['layer'],
            head=e['head'],
            q_pos=e['q_pos'],
            k_pos=e['k_pos'],
            valid_mask=s1['valid_mask'],
            top_pairs=top_pairs,
            layer_cache=layer_cache,
        )
        edge_decomps.append(dc)
        edge_summaries.append({k: v for k, v in dc.items() if k != 'C_ij'})

    s3 = intervene_qk_feature_pairs(fb, edge_decomps, top_pairs=top_pairs, ks=ks, n_rand=n_rand, seed=seed)

    checks = dict(
        stage1_fwd_err=s1['fwd_err'],
        stage2_x_recon_err=max((d['checks']['x_recon_err'] for d in edge_decomps), default=0.),
        stage2_raw_decomp_err=max((d['checks']['raw_decomp_err'] for d in edge_decomps), default=0.),
        stage2_centered_decomp_err=max((d['checks']['centered_decomp_err'] for d in edge_decomps), default=0.),
        stage2_c_sum_err=max((d['checks']['c_sum_err'] for d in edge_decomps), default=0.),
        stage3_zero_delta_err=s3['checks']['stage3_zero_delta_err'],
        stage3_non_target_row_err=s3['checks']['stage3_non_target_row_err'],
    )
    finite = all(np.isfinite(v) for v in checks.values())
    checks['finite'] = bool(finite)

    return dict(
        root=root,
        stage1=dict(
            root_val=s1['root_val'],
            top_heads=s1['top_heads'],
            top_edges=s1['top_edges'],
            pos_stats=s1['pos_stats'],
        ),
        stage2=dict(edges=edge_summaries),
        stage3=dict(
            ref_concept=s3['ref_concept'],
            ref_margin=s3['ref_margin'],
            ref_pred=s3['ref_pred'],
            cumulative=s3['cumulative'],
        ),
        checks=checks,
    )


# ====================================================================================
# Stage 3 Extension (Exp 4): Shuffled-Pairs QK-only Causal Intervention
# ====================================================================================
def _sample_shuffled_pair_sum(C_ij, top_pairs, rng, max_tries=32):
    """Permute key indices across the exact same Top-p query & key multisets, minimizing overlap with original pairs.

    Returns (sum_c_ij, overlap_rate).
    """
    m = len(top_pairs)
    if m == 0 or C_ij.numel() == 0:
        return 0.0, 0.0
    qi = [int(p['i']) for p in top_pairs]
    kj = [int(p['j']) for p in top_pairs]
    if m == 1:
        return float(C_ij[qi[0], kj[0]]), 1.0

    orig_set = set(zip(qi, kj))
    best_perm = None
    best_overlap = m + 1
    for _ in range(int(max_tries)):
        perm = rng.permutation(m)
        overlap = sum((qi[idx], kj[int(perm[idx])]) in orig_set for idx in range(m))
        if overlap < best_overlap:
            best_overlap = overlap
            best_perm = perm
            if overlap == 0:
                break

    s = float(sum(float(C_ij[qi[idx], kj[int(best_perm[idx])]]) for idx in range(m)))
    return s, float(best_overlap / m)


def _aggregate_intervention_runs(runs):
    def _mean_key(key):
        vals = [x[key] for x in runs if x.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return dict(
        mean_delta_s=_mean_key('mean_delta_s'),
        mean_abs_delta_s=_mean_key('mean_abs_delta_s'),
        mean_delta_p=_mean_key('mean_delta_p'),
        mean_abs_delta_p=_mean_key('mean_abs_delta_p'),
        mean_row_tv=_mean_key('mean_row_tv'),
        delta_concept=_mean_key('delta_concept'),
        abs_delta_concept=_mean_key('abs_delta_concept'),
        delta_margin=_mean_key('delta_margin'),
        abs_delta_margin=_mean_key('abs_delta_margin'),
        pred_flip=_mean_key('pred_flip'),
    )


def intervene_qk_shuffled_pairs(
    fb,
    edge_decomps,
    top_pairs=10,
    ks=(1, 5, 10),
    n_shuffle=5,
    n_rand=5,
    seed=42,
):
    """Run three-arm QK-only causal intervention (Top-k Original vs Top-k Shuffled vs Random-k) for K in ks."""
    all_layers = sorted({d['layer'] for d in edge_decomps})
    ref = run_with_score_deltas(fb, {}, record_layers=all_layers)
    with torch.no_grad():
        real_ref = GR.real_values(fb, fb.x0[None])
    zero_delta_err = abs(ref['margin'] - float(real_ref['margin'][0]))
    if 'concept' in ref and 'concept' in real_ref:
        zero_delta_err = max(zero_delta_err, abs(ref['concept'] - float(real_ref['concept'][0])))

    rng = np.random.default_rng(seed)
    cumulative = {}
    max_non_target_err = 0.0

    for K in ks:
        sub = edge_decomps[:K]
        if not sub:
            continue

        # 1. Top-k Original
        top_ds = [-float(d['top_pairs_sum']) for d in sub]
        top_list = [(d['layer'], d['head'], d['q_pos'], d['k_pos'], ds) for d, ds in zip(sub, top_ds)]
        top_res = _measure_intervention(fb, ref, top_list)
        top_res['mean_delta_s'] = float(np.mean(top_ds))
        top_res['mean_abs_delta_s'] = float(np.mean(np.abs(top_ds)))
        max_non_target_err = max(max_non_target_err, top_res['non_target_row_err'])

        # 2. Top-k Shuffled (exact same query & key feature multisets, permuted pairing)
        shuf_runs = []
        overlaps = []
        for _ in range(int(n_shuffle)):
            s_list = []
            s_ds = []
            for d in sub:
                s_sum, ov = _sample_shuffled_pair_sum(d['C_ij'], d['top_pairs'], rng)
                overlaps.append(ov)
                s_ds.append(-s_sum)
                s_list.append((d['layer'], d['head'], d['q_pos'], d['k_pos'], -s_sum))
            sr = _measure_intervention(fb, ref, s_list)
            sr['mean_delta_s'] = float(np.mean(s_ds))
            sr['mean_abs_delta_s'] = float(np.mean(np.abs(s_ds)))
            max_non_target_err = max(max_non_target_err, sr['non_target_row_err'])
            shuf_runs.append(sr)
        shuf_mean = _aggregate_intervention_runs(shuf_runs)
        shuf_mean['overlap_rate'] = float(np.mean(overlaps)) if overlaps else 0.0

        # 3. Random-k
        rand_runs = []
        for _ in range(int(n_rand)):
            r_list = []
            r_ds = []
            for d in sub:
                cnt = len(d['top_pairs'])
                r_sum = _sample_random_pair_sum(d['C_ij'], cnt, rng)
                r_ds.append(-r_sum)
                r_list.append((d['layer'], d['head'], d['q_pos'], d['k_pos'], -r_sum))
            rr = _measure_intervention(fb, ref, r_list)
            rr['mean_delta_s'] = float(np.mean(r_ds))
            rr['mean_abs_delta_s'] = float(np.mean(np.abs(r_ds)))
            max_non_target_err = max(max_non_target_err, rr['non_target_row_err'])
            rand_runs.append(rr)
        rand_mean = _aggregate_intervention_runs(rand_runs)

        cumulative[str(K)] = dict(
            n_edges=len(sub),
            top=top_res,
            shuffled=shuf_mean,
            rand=rand_mean,
        )

    return dict(
        ref_concept=ref.get('concept'),
        ref_margin=ref['margin'],
        ref_pred=ref['pred_class'],
        cumulative=cumulative,
        checks=dict(
            stage3_zero_delta_err=zero_delta_err,
            stage3_non_target_row_err=max_non_target_err,
        ),
    )


def row_analysis_shuffled(
    fb,
    root='concept',
    lam=1e-6,
    top_edges=10,
    top_heads=5,
    top_pairs=10,
    ks=(1, 5, 10),
    n_shuffle=5,
    n_rand=5,
    pad_token_id=None,
    seed=42,
):
    """Run Stage 1 -> Stage 2 -> Stage 3 (Original vs Shuffled vs Random pairs)."""
    s1 = m6_orth_edge_loadings(
        fb,
        root=root,
        lam=lam,
        top_k_edges=top_edges,
        top_k_heads=top_heads,
        pad_token_id=pad_token_id,
        min_layer=1,
    )
    layer_cache = {}
    edge_decomps = []
    edge_summaries = []
    for e in s1['top_edges']:
        dc = decompose_qk_score_pairs(
            fb,
            layer=e['layer'],
            head=e['head'],
            q_pos=e['q_pos'],
            k_pos=e['k_pos'],
            valid_mask=s1['valid_mask'],
            top_pairs=top_pairs,
            layer_cache=layer_cache,
        )
        edge_decomps.append(dc)
        edge_summaries.append({k: v for k, v in dc.items() if k != 'C_ij'})

    s3 = intervene_qk_shuffled_pairs(
        fb,
        edge_decomps,
        top_pairs=top_pairs,
        ks=ks,
        n_shuffle=n_shuffle,
        n_rand=n_rand,
        seed=seed,
    )

    checks = dict(
        stage1_fwd_err=s1['fwd_err'],
        stage2_x_recon_err=max((d['checks']['x_recon_err'] for d in edge_decomps), default=0.),
        stage2_raw_decomp_err=max((d['checks']['raw_decomp_err'] for d in edge_decomps), default=0.),
        stage2_centered_decomp_err=max((d['checks']['centered_decomp_err'] for d in edge_decomps), default=0.),
        stage2_c_sum_err=max((d['checks']['c_sum_err'] for d in edge_decomps), default=0.),
        stage3_zero_delta_err=s3['checks']['stage3_zero_delta_err'],
        stage3_non_target_row_err=s3['checks']['stage3_non_target_row_err'],
    )
    finite = all(np.isfinite(v) for v in checks.values())
    checks['finite'] = bool(finite)

    return dict(
        root=root,
        stage1=dict(
            root_val=s1['root_val'],
            top_heads=s1['top_heads'],
            top_edges=s1['top_edges'],
            pos_stats=s1['pos_stats'],
        ),
        stage2=dict(edges=edge_summaries),
        stage3=dict(
            ref_concept=s3['ref_concept'],
            ref_margin=s3['ref_margin'],
            ref_pred=s3['ref_pred'],
            cumulative=s3['cumulative'],
        ),
        checks=checks,
    )
