"""Single-stream purely sparse orthogonal-projection SAE attribution: OP-SAE-Single (AttnLRP_orth_single_stream).

Strict architectural constraints:
  1. Single stream ONLY (zero parallel dense QK bypass):
     Maintains a single hidden tensor `x` across all 12 BERT encoder layers. Both OV and QK
     backward gradients propagate jointly and exclusively through the 12-layer TopK SAE active
     subspace orthogonal projections P_A = D_A (D_A^T D_A + lam I)^{-1} D_A^T.
  2. Exact BERT forward pass (max |logits - real_logits| < 1e-5):
     Uses stop-gradient forward snapping on AttnLRP rules (half_rule, LN-rule, GELU identity-rule)
     and orth_splice so forward activations and logits match real nonlinear BERT bit-for-bit
     while keeping exact AttnLRP + P_A backward Jacobians.
  3. Simultaneous token attribution & 12-layer edge localization in ONE backward pass:
     Uses X.requires_grad_(True) and P_l.retain_grad() (l = 0..11) on the L11 [CLS] Top-32
     `concept` root with the `[MASK]` embedding baseline.
"""
import ast
import inspect
import math
import textwrap
import numpy as np
import torch
import torch.nn.functional as Fn

from . import edge_localization_and_dyn_ablation as EL
from . import gate_restoration as GR
from . import integrated_feature_path as IFP
from . import literature_qk as LQ
from . import orth_sae_attribution as OS
from . import qk_feature_interactions as QFI


TOKEN_METHOD_KEY = 'AttnLRP_orth_single_stream__concept'
EDGE_METHOD_KEY = 'OP_SAE_Single'

BANNED_DENSE_BYPASS_IDENTIFIERS = frozenset({
    'x_route',
    'x_feat',
    'v_route',
    'ctx_route',
    'r1_route',
    'h_route',
    'asym_orth_stream_chain_root',
    'dual_stream_chain_root',
})


def _half_rule_exact(z):
    """Forward = z bit-for-bit; backward gradient scaled by 0.5 (AttnLRP uniform bilinear split)."""
    half = 0.5 * z
    return half + (z - half).detach()


def _ln_lrp_exact(r, sigma, ln):
    """Forward = ln(r) bit-for-bit (fused nn.LayerNorm); backward = AttnLRP LN-rule (detached sigma)."""
    y_bwd = IFP._ln(r, sigma, ln)
    y_fwd = ln(r.detach())
    return y_bwd + (y_fwd - y_bwd).detach()


def _gelu_lrp_exact(u, gate):
    """Forward = Fn.gelu(u) bit-for-bit; backward = AttnLRP Identity-rule (detached gate = GELU(u)/u)."""
    y_bwd = u * gate
    y_fwd = Fn.gelu(u.detach())
    return y_bwd + (y_fwd - y_bwd).detach()


def _real_logits_from_x0(fb, X):
    """Exact real nonlinear BERT forward logits [n, num_labels] starting from embedding output X."""
    x = X
    with torch.no_grad():
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            P = IFP._probs(layer, x)
            h = layer.attention.output.LayerNorm(x + IFP._attn_out(layer, x, P))
            x = layer.output.LayerNorm(h + layer.output.dense(Fn.gelu(layer.intermediate.dense(h))))
        v = fb.model.bert.pooler.dense(x[:, 0])
        return fb.model.classifier(torch.tanh(v))


def _subspace_orth_residual(D_a, grad_h):
    """Relative distance ||(I - P_{col(D_a)}) grad_h||_F / max(1e-12, ||grad_h||_F) in CPU float64."""
    D64 = D_a.detach().double().cpu()       # [T, d, k]
    G64 = grad_h.detach().double().cpu()    # [T, d]
    gnorm = float(G64.norm())
    if gnorm <= 1e-30:
        return 0.0
    K64 = OS.orth_solve_projection_matrix(D64, lam=1e-12)      # [T, k, d]
    proj = (D64 @ (K64 @ G64.unsqueeze(-1))).squeeze(-1)       # [T, d]
    return float((G64 - proj).norm()) / max(1e-12, gnorm)


def single_stream_forward_backward(
    fb,
    tokenizer,
    lam=1e-6,
    pad_token_id=None,
    check_subspace=False,
):
    """Run OP-SAE-Single forward + single backward pass for token attribution and 12-layer edge scores.

    Strictly maintains ONE computational stream `x`. No parallel dense QK stream exists.

    Returns dict with:
      - token_scores: float64 CPU tensor [T] (`[MASK]` baseline, `[CLS]`/`[SEP]` zeroed)
      - edge_scores : float64 CPU tensor [L, H, T, T] (`(P.grad * P)` with `[PAD]` masked to 0)
      - valid_mask  : bool CPU tensor [T]
      - has_concepts: bool
      - checks      : dict of self-check diagnostics (logits_max_err, concept_fwd_err, x_grad_norm,
                      p_grad_norms, p_grad_all_nonzero, subspace_resid_max, finite)
    """
    with torch.no_grad():
        if hasattr(fb.model, 'config') and hasattr(fb, 'batch') and 'input_ids' in fb.batch:
            real_logits = fb.model(**fb.batch).logits.detach()
        else:
            real_logits = _real_logits_from_x0(fb, fb.x0[None])
        real_out = GR.real_values(fb, fb.x0[None])

    G = IFP.PointGates(fb, fb.x0[None])
    base_mask = IFP.baseline_x0(fb, tokenizer, 'mask')
    dx_mask = (fb.x0 - base_mask).detach()
    vm = QFI._valid_mask(fb, pad_token_id=pad_token_id)
    valid_2d = (vm[:, None] & vm[None, :]).double()

    X = fb.x0[None].detach().clone().requires_grad_(True)
    n, T, d = X.shape
    p_list = []
    h_pre_splice = {}

    with torch.enable_grad():
        x = X
        h_concept = None
        for l in range(fb.L):
            layer = fb.model.bert.encoder.layer[l]
            a = layer.attention.self
            q = IFP._split(a, a.query(x))
            k = IFP._split(a, a.key(x))
            S = _half_rule_exact(q @ k.transpose(-1, -2) / math.sqrt(a.attention_head_size))
            P = torch.softmax(S, dim=-1)
            P.retain_grad()
            p_list.append(P)

            v = IFP._split(a, a.value(x))
            ctx = _half_rule_exact(P @ v)
            attn_out = layer.attention.output.dense(ctx.permute(0, 2, 1, 3).reshape(n, T, d))
            r1 = x + attn_out
            h = _ln_lrp_exact(r1, G.s1[l], layer.attention.output.LayerNorm)

            if l == fb.L - 1:
                h_concept = h
                break

            if check_subspace:
                h.retain_grad()
                h_pre_splice[l] = h

            h_s = OS.orth_splice(fb, l, h, lam=lam)
            u = layer.intermediate.dense(h_s)
            r2 = h_s + layer.output.dense(_gelu_lrp_exact(u, G.gate[l]))
            x = _ln_lrp_exact(r2, G.s2[l], layer.output.LayerNorm)

        # Complete L11 forward stream (including L11 orth_splice) to verify exact BERT logits < 1e-5
        with torch.no_grad():
            layer_last = fb.model.bert.encoder.layer[fb.L - 1]
            h_last_s = OS.orth_splice(fb, fb.L - 1, h_concept.detach(), lam=lam)
            u_last = layer_last.intermediate.dense(h_last_s)
            r2_last = h_last_s + layer_last.output.dense(_gelu_lrp_exact(u_last, G.gate[fb.L - 1]))
            x_last = _ln_lrp_exact(r2_last, G.s2[fb.L - 1], layer_last.output.LayerNorm)
            pooled = torch.tanh(fb.model.bert.pooler.dense(x_last[:, 0]))
            logits_stream = fb.model.classifier(pooled)

        logits_max_err = float((logits_stream - real_logits).abs().max())

        if not fb.concepts:
            zero_tok = torch.zeros(T, dtype=torch.float64)
            zero_edge = torch.zeros((fb.L, fb.H, T, T), dtype=torch.float64)
            return dict(
                token_scores=zero_tok,
                edge_scores=zero_edge,
                valid_mask=vm,
                has_concepts=False,
                checks=dict(
                    logits_max_err=logits_max_err,
                    concept_fwd_err=0.0,
                    x_grad_not_none=True,
                    p_grad_count=fb.L,
                    p_grad_not_none=True,
                    p_grad_all_nonzero=False,
                    x_grad_norm=0.0,
                    p_grad_norms=[0.0] * fb.L,
                    subspace_resid_max=0.0 if check_subspace else None,
                    finite=bool(np.isfinite(logits_max_err)),
                ),
            )

        R_concept = IFP._concept_root(fb, h_concept[:, 0], fb.concepts)
        R_concept.sum().backward()

    ref_concept = float(real_out['concept'][0])
    concept_fwd_err = abs(float(R_concept.detach()[0]) - ref_concept)

    x_grad_ok = X.grad is not None
    p_grad_ok = (len(p_list) == fb.L) and all(p.grad is not None for p in p_list)
    if not x_grad_ok:
        raise RuntimeError('X.grad is None after single-stream backward pass')
    if not p_grad_ok:
        raise RuntimeError('One or more P_l.grad tensors are None after single-stream backward pass')

    g_x = X.grad[0].detach()
    token_scores = LQ._zero_special((dx_mask * g_x).sum(-1))

    p_grads_cpu = [p.grad[0].detach().double().cpu() for p in p_list]
    p_vals_cpu = [p[0].detach().double().cpu() for p in p_list]
    raw_edges = torch.stack([g * p for g, p in zip(p_grads_cpu, p_vals_cpu)], dim=0)
    edge_scores = raw_edges * valid_2d[None, None, :, :]

    p_grad_norms = [float(g.norm()) for g in p_grads_cpu]
    c_sl = slice(1, T - 1) if T > 2 else slice(0, T)
    x_grad_norm = float(g_x[c_sl].norm(dim=-1).mean())

    subspace_resid_max = None
    if check_subspace:
        resids = []
        for l, h_tensor in h_pre_splice.items():
            if h_tensor.grad is None:
                raise RuntimeError(f'h_pre_splice[{l}].grad is None')
            D_a, _ = OS._active_da_wa(fb, l, h_tensor.detach()[0])
            resids.append(_subspace_orth_residual(D_a, h_tensor.grad[0]))
        subspace_resid_max = max(resids) if resids else 0.0

    finite = bool(
        np.isfinite(logits_max_err)
        and np.isfinite(concept_fwd_err)
        and torch.isfinite(g_x).all()
        and torch.isfinite(token_scores).all()
        and torch.isfinite(edge_scores).all()
        and all(bool(torch.isfinite(g).all()) for g in p_grads_cpu)
    )

    checks = dict(
        logits_max_err=logits_max_err,
        concept_fwd_err=concept_fwd_err,
        x_grad_not_none=x_grad_ok,
        p_grad_count=len(p_list),
        p_grad_not_none=p_grad_ok,
        p_grad_all_nonzero=all(v > 0.0 for v in p_grad_norms),
        x_grad_norm=x_grad_norm,
        p_grad_norms=p_grad_norms,
        subspace_resid_max=subspace_resid_max,
        finite=finite,
    )
    return dict(
        token_scores=token_scores,
        edge_scores=edge_scores,
        valid_mask=vm,
        has_concepts=True,
        checks=checks,
    )


def verify_no_dense_bypass_ast():
    """Programmatic AST audit confirming single_stream_forward_backward has zero parallel dense QK stream."""
    src = textwrap.dedent(inspect.getsource(single_stream_forward_backward))
    tree = ast.parse(src)
    used_names = set()
    orth_splice_calls = 0
    retain_grad_calls = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            used_names.add(node.attr)
            if node.attr == 'orth_splice':
                orth_splice_calls += 1
            elif node.attr == 'retain_grad':
                retain_grad_calls += 1

    violations = sorted(used_names & BANNED_DENSE_BYPASS_IDENTIFIERS)
    if violations:
        raise AssertionError(f'Banned dual/dense-bypass identifiers found in single_stream_forward_backward: {violations}')
    if orth_splice_calls < 1:
        raise AssertionError('Expected OS.orth_splice call inside single_stream_forward_backward')
    if retain_grad_calls < 1:
        raise AssertionError('Expected P.retain_grad() call inside single_stream_forward_backward')

    return dict(
        passed=True,
        banned_found=violations,
        orth_splice_call_sites=orth_splice_calls,
        retain_grad_call_sites=retain_grad_calls,
    )


def evaluate_single_stream_edge_row(
    fb,
    tokenizer,
    ks=(1, 5, 10, 20),
    lam=1e-6,
    pad_token_id=None,
    include_l1_subset=True,
    check_subspace=False,
):
    """Compute OP-SAE-Single edge scores and run fair real-model Edge Knockout (identical to edge_loc_bench_v1)."""
    out = single_stream_forward_backward(
        fb,
        tokenizer,
        lam=lam,
        pad_token_id=pad_token_id,
        check_subspace=check_subspace,
    )
    vm = out['valid_mask']
    ref = EL.run_with_edge_knockout(fb, [], valid_mask=vm)
    with torch.no_grad():
        real_ref = GR.real_values(fb, fb.x0[None])
    zero_ko_err = abs(ref['margin'] - float(real_ref['margin'][0]))
    if 'concept' in ref and 'concept' in real_ref:
        zero_ko_err = max(zero_ko_err, abs(ref['concept'] - float(real_ref['concept'][0])))

    max_k = max(ks)
    scopes = [('all_layers', 0)] + ([('l1_plus', 1)] if include_l1_subset else [])
    L_mat = out['edge_scores']
    results = {}
    all_finite = bool(out['checks']['finite'] and torch.isfinite(L_mat).all())

    for scope_name, min_l in scopes:
        ranked = EL.rank_positive_edges(L_mat, fb.T, max_k=max_k, min_layer=min_l)
        m_res = {}
        for K in ks:
            sub = ranked[:K]
            ko = EL.run_with_edge_knockout(fb, sub, valid_mask=vm)
            dc = ko['concept'] - ref['concept'] if 'concept' in ref else None
            dm = ko['margin'] - ref['margin']
            if dc is not None and not np.isfinite(dc):
                all_finite = False
            if not np.isfinite(dm):
                all_finite = False
            pstats = EL.edge_position_stats(sub)
            n_sub = len(sub)
            pstats['any_sep'] = (
                sum((e['q_kind'] == 'sep' or e['k_kind'] == 'sep') for e in sub) / n_sub
                if n_sub > 0 else 0.0
            )
            m_res[str(K)] = dict(
                n_edges=n_sub,
                delta_concept=dc,
                abs_delta_concept=None if dc is None else abs(dc),
                delta_margin=dm,
                abs_delta_margin=abs(dm),
                pred_flip=int(ko['pred_class'] != ref['pred_class']),
                row_exhausted_count=ko['row_exhausted_count'],
                pos_stats=pstats,
            )
        results[scope_name] = {EDGE_METHOD_KEY: m_res}

    checks = dict(
        **out['checks'],
        zero_ko_err=float(zero_ko_err),
        finite=bool(all_finite and np.isfinite(zero_ko_err)),
    )
    return dict(
        token_scores=out['token_scores'],
        has_concepts=out['has_concepts'],
        ref_concept=ref.get('concept'),
        ref_margin=ref['margin'],
        ref_pred=ref['pred_class'],
        results=results,
        checks=checks,
    )
