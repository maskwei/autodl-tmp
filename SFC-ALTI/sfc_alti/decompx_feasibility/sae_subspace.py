"""Existing TopK SAE loader & dynamic active subspace operators for Experiments 1-3.

Reuses existing pre-trained TopK SAE checkpoints without retraining or modifying weights.
Explicitly verifies the actual hook site: `bert.encoder.layer[l].attention.output.LayerNorm`.

Distinguishes strictly between:
  - SAE-Orth:  Exact orthogonal projection P_A = U_A U_A^T via QR/SVD of D_A.
  - OP-SAE:    Existing regularized projection P_A^lam = D_A (D_A^T D_A + lam I)^{-1} D_A^T.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..io_utils import read_json
from ..orth_sae_attribution import orth_solve_projection_matrix
from ..topk_sae import TopKSAE, completion_path, load_any_sae, sae_set_root


SUBSPACE_METHODS = (
    "Dense",
    "SAE-Vanilla",
    "SAE-SpecNorm",
    "PCA",
    "RandomOrth",
    "TopK-Neuron",
    "SAE-Orth",
    "OP-SAE",
    "Oracle-SVD",
)


@dataclass
class SubspaceOperator:
    """Per-position linear operator on R^d representing a subspace projection or SAE Jacobian.

    Stores factored forms [T, d, k] (left) and [T, k, d] (right) so that
    application to C [T_pos, T_src, d] is performed without materializing [T, d, d]:
        C_hat[i, t] = left[i] @ (right[i] @ C[i, t])
    For Dense, left=None, right=None (identity).
    """

    method: str
    rank: int
    left: Optional[torch.Tensor]          # [T, d, k] (e.g. U_A or D_A)
    right: Optional[torch.Tensor]         # [T, k, d] (e.g. U_A^T, K_mat, or W_{e,A})
    active_indices: Optional[torch.Tensor] = None  # [T, k]
    active_mask: Optional[torch.Tensor] = None     # [T, k] bool
    spectral_scale: Optional[torch.Tensor] = None  # [T] used by SAE-SpecNorm
    diagnostics: Optional[Dict[str, Any]] = None
    effective_ranks: Optional[torch.Tensor] = None


def verify_sae_hook_alignment(model, sae_hook_name: str = "attention_output_ln") -> Dict[str, Any]:
    """Verify exact PyTorch module path of the existing SAE hook in BERT."""
    L = model.config.num_hidden_layers
    d = model.config.hidden_size
    m = model.config.intermediate_size
    hook_paths = []
    for l in range(L):
        layer = model.bert.encoder.layer[l]
        ln1 = layer.attention.output.LayerNorm
        if ln1.normalized_shape != (d,):
            raise ValueError(f"Layer {l} attention.output.LayerNorm shape mismatch: {ln1.normalized_shape} vs ({d},)")
        hook_paths.append(f"bert.encoder.layer[{l}].attention.output.LayerNorm")
    return {
        "sae_hook_config": sae_hook_name,
        "num_layers": L,
        "hidden_size": d,
        "intermediate_size": m,
        "hook_module_paths": hook_paths,
        "is_ffn_input": True,
        "is_ffn_output": False,
        "operations_between_adjacent_hooks": [
            "layer[l].intermediate.dense (W1, b1)",
            "GELU (GeLU_ZO in DecompX)",
            "layer[l].output.dense (W2, b2)",
            "Residual add with h^(l)",
            "layer[l].output.LayerNorm (LN2)",
            "layer[l+1].attention.self (cross-position mixing via P^(l+1), V, O)",
            "Residual add with x^(l+1)",
            "layer[l+1].attention.output.LayerNorm (LN1)",
        ],
    }


def load_existing_topk_saes(
    run_base: Path,
    cfg: Dict[str, Any],
    model_metadata: Dict[str, Any],
    device: str | torch.device,
    sae_set: str = "topk_k64_x16",
    layers: Optional[Sequence[int]] = None,
    expected_k: Optional[int] = None,
    expected_dict_size: Optional[int] = None,
) -> Dict[int, TopKSAE]:
    """Load existing pre-trained TopK SAEs via project-standard hash-checked loader and fold input_scale."""
    L = int(model_metadata["layers"])
    target_layers = list(range(L)) if layers is None else [int(l) for l in layers]
    saes: Dict[int, TopKSAE] = {}
    root = sae_set_root(Path(run_base), sae_set)
    if not root.exists():
        raise FileNotFoundError(f"SAE set directory not found: {root}")
    for l in target_layers:
        cpath = completion_path(Path(run_base), cfg, l, sae_set=sae_set)
        if not cpath.exists():
            raise FileNotFoundError(f"Missing SAE completion file for layer {l}: {cpath}")
        comp = read_json(cpath)
        if (comp.get("arch") != "topk" or comp.get("layer") != l
                or comp.get("hook") != "attention.output.LayerNorm"
                or comp.get("activation_dim") != model_metadata["hidden_size"]):
            raise ValueError(f"Unexpected SAE architecture, layer, hook or width in {cpath}")
        sae = load_any_sae(comp, model_metadata, device)
        if (sae.k_int != comp["k"] or sae.dict_size != comp["dict_size"]
                or (expected_k is not None and sae.k_int != expected_k)
                or (expected_dict_size is not None and sae.dict_size != expected_dict_size)):
            raise ValueError(f"SAE checkpoint TopK or dictionary width mismatch: {cpath}")
        if hasattr(sae, "fold_scale"):
            sae.fold_scale()
        saes[l] = sae.eval().requires_grad_(False)
    return saes


def extract_active_sae_subspace(
    sae: TopKSAE,
    h_clean: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Extract dynamic active TopK feature set A_i = TopK(W_e(h_i - b_dec) + b_e) and D_{i,A}, W_{e,A}.

    Args:
      sae:     TopKSAE with input_scale folded (= 1.0).
      h_clean: [T, d] post-LN1 clean hidden activations.
    Returns:
      dict with:
        - z:           [T, M] sparse activations
        - vals:        [T, k] top-k values
        - indices:     [T, k] active feature indices
        - mask:        [T, k] boolean mask (vals > 0)
        - D_a:         [T, d, k] active decoder columns (masked to 0 where inactive)
        - W_a:         [T, k, d] active encoder rows (masked to 0 where inactive)
    """
    if hasattr(sae, "input_scale") and float(sae.input_scale) != 1.0:
        raise ValueError("TopK SAE input_scale must be folded (= 1.0) before subspace extraction")
    with torch.no_grad():
        z = sae.encode(h_clean.detach())
        k = int(sae.k_int)
        vals, idx = torch.topk(z, k=k, dim=-1)
        mask = vals > 0
        D_weight = sae.decoder.weight         # [d, M]
        W_weight = sae.encoder.weight         # [M, d]
        D_a = D_weight[:, idx].movedim(0, -2) * mask.unsqueeze(-2).to(D_weight.dtype)  # [T, d, k]
        W_a = W_weight[idx] * mask.unsqueeze(-1).to(W_weight.dtype)                    # [T, k, d]
    return {
        "z": z,
        "vals": vals,
        "indices": idx,
        "mask": mask,
        "D_a": D_a,
        "W_a": W_a,
    }


def compute_decoder_matrix_stats(D_a: torch.Tensor, rank_tol: float = 1e-5) -> Dict[str, float]:
    """Compute numerical rank and condition number statistics of active decoder matrices D_a [T, d, k]."""
    with torch.no_grad():
        D64 = D_a.detach().double().cpu()
        svals = torch.linalg.svdvals(D64)  # [T, min(d, k)]
        smax = svals[:, 0]
        # Effective rank: singular values > rank_tol * smax
        thresh = (rank_tol * smax).unsqueeze(-1)
        eff_ranks = (svals > thresh).sum(dim=-1).double()
        # Condition number over nonzero singular values
        conds = []
        for t in range(svals.shape[0]):
            nz = svals[t][svals[t] > max(1e-12, rank_tol * float(smax[t]))]
            if nz.numel() > 0:
                conds.append(float(nz[0] / nz[-1]))
            else:
                conds.append(float("inf"))
        finite_conds = [c for c in conds if c != float("inf")]
    return {
        "mean_numerical_rank": float(eff_ranks.mean().item()),
        "min_numerical_rank": float(eff_ranks.min().item()),
        "max_numerical_rank": float(eff_ranks.max().item()),
        "mean_condition_number": float(sum(finite_conds) / max(1, len(finite_conds))),
        "max_condition_number": float(max(finite_conds)) if finite_conds else None,
        "mean_sigma_max": float(smax.mean().item()),
    }


def _orthonormal_basis_qr(D_a: torch.Tensor, rank_tol: float = 1e-6) -> torch.Tensor:
    """Compute exact orthonormal basis U_i [T, d, k] for col(D_{i,A}) via SVD/QR in float64."""
    D64 = D_a.detach().double().cpu()
    # SVD handles rank-deficient D_a (e.g. inactive zero columns) cleanly without arbitrary basis vectors
    U, S, _ = torch.linalg.svd(D64, full_matrices=False)  # U: [T, d, k], S: [T, k]
    smax = S[:, :1].clamp_min(1e-12)
    valid = (S > rank_tol * smax).unsqueeze(1).to(U.dtype)
    U_clean = U * valid
    return U_clean.to(device=D_a.device, dtype=D_a.dtype)


def _sae_vanilla_spectral_norm(D_a: torch.Tensor, W_a: torch.Tensor) -> torch.Tensor:
    """Exact spectral norm sigma_max(D_a @ W_a) per position via reduced QR in float64."""
    D64 = D_a.detach().double().cpu()
    W64 = W_a.detach().double().cpu()
    _, R_d = torch.linalg.qr(D64, mode="reduced")
    _, R_w = torch.linalg.qr(W64.transpose(-1, -2), mode="reduced")
    sv = torch.linalg.svdvals(R_d @ R_w.transpose(-1, -2))
    return sv[..., 0].to(device=D_a.device, dtype=D_a.dtype)


def build_subspace_operator(
    method: str,
    h_clean: torch.Tensor,
    rank: int,
    sae: Optional[TopKSAE] = None,
    lam: float = 1e-6,
    pca_basis: Optional[torch.Tensor] = None,
    contributions_for_oracle: Optional[torch.Tensor] = None,
    seed: int = 42,
    eps: float = 1e-12,
    rank_by_position: Optional[torch.Tensor] = None,
    record_diagnostics: bool = True,
) -> SubspaceOperator:
    """Build a factored [T, d, k] x [T, k, d] subspace operator for one layer.

    Args:
      method: one of SUBSPACE_METHODS.
      h_clean: [T, d] clean activation at hook site.
      rank: target subspace dimension k.
      sae: TopKSAE (required for SAE-* and OP-SAE methods).
      lam: ridge regularization for OP-SAE P_A^lam = D_A (D_A^T D_A + lam I)^{-1} D_A^T.
      pca_basis: [d, k] orthonormal PCA basis (required for 'PCA').
      contributions_for_oracle: [T, T_src, d] dense contributions (required ONLY for 'Oracle-SVD').
      seed: deterministic seed for 'RandomOrth'.
    """
    if method not in SUBSPACE_METHODS:
        raise ValueError(f"Unknown subspace method {method!r}; expected one of {SUBSPACE_METHODS}")

    T, d = h_clean.shape
    device, dtype = h_clean.device, h_clean.dtype
    k = min(int(rank), d)
    if k < 1:
        raise ValueError("Rank must be positive")

    if method == "Dense":
        return SubspaceOperator(method="Dense", rank=d, left=None, right=None)

    if method in ("SAE-Vanilla", "SAE-SpecNorm", "SAE-Orth", "OP-SAE"):
        if sae is None:
            raise ValueError(f"Method {method!r} requires a loaded TopKSAE")
        info = extract_active_sae_subspace(sae, h_clean)
        D_a, W_a = info["D_a"], info["W_a"]
        k_eff = D_a.shape[-1]
        if k != k_eff:
            raise ValueError(f"Requested rank {k} differs from SAE TopK {k_eff}")
        diag = compute_decoder_matrix_stats(D_a) if record_diagnostics else {}
        ranks = active_decoder_ranks(D_a) if record_diagnostics else None

        if method == "SAE-Vanilla":
            return SubspaceOperator(
                method=method,
                rank=k_eff,
                left=D_a,
                right=W_a,
                active_indices=info["indices"],
                active_mask=info["mask"],
                diagnostics=diag, effective_ranks=ranks,
            )

        if method == "SAE-SpecNorm":
            smax = _sae_vanilla_spectral_norm(D_a, W_a).clamp_min(eps)
            W_scaled = W_a / smax.view(T, 1, 1)
            diag["mean_jacobian_smax"] = float(smax.mean().item())
            return SubspaceOperator(
                method=method,
                rank=k_eff,
                left=D_a,
                right=W_scaled,
                active_indices=info["indices"],
                active_mask=info["mask"],
                spectral_scale=smax,
                diagnostics=diag, effective_ranks=ranks,
            )

        if method == "SAE-Orth":
            U_a = _orthonormal_basis_qr(D_a)
            return SubspaceOperator(
                method=method,
                rank=k_eff,
                left=U_a,
                right=U_a.transpose(-1, -2),
                active_indices=info["indices"],
                active_mask=info["mask"],
                diagnostics=diag, effective_ranks=(U_a.norm(dim=-2) > 0).sum(-1),
            )

        # OP-SAE: exact match to existing orth_sae_attribution.py P_A^lam
        K_mat = orth_solve_projection_matrix(D_a, lam=lam)  # [T, k, d]
        diag["lam"] = float(lam)
        return SubspaceOperator(
            method=method,
            rank=k_eff,
            left=D_a,
            right=K_mat,
            active_indices=info["indices"],
            active_mask=info["mask"],
            diagnostics=diag, effective_ranks=ranks,
        )

    if method == "PCA":
        if pca_basis is None:
            raise ValueError("Method 'PCA' requires pre-fitted pca_basis [d, k]")
        U = pca_basis[:, :k].to(device=device, dtype=dtype)  # [d, k]
        U_exp = _restrict_basis(U.unsqueeze(0).expand(T, d, U.shape[-1]), rank_by_position)
        return SubspaceOperator(
            method="PCA",
            rank=U.shape[-1],
            left=U_exp,
            right=U_exp.transpose(-1, -2), effective_ranks=rank_by_position,
        )

    if method == "RandomOrth":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        G = torch.randn(T, d, k, generator=gen, dtype=torch.float64)
        U, _ = torch.linalg.qr(G, mode="reduced")  # [T, d, k]
        U_dev = _restrict_basis(U.to(device=device, dtype=dtype), rank_by_position)
        return SubspaceOperator(
            method="RandomOrth",
            rank=k,
            left=U_dev,
            right=U_dev.transpose(-1, -2), effective_ranks=rank_by_position,
        )

    if method == "TopK-Neuron":
        _, idx = torch.topk(h_clean.detach().abs(), k=k, dim=-1)  # [T, k]
        U = torch.zeros(T, d, k, device=device, dtype=dtype)
        pos_idx = torch.arange(T, device=device).unsqueeze(-1).expand(T, k)
        col_idx = torch.arange(k, device=device).unsqueeze(0).expand(T, k)
        U[pos_idx, idx, col_idx] = 1.0
        U = _restrict_basis(U, rank_by_position)
        return SubspaceOperator(
            method="TopK-Neuron",
            rank=k,
            left=U,
            right=U.transpose(-1, -2),
            active_indices=idx, effective_ranks=rank_by_position,
        )

    if method == "Oracle-SVD":
        if contributions_for_oracle is None:
            raise ValueError("Method 'Oracle-SVD' requires dense contributions [T, T_src, d]")
        # Per-position optimal rank-k subspace of C[i] in R^{T_src x d}
        # Right singular vectors Vh[:k]^T in R^{d x r} minimize ||C[i] - C[i] U U^T||_F
        C64 = contributions_for_oracle.detach().double().cpu()  # [T, T_src, d]
        _, _, Vh = torch.linalg.svd(C64, full_matrices=False)   # Vh: [T, min(T_src, d), d]
        r_avail = min(k, Vh.shape[1])
        U_oracle = torch.zeros(T, d, k, dtype=torch.float64)
        U_oracle[:, :, :r_avail] = Vh[:, :r_avail, :].transpose(-1, -2)
        U_dev = _restrict_basis(U_oracle.to(device=device, dtype=dtype), rank_by_position)
        return SubspaceOperator(
            method="Oracle-SVD",
            rank=r_avail,
            left=U_dev,
            right=U_dev.transpose(-1, -2),
            diagnostics={"note": "Oracle upper bound using full dense contributions; not a fast algorithm"},
            effective_ranks=None if rank_by_position is None else rank_by_position.clamp_max(r_avail),
        )

    raise AssertionError(f"Unhandled method: {method}")


def active_decoder_ranks(D_a: torch.Tensor) -> torch.Tensor:
    s = torch.linalg.svdvals(D_a.detach().double().cpu())
    return (s > 1e-6 * s[:, :1].clamp_min(1e-12)).sum(-1).to(D_a.device)


def _restrict_basis(basis: torch.Tensor, ranks: Optional[torch.Tensor]) -> torch.Tensor:
    if ranks is None:
        return basis
    columns = torch.arange(basis.shape[-1], device=basis.device)
    return basis * (columns < ranks[:, None]).unsqueeze(1)


def apply_subspace_to_contributions(
    op: SubspaceOperator,
    C: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply factored operator op to C [T_pos, T_src, d].

    Returns:
      (C_hat [T_pos, T_src, d], Z [T_pos, T_src, k] or None for Dense).
    """
    if op.left is None or op.right is None:
        return C, None
    # Z[i, t, r] = sum_d right[i, r, d] * C[i, t, d]
    Z = torch.einsum("ird,itd->itr", op.right, C)
    # C_hat[i, t, d] = sum_r left[i, d, r] * Z[i, t, r]
    C_hat = torch.einsum("idr,itr->itd", op.left, Z)
    return C_hat, Z


def apply_subspace_to_hidden(
    op: SubspaceOperator,
    h: torch.Tensor,
) -> torch.Tensor:
    """Apply factored operator op to aggregated hidden states h [T, d]."""
    if op.left is None or op.right is None:
        return h
    z = torch.einsum("ird,id->ir", op.right, h)
    return torch.einsum("idr,ir->id", op.left, z)
