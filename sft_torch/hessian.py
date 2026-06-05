from __future__ import annotations

import torch

from .core import OperatorFamily, _eig_biorthogonal


def hessian_analytic(family: OperatorFamily, k0: torch.Tensor | None = None) -> torch.Tensor:
    """Analytic second-order eigenvalue Hessian, shape ``(N,M,M)``."""
    if not family.hermitian:
        return hessian_biorthogonal(family, k0=k0)
    if k0 is None:
        k0 = torch.zeros(family.M, device=family.device, dtype=family.dtype)
    lam, vecs = family.eigensystem(k0)
    if family.M == 0:
        return torch.empty((family.N, 0, 0), device=family.device, dtype=family.dtype)
    VBV = family._basis_backend.eigen_tensor(vecs)
    denom = lam[:, None] - lam[None, :]
    eps = torch.finfo(family.dtype).eps * 128
    gap_inv = torch.where(denom.abs() < eps, torch.zeros_like(denom), 1.0 / denom)
    gap_inv.fill_diagonal_(0.0)
    H = torch.empty((family.N, family.M, family.M), device=family.device, dtype=family.dtype)
    for i in range(family.N):
        H[i] = 2.0 * (VBV[:, i, :] * gap_inv[i]) @ VBV[:, :, i].T
    return H.real


def hessian_biorthogonal(family: OperatorFamily, k0: torch.Tensor | None = None) -> torch.Tensor:
    """Biorthogonal non-self-adjoint eigenvalue Hessian."""
    if k0 is None:
        A = family.A0 if family.biorthogonal is None else family.build(family.reference.k_ref)
    else:
        A = family.build(k0)
    lam, right, left, _overlap = _eig_biorthogonal(A)
    if family.M == 0:
        return torch.empty((family.N, 0, 0), device=family.device, dtype=family.dtype)
    basis = family.dense_basis_stack()
    BR = torch.matmul(basis, right)
    C = torch.einsum("ni,mnj->imj", left.conj(), BR)
    H = torch.zeros((family.N, family.M, family.M), device=family.device, dtype=family.dtype)
    eps = torch.finfo(lam.real.dtype).eps * 128
    for i in range(family.N):
        for m in range(family.N):
            if i == m or torch.abs(lam[i] - lam[m]) < eps:
                continue
            gap = lam[i] - lam[m]
            H[i] = H[i] + (C[i, :, m][:, None] * C[m, :, i][None, :] + C[i, :, m][None, :] * C[m, :, i][:, None]) / gap
    return H


def stability_diagnostics(family: OperatorFamily) -> dict[str, float]:
    """Cheap non-normal stability diagnostics at the current reference state."""
    lam = family.lam0
    if family.hermitian or family.left_vecs is None:
        left = family.right_vecs
        right = family.right_vecs
    else:
        left = family.left_vecs
        right = family.right_vecs
    denom = torch.abs(lam[:, None] - lam[None, :])
    mask = ~torch.eye(family.N, device=family.device, dtype=torch.bool)
    gaps = denom[mask]
    min_gap = torch.min(gaps) if gaps.numel() else torch.full((), float("inf"), device=family.device, dtype=lam.real.dtype)
    left_norm = torch.linalg.vector_norm(left, dim=0)
    right_norm = torch.linalg.vector_norm(right, dim=0)
    k_bio = (left_norm * right_norm).real
    return {
        "min_gap": float(min_gap.real.detach().cpu()),
        "K_bio": float(torch.max(k_bio).detach().cpu()),
        "eigvec_condition_proxy": float((torch.max(k_bio) / torch.clamp(torch.min(k_bio), min=torch.finfo(k_bio.dtype).eps)).detach().cpu()),
    }


def cheap_c_h_proxy(family: OperatorFamily) -> float:
    """Theory C_H' proxy: gap/biorthogonal-norm upper controller for continuation."""
    if family.N <= 1 or family.M == 0:
        return 0.0
    lam = family.lam0
    if family.hermitian or family.left_vecs is None:
        left = family.right_vecs
        right = family.right_vecs
    else:
        left = family.left_vecs
        right = family.right_vecs
    beta = torch.as_tensor(family._basis_backend.basis_norm_squared(), device=family.device, dtype=lam.real.dtype)
    left_norm = torch.linalg.vector_norm(left, dim=0).real
    right_norm = torch.linalg.vector_norm(right, dim=0).real
    weights = left_norm * right_norm
    denom = torch.abs(lam[:, None] - lam[None, :]).real
    eps = torch.finfo(denom.dtype).eps * 128
    ratio = (weights[None, :] / torch.clamp(denom, min=eps))
    ratio.fill_diagonal_(0.0)
    proxy_i = 2.0 * beta * weights * torch.sum(ratio, dim=1)
    return float(torch.max(proxy_i).detach().cpu())


def spectral_curvature(family: OperatorFamily) -> torch.Tensor:
    H = hessian_analytic(family)
    return H.abs().amax() if H.numel() else torch.zeros((), device=family.device, dtype=family.dtype)
