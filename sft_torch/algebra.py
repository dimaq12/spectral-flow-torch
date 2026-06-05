from __future__ import annotations

from dataclasses import dataclass

import torch

from .core import OperatorFamily


@dataclass(frozen=True)
class JordanFingerprint:
    algebraic_multiplicity: int
    geometric_multiplicity: int
    nilpotent_index: int


def _dense_basis_stack(family: OperatorFamily) -> torch.Tensor:
    eye = torch.eye(family.M, device=family.device, dtype=family.dtype)
    return torch.stack([family._basis_backend.build_delta(eye[j]) for j in range(family.M)])


def direct_sum(left: OperatorFamily, right: OperatorFamily) -> OperatorFamily:
    """Block-diagonal direct sum of two operator families."""
    dtype = torch.promote_types(left.dtype, right.dtype)
    device = left.device
    A0 = torch.block_diag(left.A0.to(device=device, dtype=dtype), right.A0.to(device=device, dtype=dtype))
    left_basis = _dense_basis_stack(left).to(device=device, dtype=dtype)
    right_basis = _dense_basis_stack(right).to(device=device, dtype=dtype)
    zeros_lr = torch.zeros((left.M, right.N, right.N), device=device, dtype=dtype)
    zeros_rl = torch.zeros((right.M, left.N, left.N), device=device, dtype=dtype)
    basis = torch.cat(
        [
            torch.stack([torch.block_diag(left_basis[j], zeros_lr[j]) for j in range(left.M)]),
            torch.stack([torch.block_diag(zeros_rl[j], right_basis[j]) for j in range(right.M)]),
        ],
        dim=0,
    )
    return OperatorFamily(A0, basis, device=device, dtype=dtype, hermitian=left.hermitian and right.hermitian)


def tensor_sum(left: OperatorFamily, right: OperatorFamily) -> OperatorFamily:
    """Kronecker/tensor sum family ``A⊗I + I⊗B`` with concatenated parameters."""
    dtype = torch.promote_types(left.dtype, right.dtype)
    device = left.device
    I_left = torch.eye(left.N, device=device, dtype=dtype)
    I_right = torch.eye(right.N, device=device, dtype=dtype)
    A0 = torch.kron(left.A0.to(device=device, dtype=dtype), I_right) + torch.kron(I_left, right.A0.to(device=device, dtype=dtype))
    left_basis = _dense_basis_stack(left).to(device=device, dtype=dtype)
    right_basis = _dense_basis_stack(right).to(device=device, dtype=dtype)
    basis = torch.cat(
        [
            torch.stack([torch.kron(left_basis[j], I_right) for j in range(left.M)]),
            torch.stack([torch.kron(I_left, right_basis[j]) for j in range(right.M)]),
        ],
        dim=0,
    )
    return OperatorFamily(A0, basis, device=device, dtype=dtype, hermitian=left.hermitian and right.hermitian)


def jordan_block(order: int, *, dtype=torch.complex128, device=None) -> torch.Tensor:
    q = int(order)
    if q <= 1:
        raise ValueError("order must be > 1")
    J = torch.zeros((q, q), dtype=dtype, device=device)
    idx = torch.arange(q - 1, device=device)
    J[idx, idx + 1] = 1.0
    return J


def jordan_fingerprint(A, *, tol: float = 1e-8) -> JordanFingerprint:
    M = torch.as_tensor(A)
    vals = torch.linalg.eigvals(M)
    target = vals[torch.argmin(torch.abs(vals))]
    N = M - target * torch.eye(M.shape[0], dtype=M.dtype, device=M.device)
    rank = torch.linalg.matrix_rank(N, tol=tol)
    geom = int(M.shape[0] - rank)
    power = N.clone()
    nil_idx = 1
    while nil_idx <= M.shape[0]:
        if torch.linalg.matrix_norm(power) < tol:
            break
        power = power @ N
        nil_idx += 1
    return JordanFingerprint(
        algebraic_multiplicity=int(M.shape[0]),
        geometric_multiplicity=geom,
        nilpotent_index=int(nil_idx),
    )


def jordan_fuse(order: int, *, dtype=torch.complex128, device=None) -> torch.Tensor:
    """Return a single fused Jordan block of the requested EP order."""
    return jordan_block(order, dtype=dtype, device=device)


def multi_jordan_fuse(*orders: int, dtype=torch.complex128, device=None) -> torch.Tensor:
    if not orders:
        raise ValueError("at least one order is required")
    blocks = [jordan_fuse(order, dtype=dtype, device=device) for order in orders]
    return torch.block_diag(*blocks)
