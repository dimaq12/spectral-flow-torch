from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BridgeState:
    lam: torch.Tensor
    left_vecs: torch.Tensor
    right_vecs: torch.Tensor
    W: torch.Tensor


def eig_biorthogonal(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lam, right = torch.linalg.eig(A)
    lam_left, left_raw = torch.linalg.eig(A.conj().T)
    remaining = list(range(lam_left.numel()))
    order: list[int] = []
    for value in lam:
        distances = torch.abs(lam_left[remaining].conj() - value)
        local = int(torch.argmin(distances).detach().cpu())
        order.append(remaining.pop(local))
    left = left_raw[:, order].clone()
    for i in range(lam.numel()):
        denom = left[:, i].conj() @ right[:, i]
        left[:, i] = left[:, i] / denom.conj()
    return lam, left, right


def biorthogonal_kernel(left: torch.Tensor, right: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    BR = torch.matmul(basis, right)
    return torch.einsum("ni,mni->im", left.conj(), BR)


def bridge_state(A0: torch.Tensor, basis: torch.Tensor) -> BridgeState:
    lam, left, right = eig_biorthogonal(A0)
    W = biorthogonal_kernel(left, right, basis)
    return BridgeState(lam=lam, left_vecs=left, right_vecs=right, W=W)


def finite_difference_W(A0: torch.Tensor, basis: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    state = bridge_state(A0, basis)
    cols = []
    for B in basis:
        lam_eps = torch.linalg.eigvals(A0 + eps * B)
        matched = []
        remaining = list(range(lam_eps.numel()))
        for base in state.lam:
            distances = torch.abs(lam_eps[remaining] - base)
            local = int(torch.argmin(distances).detach().cpu())
            matched.append(lam_eps[remaining.pop(local)])
        cols.append((torch.stack(matched) - state.lam) / eps)
    return torch.stack(cols, dim=1)


def biorthogonal_hessian(A0: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    lam, left, right = eig_biorthogonal(A0)
    BR = torch.matmul(basis, right)
    C = torch.einsum("ni,mnj->imj", left.conj(), BR)
    N, M = lam.numel(), basis.shape[0]
    H = torch.zeros((N, M, M), dtype=A0.dtype, device=A0.device)
    for i in range(N):
        for m in range(N):
            if i == m:
                continue
            gap = lam[i] - lam[m]
            H[i] = H[i] + (C[i, :, m][:, None] * C[m, :, i][None, :] + C[i, :, m][None, :] * C[m, :, i][:, None]) / gap
    return H


def pt_2x2(gamma: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.complex128
    A0 = torch.tensor([[1j * gamma, 1.0], [1.0, -1j * gamma]], dtype=dtype)
    B_gamma = torch.tensor([[1j, 0.0], [0.0, -1j]], dtype=dtype)
    B_bias = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=dtype)
    return A0, torch.stack([B_gamma, B_bias])


def run_bridge_smoke() -> dict[str, float]:
    A0, basis = pt_2x2(gamma=0.2)
    state = bridge_state(A0, basis)
    fd = finite_difference_W(A0, basis, eps=1e-7)
    W_error = float(torch.max(torch.abs(state.W - fd)).detach().cpu())
    H = biorthogonal_hessian(A0, basis)
    near_ep, basis_ep = pt_2x2(gamma=0.95)
    H_ep = biorthogonal_hessian(near_ep, basis_ep)
    blowup = float((torch.linalg.vector_norm(H_ep) / torch.linalg.vector_norm(H)).real.detach().cpu())
    return {"W_fd_error": W_error, "hessian_ep_blowup": blowup}


if __name__ == "__main__":
    print(run_bridge_smoke())
