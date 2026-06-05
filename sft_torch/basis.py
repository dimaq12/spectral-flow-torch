from __future__ import annotations

from dataclasses import dataclass

import torch


def as_tensor(x, *, device=None, dtype=None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        out = x
        if device is not None or dtype is not None:
            out = out.to(device=device or out.device, dtype=dtype or out.dtype)
        return out
    return torch.as_tensor(x, device=device, dtype=dtype)


class BasisBackend:
    kind = "base"
    M: int
    N: int

    def build_delta(self, k: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def kernel(self, vecs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def biorthogonal_kernel(self, left_vecs: torch.Tensor, right_vecs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def eigen_tensor(self, vecs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def basis_norm_squared(self) -> float:
        raise NotImplementedError

    @property
    def materialized_elements(self) -> int:
        return self.M * self.N * self.N


class DenseBasis(BasisBackend):
    kind = "dense"

    def __init__(self, basis, *, N: int, device=None, dtype=None):
        self.N = int(N)
        if isinstance(basis, torch.Tensor):
            stack = basis
        else:
            stack = torch.stack([as_tensor(B, device=device, dtype=dtype) for B in basis])
        self.stack = stack.to(device=device or stack.device, dtype=dtype or stack.dtype)
        if self.stack.ndim != 3 or self.stack.shape[1:] != (self.N, self.N):
            raise ValueError(f"basis must have shape (M,{self.N},{self.N}), got {tuple(self.stack.shape)}")
        if not torch.isfinite(self.stack).all():
            raise ValueError("basis contains NaN or Inf")
        self.M = int(self.stack.shape[0])

    def build_delta(self, k: torch.Tensor) -> torch.Tensor:
        return torch.tensordot(k, self.stack, dims=([0], [0]))

    def kernel(self, vecs: torch.Tensor) -> torch.Tensor:
        BsV = torch.matmul(self.stack, vecs)
        return torch.einsum("ni,mni->im", vecs.conj(), BsV).real

    def biorthogonal_kernel(self, left_vecs: torch.Tensor, right_vecs: torch.Tensor) -> torch.Tensor:
        BsR = torch.matmul(self.stack, right_vecs)
        return torch.einsum("ni,mni->im", left_vecs.conj(), BsR)

    def eigen_tensor(self, vecs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(vecs.conj().T, self.stack), vecs)

    def basis_norm_squared(self) -> float:
        return float(torch.sum(torch.linalg.matrix_norm(self.stack, dim=(-2, -1)) ** 2).real.detach().cpu())


class DiagonalBasis(BasisBackend):
    kind = "diagonal"

    def __init__(self, diag_basis, *, N: int, device=None, dtype=None):
        self.diag = as_tensor(diag_basis, device=device, dtype=dtype)
        self.N = int(N)
        if self.diag.ndim != 2 or self.diag.shape[1] != self.N:
            raise ValueError(f"diag_basis must have shape (M,{self.N}), got {tuple(self.diag.shape)}")
        self.M = int(self.diag.shape[0])

    def build_delta(self, k: torch.Tensor) -> torch.Tensor:
        return torch.diag(torch.tensordot(k, self.diag, dims=([0], [0])))

    def kernel(self, vecs: torch.Tensor) -> torch.Tensor:
        power = vecs.abs() ** 2
        return torch.matmul(power.T, self.diag.T).real

    def biorthogonal_kernel(self, left_vecs: torch.Tensor, right_vecs: torch.Tensor) -> torch.Tensor:
        weighted = self.diag[:, :, None] * right_vecs[None, :, :]
        return torch.einsum("ni,mni->im", left_vecs.conj(), weighted)

    def eigen_tensor(self, vecs: torch.Tensor) -> torch.Tensor:
        weighted = self.diag[:, :, None] * vecs[None, :, :]
        return torch.matmul(vecs.conj().T[None, :, :], weighted)

    def basis_norm_squared(self) -> float:
        return float(torch.sum(self.diag.abs() ** 2).real.detach().cpu())

    @property
    def materialized_elements(self) -> int:
        return self.M * self.N


@dataclass(frozen=True)
class EdgeLaplacianBasis(BasisBackend):
    N: int
    edge_index: torch.Tensor

    kind = "edge_laplacian"

    def __post_init__(self):
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2,E)")
        object.__setattr__(self, "M", int(self.edge_index.shape[1]))

    def build_delta(self, k: torch.Tensor) -> torch.Tensor:
        A = torch.zeros((self.N, self.N), device=k.device, dtype=k.dtype)
        u, v = self.edge_index.to(device=k.device)
        A.index_put_((u, u), k, accumulate=True)
        A.index_put_((v, v), k, accumulate=True)
        A.index_put_((u, v), -k, accumulate=True)
        A.index_put_((v, u), -k, accumulate=True)
        return A

    def kernel(self, vecs: torch.Tensor) -> torch.Tensor:
        u, v = self.edge_index.to(device=vecs.device)
        diff = vecs[u, :] - vecs[v, :]
        return (diff.abs() ** 2).T.real

    def biorthogonal_kernel(self, left_vecs: torch.Tensor, right_vecs: torch.Tensor) -> torch.Tensor:
        u, v = self.edge_index.to(device=right_vecs.device)
        diff_l = left_vecs[u, :] - left_vecs[v, :]
        diff_r = right_vecs[u, :] - right_vecs[v, :]
        return torch.einsum("ei,ei->ie", diff_l.conj(), diff_r)

    def eigen_tensor(self, vecs: torch.Tensor) -> torch.Tensor:
        u, v = self.edge_index.to(device=vecs.device)
        diff = vecs[u, :] - vecs[v, :]
        return torch.einsum("ei,ej->eij", diff.conj(), diff).real

    def basis_norm_squared(self) -> float:
        return float(4 * self.M)

    @property
    def materialized_elements(self) -> int:
        return self.M * self.N


def make_basis_backend(basis, *, N: int, device=None, dtype=None) -> BasisBackend:
    if isinstance(basis, BasisBackend):
        return basis
    if isinstance(basis, dict):
        kind = basis.get("kind")
        if kind == "edge_laplacian":
            edge_index = as_tensor(basis["edge_index"], device=device, dtype=torch.long)
            return EdgeLaplacianBasis(N=int(N), edge_index=edge_index)
        if kind == "diagonal":
            return DiagonalBasis(basis["diag"], N=N, device=device, dtype=dtype)
    return DenseBasis(basis, N=N, device=device, dtype=dtype)
