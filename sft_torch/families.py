from __future__ import annotations

import math

import torch

from .basis import EdgeLaplacianBasis
from .core import OperatorFamily


def random(
    N: int,
    M: int,
    *,
    seed: int = 0,
    scale: float = 1.0,
    device: str | torch.device | None = None,
    dtype=torch.float64,
) -> OperatorFamily:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((N, N), generator=gen, dtype=dtype)
    A0 = (A + A.T) / 2.0
    basis = []
    for _ in range(M):
        B = torch.randn((N, N), generator=gen, dtype=dtype)
        basis.append(scale * (B + B.T) / (2.0 * math.sqrt(max(N, 1))))
    return OperatorFamily(A0.to(device=device), torch.stack(basis).to(device=device), device=device, dtype=dtype)


def diagonal(
    N: int,
    M: int | None = None,
    *,
    device: str | torch.device | None = None,
    dtype=torch.float64,
) -> OperatorFamily:
    M = N if M is None else min(int(M), int(N))
    A0 = torch.eye(N, device=device, dtype=dtype)
    diag = torch.zeros((M, N), device=device, dtype=dtype)
    diag[torch.arange(M), torch.arange(M)] = 1.0
    return OperatorFamily(A0, {"kind": "diagonal", "diag": diag}, device=device, dtype=dtype)


def avoided_crossing_2x2(
    Delta: float = 0.3,
    *,
    device: str | torch.device | None = None,
    dtype=torch.float64,
) -> OperatorFamily:
    A0 = torch.tensor([[0.0, Delta], [Delta, 0.0]], device=device, dtype=dtype)
    B1 = torch.tensor([[1.0, 0.0], [0.0, -1.0]], device=device, dtype=dtype)
    B2 = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, dtype=dtype)
    return OperatorFamily(A0, torch.stack([B1, B2]), device=device, dtype=dtype)


def build_laplacian(
    n: int,
    edge_index,
    weights=None,
    *,
    device: str | torch.device | None = None,
    dtype=torch.float64,
) -> torch.Tensor:
    edges = torch.as_tensor(edge_index, device=device, dtype=torch.long)
    if edges.ndim != 2:
        raise ValueError("edge_index must have shape (2,E) or (E,2)")
    if edges.shape[0] != 2 and edges.shape[1] == 2:
        edges = edges.T
    if edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2,E)")
    E = edges.shape[1]
    if weights is None:
        w = torch.ones(E, device=device, dtype=dtype)
    else:
        w = torch.as_tensor(weights, device=device, dtype=dtype).reshape(-1)
        if w.shape != (E,):
            raise ValueError(f"weights must have shape ({E},), got {tuple(w.shape)}")
    L = torch.zeros((n, n), device=device, dtype=dtype)
    u, v = edges
    L.index_put_((u, u), w, accumulate=True)
    L.index_put_((v, v), w, accumulate=True)
    L.index_put_((u, v), -w, accumulate=True)
    L.index_put_((v, u), -w, accumulate=True)
    return L


def graph_laplacian(
    edge_index,
    n: int,
    *,
    weights=None,
    device: str | torch.device | None = None,
    dtype=torch.float64,
) -> OperatorFamily:
    edges = torch.as_tensor(edge_index, device=device, dtype=torch.long)
    if edges.ndim != 2:
        raise ValueError("edge_index must have shape (2,E) or (E,2)")
    if edges.shape[0] != 2 and edges.shape[1] == 2:
        edges = edges.T
    A0 = build_laplacian(n, edges, weights=weights, device=device, dtype=dtype)
    basis = EdgeLaplacianBasis(N=int(n), edge_index=edges)
    return OperatorFamily(A0, basis, device=device, dtype=dtype)


def grid_laplacian_2d(
    height: int,
    width: int,
    *,
    weight: float = 1.0,
    device: str | torch.device | None = None,
    dtype=torch.float64,
) -> torch.Tensor:
    edges: list[tuple[int, int]] = []
    for y in range(height):
        for x in range(width):
            i = y * width + x
            if x + 1 < width:
                edges.append((i, i + 1))
            if y + 1 < height:
                edges.append((i, i + width))
    edge_index = torch.tensor(edges, device=device, dtype=torch.long).T if edges else torch.empty((2, 0), device=device, dtype=torch.long)
    return build_laplacian(height * width, edge_index, weights=torch.full((len(edges),), weight), device=device, dtype=dtype)
