from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .families import build_laplacian, graph_laplacian, grid_laplacian_2d
from .program import ExecutionPlan, OperatorSpec, SpectralProgram


def _dtype(dtype):
    if dtype is None:
        return torch.float64
    if isinstance(dtype, str):
        return getattr(torch, dtype)
    return dtype


@dataclass
class LiftBuilder:
    spec: OperatorSpec

    def spec_dict(self) -> dict[str, Any]:
        return {
            "topology": self.spec.topology,
            "lift": self.spec.lift,
            "metadata": self.spec.metadata,
            "A0_shape": tuple(self.spec.A0.shape),
        }

    def compile(self, device: str | torch.device | None = None, *, dtype=None, batch: int | None = None) -> SpectralProgram:
        plan = ExecutionPlan(spec=self.spec, device=device, dtype=_dtype(dtype), batch=batch)
        return plan.compile()

    def cuda(self, **kw) -> SpectralProgram:
        return self.compile("cuda", **kw)

    def cpu(self, **kw) -> SpectralProgram:
        return self.compile("cpu", **kw)


class SequenceView:
    def __init__(self, x, **meta):
        self.x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
        self.meta = meta

    def fourier_bands(self, n_bands: int = 32, fft_size: int | None = None) -> LiftBuilder:
        n = int(fft_size or self.x.numel())
        spectrum = torch.fft.rfft(self.x, n=n).abs().pow(2).real
        N = int(spectrum.numel())
        n_bands = min(int(n_bands), N)
        band_edges = torch.linspace(0, N, n_bands + 1).round().long()
        diag = torch.zeros((n_bands, N), dtype=torch.float64)
        for j in range(n_bands):
            lo, hi = int(band_edges[j]), int(band_edges[j + 1])
            diag[j, lo:max(hi, lo + 1)] = 1.0
        A0 = torch.diag(spectrum + 1e-12)
        spec = OperatorSpec(
            A0=A0,
            basis={"kind": "diagonal", "diag": diag},
            topology="sequence",
            lift="fourier_bands",
            metadata={**self.meta, "n_bands": n_bands, "fft_size": n},
        )
        return LiftBuilder(spec)

    def stft(self, frame: int = 1024, hop: int | None = None, n_bands: int = 32) -> LiftBuilder:
        frame = int(frame)
        if frame <= 1:
            raise ValueError("frame must be > 1")
        hop = int(hop or max(frame // 2, 1))
        if hop <= 0:
            raise ValueError("hop must be positive")
        x = self.x
        if x.numel() < frame:
            padded = torch.zeros(frame, dtype=x.dtype)
            padded[: x.numel()] = x
            x = padded
        frames = x.unfold(0, frame, hop)
        if frames.numel() == 0:
            frames = x[:frame][None, :]
        win = torch.hann_window(frame, dtype=x.dtype)
        spectrum = torch.fft.rfft(frames * win[None, :], n=frame).abs().pow(2).real.mean(dim=0)
        N = int(spectrum.numel())
        n_bands = min(int(n_bands), N)
        band_edges = torch.linspace(0, N, n_bands + 1).round().long()
        diag = torch.zeros((n_bands, N), dtype=torch.float64)
        for j in range(n_bands):
            lo, hi = int(band_edges[j]), int(band_edges[j + 1])
            diag[j, lo:max(hi, lo + 1)] = 1.0
        A0 = torch.diag(spectrum + 1e-12)
        spec = OperatorSpec(
            A0=A0,
            basis={"kind": "diagonal", "diag": diag},
            topology="sequence",
            lift="stft",
            metadata={**self.meta, "frame": frame, "hop": hop, "n_bands": n_bands},
        )
        return LiftBuilder(spec)

    def dct_bands(self, n_bands: int = 32) -> LiftBuilder:
        n = self.x.numel()
        k = torch.arange(n, dtype=torch.float64)
        C = torch.cos(torch.pi / n * (k[:, None] + 0.5) * k[None, :])
        C[:, 0] *= 1.0 / torch.sqrt(torch.tensor(2.0))
        C *= torch.sqrt(torch.tensor(2.0 / n))
        coeff = C.T @ self.x
        return SequenceView(coeff, **self.meta).fourier_bands(n_bands=n_bands, fft_size=n)


class GridView:
    def __init__(self, x, **meta):
        self.x = torch.as_tensor(x, dtype=torch.float64)
        self.meta = meta

    def laplacian(self, weight: float = 1.0, boundary: str = "neumann", batch_mode: str = "first") -> LiftBuilder:
        if self.x.ndim < 2:
            raise ValueError("grid data must have at least 2 dimensions")
        grid = self.x
        batch_count = 1
        if grid.ndim > 2:
            slices = grid.reshape(-1, *grid.shape[-2:])
            batch_count = int(slices.shape[0])
            if batch_mode == "first":
                grid = slices[0]
            elif batch_mode == "mean":
                grid = slices.mean(dim=0)
            elif batch_mode == "block":
                programs = [GridView(s).laplacian(weight=weight, boundary=boundary, batch_mode="first").spec for s in slices]
                A0 = torch.block_diag(*[p.A0 for p in programs])
                basis = {"kind": "diagonal", "diag": torch.eye(A0.shape[0], dtype=torch.float64)}
                return LiftBuilder(OperatorSpec(A0=A0, basis=basis, topology="grid", lift="laplacian_block_batch", metadata={**self.meta, "batch_mode": batch_mode, "batch_count": batch_count}))
            else:
                raise ValueError("batch_mode must be 'first', 'mean', or 'block'")
        h, w = int(grid.shape[-2]), int(grid.shape[-1])
        pixels = grid.reshape(-1)
        pixels = pixels - pixels.min() + 1e-6
        A0 = torch.diag(pixels) + grid_laplacian_2d(h, w, weight=weight)
        spec = OperatorSpec(
            A0=A0,
            basis={"kind": "diagonal", "diag": torch.eye(h * w, dtype=torch.float64)},
            topology="grid",
            lift="laplacian",
            metadata={**self.meta, "height": h, "width": w, "weight": weight, "boundary": boundary, "batch_mode": batch_mode, "batch_count": batch_count},
        )
        return LiftBuilder(spec)

    def patch_covariance(self, patch: int = 8, stride: int = 4, regions: int = 16) -> LiftBuilder:
        grid = self.x
        if grid.ndim > 2:
            grid = grid.reshape(-1, *grid.shape[-2:])[0]
        patches = grid.unfold(0, patch, stride).unfold(1, patch, stride)
        P = patches.contiguous().reshape(-1, patch * patch)
        P = P - P.mean(dim=0, keepdim=True)
        Cov = (P.T @ P) / max(P.shape[0] - 1, 1)
        Cov = (Cov + Cov.T) / 2.0
        N = patch * patch
        regions = min(int(regions), N)
        diag = torch.zeros((regions, N), dtype=torch.float64)
        edges = torch.linspace(0, N, regions + 1).round().long()
        for j in range(regions):
            diag[j, int(edges[j]):max(int(edges[j + 1]), int(edges[j]) + 1)] = 1.0
        return LiftBuilder(OperatorSpec(A0=Cov, basis={"kind": "diagonal", "diag": diag}, topology="grid", lift="patch_covariance", metadata={"patch": patch, "stride": stride, "regions": regions}))


class GraphView:
    def __init__(self, edge_index=None, *, adjacency=None, n: int | None = None, weights=None, directed: bool = False, **meta):
        self.edge_index = edge_index
        self.adjacency = adjacency
        self.n = n
        self.weights = weights
        self.directed = directed
        self.meta = meta

    def _edges(self) -> tuple[torch.Tensor, int]:
        if self.edge_index is not None:
            e = torch.as_tensor(self.edge_index, dtype=torch.long)
            if e.ndim != 2:
                raise ValueError("edge_index must have shape (2,E) or (E,2)")
            if e.shape[0] != 2 and e.shape[1] == 2:
                e = e.T
            n = int(self.n or (int(e.max()) + 1 if e.numel() else 0))
            return e, n
        if self.adjacency is None:
            raise ValueError("provide edge_index or adjacency")
        A = torch.as_tensor(self.adjacency)
        rows, cols = torch.triu(A != 0, diagonal=1).nonzero(as_tuple=True)
        return torch.stack([rows, cols]), int(A.shape[0])

    def laplacian(self, normalized: bool = False) -> LiftBuilder:
        edges, n = self._edges()
        if self.weights is None:
            base_weights = torch.ones(edges.shape[1], dtype=torch.float64)
        else:
            base_weights = torch.as_tensor(self.weights, dtype=torch.float64).reshape(-1)
            if base_weights.shape != (edges.shape[1],):
                raise ValueError(f"weights must have shape ({edges.shape[1]},), got {tuple(base_weights.shape)}")
        if self.directed:
            A0 = _directed_laplacian(edges, n, base_weights)
            basis = torch.stack([_directed_laplacian(edges[:, j:j + 1], n, torch.ones(1, dtype=torch.float64)) for j in range(edges.shape[1])])
            return LiftBuilder(OperatorSpec(A0=A0.to(torch.complex128), basis=basis.to(torch.complex128), topology="graph", lift="directed_laplacian", metadata={**self.meta, "n": n, "edges": int(edges.shape[1]), "directed": True, "normalized": False, "base_weights": base_weights, "hermitian": False}))
        if normalized:
            A0 = _normalized_laplacian(edges, n, base_weights)
            cols = []
            eps = 1e-6
            for j in range(edges.shape[1]):
                w = base_weights.clone()
                w[j] += eps
                cols.append((_normalized_laplacian(edges, n, w) - A0) / eps)
            basis = torch.stack(cols)
            return LiftBuilder(OperatorSpec(A0=A0, basis=basis, topology="graph", lift="normalized_laplacian", metadata={**self.meta, "n": n, "edges": int(edges.shape[1]), "normalized": True, "base_weights": base_weights}))
        fam = graph_laplacian(edges, n=n, weights=self.weights)
        spec = OperatorSpec(
            A0=fam.A0,
            basis=fam._basis_backend,
            topology="graph",
            lift="laplacian",
            metadata={
                **self.meta,
                "n": n,
                "edges": int(edges.shape[1]),
                "normalized": normalized,
                "base_weights": base_weights,
            },
        )
        return LiftBuilder(spec)


class TokensView:
    def __init__(self, ids=None, *, text: str | None = None, vocab_size: int | None = None, **meta):
        if ids is None:
            if text is None:
                raise ValueError("provide ids or text")
            vocab = {ch: i for i, ch in enumerate(sorted(set(text)))}
            ids = [vocab[ch] for ch in text]
            meta = {**meta, "vocab": vocab}
        self.ids = torch.as_tensor(ids, dtype=torch.long).reshape(-1)
        self.vocab_size = int(vocab_size or (int(self.ids.max()) + 1 if self.ids.numel() else 0))
        self.meta = meta

    def transition(self, order: int = 1) -> LiftBuilder:
        V = self.vocab_size
        C = torch.zeros((V, V), dtype=torch.float64)
        for a, b in zip(self.ids[:-1], self.ids[1:]):
            C[int(a), int(b)] += 1.0
        C = (C + C.T) / 2.0
        deg = C.sum(dim=1)
        A0 = torch.diag(deg) - C
        return LiftBuilder(OperatorSpec(A0=A0, basis={"kind": "diagonal", "diag": torch.eye(V, dtype=torch.float64)}, topology="tokens", lift="transition", metadata={**self.meta, "order": order}))

    def cooccur(self, window: int = 5, vocab: int | None = None) -> LiftBuilder:
        V = self.vocab_size if vocab is None else min(int(vocab), self.vocab_size)
        C = torch.zeros((V, V), dtype=torch.float64)
        ids = [int(i) for i in self.ids.tolist() if int(i) < V]
        for i, center in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if i != j:
                    C[center, ids[j]] += 1.0
        C = (C + C.T) / 2.0
        deg = C.sum(dim=1)
        A0 = torch.diag(deg) - C
        return LiftBuilder(OperatorSpec(A0=A0, basis={"kind": "diagonal", "diag": torch.eye(V, dtype=torch.float64)}, topology="tokens", lift="cooccur", metadata={**self.meta, "window": window, "vocab": V}))


def sequence(x, **meta) -> SequenceView:
    return SequenceView(x, **meta)


def grid(x, **meta) -> GridView:
    return GridView(x, **meta)


def graph(edge_index=None, **kw) -> GraphView:
    return GraphView(edge_index, **kw)


def _directed_laplacian(edges: torch.Tensor, n: int, weights: torch.Tensor) -> torch.Tensor:
    L = torch.zeros((int(n), int(n)), dtype=torch.float64)
    u, v = edges
    L.index_put_((u, u), weights, accumulate=True)
    L.index_put_((u, v), -weights, accumulate=True)
    return L


def _normalized_laplacian(edges: torch.Tensor, n: int, weights: torch.Tensor) -> torch.Tensor:
    L = build_laplacian(n, edges, weights=weights, dtype=torch.float64)
    deg = torch.diag(L).clamp_min(0.0)
    inv_sqrt = torch.where(deg > 0, torch.rsqrt(deg), torch.zeros_like(deg))
    D = torch.diag(inv_sqrt)
    return D @ L @ D


def tokens(ids=None, **kw) -> TokensView:
    return TokensView(ids, **kw)


def operator(A0, basis, **meta) -> LiftBuilder:
    A = torch.as_tensor(A0)
    dtype = A.dtype if torch.is_complex(A) else torch.float64
    return LiftBuilder(OperatorSpec(A0=A.to(dtype=dtype), basis=basis, topology="operator", lift="explicit", metadata=meta))
