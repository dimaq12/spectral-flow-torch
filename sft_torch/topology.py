from __future__ import annotations

import math
import itertools

import torch


def track_eigenvalues(eigenvalue_steps: torch.Tensor) -> torch.Tensor:
    """Greedy nearest-neighbor branch tracking for small EP-free paths."""
    vals = torch.as_tensor(eigenvalue_steps)
    if vals.ndim != 2:
        raise ValueError("eigenvalue_steps must have shape (T,N)")
    tracked = [vals[0]]
    prev = vals[0]
    for step in vals[1:]:
        remaining = list(range(step.numel()))
        ordered = []
        for value in prev:
            distances = torch.abs(step[remaining] - value)
            local = int(torch.argmin(distances).detach().cpu())
            ordered.append(step[remaining.pop(local)])
        current = torch.stack(ordered)
        tracked.append(current)
        prev = current
    return torch.stack(tracked)


def track_matrix_path(matrices: torch.Tensor) -> torch.Tensor:
    if matrices.ndim != 3 or matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError("matrices must have shape (T,N,N)")
    vals = torch.stack([torch.linalg.eigvals(A) for A in matrices])
    return track_eigenvalues(vals)


def _best_assignment(score: torch.Tensor) -> list[int]:
    n = int(score.shape[0])
    try:
        from scipy.optimize import linear_sum_assignment

        _row, col = linear_sum_assignment((-score).detach().cpu().numpy())
        return [int(v) for v in col]
    except Exception:
        pass
    if n <= 8:
        best_perm: tuple[int, ...] | None = None
        best_val = None
        for perm in itertools.permutations(range(n)):
            val = score[torch.arange(n, device=score.device), torch.tensor(perm, device=score.device)].sum()
            if best_val is None or val > best_val:
                best_val = val
                best_perm = perm
        return list(best_perm or range(n))
    remaining = list(range(n))
    out: list[int] = []
    for i in range(n):
        vals = score[i, remaining]
        local = int(torch.argmax(vals).detach().cpu())
        out.append(remaining.pop(local))
    return out


def _projectors(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ai,bi->iab", right, left.conj())


def track_projectors(matrices: torch.Tensor) -> tuple[torch.Tensor, list[list[int]], float]:
    """Projector-overlap branch tracking for non-Hermitian paths."""
    if matrices.ndim != 3 or matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError("matrices must have shape (T,N,N)")
    from .core import _eig_biorthogonal

    lam0, right0, left0, _ = _eig_biorthogonal(matrices[0])
    tracked = [lam0]
    prev_proj = _projectors(left0, right0)
    permutations: list[list[int]] = []
    min_overlap = float("inf")
    for A in matrices[1:]:
        lam, right, left, _ = _eig_biorthogonal(A)
        cur_proj = _projectors(left, right)
        overlap_score = torch.abs(torch.einsum("iab,jba->ij", prev_proj, cur_proj))
        distance = torch.abs(tracked[-1][:, None] - lam[None, :])
        distance_score = 1.0 / torch.clamp(distance, min=torch.finfo(distance.real.dtype).eps)
        distance_score = distance_score / torch.clamp(distance_score.amax(), min=torch.finfo(distance_score.real.dtype).eps)
        score = distance_score + 0.25 * overlap_score
        perm = _best_assignment(score)
        permutations.append(perm)
        selected_overlap = overlap_score[torch.arange(len(perm), device=score.device), torch.tensor(perm, device=score.device)]
        min_overlap = min(min_overlap, float(selected_overlap.min().detach().cpu()))
        tracked.append(lam[perm])
        prev_proj = cur_proj[perm]
    return torch.stack(tracked), permutations, min_overlap


def endpoint_permutation(tracked: torch.Tensor) -> list[int]:
    vals = torch.as_tensor(tracked)
    if vals.ndim != 2:
        raise ValueError("tracked must have shape (T,N)")
    start = vals[0]
    end = vals[-1]
    score = -torch.abs(end[:, None] - start[None, :])
    return _best_assignment(score)


def tracked_gap_winding(tracked: torch.Tensor, *, i: int = 0, j: int = 1) -> float:
    vals = torch.as_tensor(tracked)
    if vals.ndim != 2:
        raise ValueError("tracked must have shape (T,N)")
    gap = vals[:, j] - vals[:, i]
    phases = _unwrap(torch.angle(gap))
    return float(((phases[-1] - phases[0]) / (2.0 * math.pi)).detach().cpu())


def sorted_endpoint_permutation(matrices: torch.Tensor) -> list[int]:
    vals0 = torch.linalg.eigvals(matrices[0])
    vals1 = torch.linalg.eigvals(matrices[-1])
    order0 = torch.argsort(vals0.real)
    order1 = torch.argsort(vals1.real)
    inv = {int(v): i for i, v in enumerate(order1.detach().cpu().tolist())}
    return [inv[int(v)] for v in order0.detach().cpu().tolist()]


def ep2_matrix(z: torch.Tensor | complex | float) -> torch.Tensor:
    z = torch.as_tensor(z, dtype=torch.complex128)
    one = torch.ones((), dtype=torch.complex128, device=z.device)
    zero = torch.zeros((), dtype=torch.complex128, device=z.device)
    return torch.stack([torch.stack([zero, one]), torch.stack([z, zero])])


def ep2_loop(radius: float = 1e-2, steps: int = 256) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi, steps + 1, dtype=torch.float64)
    mats = [ep2_matrix(radius * torch.exp(1j * theta.to(torch.complex128))) for theta in angles]
    return torch.stack(mats)


def _unwrap(phases: torch.Tensor) -> torch.Tensor:
    out = phases.clone()
    for i in range(1, out.numel()):
        delta = out[i] - out[i - 1]
        if delta > math.pi:
            out[i:] -= 2.0 * math.pi
        elif delta < -math.pi:
            out[i:] += 2.0 * math.pi
    return out


def ep2_winding(radius: float = 1e-2, steps: int = 256) -> float:
    tracked = track_matrix_path(ep2_loop(radius=radius, steps=steps))
    phases = _unwrap(torch.angle(tracked[:, 0]))
    return abs(float(((phases[-1] - phases[0]) / (2.0 * math.pi)).detach().cpu()))


def exceptional_point_atlas(z_values) -> dict[str, object]:
    """Small EP2 atlas over complex coordinates using gap and eigenvector coalescence."""
    zs = torch.as_tensor(z_values, dtype=torch.complex128).reshape(-1)
    best = None
    records = []
    for z in zs:
        A = ep2_matrix(z)
        vals, vecs = torch.linalg.eig(A)
        gap = float(torch.min(torch.abs(vals[:, None] - vals[None, :] + torch.eye(vals.numel(), dtype=vals.dtype) * 1e9)).detach().cpu())
        v0 = vecs[:, 0] / torch.linalg.vector_norm(vecs[:, 0])
        v1 = vecs[:, 1] / torch.linalg.vector_norm(vecs[:, 1])
        coalescence = float(torch.abs(torch.vdot(v0, v1)).detach().cpu())
        rec = {"z": complex(z.detach().cpu().item()), "gap": gap, "coalescence": coalescence}
        records.append(rec)
        if best is None or gap < best["gap"]:
            best = rec
    return {"best": best, "records": records}
