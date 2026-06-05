from __future__ import annotations

import torch


def ep_companion_matrix(order: int, z=0.0, *, dtype=torch.complex128, device=None) -> torch.Tensor:
    """Cyclic companion EP model with eigenvalues satisfying ``lambda**order = z``."""
    q = int(order)
    if q <= 1:
        raise ValueError("order must be > 1")
    A = torch.zeros((q, q), dtype=dtype, device=device)
    idx = torch.arange(q - 1, device=device)
    A[idx, idx + 1] = 1.0
    A[-1, 0] = torch.as_tensor(z, dtype=dtype, device=device)
    return A


def puiseux_inverse(eigenvalues, *, order: int = 2) -> torch.Tensor:
    """Recover the local EP coordinate using the Puiseux law ``z ~= mean(lambda**q)``."""
    q = int(order)
    if q <= 1:
        raise ValueError("order must be > 1")
    lam = torch.as_tensor(eigenvalues)
    return torch.mean(lam.to(torch.complex128) ** q)


def calibrate_puiseux_scale(eigenvalues, z_calibration, *, order: int = 2) -> torch.Tensor:
    z = torch.as_tensor(z_calibration, dtype=torch.complex128)
    raw = puiseux_inverse(eigenvalues, order=order)
    if torch.abs(z) <= torch.finfo(z.real.dtype).eps:
        raise ValueError("z_calibration must be non-zero")
    return raw / z


def puiseux_inverse_calibrated(eigenvalues, scale, *, order: int = 2) -> torch.Tensor:
    c = torch.as_tensor(scale, dtype=torch.complex128)
    if torch.abs(c) <= torch.finfo(c.real.dtype).eps:
        raise ValueError("scale must be non-zero")
    return puiseux_inverse(eigenvalues, order=order) / c


def naive_linear_inverse(eigenvalues) -> torch.Tensor:
    lam = torch.as_tensor(eigenvalues, dtype=torch.complex128)
    return torch.mean(lam)


def puiseux_exponent_fit(radii, branch_values) -> float:
    r = torch.as_tensor(radii, dtype=torch.float64).reshape(-1)
    vals = torch.as_tensor(branch_values).abs().to(torch.float64).reshape(-1)
    if r.numel() != vals.numel() or r.numel() < 2:
        raise ValueError("radii and branch_values must have the same length >= 2")
    x = torch.log(r)
    y = torch.log(vals)
    x = x - x.mean()
    y = y - y.mean()
    slope = torch.sum(x * y) / torch.sum(x * x)
    return float(slope.detach().cpu())
