from __future__ import annotations

import torch


def normality_defect(A) -> float:
    M = torch.as_tensor(A)
    scale = torch.clamp(torch.linalg.matrix_norm(M) ** 2, min=torch.finfo(M.real.dtype).eps)
    val = torch.linalg.matrix_norm(M.conj().T @ M - M @ M.conj().T) / scale
    return float(val.real.detach().cpu())


def eigenbasis_condition(A) -> float:
    M = torch.as_tensor(A)
    _vals, vecs = torch.linalg.eig(M)
    return float(torch.linalg.cond(vecs).real.detach().cpu())


def resolvent_amplification(A, *, grid: int = 25, pad: float = 0.35) -> dict[str, float]:
    """Small-grid pseudospectrum-style resolvent dashboard."""
    M = torch.as_tensor(A, dtype=torch.complex128)
    eig = torch.linalg.eigvals(M)
    re_min, re_max = eig.real.min(), eig.real.max()
    im_min, im_max = eig.imag.min(), eig.imag.max()
    re_span = torch.clamp(re_max - re_min, min=1.0)
    im_span = torch.clamp(im_max - im_min, min=1.0)
    xs = torch.linspace(float(re_min - pad * re_span), float(re_max + pad * re_span), int(grid), dtype=torch.float64)
    ys = torch.linspace(float(im_min - pad * im_span), float(im_max + pad * im_span), int(grid), dtype=torch.float64)
    eye = torch.eye(M.shape[0], dtype=M.dtype, device=M.device)
    vals = []
    max_val = 0.0
    argmax = 0.0 + 0.0j
    for x in xs:
        for y in ys:
            z = x.to(torch.complex128) + 1j * y.to(torch.complex128)
            if torch.min(torch.abs(z - eig)) < 1e-7:
                continue
            sigma_min = torch.linalg.svdvals(z * eye - M)[-1]
            val = float((1.0 / torch.clamp(sigma_min.real, min=1e-300)).detach().cpu())
            vals.append(val)
            if val > max_val:
                max_val = val
                argmax = complex(float(x), float(y))
    med = float(torch.median(torch.tensor(vals, dtype=torch.float64)).item()) if vals else 0.0
    return {"max_resolvent": max_val, "median_resolvent": med, "argmax_real": argmax.real, "argmax_imag": argmax.imag}


def numerical_range_proxy(A, *, samples: int = 512, seed: int = 20240605) -> dict[str, float]:
    M = torch.as_tensor(A, dtype=torch.complex128)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    pts = []
    for _ in range(int(samples)):
        real = torch.randn(M.shape[0], generator=gen, dtype=torch.float64, device=M.device)
        imag = torch.randn(M.shape[0], generator=gen, dtype=torch.float64, device=M.device)
        x = torch.complex(real, imag)
        x = x / torch.linalg.vector_norm(x)
        pts.append(torch.vdot(x, M @ x))
    arr = torch.stack(pts)
    centered = arr - arr.mean()
    return {
        "rayleigh_real_width": float((arr.real.max() - arr.real.min()).detach().cpu()),
        "rayleigh_imag_width": float((arr.imag.max() - arr.imag.min()).detach().cpu()),
        "rayleigh_radius_p95": float(torch.quantile(torch.abs(centered).real, 0.95).detach().cpu()),
    }
