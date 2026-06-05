from __future__ import annotations

import math

import torch

from .results import TailResult


def ensure_spectrum(lam, *, strict: bool = True, sort: bool = True) -> torch.Tensor:
    x = lam if isinstance(lam, torch.Tensor) else torch.as_tensor(lam, dtype=torch.float64)
    x = x.reshape(-1)
    if x.numel() < 2:
        raise ValueError("spectrum must contain at least two values")
    if not torch.isfinite(x).all():
        raise ValueError("spectrum contains NaN or Inf")
    if sort:
        x = torch.sort(x).values
    if strict:
        if x[-1] <= 0:
            raise ValueError("spectrum tail must be positive")
        diffs = torch.diff(x)
        if torch.any(diffs < -torch.finfo(x.dtype).eps * 32):
            raise ValueError("spectrum must be increasing after sorting")
    shift = 0.0
    if x[0] <= 0:
        shift = float((-x[0] + torch.finfo(x.dtype).eps).detach().cpu())
        x = x + shift
    return x


def branch_tail(lam, *, policy: str = "reject", strict: bool = True, sort: bool = True) -> torch.Tensor:
    """Project a branch/complex spectrum to a real positive tail explicitly."""
    x = lam if isinstance(lam, torch.Tensor) else torch.as_tensor(lam)
    if torch.is_complex(x):
        if policy == "reject":
            raise ValueError("complex spectra require an explicit branch tail policy")
        if policy == "real":
            x = x.real
        elif policy == "imag":
            x = x.imag
        elif policy in ("abs", "magnitude"):
            x = x.abs()
        else:
            raise ValueError(f"unknown branch tail policy: {policy}")
    elif policy not in ("reject", "real"):
        raise ValueError(f"policy={policy!r} is only meaningful for complex spectra")
    return ensure_spectrum(x, strict=strict, sort=sort)


def omega(lam, k: int = 2, *, require_divisor: bool = False) -> torch.Tensor:
    x = ensure_spectrum(lam, sort=not require_divisor)
    if k <= 1:
        raise ValueError("k must be > 1")
    N = x.numel()
    if require_divisor and N % int(k) != 0:
        raise ValueError(f"k={k} must divide N={N} in strict Omega mode")
    idx_tail = N - 1
    idx_scaled = max(N // k - 1, 0)
    lam_N = x[idx_tail]
    lam_scaled = x[idx_scaled]
    return (lam_N - lam_scaled) / lam_N - (1.0 - 1.0 / float(k))


def omega_vec(lam, ks=(2, 4, 8, 16), *, require_divisors: bool = False) -> torch.Tensor:
    x = ensure_spectrum(lam, sort=not require_divisors)
    valid = [int(k) for k in ks if int(k) > 1 and x.numel() // int(k) >= 1]
    if not valid:
        raise ValueError("no valid k values for spectrum length")
    if require_divisors:
        bad = [k for k in valid if x.numel() % k != 0]
        if bad:
            raise ValueError(f"k values must divide N={x.numel()} in strict Omega mode: {bad}")
    return torch.stack([omega(x, k, require_divisor=require_divisors) for k in valid])


def omega_theory(alpha: float, ks=(2, 4, 8, 16), *, device=None, dtype=torch.float64) -> torch.Tensor:
    """Asymptotic Omega vector for ``lambda_n ~ n^alpha L(n)``."""
    k = torch.as_tensor(tuple(float(v) for v in ks), device=device, dtype=dtype)
    return 1.0 / k - torch.pow(k, -float(alpha))


def s_operator(lam, tau: float, *, require_index: bool = False) -> torch.Tensor:
    """Continuous log-scale Omega response at ``N -> floor(N * exp(-tau))``.

    For ``lambda_n ~ n^alpha`` this tends to ``exp(-tau) - exp(-alpha*tau)``.
    """
    x = ensure_spectrum(lam)
    tau = float(tau)
    if tau <= 0:
        raise ValueError("tau must be positive")
    N = x.numel()
    scaled = int(math.floor(N * math.exp(-tau)))
    if scaled < 1:
        raise ValueError("tau is too large for the spectrum length")
    if require_index and abs(scaled - N * math.exp(-tau)) > 1e-12:
        raise ValueError("N * exp(-tau) must be an integer in strict S mode")
    lam_N = x[-1]
    lam_scaled = x[scaled - 1]
    baseline = 1.0 - math.exp(-tau)
    return (lam_N - lam_scaled) / lam_N - baseline


def s_theory(alpha: float, tau, *, device=None, dtype=torch.float64) -> torch.Tensor:
    """Asymptotic S-operator curve for ``lambda_n ~ n^alpha L(n)``."""
    t = torch.as_tensor(tau, device=device, dtype=dtype)
    return torch.exp(-t) - torch.exp(-float(alpha) * t)


def alpha_effective(lam, ks=(2, 4, 8, 16)) -> torch.Tensor:
    """Per-scale effective exponent from finite Omega coordinates."""
    x = ensure_spectrum(lam)
    valid = [int(k) for k in ks if int(k) > 1 and x.numel() // int(k) >= 1]
    vals = omega_vec(x, valid)
    out = []
    for k, om in zip(valid, vals):
        arg = 1.0 / float(k) - om
        if arg <= 0:
            out.append(torch.full((), torch.nan, device=x.device, dtype=x.dtype))
        else:
            out.append(-torch.log(arg) / math.log(float(k)))
    return torch.stack(out)


def alpha_score(lam, ks=(2, 4, 8, 16)) -> float | None:
    """Robust scalar tail exponent estimate: median finite alpha_eff."""
    vals = alpha_effective(lam, ks)
    vals = vals[torch.isfinite(vals)]
    if vals.numel() == 0:
        return None
    return float(torch.median(vals).detach().cpu())


def reverse_fit(lam, ks=(2, 4, 8, 16)) -> tuple[float | None, float | None, float | None]:
    x = ensure_spectrum(lam)
    valid = [int(k) for k in ks if int(k) > 1 and x.numel() // int(k) >= 1]
    vals = omega_vec(x, valid)
    alpha = alpha_score(x, valid)
    if alpha is None:
        return None, None, None
    expected = omega_theory(alpha, valid, device=x.device, dtype=x.dtype)
    residual = float(torch.max(torch.abs(vals - expected)).detach().cpu())
    return alpha, None, residual


def compose_pointwise_sum_alpha(alpha: float, beta: float) -> float:
    """Tail exponent for pointwise positive sum: ``max(alpha, beta)``."""
    return max(float(alpha), float(beta))


def compose_lower_order_alpha(alpha: float, lower_alpha: float) -> float:
    """Dominant exponent survives a lower-order positive perturbation."""
    return max(float(alpha), float(lower_alpha))


def compose_power_alpha(alpha: float, power: float) -> float:
    """Tail exponent under ``lambda -> lambda**power``."""
    if power <= 0:
        raise ValueError("power must be positive")
    return float(alpha) * float(power)


def compose_index_warp_alpha(alpha: float, q: float) -> float:
    """Tail exponent under index warp ``n -> n**q``."""
    if q <= 0:
        raise ValueError("q must be positive")
    return float(alpha) * float(q)


def compose_union_alpha(alpha: float, beta: float) -> float:
    """Tail exponent for sorted spectral union / direct sum."""
    return min(float(alpha), float(beta))


def compose_tensor_sum_alpha(alpha: float, beta: float) -> float:
    """Tail exponent for tensor/Kronecker sum spectra."""
    alpha = float(alpha)
    beta = float(beta)
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")
    return 1.0 / (1.0 / alpha + 1.0 / beta)


def compose_pointwise_product_alpha(alpha: float, beta: float) -> float:
    """Tail exponent for pointwise positive product: ``alpha + beta``."""
    return float(alpha) + float(beta)


def compose_pairwise_product_alpha(alpha: float, beta: float) -> float:
    """Tail exponent for sorted pairwise product spectrum."""
    return min(float(alpha), float(beta))


def compose_multi_union_alpha(*alphas: float) -> float:
    if not alphas:
        raise ValueError("at least one alpha is required")
    return min(float(a) for a in alphas)


def compose_multi_tensor_sum_alpha(*alphas: float) -> float:
    if not alphas:
        raise ValueError("at least one alpha is required")
    vals = [float(a) for a in alphas]
    if any(a <= 0 for a in vals):
        raise ValueError("all alpha values must be positive")
    return 1.0 / sum(1.0 / a for a in vals)


def sorted_union(a, b, *, n: int | None = None) -> torch.Tensor:
    """Sorted finite spectral union used by direct-sum tail diagnostics."""
    aa = ensure_spectrum(a)
    bb = ensure_spectrum(b)
    merged = torch.sort(torch.cat([aa, bb])).values
    return merged if n is None else merged[: int(n)]


def sorted_multi_union(*spectra, n: int | None = None) -> torch.Tensor:
    if not spectra:
        raise ValueError("at least one spectrum is required")
    merged = torch.sort(torch.cat([ensure_spectrum(x) for x in spectra])).values
    return merged if n is None else merged[: int(n)]


def sorted_tensor_sum(a, b, *, n: int | None = None) -> torch.Tensor:
    aa = ensure_spectrum(a)
    bb = ensure_spectrum(b)
    vals = (aa[:, None] + bb[None, :]).reshape(-1).sort().values
    return vals if n is None else vals[: int(n)]


def sorted_pairwise_product(a, b, *, n: int | None = None) -> torch.Tensor:
    aa = ensure_spectrum(a)
    bb = ensure_spectrum(b)
    vals = (aa[:, None] * bb[None, :]).reshape(-1).sort().values
    return vals if n is None else vals[: int(n)]


def convergence_rate_diagnostics(lam, ks=(2, 4, 8, 16)) -> dict[str, float | None]:
    """Finite-N tail diagnostics used to separate asymptotic classes."""
    x = ensure_spectrum(lam)
    alpha, _, residual = reverse_fit(x, ks)
    if alpha is None:
        return {"alpha": None, "karamata_residual": residual, "log_rate_proxy": None, "affine_rate_proxy": None}
    N = float(x.numel())
    log_rate = residual * math.log(max(N, math.e)) if residual is not None else None
    affine_rate = residual * (N ** max(alpha, 0.0)) if residual is not None else None
    return {
        "alpha": alpha,
        "karamata_residual": residual,
        "log_rate_proxy": log_rate,
        "affine_rate_proxy": affine_rate,
    }


def tail_composition_laws(alpha: float, beta: float) -> dict[str, float]:
    """Return common Omega composition-law exponent predictions."""
    return {
        "pointwise_sum": compose_pointwise_sum_alpha(alpha, beta),
        "spectral_union": compose_union_alpha(alpha, beta),
        "tensor_sum": compose_tensor_sum_alpha(alpha, beta),
        "pointwise_product": compose_pointwise_product_alpha(alpha, beta),
        "pairwise_product": compose_pairwise_product_alpha(alpha, beta),
    }


def classify_growth(alpha: float | None, residual: float | None) -> str:
    if alpha is None:
        return "unknown"
    if residual is not None and residual > 0.1:
        return "non_power_or_finite_N"
    if abs(alpha - 1.0) < 0.05:
        return "linear_euler_tail"
    if alpha < 1.0:
        return "sublinear_tail"
    if alpha < 2.0:
        return "superlinear_tail"
    return "quadratic_or_faster_tail"


def tail_result(lam, ks=(2, 4, 8, 16), *, strict: bool = False) -> TailResult:
    x = ensure_spectrum(lam, sort=not strict)
    valid = tuple(int(k) for k in ks if int(k) > 1 and x.numel() // int(k) >= 1)
    om = omega_vec(x, valid, require_divisors=strict)
    alpha, beta, residual = reverse_fit(x, valid)
    assumptions = [
        "spectrum sorted ascending",
        "positive tail",
        "Omega is finite-N tail diagnostic, not complete invariant",
    ]
    if strict:
        assumptions.append("strict mode: every k divides N")
    else:
        assumptions.append("convenience mode: N//k index is used when k does not divide N")
    return TailResult(
        omega=om,
        ks=valid,
        alpha=alpha,
        beta=beta,
        growth_class=classify_growth(alpha, residual),
        karamata_residual=residual,
        N=int(x.numel()),
        assumptions=tuple(assumptions),
    )
