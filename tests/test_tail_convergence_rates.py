from __future__ import annotations

from math import lcm

import pytest
import torch

import sft_torch as sft


KS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)
BASE = lcm(*KS)


def power(alpha: float, n: int) -> torch.Tensor:
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    return idx**alpha


def slope_loglog(xs, ys) -> float:
    x = torch.log(torch.as_tensor(xs, dtype=torch.float64))
    y = torch.log(torch.clamp(torch.as_tensor(ys, dtype=torch.float64), min=1e-300))
    x = x - x.mean()
    y = y - y.mean()
    return float((torch.sum(x * y) / torch.sum(x * x)).detach().cpu())


@pytest.mark.integration
def test_pure_power_has_no_finite_n_omega_error_at_exact_divisors():
    max_err = 0.0
    for n in [BASE * m for m in (4, 8, 16)]:
        for alpha in (0.5, 1.0, 1.5, 2.0):
            err = torch.max(torch.abs(sft.tail.omega_vec(power(alpha, n), KS, require_divisors=True) - sft.tail.omega_theory(alpha, KS)))
            max_err = max(max_err, float(err.detach().cpu()))
    assert max_err < 1e-14


@pytest.mark.integration
def test_n_log_n_residual_matches_inverse_log_n_rate():
    ns = [BASE * m for m in (4, 8, 16, 32)]
    errors = []
    expected = []
    for n in ns:
        idx = torch.arange(1, n + 1, dtype=torch.float64)
        lam = idx * torch.log(idx).clamp_min(1e-12)
        lam[0] = 1e-12
        errors.append(abs(float(sft.tail.omega(lam, 2, require_divisor=True).detach().cpu())))
        expected.append(0.5 * torch.log(torch.tensor(2.0)).item() / torch.log(torch.tensor(float(n))).item())
    ratios = [e / p for e, p in zip(errors, expected)]
    assert max(abs(r - 1.0) for r in ratios) < 1e-7
    assert all(errors[i] > errors[i + 1] for i in range(len(errors) - 1))


@pytest.mark.integration
def test_lower_order_power_and_affine_shift_rates():
    ns = [BASE * m for m in (4, 8, 16, 32, 64)]
    a, b, c = 1.6, 0.9, 5.0
    lower_errors = []
    affine_errors = []
    alpha, shift = 1.35, 100.0
    for n in ns:
        idx = torch.arange(1, n + 1, dtype=torch.float64)
        mixed = idx**a + c * idx**b
        lower_errors.append(abs(float((sft.tail.omega(mixed, 2, require_divisor=True) - sft.tail.omega_theory(a, (2,))[0]).detach().cpu())))
        base = idx**alpha
        affine_errors.append(abs(float((sft.tail.omega(base + shift, 2, require_divisor=True) - sft.tail.omega(base, 2, require_divisor=True)).detach().cpu())))
    assert abs(slope_loglog(ns, lower_errors) - (b - a)) < 0.08
    assert all(lower_errors[i] > lower_errors[i + 1] for i in range(len(lower_errors) - 1))
    assert abs(slope_loglog(ns, affine_errors) + alpha) < 0.08
    assert all(affine_errors[i] > affine_errors[i + 1] for i in range(len(affine_errors) - 1))
