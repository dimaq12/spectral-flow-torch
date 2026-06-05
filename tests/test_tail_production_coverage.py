from __future__ import annotations

from math import lcm

import pytest
import torch

import sft_torch as sft


KS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)
N = lcm(*KS) * 4


def power(alpha: float, n: int = N):
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    return idx**alpha


def omega_distance(a, b) -> float:
    return float(torch.linalg.vector_norm(a - b).detach().cpu())


@pytest.mark.integration
def test_commonoperators_production_exactness_and_invariances():
    linear = 3.7 * torch.arange(1, N + 1, dtype=torch.float64)
    assert torch.max(torch.abs(sft.tail.omega_vec(linear, KS, require_divisors=True))) < 1e-14

    max_power_err = 0.0
    for alpha in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        observed = sft.tail.omega_vec(power(alpha), KS, require_divisors=True)
        expected = sft.tail.omega_theory(alpha, KS)
        max_power_err = max(max_power_err, float(torch.max(torch.abs(observed - expected)).detach().cpu()))
    assert max_power_err < 1e-14

    base = power(1.35) + 0.01 * torch.arange(1, N + 1, dtype=torch.float64)
    base_omega = sft.tail.omega_vec(base, KS, require_divisors=True)
    assert torch.max(torch.abs(sft.tail.omega_vec(123.45 * base, KS, require_divisors=True) - base_omega)) < 1e-14

    shifted = 2.5 * base + 17.0
    affine_delta = torch.max(torch.abs(sft.tail.omega_vec(shifted, KS, require_divisors=True) - base_omega))
    affine_bound = 17.0 / float((2.5 * base[-1] + 17.0).detach().cpu())
    assert float(affine_delta.detach().cpu()) <= affine_bound


@pytest.mark.integration
def test_commonoperators_production_controls_and_negative_cases():
    base = power(1.35)
    nonlinear_delta = omega_distance(sft.tail.omega_vec(base**1.25, KS, require_divisors=True), sft.tail.omega_vec(base, KS, require_divisors=True))
    assert nonlinear_delta > 0.08

    alpha_values = [0.6, 0.8, 1.0, 1.2, 1.5]
    omega2_values = [float(sft.tail.omega(power(alpha), 2, require_divisor=True).detach().cpu()) for alpha in alpha_values]
    assert all(omega2_values[i] < omega2_values[i + 1] for i in range(len(omega2_values) - 1))

    with pytest.raises(ValueError):
        sft.tail.omega_vec(torch.tensor([1.0, 3.0, 2.0, 4.0], dtype=torch.float64), ks=(2,), require_divisors=True)
