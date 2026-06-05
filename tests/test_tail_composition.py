from __future__ import annotations

import math

import pytest
import torch

import sft_torch as sft


KS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)
N = math.lcm(*KS) * 4


def power(alpha: float, n: int = N, scale: float = 1.0) -> torch.Tensor:
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    return scale * idx**alpha


def omega_distance_to_theory(lam: torch.Tensor, expected_alpha: float) -> float:
    observed = sft.tail.omega_vec(lam, KS, require_divisors=True)
    expected = sft.tail.omega_theory(expected_alpha, KS, dtype=lam.dtype)
    return float(torch.linalg.vector_norm(observed - expected).detach().cpu())


def alpha_error(lam: torch.Tensor, expected: float) -> float:
    alpha = sft.tail.alpha_score(lam, KS)
    assert alpha is not None
    return abs(alpha - expected)


@pytest.mark.integration
def test_lower_order_perturbation_preserves_dominant_exponent():
    expected = 1.55
    lam = power(expected) + 2.0 * power(0.7)
    assert alpha_error(lam, expected) < 0.08
    assert sft.tail.compose_lower_order_alpha(expected, 0.7) == expected


@pytest.mark.integration
def test_pointwise_sum_takes_fastest_growing_exponent():
    lam = 3.0 * power(0.85) + 0.2 * power(1.65)
    assert alpha_error(lam, 1.65) < 0.1
    assert omega_distance_to_theory(lam, 1.65) < 0.2
    assert sft.tail.compose_pointwise_sum_alpha(0.85, 1.65) == 1.65


@pytest.mark.integration
def test_pointwise_and_pairwise_product_laws():
    pointwise = power(0.7) * power(1.1)
    assert alpha_error(pointwise, sft.tail.compose_pointwise_product_alpha(0.7, 1.1)) < 1e-12

    grid = 1500
    a = torch.arange(1, grid + 1, dtype=torch.float64) ** 0.8
    b = torch.arange(1, grid + 1, dtype=torch.float64) ** 1.6
    pairwise = sft.tail.sorted_pairwise_product(a, b, n=N)
    assert alpha_error(pairwise, sft.tail.compose_pairwise_product_alpha(0.8, 1.6)) < 0.12


@pytest.mark.integration
def test_power_transform_and_index_warp_laws():
    lam_power = power(0.9) ** 1.7
    assert alpha_error(lam_power, 1.53) < 1e-12
    assert omega_distance_to_theory(lam_power, 1.53) < 1e-12
    assert abs(sft.tail.compose_power_alpha(0.9, 1.7) - 1.53) < 1e-12

    idx = torch.arange(1, N + 1, dtype=torch.float64)
    lam_warp = idx ** (0.75 * 1.6)
    assert alpha_error(lam_warp, 1.2) < 1e-12
    assert abs(sft.tail.compose_index_warp_alpha(0.75, 1.6) - 1.2) < 1e-12


@pytest.mark.integration
def test_spectral_union_takes_slower_growth_exponent():
    a, b = 0.9, 1.8
    union = sft.tail.sorted_union(power(a, n=N * 2), power(b, n=N * 2), n=N)
    assert alpha_error(union, sft.tail.compose_union_alpha(a, b)) < 0.08

    same_alpha = sft.tail.sorted_union(power(1.25, n=N * 2), 1.7 * power(1.25, n=N * 2), n=N)
    assert alpha_error(same_alpha, 1.25) < 0.08

    multi = sft.tail.sorted_multi_union(power(0.9, n=N), power(1.4, n=N), power(2.0, n=N), n=N)
    assert alpha_error(multi, sft.tail.compose_multi_union_alpha(0.9, 1.4, 2.0)) < 0.08


@pytest.mark.integration
def test_tensor_sum_harmonic_exponent_law():
    a, b = 1.0, 2.0
    grid = 220
    i = torch.arange(1, grid + 1, dtype=torch.float64) ** a
    j = torch.arange(1, grid + 1, dtype=torch.float64) ** b
    vals = (i[:, None] + j[None, :]).reshape(-1).sort().values[:N]
    vals = vals + 1e-12 * torch.arange(vals.numel(), dtype=torch.float64)
    expected = sft.tail.compose_tensor_sum_alpha(a, b)
    assert alpha_error(vals, expected) < 0.12

    equal = 1.4
    i_eq = torch.arange(1, grid + 1, dtype=torch.float64) ** equal
    vals_eq = (i_eq[:, None] + i_eq[None, :]).reshape(-1).sort().values[:N]
    vals_eq = vals_eq + 1e-12 * torch.arange(vals_eq.numel(), dtype=torch.float64)
    assert alpha_error(vals_eq, sft.tail.compose_tensor_sum_alpha(equal, equal)) < 0.12
    assert abs(sft.tail.compose_multi_tensor_sum_alpha(1.0, 2.0, 4.0) - (1.0 / (1.0 + 0.5 + 0.25))) < 1e-12


@pytest.mark.integration
def test_lower_order_error_decreases_with_n():
    expected = 1.55
    errors = []
    for mult in (2, 4, 8):
        n = math.lcm(*KS) * mult
        lam = power(expected, n=n) + 2.0 * power(0.7, n=n)
        local_ks = tuple(k for k in KS if n % k == 0)
        alpha = sft.tail.alpha_score(lam, local_ks)
        assert alpha is not None
        errors.append(abs(alpha - expected))
    assert errors[-1] < errors[0]
