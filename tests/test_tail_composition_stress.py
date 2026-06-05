from __future__ import annotations

from math import lcm

import pytest
import torch

import sft_torch as sft


KS = (2, 3, 4, 5, 6, 8, 10, 12, 16)
N = lcm(*KS) * 6


def power(alpha: float, n: int = N, scale: float = 1.0) -> torch.Tensor:
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    return scale * idx**alpha


def alpha_error(lam, expected: float) -> float:
    alpha = sft.tail.alpha_score(lam, KS)
    assert alpha is not None
    return abs(alpha - expected)


@pytest.mark.integration
def test_multi_union_and_multi_tensor_sum_stress_laws():
    alphas = [0.7, 1.1, 1.9]
    union = sft.tail.sorted_multi_union(*(power(a, n=N * 2, scale=1.0 + i) for i, a in enumerate(alphas)), n=N)
    assert alpha_error(union, sft.tail.compose_multi_union_alpha(*alphas)) < 0.08

    vals = power(alphas[0], n=80)
    for alpha in alphas[1:]:
        vals = sft.tail.sorted_tensor_sum(vals, power(alpha, n=80), n=N * 4)
    vals = vals[:N]
    assert alpha_error(vals, sft.tail.compose_multi_tensor_sum_alpha(*alphas)) < 0.15


@pytest.mark.integration
def test_pointwise_and_pairwise_product_stress_laws():
    point = power(0.8) * power(1.35)
    assert alpha_error(point, sft.tail.compose_pointwise_product_alpha(0.8, 1.35)) < 1e-12

    pair = sft.tail.sorted_pairwise_product(power(0.8, n=1500), power(1.6, n=1500), n=N)
    assert alpha_error(pair, sft.tail.compose_pairwise_product_alpha(0.8, 1.6)) < 0.12


@pytest.mark.integration
def test_composition_associativity_and_affine_after_composition_controls():
    a = power(0.8, n=N * 2, scale=1.0)
    b = power(1.2, n=N * 2, scale=1.7)
    c = power(1.6, n=N * 2, scale=0.4)
    left = sft.tail.sorted_multi_union(sft.tail.sorted_multi_union(a, b, n=N * 2), c, n=N)
    right = sft.tail.sorted_multi_union(a, sft.tail.sorted_multi_union(b, c, n=N * 2), n=N)
    assert torch.max(torch.abs(sft.tail.omega_vec(left, KS, require_divisors=True) - sft.tail.omega_vec(right, KS, require_divisors=True))) < 1e-9

    lam = power(0.9) + 0.3 * power(1.5)
    transformed = 7.0 * lam + 25.0
    delta = torch.max(torch.abs(sft.tail.omega_vec(transformed, KS, require_divisors=True) - sft.tail.omega_vec(lam, KS, require_divisors=True)))
    assert float(delta.detach().cpu()) < 0.03
