from __future__ import annotations

import pytest
import torch

import sft_torch as sft


def diagonal_family(values):
    vals = torch.as_tensor(values, dtype=torch.float64)
    A0 = torch.diag(vals)
    basis = {"kind": "diagonal", "diag": torch.eye(vals.numel(), dtype=torch.float64)}
    return sft.OperatorFamily(A0, basis)


@pytest.mark.integration
def test_direct_sum_matches_sorted_spectral_union():
    left = diagonal_family([1.0, 4.0, 9.0])
    right = diagonal_family([2.0, 8.0])
    fam = sft.algebra.direct_sum(left, right)
    expected = torch.sort(torch.cat([left.lam0, right.lam0])).values
    assert torch.allclose(fam.lam0, expected)
    assert fam.M == left.M + right.M


@pytest.mark.integration
def test_tensor_sum_matches_pairwise_spectral_sum():
    left = diagonal_family([1.0, 4.0])
    right = diagonal_family([2.0, 8.0, 18.0])
    fam = sft.algebra.tensor_sum(left, right)
    expected = (left.lam0[:, None] + right.lam0[None, :]).reshape(-1).sort().values
    assert torch.allclose(fam.lam0, expected)
    assert fam.M == left.M + right.M
