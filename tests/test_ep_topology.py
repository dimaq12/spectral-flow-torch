from __future__ import annotations

import math

import pytest
import torch

import sft_torch as sft


@pytest.mark.integration
def test_ep2_winding_is_half():
    winding = sft.topology.ep2_winding(radius=1e-2, steps=256)
    assert abs(winding - 0.5) < 0.05


@pytest.mark.integration
def test_puiseux_inverse_recovers_ep_coordinate():
    z = torch.tensor(0.03 + 0.04j, dtype=torch.complex128)
    eig = torch.linalg.eigvals(sft.topology.ep2_matrix(z))
    recovered = sft.ep.puiseux_inverse(eig, order=2)
    assert torch.allclose(recovered, z, atol=1e-12, rtol=1e-12)


@pytest.mark.integration
def test_puiseux_exponent_fit_ep2():
    radii = torch.logspace(-5, -2, 8, dtype=torch.float64)
    values = torch.sqrt(radii)
    assert abs(sft.ep.puiseux_exponent_fit(radii, values) - 0.5) < 1e-12


@pytest.mark.integration
def test_complex_omega_requires_explicit_branch_tail_policy():
    lam = torch.tensor([1.0 + 1j, 2.0 + 0.5j, 4.0 + 0.1j], dtype=torch.complex128)
    with pytest.raises(ValueError, match="explicit branch tail policy"):
        sft.tail.branch_tail(lam)
    projected = sft.tail.branch_tail(lam, policy="abs")
    assert projected.dtype == torch.float64
    assert torch.all(projected > 0)
