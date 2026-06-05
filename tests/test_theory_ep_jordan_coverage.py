from __future__ import annotations

import pytest
import torch

import sft_torch as sft


@pytest.mark.integration
@pytest.mark.parametrize("order,expected,tol", [(2, 0.5, 0.03), (4, 0.25, 0.04), (8, 0.125, 0.05)])
def test_ep_hierarchy_puiseux_exponents(order, expected, tol):
    radii = torch.logspace(-8, -4, 9, dtype=torch.float64)
    branches = []
    for r in radii:
        vals = torch.linalg.eigvals(sft.ep.ep_companion_matrix(order, r.to(torch.complex128)))
        branches.append(torch.max(torch.abs(vals)))
    exponent = sft.ep.puiseux_exponent_fit(radii, torch.stack(branches))
    assert abs(exponent - expected) < tol


@pytest.mark.integration
@pytest.mark.parametrize("order", [2, 4, 8])
def test_calibrated_puiseux_inverse_is_scale_stable(order):
    z_cal = torch.tensor(1e-4 + 0j, dtype=torch.complex128)
    scale = sft.ep.calibrate_puiseux_scale(torch.linalg.eigvals(sft.ep.ep_companion_matrix(order, z_cal)), z_cal, order=order)
    for z in (1e-8 + 0j, 3e-7 + 2e-7j, 1e-5 - 2e-6j):
        z_t = torch.tensor(z, dtype=torch.complex128)
        vals = torch.linalg.eigvals(sft.ep.ep_companion_matrix(order, z_t))
        recovered = sft.ep.puiseux_inverse_calibrated(vals, scale, order=order)
        assert torch.abs(recovered - z_t) / torch.clamp(torch.abs(z_t), min=1e-300) < 1e-6


@pytest.mark.integration
def test_jordan_fuse_and_multi_jordan_hierarchy_fingerprints():
    fp4 = sft.algebra.jordan_fingerprint(sft.algebra.jordan_fuse(4))
    assert fp4.algebraic_multiplicity == 4
    assert fp4.geometric_multiplicity == 1
    assert fp4.nilpotent_index == 4

    multi = sft.algebra.multi_jordan_fuse(4, 2)
    fp_multi = sft.algebra.jordan_fingerprint(multi)
    assert fp_multi.algebraic_multiplicity == 6
    assert fp_multi.geometric_multiplicity == 2
    assert fp_multi.nilpotent_index == 4


@pytest.mark.integration
def test_naive_linear_inverse_fails_across_ep_scales():
    ratios = []
    for order in (2, 4):
        z = torch.tensor(1e-8 + 0j, dtype=torch.complex128)
        vals = torch.linalg.eigvals(sft.ep.ep_companion_matrix(order, z))
        good = sft.ep.puiseux_inverse(vals, order=order)
        bad = sft.ep.naive_linear_inverse(vals)
        assert torch.abs(good - z) / torch.abs(z) < 1e-6
        ratios.append(float((torch.abs(bad - z) / torch.abs(z)).detach().cpu()))
    assert min(ratios) > 0.9
