from __future__ import annotations

import pytest
import torch

import sft_torch as sft


def companion_ep(order: int, z) -> torch.Tensor:
    q = int(order)
    A = sft.algebra.jordan_fuse(q)
    A = A.clone()
    A[-1, 0] = torch.as_tensor(z, dtype=torch.complex128)
    return A


@pytest.mark.integration
def test_exceptional_point_atlas_finds_origin_candidate():
    values = torch.tensor([0.1 + 0j, 0.01 + 0j, 0.0 + 0j, -0.01 + 0j], dtype=torch.complex128)
    atlas = sft.topology.exceptional_point_atlas(values)
    assert abs(atlas["best"]["z"]) < 1e-12
    assert atlas["best"]["gap"] < 1e-8


@pytest.mark.integration
def test_jordan_fingerprint_detects_fused_ep4():
    J = sft.algebra.jordan_fuse(4)
    fp = sft.algebra.jordan_fingerprint(J)
    assert fp.algebraic_multiplicity == 4
    assert fp.geometric_multiplicity == 1
    assert fp.nilpotent_index == 4


@pytest.mark.integration
def test_ep4_puiseux_exponent_and_calibrated_inverse():
    radii = torch.logspace(-8, -4, 8, dtype=torch.float64)
    branch_values = []
    for r in radii:
        vals = torch.linalg.eigvals(companion_ep(4, r.to(torch.complex128)))
        branch_values.append(torch.max(torch.abs(vals)))
    exponent = sft.ep.puiseux_exponent_fit(radii, torch.stack(branch_values))
    assert abs(exponent - 0.25) < 0.03

    z_cal = torch.tensor(1e-4 + 0j, dtype=torch.complex128)
    scale = sft.ep.calibrate_puiseux_scale(torch.linalg.eigvals(companion_ep(4, z_cal)), z_cal, order=4)
    z = torch.tensor(3e-5 + 2e-5j, dtype=torch.complex128)
    recovered = sft.ep.puiseux_inverse_calibrated(torch.linalg.eigvals(companion_ep(4, z)), scale, order=4)
    assert torch.allclose(recovered, z, atol=1e-10, rtol=1e-8)


@pytest.mark.integration
def test_naive_linear_inverse_fails_near_ep():
    z = torch.tensor(1e-6 + 0j, dtype=torch.complex128)
    vals = torch.linalg.eigvals(companion_ep(2, z))
    good = sft.ep.puiseux_inverse(vals, order=2)
    bad = sft.ep.naive_linear_inverse(vals)
    assert torch.abs(good - z) < 1e-12
    assert torch.abs(bad - z) / torch.abs(z) > 0.9
