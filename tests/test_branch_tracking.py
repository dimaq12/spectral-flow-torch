from __future__ import annotations

import pytest
import torch

import sft_torch as sft


@pytest.mark.integration
def test_projector_tracking_detects_ep_swap_and_overlap():
    mats = sft.topology.ep2_loop(radius=1e-2, steps=128)
    tracked, _perms, min_overlap = sft.topology.track_projectors(mats)
    assert min_overlap > 0.95
    phases = torch.angle(tracked[:, 0])
    for i in range(1, phases.numel()):
        delta = phases[i] - phases[i - 1]
        if delta > torch.pi:
            phases[i:] -= 2.0 * torch.pi
        elif delta < -torch.pi:
            phases[i:] += 2.0 * torch.pi
    winding = abs(float(((phases[-1] - phases[0]) / (2.0 * torch.pi)).detach().cpu()))
    assert abs(winding - 0.5) < 0.05


@pytest.mark.integration
def test_sorted_endpoint_is_negative_control_for_ep_loop():
    mats = sft.topology.ep2_loop(radius=1e-2, steps=128)
    sorted_perm = sft.topology.sorted_endpoint_permutation(mats)
    assert sorted_perm == [0, 1]


@pytest.mark.unit
def test_projector_tracking_reports_overlap_not_assignment_score():
    mats = sft.topology.ep2_loop(radius=1e-2, steps=32)
    _tracked, _perms, min_overlap = sft.topology.track_projectors(mats)
    assert 0.0 <= min_overlap <= 1.0 + 1e-12


@pytest.mark.unit
def test_projector_tracking_large_n_uses_greedy_fallback_quickly():
    base = torch.arange(1, 10, dtype=torch.float64).to(torch.complex128)
    mats = torch.stack(
        [
            torch.diag(base),
            torch.diag(base + (1e-3 + 1e-4j)),
            torch.diag(base + (2e-3 + 2e-4j)),
        ]
    )
    tracked, perms, min_overlap = sft.topology.track_projectors(mats)
    assert tracked.shape == (3, 9)
    assert len(perms) == 2
    assert min_overlap > 0.99
