from __future__ import annotations

import pytest
import torch

import sft_torch as sft
from sft_torch.core import _eig_biorthogonal


@pytest.mark.integration
def test_projector_tracking_theory_ep_loop_gates():
    mats = sft.topology.ep2_loop(radius=0.25, steps=160)
    tracked, _perms, min_overlap = sft.topology.track_projectors(mats)
    assert sft.topology.endpoint_permutation(tracked) == [1, 0]
    assert sft.topology.sorted_endpoint_permutation(mats) == [0, 1]
    assert abs(abs(sft.topology.tracked_gap_winding(tracked)) - 0.5) < 0.08
    assert min_overlap > 0.95


@pytest.mark.integration
def test_projector_tracking_near_ep_path_has_no_monodromy_and_normalized_gram():
    gammas = torch.linspace(0.3, 0.99, 80, dtype=torch.float64)
    mats = torch.stack([sft.topology.ep2_matrix(1.0 - float(g) ** 2) for g in gammas])
    tracked, _perms, min_overlap = sft.topology.track_projectors(mats)
    assert sft.topology.endpoint_permutation(tracked) == [0, 1]
    assert min_overlap > 0.95
    max_gram_error = 0.0
    for A in mats[::10]:
        _lam, right, left, _overlap = _eig_biorthogonal(A)
        gram = left.conj().T @ right
        max_gram_error = max(max_gram_error, float(torch.max(torch.abs(gram - torch.eye(2, dtype=gram.dtype))).detach().cpu()))
    assert max_gram_error < 1e-10
