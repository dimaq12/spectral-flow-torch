from __future__ import annotations

import pytest
import torch

import sft_torch as sft


def pt_program(gamma: float):
    A0 = sft.topology.ep2_matrix(1.0 - gamma**2)
    basis = torch.stack([torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.complex128)])
    return sft.operator(A0, basis, hermitian=False).compile()


@pytest.mark.integration
def test_cheap_ch_proxy_upper_bounds_exact_on_pt_gate():
    program = pt_program(0.6)
    exact = program.c_h_prime(mode="exact")
    proxy = program.c_h_prime(mode="proxy")
    assert exact > 0
    assert proxy >= exact


@pytest.mark.integration
def test_cheap_ch_proxy_detects_ep_blowup():
    far = pt_program(0.3)
    near = pt_program(0.99)
    assert near.c_h_prime(mode="proxy") / far.c_h_prime(mode="proxy") > 10.0
    assert near.suggested_step(1e-6, mode="proxy") < far.suggested_step(1e-6, mode="proxy")


@pytest.mark.integration
def test_stability_diagnostics_expose_gap_and_kbio():
    program = pt_program(0.8)
    diag = program.stability_diagnostics(exact=True)
    assert diag["min_gap"] > 0
    assert diag["K_bio"] >= 1.0
    assert diag["C_proxy"] >= diag["C_exact"] > 0
