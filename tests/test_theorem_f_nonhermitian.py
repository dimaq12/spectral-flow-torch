from __future__ import annotations

import pytest
import torch

import sft_torch as sft


def ep_program(z: float):
    basis = torch.stack([torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.complex128)])
    return sft.operator(sft.topology.ep2_matrix(z), basis, hermitian=False).compile()


@pytest.mark.integration
def test_proxy_step_local_error_stays_below_epsilon():
    program = ep_program(0.5)
    eps = 1e-5
    h = program.suggested_step(eps, mode="proxy")
    dk = torch.tensor([0.25 * h], dtype=torch.complex128)
    pred = program.predict(dk)
    exact = program.spectrum(dk)
    err = float(torch.linalg.vector_norm(pred - exact).detach().cpu())
    assert err / eps <= 1.0


@pytest.mark.integration
def test_refresh_bound_grows_near_ep():
    far = ep_program(0.5)
    near = ep_program(1e-4)
    far_bound = far.refresh_bound(path_length=0.02, epsilon=1e-6, mode="proxy")
    near_bound = near.refresh_bound(path_length=0.02, epsilon=1e-6, mode="proxy")
    assert near_bound > far_bound


@pytest.mark.integration
def test_segmented_conditioned_continue_beats_naive_one_step():
    program = ep_program(1e-3)
    dk = torch.tensor([2e-3], dtype=torch.complex128)
    exact = program.spectrum(dk)
    naive_err = torch.linalg.vector_norm(program.predict(dk) - exact)
    segmented_err = torch.linalg.vector_norm(program.conditioned_continue(dk, epsilon=1e-5, mode="proxy") - exact)
    assert segmented_err < naive_err
