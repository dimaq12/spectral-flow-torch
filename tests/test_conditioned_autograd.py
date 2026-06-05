from __future__ import annotations

import pytest
import torch

import sft_torch as sft


@pytest.mark.integration
def test_conditioned_step_and_refresh_bound_are_finite():
    family = sft.families.avoided_crossing_2x2(Delta=0.4)
    program = sft.operator(family.A0, family._basis_backend.stack).compile()
    c_h = program.c_h_prime()
    step = program.suggested_step(1e-3)
    bound = program.refresh_bound(path_length=0.5, epsilon=1e-3)
    assert c_h > 0
    assert step > 0
    assert bound >= 1
    assert program.conditioned_continue(torch.tensor([0.2, 0.1], dtype=torch.float64), epsilon=1e-3).shape == (2,)


@pytest.mark.integration
def test_predict_only_autograd_matches_frozen_w_gradient():
    family = sft.families.diagonal(4)
    program = sft.operator(family.A0, {"kind": "diagonal", "diag": family._basis_backend.diag}).compile()
    dk = torch.zeros(program.M, dtype=torch.float64, requires_grad=True)
    target = program.lam0 + torch.tensor([0.1, -0.2, 0.05, 0.03], dtype=torch.float64)
    loss = program.predict_only_loss(dk, target)
    loss.backward()

    residual = program.predict_only(dk.detach()) - target
    expected_grad = 2.0 * (program.W.detach().T @ residual)
    assert torch.allclose(dk.grad, expected_grad, atol=1e-12, rtol=1e-12)


@pytest.mark.integration
def test_nonhermitian_hessian_constant_exposes_ep_growth():
    A0, basis = sft.topology.ep2_matrix(0.2), torch.stack(
        [
            torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.complex128),
        ]
    )
    far = sft.operator(A0, basis, hermitian=False).compile()
    near = sft.operator(sft.topology.ep2_matrix(1e-3), basis, hermitian=False).compile()
    assert near.c_h_prime() > far.c_h_prime()
