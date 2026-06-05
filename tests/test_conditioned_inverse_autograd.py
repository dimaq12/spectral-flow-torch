from __future__ import annotations

import pytest
import torch

import sft_torch as sft


@pytest.mark.integration
def test_execution_plan_predict_only_loss_routes_to_frozen_w():
    family = sft.families.diagonal(3)
    spec = sft.OperatorSpec(A0=family.A0, basis={"kind": "diagonal", "diag": family._basis_backend.diag})
    program = spec.plan(autograd="predict_only").compile()
    dk = torch.zeros(program.M, dtype=program.dtype, requires_grad=True)
    target = program.lam0 + torch.tensor([0.1, -0.1, 0.05], dtype=program.dtype)
    loss = program.loss(dk, target)
    loss.backward()
    assert torch.allclose(dk.grad, 2.0 * (program.W.T @ (program.lam0 - target)), atol=1e-12, rtol=1e-12)


@pytest.mark.integration
def test_program_ep_inverse_uses_puiseux_coordinates():
    z = torch.tensor(1e-5 + 2e-5j, dtype=torch.complex128)
    vals = torch.linalg.eigvals(sft.topology.ep2_matrix(z))
    program = sft.operator(sft.topology.ep2_matrix(0.5), torch.zeros((1, 2, 2), dtype=torch.complex128), hermitian=False).compile()
    recovered = program.ep_inverse(vals, order=2, scale=1.0)
    assert torch.allclose(recovered, z, atol=1e-12, rtol=1e-12)


@pytest.mark.unit
def test_loss_rejects_mismatched_target_shape_in_all_modes():
    family = sft.families.diagonal(3)
    spec = sft.OperatorSpec(A0=family.A0, basis={"kind": "diagonal", "diag": family._basis_backend.diag})
    off = spec.plan(autograd="off").compile()
    frozen = spec.plan(autograd="predict_only").compile()
    with pytest.raises(ValueError, match="target must have shape"):
        off.loss(torch.zeros(off.M, dtype=off.dtype), torch.zeros(2, dtype=off.dtype))
    with pytest.raises(ValueError, match="target must have shape"):
        frozen.loss(torch.zeros(frozen.M, dtype=frozen.dtype), torch.zeros(2, dtype=frozen.dtype))


@pytest.mark.integration
def test_predict_only_complex_loss_keeps_gradient_only_on_dk():
    A0 = sft.topology.ep2_matrix(0.5)
    basis = torch.stack([torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.complex128)])
    program = sft.operator(A0, basis, hermitian=False).spec.plan(autograd="predict_only").compile()
    dk = torch.zeros(program.M, dtype=program.dtype, requires_grad=True)
    target = program.lam0 + torch.tensor([0.01 + 0.02j, -0.02 + 0.01j], dtype=program.dtype)
    loss = program.loss(dk, target)
    loss.backward()
    assert dk.grad is not None
    assert torch.isfinite(dk.grad.real).all()
    assert not program.W.requires_grad


@pytest.mark.integration
def test_conditioned_refresh_bound_is_finite_and_segments_prediction_shape():
    program = sft.operator(sft.topology.ep2_matrix(1e-2), torch.stack([torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.complex128)]), hermitian=False).compile()
    dk = torch.tensor([1e-3], dtype=program.dtype)
    segments = program.refresh_bound(float(torch.linalg.vector_norm(dk)), epsilon=1e-6, mode="proxy")
    pred = program.conditioned_continue(dk, epsilon=1e-6, mode="proxy")
    assert segments >= 1
    assert pred.shape == program.lam0.shape
    assert torch.isfinite(pred.real).all()
