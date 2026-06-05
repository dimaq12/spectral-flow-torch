from __future__ import annotations

import pytest
import torch

import sft_torch as sft


@pytest.mark.integration
def test_commuting_diagonal_family_has_zero_commutator_and_exact_prediction():
    A0 = torch.diag(torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64))
    basis = {"kind": "diagonal", "diag": torch.eye(3, dtype=torch.float64)}
    family = sft.OperatorFamily(A0, basis)
    dk = torch.tensor([0.2, -0.1, 0.05], dtype=torch.float64)
    assert family.commutator_norm() == 0.0
    assert torch.allclose(family.predict(dk), family.spectrum(dk), atol=1e-12, rtol=1e-12)


@pytest.mark.integration
def test_segmented_refresh_improves_noncommuting_frozen_w_prediction():
    A0 = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    Bx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    Bz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    family = sft.OperatorFamily(A0, torch.stack([Bx, Bz]))
    dk = torch.tensor([0.8, 0.2], dtype=torch.float64)

    exact = family.spectrum(dk)
    frozen_err = torch.linalg.vector_norm(family.predict(dk) - exact)
    continued_err = torch.linalg.vector_norm(family.continue_predict(dk, segments=32) - exact)

    assert family.commutator_norm() > 0.0
    assert continued_err < frozen_err


@pytest.mark.integration
def test_program_exposes_noncommutative_diagnostics():
    A0 = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    Bx = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    Bz = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    program = sft.operator(A0, torch.stack([Bx, Bz])).compile()
    dk = torch.tensor([0.5, 0.1], dtype=torch.float64)
    assert program.commutator_norm(relative=True) > 0.0
    assert program.continue_predict(dk, segments=8).shape == (2,)
