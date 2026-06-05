from __future__ import annotations

import pytest
import torch

import sft_torch as sft


KS = (2, 4, 8, 16)


def diagonal_power_program(alpha: float = 1.25, n: int = 64):
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    A0 = torch.diag(idx**alpha)
    basis = {"kind": "diagonal", "diag": torch.eye(n, dtype=torch.float64)}
    spec = sft.OperatorSpec(A0=A0, basis=basis, topology="operator", lift="diagonal_power")
    return spec.plan(dtype=torch.float64).compile()


@pytest.mark.integration
def test_w_to_spectrum_to_omega_matches_direct_tail():
    program = diagonal_power_program()
    dk = 0.002 * torch.linspace(-1.0, 1.0, program.M, dtype=torch.float64)
    predicted = program.predict(dk)
    built = program.spectrum(dk)
    assert torch.allclose(predicted, built, atol=1e-11, rtol=1e-11)

    direct = sft.tail.omega_vec(predicted, KS, require_divisors=True)
    through_program = program.tail_predict(dk, KS, strict=True).omega
    assert torch.allclose(direct, through_program, atol=1e-14, rtol=1e-14)


@pytest.mark.integration
def test_local_omega_inverse_moves_tail_toward_target():
    program = diagonal_power_program()
    base = program.tail(KS, strict=True).omega
    target = base + torch.tensor([0.004, 0.006, 0.007, 0.008], dtype=torch.float64)

    result = program.tail_inverse(target, KS, eps=1e-4)
    achieved = sft.tail.omega_vec(program.predict(result.dk), KS, require_divisors=True)
    base_error = torch.linalg.vector_norm(base - target)
    achieved_error = torch.linalg.vector_norm(achieved - target)

    assert achieved_error < base_error
    assert float(achieved_error) < 0.0025
    assert result.dk.shape == (program.M,)
    assert torch.isfinite(result.dk).all()


@pytest.mark.integration
def test_w_pinv_recovers_local_spectral_parameters():
    program = diagonal_power_program()
    true_dk = 0.001 * torch.sin(torch.arange(program.M, dtype=torch.float64))
    target = program.predict(true_dk)
    recovered = program.W_pinv @ (target - program.lam0)
    assert torch.allclose(recovered, true_dk, atol=1e-12, rtol=1e-12)


@pytest.mark.integration
def test_isospectral_nullspace_negative_control_leaves_omega_unchanged():
    program = diagonal_power_program(n=32)
    null = program.nullspace()
    assert null.shape[1] == 0

    # Duplicate two basis directions to create a true W-null perturbation:
    idx = torch.arange(1, 33, dtype=torch.float64)
    A0 = torch.diag(idx**1.2)
    diag = torch.cat([torch.eye(32, dtype=torch.float64), torch.eye(1, 32, dtype=torch.float64)], dim=0)
    duplicate = sft.OperatorSpec(A0=A0, basis={"kind": "diagonal", "diag": diag}).plan(dtype=torch.float64).compile()
    null = duplicate.nullspace()
    assert null.shape[1] >= 1

    dk = 0.05 * null[:, 0]
    assert torch.linalg.vector_norm(duplicate.W @ dk) < 1e-12
    assert torch.allclose(duplicate.predict(dk), duplicate.lam0, atol=1e-12, rtol=1e-12)
    assert torch.allclose(
        sft.tail.omega_vec(duplicate.predict(dk), (2, 4, 8), require_divisors=True),
        sft.tail.omega_vec(duplicate.lam0, (2, 4, 8), require_divisors=True),
        atol=1e-12,
        rtol=1e-12,
    )
