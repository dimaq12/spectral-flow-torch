from __future__ import annotations

import math

import pytest
import torch

import sft_torch as sft


def pt_program(gamma: float):
    z = 1.0 - gamma**2
    basis = torch.stack([torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.complex128)])
    return sft.operator(sft.topology.ep2_matrix(z), basis, hermitian=False).compile()


def random_complex_program(n: int = 7, m: int = 3, *, seed: int = 20240605):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    diag = torch.linspace(-2.0, 2.0, n, dtype=torch.float64).to(torch.complex128)
    diag = diag + 0.13j * torch.arange(n, dtype=torch.float64).to(torch.complex128)
    A0 = torch.diag(diag)
    upper = torch.triu(torch.randn(n, n, generator=gen, dtype=torch.float64).to(torch.complex128), diagonal=1)
    A0 = A0 + (0.7 / n) * upper
    basis = []
    for _ in range(m):
        real = torch.randn(n, n, generator=gen, dtype=torch.float64)
        imag = torch.randn(n, n, generator=gen, dtype=torch.float64)
        basis.append(torch.complex(real, imag) / math.sqrt(n))
    return sft.operator(A0, torch.stack(basis), hermitian=False).compile()


def branch_match(reference: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    remaining = list(range(values.numel()))
    out = []
    for value in reference:
        distances = torch.abs(values[remaining] - value)
        local = int(torch.argmin(distances).detach().cpu())
        out.append(values[remaining.pop(local)])
    return torch.stack(out)


@pytest.mark.integration
def test_ch_proxy_matches_theory_stand_on_pt_and_random_complex():
    rows = [pt_program(g).stability_diagnostics(exact=True) for g in (0.3, 0.7, 0.9, 0.97, 0.995)]
    rows.append(random_complex_program().stability_diagnostics(exact=True))
    assert all(row["C_proxy"] >= row["C_exact"] * (1.0 - 1e-10) for row in rows)
    assert rows[-2]["C_proxy"] / rows[0]["C_proxy"] > 100.0
    assert pt_program(0.3).suggested_step(1e-6, mode="proxy") / pt_program(0.995).suggested_step(1e-6, mode="proxy") > 10.0


@pytest.mark.integration
def test_proxy_step_local_error_is_below_epsilon_for_theory_cases():
    eps = 1e-6
    for program in (pt_program(0.7), pt_program(0.97), random_complex_program()):
        step = program.suggested_step(eps, mode="proxy")
        dk = torch.zeros(program.M, dtype=program.dtype)
        dk[0] = min(step * 0.5, 1e-3)
        pred = program.predict(dk)
        exact = branch_match(pred, program.spectrum(dk))
        err = float(torch.max(torch.abs(exact - pred)).detach().cpu())
        assert err / eps <= 1.0


@pytest.mark.integration
def test_theorem_f_refresh_bound_and_segmented_advantage_near_ep():
    far = pt_program(0.3)
    near = pt_program(0.995)
    far_bound = far.refresh_bound(0.02, 1e-6, mode="proxy")
    near_bound = near.refresh_bound(0.02, 1e-6, mode="proxy")
    assert near_bound > far_bound * 10

    dk = torch.tensor([-0.02], dtype=near.dtype)
    naive = near.predict(dk)
    segmented = near.conditioned_continue(dk, epsilon=1e-6, mode="proxy")
    exact_naive = branch_match(naive, near.spectrum(dk))
    exact_segmented = branch_match(segmented, near.spectrum(dk))
    naive_err = torch.max(torch.abs(exact_naive - naive))
    segmented_err = torch.max(torch.abs(exact_segmented - segmented))
    assert naive_err / torch.clamp(segmented_err, min=1e-300) > 10.0


@pytest.mark.integration
def test_biorthogonal_hessian_finite_difference_random_complex():
    program = random_complex_program(n=5, m=2)
    H = program.hessian()
    eps = 1e-5
    base_W = program.W
    for j in range(program.M):
        dk = torch.zeros(program.M, dtype=program.dtype)
        dk[j] = eps
        shifted = sft.OperatorFamily(program.family.A0 + program.family._basis_backend.build_delta(dk), program.family._basis_backend, hermitian=False)
        order = []
        remaining = list(range(program.N))
        for value in program.lam0:
            distances = torch.abs(shifted.lam0[remaining] - value)
            local = int(torch.argmin(distances).detach().cpu())
            order.append(remaining.pop(local))
        fd_col = (shifted.W[order] - base_W)[:, j] / eps
        assert torch.max(torch.abs(fd_col - H[:, j, j])) < 1e-2
