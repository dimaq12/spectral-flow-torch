from __future__ import annotations

from math import lcm

import pytest
import torch

import sft_torch as sft


KS = (2, 3, 4, 5, 6, 8, 10, 12)
N = lcm(*KS)


def tail_program(alpha: float = 1.25, beta: float = 0.35):
    n = torch.arange(1, N + 1, dtype=torch.float64)
    lam0 = n**alpha * torch.log(n + 1.0) ** beta
    d_alpha = lam0 * torch.log(n)
    d_beta = lam0 * torch.log(torch.log(n + 1.0))
    return sft.operator(torch.diag(lam0), {"kind": "diagonal", "diag": torch.stack([d_alpha, d_beta])}).compile()


def true_tail(alpha: float, beta: float):
    n = torch.arange(1, N + 1, dtype=torch.float64)
    return n**alpha * torch.log(n + 1.0) ** beta


@pytest.mark.integration
def test_w_to_omega_jacobian_prediction_is_second_order():
    program = tail_program()
    direction = torch.tensor([0.015, -0.012], dtype=program.dtype)
    scales = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float64)
    spec_errors = []
    omega_errors = []
    for scale in scales:
        dk = direction * scale
        pred = program.predict(dk)
        truth = true_tail(1.25 + float(dk[0]), 0.35 + float(dk[1]))
        spec_errors.append(float((torch.max(torch.abs(pred - truth)) / torch.max(torch.abs(truth))).detach().cpu()))
        omega_errors.append(float(torch.max(torch.abs(sft.tail.omega_vec(pred, KS, require_divisors=True) - sft.tail.omega_vec(truth, KS, require_divisors=True))).detach().cpu()))
    assert spec_errors[-1] < 0.003
    assert omega_errors[-1] < 0.002
    assert spec_errors[-1] / spec_errors[0] > 8.0
    assert omega_errors[-1] / omega_errors[0] > 8.0


@pytest.mark.integration
def test_omega_jacobian_quadratic_residual_and_local_inverse_design():
    program = tail_program()
    dk = torch.tensor([0.004, -0.003], dtype=program.dtype)
    small = program.omega_quadratic_residual(0.5 * dk, KS)
    large = program.omega_quadratic_residual(dk, KS)
    assert large["residual"] > small["residual"]
    assert large["residual_over_dk2"] < 10.0

    target_delta = torch.tensor([0.015, -0.012], dtype=program.dtype)
    target = true_tail(1.25 + float(target_delta[0]), 0.35 + float(target_delta[1]))
    linear_delta = program.W_pinv @ (target - program.lam0)
    pred_omega = sft.tail.omega_vec(program.predict(linear_delta), KS, require_divisors=True)
    target_omega = sft.tail.omega_vec(target, KS, require_divisors=True)
    assert torch.linalg.vector_norm(linear_delta - target_delta) < 0.01
    assert torch.max(torch.abs(pred_omega - target_omega)) < 0.0015


@pytest.mark.integration
def test_isospectral_nullspace_negative_control_leaves_omega_unchanged():
    program = tail_program(alpha=1.2, beta=0.2)
    null = program.nullspace()
    if null.numel() == 0:
        pytest.skip("tail tangent fixture has no nullspace")
    dk = null[:, 0].real * 0.01
    base = sft.tail.omega_vec(program.lam0, KS, require_divisors=True)
    moved = sft.tail.omega_vec(program.predict(dk), KS, require_divisors=True)
    assert torch.max(torch.abs(moved - base)) < 1e-10
