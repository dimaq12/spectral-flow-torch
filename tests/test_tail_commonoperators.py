from __future__ import annotations

import math

import pytest
import torch

import sft_torch as sft


KS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)
N = math.lcm(*KS) * 4


def power_spectrum(alpha: float, n: int = N) -> torch.Tensor:
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    return idx**alpha


def log_corrected(alpha: float, beta: float, n: int = N) -> torch.Tensor:
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    return idx**alpha * torch.log(idx + 1.0) ** beta


def wiggle(alpha: float, amplitude: float, phase: float = 0.0, n: int = N) -> torch.Tensor:
    idx = torch.arange(1, n + 1, dtype=torch.float64)
    base_gaps = alpha * idx ** max(alpha - 1.0, 0.0)
    modulation = 1.0 + amplitude * torch.sin(0.37 * idx + phase)
    assert torch.min(modulation) > 0
    return torch.cumsum(base_gaps * modulation, dim=0)


def spacing_cv(lam: torch.Tensor) -> float:
    gaps = torch.diff(sft.tail.ensure_spectrum(lam, sort=False))
    return float((torch.std(gaps) / torch.mean(gaps)).detach().cpu())


@pytest.mark.integration
def test_omega_exact_kernel_linear_spectrum():
    lam = 3.7 * torch.arange(1, N + 1, dtype=torch.float64)
    om = sft.tail.omega_vec(lam, KS, require_divisors=True)
    assert float(torch.max(torch.abs(om))) < 1e-14


@pytest.mark.integration
def test_omega_power_law_closed_form():
    max_err = 0.0
    for alpha in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        observed = sft.tail.omega_vec(power_spectrum(alpha), KS, require_divisors=True)
        expected = sft.tail.omega_theory(alpha, KS, dtype=torch.float64)
        max_err = max(max_err, float(torch.max(torch.abs(observed - expected))))
    assert max_err < 1e-14


@pytest.mark.integration
def test_s_operator_power_law_closed_form():
    tau = math.log(2.0)
    for alpha in (0.75, 1.0, 1.5):
        observed = sft.tail.s_operator(power_spectrum(alpha), tau)
        expected = sft.tail.s_theory(alpha, tau, dtype=torch.float64)
        assert torch.allclose(observed, expected, atol=1e-14, rtol=1e-14)


@pytest.mark.integration
def test_omega_scale_invariance_and_affine_bound():
    base = wiggle(alpha=1.35, amplitude=0.08)
    base_omega = sft.tail.omega_vec(base, KS, require_divisors=True)
    scaled = sft.tail.omega_vec(123.45 * base, KS, require_divisors=True)
    assert float(torch.max(torch.abs(base_omega - scaled))) < 1e-14

    a, b = 2.5, 17.0
    shifted = a * base + b
    affine_delta = float(torch.max(torch.abs(sft.tail.omega_vec(shifted, KS, require_divisors=True) - base_omega)))
    affine_bound = abs(b) / float((a * base[-1] + b).detach().cpu())
    assert affine_delta / affine_bound <= 1.0


@pytest.mark.integration
def test_omega_negative_control_nonlinear_remap_changes_omega():
    base = wiggle(alpha=1.35, amplitude=0.08)
    delta = torch.linalg.vector_norm(
        sft.tail.omega_vec(base**1.25, KS, require_divisors=True)
        - sft.tail.omega_vec(base, KS, require_divisors=True)
    )
    assert float(delta) >= 0.08


@pytest.mark.integration
def test_karamata_log_correction_converges():
    deviations = []
    for mult in (4, 8, 16, 32):
        n = math.lcm(*KS) * mult
        deviations.append(abs(float(sft.tail.omega(log_corrected(1.0, 1.0, n=n), 2, require_divisor=True))))
    assert all(a > b for a, b in zip(deviations, deviations[1:]))


@pytest.mark.integration
def test_causal_controls_alpha_vs_spacing_interventions():
    omega2 = [float(sft.tail.omega(power_spectrum(alpha), 2, require_divisor=True)) for alpha in (0.6, 0.8, 1.0, 1.2, 1.5)]
    assert all(a < b for a, b in zip(omega2, omega2[1:]))

    clean = power_spectrum(1.35)
    perturbed = wiggle(alpha=1.35, amplitude=0.35, phase=1.7)
    omega_dist = torch.linalg.vector_norm(
        sft.tail.omega_vec(clean, KS, require_divisors=True)
        - sft.tail.omega_vec(perturbed, KS, require_divisors=True)
    )
    cv_delta = abs(spacing_cv(clean) - spacing_cv(perturbed))
    assert float(omega_dist) < 0.03
    assert cv_delta > 0.005


@pytest.mark.integration
def test_causal_growth_intervention_omega_separates():
    shared = wiggle(alpha=1.0, amplitude=0.08)
    low = power_spectrum(0.75) + 0.01 * shared
    high = power_spectrum(1.65) + 0.01 * shared
    distance = torch.linalg.vector_norm(
        sft.tail.omega_vec(low, KS, require_divisors=True)
        - sft.tail.omega_vec(high, KS, require_divisors=True)
    )
    assert float(distance) >= 0.25


@pytest.mark.integration
def test_unsorted_input_rejected_in_proof_mode():
    lam = torch.tensor([1.0, 3.0, 2.0, 4.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="increasing"):
        sft.tail.ensure_spectrum(lam, sort=False)


@pytest.mark.integration
def test_small_monotone_noise_robustness():
    gen = torch.Generator(device="cpu").manual_seed(20260605)
    base = power_spectrum(1.25)
    gaps = torch.diff(base, prepend=torch.zeros(1, dtype=base.dtype))
    noise = 1.0 + 0.001 * torch.randn(base.numel(), generator=gen, dtype=base.dtype)
    noisy = torch.cumsum(torch.clamp(gaps * noise, min=torch.finfo(base.dtype).eps), dim=0)
    delta = torch.linalg.vector_norm(
        sft.tail.omega_vec(base, KS, require_divisors=True)
        - sft.tail.omega_vec(noisy, KS, require_divisors=True)
    )
    assert float(delta) <= 0.01


@pytest.mark.integration
def test_convergence_rate_diagnostics_detect_log_correction():
    residuals = []
    for mult in (4, 8, 16):
        n = math.lcm(*KS) * mult
        diag = sft.tail.convergence_rate_diagnostics(log_corrected(1.0, 1.0, n=n), KS)
        assert diag["alpha"] is not None
        assert diag["log_rate_proxy"] is not None
        residuals.append(diag["karamata_residual"])
    assert all(a > b for a, b in zip(residuals, residuals[1:]))
