from __future__ import annotations

import inspect

import pytest
import torch

import sft_torch as sft


@pytest.mark.unit
def test_optional_nonselfadjoint_dashboards_are_finite():
    A = torch.tensor([[1.0 + 0.0j, 2.0 + 1.0j], [0.0 + 0.0j, 1.5 + 0.3j]], dtype=torch.complex128)
    normality = sft.diagnostics.normality_defect(A)
    cond = sft.diagnostics.eigenbasis_condition(A)
    resolvent = sft.diagnostics.resolvent_amplification(A, grid=9)
    numerical_range = sft.diagnostics.numerical_range_proxy(A, samples=64)
    assert normality > 0
    assert cond >= 1
    assert resolvent["max_resolvent"] >= resolvent["median_resolvent"] > 0
    assert numerical_range["rayleigh_radius_p95"] > 0


@pytest.mark.unit
def test_pseudospectrum_diagnostics_are_not_called_from_explain_hot_path():
    source = inspect.getsource(sft.SpectralProgram.explain)
    assert "resolvent_amplification" not in source
    assert "numerical_range_proxy" not in source
