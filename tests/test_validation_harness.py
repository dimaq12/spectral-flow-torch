from __future__ import annotations

import json

import pytest

from sft_torch.validate import run_validation, write_reports


@pytest.mark.unit
def test_validation_harness_runs_grouped_gates_without_benchmarks(tmp_path):
    payload = run_validation(include_benchmarks=False)
    assert payload["passed"]
    assert {c["name"] for c in payload["checks"]} >= {
        "core_diagonal_exact_prediction",
        "omega_power_law_closed_form",
        "nonselfadjoint_ch_proxy_bounds_exact",
        "ep_projector_monodromy_swap",
    }
    write_reports(payload, tmp_path)
    data = json.loads((tmp_path / "sft_torch_validation.json").read_text(encoding="utf-8"))
    assert data["passed"]
    assert (tmp_path / "SFT_TORCH_VALIDATION.md").exists()
