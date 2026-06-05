from __future__ import annotations

import inspect

import pytest
import torch

import sft_torch as sft
from sft_torch import bench


@pytest.mark.unit
def test_edge_laplacian_materialization_is_edge_linear(fixture_graph_edges):
    n = 20
    program = sft.graph(fixture_graph_edges, n=n).laplacian().compile()
    edges = fixture_graph_edges.shape[1]
    assert program.family.basis_kind == "edge_laplacian"
    assert program.family.materialized_elements == edges * n
    assert program.family.materialized_elements < edges * n * n


@pytest.mark.unit
def test_predict_many_is_single_batched_matmul():
    source = inspect.getsource(sft.OperatorFamily.predict_many)
    assert "@" in source
    assert "for " not in source

    fam = sft.families.random(16, 5, seed=7)
    dk = torch.randn(32, fam.M, dtype=fam.dtype)
    batched = fam.predict_many(dk)
    looped = torch.stack([fam.predict(row) for row in dk])
    assert torch.allclose(batched, looped, atol=1e-12, rtol=1e-12)


@pytest.mark.unit
def test_program_explain_exposes_float32_warning():
    program = sft.families.random(10, 3, seed=3, dtype=torch.float32)
    wrapped = sft.operator(program.A0, program._basis_backend.stack).compile(dtype=torch.float32)
    warnings = wrapped.explain()["warnings"]
    assert any("float32" in warning for warning in warnings)


@pytest.mark.unit
def test_benchmark_core_json_metrics_contract():
    result = bench.run_core(n=12, k=4, batch=8, device="cpu", dtype="float64")
    for key in (
        "time_ms",
        "device",
        "dtype",
        "batch",
        "N",
        "M",
        "eigh_count",
        "svd_count",
        "basis_kind",
        "materialized_elements",
        "throughput",
        "plan",
    ):
        assert key in result
    assert result["suite"] == "core"
    assert result["throughput"] > 0


@pytest.mark.unit
def test_benchmark_nonhermitian_metrics_contract():
    result = bench.run_nonhermitian(n=2, k=1, batch=1, device="cpu", dtype="float64")
    for key in ("C_proxy", "C_exact", "K_bio", "min_gap", "branch_tracking", "min_projector_overlap", "refresh_count"):
        assert key in result
    assert result["suite"] == "nonhermitian"
    assert result["model"] == "ep2"
    assert result["branch_tracking"] == "projector"
    assert result["C_proxy"] >= result["C_exact"] > 0


@pytest.mark.unit
def test_benchmark_nonhermitian_random_contract_honors_n_k_batch_dtype():
    result = bench.run_nonhermitian(n=6, k=3, batch=5, device="cpu", dtype="float32")
    assert result["suite"] == "nonhermitian"
    assert result["model"] == "random_stable_nonnormal"
    assert result["N"] == 6
    assert result["M"] == 3
    assert result["batch"] == 5
    assert result["dtype"] == "complex64"
    assert result["throughput"] > 0
    assert result["C_proxy"] > 0
    assert result["C_exact"] is not None


@pytest.mark.unit
def test_program_explain_uses_proxy_stability_not_exact_hessian():
    program = sft.families.random(10, 3, seed=3)
    wrapped = sft.operator(program.A0, program._basis_backend.stack).compile()
    explanation = wrapped.explain()
    assert "stability" in explanation
    assert "C_proxy" in explanation["stability"]
    assert "C_exact" not in explanation["stability"]


@pytest.mark.cuda
@pytest.mark.slow
def test_cuda_profiler_path_smoke():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        result = bench.run_core(n=16, k=4, batch=16, device="cuda", dtype="float32")
    assert result["device"].startswith("cuda")
    assert len(prof.key_averages()) > 0
