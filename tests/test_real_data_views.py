from __future__ import annotations

import pytest
import torch

import sft_torch as sft


def assert_program_contract(program, *, topology: str, lift: str):
    summary = program.summary()
    assert summary["topology"] == topology
    assert summary["lift"] == lift
    assert program.N > 1
    assert program.M > 0
    assert torch.isfinite(program.lam0).all()
    assert torch.isfinite(program.W).all()
    assert program.W.shape == (program.N, program.M)

    dk = torch.zeros((3, program.M), dtype=program.dtype, device=program.device)
    pred = program.predict_many(dk)
    assert pred.shape == (3, program.N)
    assert torch.allclose(pred[0], program.lam0)


@pytest.mark.realdata
def test_sequence_fourier_and_stft_views(fixture_sequence):
    fourier = sft.sequence(fixture_sequence, source="chirp_fixture").fourier_bands(n_bands=12, fft_size=254).compile()
    assert_program_contract(fourier, topology="sequence", lift="fourier_bands")
    assert fourier.spec.metadata["n_bands"] == 12
    assert fourier.tail(strict=True).omega.numel() > 0

    stft = sft.sequence(fixture_sequence, source="chirp_fixture").stft(frame=64, hop=16, n_bands=10).compile()
    assert_program_contract(stft, topology="sequence", lift="stft")
    assert stft.spec.metadata["frame"] == 64
    assert stft.spec.metadata["hop"] == 16


@pytest.mark.realdata
def test_grid_laplacian_and_patch_covariance_views(fixture_grid):
    lap = sft.grid(fixture_grid, source="image_like_fixture").laplacian(weight=0.5).compile()
    assert_program_contract(lap, topology="grid", lift="laplacian")
    assert lap.spec.metadata["height"] == fixture_grid.shape[0]
    assert lap.spec.metadata["width"] == fixture_grid.shape[1]

    patch = sft.grid(fixture_grid).patch_covariance(patch=4, stride=2, regions=6).compile()
    assert_program_contract(patch, topology="grid", lift="patch_covariance")
    assert patch.N == 16
    assert patch.M == 6


@pytest.mark.realdata
def test_graph_laplacian_view_weighted_predict(fixture_graph_edges):
    weights = torch.linspace(0.5, 1.5, fixture_graph_edges.shape[1], dtype=torch.float64)
    program = sft.graph(fixture_graph_edges, n=20, weights=weights, source="grid_graph_fixture").laplacian().compile()
    assert_program_contract(program, topology="graph", lift="laplacian")
    assert program.family.basis_kind == "edge_laplacian"
    assert program.spec.metadata["edges"] == fixture_graph_edges.shape[1]

    same = program.predict_weights(weights)
    heavier = program.predict_weights(weights + 0.01)
    assert torch.allclose(same, program.lam0)
    assert torch.linalg.vector_norm(heavier - same) > 0


@pytest.mark.realdata
def test_tokens_transition_and_cooccur_views(fixture_text):
    transition = sft.tokens(text=fixture_text).transition().compile()
    assert_program_contract(transition, topology="tokens", lift="transition")
    assert "vocab" in transition.spec.metadata

    cooccur = sft.tokens(text=fixture_text).cooccur(window=3, vocab=16).compile()
    assert_program_contract(cooccur, topology="tokens", lift="cooccur")
    assert cooccur.N <= 16


@pytest.mark.realdata
def test_operator_explicit_view():
    diag = torch.linspace(0.5, 2.5, 8, dtype=torch.float64)
    A0 = torch.diag(diag)
    basis = {"kind": "diagonal", "diag": torch.eye(8, dtype=torch.float64)}
    program = sft.operator(A0, basis, source="explicit_fixture").compile()
    assert_program_contract(program, topology="operator", lift="explicit")

    dk = torch.linspace(-0.01, 0.01, 8, dtype=torch.float64)
    assert torch.allclose(program.predict(dk), diag + dk)
    assert program.codec().capacity() >= 0
