from __future__ import annotations

import pytest
import torch

import sft_torch as sft


@pytest.mark.integration
def test_normalized_graph_laplacian_lift_is_symmetric_and_weight_predictable():
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    weights = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    program = sft.graph(edges, n=4, weights=weights).laplacian(normalized=True).compile()
    assert program.spec.lift == "normalized_laplacian"
    assert torch.allclose(program.family.A0, program.family.A0.T, atol=1e-12, rtol=1e-12)
    assert torch.allclose(program.predict_weights(weights), program.lam0)
    moved = program.predict_weights(weights + 1e-3)
    assert moved.shape == program.lam0.shape


@pytest.mark.integration
def test_directed_graph_laplacian_is_explicit_nonhermitian_lift():
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    program = sft.graph(edges, n=3, directed=True).laplacian().compile()
    assert program.spec.lift == "directed_laplacian"
    assert not program.family.hermitian
    assert program.W.dtype.is_complex
    assert program.left_vecs is not None


@pytest.mark.integration
def test_grid_batch_modes_are_explicit():
    batch = torch.stack(
        [
            torch.arange(9, dtype=torch.float64).reshape(3, 3),
            torch.arange(9, dtype=torch.float64).reshape(3, 3) + 1.0,
        ]
    )
    first = sft.grid(batch).laplacian(batch_mode="first").compile()
    mean = sft.grid(batch).laplacian(batch_mode="mean").compile()
    block = sft.grid(batch).laplacian(batch_mode="block").compile()
    assert first.spec.metadata["batch_mode"] == "first"
    assert mean.spec.metadata["batch_mode"] == "mean"
    assert block.spec.metadata["batch_mode"] == "block"
    assert first.N == 9
    assert mean.N == 9
    assert block.N == 18
