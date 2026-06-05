import pytest
import torch

import sft_torch as sft


def test_tail_strict_requires_divisor():
    lam = torch.arange(1, 11, dtype=torch.float64) ** 2
    with pytest.raises(ValueError, match="must divide"):
        sft.tail.omega_vec(lam, ks=(3,), require_divisors=True)
    relaxed = sft.tail.omega_vec(lam, ks=(3,), require_divisors=False)
    assert relaxed.shape == (1,)


def test_tail_residual_detects_mixed_exponents():
    n = torch.arange(1, 2049, dtype=torch.float64)
    pure = n**1.4
    mixed = n**1.4 + 1000.0 * n**0.2
    pure_tail = sft.tail.tail_result(pure, ks=(2, 4, 8, 16))
    mixed_tail = sft.tail.tail_result(mixed, ks=(2, 4, 8, 16))
    assert pure_tail.karamata_residual is not None
    assert mixed_tail.karamata_residual is not None
    assert mixed_tail.karamata_residual > pure_tail.karamata_residual


def test_weighted_graph_predict_weights_uses_base_weights():
    edges = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.long).T
    base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    prog = sft.graph(edges, n=4, weights=base).laplacian().compile("cpu")
    torch.testing.assert_close(prog.predict_weights(base), prog.lam0)
    moved = prog.predict_weights(base + 0.01)
    assert moved.shape == prog.lam0.shape
    assert not torch.allclose(moved, prog.lam0)


def test_graph_directed_and_normalized_flags_compile():
    edges = torch.tensor([[0, 0, 1], [1, 2, 2]], dtype=torch.long)
    directed = sft.graph(edges, n=3, directed=True).laplacian().compile()
    assert directed.spec.lift == "directed_laplacian"
    assert not directed.family.hermitian
    normalized = sft.graph(edges, n=3).laplacian(normalized=True).compile()
    assert normalized.spec.lift == "normalized_laplacian"
    assert normalized.family.hermitian


def test_stft_lift_uses_frame_metadata_and_shapes():
    x = torch.sin(torch.linspace(0, 12, 256, dtype=torch.float64))
    prog = sft.sequence(x).stft(frame=64, hop=32, n_bands=12).compile("cpu")
    assert prog.spec.lift == "stft"
    assert prog.spec.metadata["frame"] == 64
    assert prog.spec.metadata["hop"] == 32
    assert prog.W.shape == (33, 12)
