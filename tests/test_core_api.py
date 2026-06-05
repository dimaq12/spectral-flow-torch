import torch

import sft_torch as sft


def test_operator_family_predict_many_and_decompose():
    fam = sft.families.random(12, 4, seed=1)
    prog = sft.operator(fam.A0, fam._basis_backend.stack).compile("cpu")
    DK = torch.zeros(3, prog.M, dtype=prog.dtype)
    pred = prog.predict_many(DK)
    assert pred.shape == (3, prog.N)
    decomp = prog.decompose()
    assert decomp.rank <= min(prog.N, prog.M)
    assert decomp.W_pinv.shape == (prog.M, prog.N)


def test_grid_laplacian_dataview_compiles():
    x = torch.arange(16, dtype=torch.float64).reshape(4, 4)
    prog = sft.grid(x).laplacian(weight=0.3).compile("cpu")
    assert prog.N == 16
    assert prog.W.shape == (16, 16)
    assert prog.kappa().value.ndim == 0


def test_graph_laplacian_uses_edge_kernel():
    edges = torch.tensor([[0, 1], [1, 2], [2, 3]], dtype=torch.long).T
    prog = sft.graph(edges, n=4).laplacian().compile("cpu")
    assert prog.family.basis_kind == "edge_laplacian"
    assert prog.W.shape == (4, 3)
    lam = prog.predict_weights(torch.ones(3, dtype=prog.dtype))
    torch.testing.assert_close(lam, prog.lam0)


def test_sequence_fourier_and_codec_roundtrip_shapes():
    x = torch.sin(torch.linspace(0, 1, 64, dtype=torch.float64))
    prog = sft.sequence(x).fourier_bands(n_bands=8).compile("cpu")
    codec = prog.codec()
    dk = torch.ones(prog.M, dtype=prog.dtype) * 0.01
    y = codec.encode(dk)
    rec = codec.decode(y)
    assert y.shape == (prog.N,)
    assert rec.shape == (prog.M,)


def test_tail_diagnostics_on_power_law():
    n = torch.arange(1, 129, dtype=torch.float64)
    lam = n**2
    tail = sft.tail.tail_result(lam, ks=(2, 4, 8))
    assert tail.omega.shape == (3,)
    assert tail.alpha is not None
    assert abs(tail.alpha - 2.0) < 0.1


def test_tail_composition_alpha_laws():
    assert sft.tail.compose_pointwise_sum_alpha(0.8, 1.7) == 1.7
    assert sft.tail.compose_union_alpha(0.8, 1.7) == 0.8
    assert sft.tail.compose_power_alpha(1.2, 2.0) == 2.4
    assert sft.tail.compose_index_warp_alpha(1.2, 3.0) == 3.5999999999999996
    assert abs(sft.tail.compose_tensor_sum_alpha(1.0, 2.0) - (2.0 / 3.0)) < 1e-12


def test_tail_alpha_score_matches_power_transform():
    n = torch.arange(1, 257, dtype=torch.float64)
    lam = n**0.9
    transformed = lam**1.7
    alpha = sft.tail.alpha_score(transformed, ks=(2, 4, 8, 16))
    assert alpha is not None
    assert abs(alpha - 1.53) < 0.05
