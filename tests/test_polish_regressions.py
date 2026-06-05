from __future__ import annotations

import inspect

import pytest
import torch

import sft_torch as sft
import sft_torch.hessian as hessian


@pytest.mark.unit
def test_nonhermitian_defective_ep_is_rejected_explicitly():
    basis = torch.zeros((1, 2, 2), dtype=torch.complex128)
    with pytest.raises(RuntimeError, match="defective|repeated|degenerate"):
        sft.operator(sft.topology.ep2_matrix(0.0), basis, hermitian=False).compile()


@pytest.mark.unit
def test_nonhermitian_real_inputs_promote_to_complex_dtype():
    A0 = torch.tensor([[0.0, 1.0], [0.25, 0.0]], dtype=torch.float64)
    basis = torch.zeros((1, 2, 2), dtype=torch.float64)
    program = sft.operator(A0, basis, hermitian=False).compile()
    assert program.dtype == torch.complex128
    assert program.W.dtype == torch.complex128


@pytest.mark.unit
def test_nonhermitian_biorthogonal_overlap_reports_normalized_gram():
    program = sft.operator(sft.topology.ep2_matrix(0.5), torch.zeros((1, 2, 2), dtype=torch.complex128), hermitian=False).compile()
    gram = program.left_vecs.conj().T @ program.right_vecs
    assert torch.allclose(program.family.biorthogonal.overlap, gram, atol=1e-12, rtol=1e-12)
    assert torch.allclose(gram, torch.eye(program.N, dtype=gram.dtype), atol=1e-10, rtol=1e-10)


@pytest.mark.unit
def test_bad_shapes_and_nonfinite_inputs_raise_clean_errors():
    with pytest.raises(ValueError, match="square"):
        sft.OperatorFamily(torch.zeros(2, 3), torch.zeros(1, 2, 2))
    with pytest.raises(ValueError, match="NaN|Inf"):
        sft.OperatorFamily(torch.tensor([[float("nan")]]), torch.zeros(1, 1, 1))

    program = sft.families.diagonal(3)
    with pytest.raises(ValueError, match="dk must have shape"):
        program.predict(torch.zeros(2))


@pytest.mark.unit
def test_ep_inverse_requires_nonzero_calibration_scale():
    vals = torch.linalg.eigvals(sft.topology.ep2_matrix(1e-4))
    program = sft.operator(sft.topology.ep2_matrix(0.5), torch.zeros((1, 2, 2), dtype=torch.complex128), hermitian=False).compile()
    with pytest.raises(ValueError, match="scale must be non-zero"):
        program.ep_inverse(vals, scale=0.0)


@pytest.mark.unit
def test_cheap_proxy_uses_backend_norms_not_dense_stack_for_diagonal_and_edge():
    source = inspect.getsource(hessian.cheap_c_h_proxy)
    assert "basis_norm_squared" in source
    assert "dense_basis_stack" not in source

    diag = sft.families.diagonal(8)
    graph = sft.graph(torch.tensor([[0, 1, 2], [1, 2, 3]]), n=4).laplacian().compile()
    assert diag._basis_backend.basis_norm_squared() == pytest.approx(float(torch.sum(diag._basis_backend.diag.abs() ** 2)))
    assert graph.family._basis_backend.basis_norm_squared() == pytest.approx(12.0)
