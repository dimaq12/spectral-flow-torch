from __future__ import annotations

import pytest
import torch

import sft_torch as sft
from experiments.torch_biorthogonal_bridge import finite_difference_W, pt_2x2


@pytest.mark.integration
def test_nonhermitian_operator_family_computes_biorthogonal_w():
    A0, basis = pt_2x2(gamma=0.2)
    family = sft.OperatorFamily(A0, basis, hermitian=False)
    fd = finite_difference_W(A0, basis, eps=1e-7)

    assert not family.hermitian
    assert family.left_vecs is not None
    assert family.W.dtype.is_complex
    assert torch.max(torch.abs(family.W - fd)) < 1e-5


@pytest.mark.integration
def test_nonhermitian_left_right_are_biorthonormal():
    A0, basis = pt_2x2(gamma=0.35)
    family = sft.OperatorFamily(A0, basis, hermitian=False)
    gram = family.left_vecs.conj().T @ family.right_vecs
    assert torch.allclose(gram, torch.eye(family.N, dtype=gram.dtype), atol=1e-10, rtol=1e-10)


@pytest.mark.integration
def test_operator_spec_can_compile_nonhermitian_family():
    A0, basis = pt_2x2(gamma=0.2)
    program = sft.operator(A0, basis, hermitian=False).compile()
    assert not program.family.hermitian
    assert program.W.dtype.is_complex
    assert program.left_vecs is not None
