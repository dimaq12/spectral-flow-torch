from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import sft_torch as sft_torch
from experiments.torch_biorthogonal_bridge import pt_2x2


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

old_sft = pytest.importorskip("sft")


@pytest.mark.parity
def test_nonhermitian_pt_w_parity_against_numpy_sft():
    A0_t, basis_t = pt_2x2(gamma=0.2)
    A0 = A0_t.numpy()
    basis = [B.numpy() for B in basis_t]
    old = old_sft.OperatorFamily(A0, basis, hermitian=False)
    new = sft_torch.OperatorFamily(A0_t, basis_t, hermitian=False)

    # Branch order can differ, so match rows by eigenvalue.
    order = []
    remaining = list(range(new.N))
    for lam in old.lam0:
        distances = np.abs(new.lam0.detach().cpu().numpy()[remaining] - lam)
        local = int(np.argmin(distances))
        order.append(remaining.pop(local))
    assert np.max(np.abs(new.W.detach().cpu().numpy()[order] - old.W)) < 1e-10
