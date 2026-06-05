from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import sft_torch as sft_torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

old_sft = pytest.importorskip("sft")


def make_symmetric_family(n: int = 6, m: int = 4):
    rng = np.random.default_rng(123)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eig = np.linspace(0.5, 4.0, n)
    A0 = q @ np.diag(eig) @ q.T
    basis = []
    for _ in range(m):
        B = rng.normal(size=(n, n))
        basis.append((B + B.T) / (2.0 * np.sqrt(n)))
    return A0, basis


def compare_family(A0, basis, dk):
    old = old_sft.OperatorFamily(A0, basis)
    basis_t = torch.tensor(np.stack(basis), dtype=torch.float64)
    new = sft_torch.OperatorFamily(torch.tensor(A0, dtype=torch.float64), basis_t)
    dk_t = torch.tensor(dk, dtype=torch.float64)

    assert np.allclose(new.lam0.detach().numpy(), old.lam0, atol=1e-10, rtol=1e-10)
    assert np.allclose(new.W.detach().numpy(), old.W, atol=1e-9, rtol=1e-9)
    assert np.allclose(new.W_pinv.detach().numpy(), old.W_pinv, atol=1e-8, rtol=1e-8)
    assert np.allclose(new.predict(dk_t).detach().numpy(), old.predict(dk), atol=1e-10, rtol=1e-10)

    batch = torch.stack([dk_t, -0.5 * dk_t, torch.zeros_like(dk_t)])
    expected = np.stack([old.predict(dk), old.predict(-0.5 * dk), old.predict(np.zeros_like(dk))])
    assert np.allclose(new.predict_many(batch).detach().numpy(), expected, atol=1e-10, rtol=1e-10)
    return old, new


@pytest.mark.parity
def test_random_dense_operator_family_parity():
    A0, basis = make_symmetric_family()
    compare_family(A0, basis, np.array([0.01, -0.02, 0.005, 0.03]))


@pytest.mark.parity
def test_diagonal_operator_family_parity():
    n = 7
    A0 = np.diag(np.linspace(0.25, 3.25, n))
    basis = [np.diag(np.eye(n)[j]) for j in range(n)]
    _, new = compare_family(A0, basis, np.linspace(-0.02, 0.02, n))

    target = new.predict(torch.linspace(-0.01, 0.01, n, dtype=torch.float64))
    inv = new.inverse(target, steps=8, alpha=1.0, tol=1e-12, refresh=False)
    assert inv.converged
    assert inv.error < 1e-10


@pytest.mark.parity
def test_avoided_crossing_parity():
    old = old_sft.families.avoided_crossing_2x2(Delta=0.3)
    new = sft_torch.families.avoided_crossing_2x2(Delta=0.3)
    dk = torch.tensor([0.04, -0.01], dtype=torch.float64)
    assert np.allclose(new.lam0.detach().numpy(), old.lam0, atol=1e-12, rtol=1e-12)
    assert np.allclose(new.W.detach().numpy(), old.W, atol=1e-12, rtol=1e-12)
    assert np.allclose(new.predict(dk).detach().numpy(), old.predict(dk.numpy()), atol=1e-12, rtol=1e-12)


@pytest.mark.parity
def test_graph_laplacian_path_parity():
    n = 6
    adjacency = np.zeros((n, n), dtype=np.float64)
    edges = []
    for i in range(n - 1):
        adjacency[i, i + 1] = adjacency[i + 1, i] = 1.0
        edges.append((i, i + 1))

    old = old_sft.families.graph_laplacian(adjacency)
    new = sft_torch.families.graph_laplacian(torch.tensor(edges, dtype=torch.long).T, n=n)
    dk = torch.linspace(-0.03, 0.03, n - 1, dtype=torch.float64)
    assert np.allclose(new.lam0.detach().numpy(), old.lam0, atol=1e-10, rtol=1e-10)
    assert np.allclose(new.W.detach().numpy(), old.W, atol=1e-9, rtol=1e-9)
    assert np.allclose(new.predict(dk).detach().numpy(), old.predict(dk.numpy()), atol=1e-10, rtol=1e-10)
