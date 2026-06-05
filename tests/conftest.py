from __future__ import annotations

import pytest
import torch


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: tests requiring CUDA")


@pytest.fixture(scope="session")
def fixture_text() -> str:
    return (
        "spectral flow transforms structured data into operator programs. "
        "omega reads tail growth while W moves spectra locally. "
        "graphs grids sequences and tokens share the same compiled core."
    )


@pytest.fixture(scope="session")
def fixture_sequence() -> torch.Tensor:
    t = torch.linspace(0, 4 * torch.pi, 256, dtype=torch.float64)
    return torch.sin(t) + 0.25 * torch.sin(3.0 * t + 0.2)


@pytest.fixture(scope="session")
def fixture_grid() -> torch.Tensor:
    x = torch.linspace(-1, 1, 12, dtype=torch.float64)
    y = torch.linspace(-1, 1, 10, dtype=torch.float64)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.exp(-(xx**2 + yy**2) * 3.0) + 0.1 * xx


@pytest.fixture(scope="session")
def fixture_graph_edges() -> torch.Tensor:
    edges = []
    width, height = 5, 4
    for row in range(height):
        for col in range(width):
            idx = row * width + col
            if col + 1 < width:
                edges.append((idx, idx + 1))
            if row + 1 < height:
                edges.append((idx, idx + width))
    return torch.tensor(edges, dtype=torch.long).T
