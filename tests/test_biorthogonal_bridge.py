from __future__ import annotations

import pytest

from experiments.torch_biorthogonal_bridge import run_bridge_smoke


@pytest.mark.integration
def test_standalone_torch_biorthogonal_bridge_smoke():
    result = run_bridge_smoke()
    assert result["W_fd_error"] < 1e-5
    assert result["hessian_ep_blowup"] > 10.0
