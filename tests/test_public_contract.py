from __future__ import annotations

import pytest

import sft_torch


@pytest.mark.unit
def test_public_all_symbols_resolve():
    assert isinstance(sft_torch.__all__, list)
    assert sft_torch.__all__
    for name in sft_torch.__all__:
        assert hasattr(sft_torch, name), f"missing public export: {name}"


@pytest.mark.unit
def test_version_matches_package_metadata():
    assert sft_torch.__version__ == "0.2.0"
