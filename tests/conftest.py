"""Shared settings for Linux host and CUDA tests."""

from __future__ import annotations

import importlib.util
import os

import pytest

# no release checks or first-run notes from tests; tests/test_update.py turns them on where it tests them
os.environ.setdefault("PROVIDERONE_NO_UPDATE_CHECK", "1")

# the CUDA memory policy's environment overrides: gpu-pytest exports a cap for the engine tests
MEMORY_POLICY_ENV = ("PROVIDERONE_CUDA_MEMORY_LIMIT_GB", "PROVIDERONE_MEMORY_RESERVE_GIB",
                     "PROVIDERONE_CUDA_MEMORY_RESERVE_GIB")


@pytest.fixture
def default_memory_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """No memory cap or reserve override from the environment: a test that asserts an exact CUDA grant starts from
    the default policy and sets only the overrides it exercises."""

    for name in MEMORY_POLICY_ENV:
        monkeypatch.delenv(name, raising=False)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "torch: needs PyTorch (the CUDA backend's code); skipped where it isn't installed")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if importlib.util.find_spec("torch") is None:
        no_torch = pytest.mark.skip(reason="needs PyTorch (the CUDA backend's code)")
        for item in items:
            if item.get_closest_marker("torch") is not None:
                item.add_marker(no_torch)
