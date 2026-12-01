"""Per-test Metal device scope for the GLM kernel comparisons."""

import pytest


@pytest.fixture(name="gpu")
def mlx_metal_device():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    previous = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(previous)
