"""Actual Volta component gates; these do not qualify Flash Next model serving."""

import numpy as np
import pytest
import torch

from providerone.cuda.sm70 import SM70Provider

pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (7, 0), reason="SM70-only provider")


@pytest.fixture(scope="module")
def provider():
    result = SM70Provider()
    result.prepare()
    return result


@pytest.mark.parametrize("rows,width", [(1, 80), (3, 640), (2, 2560), (4, 10240), (0, 128), (2, 131)])
def test_native_rms_norm_against_float64(provider, rows, width):
    rng = np.random.default_rng(321)
    data = rng.normal(size=(rows, width)).astype(np.float16)
    gamma = rng.normal(size=width).astype(np.float32)
    x = torch.tensor(data, device="cuda")
    result = provider.rms_norm(x, torch.tensor(gamma, device="cuda"), 1e-6)
    expected = data.astype(np.float64) / np.sqrt(np.mean(data.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-6)
    expected = (expected * gamma).astype(np.float16)
    np.testing.assert_allclose(result.cpu().numpy(), expected, rtol=0.002, atol=0.002)


@pytest.mark.parametrize("rows,heads,width,rotary", [(1, 4, 256, 64), (3, 2, 128, 64), (0, 4, 256, 64)])
def test_native_rope_half_pairing_and_unchanged_tail(provider, rows, heads, width, rotary):
    rng = np.random.default_rng(117)
    data = rng.normal(size=(rows, heads, width)).astype(np.float16)
    freq = (1e7 ** (-np.arange(rotary // 2, dtype=np.float64) * 2 / rotary)).astype(np.float32)
    positions = np.arange(rows, dtype=np.int64) + 173
    result = provider.rope(torch.tensor(data, device="cuda"), torch.tensor(freq, device="cuda"),
                           torch.tensor(positions, device="cuda")).cpu().numpy()
    expected = data.copy()
    for row in range(rows):
        angle = positions[row] * freq.astype(np.float64)
        a, b = data[row, :, :rotary // 2].astype(np.float64), data[row, :, rotary // 2:rotary].astype(np.float64)
        expected[row, :, :rotary // 2] = a * np.cos(angle) - b * np.sin(angle)
        expected[row, :, rotary // 2:rotary] = b * np.cos(angle) + a * np.sin(angle)
    np.testing.assert_allclose(result[..., :rotary], expected[..., :rotary], rtol=0.003, atol=0.003)
    np.testing.assert_array_equal(result[..., rotary:], data[..., rotary:])


def test_native_current_stream_and_graph_replay(provider):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.ones((2, 640), device="cuda", dtype=torch.float16)
        weight = torch.ones(640, device="cuda")
        provider.rms_norm(x, weight)  # Warm before capture.
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = provider.rms_norm(x, weight)
    with torch.cuda.stream(stream):
        x.zero_()
        graph.replay()
    stream.synchronize()
    torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)


def test_native_rejects_invalid_inputs_before_launch(provider):
    x = torch.ones((2, 80), device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="FP32"):
        provider.rms_norm(x, torch.ones(80, device="cuda", dtype=torch.float16))
    with pytest.raises(RuntimeError, match="contiguous"):
        provider.rms_norm(x[:, ::2], torch.ones(40, device="cuda"))
    with pytest.raises(ValueError, match="epsilon"):
        provider.rms_norm(x, torch.ones(80, device="cuda"), float("nan"))
