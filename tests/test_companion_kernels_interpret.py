"""The companion models' kernels (``companions/fused.py``) against the same function's torch arithmetic, on Triton's interpreter.

Run: TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= pytest tests/test_companion_kernels_interpret.py
"""

import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET", "0") != "1",
                                reason="Triton interpreter (TRITON_INTERPRET=1) required")
torch = pytest.importorskip("torch")
pytest.importorskip("triton")

sys.path.insert(0, str(Path(__file__).parent / "cuda" / "deepseek_v41"))
from v41_interpreter import install  # noqa: E402  (interpreter harness fixes before any kernel runs)

install()

from providerone.companions import fused  # noqa: E402

HALF, WHOLE = torch.float16, torch.float32


def both(monkeypatch, call):
    """(the kernel's result, torch's)."""
    kernel = call()
    with monkeypatch.context() as patch:
        patch.setattr(fused, "compiled", lambda x: False)
        return kernel, call()


def close(got, want, dtype):
    assert got.dtype == want.dtype == dtype and got.shape == want.shape
    # One unit in the last place of a rounded FP16 result; FP32 sums in another order.
    torch.testing.assert_close(got.float(), want.float(), rtol=2 ** -10 if dtype == HALF else 3e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", (HALF, WHOLE))
@pytest.mark.parametrize("width", (6, 64, 100))
def test_norm(monkeypatch, width, dtype):
    torch.manual_seed(width)
    x, add, weight = torch.randn(2, 5, width) * 30, torch.randn(2, 5, width), torch.randn(width)
    x[1, 4] = 0
    close(*both(monkeypatch, lambda: fused.norm(x, eps=1e-6, dtype=dtype)), dtype)
    close(*both(monkeypatch, lambda: fused.norm(x, weight, eps=1e-6, scale=0.05, dtype=dtype)), dtype)
    close(*both(monkeypatch, lambda: fused.norm(x, weight, eps=1e-6, add=add, after=0.7, dtype=dtype)), dtype)
    close(*both(monkeypatch, lambda: fused.norm(x.transpose(0, 1), weight, eps=1e-6, add=add.transpose(0, 1), dtype=dtype)), dtype)


@pytest.mark.parametrize("dim,axes", ((8, 1), (8, 2), (12, 1), (12, 2), (64, 1), (128, 2)))
def test_heads(monkeypatch, dim, axes):
    torch.manual_seed(dim + axes)
    x, weight = torch.randn(2, 5, 3 * dim) * 4, torch.randn(dim)
    turn = torch.randn(2, 5, dim // 2), torch.randn(2, 5, dim // 2)
    for options in (dict(), dict(eps=1e-6), dict(eps=1e-6, weight=weight), dict(turn=turn, axes=axes),
                    dict(eps=1e-6, weight=weight, turn=turn, axes=axes)):
        for dtype in (HALF, WHOLE):
            got, want = both(monkeypatch, lambda: fused.heads(x, dim, dtype, **options))
            assert got.shape == (2, 3, 5, dim)
            torch.testing.assert_close(got.float(), want.float(), rtol=2 ** -10, atol=2 ** -9 if dtype == HALF else 1e-5)


@pytest.mark.parametrize("kind", (fused.GELU, fused.SILU))
@pytest.mark.parametrize("rows", (1, 11))
def test_gated(monkeypatch, rows, kind):
    torch.manual_seed(rows)
    gate, up = torch.randn(rows, 200) * 6, torch.randn(rows, 200)
    gate[0, :6] = torch.tensor([0.0, -60.0, 60.0, -12.0, 300.0, -300.0])
    for dtype in (HALF, WHOLE):
        got, want = both(monkeypatch, lambda: fused.gated(gate, up, dtype, kind))
        assert bool(got.isfinite().all())
        torch.testing.assert_close(got, want, rtol=2 ** -10, atol=1e-6)


@pytest.mark.parametrize("options", (
    dict(), dict(window=2), dict(window=2, first=4, low=2), dict(window=0), dict(scale=0.125), dict(keys="causal"),
    dict(keys="causal", first=3), dict(keys="ends"), dict(keys="ends", window=2, first=4, low=2), dict(keys="shared", first=3)))
@pytest.mark.parametrize("width", (7, 40, 1100))
def test_attention_weights(monkeypatch, width, options):
    torch.manual_seed(width)
    scores = torch.randn(6, 5, width) * 20
    scores[0, 0] += 3000
    if "keys" in options:                           # three sequences of nine rows, two heads each
        _, first, end, head, stop = table = torch.zeros((5, 3, 9), dtype=torch.int32)
        row = torch.arange(9, dtype=torch.int32)
        if options["keys"] == "causal":
            end[:] = row + 1
        elif options["keys"] == "ends":
            end[:] = torch.tensor([width, 3, 0])[:, None]
        else:                                       # two inputs from rows 3 and 6 on, after shared rows 0 and 1, then 1 and 2
            first[:], end[:] = row // 3 * 3, row + 1
            head[1:, 3:], stop[1:, 3:] = 1, torch.tensor([2, 3])[:, None]
            stop[0, 3:] = 2
        options = {**{k: v for k, v in options.items() if k != "keys"}, "table": table, "shared": 2}
    got, want = both(monkeypatch, lambda: fused.attention_weights(scores, WHOLE, **options))
    torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-5)
    total = got.sum(-1)
    assert bool(((total - fused.WEIGHT_SCALE).abs() < 0.05).logical_or(total == 0).all())
    half = fused.attention_weights(scores, HALF, **options)
    torch.testing.assert_close(half.float(), want, rtol=2 ** -10, atol=1e-4)


def test_merge(monkeypatch):
    torch.manual_seed(1)
    part = torch.randn(2 * 3, 4, 12) * fused.WEIGHT_SCALE

    def call():
        out = torch.full((2, 9, 5, 12), 7.0, dtype=HALF)
        fused.merge(part, out, first=2, head=1, own=3)
        return out

    got, want = both(monkeypatch, call)
    assert torch.equal(got, want) and bool((got[:, :2] == 7).all()) and bool((got[:, :, 4:] == 7).all())
