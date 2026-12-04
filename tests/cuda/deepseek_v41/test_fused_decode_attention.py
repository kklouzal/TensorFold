"""Split-key decode attention (attention_ops._attend_split, mu_packed.attend's <= 64-token calls) vs the cuBLAS
bmm + _sink_softmax + bmm path (_attend_fused) and an FP64 oracle over the same gathered FP16 keys.

Error contract: both paths take exact FP16 operands, accumulate Q.K and P.K in FP32 and round the output once to
FP16. _attend_fused rounds the normalized probabilities to FP16; the split path rounds unnormalized ones
exp(s - split max) in (0, 1] (the same relative rounding) and sums in another order. So its error vs FP64 may not
exceed the reference's: max <= 1.25x and mean <= 1.10x (slack for order-dependent rounding of equal expected
size), floored at one FP16 half-ulp of the output scale (max) and an eighth of it (mean) for near-exact cases.
Cases cover both launch forms (<= 4 tokens: 32-key transposed splits; more: 64-key splits).

GPU: pytest -q tests/cuda/deepseek_v41/test_fused_decode_attention.py
CPU: TRITON_INTERPRET=1 (the split kernels vs FP64 only; the bmm.dtype_out reference has no CPU kernel).
"""

import os

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import attention_ops as ops

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
DEVICE = "cuda" if torch.cuda.is_available() and not INTERPRET else "cpu"
pytestmark = pytest.mark.skipif(DEVICE == "cpu" and not INTERPRET, reason="CUDA or TRITON_INTERPRET=1 required")
SCALE = 512 ** -0.5


def operands(tokens, width, heads=8, *, qscale=1.0, seed=0, dead=0.2, window_only_rows=(), empty_rows=()):
    """Gathered operands as mu_packed.gather_attention leaves them: unused keys are zero rows."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    q = (torch.randn(tokens, heads, 512, generator=g, device=DEVICE) * qscale).half()
    # latents of mixed magnitude (QDQ'd RoPE latents are O(0.1..1), a few outlier channels)
    keys = torch.randn(tokens, width, 512, generator=g, device=DEVICE) * 0.3
    keys[..., :16] *= 6
    keys = keys.half()
    unused = torch.rand(tokens, width, generator=g, device=DEVICE) < dead
    for t in window_only_rows:
        unused[t, 128:] = True                   # no compressed key selected (early context)
    for t in empty_rows:
        unused[t] = True                         # invalid (padding) row: the sink alone
    keys.masked_fill_(unused[..., None], 0)
    sink = torch.randn(heads, generator=g, device=DEVICE) * 2
    return q, keys.contiguous(), unused.contiguous(), sink


def oracle(q, keys, unused, sink):
    s = torch.einsum("thd,tkd->thk", q.double(), keys.double()) * SCALE
    s = s.masked_fill(unused[:, None, :], float("-inf"))
    z = sink.double()[None, :, None]
    m = torch.maximum(s.amax(-1, keepdim=True), z)
    e = (s - m).exp()
    p = e / (e.sum(-1, keepdim=True) + (z - m).exp())
    return torch.einsum("thk,tkd->thd", p, keys.double())


def split(q, keys, unused, sink):
    out = torch.empty_like(q)
    ops._attend_split(q, keys, unused, SCALE, sink, out)
    return out


def fused(q, keys, unused, sink):
    out = torch.empty_like(q)
    scores = torch.empty(q.shape[0], q.shape[1], keys.shape[1], dtype=torch.float32, device=q.device)
    ops._attend_fused(q, keys, unused, SCALE, sink, out, scores)
    return out


def errors(x, exact):
    d = (x.double() - exact).abs()
    return float(d.max()), float(d.mean())


CASES = [
    # tokens, width, qscale, window-only rows, empty rows
    (1, 640, 1.0, (), ()),
    (1, 128, 1.0, (), ()),                        # window-only layer (T = 1 takes this path in serving)
    (4, 640, 4.0, (1,), ()),
    (6, 640, 1.0, (0, 5), (3,)),
    (16, 640, 8.0, (2,), (7,)),                   # large score ranges: |s| up to ~100, near one-hot softmax
    (64, 640, 2.0, (0, 31, 63), (1, 62)),
    (64, 133, 1.0, (), ()),                       # width not a multiple of the key block
]


@pytest.mark.parametrize("tokens,width,qscale,window_only,empty", CASES)
@pytest.mark.parametrize("heads", [8, 16])
def test_split_attention_accuracy_vs_bmm_path(tokens, width, qscale, window_only, empty, heads):
    if INTERPRET and (tokens > 6 or heads != 8):
        pytest.skip("interpreter: reduced shapes")
    q, keys, unused, sink = operands(tokens, width, heads, qscale=qscale, seed=tokens * 7 + width,
                                     window_only_rows=window_only, empty_rows=empty)
    exact = oracle(q, keys, unused, sink)
    new = split(q, keys, unused, sink)
    assert new.shape == q.shape and new.dtype == torch.float16 and torch.isfinite(new).all()
    for t in empty:
        assert not torch.count_nonzero(new[t])    # no live key: zero output, as in _attend_fused
    half_ulp = float(exact.abs().max()) * 2.0 ** -11
    new_max, new_mean = errors(new, exact)
    if INTERPRET:
        # FP16 probabilities perturb each term by <= 2**-11 relative: <= 2**-11 max|k| in all
        bound = 2 * half_ulp + 2.0 ** -11 * float(keys.abs().max())
        assert new_max <= bound, (new_max, bound)
        return
    old = fused(q, keys, unused, sink)
    old_max, old_mean = errors(old, exact)
    print(f"T={tokens} W={width} H={heads} q*{qscale}: max {new_max:.3e} vs {old_max:.3e}, "
          f"mean {new_mean:.3e} vs {old_mean:.3e}")
    assert new_max <= max(1.25 * old_max, half_ulp), (new_max, old_max)
    assert new_mean <= max(1.10 * old_mean, half_ulp / 8), (new_mean, old_mean)


@pytest.mark.skipif(DEVICE != "cuda", reason="CUDA graphs")
@pytest.mark.parametrize("tokens", [1, 16])
def test_split_attention_graph_replay(tokens):
    q, keys, unused, sink = operands(tokens, 640, seed=5, window_only_rows=(0,))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        split(q, keys, unused, sink)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = split(q, keys, unused, sink)
    for seed in (6, 7):
        q2, keys2, unused2, sink2 = operands(tokens, 640, seed=seed, qscale=3.0)
        for dst, src in ((q, q2), (keys, keys2), (unused, unused2), (sink, sink2)):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured.view(torch.int16), split(q, keys, unused, sink).view(torch.int16))


def test_split_attention_rejects_bad_operands():
    q, keys, unused, sink = operands(2, 640, seed=1)
    with pytest.raises(ValueError, match="split attention"):
        split(q, keys[:, :, :256].contiguous(), unused, sink)
    with pytest.raises(ValueError, match="split attention"):
        split(q.float(), keys, unused, sink)
