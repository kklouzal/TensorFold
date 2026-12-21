"""kernels.mhc_fused.hc_transition is bitwise the pre-2026-12-04 kernels (v41_hc_transition_oracle, kept verbatim) on
CUDA: the V3 band (1..HC_ROWS tokens, every split the dispatch table uses and every one the kernel supports; above 16
tokens the oracle takes its windowed kernels, the same bits) and the windowed per-token path, with and without the next
mixes, over random and adverse inputs (signed zeros, subnormals, a wide dynamic range, saturated sigmoid/exp, overflow
to inf and NaN in one token). Compared as integer words: inputs (FP16), the in-place residual and pre/post/comb
(FP32)."""

import pytest
import torch
import v41_hc_transition_oracle as oracle

from tensorfold.families.deepseek_v4.cuda.kernels import mhc_fused
from tensorfold.families.deepseek_v4.cuda.kernels.band import HC_ROWS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

H = mhc_fused.H


def bits(x):
    return x.contiguous().view(-1).view(torch.int16 if x.element_size() == 2 else torch.int32)


def inputs(tokens, kind, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g, device="cuda")

    def rand(*shape):
        return torch.rand(*shape, generator=g, device="cuda")

    v = {
        "residual": randn(tokens, 4, H),
        "y": randn(tokens, H).half(),
        "post": rand(tokens, 4) * 2,
        "comb": rand(tokens, 4, 4),
        "collapse_pre": rand(tokens, 4),
        "norm_weight": rand(H) + 0.5,
        "fn": randn(24, 4 * H) * 0.01,
        "scale": rand(3),
        "base": randn(24) * 0.1,
    }
    if kind == "adverse":
        r = v["residual"]
        r *= torch.pow(10.0, (rand(tokens, 4, H) * 60 - 30).floor())  # 1e-30 .. 1e29: overflowing squares
        r[..., ::7] = -0.0
        r[..., 3::11] = 1e-41                                           # subnormal
        v["y"][:, ::5] = -0.0
        v["comb"][:, ::3] = 0.0
        v["comb"][:, 1, 1] = -0.0
        v["post"][:, 0] = 0.0
        v["fn"][::5] *= 1e4                                             # large mHC logits: exp underflow
        v["scale"] *= 100.0
        v["base"][:8] *= 1000.0                                         # saturated sigmoids
        if tokens > 1:                                                  # finite token next to non-finite ones
            r[0] = 0.0
            v["y"][0] = 0.0
            r[-1, 2, 5] = float("inf")
            v["y"][tokens // 2, 9] = float("nan")
    return v


def run(module, v, mix):
    a = {k: (x.clone() if k == "residual" else x) for k, x in v.items()}
    if not mix:
        for k in ("fn", "scale", "base"):
            a.pop(k)
    out, mixes = module.hc_transition(**a)
    return [out, a["residual"]] + (list(mixes) if mix else [])


def assert_same(new, old):
    assert len(new) == len(old)
    for k, (a, b) in enumerate(zip(new, old)):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(bits(a), bits(b)), f"output {k} differs"


@pytest.mark.parametrize("kind", ["random", "adverse"])
@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("tokens", list(range(1, HC_ROWS + 1)) + [HC_ROWS + 1, 40])
def test_hc_transition_is_the_oracle(tokens, mix, kind):
    v = inputs(tokens, kind, seed=tokens * 4 + 2 * mix + (kind == "adverse"))
    assert_same(run(mhc_fused, v, mix), run(oracle, v, mix))


@pytest.mark.parametrize("tokens", [1, 6, 8, 13, 16, 27])
def test_every_supported_fn_split_is_the_oracle(tokens, monkeypatch):
    for kind in ("random", "adverse"):
        v = inputs(tokens, kind, seed=100 + tokens)
        expected = run(oracle, v, True)
        for groups in mhc_fused._V3_GROUPS:
            for per_program in sorted({1, 2, 3, 4, 7, 8, tokens}):
                for hoist in (True, False) if per_program == 1 else (True,):
                    if per_program <= tokens:
                        split = {**mhc_fused._V3_SPLIT, tokens: (groups, per_program, hoist)}
                        monkeypatch.setattr(mhc_fused, "_V3_SPLIT", split)
                        assert_same(run(mhc_fused, v, True), expected)


def test_windowed_path_over_several_windows_is_the_oracle(monkeypatch):
    v = inputs(40, "adverse", seed=7)  # three windows, one partial
    monkeypatch.setattr(oracle, "_WINDOW", 16)
    expected = run(oracle, v, True)
    monkeypatch.setattr(mhc_fused, "_WINDOW", 16)
    assert_same(run(mhc_fused, v, True), expected)


@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("tokens", [1, 6, 16, 32, HC_ROWS + 1, 40])
def test_fp32_y_is_rounded_as_loaded(tokens, mix):
    """Collectives.sum_half hands the NCCL path's FP32 total to hc_transition: the kernels round it to FP16 (round
    to nearest even) as they load it, so the outputs are the oracle's on y.half() bit for bit, V3 and windowed."""
    v = inputs(tokens, "adverse", seed=300 + tokens + mix)
    g = torch.Generator(device="cuda").manual_seed(tokens)
    y = torch.randn(tokens, H, generator=g, device="cuda") * torch.logspace(-9, 4, H, device="cuda")
    y[0, :6] = torch.tensor([65520.0, -65519.0, -0.0, float("inf"), float("nan"), 1.0 + 2.0 ** -11])
    lazy = run(mhc_fused, dict(v, y=y), mix)
    assert_same(lazy, run(mhc_fused, dict(v, y=y.half()), mix))
    assert_same(lazy, run(oracle, dict(v, y=y.half()), mix))



@pytest.mark.parametrize("kind", ["random", "adverse"])
@pytest.mark.parametrize("tokens", [1, 6, 16, 32, HC_ROWS + 1])
def test_mix_stream_gives_the_same_bits_eager_and_in_a_graph(tokens, kind):
    """hc_transition(mix_stream=...) computes the mixes on that stream (V3 band) and is valid after the caller joins
    it: the oracle's bits, eagerly and from a captured graph replayed with new inputs, where a second transition
    consumes the first's mixes (its entry join) as Target.layers chains them."""
    side = torch.cuda.Stream()
    v = inputs(tokens, kind, seed=97 + tokens + (kind == "adverse"))

    def chained(a, stream):
        out, mixes = mhc_fused.hc_transition(**a, mix_stream=stream)
        pre, post, comb = mixes
        nxt, _ = mhc_fused.hc_transition(a["residual"], out.float(), post, comb, pre, a["norm_weight"],
                                         mix_stream=stream)
        if stream is not None:
            mhc_fused.join_mixes(stream)
        return [out, a["residual"], pre, post, comb, nxt]

    def fresh():
        return {k: (x.clone() if k == "residual" else x) for k, x in v.items()}

    want = chained(fresh(), None)
    got = chained(fresh(), side)
    torch.cuda.synchronize()
    assert_same(got, want)
    a = fresh()
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture):
        chained(fresh(), side)      # warm up outside the capture: side's last work is uncaptured (join_mixes' case)
    torch.cuda.current_stream().wait_stream(capture)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture):
        run_stream = chained(a, side)
    for seed in (1, 2):
        new = inputs(tokens, kind, seed=seed * 1000 + tokens)
        for k in v:
            if k not in ("norm_weight", "fn", "scale", "base"):
                a[k].copy_(new[k])
        reference = chained({**{k: new[k].clone() if k == "residual" else new[k] for k in new},
                             **{k: v[k] for k in ("norm_weight", "fn", "scale", "base")}}, None)
        graph.replay()
        torch.cuda.synchronize()
        assert_same(run_stream, reference)
