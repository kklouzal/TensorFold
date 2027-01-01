"""kernels.mhc_fused.hc_transition is bitwise the pre-2026-12-04 kernels (v41_hc_transition_oracle, kept verbatim) on
CUDA: the V3 band (1..HC_ROWS tokens, every split the dispatch table uses and every one the kernel supports; above 16
tokens the oracle takes its windowed kernels, the same bits) and prompt rows (``ds41_hc_prompt`` and the per-token
finish, in windows), with and without the next mixes, over random and adverse inputs (signed zeros, subnormals, a wide
dynamic range, saturated sigmoid/exp, overflow to inf and NaN in one token). Compared as integer words: inputs (FP16),
the in-place residual and pre/post/comb (FP32)."""

import pytest
import torch
import v41_hc_transition_oracle as oracle

from providerone.families.deepseek_v4.cuda.kernels import mhc_fused
from providerone.families.deepseek_v4.cuda.kernels.band import HC_ROWS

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


def run(module, v, mix, **options):
    a = {k: (x.clone() if k == "residual" else x) for k, x in v.items()}
    if not mix:
        for k in ("fn", "scale", "base"):
            a.pop(k)
    out, mixes = module.hc_transition(**a, **options)
    return [out, a["residual"]] + (list(mixes) if mix else [])


def assert_same(new, old):
    assert len(new) == len(old)
    for k, (a, b) in enumerate(zip(new, old)):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(bits(a), bits(b)), f"output {k} differs"


@pytest.mark.parametrize("kind", ["random", "adverse"])
@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("tokens", list(range(1, HC_ROWS + 1)) + [HC_ROWS + 1, 71, 72, 73, 100, 575, 1024])
def test_hc_transition_is_the_oracle(tokens, mix, kind):
    v = inputs(tokens, kind, seed=tokens * 4 + 2 * mix + (kind == "adverse"))
    assert_same(run(mhc_fused, v, mix), run(oracle, v, mix))


@pytest.mark.parametrize("tokens", [1, 6, 8, 13, 16, 27, 48, 64])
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


@pytest.mark.parametrize("mix", [True, False])
def test_prompt_rows_over_several_windows_are_the_oracle(mix, monkeypatch):
    v = inputs(100, "adverse", seed=7)
    expected = run(oracle, v, mix)
    for window in (40, 33, 7):      # the last one partial, and blocks of eight rows that no window fills
        monkeypatch.setattr(mhc_fused, "_WINDOW", window)
        assert_same(run(mhc_fused, v, mix), expected)


@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("tokens", [1, 29, 40, 57, HC_ROWS])
def test_few_rows_of_a_prompt_are_the_oracle(tokens, mix):
    v = inputs(tokens, "adverse", seed=300 + tokens)
    assert_same(run(mhc_fused, v, mix, prompt=True), run(oracle, v, mix))


def test_a_prompt_row_does_not_depend_on_the_rows_beside_it():
    v = inputs(90, "random", seed=11)
    whole = run(mhc_fused, v, True)
    for first in (1, 5, 13):        # the rows' places in a block of eight change
        part = {k: x[first:first + 70] if k not in ("norm_weight", "fn", "scale", "base") else x for k, x in v.items()}
        assert_same(run(mhc_fused, part, True), [x[first:first + 70] for x in whole])


@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("tokens", [1, 6, 16, 32, 48, HC_ROWS + 1, 100])
def test_fp32_y_is_rounded_as_loaded(tokens, mix):
    """Collectives.sum_half hands the NCCL path's FP32 total to hc_transition: the kernels round it to FP16 (round
    to nearest even) as they load it, so the outputs are the oracle's on y.half() bit for bit, V3 and prompt rows."""
    v = inputs(tokens, "adverse", seed=300 + tokens + mix)
    g = torch.Generator(device="cuda").manual_seed(tokens)
    y = torch.randn(tokens, H, generator=g, device="cuda") * torch.logspace(-9, 4, H, device="cuda")
    y[0, :6] = torch.tensor([65520.0, -65519.0, -0.0, float("inf"), float("nan"), 1.0 + 2.0 ** -11])
    lazy = run(mhc_fused, dict(v, y=y), mix)
    assert_same(lazy, run(mhc_fused, dict(v, y=y.half()), mix))
    assert_same(lazy, run(oracle, dict(v, y=y.half()), mix))

