"""ds41_hc.transition (one launch) against FP64 arithmetic, the Triton kernels, itself on fewer tokens and in graphs."""

import json
import statistics
import sys

import pytest
import torch
from test_ds41_hc_transition import inputs

from tensorfold.cuda.sm70 import ds41_hc
from tensorfold.families.deepseek_v4.cuda.kernels import mhc_fused
from tensorfold.families.deepseek_v4.cuda.kernels.mhc import expand_hc

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
H = mhc_fused.H


def bits(x):
    return x.contiguous().view(-1).view(torch.int16 if x.element_size() == 2 else torch.int32)


def solved(logits, iters=20, eps=1e-6):
    """FP64 (pre, post, comb) of the logits [M, 24]: what ``ds41_hc`` solves them to, and what the Triton kernels take."""
    logits = logits.double()
    pre, post = torch.sigmoid(logits[:, :4]) + eps, 2 * torch.sigmoid(logits[:, 4:8])
    m = torch.softmax(logits[:, 8:].reshape(-1, 4, 4), 2) + eps
    m = m / (m.sum(1, keepdim=True) + eps)
    for _ in range(iters - 1):
        m = m / (m.sum(2, keepdim=True) + eps)
        m = m / (m.sum(1, keepdim=True) + eps)
    return pre, post, m


def plain(tokens, seed):
    """``inputs`` whose mixes come from logits, ``mix``: the Triton kernels take them solved, to FP32."""
    v = inputs(tokens, "random", seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 2)
    v["mix"] = 2 * torch.randn(tokens, 24, generator=g, device="cuda")
    v["collapse_pre"], v["post"], v["comb"] = (x.float() for x in solved(v["mix"]))
    return v


def realistic(tokens, seed):
    """``plain`` with a heavy-tailed residual, a few outlier columns and logits of the size the lane sees."""
    v = plain(tokens, seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    v["residual"] *= torch.exp(1.5 * torch.randn(1, 1, H, generator=g, device="cuda"))
    v["residual"][:, :, ::997] *= 300.0
    v["fn"] *= torch.exp(torch.randn(24, 1, generator=g, device="cuda"))
    v["scale"] = 4 * v["scale"] + 0.5
    v["base"] *= 20.0
    return v


def exact(v, mix):
    d = {k: x.double() for k, x in v.items()}
    before, post, comb = solved(v["mix"])
    r = torch.einsum("tsc,tso->toc", d["residual"], comb) + post[:, :, None] * d["y"][:, None]
    c = torch.einsum("tsc,ts->tc", r, before)
    out = c / (c.square().mean(1, keepdim=True) + 1e-20).sqrt() * d["norm_weight"]
    if not mix:
        return [out, r]
    logits = r.flatten(1) @ d["fn"].T / (r.square().mean((1, 2))[:, None] + 1e-20).sqrt()
    return [out, r, *solved(logits * d["scale"].repeat_interleave(torch.tensor([4, 4, 16], device="cuda")) + d["base"])]


def triton(v, mix):
    a = {k: x.clone() if k == "residual" else x for k, x in v.items()
         if k != "mix" and (mix or k not in ("fn", "scale", "base"))}
    out, mixes = mhc_fused.hc_transition(**a)
    return [out, a["residual"], *(mixes or ())]


def operands(v):
    """``ds41_hc.transition``'s of ``v``, without the residual."""
    return {k: x for k, x in v.items() if k not in ("residual", "post", "comb", "collapse_pre")}


def native(v, mix, gate=None):
    gate, residual = ds41_hc.gate("cuda") if gate is None else gate, v["residual"].clone()
    a = {k: x for k, x in operands(v).items() if mix or k not in ("fn", "scale", "base")}
    out, following = ds41_hc.transition(residual, gate=gate, **a)
    assert gate.item() % 1024 == 0
    return [out, residual, *(ds41_hc.mixes(following) if mix else ())]


@pytest.mark.parametrize("make", [plain, realistic], ids=["random", "realistic"])
@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("tokens", [1, 2, 5, 6, 8, 9, 16, 31, 32, 48, 64])
def test_as_accurate_as_the_triton_kernels(tokens, mix, make):
    v = make(tokens, 11 * tokens + mix)
    want, old, new = exact(v, mix), triton(v, mix), native(v, mix)
    for name, w, o, n in zip(("inputs", "residual", "pre", "post", "comb"), want, old, new):
        assert o.shape == n.shape and o.dtype == n.dtype and torch.isfinite(n).all()
        error = lambda x: float((x.double() - w).norm() / w.norm())
        print(tokens, name, f"{error(o):.3e} {error(n):.3e}")
        # FP16 rounding (inputs) and a few FP32 roundings (the rest) bound both. The native transition solves this
        # boundary's mixes too (the Triton one takes them rounded from FP64): 20 normalizations with 1-ulp reciprocals.
        # 2^-21 is a thousandth of the FP16 rounding of the values they mix.
        assert error(n) <= (1.1 * error(o) if name == "inputs" else 2.0 ** -21), name


@pytest.mark.parametrize("tokens", [1, 6, 16, 48])
def test_the_solved_mixes_serve_expand_hc(tokens):
    """An Engram layer's boundary: ``expand_hc`` takes the solved mixes, by their pointers."""
    v = realistic(tokens, tokens)
    _, post, comb = ds41_hc.mixes(v["mix"])
    got, want = expand_hc(v["y"], v["residual"].clone(), post, comb, inplace=True), native(v, False)[1]
    assert float((got.double() - want).norm() / want.double().norm()) < 2.0 ** -21


def test_a_token_does_not_depend_on_its_batch():
    v = realistic(64, 5)
    whole = native(v, True)
    for a, b in ((0, 1), (1, 7), (7, 40), (40, 64), (63, 64)):
        part = {k: x[a:b].clone() if k in ("residual", "y", "mix") else x
                for k, x in v.items()}
        for n, w in zip(native(part, True), whole):
            assert torch.equal(bits(n), bits(w[a:b]))


@pytest.mark.parametrize("tokens", [1, 6, 9, 48])
@pytest.mark.parametrize("mode", ["new", "unchanged"])
def test_a_new_and_an_unchanged_residual(tokens, mode):
    v = realistic(tokens, 3 * tokens)
    d, was = {k: x.double() for k, x in v.items()}, v["residual"].double()
    if mode == "new":        # every stream starts as y, collapsed with (1, 0, 0, 0); the stored values are not read
        got = native(dict(v, residual=torch.full_like(v["residual"], float("nan")), mix=None), True)
        want, c = d["y"][:, None].expand(-1, 4, -1), d["y"]
    else:
        got = native(dict(v, y=None), True)
        want, c = was, torch.einsum("tsc,ts->tc", was, solved(v["mix"])[0])
    assert torch.equal(bits(got[1]), bits(want.float()))
    error = lambda x, w: float((x.double() - w).norm() / w.norm())
    assert error(got[0], c / (c.square().mean(1, keepdim=True) + 1e-20).sqrt() * d["norm_weight"]) < 3e-4
    logits = want.flatten(1) @ d["fn"].T / (want.square().mean((1, 2))[:, None] + 1e-20).sqrt()
    for x, w in zip(got[2:], solved(logits * d["scale"].repeat_interleave(torch.tensor([4, 4, 16], device="cuda"))
                                    + d["base"])):
        assert error(x, w) < 2.0 ** -21


def test_fp32_y_is_rounded_and_other_tokens_survive_a_nan():
    v = realistic(6, 9)
    y = v["y"].float() * (1 + 2.0 ** -13)
    assert all(torch.equal(bits(a), bits(b)) for a, b in zip(native(dict(v, y=y), True), native(dict(v, y=y.half()), True)))
    good = native(v, True)
    v["residual"][2, 1, 77] = float("nan")
    for n, w in zip(native(v, True), good):
        assert torch.equal(bits(n[[0, 1, 3, 4, 5]]), bits(w[[0, 1, 3, 4, 5]])) and torch.isnan(n[2]).any()


def test_graph_replays_and_repeats():
    v, gate = realistic(6, 21), ds41_hc.gate("cuda")
    want = native(v, True, gate)
    residual, stream = v["residual"].clone(), torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, following = ds41_hc.transition(residual, gate=gate, **operands(v))
        mixes = ds41_hc.mixes(following)
    for _ in range(50):
        residual.copy_(v["residual"])
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(bits(n), bits(w)) for n, w in zip((out, residual, *mixes), want))
    assert gate.item() % 1024 == 0


def test_what_is_fetched_ahead_changes_no_bit():
    """Up to eight tensors of the launches to come, whole or the start of every stride, some of them a run long."""
    v, gate = realistic(6, 4), ds41_hc.gate("cuda")
    weights = torch.zeros(5 << 20, dtype=torch.uint8, device="cuda")
    ahead = [(weights, 1 << 20, 1 << 20), (weights, 4096, 16384), (weights[:64], 64, 64), (weights[:16448], 64, 16384)] * 2
    for mix in (True, False):
        want, residual = native(v, mix), v["residual"].clone()
        a = {k: x for k, x in operands(v).items() if mix or k not in ("fn", "scale", "base")}
        out, following = ds41_hc.transition(residual, gate=gate, ahead=ahead, **a)
        got = [out, residual, *(ds41_hc.mixes(following) if mix else ())]
        assert all(torch.equal(bits(n), bits(w)) for n, w in zip(got, want))
    a = operands(v)
    for bad, why in ((ahead + ahead[:1], "at most 8"), ([(weights, 96, 128)], "whole 64 bytes"), ([(weights, 128, 64)], "runs"),
                     ([(weights[:32], 64, 64)], "runs"), ([(weights.view(-1, 128).T, 64, 64)], "contiguous")):
        with pytest.raises(RuntimeError, match=why):
            ds41_hc.transition(v["residual"].clone(), gate=gate, ahead=bad, **a)


def test_refuses_what_it_cannot_serve():
    v = realistic(2, 1)
    for bad, why in ((dict(v, mix=v["mix"][:1]), "contiguous"), (dict(v, y=None, mix=None), "without y"),
                     (dict(v, scale=None), "come together")):
        with pytest.raises(RuntimeError, match=why):
            native(bad, True)
    with pytest.raises(RuntimeError, match="1..80 tokens"):
        native(realistic(81, 1), True)


def bench(path):
    """us per call in a graph of 40 calls on 40 fn matrices (80 MB: from HBM, as serving), Triton and native."""
    calls, rows = 40, []
    fns = [torch.randn(24, 4 * H, device="cuda") * 0.01 for _ in range(calls)]
    gate = ds41_hc.gate("cuda")

    def per_call(fn):
        for i in range(2):
            fn(i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(calls):
                fn(i)
        times = []
        for _ in range(15):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1e3 / calls)
        return round(statistics.median(times), 2)

    for m in (1, 2, 4, 6, 8, 12, 16, 24, 32, 40, 48, 52, 64):
        v = plain(m, m)
        v["comb"] *= 0.99      # the Triton residuals stay finite over the replays
        v["post"] *= 0.5
        v["mix"][:, 4:8] -= 2.0
        residual = [v["residual"].clone() for _ in range(calls)]
        a = {k: x for k, x in v.items() if k not in ("residual", "fn", "mix")}
        b = {k: x for k, x in operands(v).items() if k != "fn"}
        run = {"triton": lambda i: mhc_fused.hc_transition(residual[i], fn=fns[i], **a),
               "native": lambda i: ds41_hc.transition(residual[i], fn=fns[i], gate=gate, **b)}
        row = {"m": m}
        for name in ("triton", "native", "native", "triton"):
            row[name] = min(row.get(name, 1e9), per_call(run[name]))
        row["native_1_iteration"] = per_call(     # what the other 19 Sinkhorn iterations add
            lambda i: ds41_hc.transition(residual[i], fn=fns[i], gate=gate, iters=1, **b))
        print(json.dumps(row), flush=True)
        rows.append(row)
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "us": rows}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
