"""ds41_hc.transition (one launch) against FP64 arithmetic, the Triton kernels, itself on fewer tokens and in graphs."""

import json
import statistics
import sys

import pytest
import torch
from test_ds41_hc_transition import inputs

from tensorfold.cuda.sm70 import ds41_hc
from tensorfold.families.deepseek_v4.cuda.kernels import mhc_fused

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
H = mhc_fused.H


def bits(x):
    return x.contiguous().view(-1).view(torch.int16 if x.element_size() == 2 else torch.int32)


def realistic(tokens, seed):
    """``inputs`` with a heavy-tailed residual, a few outlier columns and logits of the size the lane sees."""
    v = inputs(tokens, "random", seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    v["residual"] *= torch.exp(1.5 * torch.randn(1, 1, H, generator=g, device="cuda"))
    v["residual"][:, :, ::997] *= 300.0
    v["fn"] *= torch.exp(torch.randn(24, 1, generator=g, device="cuda"))
    v["scale"] = 4 * v["scale"] + 0.5
    v["base"] *= 20.0
    return v


def exact(v, mix, iters=20, eps=1e-6):
    d = {k: x.double() for k, x in v.items()}
    r = torch.einsum("tsc,tso->toc", d["residual"], d["comb"]) + d["post"][:, :, None] * d["y"][:, None]
    c = torch.einsum("tsc,ts->tc", r, d["collapse_pre"])
    out = c / (c.square().mean(1, keepdim=True) + 1e-20).sqrt() * d["norm_weight"]
    if not mix:
        return [out, r]
    logits = r.flatten(1) @ d["fn"].T / (r.square().mean((1, 2))[:, None] + 1e-20).sqrt()
    s, b = d["scale"], d["base"]
    pre = torch.sigmoid(logits[:, :4] * s[0] + b[:4]) + eps
    post = 2 * torch.sigmoid(logits[:, 4:8] * s[1] + b[4:8])
    m = torch.softmax((logits[:, 8:] * s[2] + b[8:]).view(-1, 4, 4), 2) + eps
    m = m / (m.sum(1, keepdim=True) + eps)
    for _ in range(iters - 1):
        m = m / (m.sum(2, keepdim=True) + eps)
        m = m / (m.sum(1, keepdim=True) + eps)
    return [out, r, pre, post, m]


def triton(v, mix):
    a = {k: x.clone() if k == "residual" else x for k, x in v.items() if mix or k not in ("fn", "scale", "base")}
    out, mixes = mhc_fused.hc_transition(**a)
    return [out, a["residual"], *(mixes or ())]


def native(v, mix, gate=None):
    gate = ds41_hc.gate("cuda") if gate is None else gate
    a = {k: x.clone() if k == "residual" else x for k, x in v.items() if mix or k not in ("fn", "scale", "base")}
    a["pre"] = a.pop("collapse_pre")
    out, mixes = ds41_hc.transition(**a, gate=gate)
    assert gate.tolist() == [0, 0]
    return [out, a["residual"], *(mixes or ())]


@pytest.mark.parametrize("make", [lambda t, s: inputs(t, "random", s), realistic], ids=["random", "realistic"])
@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("tokens", [1, 2, 5, 6, 8, 9, 16, 31, 32, 48, 64])
def test_as_accurate_as_the_triton_kernels(tokens, mix, make):
    v = make(tokens, 11 * tokens + mix)
    want, old, new = exact(v, mix), triton(v, mix), native(v, mix)
    for name, w, o, n in zip(("inputs", "residual", "pre", "post", "comb"), want, old, new):
        assert o.shape == n.shape and o.dtype == n.dtype and torch.isfinite(n).all()
        error = lambda x: float((x.double() - w).norm() / w.norm())
        print(tokens, name, f"{error(o):.3e} {error(n):.3e}")
        # FP16 rounding (inputs) and two or three FP32 roundings (the rest) bound both; neither may be the worse one.
        # comb: 20 normalizations with 1-ulp reciprocals; 2^-21 is a thousandth of the FP16 rounding of what it mixes.
        assert error(n) <= (2.0 ** -21 if name == "comb" else 1.1 * error(o) + 2.0 ** -24), name


def test_a_token_does_not_depend_on_its_batch():
    v = realistic(64, 5)
    whole = native(v, True)
    for a, b in ((0, 1), (1, 7), (7, 40), (40, 64), (63, 64)):
        part = {k: x[a:b].contiguous() if k in ("residual", "y", "post", "comb", "collapse_pre") else x
                for k, x in v.items()}
        for n, w in zip(native(part, True), whole):
            assert torch.equal(bits(n), bits(w[a:b]))


@pytest.mark.parametrize("tokens", [1, 6, 9, 48])
@pytest.mark.parametrize("mode", ["new", "unchanged"])
def test_a_new_and_an_unchanged_residual_are_the_transition_with_constant_mixes(tokens, mode):
    v = realistic(tokens, 3 * tokens)
    if mode == "new":        # every stream starts as y; the stored values are not read
        full = dict(v, residual=torch.zeros_like(v["residual"]), comb=torch.zeros_like(v["comb"]),
                    post=torch.ones_like(v["post"]), collapse_pre=torch.eye(4, device="cuda")[:1].repeat(tokens, 1))
        short = dict(v, residual=torch.full_like(v["residual"], float("nan")), comb=None, post=None, collapse_pre=None)
    else:
        full = dict(v, y=torch.zeros_like(v["y"]), post=torch.zeros_like(v["post"]),
                    comb=torch.eye(4, device="cuda").repeat(tokens, 1, 1))
        short = dict(v, y=None, comb=None, post=None)
    want, got = native(full, True), native(short, True)
    assert all(torch.equal(bits(n), bits(w)) for n, w in zip(got, want))
    if mode == "unchanged":
        assert torch.equal(bits(got[1]), bits(v["residual"]))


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
    a = {k: x for k, x in v.items() if k not in ("residual", "collapse_pre")}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, mixes = ds41_hc.transition(residual, pre=v["collapse_pre"], gate=gate, **a)
    for _ in range(50):
        residual.copy_(v["residual"])
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(bits(n), bits(w)) for n, w in zip((out, residual, *mixes), want))
    assert gate.tolist() == [0, 0]


def test_refuses_what_it_cannot_serve():
    v = realistic(2, 1)
    with pytest.raises(RuntimeError, match="contiguous"):
        native(dict(v, comb=v["comb"][:1]), True)
    for bad in (dict(v, y=None), dict(v, y=None, comb=None, post=None, collapse_pre=None), dict(v, post=None)):
        with pytest.raises(RuntimeError, match="come together"):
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
        v = inputs(m, "random", m)
        v["comb"] *= 0.25
        v["post"] *= 0.5
        residual = [v["residual"].clone() for _ in range(calls)]
        a = {k: x for k, x in v.items() if k not in ("residual", "fn", "collapse_pre")}
        run = {"triton": lambda i: mhc_fused.hc_transition(residual[i], fn=fns[i], collapse_pre=v["collapse_pre"], **a),
               "native": lambda i: ds41_hc.transition(residual[i], fn=fns[i], pre=v["collapse_pre"], gate=gate, **a)}
        row = {"m": m}
        for name in ("triton", "native", "native", "triton"):
            row[name] = min(row.get(name, 1e9), per_call(run[name]))
        row["native_1_iteration"] = per_call(     # what the other 19 Sinkhorn iterations add
            lambda i: ds41_hc.transition(residual[i], fn=fns[i], pre=v["collapse_pre"], gate=gate, iters=1, **a))
        print(json.dumps(row), flush=True)
        rows.append(row)
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "us": rows}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
