"""The multi-block prefill GDN recurrence is bitwise the serial chain kernel (outputs, sums, state, replay saves)."""

import pytest

torch = pytest.importorskip("torch")

from tensorfold.cuda.sm70 import gdn_native  # noqa: E402 - optional backend guard precedes CUDA imports
from tensorfold.families.qwen4_exp.cuda.gdn import GDNScratch, widths  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="the FP16 GDN provider requires actual SM70 execution")


def weights(nv, negative, generator):
    nk = gdn_native.KEY_HEADS[nv]
    channels, _ = widths(nk, nv)
    rate = torch.rand(nv, generator=generator, device="cuda") * 15 + 1
    return dict(nk=nk, nv=nv, negative=negative,
                conv=(torch.randn(channels, 4, generator=generator, device="cuda") * .4).half(),
                decay=(-rate if negative else rate.log()).contiguous(),
                bias=(torch.rand(nv, generator=generator, device="cuda") * 4 - 3).contiguous(),
                norm=(1 + .1 * torch.randn(128, generator=generator, device="cuda")).half())


def run(kind, w, projection, history, initial, rows, keep=None):
    nk, nv = w["nk"], w["nv"]
    scratch = GDNScratch(max(rows, 1), "cuda", nk, nv, dtype=torch.float16)
    for saved in (scratch.k, scratch.v, scratch.g, scratch.b):
        saved.fill_(float("nan"))
    live = None if keep is None else torch.tensor([keep], dtype=torch.int32, device="cuda")
    output = torch.full((max(rows, 1), nv * 128), float("nan"), dtype=torch.float16, device="cuda")
    sums = torch.full((max(rows, 1), nv * 4), float("nan"), device="cuda")
    final = torch.full_like(initial, float("nan"))
    getattr(gdn_native.extension(), kind)(projection, history, w["conv"], initial, w["decay"], w["bias"], w["norm"],
                                          1e-6, rows, output, sums, final, scratch.k, scratch.v, scratch.g,
                                          scratch.b, live, w["negative"])
    return [output[:rows], sums[:rows], final, scratch.k[:rows], scratch.v[:rows], scratch.g[:rows],
            scratch.b[:rows]]


def assert_bitwise(expected, actual):
    for name, a, b in zip(("output", "sums", "final", "k", "v", "g", "b"), expected, actual):
        assert a.shape == b.shape, name
        assert torch.equal(a.view(torch.int16 if a.dtype == torch.float16 else torch.int32),
                           b.view(torch.int16 if b.dtype == torch.float16 else torch.int32)), name


def inputs(w, rows, generator):
    channels, width = widths(w["nk"], w["nv"])
    projection = torch.randn(max(rows, 1), width, generator=generator, device="cuda").half()
    history = (torch.randn(3, channels, generator=generator, device="cuda") * .5).half()
    initial = torch.randn(w["nv"], 128, 128, generator=generator, device="cuda") * .1
    return projection, history, initial


@pytest.mark.parametrize("nv,rows", [(6, 1), (6, 3), (6, 63), (6, 64), (6, 1029), (12, 130), (24, 64), (48, 65),
                                     (4, 1), (4, 3), (4, 63), (4, 64), (4, 1029), (8, 130), (16, 64), (32, 65),
                                     (32, 1000)])
@pytest.mark.parametrize("negative", (True, False))
def test_split_chain_is_bitwise_the_serial_chain(nv, rows, negative):
    generator = torch.Generator(device="cuda").manual_seed(7000 + 97 * nv + rows + negative)
    w = weights(nv, negative, generator)
    projection, history, initial = inputs(w, rows, generator)
    assert_bitwise(run("chain", w, projection, history, initial, rows),
                   run("split_chain", w, projection, history, initial, rows))


@pytest.mark.parametrize("rows,keep", [(0, None), (64, 0), (1024, 700), (300, 300), (300, 5000), (300, -2)])
def test_split_chain_live_rows_match_the_serial_chain(rows, keep):
    generator = torch.Generator(device="cuda").manual_seed(7100 + rows)
    w = weights(6, True, generator)
    projection, history, initial = inputs(w, rows, generator)
    assert_bitwise(run("chain", w, projection, history, initial, rows, keep),
                   run("split_chain", w, projection, history, initial, rows, keep))


@pytest.mark.parametrize("nv", (6, 4, 32))
def test_split_chain_carries_state_across_chunks_like_the_serial_chain(nv):
    generator = torch.Generator(device="cuda").manual_seed(7200 + nv)
    w = weights(nv, True, generator)
    channels, _ = widths(w["nk"], w["nv"])
    projection, history, initial = inputs(w, 2048, generator)
    carried = {}
    for kind in ("chain", "split_chain"):
        conv, state, results = history, initial, []
        for chunk in projection.split(1024):
            result = run(kind, w, chunk.contiguous(), conv, state, 1024)
            conv = torch.cat([conv, chunk[:, :channels]])[-3:].contiguous()
            state = result[2]
            results.append(result)
        carried[kind] = results
    for expected, actual in zip(carried["chain"], carried["split_chain"]):
        assert_bitwise(expected, actual)


def test_dispatch_keeps_short_chains_and_captures_on_the_serial_kernel(monkeypatch):
    calls = []
    native = gdn_native.extension()

    class Spy:
        def __getattr__(self, name):
            calls.append(name)
            return getattr(native, name)

    monkeypatch.setattr(gdn_native, "extension", lambda: Spy())
    generator = torch.Generator(device="cuda").manual_seed(7300)
    w = weights(6, True, generator)
    rows = gdn_native.SPLIT_MIN_ROWS
    projection, history, initial = inputs(w, rows, generator)
    scratch = GDNScratch(rows, "cuda", 2, 6, dtype=torch.float16)
    final = torch.empty_like(initial)
    output = torch.empty(rows, 768, dtype=torch.float16, device="cuda")
    sums = torch.empty(rows, 24, device="cuda")

    def chain(count):
        gdn_native.chain(projection, history, w["conv"], initial, w["decay"], w["bias"], w["norm"], 1e-6, count,
                         scratch, final, output, sums, negative_decay=True)

    chain(rows - 1)
    chain(rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain(rows)
    assert calls == ["chain", "split_chain", "chain"]


@pytest.mark.parametrize("nv,rows", [(4, 37), (4, 130), (32, 130)])
def test_qwen4_prefill_matches_the_torch_reference(nv, rows):
    from tensorfold.cuda.sm70 import family_ops

    generator = torch.Generator(device="cuda").manual_seed(7400 + nv + rows)
    w = weights(nv, True, generator)
    projection, history, initial = inputs(w, rows, generator)
    actual = run("split_chain", w, projection, history, initial, rows)
    scratch = GDNScratch(rows, "cuda", w["nk"], nv, dtype=torch.float16)
    output = torch.empty(rows, nv * 128, dtype=torch.float16, device="cuda")
    sums = torch.empty(rows, nv * 4, device="cuda")
    final = torch.empty_like(initial)
    family_ops.gdn_chain(projection, history, w["conv"], initial, w["decay"], w["bias"], w["norm"], 1e-6, rows,
                         scratch, final, output, sums, negative_decay=True)
    # The same tolerances as the Flash Next scalar-oracle gate (test_flashnext_sm70_family): the reference sums in
    # another FP32 order, which can move an FP16 rounding of the gated read-out by an ulp.
    torch.testing.assert_close(actual[2], final, rtol=4e-4, atol=1e-6)
    torch.testing.assert_close(actual[0], output, rtol=0.005, atol=0.003)
    for got, expected in zip(actual[3:], (scratch.k, scratch.v, scratch.g, scratch.b)):
        torch.testing.assert_close(got, expected, rtol=4e-4, atol=1e-6)


@pytest.mark.parametrize("nv", (6, 4, 32))
@pytest.mark.parametrize("rows", (1, 3, 5))
def test_replay_many_is_bitwise_the_per_layer_replay(nv, rows):
    from types import SimpleNamespace

    from tensorfold.cuda.sm70.gdn_replay_many import replay_state

    generator = torch.Generator(device="cuda").manual_seed(7500 + nv + rows)
    nk, layers = gdn_native.KEY_HEADS[nv], 3
    rec = torch.randn(2, layers, nv, 128, 128, generator=generator, device="cuda") * .1
    scratch = []
    for _ in range(layers):
        saved = GDNScratch(5, "cuda", nk, nv, dtype=torch.float16)
        saved.k.copy_(torch.nn.functional.normalize(torch.randn(saved.k.shape, generator=generator, device="cuda"),
                                                    dim=-1))
        saved.v.copy_(torch.randn(saved.v.shape, generator=generator, device="cuda"))
        saved.g.copy_(torch.rand(saved.g.shape, generator=generator, device="cuda") * .5 + .5)
        saved.b.copy_(torch.rand(saved.b.shape, generator=generator, device="cuda"))
        scratch.append(saved)
    state = SimpleNamespace(rec=rec, cur=[0, 1, 0], scratch=scratch)
    expected = rec.clone()
    for layer, bank in enumerate(state.cur):
        gdn_native.replay(expected[bank, layer], scratch[layer], rows, expected[1 - bank, layer])
    assert replay_state(state, rows)
    for layer, bank in enumerate(state.cur):
        assert torch.equal(rec[1 - bank, layer].view(torch.int32), expected[1 - bank, layer].view(torch.int32))
        assert torch.equal(rec[bank, layer].view(torch.int32), expected[bank, layer].view(torch.int32))


@pytest.mark.parametrize("nv", (5, 36, 64))
def test_unsupported_value_head_counts_are_refused(nv):
    nk = 2
    channels, width = widths(nk, nv)
    projection = torch.zeros(1, width, dtype=torch.float16, device="cuda")
    history = torch.zeros(3, channels, dtype=torch.float16, device="cuda")
    initial = torch.zeros(nv, 128, 128, device="cuda")
    scratch = GDNScratch(1, "cuda", nk, nv, dtype=torch.float16)
    output = torch.empty(1, nv * 128, dtype=torch.float16, device="cuda")
    sums = torch.empty(1, nv * 4, device="cuda")
    weight = torch.zeros(channels, 4, dtype=torch.float16, device="cuda")
    decay, norm = torch.zeros(nv, device="cuda"), torch.ones(128, dtype=torch.float16, device="cuda")
    for kind in ("chain", "split_chain"):
        with pytest.raises(RuntimeError, match="value heads"):
            getattr(gdn_native.extension(), kind)(projection, history, weight, initial, decay, decay, norm, 1e-6, 1,
                                                  output, sums, torch.empty_like(initial), scratch.k, scratch.v,
                                                  scratch.g, scratch.b, None, True)
    with pytest.raises(RuntimeError, match="value heads"):
        gdn_native.replay(initial, scratch, 1, torch.empty_like(initial))


def test_mismatched_key_heads_for_a_supported_value_head_count_are_refused():
    # 32 value heads is Qwen4-35B's 16-key-head layer; a three-to-one layout of 32 value heads must not run.
    nv, nk = 32, 8
    initial = torch.zeros(nv, 128, 128, device="cuda")
    scratch = GDNScratch(1, "cuda", nk, nv, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="saved key geometry"):
        gdn_native.replay(initial, scratch, 1, torch.empty_like(initial))
