"""The DeepSeek row adapter preserves the registered codec bytes across graph replay."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda.sm70 import rotorquant_q4_native as native
from providerone.families.deepseek_v4.cuda.rotor_cache import RotorCache, live_rows

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 CUDA required")


def _split_pack(value, valid):
    rows = value.shape[0]
    codes = torch.empty((rows, 1, 256), dtype=torch.uint8, device=value.device)
    scales = torch.empty((rows, 1, 4), dtype=torch.float32, device=value.device)
    native.encode(torch.where(valid[:, None], value, 0).unsqueeze(1), codes, scales, codec=11)
    return torch.cat((codes[:, 0], scales[:, 0].view(torch.uint8)), dim=1)


def _split_rotate(value, valid, *, inverse=False):
    source = torch.where(valid[:, None, None], value, 0).contiguous()
    return native.rotate(source, torch.empty_like(source), codec=11, inverse=inverse, trap_on_error=True)


def _h64_rotate(owner, values, valid, layer, *, inverse=False):
    output = torch.empty_like(values, memory_format=torch.contiguous_format)
    return native.rotate_h64(values, valid, output, inverse=inverse, status=owner.status, layer=layer)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rotorquant_row_adapter_keeps_masked_codec_and_basis_replay(dtype):
    cache = RotorCache("cuda")
    count, heads, dim = 4, 8, 512
    value = torch.empty(count, dim * 2, device="cuda", dtype=dtype)[:, ::2].normal_()
    queries = torch.empty(count, 2 * heads, 2 * dim, device="cuda", dtype=dtype)[:, ::2, ::2].normal_()
    scratch = 6
    slots = torch.tensor([1, scratch, 2, scratch], device="cuda", dtype=torch.int32)
    step = SimpleNamespace(single_token_slots=True, req_slot=slots, valid=torch.ones(count, device="cuda", dtype=torch.bool))
    valid = slots != scratch
    value[~valid] = float("nan")

    def adversarial_query():
        queries[:, :, 128:192] = -0.0
        queries[~valid] = float("nan")

    adversarial_query()

    def forward():
        live = live_rows(step, scratch)
        packed = cache.pack(value, live, 7)
        turned = _h64_rotate(cache, queries, live, 7)
        return packed, turned, _h64_rotate(cache, turned, live, 7, inverse=True)

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed, turned, original = forward()
    for epoch in range(2):
        if epoch:
            slots.copy_(torch.tensor([scratch, 4, scratch, 3], device="cuda", dtype=torch.int32))
            valid = slots != scratch
            value.normal_()
            queries.normal_()
            value[~valid] = float("nan")
            adversarial_query()
        graph.replay()
        assert packed.shape == (count, 272)
        assert torch.equal(packed, _split_pack(value, valid))
        want_turned = _split_rotate(queries, valid)
        want_original = _split_rotate(want_turned, valid, inverse=True)
        bits = torch.int16 if dtype == torch.float16 else torch.int32
        assert torch.equal(turned.view(bits), want_turned.view(bits))
        assert torch.equal(original.view(bits), want_original.view(bits))
        assert cache.status.tolist() == [0, -2]


def test_h64_masked_rotation_strided_validity_and_disjoint_output():
    owner = RotorCache("cuda")
    values = torch.zeros((3, 1, 128), dtype=torch.float16, device="cuda")
    values[0, 0, ::2] = -0.0
    values[1].fill_(float("inf"))
    values[2, 0, 3] = 1.0
    valid = torch.tensor([True, False, False, True, True, False], device="cuda")[::2]
    for inverse in (False, True):
        actual = _h64_rotate(owner, values, valid, 0, inverse=inverse)
        expected = _split_rotate(values, valid, inverse=inverse)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert owner.status.tolist() == [0, -2]
    with pytest.raises(RuntimeError, match="disjoint"):
        native.rotate_h64(values, valid, values, status=owner.status, layer=0)
    with pytest.raises(RuntimeError, match="validity must match"):
        _h64_rotate(owner, values, valid[:1], 0)


def _masked_rotation_fault(fault):
    owner = RotorCache("cuda")
    values = torch.ones((2, 1, 128), dtype=torch.float16, device="cuda")
    valid = torch.tensor([True, False], device="cuda")
    inverse = fault == "overflow"
    if inverse:
        # Align with a column of the forward transform so its inverse
        # produces a finite FP32 value above the FP16 representable range.
        unit = torch.zeros((1, 1, 128), dtype=torch.float32, device="cuda")
        unit[0, 0, 0] = 1
        column = native.rotate(unit, torch.empty_like(unit), codec=11)
        values[1:].copy_(torch.where(column < 0, -65504.0, 65504.0))
        source = values[1:].float()
        large = native.rotate(source, torch.empty_like(source), codec=11, inverse=True)
        assert torch.isfinite(large).all() and large.abs().amax().item() > 65520
    else:
        values[1, 0, 7] = float("nan")

    _h64_rotate(owner, values, valid, 6, inverse=inverse)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rotated = _h64_rotate(owner, values, valid, 6, inverse=inverse)
    graph.replay()
    expected = _split_rotate(values, valid, inverse=inverse)
    assert torch.equal(rotated.view(torch.int16), expected.view(torch.int16))
    assert owner.status.tolist() == [0, -2]

    valid[1] = True
    try:
        graph.replay()
        torch.cuda.synchronize()
    except RuntimeError as error:
        assert any(reason in str(error).lower() for reason in
                   ("illegal instruction", "launch failure", "device-side assert")), error
        print(f"H64 masked rotation rejected replayed {fault}", flush=True)
    else:
        raise AssertionError(f"H64 masked rotation completed after {fault}")


@pytest.mark.parametrize("fault", ["nan", "overflow"])
def test_h64_masked_rotate_fault_on_replay_with_changed_validity(fault):
    invoke = "import runpy, sys; runpy.run_path(sys.argv[1])['_masked_rotation_fault'](sys.argv[2])"
    child = subprocess.run((sys.executable, "-B", "-c", invoke, __file__, fault),
                           capture_output=True, text=True, timeout=90)
    assert child.returncode == 0, child.stdout + child.stderr
    assert f"H64 masked rotation rejected replayed {fault}" in child.stdout


def test_h64_packed_writer_bytes_survive_prefix_copy_and_restore():
    from providerone.families.deepseek_v4.cuda.kernels import mu_packed as pk
    from providerone.families.deepseek_v4.cuda.prefix import SlotState
    from providerone.families.deepseek_v4.cuda.target import BLOCK, Pool

    device = "cuda"
    count, source = 132, 2
    value = torch.randn((count, 512), dtype=torch.float16, device=device)
    value[:, 64:128] *= 7
    value[:, 128:192] = -0.0
    ages = torch.arange(count, dtype=torch.int64, device=device)
    valid = ((torch.arange(2 * count, device=device) // 2) % 7 != 0)[::2]
    value[~valid] = float("inf")
    writer = RotorCache(device)
    packed = writer.pack(value, valid, source)
    expected = _split_pack(value, valid)
    assert torch.equal(packed, expected)
    valid = valid.contiguous()
    window = writer.pack_window(value, valid, source)
    assert not window[~valid].any() and window[valid].any(1).all()

    layout = pk.PackedLayout({source: 2}, BLOCK, rotorquant=True)
    pool = Pool(SimpleNamespace(layers=1), pages=16, slots=3, device=device, layout=layout)
    table = torch.tensor([pool.attach(slot, count) for slot in (0, 1)], dtype=torch.int32, device=device)
    requests = torch.zeros(count, dtype=torch.int32, device=device)
    qsl = torch.tensor([0, count], dtype=torch.int32, device=device)
    ring = pool.rings[0]
    pk.insert_ring(ring, window, ages, valid, requests, qsl, requests[:1])
    pk.insert_rows(pool.cache, packed, ages, valid, requests, table, layout=layout, layer=source, compressed=True)

    hash_state = SimpleNamespace(history=torch.arange(12, dtype=torch.int64, device=device).view(3, 4))
    state = SlotState(SimpleNamespace(pool=pool, c2={}, hash_state=hash_state))
    state.snap(0, count, 19)
    state.copy(0, 1, count)
    pool.reset_ring(0)
    assert state.restore(1, 19) == count

    expected_ring = torch.zeros_like(ring[0])
    kept = (ages >= count - pk.RING) & valid
    expected_ring[ages[kept] % pk.RING] = window[kept]
    assert torch.equal(ring[1], expected_ring)
    got_pages = pk.gather_request_rows(pool.cache, table[1], count // 2, layout=layout, layer=source, compressed=True)
    keep_compact = valid[1::2, None]
    assert torch.equal(got_pages, torch.where(keep_compact, expected[1::2], 0))
    assert torch.equal(hash_state.history[0], hash_state.history[1])
    assert writer.status.tolist() == [0, -2]


def _packed_writer_fault(rows, fault):
    writer = RotorCache("cuda")
    pack = getattr(writer, rows)
    values = torch.ones((2, 512), dtype=torch.float16, device="cuda")
    if fault == "nan":
        values[1, 7] = float("nan")
    else:
        # The signs of a row of the forward basis: the half group's whole norm meets in one rotated value, 8 * 65504.
        unit = torch.zeros((1, 1, 128), dtype=torch.float32, device="cuda")
        unit[0, 0, 0] = 1
        row = native.rotate(unit, torch.empty_like(unit), codec=11, inverse=True)
        values[1, :128] = torch.where(row[0, 0] < 0, -65504.0, 65504.0).half()
    valid = torch.tensor([True, False], device="cuda")
    pack(values, valid, 6)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed = pack(values, valid, 6)
    graph.replay()
    want = _split_pack(values, valid) if rows == "pack" else pack(torch.ones_like(values), valid, 6)
    assert torch.equal(packed, want) and packed[0].any()
    assert writer.status.tolist() == [0, -2]
    valid[1] = True
    try:
        graph.replay()
        torch.cuda.synchronize()
    except RuntimeError as error:
        assert any(reason in str(error).lower() for reason in
                   ("illegal instruction", "launch failure", "device-side assert")), error
        print(f"H64 {rows} rejected a replayed live {fault}", flush=True)
    else:
        raise AssertionError(f"H64 {rows} published a replayed live {fault}")


@pytest.mark.parametrize("rows,fault", [("pack", "nan"), ("pack_window", "nan"), ("pack_window", "overflow")])
def test_h64_packed_writer_fault_on_replay_with_changed_validity(rows, fault):
    invoke = "import runpy, sys; runpy.run_path(sys.argv[1])['_packed_writer_fault'](*sys.argv[2:])"
    child = subprocess.run((sys.executable, "-B", "-c", invoke, __file__, rows, fault), capture_output=True, text=True,
                           timeout=90)
    assert child.returncode == 0, child.stdout + child.stderr
    assert f"H64 {rows} rejected a replayed live {fault}" in child.stdout


def _cold_fault(boundary, bad, row):
    from providerone.families.deepseek_v4.cuda.kernels.mu_packed import RING
    from providerone.families.deepseek_v4.cuda.kernels.quant_rope import rope_table
    from providerone.families.deepseek_v4.cuda.target import Step, Target

    tokens, row = 9, int(row)
    rows = torch.zeros((tokens, 512), device="cuda", dtype=torch.float16)
    query = torch.zeros((tokens, 8 * 512), device="cuda", dtype=torch.float16)
    sink = torch.zeros(8, device="cuda", dtype=torch.float32)
    live = torch.ones(tokens, device="cuda", dtype=torch.bool)
    request = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    page_table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    step = Step(ids=request.long(), positions=torch.arange(tokens, device="cuda"), valid=live, token_req=request,
                qsl=torch.tensor([0, tokens], device="cuda", dtype=torch.int32), qsl_cpu=[0, tokens], num_reqs=1,
                req_slot=request[:1], block_table=page_table, prefill=[(0, 0, tokens, tokens - 1)], decode_index=None)
    target = Target.__new__(Target)
    target.rotor_cache = RotorCache("cuda")
    target.pool = SimpleNamespace(rings=[torch.zeros((2, RING, 528), device="cuda", dtype=torch.uint8)])
    target.native_hc, target.c = False, SimpleNamespace(sum_half=lambda value: value)
    target._norm = lambda value, _weight: value
    target._linear = lambda value, weight: weight if weight is query else value
    layer = SimpleNamespace(index=0, qa_kv=lambda value: (value, rows), q_norm=None, kv_norm=None,
                            wq_b=query, sink=sink, ratio=0, wo_a=None, wo_b=None)
    shared = {"rotor_valid": live, "rotor_cold_legacy": {
        "ring": torch.empty((1, RING, 512), device="cuda", dtype=torch.float16), "table": page_table}}
    rope = rope_table(tokens, device="cuda")
    poisoned = False

    def read_attention(q, *_args, **_kwargs):
        if poisoned and boundary == "query":
            torch.cuda.synchronize()
            raise AssertionError("nonfinite query reached the attention reader")
        if poisoned and boundary == "output":
            output = torch.zeros_like(q)
            output[row, 7, 511] = float(bad)
            return output
        return torch.zeros_like(q)

    target._attend = read_attention
    result = target.attention(layer, rows, step, rope, shared)
    torch.cuda.synchronize()
    assert torch.count_nonzero(result) == 0
    poisoned = True
    if boundary == "query":
        query[row, 0] = float(bad)
    try:
        target.attention(layer, rows, step, rope, shared)
        torch.cuda.synchronize()
    except RuntimeError as error:
        assert any(mark in str(error).lower() for mark in ("launch failure", "device-side assert")), error
        print(f"cold {boundary} assertion trapped")
    else:
        raise AssertionError(f"nonfinite cold attention {boundary} completed")


@pytest.mark.parametrize("row", ["0", "8"])
@pytest.mark.parametrize("bad", ["nan", "inf"])
@pytest.mark.parametrize("boundary", ["query", "output"])
def test_rotorquant_cold_attention_traps_nonfinite_operands(boundary, bad, row):
    """One value that is not finite, in the first or the last row, fails a cold prompt by a device-side assertion."""
    invoke = "import runpy, sys; runpy.run_path(sys.argv[1])['_cold_fault'](*sys.argv[2:])"
    child = subprocess.run((sys.executable, "-B", "-c", invoke, __file__, boundary, bad, row),
                           capture_output=True, text=True, timeout=90)
    assert child.returncode == 0, child.stdout + child.stderr
    assert f"cold {boundary} assertion trapped" in child.stdout
    assert f"finite attention {boundary}" in child.stderr               # the message names the operand
