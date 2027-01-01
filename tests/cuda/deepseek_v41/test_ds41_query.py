"""ds41_query (one launch from the attention's input rows to the scores' operands) against FP64 arithmetic, the launches
it replaces, itself on fewer rows and in graphs. ``python test_ds41_query.py OUTPUT.json`` times it beside those launches."""

import json
import statistics
import sys

import pytest
import torch
from ds41_planes import planes, weights

from providerone.cuda.sm70 import ds41_dense as dense
from providerone.cuda.sm70 import ds41_query

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
EPS = 1e-6
STARTS = (0, 127, 16_380, 999_000)


def layer(fmt, seed=0, scratch=None, rows=dense.Q8, index=False):
    """(qa_kv, wq_b, q_norm, kv_norm), the projections in formats ``rows`` and ``fmt``; with ``index`` also (index query
    projection, head weights)."""
    scratch = scratch or dense.Scratch("cuda", 0)
    qa_kv = dense.Group([planes(rows, n, 5120, seed + 90 + n) for n in (1280, 512)], scratch)
    wq_b = dense.Group([planes(fmt, 4096, 1280, seed)], scratch)
    g = torch.Generator(device="cuda").manual_seed(seed + 50)
    q_norm = 0.3 + 2.5 * torch.rand(1280, generator=g, device="cuda")
    kv_norm = 0.2 + torch.rand(512, generator=g, device="cuda")
    if not index:
        return qa_kv, wq_b, q_norm, kv_norm
    matrix = lambda n, k, scale: (scale * torch.randn(n, k, generator=g, device="cuda")).half()
    return qa_kv, wq_b, q_norm, kv_norm, (matrix(512, 1280, 0.03), matrix(4, 5120, 0.02))


def inputs(rows, seed, start=127):
    g = torch.Generator(device="cuda").manual_seed(seed)
    normal = lambda *s: torch.randn(*s, generator=g, device="cuda")
    x = normal(rows, 5120) * torch.exp(normal(5120)) * torch.exp(normal(rows, 1))
    x[:, ::211] *= 30
    return x.half(), start + torch.arange(rows, device="cuda"), torch.ones(rows, dtype=torch.bool, device="cuda")


def table():
    from providerone.families.deepseek_v4.cuda.kernels.quant_rope import rope_table
    return rope_table(device="cuda")


class Rows(ds41_query.QueryRows):
    """The launch with the RoPE values that a frame computes once, from the table."""

    def __call__(self, x, positions, rope, valid, **options):
        return super().__call__(x, positions, ds41_query.rope_rows(positions, (rope, rope))[1], valid, **options)


def test_a_frames_rope_values_are_the_tables_and_past_it_those_of_the_fp32_angle():
    from providerone.families.deepseek_v4.cuda.kernels.quant_rope import rope_table
    from providerone.families.deepseek_v4.cuda.kernels import rotor_rope

    tables = rope_table(device="cuda"), rope_table(4096, compressed=True, device="cuda")
    places = torch.tensor([0, 1, 4095, 4096, 16_383, 16_384, 105_615, 105_616, 270_001, 700_003, 1_048_575], device="cuda")
    for rows in (1, 3, 4, 5, 6, 11, 40, 64):
        positions = places[torch.arange(rows, device="cuda") % len(places)]
        out = ds41_query.rope_rows(positions, tables)
        for table, got in zip(tables, out):
            want = torch.empty(rows, 64, dtype=torch.float32, device="cuda")
            rotor_rope._rope_cs[(1,)](positions, table, want, table.shape[0] - 1, rows, BLOCK=128, num_warps=4,
                                      enable_fp_fusion=False)
            assert torch.equal(got, want)
            angle = positions.float()[:, None] * table[-1, :32]
            assert (got.double() - torch.cat((angle.double().cos(), angle.double().sin()), 1)).abs().max() < 3e-7


def status():
    return torch.tensor([0, -2], dtype=torch.int32, device="cuda")


def separate(qa_kv, wq_b, q_norm, kv_norm, x, positions, rope, valid, latch=None):
    """The separate launches: wq_a and wkv, RMS, wq_b, RoPE + basis, RMS, RoPE, packing."""
    from providerone.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from providerone.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope
    from providerone.families.deepseek_v4.cuda.kernels.rotor_rope import rope_rotate

    latch, rows = status() if latch is None else latch, x.shape[0]
    low, kv = qa_kv(x)
    query, = wq_b(rms_norm(low, q_norm, EPS))
    query = rope_rotate(query.view(rows, 8, 512), positions, rope, valid, status=latch, layer=3)
    window = apply_rope(rms_norm(kv, kv_norm, EPS), positions, rope)
    return query, ds41_query.pack_window(window, valid, status=latch, layer=3)


def basis(x):
    """The H64 basis in FP64, from its quaternion stages."""
    for low in (1, 4, 16):
        a, b, c, d = x.reshape(*x.shape[:-1], -1, 4, low).unbind(-2)
        x = (torch.stack((a - b - c - d, a + b - c + d, a + b + c - d, a - b + c + d), -2) * 0.5).reshape(x.shape)
    return x


def roped(x, positions, rope):
    """RoPE of the last 64 of 512 values in FP64, with the table's angles."""
    length, out = rope.shape[0] - 1, x.clone()
    inside = positions < length
    at = torch.where(inside, positions, 0)
    angle = positions.double()[:, None] * rope[length, :32].double()
    c = torch.where(inside[:, None], rope[at, :32].double(), angle.float().cos().double())
    s = torch.where(inside[:, None], rope[at, 32:].double(), angle.float().sin().double())
    while c.ndim < x.ndim:
        c, s = c[:, None], s[:, None]
    e, o = x[..., 448::2], x[..., 449::2]
    out[..., 448::2], out[..., 449::2] = e * c - o * s, e * s + o * c
    return out


def exact(parts, x, positions, rope):
    qa_kv, wq_b, q_norm, kv_norm = parts
    (into_low, into_kv), (weight,) = weights(qa_kv), weights(wq_b)
    low, kv = x.double() @ into_low, x.double() @ into_kv
    normed = lambda x, w: x.double() / (x.double().square().mean(1, keepdim=True) + EPS).sqrt() * w.double()
    query = (normed(low, q_norm) @ weight).view(-1, 8, 512)
    return basis(roped(query, positions, rope)), roped(normed(kv, kv_norm), positions, rope)


def decoded(packed):
    """The packed rows' values before the basis' inverse, FP64 [rows, 512]."""
    scales = packed[:, 512:].contiguous().view(torch.float16).double()
    return packed[:, :512].view(torch.int8).double() * scales.repeat_interleave(64, 1)


def off(got, want):
    return ((got.double() - want).square().sum() / want.square().sum()).item()


@pytest.mark.parametrize("fmt,rows_fmt", [(dense.Q8, dense.Q5K), (dense.Q5K, dense.Q8)], ids=["q5k-q8", "q8-q5k"])
@pytest.mark.parametrize("start", STARTS)
def test_rows_are_at_least_as_accurate_as_the_separate_launches(fmt, rows_fmt, start):
    parts, rope = layer(fmt, rows=rows_fmt), table()
    call = Rows(*parts, EPS)
    totals = torch.zeros(4, dtype=torch.float64)     # squared relative errors over the row counts, a row's weight alike
    for rows in (1, 6, 8, 13, 24, 40, 64):
        x, positions, valid = inputs(rows, rows + start, start)
        latch = status()
        query, window = call(x, positions, rope, valid, status=latch, layer=3)
        former_query, former_window = separate(*parts, x, positions, rope, valid)
        want, values = exact(parts, x, positions, rope)
        turned = basis(values)
        errors = torch.tensor([off(query, want), off(former_query, want), off(decoded(window), turned),
                               off(decoded(former_window), turned)], dtype=torch.float64)
        totals += rows * errors
        print(f"rows {rows} start {start}: query {errors[0].sqrt():.2e} (separate {errors[1].sqrt():.2e}), "
              f"window {errors[2].sqrt():.6f} (separate {errors[3].sqrt():.6f})")
        assert latch.tolist() == [0, -2]
        # The separate launches round the row to FP16 twice before its codes: an eighth of the scales move by an FP16 step,
        # and with one 2 to 4% of its codes by one.
        same = (window == former_window).float().mean().item()
        assert same > 0.95, same
        steps = window[:, :512].view(torch.int8).int() - former_window[:, :512].view(torch.int8).int()
        assert steps.abs().max() <= 1
    # One row's rounding errors are a sample: codes that go either way move the window's error by about 1e-4 of itself.
    assert totals[0] <= totals[1] and totals[2] <= totals[3] * (1 + 1e-3)


def codec(values):
    """The packed rows [n, 528] of FP32 ``values`` [n, 512], in FP32 arithmetic on the CPU."""
    x = values.cpu().view(-1, 64) * 0.125
    for low in (1, 4, 16):
        a, b, c, d = x.reshape(len(x), -1, 4, low).unbind(2)
        x = torch.stack((a - b - c - d, a + b - c + d, a + b + c - d, a - b + c + d), 2).reshape(len(x), 64)
    least = x.abs().amax(1, keepdim=True) / 127
    scale = least.half()
    scale = torch.where(scale.float() < least, torch.nextafter(scale, torch.tensor(float("inf"), dtype=torch.float16)), scale)
    codes = (x / torch.where(scale > 0, scale.float(), 1.0)).round()
    assert codes.abs().max() <= 127
    return torch.cat((codes.to(torch.int8).view(torch.uint8).view(-1, 512), scale.view(-1, 8).view(torch.uint8)), 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_a_packed_window_row_has_the_codecs_bits_and_accuracy(dtype):
    g = torch.Generator(device="cuda").manual_seed(17)
    rows = torch.randn(4096, 512, generator=g, device="cuda", dtype=torch.float32)
    noise = lambda x, packed: off(decoded(packed), basis(x.double().view(-1, 8, 64)).view(-1, 512))
    pack = lambda x, valid, latch: ds41_query.pack_window(x, valid, status=latch, layer=0)
    latch, valid = status(), torch.ones(4096, dtype=torch.bool, device="cuda")
    x = rows.to(dtype)
    packed = pack(x, valid, latch)
    assert packed.shape == (4096, 528) and torch.equal(packed.cpu(), codec(x.float()))
    error = noise(x, packed)
    print(f"{dtype}: noise power {error:.3e} of the row's")
    assert 3.3e-5 < error < 3.8e-5                          # E[max^2] / (12 * 127^2); of 4-bit rows 8.9e-3
    # rows from FP16's subnormals to near its largest value, unlike values and half groups of zeros
    size = torch.logspace(-7.5, 4.5, 4096, device="cuda")[:, None]
    x = (rows * torch.exp(torch.randn(4096, 512, generator=g, device="cuda"))).view(-1, 8, 64)
    x = x / x.abs().amax(2, keepdim=True)
    x[::3, 2], x[::5, 7] = 0.0, -0.0
    x = (x.view(-1, 512) * size).to(dtype)
    packed = pack(x, valid, latch)
    assert torch.equal(packed.cpu(), codec(x.float())) and noise(x[2048:], packed[2048:]) < 1e-4
    assert not packed[::3, 128:192].any() and not packed[::3, 516:518].any()
    # rows that are not live are not read, and hold zeros
    live = torch.arange(4096, device="cuda") % 3 != 1
    x[~live] = float("nan")
    masked = pack(x, live, latch)
    assert torch.equal(masked[live], packed[live]) and not masked[~live].any() and latch.tolist() == [0, -2]


def kept_kv(call, rows):
    """FP16 [rows, 512]: the kv of the last launch, from the lines of its mailbox (ds41_query_launch.h, eight_at)."""
    box = call.shares.box                       # both parities' lines, the compressor's, the last generation and an abort flag
    lines = box[:2 * 64 * 32 * 16].view(torch.float16).view(2, 64, 4, 8, 8, 8)[box[-2].item() % 2, :rows]
    eights = lines[:, :, :, :7].reshape(rows, 4, 56, 8)         # a share's: 40 of low, 16 of kv
    return eights[:, :, 40:].reshape(rows, 512)


def rms_factors(rows):
    """FP32 [n, 1]: 1 / rms of FP16 ``rows`` [n, 512] in the launch's order (ds41_row_ops.cuh, rms_factor): each of 32 lanes adds
    the squares, which FP32 holds, of two eights of values in turn, then the lanes' sums are added by halves."""
    squares = rows.float().square().view(-1, 2, 32, 8).transpose(1, 2).reshape(-1, 32, 16)
    total = torch.zeros_like(squares[:, :, 0])
    for k in range(16):
        total = total + squares[:, :, k]
    while total.shape[1] > 1:
        total = sum(total.chunk(2, 1))
    return (total / 512 + EPS).rsqrt()


@pytest.mark.parametrize("start", STARTS)
def test_both_writers_of_a_window_row_give_its_bits(start):
    """The launch's window rows against ``pack_window`` of the FP32 values that the launch itself packs: its mailbox still
    holds the FP16 products. The RoPE of position 0 is the identity."""
    parts, rope = layer(dense.Q5K, 21), table()
    call = Rows(*parts, EPS)
    for rows in (1, 6, 8, 9, 24, 64):
        x, positions, valid = inputs(rows, rows + start, start)
        turned = call(x, positions, rope, valid, status=status(), layer=0)[1]
        plain = call(x, torch.zeros_like(positions), rope, valid, status=status(), layer=0)[1]
        kv = kept_kv(call, rows)
        values = kv.float() * rms_factors(kv) * parts[3]
        packed = ds41_query.pack_window(values, valid, status=status(), layer=0)
        assert torch.equal(packed, plain)
        assert torch.equal(packed[:, :448], turned[:, :448]) and torch.equal(packed[:, 512:526], turned[:, 512:526])


def test_a_row_does_not_depend_on_its_batch_and_dead_rows_are_zero():
    rope, call = table(), Rows(*layer(dense.Q5K, 3), EPS)
    x, positions, valid = inputs(64, 5)
    query, window = call(x, positions, rope, valid, status=status(), layer=0)
    for first, rows in ((0, 1), (7, 6), (30, 16), (3, 33), (20, 44)):
        cut = slice(first, first + rows)
        some, packed = call(x[cut].clone(), positions[cut].clone(), rope, valid[cut].clone(), status=status(), layer=0)
        assert torch.equal(some, query[cut]) and torch.equal(packed, window[cut])
    dead = torch.arange(64, device="cuda") % 3 == 1
    x[dead] = float("nan")
    latch = status()
    masked, packed = call(x, positions, rope, ~dead, status=latch, layer=0)
    zero, nothing = call(torch.zeros_like(x), positions, rope, valid, status=latch, layer=0)
    assert torch.equal(masked[~dead], query[~dead]) and torch.equal(packed[~dead], window[~dead])
    assert torch.equal(masked[dead], zero[dead]) and torch.equal(packed[dead], nothing[dead]) and not masked[dead].any()
    assert latch.tolist() == [0, -2]


def separate_index(q_norm, index, low, x, positions, rope):
    """The launches an indexer layer's operands took: RMS, projection, RoPE + FP4, head weights."""
    from providerone.families.deepseek_v4.cuda.kernels.index_shard import head_weights, query_buffer
    from providerone.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from providerone.families.deepseek_v4.cuda.kernels.rope_qdq import rope_qdq

    packed, query, heads = query_buffer(x.shape[0], 4, x.device)
    rope_qdq((rms_norm(low, q_norm, EPS) @ index[0].t()).view(-1, 4, 128), positions, rope, fp4=True, group=32, out=query)
    head_weights(x, index[1], out=heads)
    return packed


def exact_index(parts, x, positions, rope):
    """The index query before FP4 [rows, 4, 128] and the head weights [rows, 4], in FP64."""
    low = x.double() @ weights(parts[0])[0]
    low = low / (low.square().mean(1, keepdim=True) + EPS).sqrt() * parts[2].double()
    query = torch.nn.functional.pad((low @ parts[4][0].double().t()).view(-1, 4, 128), (384, 0))
    return roped(query, positions, rope)[..., 384:], x.double() @ parts[4][1].double().t() / 64


def fp4(x):
    """quant_rope's FP4 of FP64 values by groups of 32, and each value's distance to the nearest boundary of its level,
    relative to the group's scale."""
    groups = x.unflatten(-1, (-1, 32))
    scale = torch.exp2((groups.abs().amax(-1, keepdim=True) / 6).log2().ceil())
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64, device=x.device)
    edges = (levels[1:] + levels[:-1]) / 2
    a = groups.abs() / scale
    value = levels[torch.bucketize(a, edges)] * scale * groups.sign()
    return value.flatten(-2), (a[..., None] - edges).abs().amin(-1).flatten(-2), scale


@pytest.mark.parametrize("start", STARTS)
def test_an_indexer_layers_operands(start):
    parts, rope = layer(dense.Q5K, 11, index=True), table()
    call = Rows(*parts[:4], EPS, parts[4])
    plain = Rows(*parts[:4], EPS)
    wrong = torch.zeros(2, dtype=torch.long)
    for rows in (1, 6, 8, 13, 24, 40, 64):
        x, positions, valid = inputs(rows, rows + start, start)
        latch, packed = status(), torch.full((rows, 516), float("nan"), dtype=torch.float16, device="cuda")
        query, window = call(x, positions, rope, valid, status=latch, layer=3, index=packed)
        same = plain(x, positions, rope, valid, status=latch, layer=3)
        assert torch.equal(query, same[0]) and torch.equal(window, same[1]) and latch.tolist() == [0, -2]
        want, heads = exact_index(parts, x, positions, rope)
        former = separate_index(parts[2], parts[4], parts[0](x)[0], x, positions, rope)
        value, distance, scale = fp4(want)
        clear = distance > 5e-3                     # farther from a boundary than the projections' rounding
        assert clear.float().mean() > 0.9
        for i, got in enumerate((packed, former)):
            miss = got[:, :512].view(rows, 4, 128).double() != value
            wrong[i] += miss.sum().item()
            if i == 0:
                largest = want.unflatten(-1, (-1, 32)).abs().amax(-1, keepdim=True) / 6 / scale
                sure = ((largest < 1 - 1e-3) & (largest > 0.5 + 1e-3)).expand(-1, -1, -1, 32).flatten(-2)
                assert not (miss & clear & sure).any()
        reach = (x.double().abs() @ parts[4][1].double().abs().t()) / 64
        assert ((packed[:, 512:].double() - heads).abs() <= heads.abs() * 2 ** -10 + reach * 2 ** -20 + 2 ** -24).all()
        for first, some in ((0, 1), (rows // 2, rows - rows // 2)):
            cut, part = slice(first, first + some), torch.empty(some, 516, dtype=torch.float16, device="cuda")
            call(x[cut].clone(), positions[cut].clone(), rope, valid[cut].clone(), status=latch, layer=3, index=part)
            assert torch.equal(part, packed[cut])
        dead = torch.arange(rows, device="cuda") % 3 == 1
        x[dead] = float("nan")
        masked = torch.empty_like(packed)
        call(x, positions, rope, ~dead, status=latch, layer=3, index=masked)
        assert torch.equal(masked[~dead], packed[~dead]) and not masked[dead].any() and latch.tolist() == [0, -2]
    print(f"start {start}: values off the exact FP4 level: {wrong[0]}, separate launches {wrong[1]}")
    assert wrong[0] <= wrong[1] + 2 * wrong[1].double().sqrt()      # counts of rare events


def test_large_and_small_rows_stay_finite():
    parts, rope = layer(dense.Q8, 9), table()
    call = Rows(*parts, EPS)
    x, positions, valid = inputs(4, 8)
    # neither a row's inputs nor its FP16 products may overflow
    largest = torch.cat([x.double(), *(x.double() @ w for w in weights(parts[0]))], 1).abs().amax(1, keepdim=True)
    x = (x.double() / largest * torch.tensor([65000.0, 100.0, 1.0, 0.05], device="cuda")[:, None]).half()
    assert x.isfinite().all()
    latch = status()
    query, window = call(x, positions, rope, valid, status=latch, layer=0)
    want, values = exact(parts, x, positions, rope)
    assert latch.tolist() == [0, -2]
    for row in range(4):
        assert off(query[row], want[row]) < 2e-3
        assert off(decoded(window)[row], basis(values)[row]) < 1e-3


def test_graph_replays_with_new_rows_into_a_given_window():
    rope, call = table(), Rows(*layer(dense.Q8, 4), EPS)
    x, positions, valid = inputs(6, 1)
    kept, latch = torch.zeros(6, 528, dtype=torch.uint8, device="cuda"), status()
    call(x, positions, rope, valid, status=latch, layer=0, window=kept)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        query, _ = call(x, positions, rope, valid, status=latch, layer=0, window=kept)
    for seed in range(20):
        fresh = inputs(6, seed, 1000 * seed)
        for t, v in zip((x, positions, valid), fresh):
            t.copy_(v)
        graph.replay()
        got = query.clone(), kept.clone()
        want = call(*fresh[:2], rope, fresh[2], status=latch, layer=0)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_live_rows_reach_their_ring_across_its_wrap_and_never_the_scratch_slot():
    rope, call, latch, scratch = table(), Rows(*layer(dense.Q5K, 6), EPS), status(), 5
    x, positions, valid = inputs(8, 2)
    ring = torch.randint(0, 256, (scratch + 1, 128, 528), dtype=torch.uint8, device="cuda")
    slots = torch.full((16,), scratch, dtype=torch.int32, device="cuda")     # a graph's slots are longer than its rows
    kept = ring.clone()
    window = call(x, positions, rope, valid, status=latch, layer=0, ring=(ring, slots))[1]
    assert torch.equal(ring, kept)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        window = call(x, positions, rope, valid, status=latch, layer=0, ring=(ring, slots))[1]
    for seed, (own, places) in enumerate((([0, 1, 2, 3, 4, 5, 5, 5], [127, 128, 16_383, 16_384, 0, 0, 0, 0]),
                                          ([5, 0, 1, 5, 2, 3, 4, 3], [0, 128, 129, 0, 65_535, 70_000, 1, 70_001]))):
        x.copy_(inputs(8, 40 + seed)[0])
        slots[:8].copy_(torch.tensor(own, dtype=torch.int32))
        positions.copy_(torch.tensor(places))
        valid.copy_(torch.arange(8) != 4)
        graph.replay()
        for row, (slot, place) in enumerate(zip(own, places)):
            if slot != scratch and row != 4:
                kept[slot, place % 128] = window[row]
        assert torch.equal(ring, kept)
    assert latch.tolist() == [0, -2]


def bench(path):
    """us per call in CUDA graphs of 40 layers' weights (as in decoding, no call finds its own in L2): the separate
    launches, one launch; an indexer layer's operands beside it by the launches they took ("+separate"), in it ("+one")."""
    calls, rope, found, scratch = 40, table(), [], dense.Scratch("cuda", 0)
    parts = [layer(dense.Q5K, i, scratch, index=True) for i in range(calls)]
    layers, index = [p[:4] for p in parts], [p[4] for p in parts]
    fused = [ds41_query.QueryRows(*parts, EPS, more) for parts, more in zip(layers, index)]
    for rows in (1, 3, 6, 8, 12, 16, 17, 24, 32, 40, 48, 64):
        x, positions, valid = inputs(rows, rows)
        latch, row, low = status(), {"rows": rows}, torch.randn(rows, 1280, device="cuda").half()
        packed = torch.empty(rows, 516, dtype=torch.float16, device="cuda")
        turns = ds41_query.rope_rows(positions, (rope, rope))[0]

        def beside(i):
            fused[i](x, positions, turns, valid, status=latch, layer=0)
            separate_index(layers[i][2], index[i], low, x, positions, rope)
        for name, fn in (("separate", lambda i: separate(*layers[i], x, positions, rope, valid, latch)),
                         ("one", lambda i: fused[i](x, positions, turns, valid, status=latch, layer=0)),
                         ("+separate", beside),
                         ("+one", lambda i: fused[i](x, positions, turns, valid, status=latch, layer=0, index=packed))):
            for i in range(2):
                fn(i)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(calls):
                    fn(i)
            times = []
            for _ in range(11):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b) * 1e3 / calls)
            row[name] = round(statistics.median(times), 2)
        print(json.dumps(row), flush=True)
        found.append(row)
    with open(path, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "us": found}, f, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
