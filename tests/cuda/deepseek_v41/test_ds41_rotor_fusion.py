"""One-launch H64 attention chains (kernels/rotor_rope.py, Speculation.backup_insert_ring) against the separate
kernels they replace, bit for bit.

On SM70 the references are the production kernels: Triton ``apply_rope`` / ``rope_qdq``, the native ``rotate_h64``,
and the former ``_ring_backup`` + ``_pk_ring_insert`` launches. Under ``TRITON_INTERPRET=1`` (CPU) ``rotate_h64`` is
replaced by an FP32 torch restatement of its CUDA expressions (``_basis``), which checks the Triton index plumbing
before a GPU run.

Adverse inputs: magnitudes 1e-5..3e2 per column, FP16 extremes (+-65504 in a sparse place, 2^-24, signed zeros,
all-zero groups and rows), NaN in rows the validity mask excludes, positions across the RoPE table end (16,384) up
to 1M, every row count of the decode band plus prompt-sized rows, strided attention outputs and validity masks,
ring wrap, padding and scratch rows, negative positions.
"""

import os
import subprocess
import sys

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import rotor_rope
from tensorfold.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope, rope_table
from tensorfold.families.deepseek_v4.cuda.kernels.rope_qdq import rope_qdq
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import jit, tl

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
GPU = not INTERPRET and torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)
pytestmark = pytest.mark.skipif(not (GPU or INTERPRET), reason="SM70 CUDA or the Triton interpreter required")
DEVICE = "cuda" if GPU else "cpu"
ROWS = (1, 6, 8, 16, 32, 64) if GPU else (1, 6)
STARTS = (0, 127, 16_380, 65_535, 999_000)


# ------------------------------------------------------------------------------------------------ references
def _basis(x, inverse):
    """CPU restatement of tf_rq4::rotate_component<11> on FP32 [..., 128]."""
    for low in ((16, 4, 1) if inverse else (1, 4, 16)):
        shape = x.shape
        a, b, c, d = x.reshape(*shape[:-1], 128 // (4 * low), 4, low).unbind(-2)
        if inverse:
            parts = (((a + b) + c) + d, ((-a + b) + c) - d, ((-a - b) + c) + d, ((-a + b) - c) + d)
        else:
            parts = (((a - b) - c) - d, ((a + b) - c) + d, ((a + b) + c) - d, ((a - b) + c) + d)
        x = (torch.stack(parts, -2) * 0.5).reshape(shape)
    return x


def _rotate(x, valid, inverse, status=None, layer=0):
    """rotate_h64 (FP16 [T, H, 512] -> FP16)."""
    if GPU:
        from tensorfold.cuda.sm70 import rotorquant_q4_native as native

        status = torch.tensor([0, -2], dtype=torch.int32, device=DEVICE) if status is None else status
        return native.rotate_h64(x, valid, torch.empty(x.shape, dtype=x.dtype, device=x.device), status=status,
                                 layer=layer, inverse=inverse)
    source = torch.where(valid[:, None, None], x.float(), 0.0)
    return _basis(source.reshape(*x.shape[:-1], 4, 128), inverse).reshape(x.shape).half()


# ------------------------------------------------------------------------------------------------ inputs
def _values(rows, heads, seed, top=2.5):
    generator = torch.Generator().manual_seed(seed)
    magnitudes = torch.logspace(-5, top, 512)
    x = torch.randn((rows, heads, 512), generator=generator) * magnitudes
    x[0, 0, 0:4] = torch.tensor([65504.0, -65504.0, 2.0**-24, -0.0])
    x[:, :, 128:192] = -0.0                      # a signed-zero half group
    x[:, :, 300] = 2.0**-24
    if rows > 2:
        x[2] = 0.0                               # an all-zero row
    return x.half().to(DEVICE)


def _holes(rows, values):
    valid = (torch.arange(rows) % 3 != 1) if rows > 1 else torch.ones(1, dtype=torch.bool)
    valid = valid.to(DEVICE)
    values[~valid] = float("nan")                # never read
    return valid


def _positions(rows, start):
    return (torch.arange(rows, dtype=torch.int64) + start).to(DEVICE)


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _status():
    return torch.tensor([0, -2], dtype=torch.int32, device=DEVICE)



# ------------------------------------------------------------------------------------------------ query / output
@pytest.mark.parametrize("rows", ROWS + ((300,) if GPU else ()))
@pytest.mark.parametrize("compressed", (False, True))
def test_rope_rotate_matches_rope_then_basis(rows, compressed):
    table = rope_table(16384, compressed=compressed, device=DEVICE)
    query = _values(rows, 8, 100 + rows)
    valid = _holes(rows, query)
    status = _status()
    strided = torch.stack((valid, ~valid), 1).reshape(-1)[::2]          # the same flags at stride 2
    for start in STARTS:
        positions = _positions(rows, start)
        for mask in (valid, strided):
            expected = _rotate(apply_rope(query, positions, table), mask, False)
            fused = rotor_rope.rope_rotate(query, positions, table, mask, status=status, layer=3)
            _same(fused, expected)
    assert status.tolist() == [0, -2]


@pytest.mark.parametrize("rows", ROWS + ((300,) if GPU else ()))
@pytest.mark.parametrize("compressed", (False, True))
def test_unrotate_rope_qdq_matches_basis_then_rope_qdq(rows, compressed):
    table = rope_table(16384, compressed=compressed, device=DEVICE)
    wide = _values(rows, 16, 200 + rows)
    valid = _holes(rows, wide)
    status = _status()
    for output in (wide[:, :8].contiguous(), wide[:, ::2]):          # contiguous and head-strided rows
        for start in STARTS:
            positions = _positions(rows, start)
            turned = _rotate(output, valid, True)
            expected = rope_qdq(turned, positions, table, inverse=True, group=32)
            fused = rotor_rope.rotate_rope_qdq(output, positions, table, valid, status=status, layer=5)
            _same(fused, expected)
    assert status.tolist() == [0, -2]


@pytest.mark.parametrize("groups,warps", ((1, 1), (1, 2), (1, 4), (2, 1), (4, 2), (8, 4), (16, 8), (32, 4)))
def test_launch_shapes_keep_the_bits(groups, warps, monkeypatch):
    """Warps (rotor_rope.WARPS, one-group kernels) and groups per program x warps (rotor_rope.GROUPS, the [G, 128]
    prompt kernels, here from 6 rows) change no bit."""
    monkeypatch.setattr(rotor_rope, "WARPS", {"query": (warps, warps), "output": (warps, warps)})
    monkeypatch.setattr(rotor_rope, "GROUPS", {"query": (groups, warps), "output": (groups, warps)})
    monkeypatch.setattr(rotor_rope, "GROUPED_ROWS", 6 if groups > 1 else 1 << 30)
    table = rope_table(16384, device=DEVICE)
    status = _status()
    for rows in (ROWS[1], ROWS[-1]):
        values = _values(rows, 8, 600 + rows)
        valid = _holes(rows, values)
        positions = _positions(rows, 16_380)
        _same(rotor_rope.rope_rotate(values, positions, table, valid, status=status, layer=0),
              _rotate(apply_rope(values, positions, table), valid, False))
        _same(rotor_rope.rotate_rope_qdq(values, positions, table, valid, status=status, layer=0),
              rope_qdq(_rotate(values, valid, True), positions, table, inverse=True, group=32))
    assert status.tolist() == [0, -2]


# ------------------------------------------------------------------------------------------------ verify ring
@jit
def _former_ring_backup(ring, backup, saved, positions, valid, token_req, qsl, req_slot, S: tl.constexpr,
                        REQUESTS: tl.constexpr, K: tl.constexpr, RING_ROWS: tl.constexpr, ROW_WORDS: tl.constexpr,
                        BLOCK: tl.constexpr, RECORD_POSITIONS: tl.constexpr):
    """speculation._ring_backup as of 032c86d9, verbatim (the oracle of the fused launch)."""
    t = tl.program_id(0)
    r = tl.load(token_req + t).to(tl.int64)
    request = (r >= 0) & (r < REQUESTS)
    start = tl.load(qsl + r, request, 0).to(tl.int64)
    slot = tl.load(req_slot + r, request, -1).to(tl.int64)
    position = tl.load(positions + t).to(tl.int64)
    j = t - start
    owned = request & (slot >= 0) & (slot < S) & (j >= 0) & (j < K)
    live = owned & (position >= 0) & tl.load(valid + t)
    if RECORD_POSITIONS:
        tl.store(saved + slot * K + j, tl.where(live, position, -1), owned)
    col = tl.arange(0, BLOCK)
    copy = live & (col < ROW_WORDS)
    data = tl.load(ring + (slot * RING_ROWS + position % RING_ROWS) * ROW_WORDS + col, copy, 0)
    tl.store(backup + (slot * K + j) * ROW_WORDS + col, data, copy)


@pytest.mark.parametrize("words", (68, 256), ids=("h64", "fp16"))
@pytest.mark.parametrize("layer", (0, 3))
def test_backup_insert_ring_matches_backup_then_insert(words, layer):
    from tensorfold.families.deepseek_v4.cuda.kernels import mu_packed as pk
    from tensorfold.families.deepseek_v4.cuda.speculation import MAX_ROWS, _ring_backup_insert

    slots, ring_rows = 4, pk.RING
    block = 1 << (words - 1).bit_length()
    generator = torch.Generator().manual_seed(500 + words + layer)
    # (slot, first position, rows): wrap inside a block, a full block, a scratch request, a negative position.
    requests = [(0, 126, 6), (2, 255, 4), (1, 0, MAX_ROWS), (slots, 0, 3), (3, -1, 2)]
    positions, token_req, qsl, req_slot = [], [], [0], []
    for index, (slot, first, count) in enumerate(requests):
        positions += range(first, first + count)
        token_req += [index] * count
        qsl.append(qsl[-1] + count)
        req_slot.append(slot)
    positions += [5, 6]                        # padding rows
    token_req += [-1, -1]
    tokens = len(positions)

    def tensor(values, dtype):
        return torch.tensor(values, dtype=dtype).to(DEVICE)

    positions, token_req = tensor(positions, torch.int64), tensor(token_req, torch.int32)
    qsl, req_slot = tensor(qsl, torch.int32), tensor(req_slot + [slots] * 4, torch.int32)
    valid = tensor([i % 7 != 4 for i in range(tokens)], torch.bool)
    insert_valid = tensor([i % 5 != 2 for i in range(tokens)], torch.bool)
    ring = torch.randint(-2**31, 2**31 - 1, (slots + 1, ring_rows, words), generator=generator, dtype=torch.int32)
    backup = torch.randint(-2**31, 2**31 - 1, (slots + 1, MAX_ROWS, words), generator=generator, dtype=torch.int32)
    saved = torch.randint(-5, 300, (slots + 1, MAX_ROWS), generator=generator, dtype=torch.int64)
    values = torch.randint(-2**31, 2**31 - 1, (tokens, words), generator=generator, dtype=torch.int32)
    ring, backup, saved, values = (t.to(DEVICE) for t in (ring, backup, saved, values))
    expected = [t.clone() for t in (ring, backup, saved)]
    constants = {"S": slots, "REQUESTS": len(requests), "K": MAX_ROWS, "RING_ROWS": ring_rows, "ROW_WORDS": words,
                 "BLOCK": block, "RECORD_POSITIONS": layer == 0}
    _former_ring_backup[(tokens,)](expected[0], expected[1], expected[2], positions, valid, token_req, qsl,
                                   req_slot, **constants)
    if words == 68:
        payload, width = values.view(torch.uint8), 272
        expected_ring = expected[0].view(torch.uint8)
    else:
        payload, width = values.view(torch.float16), 512
        expected_ring = expected[0].view(torch.float16)
    pk.insert_ring(expected_ring.view(slots + 1, ring_rows, width), payload, positions, insert_valid, token_req,
                   qsl, req_slot)
    _ring_backup_insert[(tokens,)](ring, backup, saved, values, positions, valid, insert_valid, token_req, qsl,
                                   req_slot, **constants)
    for actual, want in zip((ring, backup, saved), expected, strict=True):
        assert torch.equal(actual, want)


# ------------------------------------------------------------------------------------------------ graph replay
@pytest.mark.skipif(not GPU, reason="CUDA graphs")
def test_fused_chains_replay_in_a_graph_with_new_rows_positions_and_slots():
    from tensorfold.families.deepseek_v4.cuda.rotor_cache import RotorCache

    rows, scratch = 8, 9
    generator = torch.Generator(device=DEVICE).manual_seed(77)
    owner = RotorCache(DEVICE)
    table = rope_table(16384, device=DEVICE)
    query = torch.zeros((rows, 8, 512), dtype=torch.float16, device=DEVICE)
    output = torch.zeros((rows, 8, 512), dtype=torch.float16, device=DEVICE)
    positions = torch.zeros(rows, dtype=torch.int64, device=DEVICE)
    slots = torch.full((rows,), scratch, dtype=torch.int32, device=DEVICE)
    valid = torch.zeros(rows, dtype=torch.bool, device=DEVICE)

    def forward():
        return (owner.rope_rotate(query, positions, table, valid, 4),
                owner.unrotate_rope_qdq(output, positions, table, valid, 4))

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    for epoch, start in enumerate((5, 16_380, 700_000)):
        query.copy_(torch.randn(query.shape, device=DEVICE, generator=generator) * 30)
        output.copy_(torch.randn(output.shape, device=DEVICE, generator=generator) * 30)
        positions.copy_(_positions(rows, start) * (epoch + 1))
        slots.copy_(torch.tensor([(r + epoch) % scratch if r != 3 else scratch for r in range(rows)],
                                 dtype=torch.int32))
        valid.copy_(slots < scratch)
        query[~valid] = float("nan")
        output[~valid] = float("nan")
        expected = (_rotate(apply_rope(query, positions, table), valid, False),
                    rope_qdq(_rotate(output, valid, True), positions, table, inverse=True, group=32))
        graph.replay()
        for actual, want in zip(captured, expected, strict=True):
            _same(actual, want)
    assert owner.status.tolist() == [0, -2]


# ------------------------------------------------------------------------------------------------ errors
def _fault(kind):
    from tensorfold.families.deepseek_v4.cuda.rotor_cache import RotorCache

    owner = RotorCache("cuda")
    table = rope_table(16384, device="cuda")
    positions = torch.tensor([3, 4], dtype=torch.int64, device="cuda")
    valid = torch.tensor([True, False], device="cuda")
    query = torch.ones((2, 8, 512), dtype=torch.float16, device="cuda")
    output = torch.ones((2, 8, 512), dtype=torch.float16, device="cuda")
    if kind == "query":
        query[1, 2, 7] = float("nan")
        run = lambda: owner.rope_rotate(query, positions, table, valid, 6)
    else:
        # A column of the forward basis at +-65504 inverts to a finite value beyond FP16.
        unit = torch.zeros((1, 1, 128), dtype=torch.float16, device="cuda")
        unit[0, 0, 0] = 1
        column = rotor_rope.rope_rotate(unit.expand(1, 1, 128).repeat(1, 1, 4).contiguous(),
                                        positions[:1], table, valid[:1], status=owner.status, layer=0)[0, 0, :128]
        output[1, 5, :128] = torch.where(column < 0, -65504.0, 65504.0)
        run = lambda: owner.unrotate_rope_qdq(output, positions, table, valid, 6)
    run()
    torch.cuda.synchronize()
    assert owner.status.tolist() == [0, -2]
    valid[1] = True
    try:
        run()
        torch.cuda.synchronize()
    except RuntimeError as error:
        assert any(reason in str(error).lower() for reason in
                   ("illegal instruction", "launch failure", "device-side assert")), error
        print(f"fused H64 chain rejected a live {kind} fault", flush=True)
    else:
        raise AssertionError(f"fused H64 chain completed after a live {kind} fault")


@pytest.mark.skipif(not GPU, reason="device trap")
@pytest.mark.parametrize("kind", ["query", "output"])
def test_fused_chains_trap_on_live_faults_only(kind):
    invoke = "import runpy, sys; runpy.run_path(sys.argv[1])['_fault'](sys.argv[2])"
    child = subprocess.run((sys.executable, "-B", "-c", invoke, __file__, kind), check=False, capture_output=True,
                           text=True, timeout=120)
    assert child.returncode == 0, child.stdout + child.stderr
    assert f"fused H64 chain rejected a live {kind} fault" in child.stdout
