"""ds41_dense's GEMM band on the CPU (the restore kernel replaced by a copy of known FP16 weights): the restore chunk
borrowed from another owner's storage (the head of a prompt's scratch), its bounded row chunks, products whose K is split,
and ``Group.gemm`` into the caller's outputs."""

import pytest

torch = pytest.importorskip("torch")

from providerone.cuda.sm70 import ds41_dense as dense


def _member(weight):
    """Q8_0 planes of ``weight``'s shape whose restore writes ``weight``'s rows (the kernel's FP16 decode)."""
    planes = dense.Planes(dense.Q8, weight.shape[0], weight.shape[1], "cpu")
    calls = []

    def restore(out, tile0=0):
        calls.append((out.data_ptr(), out.shape[0], tile0))
        return out.copy_(weight[32 * tile0:32 * tile0 + out.shape[0]])

    planes.restore = restore
    planes.calls = calls
    return planes


def _ints(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=g).half()      # every product and sum exact in FP16 and FP32


def test_gemm_band_without_a_restore_chunk_refuses():
    scratch = dense.Scratch("cpu", restore_bytes=0)
    group = dense.Group([_member(_ints(64, 256, seed=1))], scratch)
    x = _ints(dense.ROWS_BAND + 1, 256, seed=2)
    with pytest.raises(RuntimeError, match="no restore chunk"):
        group(x)


@pytest.mark.parametrize("bad", [
    lambda n: torch.zeros(n, dtype=torch.int16),                       # not bytes
    lambda n: torch.zeros(n - 2, dtype=torch.uint8),                   # too small
    lambda n: torch.zeros(2, n // 2, dtype=torch.uint8),               # not flat
    lambda n: torch.zeros(2 * n, dtype=torch.uint8)[::2],              # not contiguous
    lambda n: torch.zeros(n + 16, dtype=torch.uint8)[1:],              # not 16-byte aligned
    lambda n: torch.zeros(n, dtype=torch.uint8, device="meta"),        # another device
])
def test_borrow_restore_checks_the_lent_storage(monkeypatch, bad):
    monkeypatch.setattr(dense, "RESTORE_BYTES", 1 << 16)
    scratch = dense.Scratch("cpu", restore_bytes=0)
    with pytest.raises(ValueError, match="borrowed dmv13 restore chunk"):
        scratch.borrow_restore(bad(1 << 16))


def test_borrowed_chunk_is_the_lenders_head_and_serves_chunked_gemms(monkeypatch):
    chunk_bytes = 64 * 256 * 2                       # 64 weight rows of k = 256 per chunk
    monkeypatch.setattr(dense, "RESTORE_BYTES", chunk_bytes)
    bank = torch.full((chunk_bytes + 4096,), 0xA5, dtype=torch.uint8)
    scratch = dense.Scratch("cpu", restore_bytes=0)
    scratch.borrow_restore(bank)
    assert scratch.restore.dtype == torch.float16 and scratch.restore.numel() == chunk_bytes // 2
    assert scratch.restore.data_ptr() == bank.data_ptr()          # a view: no allocation of its own
    narrow, wide = _ints(40, 256, seed=3), _ints(160, 256, seed=4)  # one chunk; three (64 + 64 + 32 rows)
    members = [_member(narrow), _member(wide)]
    group = dense.Group(members, scratch)
    x = _ints(dense.ROWS_BAND + 9, 256, seed=5)
    outs = group(x)
    for out, weight in zip(outs, (narrow, wide)):
        assert out.dtype == torch.float16 and torch.equal(out, (x.float() @ weight.float().t()).half())
    assert [(p, rows, t) for p, rows, t in members[0].calls] == [(bank.data_ptr(), 40, 0)]
    assert [(p, rows, t) for p, rows, t in members[1].calls] == [
        (bank.data_ptr(), 64, 0), (bank.data_ptr(), 64, 2), (bank.data_ptr(), 32, 4)]
    assert bool((bank[chunk_bytes:] == 0xA5).all())               # nothing past the borrowed head is written


def test_gemm_writes_fp32_outputs_by_chunk(monkeypatch):
    """Group.gemm: each restore chunk's cuBLAS product lands in its FP32 output columns (torch.mm's FP32-output
    overload is CUDA-only; the stand-in records the operands and widens exactly)."""
    chunk_bytes = 64 * 256 * 2
    monkeypatch.setattr(dense, "RESTORE_BYTES", chunk_bytes)
    calls = []

    def mm(a, b, *, out_dtype, out):
        calls.append((a.dtype, b.dtype, out_dtype, out.shape[1]))
        return out.copy_(a.float() @ b.float())

    monkeypatch.setattr(dense.torch, "mm", mm)
    scratch = dense.Scratch("cpu", restore_bytes=0)
    scratch.borrow_restore(torch.zeros(chunk_bytes, dtype=torch.uint8))
    weight = _ints(160, 256, seed=6)
    group = dense.Group([_member(weight)], scratch)
    for rows in (1, dense.ROWS_BAND, 300):            # any row count: the caller picks the band
        x = _ints(rows, 256, seed=rows)
        out = torch.full((rows, 160), float("nan"))
        assert group.gemm(x, [out])[0] is out
        assert torch.equal(out, x.float() @ weight.float().t())
    assert calls[:3] == [(torch.float16, torch.float16, torch.float32, 64),
                         (torch.float16, torch.float16, torch.float32, 64),
                         (torch.float16, torch.float16, torch.float32, 32)]


def test_gemm_writes_fp16_outputs_by_chunk(monkeypatch):
    """The same products into the caller's FP16 storage: each restore chunk's in its own columns, nothing beside it."""
    chunk_bytes = 64 * 256 * 2
    monkeypatch.setattr(dense, "RESTORE_BYTES", chunk_bytes)
    scratch = dense.Scratch("cpu", restore_bytes=0)
    scratch.borrow_restore(torch.zeros(chunk_bytes, dtype=torch.uint8))
    weight = _ints(160, 256, seed=6)
    group = dense.Group([_member(weight)], scratch)
    x = _ints(300, 256, seed=9)
    send = torch.full((304, 160), 7.0, dtype=torch.float16)
    group.gemm(x, [send[:300]])
    assert torch.equal(send[:300], (x.float() @ weight.float().t()).half()) and bool((send[300:] == 7).all())


@pytest.mark.parametrize("out", [
    lambda rows: [torch.empty(rows, 160, dtype=torch.float64)],      # FP64
    lambda rows: [torch.empty(rows + 1, 160)],                       # rows
    lambda rows: [torch.empty(rows, 128)],                           # width
    lambda rows: [torch.empty(rows, 160)] * 2,                       # count
])
def test_gemm_checks_its_outputs(out):
    scratch = dense.Scratch("cpu", restore_bytes=1 << 20)
    group = dense.Group([_member(_ints(160, 256, seed=7))], scratch)
    with pytest.raises(ValueError, match="FP32 or FP16 outputs"):
        group.gemm(_ints(70, 256, seed=8), out(70))


@pytest.mark.parametrize("rows,widths,k,ranges", [
    (72, (1280, 512), 5120, 5), (216, (1280, 512), 5120, 5), (450, (1280, 512), 5120, 4), (1024, (1280, 512), 5120, 2),
    (96, (1152,), 5120, 8), (216, (1152,), 5120, 4), (1024, (1152,), 5120, 1),         # the shared expert's gate and up
    (96, (1024,), 4096, 8), (450, (1024,), 4096, 2), (1024, (1024,), 4096, 1),         # the first output projection
    (96, (4096,), 1280, 1), (96, (5120,), 1024, 1), (96, (5120,), 288, 1),             # few columns: enough blocks
    (96, (3200,), 6144, 2), (216, (3200,), 6144, 1)])                                  # Engram: the chunk is nearly full
def test_k_ranges_of_the_models_products(rows, widths, k, ranges):
    room = (dense.RESTORE_BYTES // 2 - sum(widths) * k) // 2
    assert dense.k_ranges(rows, widths, k, room) == ranges


def test_k_ranges_fit_the_room_and_the_planes():
    for rows in (65, 130, 300, 1000, 8192):
        for room in (-1, 0, 300_000, 5_000_000):
            ranges = dense.k_ranges(rows, (1280, 512), 5120, room)
            assert 5120 % (32 * ranges) == 0 and (ranges == 1 or ranges * rows * 1792 <= room)


class Joins:
    """ds41_dense's extension: ``join_ranges`` in torch."""

    def __init__(self):
        self.sums = []

    def join_ranges(self, sums, outs):
        self.sums.append((sums.data_ptr(), tuple(sums.shape)))
        total = sums[0].clone()
        for part in sums[1:]:
            total += part
        at = 0
        for out in outs:
            out.copy_(total[:, at:at + out.shape[1]])
            at += out.shape[1]


@pytest.mark.parametrize("joined", (False, True))
@pytest.mark.parametrize("out", (None, torch.float16, torch.float32))
def test_split_k_gives_the_whole_products(monkeypatch, joined, out):
    """Every member's product from K in ranges: the operands cover K once, the sums lie behind the weights in the restore
    chunk and nowhere else, and each member gets its own columns (torch.bmm's FP32-output overload is CUDA-only)."""
    native, n, k, rows = Joins(), 96, 4096, 70
    chunk_bytes = 2 * n * k + 4 * 8 * rows * n
    monkeypatch.setattr(dense, "RESTORE_BYTES", chunk_bytes)
    monkeypatch.setattr(dense, "extension", lambda: native)
    calls = []

    def bmm(a, b, *, out_dtype, out):
        assert a.dtype == b.dtype == torch.float16 and out_dtype == out.dtype == torch.float32
        calls.append((tuple(a.shape), a.stride(), tuple(b.shape), b.stride()))
        return out.copy_(a.float() @ b.float())

    monkeypatch.setattr(dense.torch, "bmm", bmm)
    bank = torch.full((chunk_bytes + 4096,), 0xA5, dtype=torch.uint8)
    scratch = dense.Scratch("cpu", restore_bytes=0)
    scratch.borrow_restore(bank)
    weights = [_ints(64, k, seed=11), _ints(32, k, seed=12)]
    group = dense.Group([_member(w) for w in weights], scratch, joined=joined)
    wide = _ints(rows, k + 64, seed=13)
    x = wide[:, :k]                                                # a row stride of its own
    want = [x.float() @ w.float().t() for w in weights]
    if out is None:
        outs = group(x)
    else:
        outs = [torch.empty(rows, w.shape[0], dtype=out) for w in weights]
        assert group.gemm(x, outs) is outs
    for got, whole in zip(outs, want):
        assert got.is_contiguous() and torch.equal(got, whole.to(got.dtype))
    ranges = calls[0][0][0]
    assert ranges == 8 and calls == [((8, rows, k // 8), (k // 8, k + 64, 1), (8, k // 8, n), (k // 8, 1, k))]
    assert native.sums == [(bank.data_ptr() + 2 * n * k, (8, rows, n))]
    assert bool((bank[chunk_bytes:] == 0xA5).all())


def test_products_of_few_rows_and_many_columns_stay_whole_without_room(monkeypatch):
    """A restore chunk that holds the weights and nothing more: one product for each member, as for few columns."""
    weight = _ints(64, 4096, seed=14)
    monkeypatch.setattr(dense, "RESTORE_BYTES", 2 * weight.numel())
    monkeypatch.setattr(dense, "extension", lambda: pytest.fail("no launch joins anything"))
    scratch = dense.Scratch("cpu", restore_bytes=dense.RESTORE_BYTES)
    x = _ints(70, 4096, seed=15)
    (out,) = dense.Group([_member(weight)], scratch)(x)
    assert torch.equal(out, (x.float() @ weight.float().t()).half())
