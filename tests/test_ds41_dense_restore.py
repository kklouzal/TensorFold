"""ds41_dense's GEMM band on the CPU (the restore kernel replaced by a copy of known FP16 weights): the restore chunk
borrowed from another owner's storage (the lattice prefill bank, so the KV pool is sized without a persistent chunk
of its own) and its bounded row chunks."""

import pytest

torch = pytest.importorskip("torch")

from tensorfold.cuda.sm70 import ds41_dense as dense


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


@pytest.mark.parametrize("etp", (4, 2, 1))
def test_lattice_bank_lends_the_restore_chunk_at_every_etp(etp):
    """Target borrows the restore chunk from the lattice workspace the engine builds for its ETP (shapes only)."""
    from tensorfold.cuda.sm70 import ds41_lattice_moe as lattice

    if etp == 4:
        workspace = lattice.Workspace("meta")
    else:
        workspace = lattice.Workspace("meta", tile=384 // (8 // etp), intermediate=lattice.ROWS * (4 // etp))
    bank = workspace.scratch
    assert bank.dtype == torch.uint8 and bank.ndim == 1 and bank.numel() >= dense.RESTORE_BYTES

