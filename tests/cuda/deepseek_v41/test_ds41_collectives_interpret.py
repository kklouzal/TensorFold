"""DeepSeek-V4.1 lane collectives (``families/deepseek_v4/cuda/collectives.py``) on CPU.

``rank_sum`` (the gather path's consumer) under TRITON_INTERPRET=1: bitwise the rank-ordered FP32 adds rounded once
(what the LL and bulk row all-reduces produce), including signed zeros, infinities, NaN and subnormals. Path
selection: by elements per rank, each path only where the communicator's mailbox admits the shape (else NCCL), and
no LL row all-reduce when P1_SMALL_ALLREDUCE=0 disabled it. The 8-GPU in-graph comparison against
NCCL and the gathered rank-order oracle is the K3 microbenchmark (ledger).
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET", "0") != "1" or torch.cuda.is_available(),
    reason="CPU Triton-interpreter test (TRITON_INTERPRET=1, no CUDA)",
)

if os.environ.get("TRITON_INTERPRET", "0") == "1":
    from providerone.families.deepseek_v4.cuda import collectives as C


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 5120), (3, 136), (2, 1500)])
def test_rank_sum_is_rank_ordered_fp32_rounded_once(dtype, shape):
    generator = torch.Generator().manual_seed(41)
    parts = torch.randn((8,) + shape, generator=generator) * torch.logspace(-30, 4, 8)[:, None, None]
    flat = parts.view(8, -1)
    flat[:, 0] = torch.tensor([0.0, -0.0, -0.0, 0.0, -0.0, -0.0, -0.0, -0.0])
    flat[:, 1] = -0.0
    flat[:, 2] = torch.tensor([1.0, float("inf"), 2.0, -float("inf"), 0, 0, 0, 0])
    flat[:, 3] = torch.tensor([1.0, float("nan")] + [0.0] * 6)
    flat[:, 4] = 1e-45                                   # FP32 subnormals
    flat[:, 5] = torch.tensor([65504.0, 16.0] + [0.0] * 6)  # the FP16 overflow midpoint (rounds to inf)
    expected = parts[0].clone()
    for r in range(1, 8):
        expected = expected + parts[r]
    expected = expected.to(dtype)
    out = torch.empty(shape, dtype=dtype)
    C.rank_sum(parts.contiguous(), out)
    assert torch.equal(out.view(torch.int16 if dtype == torch.float16 else torch.int32),
                       expected.view(torch.int16 if dtype == torch.float16 else torch.int32))


class _Small:
    hier = False

    lines128 = False                                 # the mailbox of 128-byte lines (80 x 5120, ETP4)

    def hier128_units(self, rows, dims, f32=False):
        return rows if self.lines128 and rows * dims <= (40 if f32 else 80) * 5120 else 0

    def hier16_units(self, rows, dims):              # FP16 parts of that width in the same mailbox
        return rows if self.lines128 and dims == 5120 and rows <= C.MIDDLE_ROWS else 0

    def reduce_lines(self, rows, dims, f32=False):
        return 1 if rows * dims <= 8 * 5120 else 0

    def hier_lines(self, rows, dims, f32=False):     # FP32 output: fewer sums per line, so fewer rows fit
        return 1 if self.hier and rows * dims <= (26 if f32 else 40) * 5120 else 0


class _Comm:
    small_gather = _Small()
    small_gather_bytes = 5120 * 4


def test_path_selection_by_elements_and_admission():
    c = C.Collectives(_Comm())
    shapes = [(1, 5120), (2, 5120), (8, 5120), (9, 5120), (11, 5120), (12, 5120), (1, 32768), (1, 65536), (2, 2560)]
    assert [c.path(r * d, d) for r, d in shapes] == ["gather", "ll", "ll", "nccl", "nccl", "nccl", "ll", "nccl", "gather"]
    c.reduce = False                                     # P1_SMALL_ALLREDUCE=0
    assert [c.path(r * 5120, 5120) for r in (1, 2)] == ["gather", "nccl"]
    c = C.Collectives(object())                          # no small collectives: NCCL everywhere
    assert c.path(5120, 5120) == "nccl"
    # a cohort with the hierarchical all-reduce: it takes every shape up to HIER_MAX that its mailbox admits
    c = C.Collectives(_Comm())
    c.world = type("_HierComm", (_Comm,), {"small_gather": type("_H", (_Small,), {"hier": True})()})()
    assert [c.path(r * d, d) for r, d in [(1, 5120), (16, 5120), (34, 5120), (35, 5120), (1, 32768), (2, 2560)]] == [
        "hier", "hier", "hier", "nccl", "hier", "hier"]
    c.reduce = False                                     # P1_SMALL_ALLREDUCE=0 also disables it
    assert c.path(5120, 5120) == "gather"
    assert C.HIER_MAX == 34 * 5120
    # its mailbox of 128-byte lines takes every shape it admits from 7 rows of 5120 (FP32 sums: 9)
    c.reduce = True
    c.world.small_gather.lines128 = True
    assert [c.path(r * 5120, 5120) for r in (1, 6, 7, 34, 80, 81)] == ["hier", "hier", "hier128", "hier128", "hier128",
                                                                      "nccl"]
    assert [c.path_f32(r, 5120) for r in (1, 8, 9, 40, 41)] == ["hier", "hier", "hier128", "hier128", "nccl"]
    assert (C.HIER128_MIN, C.HIER128_F32_MIN) == (7 * 5120, 9 * 5120)
    # ETP1 / ETP2 keep the LL path's measured row limits for it
    assert [C.Collectives(object(), etp=e).hier_max for e in (4, 2, 1)] == [C.HIER_MAX, C.LL_MAX, C.ETP1_LL_MAX]
    # the LL row limit outside verify frames: 16 rows at ETP4 and ETP2, 11 at ETP1 (measured per ETP)
    assert [C.Collectives(object(), etp=e).ll_max for e in (4, 2, 1)] == [C.LL_MAX, C.LL_MAX, C.ETP1_LL_MAX]
    assert (C.LL_MAX, C.ETP1_LL_MAX, C.VERIFY_LL_MAX) == (16 * 5120, 11 * 5120, 11 * 5120)


class _Nccl:
    """No small collectives; the NCCL all-reduce as eight equal contributions (the FP32 total 8 x partial)."""


def test_sum_half_leaves_only_the_nccl_paths_rounding_to_the_consumer(monkeypatch):
    """sum_half: the gather / LL paths' FP16 sum unchanged; on the NCCL path the in-place FP32 total, whose FP16
    rounding (what hc_transition does as it loads it) is sum(partial, float16)'s value bit for bit."""
    generator = torch.Generator().manual_seed(7)
    partial = torch.randn(16, 5120, generator=generator) * torch.logspace(-8, 4, 5120)
    partial[0, :4] = torch.tensor([65504.0 / 8 + 2.0, -0.0, float("inf"), float("nan")])   # overflow, -0, inf, NaN
    c = C.Collectives(_Nccl())
    monkeypatch.setattr(c, "_all_reduce", lambda total: total.mul_(8.0))
    assert c.path(partial.numel(), 5120) == "nccl"
    for operand in (partial.half(), partial):           # attention's FP16 partial, the MoE's FP32 add_halves
        expected = c.sum(operand.clone(), torch.float16)
        lazy = c.sum_half(operand.clone())
        assert lazy.dtype == torch.float32
        assert torch.equal(lazy.half().view(torch.int16), expected.view(torch.int16))
    small = C.Collectives(_Comm())
    sent = []
    monkeypatch.setattr(small, "sum", lambda p, dtype: sent.append(dtype) or p.to(dtype))
    assert small.sum_half(partial[:2].half()).dtype == torch.float16 and sent == [torch.float16]


def test_sum_half_pair_fuses_the_add_only_on_the_hier_path(monkeypatch):
    """sum_half_pair: on the hierarchical paths one all-reduce call with the FP16 addend (no add_halves pass);
    elsewhere sum_half(add_halves(a, b)), the former two-step value."""
    generator = torch.Generator().manual_seed(9)
    a, b = (torch.randn(6, 5120, generator=generator).half() for _ in range(2))
    calls = []

    class _HierWorld(_Comm):
        small_gather = type("_H", (_Small,), {"hier": True})()

        def all_reduce_rows_hier(self, send, recv, addend=None):
            calls.append((send, addend))
            recv.copy_((send.float() + addend.float()).half())
            return True

        def all_reduce_rows_hier128(self, send, recv, addend=None):
            calls.append("128-byte lines")
            recv.copy_((send.float() + addend.float()).half())
            return True

    c = C.Collectives(_HierWorld())
    assert c.path(a.numel(), 5120) == "hier"
    out = c.sum_half_pair(a, b)
    assert len(calls) == 1 and calls[0][0] is a and calls[0][1] is b
    assert torch.equal(out, (a.float() + b.float()).half())
    wide = [torch.randn(48, 5120, generator=generator).half() for _ in range(2)]
    c.world.small_gather.lines128 = True
    assert c.path(wide[0].numel(), 5120) == "hier128"
    assert torch.equal(c.sum_half_pair(*wide), (wide[0].float() + wide[1].float()).half())
    assert len(calls) == 2 and calls[1] == "128-byte lines"
    c = C.Collectives(_Nccl())
    monkeypatch.setattr(c, "_all_reduce", lambda total: total.mul_(8.0))
    assert c.path(a.numel(), 5120) == "nccl"
    from providerone.families.deepseek_v4.cuda.kernels.band import add_halves
    assert torch.equal(c.sum_half_pair(a, b), c.sum_half(add_halves(a, b)))


def test_prompt_partials_cross_nccl_in_fp16(monkeypatch):
    """sum_parts and sum_parts_pair: on the NCCL path the operand is the partial rounded once to FP16 (in place when it
    is FP16 already; the experts' pair times 1/8) and the FP16 result is what NCCL left (the pair's times 8); on the
    mailbox paths they are sum and sum_half_pair."""
    from providerone.families.deepseek_v4.cuda.kernels.band import add_halves

    generator = torch.Generator().manual_seed(13)
    a, b = (torch.randn(96, 5120, generator=generator) * torch.logspace(-7, 3, 5120) for _ in range(2))
    sent = []
    c = C.Collectives(_Nccl())
    monkeypatch.setattr(c, "_all_reduce", lambda total: sent.append(total.clone()) or total.mul_(8.0))
    assert c.part_dtype(96, 5120) == torch.float16
    out = c.sum_parts(a, torch.float16)
    assert sent[0].dtype == out.dtype == torch.float16 and torch.equal(sent[0], a.half())
    assert torch.equal(out, a.half() * 8)
    half = a.half()
    assert c.sum_parts(half, torch.float16) is half
    pair = c.sum_parts_pair(a.half(), b.half())
    assert sent[2].dtype == pair.dtype == torch.float16
    assert torch.equal(sent[2], ((a.half().float() + b.half().float()) / 8).half()) and torch.equal(pair, sent[2] * 64)

    boxes = type("_World", (_Comm,), {"small_gather": type("_H", (_Small,), {"hier": True, "lines128": True})()})
    c = C.Collectives(boxes())
    monkeypatch.setattr(c, "_reduce", lambda path, send, recv, *more: recv.copy_(
        (add_halves(send, *more) if more else send).float()))
    assert [c.part_dtype(rows, 5120) for rows in (65, 80, 81)] == [torch.float32, torch.float32, torch.float16]
    assert torch.equal(c.sum_parts(a[:80], torch.float16), c.sum(a[:80], torch.float16))
    few = a[:80].half(), b[:80].half()
    assert torch.equal(c.sum_parts_pair(*few), c.sum_half_pair(*few))


def test_middle_sizes_cross_in_fp16_lines(monkeypatch):
    """From 81 to MIDDLE_ROWS rows of 5120 columns sum_parts and exact_sum_half sum FP16 parts in place over 128-byte
    lines, and sum_parts_pair hands both operands and EXPERT_SCALE to that launch; above, and at another width, NCCL does."""
    sent = []

    class _World(_Comm):
        small_gather = type("_H", (_Small,), {"hier": True, "lines128": True})()

        def all_reduce_rows_hier16(self, send, recv, addend=None, scale=1.0):
            sent.append((send, recv, addend, scale))
            return True

    c = C.Collectives(_World())
    monkeypatch.setattr(c, "_all_reduce", lambda total: sent.append("nccl"))
    for rows in (81, C.MIDDLE_ROWS):
        a, b = torch.ones(rows, 5120, dtype=torch.float16), torch.ones(rows, 5120, dtype=torch.float16)
        assert c.part_dtype(rows, 5120) == torch.float16
        out, whole = c.sum_parts(a, torch.float16), c.exact_sum_half(b)
        assert out.data_ptr() == a.data_ptr() and out.shape == a.shape and whole is b
        assert [(s.data_ptr(), r.data_ptr(), *more) for s, r, *more in sent] == [(t.data_ptr(),) * 2 + (None, 1.0) for t in (a, b)]
        pair = c.sum_parts_pair(a, b)
        send, recv, addend, scale = sent[-1]
        assert send is a and addend is b and recv is pair and pair is not a and scale == C.EXPERT_SCALE
        sent.clear()
    for rows, dims in ((C.MIDDLE_ROWS + 1, 5120), (2000, 1024)):
        a, b = (torch.ones(rows, dims, dtype=torch.float16) for _ in range(2))
        c.sum_parts(a, torch.float16), c.exact_sum_half(a), c.sum_parts_pair(a, b)
        assert sent == ["nccl"] * 3
        sent.clear()
    c.reduce = False                                     # P1_SMALL_ALLREDUCE=0
    c.sum_parts(torch.ones(96, 5120, dtype=torch.float16), torch.float16)
    assert sent == ["nccl"]


def test_scatter_sum_reduces_fp16_rows_into_the_shard(monkeypatch):
    """The reduce-scatter gets FP16 storage and its own row count; a short last shard returns its live rows only."""
    import ctypes
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda.target import Shard

    calls = []

    class Library:
        ncclAllReduce = staticmethod(lambda *_: 0)

        @staticmethod
        def ncclReduceScatter(send, recv, count, dtype, op, comm, stream):
            calls.append((count, dtype, op))
            ctypes.memmove(recv, send + shard.first * dims * 2, count * 2)     # this rank's rows of one contribution
            return 0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    world = SimpleNamespace(lib=SimpleNamespace(ncclAllReduce=lambda *_: 0, ncclReduceScatter=lambda *a: (
        Library.ncclReduceScatter(*a))), comm=0, _check=lambda code: None)
    c, dims, tokens = C.Collectives(world), 16, 577
    rows = torch.arange(tokens * dims).view(tokens, dims).remainder(1000).half()
    for rank in (0, 7):
        shard = Shard.of(tokens, rank, 8)
        send = shard.send(dims, "cpu")
        send[:tokens] = rows
        out = c.scatter_sum(send, shard)
        assert out.dtype == torch.float16 and out.is_contiguous() and torch.equal(out, shard.take(rows))
        assert calls[-1] == (shard.size * dims, 6, 0)            # ncclFloat16, ncclSum
        with pytest.raises(ValueError, match="FP16"):
            c.scatter_sum(send.float(), shard)


@pytest.mark.parametrize("rank", (0, 7))
def test_a_gather_ahead_forks_joins_and_keeps_its_buffers(monkeypatch, rank):
    """gather_ahead: gather_rows' rows, NCCL called on the side stream behind the fork; the sent rows (padded in a short
    last shard) stay referenced until the join, which queues the current stream's wait."""
    import weakref
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda.target import Shard

    log, sent = [], []

    class Stream(SimpleNamespace):
        def wait_stream(self, other):
            log.append(f"{self.name} waits {other.name}")

    class On:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            log.append(f"on {self.stream.name}")

        def __exit__(self, *exc):
            log.append("back")

    def all_gather(part, recv):
        log.append("gather")
        sent.append(weakref.ref(part))
        recv.copy_(rows) if recv.shape == rows.shape else recv[:577].copy_(rows)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream(name="main"))
    monkeypatch.setattr(torch.cuda, "stream", On)
    rows, shard = torch.arange(577 * 4).view(577, 4).half(), Shard.of(577, rank, 8)
    c = C.Collectives(SimpleNamespace(all_gather=all_gather))
    ahead = c.gather_ahead(shard.take(rows).clone(), shard, Stream(name="side"))
    assert log == ["side waits main", "on side", "gather", "back"] and sent[0]().shape == (shard.size, 4)
    assert ahead.rows.shape == rows.shape
    assert torch.equal(ahead.join(), rows) and torch.equal(c.gather_rows(shard.take(rows), shard), rows)
    assert log[4:] == ["main waits side", "gather"] and sent[0]() is None


@pytest.mark.parametrize("routed_dtype", (torch.float16, torch.float32))
@pytest.mark.parametrize("tokens", (100, 577))
def test_experts_partials_cross_scaled_and_their_sum_comes_back(monkeypatch, tokens, routed_dtype):
    """sum_parts_pair and scatter_sum_pair of eight ranks, NCCL played by NumPy (an FP16 rounding at each of seven
    hops). Against the exact sums: every rank gets its rows; running sums of 200,000 whose total fits FP16 do not
    overflow; the error is that of fifteen FP16 roundings, or 2**-22 each below 2**-11; a total beyond FP16 is
    infinite."""
    from types import SimpleNamespace

    import numpy as np

    from providerone.families.deepseek_v4.cuda.target import Shard

    dims, half = 32, np.float16
    generator = torch.Generator().manual_seed(tokens)
    routed = torch.randn(8, tokens, dims, generator=generator) * torch.logspace(-7, 3, dims)
    shared = torch.randn(8, tokens, dims, generator=generator) * torch.logspace(-7, 2, dims)
    routed[:, :8, 0] = torch.tensor([50000.0] * 4 + [-50000.0] * 4)[:, None]
    shared[:, :8, 0] = 1000.0
    routed[:, 8, 0], shared[:, 8, 0] = 8192.0, 0.0              # a total of 65,536
    routed, shared = routed.to(routed_dtype), shared.half()
    exact = (routed.double() + shared.double()).numpy()
    sent, left = [], [None]

    def add_up(rows):
        total = rows[0]
        for part in rows[1:]:
            total = (total.astype(np.float32) + part.astype(np.float32)).astype(half)
        return torch.from_numpy(total.copy())

    c = C.Collectives(_Nccl())

    def all_reduce(total):
        sent.append(total.numpy().copy())
        if left[0] is not None:
            total.copy_(left[0])

    def scatter_sum(send, shard):
        sent.append(send.numpy().copy())
        return torch.zeros(shard.rows, dims, dtype=torch.float16) if left[0] is None else shard.take(left[0]).clone()

    monkeypatch.setattr(c, "_all_reduce", all_reduce)
    monkeypatch.setattr(c, "scatter_sum", scatter_sum)
    shards = [Shard.of(tokens, rank, 8) if tokens >= 576 else SimpleNamespace(take=lambda rows: rows)
              for rank in range(8)]

    def run(rank):
        if tokens >= 576:
            return c.scatter_sum_pair(routed[rank], shared[rank], shards[rank])
        return c.sum_parts_pair(routed[rank].half(), shared[rank])

    if tokens < 576:
        exact = (routed.half().double() + shared.double()).numpy()
    for rank in range(8):
        run(rank)
    assert all(part.dtype == half and part.shape[0] == (tokens if tokens < 576 else 584) and not part[tokens:].any()
               for part in sent)
    left[0] = add_up(sent)
    wanted, size = exact.sum(0), np.abs(exact).sum(0)
    bound = 15 * (size * 2.0**-11 * 1.01 + 2.0**-22)
    for rank in range(8):
        got = run(rank).double().numpy()
        want, most = (shards[rank].take(rows) for rows in (wanted, bound))
        fits = np.abs(want) < 65504
        assert got.shape == want.shape and (np.abs(got - want)[fits] <= most[fits]).all()
        assert (got[~fits] == np.inf).all()
    assert (np.abs(wanted) >= 65504).sum() == 1 and np.abs(np.cumsum(exact, 0)).max() > 200000


def test_fp32_sums_take_hier_or_ll_with_fp32_output_when_admitted(monkeypatch):
    """sum(partial) of FP32 partials (the DSpark head's MoE): a hierarchical, else the LL row all-reduce into an
    FP32 recv when the mailbox admits that FP32 shape (path_f32), else NCCL in place; the result keeps the shape."""
    calls = []

    class _World(_Comm):
        small_gather = type("_H", (_Small,), {"hier": True})()

        def all_reduce_rows_hier(self, send, recv, addend=None):
            calls.append(("hier", tuple(send.shape), recv.dtype))
            recv.copy_(send * 8)
            return True

        def all_reduce_rows_ll(self, send, recv):
            calls.append(("ll", tuple(send.shape), recv.dtype))
            recv.copy_(send * 8)
            return True

    generator = torch.Generator().manual_seed(11)
    partials = torch.randn(4, 5, 5120, generator=generator)       # stage 0: (top-3 + shared) planes x 5 rows
    c = C.Collectives(_World())
    out = c.sum(partials)
    assert out.shape == partials.shape and out.dtype == torch.float32 and torch.equal(out, partials * 8)
    assert calls == [("hier", (20, 5120), torch.float32)]
    # 30 rows: the FP16 hier path would admit them, its FP32 output does not, and LL stops at 16 rows -> NCCL
    assert c.path(30 * 5120, 5120) == "hier" and c.path_f32(30, 5120) == "nccl"
    monkeypatch.setattr(c, "_all_reduce", lambda total: total.mul_(8.0))
    wide = torch.randn(30, 5120, generator=generator)
    assert torch.equal(c.sum(wide.clone()), wide * 8) and len(calls) == 1     # NCCL sums FP32 partials in place
    flat = C.Collectives(_World())
    flat.world.small_gather = _Small()                             # no hierarchical cohort: LL from FP32 rows
    assert flat.path_f32(5, 5120) == "ll" and torch.equal(flat.sum(partials[0]), partials[0] * 8)
    assert calls[-1] == ("ll", (5, 5120), torch.float32)
    assert C.Collectives(_Nccl()).path_f32(1, 5120) == "nccl"
