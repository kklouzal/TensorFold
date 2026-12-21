"""DeepSeek-V4.1 lane collectives (``families/deepseek_v4/cuda/collectives.py``) on CPU.

``rank_sum`` (the gather path's consumer) under TRITON_INTERPRET=1: bitwise the rank-ordered FP32 adds rounded once
(what the LL and bulk row all-reduces produce), including signed zeros, infinities, NaN and subnormals. Path
selection: by elements per rank, each path only where the communicator's mailbox admits the shape (else NCCL), and
no LL row all-reduce when TF_SMALL_ALLREDUCE=0 disabled it. The 8-GPU in-graph comparison against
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
    from tensorfold.families.deepseek_v4.cuda import collectives as C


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

    def hier_bulk_units(self, rows, dims):
        return rows if self.hier and rows * dims <= 96 * 5120 else 0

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
    c.reduce = False                                     # TF_SMALL_ALLREDUCE=0
    assert [c.path(r * 5120, 5120) for r in (1, 2)] == ["gather", "nccl"]
    c = C.Collectives(object())                          # no small collectives: NCCL everywhere
    assert c.path(5120, 5120) == "nccl"
    # a cohort with the hierarchical all-reduce: it takes every shape up to HIER_MAX that its mailbox admits
    c = C.Collectives(_Comm())
    c.world = type("_HierComm", (_Comm,), {"small_gather": type("_H", (_Small,), {"hier": True})()})()
    assert [c.path(r * d, d) for r, d in [(1, 5120), (16, 5120), (34, 5120), (35, 5120), (1, 32768), (2, 2560)]] == [
        "hier", "hier", "hier", "nccl", "hier", "hier"]
    c.reduce = False                                     # TF_SMALL_ALLREDUCE=0 also disables it
    assert c.path(5120, 5120) == "gather"
    assert C.HIER_MAX == 34 * 5120
    # the hierarchical bulk all-reduce from 41 to 64 rows of 5120 (ETP4 only), before hier's own limit applies
    c.reduce = True
    assert [c.path(r * 5120, 5120) for r in (40, 41, 48, 64, 65)] == ["nccl", "hbulk", "hbulk", "hbulk", "nccl"]
    assert (C.HIER_BULK_MIN, C.HIER_BULK_MAX, C.HIER_BULK_BYTES) == (41 * 5120, 64 * 5120, 64 * 5120 * 4)
    for e in (2, 1):
        other = C.Collectives(c.world, etp=e)
        assert other.path(48 * 5120, 5120) == "nccl"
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
    """sum_half_pair: on the hier / hbulk paths one all-reduce call with the FP16 addend (no add_halves pass);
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

        all_reduce_rows_hier_bulk = all_reduce_rows_hier

    c = C.Collectives(_HierWorld())
    assert c.path(a.numel(), 5120) == "hier"
    out = c.sum_half_pair(a, b)
    assert len(calls) == 1 and calls[0][0] is a and calls[0][1] is b
    assert torch.equal(out, (a.float() + b.float()).half())
    wide = [torch.randn(48, 5120, generator=generator).half() for _ in range(2)]
    assert c.path(wide[0].numel(), 5120) == "hbulk"
    assert torch.equal(c.sum_half_pair(*wide), (wide[0].float() + wide[1].float()).half()) and len(calls) == 2
    c = C.Collectives(_Nccl())
    monkeypatch.setattr(c, "_all_reduce", lambda total: total.mul_(8.0))
    assert c.path(a.numel(), 5120) == "nccl"
    from tensorfold.families.deepseek_v4.cuda.kernels.band import add_halves
    assert torch.equal(c.sum_half_pair(a, b), c.sum_half(add_halves(a, b)))


def test_fp32_sums_take_hier_or_ll_with_fp32_output_when_admitted(monkeypatch):
    """sum(partial) of FP32 partials (the DSpark head's MoE): the hierarchical, else the LL row all-reduce into an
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
    # 30 rows: the FP16 hier path would admit them, its FP32 output does not, and LL stops at 16 rows -> NCCL, which
    # at ETP4 runs as two hierarchical 15-row pieces (f32_hier_pieces) and elsewhere sums the partials in place
    assert c.path(30 * 5120, 5120) == "hier" and c.path_f32(30, 5120) == "nccl"
    wide = torch.randn(30, 5120, generator=generator)
    assert torch.equal(c.sum(wide.clone()), wide * 8) and calls[1:] == [("hier", (15, 5120), torch.float32)] * 2
    del calls[1:]
    c = C.Collectives(c.world, etp=2)
    monkeypatch.setattr(c, "_all_reduce", lambda total: total.mul_(8.0))
    assert torch.equal(c.sum(wide.clone()), wide * 8) and len(calls) == 1     # NCCL sums FP32 partials in place
    flat = C.Collectives(_World())
    flat.world.small_gather = _Small()                             # no hierarchical cohort: LL from FP32 rows
    assert flat.path_f32(5, 5120) == "ll" and torch.equal(flat.sum(partials[0]), partials[0] * 8)
    assert calls[-1] == ("ll", (5, 5120), torch.float32)
    assert C.Collectives(_Nccl()).path_f32(1, 5120) == "nccl"


def test_fp32_sums_past_the_hier_admission_run_as_hier_row_pieces(monkeypatch):
    """At ETP4 an FP32 sum the hierarchical FP32 admission refuses runs as up to F32_HIER_PIECES hierarchical calls
    of equal row pieces (each element keeps the hierarchical association), in row order; beyond that, NCCL."""
    calls = []

    class _World(_Comm):
        small_gather = type("_H", (_Small,), {"hier": True})()

        def all_reduce_rows_hier(self, send, recv, addend=None):
            calls.append((send.shape[0], recv.dtype, send.is_contiguous() and recv.is_contiguous()))
            recv.copy_(send * 8)
            return True

    c = C.Collectives(_World())
    monkeypatch.setattr(c, "_all_reduce", lambda total: calls.append("nccl") or total.mul_(8.0))
    planes = torch.randn(4, 40, 1024, generator=torch.Generator().manual_seed(3))     # 160 rows x 1024
    assert c.path_f32(160, 1024) == "nccl" and c.f32_hier_pieces(160, 1024) == 2
    assert torch.equal(c.sum(planes), planes * 8)
    assert calls == [(80, torch.float32, True), (80, torch.float32, True)]
    calls.clear()
    wide = torch.randn(61, 5120, generator=torch.Generator().manual_seed(4))         # 3 pieces of 21, 21, 19 rows
    assert c.f32_hier_pieces(61, 5120) == 3 and torch.equal(c.sum(wide), wide * 8)
    assert [n for n, _, _ in calls] == [21, 21, 19]
    calls.clear()
    huge = torch.randn(140, 5120)                                                    # past F32_HIER_PIECES pieces
    assert c.f32_hier_pieces(140, 5120) == 0 and torch.equal(c.sum(huge.clone()), huge * 8) and calls == ["nccl"]
    assert C.Collectives(_World(), etp=2).f32_hier_pieces(160, 1024) == 0            # measured at ETP4 only
