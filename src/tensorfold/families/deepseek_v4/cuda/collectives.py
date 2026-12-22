"""Cross-rank sums and gathers of the DeepSeek-V4.1 SM70 lane over its one 8-rank communicator (TP8 attention/dense
and the routed experts' ETP x EP placement: ETP 1, 2 or 4).

The communicator carries the Flash Next / Gemma 4 NVLink small all-gather mailbox (``engine.py`` sets
``TF_SMALL_GATHER_BYTES``): every all-gather up to its capacity per rank (decode logits rows, Engram projections,
control exchanges) takes it instead of NCCL (exact copies either way). ``Collectives.sum(partial, torch.float16)``
(attention output, MoE output, indexer scores) and ``exact_sum_half`` (embedding rows) select by the partial's
element count ``n`` per rank (measured in CUDA graphs, 8x V100-SXM2, 180 W; ledger candidate K3, us per call):

- ``n <= Collectives.hier_max`` (ETP4: ``HIER_MAX`` = 34 x 5120, the FP16 mailbox limit at 5120 columns) on a cohort
  whose halves are fully NVLink-connected and paired (the V100 hybrid cube
  mesh; ``small_gather.hierarchical``): the hierarchical row all-reduce (``NCCL.all_reduce_rows_hier``: three NVLink
  hops), which replaces the gather and LL paths there (in-graph, 200 W, us per call, hier vs gather / LL / NCCL:
  1 x 5120 6.8 vs 9.5 / 11.3 / 26.2; 6 x 5120 10.8 vs LL 17.2; 16 x 5120 22.5 vs LL 39.6 / NCCL 26.1;
  24 x 5120 27.7 vs NCCL 32.3; 1 x 32768 11.3 vs LL 17.7; 2 x 32768 19.1 vs NCCL 25.8). Serving decode (8x V100
  ETP4, production drafting, server ms/round, window HS 2026-12-21): C1 -3.1..-3.5%, C2 -3.5..-4.0%, C4 -4.5..-4.7%,
  C16 ordinary -4.8..-4.9%, and C8 (32-row verify frames) -0.8..-1.0% with the 34-row limit (-0.2% at 24 rows);
  ETP1 / ETP2 serving was not measured, so there it keeps the LL path's measured row limits (11 / 16 rows, where it is
  faster than LL in isolation), except in the frames of a DSpark row menu, whose conditional graph nodes cannot run
  NCCL (``SpecShape._body``). It applies inside DSpark verify frames too (``VERIFY_LL_MAX`` / ``ll_max`` bound only
  the LL path). Before it, ``HIER_BULK_MIN <= n <= HIER_BULK_MAX`` (41..64 x 5120, ETP4) takes the hierarchical bulk
  row all-reduce (``NCCL.all_reduce_rows_hier_bulk``: the same stages and bitwise the same sums as the hierarchical
  path, as plain 16-byte stores with one release/acquire flag per (row, segment) unit instead of LL lines, so about
  half the bytes per hop and a ~15 us fixed cost; in-graph us per call, hbulk vs NCCL / hier: 16 x 5120 27.5 vs 26.1
  / 22.4; 32 x 5120 41.3 vs 34.3 / 42.9; 40 x 5120 48.9 vs 41.2; 48 x 5120 54.1 vs 66.1; 64 x 5120 66.8 vs 73.3;
  80 x 5120 84.3 vs 81.6; 8 x 32768 55.9 vs 67.4). Serving decode (8x V100 ETP4, production drafting, server
  ms/round A B B A, windows HB / HB2 2026-12-21): C11 (44-row verify frames) -3.2..-3.4%, C12 (48 rows)
  -3.1..-3.2%; from 25 rows instead (C8-C10 at 27-32 rows, replacing hier) 0.997..1.004 (no gain), so it starts
  past the measured NCCL protocol step (40..48 rows). Otherwise:
- ``n <= GATHER_MAX``: the small all-gather of the FP32 partials, then ``rank_sum`` (one Triton kernel)
  (1 x 5120: 11.2 vs LL 13.5 vs NCCL 28.8);
- ``n <= Collectives.ll_max``: the low-latency small row all-reduce (``NCCL.all_reduce_rows_ll``) (2 / 4 / 8 / 11 x
  5120: 13.9 / 14.6 / 22.1 / 27.7 vs NCCL 34.4 / 32.5 / 24.1 / 30.4; 1 x 32768: 18.5 vs 24.4; 12 x 5120 29.6 vs 30.2
  and from 13 x 5120 or 1 x 65536 NCCL is as fast or faster in isolation). ``LL_MAX`` (16 rows) outside DSpark verify
  frames: serving decode measured ordinary C12 rounds 1.5-1.7% faster than at 11 rows and C16 0.1-0.4% (2026-12-05,
  8x V100 ETP4, server ms/round A B B A; a 12-row limit made C16 rounds 0.8-1.0% slower than 16); inside verify frames (``VERIFY_LL_MAX``, 11 rows; ``SpecShape._body``) 16
  rows made the 16-row C4 frames 0.6-1.4% slower. ETP1 (``ETP1_LL_MAX``, 11 rows): 16 rows made its ordinary C12
  rounds 4.7-5.1% and C16 rounds 9.4-9.6% slower (window AA, 2026-12-05); at ETP2 11 rows made C12 1.4-1.7% slower;
- larger (prompt rows, wide decode indexer scores): the NCCL FP32 all-reduce in place, rounded once.

Unrounded FP32 sums (``Collectives.sum`` with dtype FP32: the DSpark head's MoE outputs) take the hierarchical path,
else the LL path, with FP32 output when the mailbox admits that shape (``path_f32``: the same element limits, FP32
admission), else NCCL in place: 8x V100 ETP4 serving traces of 2026-12-03 measured those NCCL calls at 36-73 us
each at C1 (three per round) against ~20 us for the drafter's FP16 hierarchical sums.

The gather and LL paths give bitwise the same FP16 values: every partial in rank order (rank 0 first, FP32 adds)
rounded once to FP16 (round to nearest even), identical on every rank; the hierarchical path associates the FP32
adds as (ranks 0..3 in order) + (ranks 4..7 in order), rounded once, identical on every rank (the hierarchical bulk
path too); the NCCL path's sum
order is NCCL's own (the same bytes on every rank). The rank-ordered bulk row all-reduce was slower than NCCL at
every measured DS41 shape (5120 x 1..96 rows, 32768 / 65536 x 1..32), so its mailbox is not opened. Selection
depends only on the shape and the communicator's configuration (identical on every rank, checked at open), so every
rank submits the same collective sequence, eager and inside the startup CUDA graphs.
"""

from __future__ import annotations

import torch

from .experiment import ON

from .kernels.triton_utils import jit, tl, triton
from .weights import WORLD

_NCCL_SUM = 0
_NCCL_TYPES = {torch.float32: 7, torch.float16: 6}


@jit
def _rank_sum_kernel(parts, out, n, WORLD_: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    total = tl.load(parts + offsets, mask=mask)
    for r in tl.static_range(1, WORLD_):     # rank order, FP32 adds (no reassociation)
        total = total + tl.load(parts + r * n + offsets, mask=mask)
    tl.store(out + offsets, total.to(out.dtype.element_ty), mask=mask)


def rank_sum(parts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """out[...] = round(parts[0] + parts[1] + ... + parts[W-1]) for FP32 parts [W, *out.shape] (contiguous)."""
    n = out.numel()
    block = 1024
    _rank_sum_kernel[(triton.cdiv(n, block),)](parts, out, n, WORLD_=parts.shape[0], BLOCK=block, num_warps=4)
    return out


GATHER_MAX = 5120          # elements per rank (one hidden row)
# The hierarchical bulk row all-reduce (module docstring) from HIER_BULK_MIN to HIER_BULK_MAX elements per rank (ETP4),
# through its own mailbox (``NCCL.open(hier_bulk_bytes=HIER_BULK_BYTES)``: FP32 partials of up to 64 x 5120 per rank,
# 4.6 MB per GPU, ``small_gather.hier_bulk_mailbox_bytes``).
HIER_BULK_MIN, HIER_BULK_MAX = 41 * 5120, 64 * 5120
HIER_BULK_BYTES = HIER_BULK_MAX * 4
HIER_MAX = 34 * 5120       # elements per rank, the hierarchical row all-reduce: its FP16 mailbox limit (docstring)
# Fewest elements per rank for the row all-reduce by 128-byte lines (``NCCL.all_reduce_rows_hier128``) to a FP16 and an
# FP32 sum; below, hier. In-graph, 200 W, 2026-12-22, us per call, hier / hier128: FP16 1 x 5120 6.9 / 9.7, 6 x 5120
# 10.8 / 11.9, 8 x 5120 13.2 / 12.3, 24 x 5120 27.6 / 22.7, 32 x 5120 43.2 (NCCL 34.3) / 28.6, 48 x 5120 (hbulk 53.5) /
# 40.1; FP32 8 x 5120 14.2 / 14.5, 12 x 5120 20.7 / 16.3.
HIER128_MIN, HIER128_F32_MIN = 7 * 5120, 9 * 5120
LL_MAX = 16 * 5120         # elements per rank, outside DSpark verify frames
VERIFY_LL_MAX = 11 * 5120  # inside them
ETP1_LL_MAX = 11 * 5120    # outside them at ETP1


class Collectives:
    """FP32 sums and gathers over the 8-rank communicator (TP8 attention/dense and the ETP x EP experts)."""

    def __init__(self, world, *, etp: int = 4):
        self.world = world
        from tensorfold.cuda import comm
        self.small = getattr(world, "small_gather", None) is not None
        self.reduce = self.small and comm._SMALL_ALLREDUCE          # TF_SMALL_ALLREDUCE=0: no LL row all-reduce
        # The LL path's element limit; DSpark verify frames select with VERIFY_LL_MAX (``SpecShape._body``, at
        # capture, so replays keep it). The same code on every rank: every rank selects alike.
        self.ll_max = ETP1_LL_MAX if etp == 1 else LL_MAX
        self.hier_max = HIER_MAX if etp == 4 else self.ll_max    # per ETP; HIER_MAX in a row menu's frames
        self.hier_bulk = etp == 4                                  # measured at ETP4 only (module docstring)
        lib = getattr(world, "lib", None)
        if lib is not None:      # ncclAllReduce typed once (not per call: ~80 sums per prompt forward)
            import ctypes
            fn = lib.ncclAllReduce
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                           ctypes.c_void_p, ctypes.c_void_p]
            fn.restype = ctypes.c_int
            self._nccl_all_reduce = fn

    def _all_reduce(self, tensor):
        """In-place NCCL sum of an FP32 or FP16 tensor."""
        comm = self.world
        stream = torch.cuda.current_stream().cuda_stream
        comm._check(self._nccl_all_reduce(tensor.data_ptr(), tensor.data_ptr(), tensor.numel(),
                                          _NCCL_TYPES[tensor.dtype], _NCCL_SUM, comm.comm, stream))

    def path(self, n: int, dims: int) -> str:
        """The collective an FP16-rounded sum of ``n`` FP32 elements per rank ([n / dims, dims]) takes:
        hier128, hbulk, hier, gather, ll or nccl (module docstring)."""
        if (self.reduce and "sums" in ON and n >= HIER128_MIN
                and self.world.small_gather.hier128_units(n // dims, dims) > 0):
            return "hier128"
        if (self.reduce and self.hier_bulk and HIER_BULK_MIN <= n <= HIER_BULK_MAX
                and self.world.small_gather.hier_bulk_units(n // dims, dims) > 0):
            return "hbulk"
        if self.reduce and n <= self.hier_max and self.world.small_gather.hier_lines(n // dims, dims) > 0:
            return "hier"
        if self.small and n <= GATHER_MAX and n * 4 <= self.world.small_gather_bytes:
            return "gather"
        if self.reduce and n <= self.ll_max and self.world.small_gather.reduce_lines(n // dims, dims) > 0:
            return "ll"
        return "nccl"

    def path_f32(self, rows: int, dims: int) -> str:
        """The collective an unrounded FP32 sum of [rows, dims] per rank takes: hier, ll or nccl (``path``'s element
        limits with the mailbox's FP32-output admission)."""
        n = rows * dims
        if (self.reduce and "sums" in ON and n >= HIER128_F32_MIN
                and self.world.small_gather.hier128_units(rows, dims, True) > 0):
            return "hier128"
        if self.reduce and n <= self.hier_max and self.world.small_gather.hier_lines(rows, dims, True) > 0:
            return "hier"
        if self.reduce and n <= self.ll_max and self.world.small_gather.reduce_lines(rows, dims, True) > 0:
            return "ll"
        return "nccl"

    def _reduce_half(self, send: torch.Tensor, path: str) -> torch.Tensor:
        rows, dims = send.shape
        recv = torch.empty(rows, dims, dtype=torch.float16, device=send.device)
        if path == "gather":
            parts = torch.empty((WORLD, rows, dims), dtype=torch.float32, device=send.device)
            self.world.all_gather(send, parts)
            return rank_sum(parts, recv)
        if path == "hier128":
            if not self.world.all_reduce_rows_hier128(send, recv):
                raise RuntimeError(f"the 128-byte-line all-reduce refused [{rows}, {dims}] after admitting it")
            return recv
        if path == "hbulk":
            if not self.world.all_reduce_rows_hier_bulk(send, recv):
                raise RuntimeError(f"the hierarchical bulk all-reduce refused [{rows}, {dims}] after admitting it")
            return recv
        if path == "hier":
            if not self.world.all_reduce_rows_hier(send, recv):
                raise RuntimeError(f"the hierarchical row all-reduce refused [{rows}, {dims}] after admitting it")
            return recv
        if not self.world.all_reduce_rows_ll(send, recv):
            raise RuntimeError(f"the small row all-reduce refused [{rows}, {dims}] after admitting it")
        return recv

    def sum(self, partial: torch.Tensor, dtype=None) -> torch.Tensor:
        """8-rank sum of [rows, dims] partials, accumulated in FP32 and rounded once to ``dtype`` (default: the
        partial's); FP16 results take the path ``path`` selects, FP32 results ``path_f32``'s."""
        dtype = dtype or partial.dtype
        if dtype == torch.float16:
            path = self.path(partial.numel(), partial.shape[-1])
            if path != "nccl":
                return self._reduce_half(partial.float().contiguous().view(-1, partial.shape[-1]), path)
        total = partial.float().contiguous()
        if dtype == torch.float32:
            rows = total.view(-1, total.shape[-1])
            path = self.path_f32(*rows.shape)
            if path != "nccl":
                recv = torch.empty_like(rows)
                reduce = {"hier128": self.world.all_reduce_rows_hier128, "hier": self.world.all_reduce_rows_hier,
                          "ll": self.world.all_reduce_rows_ll}[path]
                if not reduce(rows, recv):
                    raise RuntimeError(f"the {path} FP32 row all-reduce refused {list(rows.shape)} after admitting it")
                return recv.view(total.shape)
        self._all_reduce(total)
        return total.to(dtype)

    def sum_half(self, partial: torch.Tensor) -> torch.Tensor:
        """``sum(partial, torch.float16)`` with the NCCL path's rounding left to the consumer: [rows, dims] whose
        values rounded to FP16 (round to nearest even) are that sum's: the FP16 sum on the hier, gather and LL paths,
        the unrounded FP32 total on the NCCL path (no FP32 -> FP16 pass). Only for consumers that round FP32 operands
        to FP16 as they load them (``mhc_fused.hc_transition``); FP32 partials are summed in place."""
        if self.path(partial.numel(), partial.shape[-1]) != "nccl":
            return self.sum(partial, torch.float16)
        total = partial.float().contiguous()
        self._all_reduce(total)
        return total

    def sum_half_pair(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``sum_half(add_halves(a, b))`` for two contiguous FP16 [rows, dims] partials (the routed and shared expert
        outputs): on the hier and hbulk paths the all-reduce reads both and adds them as add_halves does (one launch
        fewer, the same bits)."""
        from .kernels.band import add_halves

        if a.shape != b.shape or a.ndim != 2:
            raise ValueError("sum_half_pair takes two partials of one [rows, dims] shape")
        rows, dims = a.shape
        path = self.path(a.numel(), dims)
        if path in ("hier128", "hier", "hbulk"):
            recv = torch.empty(rows, dims, dtype=torch.float16, device=a.device)
            reduce = {"hier128": self.world.all_reduce_rows_hier128, "hier": self.world.all_reduce_rows_hier,
                      "hbulk": self.world.all_reduce_rows_hier_bulk}[path]
            if not reduce(a, recv, b):
                raise RuntimeError(f"the {path} row all-reduce refused [{rows}, {dims}] after admitting it")
            return recv
        return self.sum_half(add_halves(a, b))

    def sums_terms(self, rows: int, dims: int) -> bool:
        """Whether ``sum_terms_pair`` serves [rows, dims]. It does where hier alone is a little faster too: adding up the
        routes' rows is a launch of its own there (3 us)."""
        return bool(self.reduce and "sums" in ON and self.world.small_gather.hier128_units(rows, dims) > 0)

    def sum_terms_pair(self, terms: torch.Tensor, weights: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        """The cross-rank FP16 sum of the routed experts' rows (``Workspace.partials`` [rows * 6, dims], those with a
        nonzero ``weights`` [rows, 6]) and the shared expert's [rows, dims], in one launch. Each rank's partial is one
        FP32 sum: ``sum_half_pair``'s also rounds the routed rows' sum to FP16. Where ``sums_terms``."""
        recv = torch.empty_like(shared)
        if not self.world.all_reduce_rows_hier128(terms, recv, shared, weights):
            raise RuntimeError(f"the 128-byte-line all-reduce refused {tuple(shared.shape)} after admitting it")
        return recv

    def exact_sum_half(self, rows: torch.Tensor) -> torch.Tensor:
        """Sum of FP16 [rows, dims] partials to which at most one rank contributes each nonzero element (exact in
        any order, so bitwise the same on every path): the mailbox paths where they are faster, else the NCCL
        FP16 all-reduce in place (half the FP32 bytes)."""
        if self.path(rows.numel(), rows.shape[-1]) != "nccl":
            return self.sum(rows, torch.float16)
        self._all_reduce(rows)
        return rows

    # ---- sequence-parallel prompt rows (target.Shard): rank r owns rows [r * S, min((r + 1) * S, T))
    def scatter_sum(self, padded: torch.Tensor, shard) -> torch.Tensor:
        """FP32 NCCL reduce-scatter of [W * S, dims] FP32 partials (rows >= T zero): this rank's FP32 row sums
        [rows, dims] of its shard, rounded once to FP16 (the FP32 sum ``sum`` rounds, on 1 / W of the rows)."""
        import ctypes
        rows, dims = padded.shape
        if padded.dtype != torch.float32 or not padded.is_contiguous() or rows != WORLD * shard.size:
            raise ValueError("scatter_sum needs contiguous FP32 [world x shard size, dims] partials")
        out = torch.empty(shard.size, dims, dtype=torch.float32, device=padded.device)
        comm = self.world
        fn = comm.lib.ncclReduceScatter
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        stream = torch.cuda.current_stream().cuda_stream
        comm._check(fn(padded.data_ptr(), out.data_ptr(), out.numel(), _NCCL_TYPES[torch.float32], _NCCL_SUM,
                       comm.comm, stream))
        return out[:shard.rows].to(torch.float16)

    def gather_rows(self, part: torch.Tensor, shard) -> torch.Tensor:
        """Every rank's shard rows [rows, ...] concatenated in rank order: the full [T, ...] tensor (exact copies)."""
        part = part.contiguous()
        if part.shape[0] != shard.size:     # a short last shard sends S rows (the rows past T are never read)
            padded = torch.empty((shard.size,) + tuple(part.shape[1:]), dtype=part.dtype, device=part.device)
            padded[:part.shape[0]].copy_(part)
            part = padded
        recv = torch.empty((WORLD * shard.size,) + tuple(part.shape[1:]), dtype=part.dtype, device=part.device)
        self.world.all_gather(part, recv)
        return recv[:shard.tokens]

    def gather_rank_major(self, part: torch.Tensor) -> torch.Tensor:
        """Return the eight rank-ordered parts on a leading rank dimension."""
        part = part.contiguous()
        recv = torch.empty((WORLD,) + tuple(part.shape), dtype=part.dtype, device=part.device)
        self.world.all_gather(part, recv)
        return recv

    def gather(self, part: torch.Tensor) -> torch.Tensor:
        """Concatenate the eight ranks' parts along the last dimension, rank order."""
        return torch.cat(list(self.gather_rank_major(part).unbind(0)), dim=-1)
