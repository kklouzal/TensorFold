"""Cross-rank sums and gathers of the DeepSeek-V4.1 SM70 lane over its one 8-rank communicator (TP8 attention/dense
and the routed experts' ETP x EP placement: ETP 1, 2 or 4).

The communicator carries the Flash Next / Gemma 4 NVLink small all-gather mailbox (``engine.py`` sets
``P1_SMALL_GATHER_BYTES``): every all-gather up to its capacity per rank (decode logits rows, Engram projections,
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
  the LL path). From ``HIER128_MIN`` (7 x 5120) elements up to its mailbox's 80 x 5120 (opened at ETP4 only) it
  runs over 128-byte lines (``NCCL.all_reduce_rows_hier128``: the same stages and bitwise the same sums, 120 payload
  bytes in 128 instead of 8 in 16; measurements at the constant). That launch also adds up decode rows' routed experts
  (``sum_terms_pair``). Otherwise:
- ``n <= GATHER_MAX``: the small all-gather of the FP32 partials, then ``rank_sum`` (one Triton kernel)
  (1 x 5120: 11.2 vs LL 13.5 vs NCCL 28.8);
- ``n <= Collectives.ll_max``: the low-latency small row all-reduce (``NCCL.all_reduce_rows_ll``) (2 / 4 / 8 / 11 x
  5120: 13.9 / 14.6 / 22.1 / 27.7 vs NCCL 34.4 / 32.5 / 24.1 / 30.4; 1 x 32768: 18.5 vs 24.4; 12 x 5120 29.6 vs 30.2
  and from 13 x 5120 or 1 x 65536 NCCL is as fast or faster in isolation). ``LL_MAX`` (16 rows) outside DSpark verify
  frames: serving decode measured ordinary C12 rounds 1.5-1.7% faster than at 11 rows and C16 0.1-0.4% (2026-12-05,
  8x V100 ETP4, server ms/round A B B A; a 12-row limit made C16 rounds 0.8-1.0% slower than 16); inside verify
  frames (``VERIFY_LL_MAX``, 11 rows; ``SpecShape._body``) 16 rows made the 16-row C4 frames 0.6-1.4% slower. ETP1
  (``ETP1_LL_MAX``, 11 rows): 16 rows made its ordinary C12 rounds 4.7-5.1% and C16 rounds 9.4-9.6% slower (window AA,
  2026-12-05); at ETP2 11 rows made C12 1.4-1.7% slower;
- larger (wide indexer scores, decode rows at ETP2 and ETP1): the NCCL FP32 all-reduce in place, rounded once.

More than ``ds41_dense.ROWS_BAND`` rows (a prompt's) beyond hier128 send FP16 partials, half the bytes: ``sum_parts``,
``sum_parts_pair`` and ``exact_sum_half`` below ``target.SP_MIN`` rows, ``scatter_sum`` and ``scatter_sum_pair`` (NCCL
reduce-scatters) from there on. Up to ``MIDDLE_ROWS`` rows (ETP4) the first three run hier's three hops over the 128-byte
lines with FP16 on each of them (``NCCL.all_reduce_rows_hier16``): a partial is rounded where it crosses a link, each half's
FP32 sum of four once more and the total of the two sums last: 1.5 (``sum_parts``, whose partials are FP16 already) to 1.8
times the error of one rounding for partials of equal size. More rows take NCCL's all-reduce. There each rank rounds its
partial once, and NCCL adds two FP16 values and rounds at each of the seven hops (``__hadd2`` on a V100): 2.2 and 2.5
times. Adding the FP16 parts in FP32 would give 1.4 times, but each rank would need all eight parts of its rows, and
three of its peers have no NVLink to it. Partials and running sums, in any order, must
lie in FP16's range (65,504): attention's do with room to spare, the experts' cross the links times ``EXPERT_SCALE``.
Nothing here looks for an overflow: an infinite element makes the row's next normalized input NaN, and the next
attention's turn into the H64 basis traps on that (``rotor_rope``), as it did for a total beyond FP16 that FP32 had
added. Behind the last layer it makes the logits NaN, which fails the request (``tp_rows``, ``device_sampling``).

Unrounded FP32 sums (``Collectives.sum`` with dtype FP32: the DSpark head's MoE outputs) take the hierarchical path
(over 128-byte lines from ``HIER128_F32_MIN``), else the LL path, with FP32 output when the mailbox admits that shape
(``path_f32``: otherwise the same element limits), else NCCL in place: 8x V100 ETP4 serving traces of 2026-12-03
measured those NCCL calls at 36-73 us each at C1 (three per round) against ~20 us for the drafter's FP16 hierarchical
sums.

The gather and LL paths give bitwise the same FP16 values: every partial in rank order (rank 0 first, FP32 adds)
rounded once to FP16 (round to nearest even), identical on every rank; the hierarchical path associates the FP32
adds as (ranks 0..3 in order) + (ranks 4..7 in order), rounded once, identical on every rank; the NCCL path's sum
order is NCCL's own (the same bytes on every rank). The rank-ordered bulk row all-reduce was slower than NCCL at
every measured DS41 shape (5120 x 1..96 rows, 32768 / 65536 x 1..32), so its mailbox is not opened. Selection
depends only on the shape and the communicator's configuration (identical on every rank, checked at open), so every
rank submits the same collective sequence, eager and inside the startup CUDA graphs.
"""

from __future__ import annotations

import torch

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
HIER_MAX = 34 * 5120       # elements per rank, the hierarchical row all-reduce: its FP16 mailbox limit (docstring)
# Fewest elements per rank for the row all-reduce by 128-byte lines (``NCCL.all_reduce_rows_hier128``) to a FP16 and an
# FP32 sum; below, hier. In-graph, 200 W, 2026-12-22, us per call, hier / hier128: FP16 1 x 5120 6.9 / 9.7, 6 x 5120
# 10.8 / 11.9, 8 x 5120 13.2 / 12.3, 24 x 5120 27.6 / 22.7, 32 x 5120 43.2 (NCCL 34.3) / 28.6, 48 x 5120
# (a bulk variant, since removed, 53.5) / 40.1; FP32 8 x 5120 14.2 / 14.5, 12 x 5120 20.7 / 16.3.
HIER128_MIN, HIER128_F32_MIN = 7 * 5120, 9 * 5120
# Most prompt rows whose FP16 parts cross the links in 128-byte lines; they set the size of that mailbox (12.9 MB a GPU, 6.4
# for hier128 alone). Not yet measured: a model of the links gives 57 / 89 / 126 us at 129 / 216 / 312 rows, NCCL takes
# 103 / 129 / 157, and they meet near 500 rows.
MIDDLE_ROWS = 320
LL_MAX = 16 * 5120         # elements per rank, outside DSpark verify frames
VERIFY_LL_MAX = 11 * 5120  # inside them
ETP1_LL_MAX = 11 * 5120    # outside them at ETP1
# What the experts' prompt partials are multiplied by before NCCL adds them in FP16; the sum is multiplied back. Over
# 117,523 prompt rows (texts, role and tool markup, rare characters, images; 2026-12-31) the largest running sum in any
# order of the ranks was 22,604, 2.9 times below 65,504, and is 23 times below it scaled (attention's, unscaled: 797).
# A power of two changes no bit of a value that stays in FP16's normal range. Partials and running sums under 2**-11
# leave it: they round to multiples of 2**-21, so each such rounding is off by at most 2**-22 (2.4e-7), 1/64 of what the
# rounding of a value of 0.05 in the same row may lose. So the error of a row, which its residual takes, is as before.
EXPERT_SCALE = 1 / 8


class PendingSum:
    """A cross-rank sum of [rows, dims] over 128-byte lines that the next HC transition's launch makes: rounded to FP16 in
    ``ds41_hc.transition`` and in ``now``, as FP32 in ``ds41_hc_quarter.Residual.transition``. It keeps the operands until
    then. Every rank does the same with it."""

    def __init__(self, world, send, *more):
        self.world, self.operands = world, (send, *more)

    def call(self):
        return self.world.rows_hier128_call(*self.operands)

    def now(self) -> torch.Tensor:
        send, *more = self.operands
        like = more[0] if more else send
        rows = torch.empty(like.shape, dtype=torch.float16, device=like.device)
        if not self.world.all_reduce_rows_hier128(send, rows, *more):
            raise RuntimeError(f"the hier128 row all-reduce refused {list(rows.shape)} after admitting it")
        return rows


class RowsAhead:
    """``Collectives.gather_rows`` on the stream ``side``, while the current one goes on with work that does not need the rows.
    ``rows`` has the gathered shape; its values may be read only on the current stream, after ``join``.

    Both buffers are the current stream's: what used their memory before lies ahead of the fork, and this object keeps
    them from being reused until ``join`` has queued the wait. Every rank forks and joins at the same calls, so all of them
    make the communicator's calls in one order, and calls of one kind run in that order whatever their streams: NCCL's, each
    of whose launches waits for the one before, and those over the mailboxes (the smaller gathers), which small_gather.cpp
    joins by an event."""

    def __init__(self, world, part: torch.Tensor, recv: torch.Tensor, tokens: int, side):
        self.main, self.side, self.part, self.rows = torch.cuda.current_stream(), side, part, recv[:tokens]
        side.wait_stream(self.main)
        with torch.cuda.stream(side):
            world.all_gather(part, recv)

    def join(self) -> torch.Tensor:
        self.main.wait_stream(self.side)
        self.part = None
        return self.rows


class Collectives:
    """Sums and gathers over the 8-rank communicator (TP8 attention/dense and the ETP x EP experts)."""

    def __init__(self, world, *, etp: int = 4):
        self.world = world
        from providerone.cuda import comm
        self.small = getattr(world, "small_gather", None) is not None
        self.reduce = self.small and comm._SMALL_ALLREDUCE          # P1_SMALL_ALLREDUCE=0: no LL row all-reduce
        # The LL path's element limit; DSpark verify frames select with VERIFY_LL_MAX (``SpecShape._body``, at
        # capture, so replays keep it). The same code on every rank: every rank selects alike.
        self.ll_max = ETP1_LL_MAX if etp == 1 else LL_MAX
        self.hier_max = HIER_MAX if etp == 4 else self.ll_max    # per ETP; HIER_MAX in a row menu's frames
        self.residuals = None                                    # ``share_residuals``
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
        hier128, hier, gather, ll or nccl (module docstring)."""
        if self.reduce and n >= HIER128_MIN and self.world.small_gather.hier128_units(n // dims, dims) > 0:
            return "hier128"
        if self.reduce and n <= self.hier_max and self.world.small_gather.hier_lines(n // dims, dims) > 0:
            return "hier"
        if self.small and n <= GATHER_MAX and n * 4 <= self.world.small_gather_bytes:
            return "gather"
        if self.reduce and n <= self.ll_max and self.world.small_gather.reduce_lines(n // dims, dims) > 0:
            return "ll"
        return "nccl"

    def path_f32(self, rows: int, dims: int) -> str:
        """The collective an unrounded FP32 sum of [rows, dims] per rank takes: hier128, hier, ll or nccl (``path``'s
        element limits, ``HIER128_F32_MIN``, with the mailbox's FP32-output admission)."""
        n = rows * dims
        if self.reduce and n >= HIER128_F32_MIN and self.world.small_gather.hier128_units(rows, dims, True) > 0:
            return "hier128"
        if self.reduce and n <= self.hier_max and self.world.small_gather.hier_lines(rows, dims, True) > 0:
            return "hier"
        if self.reduce and n <= self.ll_max and self.world.small_gather.reduce_lines(rows, dims, True) > 0:
            return "ll"
        return "nccl"

    def _reduce(self, path: str, send: torch.Tensor, recv: torch.Tensor, *addend) -> torch.Tensor:
        """The hier128, hier or ll all-reduce of contiguous rows into ``recv`` (``NCCL.all_reduce_rows_<path>``)."""
        if not getattr(self.world, "all_reduce_rows_" + path)(send, recv, *addend):
            raise RuntimeError(f"the {path} row all-reduce refused {list(recv.shape)} after admitting it")
        return recv

    def _reduce_half(self, send: torch.Tensor, path: str) -> torch.Tensor:
        recv = torch.empty(send.shape, dtype=torch.float16, device=send.device)
        if path == "gather":
            parts = torch.empty((WORLD, *send.shape), dtype=torch.float32, device=send.device)
            self.world.all_gather(send, parts)
            return rank_sum(parts, recv)
        return self._reduce(path, send, recv)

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
                return self._reduce(path, rows, torch.empty_like(rows)).view(total.shape)
        self._all_reduce(total)
        return total.to(dtype)

    def _add_up(self, parts: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        """The FP16 sum, in place, of every rank's contiguous FP16 [rows, dims] ``parts``, which are this rank's times
        ``scale``: over 128-byte lines up to ``MIDDLE_ROWS`` rows, else NCCL's."""
        if self._middle(parts):
            return self._reduce("hier16", parts, parts, None, scale)
        self._all_reduce(parts)
        return parts if scale == 1.0 else parts.mul_(1 / scale)

    def _middle(self, parts: torch.Tensor) -> bool:
        return bool(self.reduce and self.world.small_gather.hier16_units(*parts.shape) > 0)

    def part_dtype(self, rows: int, dims: int):
        """The dtype in which ``sum_parts`` takes [rows, dims] partials without a pass over them: FP16 where FP16 parts
        cross the links, FP32 on the mailbox paths that round the total only."""
        return torch.float16 if self.path(rows * dims, dims) == "nccl" else torch.float32

    def sum_parts(self, partial: torch.Tensor, dtype) -> torch.Tensor:
        """``sum(partial, dtype)``, except that beyond hier128 FP16 parts are summed where ``dtype`` is FP16 (in place if
        ``partial`` is): half the bytes, and more roundings (module docstring), of values in FP16's range. For prompt
        rows, and for the small models beside this one (``companions``), whose widths always take NCCL here."""
        if dtype != torch.float16 or self.path(partial.numel(), partial.shape[-1]) != "nccl":
            return self.sum(partial, dtype).view(partial.shape)
        total = partial.half().contiguous()
        self._add_up(total.view(-1, total.shape[-1]))
        return total

    def sum_half(self, partial: torch.Tensor) -> torch.Tensor:
        """``sum(partial, torch.float16)`` with the NCCL path's rounding left to the consumer: [rows, dims] whose
        values rounded to FP16 (round to nearest even) are that sum's: the FP16 sum on the mailbox paths,
        the unrounded FP32 total on the NCCL path (no FP32 -> FP16 pass). Only for consumers that round FP32 operands
        to FP16 as they load them (``mhc_fused.hc_transition``); FP32 partials are summed in place."""
        if self.path(partial.numel(), partial.shape[-1]) != "nccl":
            return self.sum(partial, torch.float16)
        total = partial.float().contiguous()
        self._all_reduce(total)
        return total

    def sum_half_pair(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``sum_half(add_halves(a, b))`` for two contiguous FP16 [rows, dims] partials (the routed and shared expert
        outputs): on the hierarchical paths the all-reduce reads both and adds them as add_halves does (one launch
        fewer, the same bits)."""
        from .kernels.band import add_halves

        if a.shape != b.shape or a.ndim != 2:
            raise ValueError("sum_half_pair takes two partials of one [rows, dims] shape")
        path = self.path(a.numel(), a.shape[1])
        if path in ("hier128", "hier"):
            return self._reduce(path, a, torch.empty_like(a), b)
        return self.sum_half(add_halves(a, b))

    def sum_parts_pair(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``sum_half_pair(a, b)`` of prompt rows: beyond hier128 each rank's ``a + b`` crosses the links in FP16, times
        ``EXPERT_SCALE``. The sum over 128-byte lines reads both, and its own columns' ``a + b`` stays FP32."""
        from .kernels.band import add_halves

        if self.path(a.numel(), a.shape[-1]) != "nccl":
            return self.sum_half_pair(a, b)
        if self._middle(a):
            return self._reduce("hier16", a, torch.empty_like(a), b, EXPERT_SCALE)
        return self._add_up(add_halves(a, b, out=torch.empty_like(a), scale=EXPERT_SCALE), EXPERT_SCALE)

    def sums_terms(self, rows: int, dims: int) -> bool:
        """Whether ``sum_terms_pair`` serves [rows, dims]. It does where hier alone is a little faster too: adding up
        the routes' rows is a launch of its own there (3 us)."""
        return bool(self.reduce and self.world.small_gather.hier128_units(rows, dims) > 0)

    def sum_terms_pair(self, terms: torch.Tensor, weights: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        """The cross-rank FP16 sum of the routed experts' rows (``Workspace.partials`` [rows * 6, dims], those with a
        nonzero ``weights`` [rows, 6]) and the shared expert's [rows, dims], in one launch. Each rank's partial is one
        FP32 sum: ``sum_half_pair``'s also rounds the routed rows' sum to FP16. Where ``sums_terms``."""
        return self._reduce("hier128", terms, torch.empty_like(shared), shared, weights)

    def pending(self, partial: torch.Tensor, *more) -> PendingSum | None:
        """The sum of FP32 ``partial`` [rows, dims], of ``sum_half_pair(partial, b)`` or of ``sum_terms_pair(partial, shared,
        weights)`` as a ``PendingSum``; None where 128-byte lines do not take the shape."""
        rows, dims = (more[0] if more else partial).shape
        if not self.reduce or self.world.small_gather.hier128_units(rows, dims) == 0:
            return None
        return PendingSum(self.world, partial, *more)

    def share_residuals(self, device) -> None:
        """Before any capture: ``residual`` may from now on give a step a residual that the GPUs of a half share. What such
        residuals have in common lies on ``device``, once for this communicator and the one stream order of its calls."""
        from providerone.cuda.sm70.ds41_hc_quarter import State

        self.residuals = State(device)

    def residual(self, rows: int, dims: int):
        """The new residual (``ds41_hc_quarter.Residual``) of a step of ``rows`` rows that the GPUs of a half share, a
        quarter of the columns each. None without ``share_residuals``, above 64 rows or where 128-byte lines do not take the
        rows: every GPU then keeps the whole residual. Where it is not None, every ``pending`` sum of the step's rows is a
        ``PendingSum``."""
        from providerone.cuda.sm70.ds41_hc_quarter import HIDDEN, MAX_TOKENS, Residual

        if self.residuals is None or rows > MAX_TOKENS or dims != HIDDEN or not self.sums_terms(rows, dims):
            return None
        return Residual(rows, self.residuals)

    def exact_sum_half(self, rows: torch.Tensor) -> torch.Tensor:
        """Sum of FP16 [rows, dims] partials to which at most one rank contributes each nonzero element (exact in
        any order, so bitwise the same on every path): the mailbox paths where they are faster, else the FP16
        all-reduce in place (half the FP32 bytes)."""
        if self.path(rows.numel(), rows.shape[-1]) != "nccl":
            return self.sum(rows, torch.float16)
        return self._add_up(rows)

    # ---- sequence-parallel prompt rows (target.Shard): rank r owns rows [r * S, min((r + 1) * S, T))
    def scatter_sum(self, padded: torch.Tensor, shard) -> torch.Tensor:
        """NCCL reduce-scatter of [W * S, dims] FP16 partials (rows >= T zero): the FP16 sums [rows, dims] of this rank's
        shard. The running sums are FP16 too (module docstring)."""
        import ctypes
        rows, dims = padded.shape
        if padded.dtype != torch.float16 or not padded.is_contiguous() or rows != WORLD * shard.size:
            raise ValueError("scatter_sum needs contiguous FP16 [world x shard size, dims] partials")
        out = torch.empty(shard.size, dims, dtype=torch.float16, device=padded.device)
        comm = self.world
        fn = comm.lib.ncclReduceScatter
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        stream = torch.cuda.current_stream().cuda_stream
        comm._check(fn(padded.data_ptr(), out.data_ptr(), out.numel(), _NCCL_TYPES[torch.float16], _NCCL_SUM,
                       comm.comm, stream))
        return out[:shard.rows]

    def scatter_sum_pair(self, a: torch.Tensor, b: torch.Tensor, shard) -> torch.Tensor:
        """``sum_parts_pair`` of the shards: this rank's rows of the sum of every rank's ``a + b`` [T, dims] (the routed
        experts' rows, FP16 or FP32, and the shared expert's, FP16), which crosses the links times ``EXPERT_SCALE``."""
        from .kernels.band import add_halves

        send = torch.empty(WORLD * shard.size, a.shape[1], dtype=torch.float16, device=a.device)
        add_halves(a, b, out=send, scale=EXPERT_SCALE)
        return self.scatter_sum(send, shard).mul_(1 / EXPERT_SCALE)

    def gather_rows(self, part: torch.Tensor, shard) -> torch.Tensor:
        """Every rank's shard rows [rows, ...] concatenated in rank order: the full [T, ...] tensor (exact copies)."""
        part, recv = self._shard_buffers(part, shard)
        self.world.all_gather(part, recv)
        return recv[:shard.tokens]

    def gather_ahead(self, part: torch.Tensor, shard, side) -> RowsAhead:
        """``gather_rows`` beside what the current stream launches until the ``join``."""
        return RowsAhead(self.world, *self._shard_buffers(part, shard), shard.tokens, side)

    @staticmethod
    def _shard_buffers(part: torch.Tensor, shard):
        part = part.contiguous()
        if part.shape[0] != shard.size:     # a short last shard sends S rows (the rows past T are never read)
            padded = torch.empty((shard.size,) + tuple(part.shape[1:]), dtype=part.dtype, device=part.device)
            padded[:part.shape[0]].copy_(part)
            part = padded
        return part, torch.empty((WORLD * shard.size,) + tuple(part.shape[1:]), dtype=part.dtype, device=part.device)

    def gather_rank_major(self, part: torch.Tensor) -> torch.Tensor:
        """Return the eight rank-ordered parts on a leading rank dimension."""
        part = part.contiguous()
        recv = torch.empty((WORLD,) + tuple(part.shape), dtype=part.dtype, device=part.device)
        self.world.all_gather(part, recv)
        return recv

    def gather(self, part: torch.Tensor) -> torch.Tensor:
        """Concatenate the eight ranks' parts along the last dimension, rank order."""
        return torch.cat(list(self.gather_rank_major(part).unbind(0)), dim=-1)
