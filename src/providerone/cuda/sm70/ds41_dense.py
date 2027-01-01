"""DeepSeek-V4.1 Q8_0 / Q5_K dense projections on 1Cat dmv13 segment planes (SM70).

Provenance: 1Cat-vLLM 4d57473d ``vllm/models/deepseek_v41/dense_tm.py`` (SmallM: same-input projections in one
launch, split-K choice), ``quantization/gguf_dmv13_dense.py`` (plane layout and FP16 coefficient rounding) and
``csrc/sm70_turbomind/ops/gguf_dmv13_core.cuh`` (= ``onecat_dmv13_core.cuh``), plus the friend's overlay patch
112 (9..32 rows in one weight pass, 2 to 4 8-row tiles; each row bit-identical to its 8-row dmv13 piece) and
patch 184 (large M: dequantize + cuBLAS HGEMM). Kernels: ``ds41_dense.cu``.

One resident copy per projection: the planes (Q8_0 8.5 bits/weight incl. its FP16 scale, Q5_K
6 bits/weight plus its 16-byte super-block headers, 0.5 bit/weight). dense_rows multiplies what the 1Cat route
multiplies: Q8_0 ``fp16(q * d)`` (identical to the ggml FP16 decode), Q5_K ``fp16(q * fp16(d * sc) + fp16(-dmin
* m))`` (one FP16 FMA over FP16-rounded coefficients). The restore (prefill GEMMs) decodes the ggml FP16 weights
exactly: Q5_K ``fp16(d * sc * q - dmin * m)`` in FP32 from the kept headers (the FP16-rounded coefficients cost
+0.015 nats/token prefill NLL on the DS41 corpus).

* ``rows <= ROWS_BAND``: ``dense_rows`` (mma.m8n8k4, FP32 accumulation, deterministic split-K in-launch) in
  passes of up to ``MAX_ROWS`` rows; every row's value is independent of the row count.
* more rows: each member is restored to FP16 in bounded row chunks of ``Scratch.restore`` (the same weights,
  decoded by the kernel's own ``decode``) and multiplied with ``torch.matmul`` (no persistent FP16 copy);
  a ``joined`` group multiplies all its members at once, and its outputs then share one matrix (so a row stride);
  ``Group.gemm`` instead has cuBLAS write into caller-owned outputs, at any row count: the FP32 accumulator itself (FP16
  operands, FP32 compute, no FP16 rounding of the products' sums), or rounded once into FP16 ones.
* of the products with FP16 outputs of its own, those over at least ``SPLIT_K`` columns that would leave most SMs idle: K in
  equal ranges (``k_ranges``), all members in one batched cuBLAS product, whose FP32 sums lie behind the weights in the
  restore chunk; one launch (``join_ranges``) adds them in K's order and rounds once into each member's own output. cuBLAS
  splits K itself for some shapes only. There it adds partial sums in the output's type unless told otherwise
  (``torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False``, which the engine sets and a bench must too).
  PyTorch does not pass that on to batched products; theirs are FP32 because their output is.

Caller-owned band outputs may be FP32 (all of a call's): each element is then the FP16-rounded output widened, the
bits of the FP16 output's ``.float()`` without that pass (for FP32 consumers such as the cross-rank sums).

Contracts. ``Scratch`` is shared by every ``Group`` of one device and serves calls issued in one stream order
(split-K counters start zero and every completed launch leaves them zero; the restore chunk is written before
each read and holds nothing across calls). The chunk is the Scratch's own or borrowed (``Scratch.borrow_restore``)
from storage whose other users keep that stream order and hold no data in it across a Group call. Calls are
graph-capturable for ``rows <= ROWS_BAND`` and ``Group.gemm`` (no allocation besides the outputs, which the caller
may pass). The caller retains inputs and outputs until current-stream completion.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

Q5K, Q8 = 1, 4                       # dmv13 plane formats
E8 = 16                              # 8-bit floats E4M3 in Q8_0's layout (Planes.pack_e8)
FORMAT = {8: Q8, 13: Q5K}            # GGUF type -> plane format
TILE = 8                             # rows per tensor-core tile: a pass costs its tiles, whatever rows they hold
MAX_ROWS = 32                        # dense_rows: up to 4 tiles per weight pass
ROWS_BAND = 64                       # dense_rows up to here, restore + cuBLAS above (measured)
TARGET_CTAS = 80                     # 1Cat VLLM_V41_DMV_CTAS default (= the V100's SM count)
SPLIT_K = 4096                       # the GEMM band splits K of products over at least so many columns (k_ranges)
RESTORE_BYTES = 40 << 20             # FP16 restore chunk of the GEMM band: every projection but the head in one
                                     # GEMM (engram_wkv 3200 x 6144 = 37.5 MiB)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DeepSeek-V4.1 dmv13 dense projections require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_dense.cpp", here / "ds41_dense.cu"]
    headers = [here / "ds41_dense_launch.h", here / "ds41_dense_planes.cuh",
               here / "onecat_dmv13_core.cuh", here / "ds41_meeting.cuh"]
    flags = ["-O3"]
    return load_extension("p1_ds41_dense_", sources, headers, seed=repr(flags).encode(), cuda_flags=flags)


def prepare():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare the DeepSeek-V4.1 dense extension before graph capture")
    return extension()


@lru_cache(maxsize=4096)
def k_ranges(rows: int, widths: tuple[int, ...], k: int, room: int) -> int:
    """Into how many equal ranges of K the GEMM band splits ``rows`` rows times weights of ``widths`` rows and ``k`` columns;
    1: none, one product for each of ``widths``. ``room``: the FP32 values that the ranges' sums may take.

    The estimate: an SM works on blocks of 128 x 128 outputs, 44 clocks a column of K (one V100, FP16 wq_b and wo_b of 300 and
    450 rows: 43 to 46, 32 at peak), so 128 rows of the 1792 q_a and kv outputs would keep 14 of the 80 SMs busy for all of K.
    The sums' launch takes 6000 clocks and one for 128 values read. A split must save a tenth by that, which is a weak
    bound: cuBLAS splits some whole products itself, and a stored profile has them at 0.4 to 0.8 of their estimate."""
    if k < SPLIT_K:
        return 1
    values = rows * sum(widths)

    def clocks(ranges):
        products = widths if ranges == 1 else (sum(widths),)
        turns = sum(-(-ranges * -(-rows // 128) * -(-n // 128) // TARGET_CTAS) for n in products)
        return 44 * turns * (k // ranges) + (ranges > 1) * (6000 + ranges * values // 128)

    best = min((ranges for ranges in range(1, 17) if k % (32 * ranges) == 0 and (ranges == 1 or ranges * values <= room)),
               key=clocks)
    return best if 10 * clocks(best) <= 9 * clocks(1) else 1


def plane_bytes(fmt: int, n: int, k: int) -> tuple[int, int, int]:
    """(codes, high, scale) bytes of an [n, k] projection (gguf_dmv13_dense.pack layout; the Q8_0 scale plane
    holds each step's FP16 scale once, not dmv13's duplicated word)."""
    tiles, groups = -(-n // 32), -(-(k // 32) // 4)
    codes = tiles * groups * 4 * 32 * 16 * (1 if fmt == Q5K else 2)
    high = tiles * groups * 32 * 16 if fmt == Q5K else 0
    return codes, high, tiles * groups * 32 * (16 if fmt == Q5K else 8)


class Planes:
    """One [n, k] Q8_0 / Q5_K / E8 projection as dmv13 planes (uint8 codes / high / scale)."""

    def __init__(self, fmt: int, n: int, k: int, device):
        if fmt not in (Q5K, Q8, E8) or n < 1 or k < 32 or k % 32:
            raise ValueError("dmv13 planes need Q5_K / Q8_0 / E8, n >= 1 and k a positive multiple of 32")
        self.fmt, self.n, self.k = fmt, n, k
        sizes = plane_bytes(fmt, n, k)
        self.codes, self.high, self.scale = (torch.empty(s, dtype=torch.uint8, device=device) for s in sizes)
        self.tiles = -(-n // 32)
        # Q5_K: the original 16-byte super-block headers (d, dmin, 6-bit scales/mins) of the column window, so the
        # restore decodes with the exact FP32 coefficients (the scale plane holds them rounded to FP16 for dmv13)
        self.first_step = None
        self.head = torch.empty(0, dtype=torch.uint8, device=device)   # allocated by the first pack

    @property
    def shape(self):
        return (self.n, self.k)

    @property
    def nbytes(self) -> int:
        return self.codes.numel() + self.high.numel() + self.scale.numel() + self.head.numel()

    def _blocks(self, first_step: int) -> tuple[int, int]:
        """(first, count) Q5_K super-blocks covering column steps [first_step, +k / 32)."""
        first = first_step // 8
        return first, (first_step + self.k // 32 + 7) // 8 - first

    def pack(self, raw: torch.Tensor, ggml_type: int, first_step: int, tile0: int = 0) -> None:
        """Planes of rows [32 tile0, +raw rows) from original GGUF row bytes ``raw`` (CUDA uint8 [rows, bytes],
        unit column stride), columns [32 first_step, +k)."""
        if FORMAT.get(ggml_type) != self.fmt:
            raise ValueError("GGUF type does not match the planes")
        rows = raw.shape[0]
        if rows % 32 and 32 * tile0 + rows != self.n:
            raise ValueError("only the last pack chunk may end inside a 32-row tile")
        end = tile0 + -(-rows // 32)
        if end > self.tiles:
            raise ValueError("pack rows beyond the projection")

        def part(t):
            if t.numel() == 0:
                return t
            per = t.numel() // self.tiles
            return t[tile0 * per:end * per]
        extension().pack_planes(raw, int(ggml_type), int(first_step), self.k // 32, part(self.codes),
                                part(self.high), part(self.scale))
        if self.fmt == Q5K:
            if self.first_step is None:
                self.first_step = int(first_step)
                self.head = torch.empty(self.n * 16 * self._blocks(first_step)[1], dtype=torch.uint8,
                                        device=self.codes.device)
            elif self.first_step != first_step:
                raise ValueError("every pack chunk of a projection takes the same column window")
            b0, nb = self._blocks(first_step)
            heads = raw[:, 176 * b0:176 * (b0 + nb)].reshape(rows, nb, 176)[:, :, :16]
            self.head.view(self.n, nb, 16)[32 * tile0:32 * tile0 + rows].copy_(heads)

    def pack_e8(self, weight: torch.Tensor) -> bool:
        """E8 planes of FP16 ``weight`` [n, k]: per row and 32 columns the power of two that puts the largest
        magnitude in E4M3's top binade, and the nearest codes. Exact (returned: every value) for any FP8 E4M3 product
        with a power-of-two scale per block of whole 32-column steps, as published FP8 checkpoints hold."""
        if self.fmt != E8 or tuple(weight.shape) != self.shape or weight.dtype != torch.float16:
            raise ValueError("E8 planes take this projection's FP16 weights")
        groups = -(-(self.k // 32) // 4)
        rows = torch.zeros(self.tiles * 32, groups * 4, 32, dtype=torch.float32, device=self.codes.device)
        rows[:self.n, :self.k // 32] = weight.view(self.n, -1, 32).float()
        size = rows.abs()
        top = torch.frexp(size.amax(-1, keepdim=True)).exponent - 1     # the largest magnitude is in [2^top, 2^(top + 1))
        size = torch.ldexp(size, 8 - top)                               # E4M3 units: that binade is [2^8, 2^9)
        fraction, exponent = torch.frexp(size)
        normal = (exponent + 6) * 8 + torch.round((2 * fraction - 1) * 8).int()
        code = torch.where(size < 2.0 ** -6, torch.round(size * 512).int(), normal).clamp(max=127)
        value = torch.where(code < 8, code / 512, torch.ldexp(1 + (code & 7) / 8, (code >> 3) - 7))
        exact = bool((torch.ldexp(value, top - 8) == rows.abs()).all())
        code = (code | (rows.signbit() << 7)).to(torch.uint8)
        # plane order: [tile][step][16 columns][lane], lane l holding row ((l >> 2) & 3) * 8 + (l & 3) + (l >> 4) * 4
        lane = torch.arange(32, device=rows.device)
        lane = ((lane >> 2) & 3) * 8 + (lane & 3) + (lane >> 4) * 4
        code = code.view(self.tiles, 32, groups * 4, 2, 16)[:, lane]
        self.codes.copy_(code.permute(0, 2, 3, 1, 4).reshape(-1))
        scale = torch.ldexp(torch.ones_like(top, dtype=torch.float32), top).half()      # the codes read as 2^-8 E4M3
        scale = scale.view(self.tiles, 32, groups, 4)[:, lane]
        self.scale.copy_(scale.permute(0, 2, 1, 3).reshape(-1).view(torch.uint8))
        return exact

    def restore(self, out: torch.Tensor, tile0: int = 0) -> torch.Tensor:
        """FP16 rows [32 tile0, +out rows) into ``out`` [count, k]: the ggml FP16 decode (Q8_0: also what
        dense_rows multiplies; Q5_K: dense_rows multiplies FP16-rounded sub-block coefficients)."""
        if self.fmt == Q5K and self.first_step is None:
            raise ValueError("restore of unpacked Q5_K planes")
        extension().restore_planes(self.codes, self.high, self.scale, self.head, self.fmt, self.n, self.k,
                                   int(self.first_step or 0), int(tile0), out)
        return out


class Scratch:
    """Per-device split-K workspace, counters and FP16 restore chunk shared by every Group (one stream order).
    ``restore_bytes`` 0: no own chunk; the GEMM band then needs ``borrow_restore`` first."""

    def __init__(self, device, restore_bytes: int = RESTORE_BYTES):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.ws = torch.zeros(0, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(0, dtype=torch.int32, device=device)
        # ds41_meeting.cuh's counter, for the launches whose CTAs meet and share this stream order (query, compressor, ...)
        self.meeting = torch.zeros(1, dtype=torch.int64, device=device)
        self.restore = torch.empty(restore_bytes // 2, dtype=torch.float16, device=device)

    def borrow_restore(self, storage: torch.Tensor) -> None:
        """Take the restore chunk from the first RESTORE_BYTES of ``storage`` (a flat uint8 tensor on this device)
        instead of an own allocation. The lender guarantees the module's contract: every user of ``storage`` runs
        in this Scratch's stream order and none holds data in it across a Group call."""
        if (storage.dtype != torch.uint8 or storage.ndim != 1 or not storage.is_contiguous()
                or storage.device != self.device or storage.numel() < RESTORE_BYTES or storage.data_ptr() % 16):
            raise ValueError(f"a borrowed dmv13 restore chunk needs >= {RESTORE_BYTES} contiguous, 16-byte aligned "
                             f"uint8 bytes on {self.device}")
        self.restore = storage[:RESTORE_BYTES].view(torch.float16)

    def reserve(self, floats: int, tiles: int) -> None:
        if floats > self.ws.numel():
            self.ws = torch.zeros(floats, dtype=torch.float32, device=self.device)
        if tiles > self.cnt.numel():
            self.cnt = torch.zeros(tiles, dtype=torch.int32, device=self.device)


class Group:
    """1..4 same-input projections; ``group(x)`` -> list of FP16 [rows, n_i] outputs, one dmv13 launch (in the
    dense_rows band, caller-owned ``outs`` may instead be FP32: the FP16-rounded values widened, module docstring)."""

    def __init__(self, members, scratch: Scratch, *, joined: bool = False):
        """``joined``: in the GEMM band one product for all members, not one each, also where K is not split."""
        members = list(members)
        if not 1 <= len(members) <= 4 or len({m.k for m in members}) != 1:
            raise ValueError("a dmv13 group has 1..4 projections of one input width")
        if len({m.fmt for m in members}) > 2:
            raise ValueError("a dmv13 launch takes at most two formats")
        self.members, self.scratch, self.joined = members, scratch, joined
        self.k = members[0].k
        self.widths = [m.n for m in members]
        tiles = sum(m.tiles for m in members)
        groups = -(-(self.k // 32) // 4)
        # Launch shape, measured on V100 (tests/cuda/deepseek_v41/ds41_dense_split_sweep.py: every DS41 rank-0
        # group on real weights at rows 1..32, plus random-code shapes of 56..300 tiles). dense_tm.SmallM: split
        # K so the launch covers about TARGET_CTAS CTAs, >= 4 K-groups per split (higher splits, and 2 warps,
        # were never faster). 8 warps (K slots) per tile when split, or when one unsplit CTA per tile leaves a
        # quarter of the SMs idle and K has >= 32 K-groups (qa_kv: 56 tiles, K 5120); nearer one CTA per SM or
        # at smaller K, 8 warps lost at some row counts. ``split`` and ``warps`` fix every output's FP32
        # summation order, so both are per Group: a row's value is independent of the row count.
        split = max(1, min(8, round(TARGET_CTAS / tiles), groups // 4))
        self.split = max(c for c in (1, 2, 3, 4, 6, 8) if c <= split)
        self.warps = 8 if self.split > 1 or (4 * tiles < 3 * TARGET_CTAS and groups >= 32) else 4
        # Tiles per CTA (tp) by 8-row tiles per pass (mt): two weight tiles share one CTA's activation loads. The
        # summation order is unchanged (bit-identical rows), so tp may differ by pass. At 4 warps and >=
        # TARGET_CTAS tiles, tp 2 wins for 2- to 4-tile passes (16 rows: head 169 -> 135 us, engram_wkv 43 ->
        # 35, wq_b 12.9 -> 11.2; 24 rows: wq_b 19.4 -> 13.8, wo_b 18.8 -> 13.6; 32 rows ~ -30 %) and for 1-tile
        # passes below 1.75 TARGET_CTAS tiles (wq_b, engram_wkv); it loses with fewer tiles, and is mixed or
        # slower for 1-tile passes with more. 1-tile passes (<= 8 rows) keep tp 1: node profiles of serving decode
        # (2026-12-04, 8x V100 ETP4) measured tp 2 slower there (6 rows: wq_b 11.2 -> 15.9 us, engram_wkv 25.4 ->
        # 30.0; 8 rows 13.7 -> 16.2, 28.7 -> 30.3).
        wide = self.warps == 4 and tiles >= TARGET_CTAS
        self.tp = {1: 1, 2: 2 if wide else 1, 3: 2 if wide else 1, 4: 2 if wide else 1}
        self.tiles = tiles
        # split > 1: tp 1; two row-half slots per tile (33..64-row launches)
        scratch.reserve(2 * tiles * self.split * 256 * 4 if self.split > 1 else 0, 2 * tiles)
        self._codes = [m.codes for m in members]
        self._high = [m.high for m in members]
        self._scale = [m.scale for m in members]
        self._fmts = [m.fmt for m in members]

    @property
    def nbytes(self) -> int:
        return sum(m.nbytes for m in self.members)

    def _rows(self, x, outs):
        rows = x.shape[0]
        native = extension()
        # 33..64 rows: two row halves of 3 or 4 tiles in one launch, their CTAs paired per weight tile so the weights
        # stream once (one layer's groups at 40 rows, V100: 145 us, against 165 in passes of 32 and 8 rows and 175 in
        # halves of 4 tiles). Every row has the same value in any plan.
        start = 0
        while start < rows:
            count = min(rows - start, 2 * MAX_ROWS)
            halves = 2 if count > MAX_ROWS else 1
            mt = -(-count // (TILE * halves))
            native.dense_rows(x[start:start + count], self._codes, self._high, self._scale,
                              [o[start:start + count] for o in outs], self._fmts, self.widths, self.k,
                              self.split, self.warps, self.scratch.ws, self.scratch.cnt, self.tp[mt], mt,
                              halves)
            start += count

    def _gemm(self, x, member, out=None):
        """x @ member^T through the restore chunk, in bounded row chunks of the weights: FP16 from torch.matmul, or
        into ``out`` [rows, n] from cuBLAS's FP32 accumulator (FP32: as it is, FP16: rounded)."""
        buffer = self.scratch.restore
        if buffer.numel() < 32 * self.k:
            raise RuntimeError("the dmv13 GEMM band has no restore chunk (Scratch.borrow_restore)")
        chunk = buffer.numel() // self.k // 32 * 32
        parts = []
        for r0 in range(0, member.n, chunk):
            count = min(chunk, member.n - r0)
            weight = member.restore(buffer[:count * self.k].view(count, self.k), tile0=r0 // 32)
            if out is None:
                parts.append(torch.matmul(x, weight.t()))
            elif out.dtype == torch.float16:
                torch.mm(x, weight.t(), out=out[:, r0:r0 + count])
            else:
                torch.mm(x, weight.t(), out_dtype=torch.float32, out=out[:, r0:r0 + count])
        if out is not None:
            return out
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _weights(self):
        """Every member's weights below one another in the restore chunk."""
        rows, buffer = sum(self.widths), self.scratch.restore
        if buffer.numel() < rows * self.k:
            raise RuntimeError("the restore chunk does not hold a joined group's weights")
        weight = buffer[:rows * self.k].view(rows, self.k)
        for member, part in zip(self.members, weight.split(self.widths)):
            member.restore(part)
        return weight

    def _ranges(self, rows):
        """``k_ranges`` of this group's product of ``rows`` rows."""
        n = sum(self.widths)
        return k_ranges(rows, (n,) if self.joined else tuple(self.widths), self.k,
                        (self.scratch.restore.numel() - n * self.k) // 2)

    def _gemm_ranges(self, x, ranges):
        """Every member's product in one batched cuBLAS call with K in ``ranges`` parts, then their sums rounded."""
        weight, rows, n = self._weights(), x.shape[0], sum(self.widths)
        sums = self.scratch.restore[n * self.k:][:2 * ranges * rows * n].view(torch.float32).view(ranges, rows, n)
        torch.bmm(x.view(rows, ranges, -1).transpose(0, 1), weight.view(n, ranges, -1).permute(1, 2, 0),
                  out_dtype=torch.float32, out=sums)
        outs = self._outputs(x)
        extension().join_ranges(sums, outs)
        return outs

    def _outputs(self, x):
        return [torch.empty(x.shape[0], n, dtype=torch.float16, device=x.device) for n in self.widths]

    def _input(self, x):
        if x.dtype != torch.float16 or x.ndim != 2 or x.shape[1] != self.k or x.device != self.scratch.device:
            raise ValueError(f"dmv13 group expects FP16 [rows, {self.k}] on {self.scratch.device}")
        if x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
            x = x.contiguous() if not x.is_contiguous() else x.clone()
        return x

    def gemm(self, x, outs):
        """The GEMM band at any row count into caller-owned ``outs`` [rows, n_i] (cuBLAS FP16 operands, FP32 compute):
        FP32, without a rounding of the products' sums, or FP16."""
        x = self._input(x)
        if len(outs) != len(self.members) or any(
                o.dtype not in (torch.float32, torch.float16) or tuple(o.shape) != (x.shape[0], n)
                or o.device != x.device for o, n in zip(outs, self.widths)):
            raise ValueError(f"dmv13 group gemm needs FP32 or FP16 outputs [{x.shape[0]}, n] for widths {self.widths}")
        for out, member in zip(outs, self.members):
            self._gemm(x, member, out)
        return outs

    def __call__(self, x, outs=None, *, max_rows: int = ROWS_BAND):
        x = self._input(x)
        rows = x.shape[0]
        if 1 <= rows <= max_rows:
            if outs is None:
                outs = self._outputs(x)
            self._rows(x, outs)
            return outs
        if outs is not None:
            raise ValueError("caller-owned outputs are admitted for the dense_rows band only")
        if (ranges := self._ranges(rows)) > 1:
            return self._gemm_ranges(x, ranges)
        if self.joined:         # the outputs are views of one FP16 [rows, all n] matrix
            return list(torch.matmul(x, self._weights().t()).split(self.widths, dim=-1))
        return [self._gemm(x, m) for m in self.members]


def q5k_rows(table: torch.Tensor, ids: torch.Tensor, first: int, out: torch.Tensor) -> torch.Tensor:
    """out[i] = FP16 decode of Q5_K row ``ids[i] - first`` of ``table`` when 0 <= ids[i] - first < rows, else +0; an FP32
    ``out`` takes the same values."""
    extension().q5k_rows(table, ids, int(first), out)
    return out
