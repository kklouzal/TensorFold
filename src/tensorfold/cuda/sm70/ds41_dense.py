"""DeepSeek-V4.1 Q8_0 / Q5_K dense projections on 1Cat dmv13 segment planes (SM70).

Provenance: 1Cat-vLLM 4d57473d ``vllm/models/deepseek_v41/dense_tm.py`` (SmallM: same-input projections in one
launch, split-K choice), ``quantization/gguf_dmv13_dense.py`` (plane layout and FP16 coefficient rounding) and
``csrc/sm70_turbomind/ops/gguf_dmv13_core.cuh`` (= ``onecat_dmv13_core.cuh``), plus the friend's overlay patch
112 (9..32 rows in one weight pass, 2 or 4 8-row tiles; each row bit-identical to its 8-row dmv13 piece) and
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
  ``Group.gemm`` instead has cuBLAS write the FP32 accumulator into caller-owned FP32 outputs (FP16 operands, FP32
  compute, no FP16 rounding of the products' sums), at any row count.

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
FORMAT = {8: Q8, 13: Q5K}            # GGUF type -> plane format
MAX_ROWS = 32                        # dense_rows: up to 4 8-row tiles per weight pass
ROWS_BAND = 64                       # dense_rows (in 32-row passes) up to here, restore + cuBLAS above (measured)
TARGET_CTAS = 80                     # 1Cat VLLM_V41_DMV_CTAS default (= the V100's SM count)
RESTORE_BYTES = 40 << 20             # FP16 restore chunk of the GEMM band: every projection but the head in one
                                     # GEMM (engram_wkv 3200 x 6144 = 37.5 MiB)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DeepSeek-V4.1 dmv13 dense projections require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_dense.cpp", here / "ds41_dense.cu"]
    headers = [here / "ds41_dense_launch.h", here / "onecat_dmv13_core.cuh"]
    flags = ["-O3"]
    return load_extension("tf_ds41_dense_", sources, headers, seed=repr(flags).encode(), cuda_flags=flags)


def prepare():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare the DeepSeek-V4.1 dense extension before graph capture")
    return extension()


def plane_bytes(fmt: int, n: int, k: int) -> tuple[int, int, int]:
    """(codes, high, scale) bytes of an [n, k] projection (gguf_dmv13_dense.pack layout; the Q8_0 scale plane
    holds each step's FP16 scale once, not dmv13's duplicated word)."""
    tiles, groups = -(-n // 32), -(-(k // 32) // 4)
    codes = tiles * groups * 4 * 32 * 16 * (2 if fmt == Q8 else 1)
    high = tiles * groups * 32 * 16 if fmt == Q5K else 0
    return codes, high, tiles * groups * 32 * (8 if fmt == Q8 else 16)


class Planes:
    """One [n, k] Q8_0 / Q5_K projection as dmv13 planes (uint8 codes / high / scale)."""

    def __init__(self, fmt: int, n: int, k: int, device):
        if fmt not in (Q5K, Q8) or n < 1 or k < 32 or k % 32:
            raise ValueError("dmv13 planes need Q5_K / Q8_0, n >= 1 and k a positive multiple of 32")
        self.fmt, self.n, self.k = fmt, n, k
        sizes = plane_bytes(fmt, n, k)
        self.codes, self.high, self.scale = (torch.empty(s, dtype=torch.uint8, device=device) for s in sizes)
        self.tiles = -(-n // 32)
        # Q5_K: the original 16-byte super-block headers (d, dmin, 6-bit scales/mins) of the column window, so the
        # restore decodes with the exact FP32 coefficients (the scale plane holds them rounded to FP16 for dmv13)
        self.first_step = None
        self.windowed = False                                           # packed by pack_window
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
        if self.windowed:
            raise ValueError("planes packed by windows take only pack_window")
        extension().pack_planes(raw, int(ggml_type), int(first_step), self.k // 32, part(self.codes),
                                part(self.high), part(self.scale), -1, -(-(self.k // 32) // 4))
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

    def pack_window(self, raw: torch.Tensor, ggml_type: int, first_step: int, steps: int, step0: int,
                    tile0: int = 0) -> None:
        """Columns [32 step0, +32 steps) of rows [32 tile0, +raw rows) from original GGUF row bytes ``raw`` (CUDA
        uint8 [rows, bytes]), columns [32 first_step, +32 steps): a K made of column windows of the original
        (``dense_rows`` only; these planes keep no Q5_K headers, so no ``restore``). Slots no window covers stay
        zero."""
        if FORMAT.get(ggml_type) != self.fmt:
            raise ValueError("GGUF type does not match the planes")
        rows = raw.shape[0]
        end = tile0 + -(-rows // 32)
        if ((rows % 32 and 32 * tile0 + rows != self.n) or end > self.tiles
                or not 0 <= step0 < step0 + steps <= self.k // 32):
            raise ValueError("a planes window takes whole 32-row tiles of the projection within its K")
        if not self.windowed:
            if self.first_step is not None:
                raise ValueError("planes packed whole take no windows")
            for plane in (self.codes, self.high, self.scale):
                plane.zero_()
            self.windowed = True
        def part(t):
            if t.numel() == 0:
                return t
            per = t.numel() // self.tiles
            return t[tile0 * per:end * per]
        extension().pack_planes(raw, int(ggml_type), int(first_step), int(steps), part(self.codes),
                                part(self.high), part(self.scale), int(step0), -(-(self.k // 32) // 4))

    def restore(self, out: torch.Tensor, tile0: int = 0) -> torch.Tensor:
        """FP16 rows [32 tile0, +out rows) into ``out`` [count, k]: the ggml FP16 decode (Q8_0: also what
        dense_rows multiplies; Q5_K: dense_rows multiplies FP16-rounded sub-block coefficients)."""
        if self.windowed or (self.fmt == Q5K and self.first_step is None):
            raise ValueError("restore of unpacked Q5_K planes or of planes packed by windows")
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

    def __init__(self, members, scratch: Scratch, *, split: int | None = None):
        members = list(members)
        if not 1 <= len(members) <= 4 or len({m.k for m in members}) != 1:
            raise ValueError("a dmv13 group has 1..4 projections of one input width")
        if len({m.fmt for m in members}) > 2:
            raise ValueError("a dmv13 launch takes at most two formats")
        self.members, self.scratch = members, scratch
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
        # ``split`` (an override) keeps another Group's summation order: Group(..., split=other.split) over members
        # whose tiles hold other's rows gives those rows other's bits (with other's warps: same K-groups, warps).
        if split is None:
            split = max(1, min(8, round(TARGET_CTAS / tiles), groups // 4))
        elif split not in (1, 2, 3, 4, 6, 8) or split > max(1, groups // 4):
            raise ValueError(f"dmv13 split {split} is not admitted for {groups} K-groups")
        self.split = max(c for c in (1, 2, 3, 4, 6, 8) if c <= split)
        self.warps = 8 if self.split > 1 or (4 * tiles < 3 * TARGET_CTAS and groups >= 32) else 4
        # Tiles per CTA (tp) by 8-row tiles per pass (mt): two weight tiles share one CTA's activation loads. The
        # summation order is unchanged (bit-identical rows), so tp may differ by pass. At 4 warps and >=
        # TARGET_CTAS tiles, tp 2 wins for 2- and 4-tile passes (16 rows: head 169 -> 135 us, engram_wkv 43 ->
        # 35, wq_b 12.9 -> 11.2; 32 rows ~ -30 %) and for 1-tile passes below 1.75 TARGET_CTAS tiles (wq_b,
        # engram_wkv); it loses with fewer tiles, and is mixed or slower for 1-tile passes with more. 1-tile passes
        # (<= 8 rows) keep tp 1: node profiles of serving decode (2026-12-04, 8x V100 ETP4) measured tp 2 slower
        # there (6 rows: wq_b 11.2 -> 15.9 us, engram_wkv 25.4 -> 30.0; 8 rows 13.7 -> 16.2, 28.7 -> 30.3).
        wide = self.warps == 4 and tiles >= TARGET_CTAS
        self.tp = {1: 1, 2: 2 if wide else 1, 4: 2 if wide else 1}
        self.tiles = tiles
        scratch.reserve(tiles * self.split * 256 * 4 if self.split > 1 else 0, tiles)   # split > 1: tp 1
        self._codes = [m.codes for m in members]
        self._high = [m.high for m in members]
        self._scale = [m.scale for m in members]
        self._fmts = [m.fmt for m in members]

    @property
    def nbytes(self) -> int:
        return sum(m.nbytes for m in self.members)

    def _rows(self, x, outs, range_=None, krange=False):
        rows = x.shape[0]
        at = 0 if range_ is None else range_.data_ptr()
        native = extension()
        step = 32 if self.warps == 4 else 16     # 8 warps x 4 tiles exceeds the 96 KiB of shared memory
        for start in range(0, rows, step):
            part = x[start:start + step]
            count = part.shape[0]
            mt = 1 if count <= 8 else 2 if count <= 16 else 4
            native.dense_rows(part, self._codes, self._high, self._scale, [o[start:start + step] for o in outs],
                              self._fmts, self.widths, self.k, self.split, self.warps, self.scratch.ws,
                              self.scratch.cnt, self.tp[mt], mt, at, krange)

    def _gemm(self, x, member, out=None):
        """x @ member^T through the restore chunk, in bounded row chunks of the weights: FP16 from torch.matmul, or
        into FP32 ``out`` [rows, n] from cuBLAS's FP32 accumulator."""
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
            else:
                torch.mm(x, weight.t(), out_dtype=torch.float32, out=out[:, r0:r0 + count])
        if out is not None:
            return out
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _input(self, x):
        if x.dtype != torch.float16 or x.ndim != 2 or x.shape[1] != self.k or x.device != self.scratch.device:
            raise ValueError(f"dmv13 group expects FP16 [rows, {self.k}] on {self.scratch.device}")
        if x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
            x = x.contiguous() if not x.is_contiguous() else x.clone()
        return x

    def gemm(self, x, outs):
        """The GEMM band at any row count into caller-owned FP32 ``outs`` [rows, n_i]: no FP16 rounding of the
        outputs (cuBLAS FP16 operands, FP32 compute and output)."""
        x = self._input(x)
        if len(outs) != len(self.members) or any(
                o.dtype != torch.float32 or tuple(o.shape) != (x.shape[0], n) or o.device != x.device
                for o, n in zip(outs, self.widths)):
            raise ValueError(f"dmv13 group gemm needs FP32 outputs [{x.shape[0]}, n] for widths {self.widths}")
        for out, member in zip(outs, self.members):
            self._gemm(x, member, out)
        return outs

    def __call__(self, x, outs=None, *, max_rows: int = ROWS_BAND, range_=None, krange: bool = False):
        """``range_``: device int32 [lo, hi) (dense_rows band only, read when the launch runs): with ``krange`` only
        input columns lo..hi-1 contribute (the caller guarantees the others are zero in ``x``: the same values),
        otherwise only output rows [lo, hi) of every member are computed, the others +0; lo, hi multiples of 32."""
        x = self._input(x)
        rows = x.shape[0]
        if range_ is not None and (range_.dtype != torch.int32 or range_.numel() != 2 or range_.device != x.device
                                   or not range_.is_contiguous() or not 1 <= rows <= max_rows):
            raise ValueError("a dmv13 column range is a contiguous device int32 [2] of a dense_rows band call")
        if 1 <= rows <= max_rows:
            if outs is None:
                outs = [torch.empty(rows, n, dtype=torch.float16, device=x.device) for n in self.widths]
            self._rows(x, outs, range_, krange)
            return outs
        if outs is not None:
            raise ValueError("caller-owned outputs are admitted for the dense_rows band only")
        return [self._gemm(x, m) for m in self.members]


def q5k_rows(table: torch.Tensor, ids: torch.Tensor, first: int, out: torch.Tensor) -> torch.Tensor:
    """out[i] = FP16 decode of Q5_K row ``ids[i] - first`` of ``table`` when 0 <= ids[i] - first < rows, else +0."""
    extension().q5k_rows(table, ids, int(first), out)
    return out
