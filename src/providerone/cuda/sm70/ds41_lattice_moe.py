"""DeepSeek-V4.1 routed experts of prompt rows: tensor-core GEMMs grouped by expert (SM70).

One call: the routes are sorted by expert on the device; gate and up of every route run as one grouped GEMM; the clamped SwiGLU
makes the FP16 hidden rows; down runs as the second GEMM; a token's output is the FP32 sum of its routes in top-k order,
rounded to FP16. The GEMMs are TurboMind's sm70 kernels as 1Cat-vLLM forked them (sources, changes and licenses:
ds41_lattice/NOTICE.txt), with ProviderOne's weight operand: the thread that multiplies a column loads that column's GGUF
fields and decodes them in its registers (ds41_lattice/gguf_rows.cuh, turbomind/kernels/gemm/lattice_exact.h). So weights
have no other form in memory, and a call needs no buffer but its rows.

Operands are ``onecat_ds41.v41_experts``'s (one EP/ETP rank's GGUF expert weights, FP16 x [M, 5120], int32 local ids in
[0, E) and FP32 probabilities [M, 6]); the output is the same FP16 [M, 5120] partial. Gate, up and an ETP4 rank's down
fragments lie in the order of ``ds41_expert_planes``; down at ETP2 and ETP1 is the whole GGUF blocks that cover the rank's
input columns [left, left + intermediate). Ids are the caller's invariant (Target.moe), not validated here. Probability-0
routes (experts of the other ranks) sort behind a sentinel expert and never enter the GEMMs. No host synchronization;
operands and tables must outlive current-stream completion.

Numerics. Every weight is ggml's FP32 dequantized value rounded once to FP16. Gate and up leave their GEMM in FP32 into the
SwiGLU (FP32), times the probability, rounded to FP16; down rounds to FP16 per route. An output's K order is the kernel's (no
split) and the same for every tile height, so outputs do not depend on ``TILES``. (The FP16 decode arithmetic of the
original had about 2.6 times the relative error against an FP32 oracle.) ``check_banks`` verifies once, at load, that no weight
overflows FP16; afterwards only expert movement writes the banks, with experts already checked on a rank of the same ETP lane.
"""

from functools import lru_cache
import hashlib
from pathlib import Path

import torch

HIDDEN, ROWS, TOP = 5120, 576, 6
LIMIT = 10.0
BLOCK = {16: 66, 17: 74, 29: 56}           # GGUF block bytes (256 values)
COMPACT = {16: 150, 17: 168, 29: 132}      # ETP4 down fragment row bytes (ds41_down_fragment_pack.h)
# Fewest chunk rows for these experts (below: Target.moe's decode experts). The decode experts' INT8 activations put their
# output 1.2e-2 (rel L2) from the FP16 activations' here, and the corpus prefill NLL moved +0.016 (CI [-0.003, +0.041]): less
# accurate, so every chunk from 128 rows runs here. Below 128 rows the decode experts are the faster path.
MIN_TOKENS = 128
# (most chunk rows, rows of a GEMM tile). Every expert's last tile is partly empty, so few rows want low tiles; a tile decodes
# its weights once, so many rows want high ones. One height for both GEMMs, all formats and every ETP: V100, 200 W, 192 real
# experts at ETP4 and 96 at ETP2, even and skewed (log-normal) loads, 2026-12-30. Tiles of 40 and 64 rows were not better.
TILES = ((384, 8), (896, 16), (1280, 24), (4608, 32), (1 << 30, 48))

_HERE = Path(__file__).parent
_VENDOR = _HERE / "ds41_lattice"


@lru_cache(maxsize=1)
def extension():
    from providerone.cuda import build

    from .source_cache import stage_sources

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DeepSeek-V4.1 lattice prefill experts require a Volta-enabled PyTorch build and SM70")
    # Tensor checks and bindings are host C++ (.cpp); the .cu files include no torch headers (one kernel .cu
    # rebuilds without the ~100 s torch parse).
    sources = [_HERE / "ds41_lattice_moe.cpp", _HERE / "ds41_lattice_moe.cu",
               *(_VENDOR / n for n in ("ds41kern_op.cpp", "ds41kern_op.cu", "ds41kern_t16.cu", "ds41kern_t17.cu",
                                       "ds41kern_t29.cu")),
               _VENDOR / "turbomind" / "kernels" / "gemm" / "kernel.cu"]
    headers = sorted(p for p in _VENDOR.rglob("*") if p.suffix in (".h", ".cuh"))
    headers += [_HERE / "ds41_expert_planes.cuh", _HERE / "ds41_lattice_moe_launch.h"]
    # The friend's kern340/src/build.sh flags (default FMA contraction, like his build); TurboMind uses the CUDA
    # half/bfloat16 operators that Torch's extension defaults disable.
    flags = ["-O3", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-DENABLE_SM70_TURBOMIND=1",
             "-DNDEBUG", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
             "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"]
    identity = hashlib.sha256(repr(flags).encode())
    for path in [*sources, *headers]:
        identity.update(str(path.relative_to(_HERE)).encode() + b"\0" + path.read_bytes())
    staged = stage_sources(sources, headers=headers)
    return build.load("p1_ds41_lattice_moe_" + identity.hexdigest()[:20], staged, need=(7, 0),
                      extra_cflags=["-O3"], extra_cuda_cflags=flags)


def prepare():
    """Build/load the extension before serving (otherwise the first call does)."""
    return extension()


class Tables:
    """Where the GEMMs find each expert's weights: int64 [E, 2] of its address in a bank and the kernel's word for the place in
    it (ds41_lattice/gguf_rows.cuh), made at a bank's first use. Keyed by the banks' storage: they are the loader's (expert
    movement rewrites their bytes in place, never their addresses), and a table keeps its banks alive. Owned by its Target."""

    def __init__(self):
        self._made = {}

    @staticmethod
    def _addresses(bank):
        return bank.data_ptr() + torch.arange(bank.shape[0], dtype=torch.int64, device=bank.device) * bank.stride(0)

    def _table(self, bank, word):
        return torch.stack((self._addresses(bank), torch.full((bank.shape[0],), word, dtype=torch.int64, device=bank.device)), 1)

    def gate_up(self, gate, up, kind):
        """(table of gate, int64 [E] addresses of up); the word: a bank's tiles of 4 rows."""
        key = (gate.data_ptr(), up.data_ptr(), tuple(gate.shape), kind)
        found = self._made.get(key)
        if found is None:
            rows = gate.shape[1]
            for bank in (gate, up):
                if (bank.dtype != torch.uint8 or bank.shape != gate.shape or not bank.is_contiguous() or bank.data_ptr() % 8
                        or rows not in (ROWS, 2 * ROWS, 4 * ROWS) or bank.shape[2] != HIDDEN // 256 * BLOCK[kind]):
                    raise ValueError("lattice gate|up requires contiguous 8-byte aligned uint8 [E, 576 / 1152 / 2304, "
                                     "5120 / 256 * block] banks")
            found = self._made[key] = (self._table(gate, rows // 4), self._addresses(up), gate, up)
        return found[:2]

    def down(self, down, kind, left, intermediate):
        """Table of down for input columns [left, left + intermediate); the word: left / 32, whole-block rows' from bit 16 on
        and the row bytes below."""
        key = (down.data_ptr(), tuple(down.shape), kind, left, intermediate)
        found = self._made.get(key)
        if found is None:
            row_bytes = down.shape[2]
            fragments = intermediate == ROWS
            holds = (row_bytes == COMPACT[kind] and left < 256 if fragments else
                     row_bytes % BLOCK[kind] == 0 and row_bytes < 1 << 16 and left + intermediate <= row_bytes // BLOCK[kind] * 256)
            # Aligned 8-byte loads stay inside an 8-byte aligned bank whose size is a multiple of 8.
            if (down.dtype != torch.uint8 or not down.is_contiguous() or down.shape[1] != HIDDEN or down.data_ptr() % 8
                    or down.numel() % 8 or type(left) is not int or left < 0 or left % 64 or not holds):
                raise ValueError("lattice down requires contiguous 8-byte aligned uint8 [E, 5120, bytes] of an ETP4 fragment or "
                                 "of whole blocks that cover the input cut [left, left + intermediate), left a multiple of 64")
            word = left // 32 if fragments else row_bytes | left // 32 << 16
            found = self._made[key] = (self._table(down, word), down)
        return found[0]


def check_banks(gate_up=(), down=()):
    """Raise if a weight of the loaded banks is not finite in FP16 (one synchronization). gate_up: (gate, up, kind); down:
    (bank, kind, left, intermediate), of which only the input cut's columns count."""
    banks = [(bank, kind, 0, HIDDEN) for gate, up, kind in gate_up for bank in (gate, up)] + list(down)
    if not banks:
        return
    ext = extension()
    error = torch.zeros(1, dtype=torch.int32, device=banks[0][0].device)
    for bank, kind, left, columns in banks:
        ext.check(bank, kind, left, columns, error)
    if int(error.item()):
        raise RuntimeError("DeepSeek-V4.1 lattice prefill experts: a weight overflowed FP16")


def experts(x, ids, probabilities, gate, up, down, gate_type, down_type, left, tables, *, fp32_sp_rows=None):
    """Routed experts for FP16 x [M, 5120], top-6 local ids/probabilities -> FP16 [M, 5120] (see the module docstring).
    ``fp32_sp_rows`` (ETP4): instead the FP32 rows of a reduce-scatter send buffer of that many rows, zero from M on."""
    tokens = x.shape[0]
    experts_n, inter = gate.shape[0], gate.shape[1]
    if fp32_sp_rows is not None and (inter != ROWS or not MIN_TOKENS <= tokens <= 8192
                                     or type(fp32_sp_rows) is not int or fp32_sp_rows != (tokens + 7) // 8 * 8):
        raise ValueError("a padded FP32 SP output requires the ETP4 grouped prefill path")
    if gate_type not in BLOCK or down_type not in BLOCK:
        raise ValueError("V4.1 lattice prefill experts require IQ2_XXS/IQ2_XS/IQ1_M carriers")
    if x.shape[1] != HIDDEN or ids.shape != (tokens, TOP) or down.shape[:2] != (experts_n, HIDDEN):
        raise ValueError("V4.1 lattice prefill: [E, intermediate, bytes] gate/up, [E, 5120, bytes] down, top-6 routes")
    ext = extension()
    device = x.device
    routes = tokens * TOP
    flat = torch.where(probabilities.reshape(-1) != 0, ids.reshape(-1), experts_n).to(torch.int32)
    ordered, order = torch.sort(flat, stable=True)
    offsets = torch.searchsorted(ordered, torch.arange(experts_n + 1, dtype=torch.int32, device=device), out_int32=True)
    valid = offsets[experts_n:]
    rows = torch.empty(routes, dtype=torch.int32, device=device)
    inverse = torch.empty(routes, dtype=torch.int32, device=device)
    ext.rows(order, rows, inverse, TOP)
    tile = next(height for most, height in TILES if tokens <= most)

    projected = torch.empty(routes, 2 * inter, dtype=torch.float32, device=device)
    table, second = tables.gate_up(gate, up, gate_type)
    ext.gemm_gate_up(projected, x, offsets, table, second, rows, gate_type, tile)
    hidden = torch.empty(routes, inter, dtype=torch.float16, device=device)
    ext.swiglu(projected, probabilities.reshape(-1).contiguous(), order, valid, hidden, LIMIT)
    del projected
    down_rows = torch.empty(routes, HIDDEN, dtype=torch.float16, device=device)
    ext.gemm_down(down_rows, hidden, offsets, tables.down(down, down_type, int(left), inter), down_type, tile)
    if fp32_sp_rows is not None:
        # Allocate the collective send at combine, after the larger gate/up operands retire.
        send = torch.empty((fp32_sp_rows, HIDDEN), dtype=torch.float32, device=device)
        ext.combine_fp32_sp(down_rows, inverse, valid, send[:tokens])
        send[tokens:].zero_()
        return send
    out = torch.empty_like(x)
    ext.combine(down_rows, inverse, valid, out, TOP)
    return out
