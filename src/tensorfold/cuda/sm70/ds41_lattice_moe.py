"""DeepSeek-V4.1 routed-expert prefill on the friend's TurboMind lattice tensor-core GEMMs (SM70).

Vendored from the friend's 1Cat-vLLM production path (base 4d57473d, overlay patches 140 ds41_pf_moe + 340
ds41_kern340 with its measured rule; provenance and licenses in ds41_lattice/PROVENANCE and THIRD_PARTY_NOTICES):
per call the routes are sorted on the device. Each projection then either runs ONE TurboMind sm70 HMMA grouped GEMM
over every route of every local expert whose weight operand decodes the original IQ2_XXS / IQ2_XS / IQ1_M bytes in
its load stage (ds41_lattice/gguf_rows.cuh: the exact lattice packets and stats the transcode would have written;
gate|up from the whole GGUF rows, down from the compact ETP4 fragments or, without them, the whole GGUF blocks
covering the rank's K window [left, left + intermediate)), or, per tile of experts, transcodes the routed experts'
rows into the canonical lattice bank (``gguf_prefill_transcode_sm70``) and runs one canonical grouped GEMM per tile.
The direct GEMM has no per-call transcode (fixed) cost but repeats the decode for every 16/32-row M tile of an
expert, so ``DIRECT_ROUTES`` (measured) picks it up to a route count per projection and type. Tile variant +
swizzle per patch 340's rule; between the projections the clamped SwiGLU (FP16 hidden); the token output is the FP32
sum of its routes in top-k order, rounded to FP16.

Operands are ``onecat_ds41.v41_experts``'s (one EP/ETP rank's original GGUF expert bytes, FP16 x [M, 5120], int32
local ids in [0, E) and FP32 probabilities [M, 6]; probability-0 routes (other EP half) contribute nothing); the
output is the same FP16 [M, 5120] partial. Ids are the caller's invariant (Target.moe), not validated here.
TensorFold uses EP2 x ETP4, EP4 x ETP2 or EP8 x ETP1. Probability-0 routes sort behind a sentinel expert and
never enter the GEMMs. No host synchronization; operands and the workspace must outlive
current-stream completion.

Numerics (TensorFold's exact decode; the friend's patch 140 FP16 arithmetic was measured at about 2.6x the rel L2
error vs the FP32 oracle for <= 7% faster MoE and removed): every weight is ggml's FP32 dequantized value rounded
once to FP16 (the canonical stats keep the source FP16 block scale d and the integer sub-scale; the decode forms
(2s+1)/8 * signed grid exactly in FP16 and rounds once in the HMUL by d), gate/up leave the GEMM in FP32 into the
clamped SwiGLU (FP32), times the probability, rounded to FP16; down rounds per route to FP16; the token output is
the FP32 sum of its routes (the rounding points of the fused-WMMA path this replaced, ds41_prefill_moe, whose
outputs it matched bitwise in lat2-x1). K order is the kernel's (no split-K, the same for every tiling); the
GGUF-byte GEMMs are bitwise equal to the transcoded path (``transcoded=True`` forces it: the test oracle). FP16
overflow of a group's (largest) weight: a transcode flags it in ``Workspace.error`` per call (``check`` raises); the
banks the GEMMs decode directly are validated once at load by ``check_banks`` (afterwards only expert movement
writes them, swapping experts already validated on a rank of the same ETP lane and input cut).
"""

from functools import lru_cache
import hashlib
from pathlib import Path

import torch

HIDDEN, ROWS, TOP = 5120, 576, 6
ETP2_ROWS, ETP1_ROWS = 2 * ROWS, 4 * ROWS
LIMIT = 10.0
# GGUF type -> (canonical group, stats bytes per group and column) (patch 140 LATTICE).
LATTICE = {16: (32, 4), 17: (16, 4), 29: (16, 2)}
BLOCK = {16: 66, 17: 74, 29: 56}           # GGUF block bytes (256 values)
COMPACT = {16: 150, 17: 168, 29: 132}      # compact ETP4 down fragment row bytes (ds41_down_fragments.cuh)
FRAGMENT_VARIANT = {3: 0, 4: 1, 2: 2}      # canonical down variant -> fragment variant of the same CTA M / K
DOWN_ROWS_VARIANT = 3                      # + FRAGMENT_VARIANT: the whole-block down row variant of that tiling
# (projection, GGUF type) -> most routes per call (tokens x 6, both EP halves) for which a projection decodes the GGUF
# bytes in its GEMM (None: always); above, it transcodes per tile. Projections: "gu" gate|up rows, "dn" compact ETP4
# down fragments, "dr" whole-block down rows (ETP2/ETP1, ETP4 without fragments). One V100, 185 W, real rank banks of
# layers 20/22/23/24/27, uniform routing: gate|up and fragments (expert-fixed call 2, ETP4, A B B A): the direct GEMM
# wins at <= 2048 rows (12,288 routes) for every projection and type, and at 8192 rows only for IQ1_M gate|up (10.49
# vs 11.14 ms); at 4096 rows the rest tie or lose; 12,672 is the patch-340 rule's bucket edge above 12,288. Whole-block
# down rows (prefill2 calls 1-2, ETP4/ETP2/ETP1 cuts, full layers in rotated mirrored rounds against the same layer
# with the down limit at 12,672): direct is faster at 2560 and 3072 rows for every type (~2.5% of the layer), and at
# 4096 for IQ2_XXS / IQ1_M (IQ2_XS ties or loses); at 6144 IQ1_M loses ~1%. rotor-prompt call 1 (full layers, 4
# rotated mirrored rounds, direct / current policy): IQ2_XXS / IQ2_XS gate|up direct is faster at 2560 rows (ETP4
# 0.943-0.972, ETP2/ETP1 0.976-0.989) and 3072 (ETP4 0.965-0.980, ETP2/ETP1 0.982-0.985) on layers 22/23/27, and ties
# at 4096 (ETP4 0.995-1.005) -> gate|up 16/17 direct to 3072 rows; IQ1_M whole-block down direct is faster at 4608
# rows (ETP2/ETP1 layers 20/24: 0.986-0.993), mixed at 5120 (0.993-1.002), slower at 5632 (1.002-1.006); IQ2_XXS down
# is mixed at 4608 (0.996 / 1.003) -> down rows 29 direct to 4608 rows, 16 keeps 4096.
# EXF (2026-12-07, tests/cuda/deepseek_v41/ds41_direct_variant_bench.py: rank-0 ETP4 banks of layers 20/22/23/24/27,
# full layers, 3 rotated mirrored rounds, every arm bitwise equal to the transcoded oracle): IQ2_XXS compact down
# direct with tiling (7, 3) is faster at 2560 rows (layer 22: 0.959-0.964 per round) and 3072 (0.969-0.976), mixed at
# 4096 (0.985-0.996) -> ("dn", 16) direct to 3072 rows with DIRECT_TILING below; 17 / 29 lose there (1.004-1.040).
DIRECT_ROUTES = {("gu", 16): 3072 * TOP, ("gu", 17): 3072 * TOP, ("gu", 29): None,
                 ("dn", 16): 3072 * TOP, ("dn", 17): 12672, ("dn", 29): 12672,
                 ("dr", 16): 4096 * TOP, ("dr", 17): 3072 * TOP, ("dr", 29): 4608 * TOP}
TILE = 128          # experts per canonical tile (the friend's production VLLM_LOCAL_DS41_PF_MOE_TILE)
CTAS = 640          # transcode CTAs (patch 140 default)
# Fewest chunk rows for the lattice (below: Target.moe's EM3 decode experts): the friend's production
# VLLM_LOCAL_DS41_PF_MOE_MIN. K38 (ds41-short, tests/cuda/bench_ds41_moe_crossover.py on real 192-expert rank banks,
# 1 GPU, 180 W, 40-layer GPU ms): EM3 is faster than the lattice through 320 rows (128: 56.7 vs 139.3, 256: 118.0 vs
# 170.3; the lattice transcodes every touched expert per call, ~2.5 ms per layer) and the 8-rank prompt forward
# took 110.8 vs 143.4 ms at 128 rows, but EM3's Q8_1 activations put its output 1.2e-2 (rel L2) from the lattice's
# and the corpus prefill NLL moved d +0.016 (CI [-0.003, +0.041], short-s1): less accurate, so the lattice keeps
# every chunk from 128 rows. Below 128 the lattice is 2.4-3.5x slower than EM3 (no gain to buy with accuracy).
MIN_TOKENS = 128
# Patch 340 rule measured by the friend on his V100s (misc/ds41-knobs/kern340-rule.json, "enabled": 1 in his
# production runtime): (decoder, n, k) -> [(max routes per call, variant, swizzle)]. Routes per call are the
# chunk's token rows x 6 (his TP4 ranks route every token to their 384 experts; an EP2 rank sees half the routes on
# half the experts, the same routes per expert).
RULE = {
    (16, 1152, 5120): [(3456, 6, 0), (6528, 7, 0), (12672, 7, 0), (1 << 30, 7, 0)],
    (16, 5120, 576): [(3456, 6, 3), (6528, 7, 0), (12672, 3, 2), (1 << 30, 3, 2)],
    (17, 1152, 5120): [(3456, 6, 0), (6528, 7, 0), (12672, 7, 0), (1 << 30, 7, 0)],
    (17, 5120, 576): [(3456, 6, 3), (6528, 3, 1), (12672, 3, 2), (1 << 30, 3, 2)],
    (29, 1152, 5120): [(3456, 6, 0), (6528, 7, 0), (12672, 7, 2), (1 << 30, 7, 0)],
    (29, 5120, 576): [(3456, 6, 3), (6528, 3, 0), (12672, 3, 2), (1 << 30, 3, 3)],
}

_HERE = Path(__file__).parent
_VENDOR = _HERE / "ds41_lattice"


@lru_cache(maxsize=1)
def extension():
    from tensorfold.cuda import build

    from .source_cache import stage_sources

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DeepSeek-V4.1 lattice prefill experts require a Volta-enabled PyTorch build and SM70")
    # Tensor checks and bindings are host C++ (.cpp); the .cu files include no torch headers (one kernel .cu
    # rebuilds without the ~100 s torch parse).
    sources = [_HERE / "ds41_lattice_moe.cpp", _HERE / "ds41_lattice_moe.cu",
               *(_VENDOR / n for n in ("ds41kern_op.cpp", "ds41kern_op.cu", "ds41kern_t16.cu", "ds41kern_t17.cu",
                                       "ds41kern_t29.cu", "gguf_prefill_transcode_sm70.cpp",
                                       "gguf_prefill_transcode_sm70.cu")),
               _VENDOR / "turbomind" / "kernels" / "gemm" / "kernel.cu"]
    headers = sorted(p for p in _VENDOR.rglob("*") if p.suffix in (".h", ".cuh"))
    headers += [_HERE / "ds41_down_fragments.cuh", _HERE / "ds41_lattice_moe_launch.h"]
    # The friend's kern340/src/build.sh flags (default FMA contraction, like his build); TurboMind uses the CUDA
    # half/bfloat16 operators that Torch's extension defaults disable.
    flags = ["-O3", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-DENABLE_SM70_TURBOMIND=1",
             "-DNDEBUG", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
             "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"]
    identity = hashlib.sha256(repr(flags).encode())
    for path in [*sources, *headers]:
        identity.update(str(path.relative_to(_HERE)).encode() + b"\0" + path.read_bytes())
    staged = stage_sources(sources, headers=headers)
    return build.load("tf_ds41_lattice_moe_" + identity.hexdigest()[:20], staged, need=(7, 0),
                      extra_cflags=["-O3"], extra_cuda_cflags=flags)


def prepare():
    """Build/load the extension before serving (otherwise the first call does)."""
    return extension()


def canonical(kind, n, k):
    """(group, weight bytes, stats bytes) of one expert's canonical bank [n, k] (patch 140 ``canonical``)."""
    group, stat = LATTICE[kind]
    if k % group or n % 32:
        raise ValueError(f"lattice bank {kind}: n {n} / k {k} not aligned")
    return group, n * k // 4, k // group * n * stat


# The exact decode's instantiations (ds41kern_variants.cuh) of the rule's tilings (the friend's patch-340 variant
# numbers 3/6/7): FP32-output gate|up, FP16 down.
EXACT = {1152: {6: 0, 7: 1}, 5120: {3: 2, 6: 3, 7: 4}}


# The GGUF-byte GEMMs' own tilings where the EXF bench (above) beat RULE's at ETP4 shapes only (the bench's banks):
# (projection, GGUF type) -> [(fewest routes, most routes, patch-340 variant, swizzle)]. IQ1_M gate|up above 4096 rows
# (8192: layer 20 0.972-0.982 per round with (7, 2) vs RULE's (7, 0); 4096: 0.988-1.005, kept); IQ2_XXS fragments
# beyond RULE's 12,672-route bucket edge up to the raised direct limit.
DIRECT_TILING = {("gu", 29): ((4096 * TOP + 1, 1 << 30, 7, 2),), ("dn", 16): ((12672 + 1, 3072 * TOP, 7, 3),)}


def pick_direct(projection, decoder, n, k, routes):
    """``pick`` for a GGUF-byte (direct) GEMM: DIRECT_TILING's tiling at the ETP4 shapes it was measured on."""
    if (n, k) in ((2 * ROWS, HIDDEN), (HIDDEN, ROWS)):
        for low, high, variant, swizzle in DIRECT_TILING.get((projection, decoder), ()):
            if low <= routes <= high:
                return EXACT[n][variant], swizzle
    return pick(decoder, n, k, routes)


def pick(decoder, n, k, routes):
    # Use the corresponding ETP4 exact tile as the initial schedule for wider shards.
    # Native GEMM receives the actual dimensions and retains its original K order.
    if k == HIDDEN and n in (2 * ETP2_ROWS, 2 * ETP1_ROWS):
        n = 2 * ROWS
    elif n == HIDDEN and k in (ETP2_ROWS, ETP1_ROWS):
        k = ROWS
    for max_routes, variant, swizzle in RULE[(decoder, n, k)]:
        if routes <= max_routes:
            return EXACT[n][variant], swizzle
    raise AssertionError("the last rule bucket is unbounded")


class Workspace:
    """One rank's lattice prefill state, allocated at construction so the KV pool can be sized after it: ONE
    canonical bank for ``tile`` experts of either projection (the largest format; the gate|up GEMM has read it before
    the down transcode overwrites it, in stream order), its TurboMind (pointer, ld) tables, the per-expert tables of
    the banks the GGUF-byte GEMMs decode directly, and the transcode error word. ``scratch``: the bank, reused for
    expert movement. Owned by its Target; one forward at a time (current stream)."""

    def __init__(self, device, tile=TILE, *, intermediate=ROWS):
        if type(intermediate) is not int or intermediate not in (ROWS, ETP2_ROWS, ETP1_ROWS):
            raise ValueError("lattice prefill workspace requires 576, 1152 or 2304 intermediate columns")
        self.tile, self.intermediate = tile, intermediate
        per_expert = max(sum(canonical(t, n, k)[1:]) for t in LATTICE
                         for n, k in ((2 * intermediate, HIDDEN), (HIDDEN, intermediate)))
        self.bank = self.scratch = torch.empty(tile * per_expert, dtype=torch.uint8, device=device)
        self.error = torch.zeros(1, dtype=torch.int32, device=device)
        self.tables = {}
        self.direct = {}
        self.slots = torch.arange(tile, dtype=torch.int64, device=device)

    @property
    def nbytes(self):
        return self.bank.numel()

    def table(self, key, kind, n, k):
        found = self.tables.get((key, kind))
        if found is None:
            _, wbytes, sbytes = canonical(kind, n, k)
            buffer = self.bank
            weights, stats = buffer[:self.tile * wbytes], buffer[self.tile * wbytes:self.tile * (wbytes + sbytes)]
            pair = []
            for base, stride, ld in ((weights, wbytes, 32 * k), (stats, sbytes, n)):
                t = torch.empty(self.tile, 2, dtype=torch.int64, device=buffer.device)
                t[:, 0] = base.data_ptr() + self.slots * stride
                t[:, 1] = ld
                pair.append(t.view(torch.uint8).flatten())
            found = self.tables[(key, kind)] = (weights, stats, wbytes, sbytes, pair[0], pair[1])
        return found

    # The direct GEMMs' tables are keyed by the banks' storage: the banks are the loader's immutable tensors
    # (expert movement rewrites their bytes in place, never their addresses); a table keeps its banks alive.
    def rows(self, gate, up, kind):
        """Gate|up: (gate row pointer, row bytes) [E * 16] uint8 and int64 [E] up row bases."""
        key = ("rows", gate.data_ptr(), up.data_ptr(), tuple(gate.shape), kind)
        found = self.direct.get(key)
        if found is None:
            experts_n, rows, row_bytes = gate.shape
            if (gate.dtype != torch.uint8 or up.dtype != torch.uint8 or up.shape != gate.shape
                    or not gate.is_contiguous() or not up.is_contiguous() or row_bytes != HIDDEN // 256 * BLOCK[kind]
                    or gate.data_ptr() % 8 or up.data_ptr() % 8 or row_bytes % 8 or rows != self.intermediate):
                raise ValueError("lattice GGUF-row gate|up requires contiguous 8-byte aligned uint8 "
                                 f"[E, {self.intermediate}, 5120 / 256 * block] banks")
            experts = torch.arange(experts_n, dtype=torch.int64, device=gate.device)
            table = torch.empty(experts_n, 2, dtype=torch.int64, device=gate.device)
            table[:, 0] = gate.data_ptr() + experts * gate.stride(0)
            table[:, 1] = row_bytes
            second = up.data_ptr() + experts * up.stride(0)
            found = self.direct[key] = (table.view(torch.uint8).flatten(), second, gate, up)
        return found[:2]

    def fragments(self, down, kind, left):
        """Down: (fragment row pointer, row bytes | left / 32 << 16) [E * 16] uint8 of compact ETP4 fragments."""
        key = ("fragments", down.data_ptr(), tuple(down.shape), kind, left)
        found = self.direct.get(key)
        if found is None:
            experts_n, rows, row_bytes = down.shape
            # Aligned 8-byte loads stay inside an 8-byte aligned bank whose size is a multiple of 8.
            if (down.dtype != torch.uint8 or not down.is_contiguous() or rows != HIDDEN
                    or row_bytes not in (COMPACT[kind], (COMPACT[kind] + 15) // 16 * 16) or down.data_ptr() % 8
                    or down.numel() % 8 or type(left) is not int or left not in (0, 64, 128, 192)
                    or self.intermediate != ROWS):
                raise ValueError("lattice compact down requires contiguous 8-byte aligned uint8 [E, 5120, compact "
                                 "row bytes] ETP4 fragments of a 0/64/128/192 input cut")
            experts = torch.arange(experts_n, dtype=torch.int64, device=down.device)
            table = torch.empty(experts_n, 2, dtype=torch.int64, device=down.device)
            table[:, 0] = down.data_ptr() + experts * down.stride(0)
            table[:, 1] = row_bytes | (left // 32) << 16
            found = self.direct[key] = (table.view(torch.uint8).flatten(), down)
        return found[0]

    def down_rows(self, down, kind, left):
        """Down: (row pointer, row bytes | left / 32 << 16) [E * 16] uint8 of the whole GGUF blocks covering input
        columns [left, left + intermediate) (weights.Loader.expert_bank without compact fragments)."""
        key = ("down rows", down.data_ptr(), tuple(down.shape), kind, left)
        found = self.direct.get(key)
        if found is None:
            experts_n, rows, row_bytes = down.shape
            if (down.dtype != torch.uint8 or not down.is_contiguous() or rows != HIDDEN or row_bytes % BLOCK[kind]
                    or row_bytes >= 1 << 16 or down.data_ptr() % 8 or down.numel() % 8 or type(left) is not int
                    or left < 0 or left % 64 or left + self.intermediate > row_bytes // BLOCK[kind] * 256):
                raise ValueError("lattice down rows require contiguous 8-byte aligned uint8 [E, 5120, whole blocks] "
                                 "covering the input cut [left, left + intermediate), left a multiple of 64")
            experts = torch.arange(experts_n, dtype=torch.int64, device=down.device)
            table = torch.empty(experts_n, 2, dtype=torch.int64, device=down.device)
            table[:, 0] = down.data_ptr() + experts * down.stride(0)
            table[:, 1] = row_bytes | (left // 32) << 16
            found = self.direct[key] = (table.view(torch.uint8).flatten(), down)
        return found[0]

    def check(self):
        """Raise if any transcode since construction met an FP16 scale overflow (synchronizes)."""
        if int(self.error.item()):
            raise RuntimeError("DeepSeek-V4.1 lattice prefill transcode: an FP16 block scale overflowed")


def check_banks(gate_up=(), fragments=(), down_rows=()):
    """Raise if any group of the banks the GEMMs decode directly has a weight that overflows FP16 (the transcode's
    check, once per loaded bank; one synchronization). gate_up: (gate, up, kind); fragments: (down, kind, left);
    down_rows: (down, kind, left, intermediate), only the input cut's groups (the ones the transcode decodes)."""
    error = None
    ext = extension()
    rows = [(b, kind, 0, HIDDEN) for gate, up, kind in gate_up for b in (gate, up)] + list(down_rows)
    for bank, kind, left, columns in rows + [(down, kind, left, None) for down, kind, left in fragments]:
        if error is None:
            error = torch.zeros(1, dtype=torch.int32, device=bank.device)
        if columns is None:
            ext.check_fragments(bank, kind, left, error)
        else:
            ext.check_rows(bank, kind, left, columns, error)
    if error is not None and int(error.item()):
        raise RuntimeError("DeepSeek-V4.1 lattice prefill experts: an FP16 block scale overflowed")


def experts(x, ids, probabilities, gate, up, down, gate_type, down_type, left, workspace, *, out=None,
            fragment_down=False, fp32_sp_rows=None, transcoded=False):
    """Routed experts for FP16 x [M, 5120], top-6 local ids/probabilities -> FP16 [M, 5120] (numerics: see the
    module docstring). With fragment_down, the ETP4 down bank holds compact fragments of the original GGUF rows,
    otherwise the whole GGUF blocks covering the input cut [left, left + intermediate). transcoded: both projections
    per tile through the canonical bank (the test oracle)."""
    tokens = x.shape[0]
    if fp32_sp_rows is not None and (out is not None or not fragment_down or not 1024 <= tokens <= 8192
                                     or type(fp32_sp_rows) is not int or fp32_sp_rows != (tokens + 7) // 8 * 8):
        raise ValueError("a padded FP32 SP output requires the compact ETP4 grouped prefill path")
    if gate_type not in LATTICE or down_type not in LATTICE:
        raise ValueError("V4.1 lattice prefill experts require IQ2_XXS/IQ2_XS/IQ1_M carriers")
    experts_n, inter = gate.shape[0], gate.shape[1]
    if fragment_down and inter != ROWS:
        raise ValueError("down fragments require ETP4")
    routes = tokens * TOP
    if (inter != workspace.intermediate or x.shape[1] != HIDDEN or ids.shape != (tokens, TOP)
            or down.shape[:2] != (experts_n, HIDDEN)):
        raise ValueError("V4.1 lattice prefill: [E, intermediate, bytes] gate/up matching workspace, "
                         "[E, 5120, bytes] down, top-6 routes")
    ext = extension()
    device = x.device
    flat = torch.where(probabilities.reshape(-1) != 0, ids.reshape(-1), experts_n).to(torch.int32)
    ordered, order = torch.sort(flat, stable=True)
    offsets = torch.searchsorted(ordered, torch.arange(experts_n + 1, dtype=torch.int32, device=device),
                                 out_int32=True)
    valid = offsets[experts_n:]
    rows = torch.empty(routes, dtype=torch.int32, device=device)
    inverse = torch.empty(routes, dtype=torch.int32, device=device)
    ext.rows(order, rows, inverse, TOP)
    weights = probabilities.reshape(-1).contiguous()

    def tiles(key, kind, n, k, k_offset, src0, src1, source, indices, result, transcode):
        """Per tile of experts: transcode the routed experts' rows into the canonical bank, one grouped GEMM."""
        tile = workspace.tile
        plan = [(first, min(tile, experts_n - first)) for first in range(0, experts_n, tile)]
        lists = torch.empty(len(plan) * tile, dtype=torch.int32, device=device)
        counts = torch.empty(len(plan), dtype=torch.int32, device=device)
        ext.tile_lists(offsets, lists, counts, experts_n, tile)
        lists = lists.view(len(plan), tile)
        group = LATTICE[kind][0]
        bank_w, bank_s, wbytes, sbytes, wt, st = workspace.table(key, kind, n, k)
        variant, swizzle = pick(kind, n, k, routes)
        for index, (first, count) in enumerate(plan):
            transcode(bank_w, bank_s, wbytes, sbytes, src0[first:first + count],
                      None if src1 is None else src1[first:first + count], lists[index],
                      counts[index:index + 1], CTAS, kind, n, k, k_offset, workspace.error)
            ext.lattice_gemm(result, source, offsets[first:first + count + 1], wt[:count * 16], st[:count * 16],
                             kind, n, count, group, indices, variant, swizzle)

    def direct(projection, kind):
        limit = DIRECT_ROUTES[(projection, kind)]
        return not transcoded and (limit is None or routes <= limit)

    proj = torch.empty(routes, 2 * inter, dtype=torch.float32, device=device)
    if not direct("gu", gate_type):
        tiles("gu", gate_type, 2 * inter, HIDDEN, 0, gate, up, x.contiguous(), rows, proj, ext.transcode)
    else:
        table, second = workspace.rows(gate, up, gate_type)
        variant, swizzle = pick_direct("gu", gate_type, 2 * inter, HIDDEN, routes)
        ext.lattice_gemm_rows(proj, x.contiguous(), offsets, table, second, gate_type, 2 * inter, experts_n,
                              LATTICE[gate_type][0], rows, variant, swizzle)
    hidden = torch.empty(routes, inter, dtype=torch.float16, device=device)
    ext.swiglu(proj, weights, order, valid, hidden, LIMIT)
    del proj
    down_rows = torch.empty(routes, HIDDEN, dtype=torch.float16, device=device)
    if direct("dn" if fragment_down else "dr", down_type):
        variant, swizzle = pick_direct("dn" if fragment_down else "dr", down_type, HIDDEN, inter, routes)
        if fragment_down:
            table, variant = workspace.fragments(down, down_type, int(left)), FRAGMENT_VARIANT[variant]
        else:
            table = workspace.down_rows(down, down_type, int(left))
            variant = DOWN_ROWS_VARIANT + FRAGMENT_VARIANT[variant]
        ext.lattice_gemm_down(down_rows, hidden, offsets, table, down_type, experts_n, LATTICE[down_type][0], variant,
                              swizzle)
    else:
        tiles("dn", down_type, HIDDEN, inter, int(left), down, None, hidden, None, down_rows,
              ext.transcode_down_fragments if fragment_down else ext.transcode)
    if fp32_sp_rows is not None:
        # Allocate the collective send at combine, after the larger gate/up operands retire.
        send = torch.empty((fp32_sp_rows, HIDDEN), dtype=torch.float32, device=device)
        ext.combine_fp32_sp(down_rows, inverse, valid, send[:tokens])
        send[tokens:].zero_()
        return send
    if out is None:
        out = torch.empty_like(x)
    ext.combine(down_rows, inverse, valid, out, TOP)
    return out
