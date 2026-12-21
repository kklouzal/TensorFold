"""DeepSeek-V4.1 routed-expert decode MoE for SM70: expert-major integer-dot kernels for 1..64 rows a launch.

Port of the friend's 1Cat overlay patch 240 (EM3, extending patch 110 EM2); see ds41_decode_moe.cu for the
provenance, the kernels and the TensorFold changes. Operands are ``onecat_ds41.v41_experts``'s (one EP/ETP
rank's original GGUF expert bytes: FP16 x [M, 5120], int32 local ids and FP32 probabilities [M, 6],
and packed gate/up [E, intermediate, 20*block]. ETP4 uses intermediate=576 and down [E, 5120, 3*block]
with ``left`` in 0/64/128/192. The ETP4 result matches the six-row implementation bit for bit.
ETP2 uses intermediate=1152 and down [E, 5120, 5*block] with ``left`` in 0/128. ETP1 uses
intermediate=2304 and down [E, 5120, 9*block] with ``left`` 0. Each rank accumulates all its
quantized down groups before FP16 route rounding. All widths return FP16 [M, 5120] and follow
the same arithmetic stages (Q8_1 activations,
FP32 integer-dot sums in a fixed order, FP16 gate/up, clamped SwiGLU x probability, FP16 + Q8_1 down input,
FP16 per-route down rows, raw_down_unroute's FP32 route sum). Rows are independent (batch invariant: a row's
output does not depend on M, on the other rows or on the schedule variant). Routes with probability 0 are
dropped (exactly +-0 in the reference); a kept route's id outside [0, E) traps the device.

Graph contract: ``Workspace`` owns one fixed device buffer and the codebook tables (allocated and built at
construction, outside capture). ``experts`` enqueues 4 kernels (5 for non-fused small-M variants) per 64 rows
on the current stream with no allocation (``out`` given), no host synchronization and grids fixed by M, so a
call is capturable and replays with any routing. Calls on one workspace are stream-ordered: the workspace is
reused by the next call, so one stream (or explicit ordering) per workspace. The caller retains operands
until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

HIDDEN, ROWS, TOP = 5120, 576, 6
EXPERT_TYPES = (16, 17, 29)
MAX_ROWS = 64  # rows per launch sequence; more rows run in pieces of 64 (rows are independent)

# Variant schedule per weight type: [(first M, variant), ...] steps (gate/up "g<type>", down "d<type>").
# The friend's EM3 schedule (his dmoe-schedule.json, kept on 1017 evidence: gpuq/runs/em2-3, 2026-11-21) with the
# steps re-measured for the 1214 checkpoint on production's compact ETP4 down fragments
# (tests/cuda/bench_ds41_decode_moe_fragments.py; one V100 SXM2 at the 200 W cap, 2026-12-21; 1214 decode routing
# marginals of a serving run's expert-balance state, identity placement). M 1-3, 8-20 and 27-30 take the sweep's
# choices; every other M keeps the friend's (no established difference). M 6-7 (a C1 verify frame) keeps the friend's
# g17 20 / d17 16: the sweep's choice (-0.2 % there in this bench) made serving C1 rounds 0.1-0.2 % slower in two
# A B B A windows (ds41-1214 LEDGER "WINDOW ATT"). Whole experts_fragments calls summed over
# the 40 layers of rank 7 (EP half 1, slice 3), fresh routing, interleaved graph replays, us old -> new:
# M1 1627 -> 1588, M2 2246 -> 2228, M3 2886 -> 2872, M8 4984 -> 4963, M10 5823 -> 5794,
# M12 6583 -> 6557, M15 7780 -> 7747, M16 8218 -> 8139, M20 9668 -> 9550, M27 11982 -> 11951, M30 12892 -> 12833
# (rank 0 and prefill-marginal runs agree in sign at each of these M); weighted over M 1..64 (verify frames x2)
# -0.23 %. IQ1_M down (28 of 40 layers): variant 35 stays the fastest fragment reader at every M (5-9 %).
SCHEDULE = {
    "g16": [(1, 16), (2, 20), (3, 16), (4, 20), (6, 4)],
    "g17": [(1, 10), (2, 20), (8, 4), (24, 20), (27, 4), (32, 20)],
    "g29": [(1, 6), (2, 14), (3, 4), (4, 14), (8, 4), (24, 14), (27, 4), (32, 14)],
    "d16": [(1, 19), (2, 22), (20, 35), (24, 22), (27, 20), (30, 35), (32, 21)],
    "d17": [(1, 22), (2, 16), (3, 20), (6, 16), (10, 22), (12, 20), (15, 22), (16, 20), (24, 21), (27, 35), (32, 21)],
    "d29": [(1, 35)],
}


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DeepSeek-V4.1 decode experts require a Volta-enabled PyTorch build and SM70 device")
    here = Path(__file__).parent
    sources = [here / "ds41_decode_moe.cpp", here / "ds41_decode_moe.cu"]
    headers = [here / name for name in ("ds41_decode_moe_launch.h", "onecat_ds41_dp4a.cuh", "onecat_ds41_codebooks.cuh",
                                        "ds41_down_fragments.cuh", "ds41_down_fragment_pack.h")]
    flags = ["-O3"]  # onecat_ds41's (upstream's) options: the bit-exact reference is built with them
    return load_extension("tf_ds41_decode_moe_", sources, headers, seed=repr(flags).encode(), cuda_flags=flags)


def pick(kind, weight_type, rows, schedule=None):
    """The scheduled variant of ``kind`` ("g" gate/up, "d" down) for ``weight_type`` at ``rows`` (1..64)."""
    steps = (schedule or SCHEDULE)[f"{kind}{weight_type}"]
    variant = steps[0][1]
    for first, value in steps:
        if rows >= first:
            variant = value
    return variant


class Workspace:
    """One device's fixed decode-MoE workspace and codebook tables (construct before graph capture)."""

    def __init__(self, device, *, intermediate=ROWS):
        if type(intermediate) is not int or intermediate not in (ROWS, 2 * ROWS, 4 * ROWS):
            raise ValueError("V4.1 decode intermediate must be 576, 1152, or 2304")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("create the DeepSeek-V4.1 decode MoE workspace before graph capture")
        ext = extension()
        self.intermediate = intermediate
        self.buffer = torch.empty(ext.workspace_bytes(intermediate), dtype=torch.uint8, device=device)
        ext.init(self.buffer)

    def experts(self, x, ids, probabilities, gate, up, down, gate_type, down_type, left, *, out=None,
                schedule=None, fragment_down=False, shared=None, round_routed=None):
        """Routed experts for FP16 x [M >= 1, 5120], int32 top-6 local ids and FP32 probabilities.

        With fragment_down, the ETP4 down bank uses compact fragments of the original GGUF rows.
        The isolated shared epilogue returns the FP32 collective input, with an optional routed FP16 boundary
        selected by a capture-stable device flag. It owns its output allocation.
        """
        if gate_type not in EXPERT_TYPES or down_type not in EXPERT_TYPES:
            raise ValueError("V4.1 decode experts require IQ2_XXS/IQ2_XS/IQ1_M carriers")
        if fragment_down and self.intermediate != ROWS:
            raise ValueError("down fragments require ETP4")
        if shared is not None:
            if not fragment_down or out is not None or round_routed is None or shared.shape != x.shape:
                raise ValueError("shared combine requires down fragments, a separate shared row per input and round flag")
            out = torch.empty_like(x, dtype=torch.float32, memory_format=torch.contiguous_format)
        elif round_routed is not None:
            raise ValueError("round flag requires shared combine")
        elif out is None:
            out = torch.empty_like(x)
        ext = extension()
        if shared is not None:
            launch = ext.experts_fragments_shared
        elif fragment_down:
            def launch(*args):
                ext.experts_fragments(*args, False)
        else:
            launch = ext.experts
        rows = x.shape[0]
        for at in range(0, rows, MAX_ROWS):
            end = min(at + MAX_ROWS, rows)
            m = end - at
            if self.intermediate != ROWS and schedule is None:
                gate_variant = down_variant = 4  # fused gate/up and unstaged full-width down
            else:
                gate_variant = pick("g", gate_type, m, schedule)
                down_variant = pick("d", down_type, m, schedule)
            args = (self.buffer, out[at:end], x[at:end], ids[at:end], probabilities[at:end], gate, up, down,
                    int(gate_type), int(down_type), int(left), gate_variant, down_variant)
            if shared is None:
                launch(*args)
            else:
                launch(*args, shared[at:end], round_routed)
        return out
