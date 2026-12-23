"""DeepSeek-V4.1 router of up to ``MAX_TOKENS`` decode rows in one launch on SM70 (``ds41_route.cu``): the gate
projection (``mhc.fp32_projection``) and ``band.route_local`` in one kernel, whose 80 CTAs meet once inside it between
the two. A token's routes do not depend on the tokens beside it. Exact products on the tensor cores and FP32 sums in a
fixed tree (not the separate kernels' bits); softplus through log1p, as torch. The launch can make this rank's part of the
shared expert beside the routes (``SharedExpert``; ``ds41_dense``'s products of Q5_K planes, gate and up not rounded).

A call allocates its outputs and partials from the current stream's caching allocator and enqueues one kernel;
graph-capturable once the extension is built (``prepare``). ``meeting``: the counter of the lane's meeting kernels
(``ds41_hc.gate``), one per device and stream order. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

EXPERTS, HIDDEN, MAX_TOKENS = 384, 5120, 80
INNER, MAX_SHARED_TOKENS, Q5K = 288, 64, 1      # the shared expert's hidden values a rank holds; ds41_dense's plane format
CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 router requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_route.cpp", here / "ds41_route.cu"]
    headers = [here / name for name in (
        "ds41_route_launch.h", "ds41_meeting.cuh", "ds41_meeting.h", "ds41_row_ops.cuh", "ds41_dense_planes.cuh",
        "ds41_dense_launch.h", "onecat_dmv13_core.cuh", "rotorquant_q4.cuh", "rotorquant_q4_tables.cuh")]
    return load_extension("tf_ds41_route_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class SharedExpert:
    """A layer's part of the shared expert as ``route`` takes it, from its ``ds41_dense.Group``s of gate and up and of down.
    ``meetings``: INT64 [2], zero before the first launch, only for these launches of one stream order."""

    def __init__(self, gate_up, down, meetings):
        self.planes = tuple((m.codes, m.high, m.scale) for m in (*gate_up.members, *down.members))
        self.meetings = meetings

    @staticmethod
    def admits(gate_up, down):
        members = *getattr(gate_up, "members", ()), *getattr(down, "members", ())
        return [(m.n, m.k, m.fmt) for m in members] == [(INNER, HIDDEN, Q5K), (INNER, HIDDEN, Q5K), (HIDDEN, INNER, Q5K)]


def route(x, gate, shift, bias, top_k, scale, first, count, *, meeting, expert_to_local=None, expert_counts=None,
          expert_sample=None, req_slot=None, token_req=None, scratch_slot=0, shared=None):
    """(local ids INT32, weights FP32) [M, top_k] of FP16 ``x`` [M, 5120]; ``shift``: ``ds41_gate.fp16_shift(gate)``
    (not None); the other operands as ``band.route_local``. With ``shared`` (``SharedExpert``; M <= 64) also this rank's rows
    of the shared expert, FP16 [M, 5120]."""
    native, tokens = extension(), x.shape[0]
    empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=x.device)
    local, weights = empty(tokens, top_k, dtype=torch.int32), empty(tokens, top_k)
    part = None if shared is None else (*shared.planes, torch.empty_like(x), empty(native.PRODUCTS),
                                        empty(tokens, INNER, dtype=torch.float16), shared.meetings)
    native.route(x, gate, bias, empty(tokens, native.PARTS, EXPERTS), local, weights, meeting, scale, first,
                 count, expert_to_local, expert_counts, expert_sample, req_slot, token_req, scratch_slot, shift, part)
    return (local, weights) if shared is None else (local, weights, part[3])
