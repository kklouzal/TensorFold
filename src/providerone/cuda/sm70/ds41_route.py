"""DeepSeek-V4.1 router of up to ``MAX_TOKENS`` decode rows in one launch on SM70 (``ds41_route.cu``): the gate
projection (``mhc.fp32_projection``) and ``band.route_local`` in one kernel, whose 80 CTAs meet once inside it between
the two. A token's routes do not depend on the tokens beside it. Exact products on the tensor cores and FP32 sums in a
fixed tree (not the separate kernels' bits); softplus through log1p, as torch.

The four fully linked GPUs of a half share the projection of up to ``MAX_SHARED`` rows, a quarter of the gate's columns each
(``ds41_route_quarter.cu``): a launch of eight CTAs, which leaves the other SMs to another stream's launch. The bits are the same.

A call allocates its outputs and partials from the current stream's caching allocator and enqueues one kernel;
graph-capturable once the extension is built (``prepare``). ``meeting``: the counter of the lane's meeting kernels
(``ds41_hc.gate``), one per device and stream order. The caller retains operands until current-stream completion.
"""

from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

EXPERTS, HIDDEN, MAX_TOKENS, MAX_SHARED = 384, 5120, 80, 64
MAILBOX_LINES = MAX_SHARED * 4 * 64         # a parity's (kMailLines), needed before the build
CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 router requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_route.cpp", here / "ds41_route.cu", here / "ds41_route_quarter.cu"]
    headers = [here / "ds41_route_launch.h", here / "ds41_route_rows.cuh", here / "ds41_meeting.cuh", here / "ds41_meeting.h",
               *(here.parent / name for name in ("small_gather_launch.h", "small_gather_lines.cuh", "small_gather_lines128.cuh"))]
    module = load_extension("p1_ds41_route_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)
    if (module.MAILBOX_LINES, module.MAX_SHARED) != (MAILBOX_LINES, MAX_SHARED):
        raise RuntimeError("the shared router's mailbox differs from its Python contract")
    return module


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def shared(comm, rows):
    """Whether the ranks of this rank's half share the routing of ``rows`` rows: where ``comm`` (``providerone.cuda.comm.NCCL``)
    was opened with at least ``half128=MAILBOX_LINES`` on a cohort whose halves are four fully linked GPUs. Alike on every rank."""
    small = getattr(comm, "small_gather", None)
    return rows <= MAX_SHARED and small is not None and comm.world == 8 and small.half128_slot() >= MAILBOX_LINES


def route(x, gate, shift, bias, top_k, scale, first, count, *, meeting, comm=None, expert_to_local=None, expert_counts=None,
          expert_sample=None, req_slot=None, token_req=None, scratch_slot=0):
    """(local ids INT32, weights FP32) [M, top_k] of FP16 ``x`` [M, 5120]; ``shift``: ``ds41_gate.fp16_shift(gate)``
    (not None); the other operands as ``band.route_local``. ``comm``: the ranks of its halves share the work where
    ``shared(comm, M)``: all of them make the same calls in the same order with the same rows and gate, and a launch holds
    eight of its GPU's SMs until every rank of the half has started the same one."""
    native, tokens = extension(), x.shape[0]
    empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=x.device)
    local, weights = empty(tokens, top_k, dtype=torch.int32), empty(tokens, top_k)
    together = shared(comm, tokens)
    parts = None if together else empty(tokens, native.PARTS, EXPERTS)
    with comm.half128_call() if together else nullcontext() as box:
        native.route(x, gate, bias, parts, local, weights, meeting, scale, first, count, expert_to_local, expert_counts,
                     expert_sample, req_slot, token_req, scratch_slot, shift, box)
    return local, weights
