"""DeepSeek-V4.1 router, one launch for every ``MAX_TOKENS`` rows, on SM70 (``ds41_route.cu``): the gate
projection (``mhc.fp32_projection``) and ``band.route_local`` in one kernel, whose 80 CTAs meet once inside it between
the two. A token's routes do not depend on the tokens beside it. Exact products on the tensor cores and FP32 sums in a
fixed tree (not the separate kernels' bits); softplus through log1p, as torch.

A call allocates its outputs and partials from the current stream's caching allocator and enqueues its kernels;
graph-capturable once the extension is built (``prepare``). ``meeting``: the counter of the lane's meeting kernels
(``ds41_hc.gate``), one per device and stream order. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

EXPERTS, HIDDEN, MAX_TOKENS = 384, 5120, 80
CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 router requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_route.cpp", here / "ds41_route.cu"]
    headers = [here / "ds41_route_launch.h", here / "ds41_meeting.cuh", here / "ds41_meeting.h"]
    return load_extension("p1_ds41_route_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def route(x, gate, shift, bias, top_k, scale, first, count, *, meeting, expert_to_local=None, expert_counts=None,
          expert_sample=None, req_slot=None, token_req=None, scratch_slot=0):
    """(local ids INT32, weights FP32) [M, top_k] of FP16 ``x`` [M, 5120]; ``shift``: ``ds41_gate.fp16_shift(gate)``
    (not None); the other operands as ``band.route_local``. A call with ``req_slot`` has at most ``MAX_TOKENS`` rows."""
    native, tokens = extension(), x.shape[0]
    if req_slot is not None and tokens > MAX_TOKENS:
        raise ValueError(f"rows with request slots route in one launch, at most {MAX_TOKENS}, not {tokens}")
    empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=x.device)
    local, weights = empty(tokens, top_k, dtype=torch.int32), empty(tokens, top_k)
    parts = empty(min(tokens, MAX_TOKENS), native.PARTS, EXPERTS)       # of one launch, read inside it
    for at in range(0, tokens, MAX_TOKENS):
        some = slice(at, min(at + MAX_TOKENS, tokens))
        native.route(x[some], gate, bias, parts[:some.stop - at], local[some], weights[some], meeting, scale, first, count,
                     expert_to_local, expert_counts, expert_sample, req_slot, token_req, scratch_slot, shift)
    return local, weights
