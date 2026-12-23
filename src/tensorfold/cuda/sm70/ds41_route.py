"""DeepSeek-V4.1 router of up to ``MAX_TOKENS`` decode rows in one launch on SM70 (``ds41_route.cu``): the gate
projection (``mhc.fp32_projection``) and ``band.route_local`` in one kernel, whose 80 CTAs meet once inside it between
the two. A token's routes do not depend on the tokens beside it. Exact products on the tensor cores and FP32 sums in a
fixed tree (not the separate kernels' bits); softplus through log1p, as torch.

A call allocates its outputs and partials from the current stream's caching allocator and enqueues one kernel;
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
    headers = [here / name for name in ("ds41_route_launch.h", "ds41_routes.h", "ds41_routes.cuh", "ds41_meeting.cuh",
                                      "ds41_meeting.h")]
    return load_extension("tf_ds41_route_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class Router:
    """The operands of a layer's routes for ``route`` or for an HC transition that ends with them (``ds41_hc.transition``)."""

    def __init__(self, gate, shift, bias, top_k, scale, first, count, *, expert_to_local=None, expert_counts=None,
                 expert_sample=None, req_slot=None, token_req=None, scratch_slot=0):
        self.gate, self.bias, self.top_k = gate, bias, top_k
        self.rest = scale, first, count, expert_to_local, expert_counts, expert_sample, req_slot, token_req, scratch_slot, shift

    def outputs(self, tokens, split):
        """((local, weights), the native operands, their scratch) of ``tokens`` rows by a launch with ``split`` partial sums an
        expert and row. The caller keeps the scratch until it has enqueued the launch."""
        empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=self.gate.device)
        routes = empty(tokens, self.top_k, dtype=torch.int32), empty(tokens, self.top_k)
        parts = empty(tokens, split, EXPERTS)
        return routes, extension().routes(self.gate, self.bias, parts, *routes, *self.rest), parts


def route(x, router, meeting):
    """(local ids INT32, weights FP32) [M, top_k] of FP16 ``x`` [M, 5120]; ``router``'s ``shift``: ``ds41_gate.fp16_shift(gate)``
    (not None), its other operands as ``band.route_local``."""
    routes, operands, _parts = router.outputs(x.shape[0], extension().PARTS)
    extension().route(x, meeting, operands)
    return routes
