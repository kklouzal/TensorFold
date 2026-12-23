"""DeepSeek-V4.1 HC transition of up to ``MAX_TOKENS`` tokens in one launch on SM70 (``ds41_hc.cu``): the contract of
``mhc_fused.hc_transition`` (in-place expand, the next boundary's mixes, the normalized FP16 collapse), except that a
boundary's mixes travel as the 24 logits a token they are solved from: the transition that uses them solves them while its
weights arrive.

Each residual and coefficient value is read once: a CTA owns 64 columns of every token and of all 24 fn rows, and the
80 CTAs meet once inside the kernel for the sums that span columns. A token's values do not depend on the tokens
beside it. FP32 sums in a fixed tree with fused multiply-adds (not the Triton kernels' bits).

``Gate`` is the meeting's counter (ds41_meeting.cuh), one per device and stream order. A call allocates its outputs and
partials from the current stream's caching allocator and enqueues one kernel;
graph-capturable once the extension is built (``prepare``). The caller retains operands until current-stream completion.
"""

from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

HIDDEN, MAX_TOKENS = 5120, 80
SHARED_WIDTH = 288          # a rank's hidden values of the shared expert that a transition can make
import os  # experiment only
ROUTER_ROWS = 0 if "router" in os.environ.get("TFX_OFF", "") else 32            # most rows whose routes a transition makes sooner than ds41_route's launch behind it
SHARED_ROWS = 0 if "shared" in os.environ.get("TFX_OFF", "") else 32            # most rows whose shared expert it makes sooner than ds41_dense's launches (at most 32)
CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 HC transition requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_hc.cpp", here / "ds41_hc.cu"]
    headers = [here / "ds41_hc_launch.h", here / "ds41_meeting.cuh", here / "ds41_meeting.h",
               here / "ds41_routes.h", here / "ds41_routes.cuh", here / "ds41_dense_planes.cuh", here / "ds41_dense_launch.h",
               here / "onecat_dmv13_core.cuh",
               *(here.parent / name for name in ("small_gather_launch.h", "small_gather_lines.cuh",
                                                 "small_gather_lines128.cuh"))]
    return load_extension("tf_ds41_hc_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def gate(device):
    return torch.zeros(1, dtype=torch.int64, device=device)


def transition(residual, y, mix, norm_weight, gate, fn=None, scale=None, base=None, *, norm_eps=1e-20, hc_eps=1e-6,
               iters=20, router=None, shared=None):
    """In-place expand of ``y`` with the mixes of ``mix`` [M, 24], the previous transition's second result; returns
    (inputs_fp16, the next ``mix`` or None without ``fn``). ``mix`` None: a new residual, ``y`` in each of its four streams
    (its stored values are not read), collapsed with (1, 0, 0, 0). ``y`` None: the residual as it is, collapsed with
    ``mix``'s pre-mix. ``y`` a cross-rank sum not made yet (``Collectives.pending``): the launch makes it (the same bits)
    while its weights arrive; it then holds the GPU until every peer has launched the same sum. ``router``: a
    ``ds41_route.Router`` whose routes (``ds41_route.route``'s results) of the inputs the launch makes too, as a third result.
    ``shared``: with a router, the shared expert's gate, up and down ``ds41_dense.Planes`` (``takes_shared``) of up to
    ``SHARED_ROWS`` rows: its FP16 output [M, 5120] for the inputs is a third item of the third result."""
    native, tokens = extension(), residual.shape[0]
    empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=residual.device)
    out = empty(tokens, HIDDEN, dtype=torch.float16)
    squares = empty(tokens, native.BLOCKS)
    parts = squares if fn is None else empty(tokens, native.BLOCKS, native.LINE)
    following = None if fn is None else empty(tokens, 24)
    routes, operands, _sums = (None,) * 3 if router is None else router.outputs(tokens, native.BLOCKS)
    expert = None
    if shared is not None:
        result = empty(tokens, HIDDEN, dtype=torch.float16)
        expert = [plane for part in shared for plane in (part.codes, part.high, part.scale)]
        expert += [empty(tokens, native.BLOCKS, 2 * SHARED_WIDTH),
                   empty(tokens, SHARED_WIDTH, dtype=torch.float16), result]
        routes = *routes, result
    call = getattr(y, "call", None)
    with nullcontext() if call is None else call() as parameters:
        native.transition(residual, None if call else y, mix, norm_weight, fn, scale, base, out, following, parts, squares,
                          gate, norm_eps, hc_eps, iters, parameters, operands, expert)
    return (out, following) if router is None else (out, following, routes)


def takes_shared(gate, up, down):
    """Whether ``transition`` can make this shared expert: its launch's shapes, all Q5_K."""
    from .ds41_dense import Q5K

    return all(p.fmt == Q5K for p in (gate, up, down)) and (gate.shape, up.shape, down.shape) == (
        (SHARED_WIDTH, HIDDEN), (SHARED_WIDTH, HIDDEN), (HIDDEN, SHARED_WIDTH))


def mixes(mix, *, hc_eps=1e-6, iters=20):
    """FP32 (pre [M, 4], post [M, 4], comb [M, 4, 4]) of ``mix``, each contiguous, for consumers other than
    ``transition``."""
    out = torch.empty_like(mix)
    extension().mixes(mix, out, hc_eps, iters)
    pre, post, comb = out.view(-1).split((4 * len(mix), 4 * len(mix), 16 * len(mix)))
    return pre.view(-1, 4), post.view(-1, 4), comb.view(-1, 4, 4)
