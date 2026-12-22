"""DeepSeek-V4.1 HC transition of up to ``MAX_TOKENS`` tokens in one launch on SM70 (``ds41_hc.cu``): the contract of
``mhc_fused.hc_transition`` (in-place expand, the next boundary's mixes, the normalized FP16 collapse).

Each residual and coefficient value is read once: a CTA owns 64 columns of every token and of all 24 fn rows, and the
80 CTAs meet once inside the kernel for the sums that span columns. A token's values do not depend on the tokens
beside it. FP32 sums in a fixed tree with fused multiply-adds (not the Triton kernels' bits).

``Gate`` is the meeting's counter pair: zero before and after every completed launch, one per device and stream
order. A call allocates its outputs and partials from the current stream's caching allocator and enqueues one kernel;
graph-capturable once the extension is built (``prepare``). The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

HIDDEN, MAX_TOKENS = 5120, 80
CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 HC transition requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_hc.cpp", here / "ds41_hc.cu"]
    headers = [here / "ds41_hc_launch.h", here / "ds41_meeting.cuh", here / "ds41_meeting.h"]
    return load_extension("tf_ds41_hc_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def gate(device):
    return torch.zeros(2, dtype=torch.int32, device=device)


def transition(residual, y, post, comb, pre, norm_weight, gate, fn=None, scale=None, base=None, *, norm_eps=1e-20,
               hc_eps=1e-6, iters=20):
    """In-place expand; returns (inputs_fp16, (pre, post, comb) or None). ``post``, ``comb`` and ``pre`` None: a new
    residual, ``y`` in each of its four streams (its stored values are not read), collapsed with (1, 0, 0, 0).
    ``y``, ``post`` and ``comb`` None: the residual as it is, collapsed with ``pre``."""
    native, tokens, mix = extension(), residual.shape[0], fn is not None
    empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=residual.device)
    out = empty(tokens, HIDDEN, dtype=torch.float16)
    squares = empty(tokens, native.BLOCKS)
    parts = empty(tokens, native.BLOCKS, native.LINE) if mix else squares
    following = (empty(tokens, 4), empty(tokens, 4), empty(tokens, 4, 4)) if mix else ()
    native.transition(residual, y, post, comb, pre, norm_weight, fn, scale, base, out, list(following), parts,
                      squares, gate, norm_eps, hc_eps, iters)
    return out, (following if mix else None)
