"""DeepSeek-V4.1 HC transition on SM70 of a residual that four linked GPUs share (``ds41_hc_quarter.cu``): each GPU keeps 1,280
of the 5,120 columns of its four streams, updates them between the sum's second and third hop, and the third hop carries the
collapsed rows instead of the sum, so that every GPU gets the whole normalized rows. The next boundary's logits stay in the
communicator's mailbox, as four partial sums a row, for the next ``transition``.

For a decode step of up to ``extension().MAX_TOKENS`` rows over eight GPUs, whose every sum is a ``Collectives.pending``. Every rank
makes the same calls. ``State`` is what the launches share within a GPU: the meetings' counters, one of which also numbers
the launches, and the partial dots that a launch's CTAs hand each other. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

HIDDEN = 5120
CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 HC transition requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_hc_quarter.cpp", here / "ds41_hc_quarter.cu"]
    headers = [*(here / f"ds41_hc_quarter_{name}" for name in ("launch.h", "lines.cuh", "many.cuh")),
               here / "ds41_hc_mixes.cuh", here / "ds41_meeting.cuh", here / "ds41_meeting.h",
               *(here.parent / name for name in ("small_gather_launch.h", "small_gather_lines.cuh", "small_gather_lines128.cuh"))]
    return load_extension("p1_ds41_hc_quarter_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


class State:
    """One per device and stream order of the calls."""

    def __init__(self, device):
        native = extension()
        self.gate = torch.zeros(1, dtype=torch.int64, device=device)
        self.parts = torch.zeros((native.FEW_TOKENS, native.PAIRS, native.WORDS), dtype=torch.int64, device=device)
        self.dots = torch.empty((native.MAX_TOKENS, native.PAIRS, native.WORDS), dtype=torch.float32, device=device)
        self.arrived = torch.zeros(native.GROUPS, dtype=torch.int32, device=device)


def transition(residual, y, taken, norm_weight, fn, state, *, norm_eps=1e-20, hc_eps=1e-6, iters=20):
    """FP16 [M, 5120] normalized rows of the residual [M, 4, 1280] after the pending sum ``y`` is added to it in place.
    ``taken``: (scale, base) of the last ``transition``'s ``fn``, whose logits this one solves its mixes from: the last one had
    the same M rows, or this one waits for lines that nobody sends. None for a new residual, which starts as ``y`` in each
    stream (its stored values are not read). The logits of ``fn`` [24, 20480] go to the next transition."""
    out = torch.empty((residual.shape[0], HIDDEN), dtype=torch.float16, device=residual.device)
    scale, base = taken or (None, None)
    with y.call() as parameters:
        extension().transition(residual, parameters, norm_weight, fn, scale, base, out, state.parts, state.dots, state.arrived,
                               state.gate, norm_eps, hc_eps, iters)
    return out
