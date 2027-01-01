"""DeepSeek-V4.1 HC transition on SM70 of a residual that four linked GPUs share (``ds41_hc_quarter.cu``): each GPU keeps 1,280
of the 5,120 columns of its four streams, updates them between the sum's second and third hop, and the third hop carries the
collapsed rows instead of the sum, so that every GPU gets the whole normalized rows. The next boundary's logits stay in the
communicator's mailbox, as four partial sums a row, for the next transition.

For decode steps of up to ``MAX_TOKENS`` rows over eight GPUs, whose every sum is a ``Collectives.pending``. ``Residual`` is the
residual of one step, from its first transition to its last, and ``State`` what a communicator's residuals share: the meetings'
counters, one of which also numbers the launches, the partial sums that a launch's CTAs hand each other, and which residual the
logits in the mailbox are of. Every rank makes the same calls. A call enqueues one kernel and allocates from the current stream's
caching allocator; graph-capturable once the extension is built (``prepare``). The caller retains operands until current-stream
completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

HIDDEN, MAX_TOKENS, FEW_TOKENS = 5120, 64, 12   # up to FEW_TOKENS rows have kernels of their own
PART, GROUPS, QUADS = HIDDEN // 4, 3, 22        # a GPU's columns; row groups, each with a counter; a probe's sums a row
PAIRS, WORDS = 22, 32                           # the CTAs that have a part of a row, and room for the sums that each leaves of it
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
    module = load_extension("p1_ds41_hc_quarter_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)
    sizes = "MAX_TOKENS", "FEW_TOKENS", "PART", "GROUPS", "QUADS", "PAIRS", "WORDS"
    if any(getattr(module, name) != globals()[name] for name in sizes):
        raise RuntimeError("the HC quarter transition's sizes differ from its Python contract")
    return module


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class State:
    """One per communicator and the one stream order of its calls."""

    def __init__(self, device):
        self.gate = torch.zeros(1, dtype=torch.int64, device=device)
        # Of a row its logits' sums, then, in the second half, its gates': up to FEW_TOKENS rows as words that hold the number of
        # their launch, counted by ``gate``, and more rows as scratch.
        self.parts = torch.zeros((2 * FEW_TOKENS, PAIRS, WORDS), dtype=torch.int64, device=device)
        self.dots = torch.empty((2 * MAX_TOKENS, PAIRS, WORDS), dtype=torch.float32, device=device)
        self.arrived = torch.zeros(GROUPS, dtype=torch.int32, device=device)
        self.open = None            # the ``Residual`` whose logits lie in the mailbox


class Residual:
    """This GPU's columns FP32 [tokens, 4, 1280] of a new residual, which starts as its first ``transition``'s ``y`` in each of the
    four streams. A transition waits in the kernel for its predecessor's logits, a line a row, so the two must be of one residual
    with the same rows: the residual's rows are fixed, a sum of other rows is refused, and so is a transition after another
    residual has begun. Both are found where the launches are made, for a graph at its capture."""

    def __init__(self, tokens, state):
        self.columns = torch.empty((tokens, 4, PART), dtype=torch.float32, device=state.gate.device)
        self.state, self.taken, self.ended = state, None, False

    def transition(self, y, norm_weight, fn=None, scale=None, base=None, *, engram=None, tap=None, probe=None, norm_eps=1e-20,
                   hc_eps=1e-6, iters=20):
        """FP16 [tokens, 5120]: the normalized collapse of the residual after the pending sum ``y`` is added to it by the last
        transition's mixes. ``fn`` [24, 20480], ``scale`` [3] and ``base`` [24] give the next one's; without them this is the
        last, which takes no ``engram`` and alone may have a ``probe``. ``engram``: (rows FP16 [8, tokens, 3200], every rank's
        columns of the keys and the value; weights FP32 [4, 5120], q k; live BOOL [tokens]): the residual then passes an
        Engram layer's gates before its collapse (``kernels.engram``). ``tap``: FP16 [tokens, 1280] of a [tokens, 3, 1280] for
        the streams' mean / 64 (``joined``). ``probe``: (weights FP32 [5120], sums FP32 [tokens, 22]): the collapse before
        its norm times the weights, as partial sums over the columns, the same on every GPU."""
        state, native = self.state, extension()
        if self.ended or (state.open is not self if self.taken else state.open is self):
            raise RuntimeError("an HC residual's transition after its last one or after another residual began")
        out = torch.empty((len(self.columns), HIDDEN), dtype=torch.float16, device=self.columns.device)
        before = self.taken or (None, None)
        with y.call() as parameters:
            native.transition(self.columns, parameters, norm_weight, fn, *before, out, state.parts, state.dots, state.arrived,
                              state.gate, engram, tap, probe, norm_eps, hc_eps, iters)
        self.taken, self.ended = None if fn is None else (scale, base), fn is None
        state.open = None if fn is None else self
        return out


def joined(part, out, state, comm):
    """``out`` FP16 [tokens, 3 * 5120]: the whole rows of the taps ``part`` [tokens, 3, 1280] that a residual's transitions left. One
    launch, in the sequence of ``comm``'s row all-reduces; no CTA of it waits for another of its GPU."""
    with comm.lines128_call() as box:
        extension().joined(part, box, out, state.gate)
    return out
