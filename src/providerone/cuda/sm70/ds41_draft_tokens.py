"""DeepSeek-V4.1 DSpark draft tokens in one launch on SM70 (``ds41_draft_tokens.cu``): the block's sequential Markov
steps over this rank's vocabulary rows, with the ranks' maxima exchanged over NVLink inside the kernel.

``Tokens`` owns the launch's counters and uses the communicator's line mailbox (``NCCL.open(lines=MAILBOX_LINES)``), which
exists where the hierarchical all-reduce does (``small_gather.hierarchical``); ``admitted`` tells. Every rank makes the
same calls in the same order; one such launch, or other launch whose blocks meet (``ds41_meeting.cuh``), is in flight on
a device at a time. A call allocates its outputs and scratch from the current stream's caching allocator and enqueues one
kernel; graph-capturable. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

MAX_REQUESTS, BLOCK = 16, 5
MAILBOX_LINES = 2 * (BLOCK * 5 * MAX_REQUESTS + 3 * MAX_REQUESTS) + 1       # kMailboxLines, needed before the build
CUDA_FLAGS = ("-O3",)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 draft tokens require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_draft_tokens.cpp", here / "ds41_draft_tokens.cu"]
    headers = [here / "ds41_draft_tokens_launch.h", here / "ds41_meeting.h", here.parent / "small_gather_lines.cuh"]
    module = load_extension("p1_ds41_draft_tokens_", sources, headers, seed=repr(CUDA_FLAGS).encode(),
                            cuda_flags=CUDA_FLAGS)
    if module.MAILBOX_LINES != MAILBOX_LINES:
        raise RuntimeError("the draft token kernel's mailbox differs from its Python contract")
    return module


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def admitted(comm):
    """Whether ``comm`` (``providerone.cuda.comm.NCCL``) has the line mailbox; the same on every rank."""
    small = getattr(comm, "small_gather", None)
    return small is not None and bool(small.lines_boxes())


class Tokens:
    """``weight``, ``embed``: the Markov head's BF16 [16160, 256] (this rank's rows, the first at ``first``) and
    [vocabulary, 256] tables; ``confidence``: FP32 [1, 5376]."""

    def __init__(self, comm, weight, embed, confidence, first):
        self.weight, self.embed = (t.contiguous().view(torch.int16) for t in (weight, embed))
        self.confidence, self.first, self.comm = confidence, first, comm
        self.small = comm.small_gather
        self.boxes, self.abort = self.small.lines_boxes(), self.small.abort_flag()
        self.words = torch.zeros(extension().WORDS, dtype=torch.int32, device=weight.device)

    def draft(self, base, anchors, out, *, noise=None, residual=None, pre=None, sums=None, kept=None, steady=None,
              flags=None, sharpen=1.0, slots=None, copies=None, bonus=0.0):
        """Writes the drafts of B requests into ``out`` INT64 [B, steps] (contiguous rows). ``base`` FP32 [5 B, 16160],
        ``anchors`` INT64 [B]; ``noise``: (seeds INT64 [B], inverse temperatures FP64 [B], anchor positions INT64 [B]).
        With ``residual`` FP32 [5 B, 4, 5120] and ``pre`` [5 B, 4], or with ``sums`` FP32 [5 B, 22], the partial sums of
        ``confidence[0, :5120]`` times the rows these two make (``ds41_hc_quarter``'s probe): returns rank 0's confidence logits
        FP32 [B, steps].
        ``kept`` FP32 [5 B, 16160]: takes the sampled requests' scores times their inverse temperature, without the noise.
        ``steady`` FP32 [B, steps]: takes the confidences as if every step followed the anchor, which no draft moves.
        ``flags`` INT64 [B]: a request with one draws step j with the noise of seed ^ ``ds41_reject.DRAFT_SALT`` at 8 times its
        position + j, so no two rounds share a draw and the target never reads one; only its scores are kept then.
        For these requests, whose verification reads the kept scores: ``sharpen`` multiplies the inverse temperature, and with
        ``slots`` INT64 [B] and ``copies`` INT64 [slots, 1 + n] (``FixedVerifyOwner.stage_copy``) the staged copy's next token
        gets ``bonus`` on its score as long as the text and the block's drafts so far are the copy's."""
        native, device = extension(), base.device
        stream = torch._C._cuda_getCurrentRawStream(device.index)
        seeds, inverse, positions = (None, None, None) if noise is None else (n.contiguous() for n in noise)
        confident = residual is not None or sums is not None
        scores = torch.empty(out.shape, dtype=torch.float32, device=device) if confident else None
        scratch = torch.empty(native.SCRATCH, dtype=torch.float32, device=device)
        capture = self.small.begin(stream)
        native.draft(base, self.weight, self.embed, anchors.contiguous(), seeds, inverse, positions, out, residual, pre, sums,
                     self.confidence if confident else None, scores, scratch, self.words, self.boxes, self.abort,
                     self.first, self.comm.rank, kept, steady, flags, sharpen, slots, copies, bonus)
        self.small.finish(stream, capture)
        return scores
