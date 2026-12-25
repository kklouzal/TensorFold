"""Rejection sampling of DSpark's drafts on SM70 (``ds41_reject.cu``): the drafts of a flagged lane are kept with chance
min(1, p / q) and a refused one is replaced by a draw from the positive part of p - q, so every token follows the target's p
and a draft survives as often as any rule allows (Leviathan, Kalman and Matias, ICML 2023).

``Reject`` rewrites the keyed draws of such rows in a frame's ``ds41_round`` packet; what reads the packet, on the device and
the host, stays as it is. The drafts must be drawn from q with noise of their own (``draft_noise``), and nothing that depends
on a draft may decide whether that draft is verified (``dspark_graph.SpecShape``).

A lane flagged ``BLOCK`` has its drafts verified jointly (Sun and others, arXiv 2403.10444): the same law, and never fewer drafts
kept. Its rows' picks are coded in the packet (``BLOCK_TOKEN`` added, or -1 for "not here"), and ``resolve_block`` reads them;
``ds41_round``'s acceptance has the same rule.

Every rank makes the same calls; one small all-gather lies between the two launches. Graph-capturable.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3",)
TERMS = 4
DRAFT_SALT = 0x5851F42D4C957F2D     # the drafter's noise, apart from the target's
TOKEN, BLOCK = 1, 2                 # a lane's flag: its drafts are tested one by one, or as one block
BLOCK_TOKEN = 1 << 20               # ``kBlockToken``
LEAST_TEMPERATURE = 0.1             # below it exp(logits / temperature) could leave FP64, and drafts hardly ever differ
LEAST_BLOCK_TEMPERATURE = 0.2       # a sum outside FP64 gives up one row of TOKEN, but a whole BLOCK: stay further away from it


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DSpark rejection sampling requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    return load_extension("tf_ds41_reject_", [here / "ds41_reject.cpp", here / "ds41_reject.cu"],
                          [here / "ds41_reject_launch.h"], seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def resolve_block(tokens: list[int], drafts: list[int]) -> tuple[list[int], list[bool]]:
    """One lane's draws of a frame as acceptance compares them with its ``drafts``, and which rows must not be reached. The last
    row of a block that picked a token ends it: that token stands there, and the drafts before it. A block without one is
    broken. Draws without a block come back as they are."""
    coded = [token == -1 or token >= BLOCK_TOKEN for token in tokens]
    end = max((j for j, token in enumerate(tokens) if token >= BLOCK_TOKEN), default=-1)
    if end >= 0:
        tokens = [*drafts[:end], tokens[end] - BLOCK_TOKEN, *tokens[end + 1:]]
    return tokens, [on and j > end for j, on in enumerate(coded)]


def draft_noise(flags, seeds, positions):
    """(seeds, positions) for ``ds41_draft_tokens``, which keys step j's noise by position + 1 + j: a flagged lane's by the
    round's anchor and the step, under another seed, so no two rounds share a draw and the target never reads one."""
    tested = flags != 0
    return torch.where(tested, seeds ^ DRAFT_SALT, seeds), torch.where(tested, positions * 8 - 1, positions)


class Reject:
    """At most ``rows`` verify rows of ``world`` ranks; calls share its scratch, so they keep one stream order."""

    def __init__(self, rows: int, comm, device):
        native = extension()
        self.comm = comm
        self.found = torch.empty(rows * native.PARTS * 2, dtype=torch.float64, device=device)
        self.arrived = torch.zeros(rows, dtype=torch.int32, device=device)
        self.terms = torch.zeros((rows, TERMS), dtype=torch.float64, device=device)
        self.gathered = torch.zeros(comm.world * rows * TERMS, dtype=torch.float64, device=device)

    def __call__(self, logits, scores, token_req, first, positions, noise, flags, drafts, packet, *, first_id):
        """``logits`` FP32 [rows, width]; ``scores`` FP32 [lanes * head, width], the drafter's logits times the inverse
        temperature; ``flags`` INT64 [lanes] (0, ``TOKEN`` or ``BLOCK``); ``drafts`` INT64 [lanes, block - 1] (-1: not
        verified); ``packet``: this rank's, after ``ds41_round.Finish``. The others as there."""
        native, rows = extension(), logits.shape[0]
        frame = token_req, first, positions, noise, flags, drafts
        own, every = self.terms[:rows], self.gathered[:self.comm.world * rows * TERMS].view(self.comm.world, rows, TERMS)
        native.terms(logits, scores, frame, self.found, self.arrived, first_id, own)
        self.comm.all_gather(own.view(torch.int64), every.view(torch.int64))
        native.draw(logits, scores, frame, self.found, self.arrived, first_id, every, packet)
        return packet
