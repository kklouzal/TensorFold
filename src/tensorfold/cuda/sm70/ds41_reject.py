"""Rejection sampling of DSpark's drafts on SM70 (``ds41_reject.cu``): the drafts of a flagged lane are kept with chance
min(1, p / q) and a refused one is replaced by a draw from the positive part of p - q, so every token follows the target's p
and a draft survives as often as any rule allows (Leviathan, Kalman and Matias, ICML 2023).

``Reject`` rewrites the keyed draws of such rows in a frame's ``ds41_round`` packet; what reads the packet, on the device and
the host, stays as it is. The drafts must be drawn from q with noise of their own (``draft_noise``), and nothing that depends
on a draft may decide whether that draft is verified (``dspark_graph.SpecShape``).

Every rank makes the same calls; one small all-gather lies between the two launches. Graph-capturable.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3",)
TERMS = 4
DRAFT_SALT = 0x5851F42D4C957F2D     # the drafter's noise, apart from the target's
LEAST_TEMPERATURE = 0.1             # below it exp(logits / temperature) could leave FP64, and drafts hardly ever differ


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
        temperature; ``flags`` INT64 [lanes]; ``drafts`` INT64 [lanes, block - 1] (-1: not verified); ``packet``: this rank's,
        after ``ds41_round.Finish``. The others as there."""
        native, rows = extension(), logits.shape[0]
        frame = token_req, first, positions, noise, flags, drafts
        own, every = self.terms[:rows], self.gathered[:self.comm.world * rows * TERMS].view(self.comm.world, rows, TERMS)
        native.terms(logits, scores, frame, self.found, self.arrived, first_id, own)
        self.comm.all_gather(own.view(torch.int64), every.view(torch.int64))
        native.draw(logits, scores, frame, self.found, self.arrived, first_id, every, packet)
        return packet
