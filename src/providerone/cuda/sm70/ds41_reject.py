"""Rejection sampling of DSpark's drafts on SM70 (``ds41_reject.cu``): the drafts of a flagged lane are kept with chance
min(1, p / q) and a refused one is replaced by a draw from the positive part of p - q, so every token follows the target's p
and a draft survives as often as any rule allows (Leviathan, Kalman and Matias, ICML 2023).

``Reject`` rewrites the keyed draws of such rows in a frame's ``ds41_round`` packet; what reads the packet, on the device and
the host, stays as it is. The drafts must be drawn from q with noise of their own (``ds41_draft_tokens``' ``flags``), and nothing that depends
on a draft may decide whether that draft is verified (``dspark_graph.SpecShape``).

A lane flagged ``BLOCK`` has its drafts verified jointly (Sun and others, arXiv 2403.10444): the same law, and never fewer drafts
kept. Its rows' picks are coded in the packet (``BLOCK_TOKEN`` added, or -1 for "not here"), and ``resolve_block`` reads them;
``ds41_round``'s acceptance has the same rule.

Every rank makes the same calls; one small all-gather lies between the two launches. They run behind a frame's graph, and only
behind frames with a flagged lane.

``Recorder`` (off by default) reads the same rows once more and sums up what other drafter laws would have kept.
"""

import base64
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
    return load_extension("p1_ds41_reject_", [here / "ds41_reject.cpp", here / "ds41_reject.cu"],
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


FACTORS = (1.0, 0.85, 0.93, 1.07, 1.15)     # of the drafter's inverse temperature; the first is the law in use
BONUSES = (1.0, 2.0, 4.0)                   # on the score of a staged copy's token, in nats, while the drafts follow the copy
DRAFTS, BINS = 5, 16                        # ``kDrafts``, ``kBins``
GROUPS, LANE_CLASSES, SUMS = RECORD_SHAPE = (32, 2, 360)    # ``kGroups``; frames of one lane, of more; ``kSums``
TEMPERED = len(FACTORS) - 1 + 2


class Recorder:
    """A passive record of the tested drafts (``record_kernel``), summed up on the devices and read by rank 0's /stats.

    A row's chance to keep a draft under any drafter's law r is sum(min(p, r)) over the vocabulary, and how often r would have
    drawn the drafts before it follows from r / q: so the drafts of today's q tell, without bias and with little noise, what
    a sharper or flatter drafter would keep, or one that is drawn to a staged copy. The sums say that by draft position, for
    either rule; the same chance beside the head's confidence in bins of half a logit; and p and q of the copy's token.

    q is the law that was drawn from: ``law`` is its own factor and bonus (``dspark_serving.proposal_law``), and the factors and
    bonuses of the record come on top of them.

    Nothing that a frame reads is written, so replies are the same with it. Of the frames with a tested lane, every ``every``-th
    has two launches and one small all-gather more, behind its own; every ``PUBLISH``-th of those gathers the ranks' sums,
    which each rank has over its own part of the vocabulary. Counts and sums only, never tokens. A reply's rows all go to one of
    ``GROUPS`` groups (by its seed), whose spread gives a reader the error of any figure."""

    PUBLISH = 64

    def __init__(self, rows: int, comm, rank: int, device, every: int, law: tuple[float, float] = (1.0, 0.0)):
        native = extension()
        if native.RECORD_SHAPE != RECORD_SHAPE:
            raise RuntimeError("the DSpark rejection record and its kernel differ in their layout")
        self.comm, self.rank, self.every, self.law = comm, rank, every, law
        self.seen = self.taken = 0
        double = dict(dtype=torch.float64, device=device)
        self.parts = torch.empty(rows * native.PARTS * (len(FACTORS) - 1), **double)
        self.own = torch.zeros((rows, TEMPERED), **double)
        self.gathered = torch.zeros(comm.world * rows * TEMPERED, **double)
        self.sums = torch.zeros(RECORD_SHAPE, **double)
        self.everyone = torch.zeros((comm.world, *RECORD_SHAPE), **double)
        # the confidences of the frame, which its graph writes: every shape's, as one frame runs at a time
        self.confidence = torch.zeros((16, DRAFTS), dtype=torch.float32, device=device)
        self.published: tuple = ()              # rank 0, the newest first: (frames recorded, pinned sums, event)

    def __call__(self, reject: "Reject", logits, scores, frame, lanes, *, first_id, warm=False):
        """Behind ``reject``'s call over the same rows. ``frame``: its (token_req .. drafts); ``lanes``: (confidences, anchors,
        slots, staged copies or None)."""
        self.seen += not warm
        if self.seen % self.every and not warm:
            return
        native, rows, world = extension(), logits.shape[0], self.comm.world
        own, every = self.own[:rows], self.gathered[:world * rows * TEMPERED].view(world, rows, TEMPERED)
        shared = logits, scores, frame, reject.found, reject.arrived, first_id, lanes, FACTORS, BONUSES
        rows_parts = self.parts[:reject.arrived.shape[0] * native.PARTS * (len(FACTORS) - 1)]
        native.tempered(*shared, rows_parts, own)
        self.comm.all_gather(own.view(torch.int64), every.view(torch.int64))
        native.record(*shared, reject.gathered[:world * rows * TERMS].view(world, rows, TERMS), every, self.sums)
        self.taken += not warm
        if warm or self.taken % self.PUBLISH == 0:
            self._publish()

    def _publish(self):
        self.comm.all_gather(self.sums.view(torch.int64), self.everyone.view(torch.int64))
        if self.rank:
            return
        # two buffers in turn: the older one landed long ago, and a reader takes the newest that has
        host = self.published[1][1] if len(self.published) > 1 else torch.empty(RECORD_SHAPE, dtype=torch.float32, pin_memory=True)
        host.copy_(self.everyone.sum(0).float(), non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.published = ((self.taken, host, event), *self.published[:1])

    def record(self) -> dict:
        """The ``/stats`` form. ``sums``: FP32 [groups, 2, sums] little-endian, in base64 (92 KB, too many for numbers in text),
        in the order of ``ds41_reject_launch.h``; of the first ``frames`` recorded frames."""
        for frames, host, event in self.published:
            if event.query():
                return {"every": self.every, "frames": frames, "law": list(self.law), "factors": list(FACTORS), "bonuses": list(BONUSES),
                        "shape": list(RECORD_SHAPE), "sums": base64.b64encode(host.numpy().astype("<f4").tobytes()).decode()}
        return {"every": self.every, "frames": 0, "law": list(self.law)}
