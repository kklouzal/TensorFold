"""The launches between the forwards of two DSpark verify frames on SM70 (``ds41_round.cu``): ``Finish`` makes a frame's
packet of row maxima, keyed draws and status words, ``extension().accept`` decides a vector from the gathered packets and
stages its successor, ``extension().commit`` applies accepted counts to the slots' states and window rings, and
``extension().layout`` lays out the rows of a frame with drafts (``dspark_graph.shared_rows``) and posts those drafts.

A call enqueues one kernel on the current stream and allocates nothing. All but the acceptance are graph-capturable; it
takes the host's decision by value. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3",)
WORDS = 3              # a row's FP32 words in either half of a packet (``packet_words``)
FRAME_DRAW = -2        # an acceptance's pick: the lane's tokens are the packets' keyed draws


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 DSpark round requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    return load_extension("tf_ds41_round_", [here / "ds41_round.cpp", here / "ds41_round.cu"],
                          [here / "ds41_round_launch.h"], seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def packet_words(rows: int) -> int:
    """FP32 words of a rank's packet over ``rows`` output rows: [rows, 3] (maximum, its token, NaN/+inf flag), the status
    row [3], then [rows, 3] keyed draws (the FP64 score's low and high words, its token)."""
    return (2 * rows + 1) * WORDS


class Finish:
    """Packets of at most ``rows`` verify rows; calls share its counters, so they keep one stream order."""

    def __init__(self, rows: int, device):
        native = extension()
        self.found = torch.empty(rows * native.PARTS * native.FOUND_BYTES, dtype=torch.uint8, device=device)
        self.arrived = torch.zeros(rows, dtype=torch.int32, device=device)

    def __call__(self, logits, token_req, first, positions, noise, status, out, *, block, first_id, masks=None):
        """``logits`` FP32 [rows, width], the shard from token ``first_id``; ``token_req`` INT32 [rows] and ``first`` INT32
        [lanes + 1]: the rows' lanes and the lanes' first rows; ``positions`` INT64 [rows]; ``noise`` INT64 [2, lanes]: keyed
        seeds and inverse temperatures (FP64 bits; not above zero: no draw); ``status``: INT32 words, the Engram's first;
        ``out`` FP32 [packet_words(lanes * block)]. A lane's output rows past its verify rows repeat its last one.
        ``masks`` INT32: [lanes * block] which mask a lane's row has (-1: none), then the masks, [width / 32] words each: a
        row's tokens without their bit become -inf in ``logits`` first."""
        extension().finish(logits, token_req, first, positions, noise, list(status), self.found, self.arrived, out, block,
                           first_id, masks)
        return out
