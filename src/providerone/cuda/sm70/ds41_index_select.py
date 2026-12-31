"""The DeepSeek-V4.1 decode indexer's selection on SM70 (``ds41_index_select.cu``): the top k of every row's scores as
ascending indices, -1 padded, under (score descending, index ascending). ``index_topk.index_topk_rows`` has the same output
for whole rows and the pool's slots, in three launches.

``Selection`` holds the scratch of rows split over CTAs; one stream at a time uses it. A call enqueues one kernel, allocates
nothing and is graph-capturable. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

BLOCK = 8              # scores in a pool block
CUDA_FLAGS = ("-O3", "--fmad=false")


def least_chunks(rows):
    """Chunks of 8 scores a CTA ranks before a row is split over more CTAs. One V100, 200 W, CUDA graphs, 2026-12-23, us
    at 1,024 / 2,048 / 4,096: a share of 500K tokens at 1 row 19.3 / 26.5 / 40.9, 6 rows 23.1 / 27.1 / 41.3, 44 rows
    70.1 / 70.3 / 76.6; the pool's slots at 6 rows 21.6 / 27.2 / 27.2, 22 rows 25.2 / 27.4 / 27.4, 44 rows 39.2 / 31.5 /
    31.5; a share of 128K tokens at 44 rows 37.4 / 29.6 / 29.4."""
    return 1024 if rows <= 16 else 2048


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 index selection requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    return load_extension("tf_ds41_index_select_", [here / "ds41_index_select.cpp", here / "ds41_index_select.cu"],
                          [here / "ds41_index_select.cuh", here / "ds41_index_select_launch.h", here / "ds41_meeting.cuh",
                           here / "ds41_meeting.h"],
                          seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


class Selection:
    """Made before serving and graph capture; ``merge`` needs one made on its device too."""

    def __init__(self, device):
        with torch.cuda.device(device):
            extension().prepare()           # the merge kernel's shared memory
        self.scratch = torch.zeros(extension().SCRATCH, dtype=torch.int32, device=device)

    def rank(self, out, scores, positions, valid, ratio, width, *, group=64, world=1, rank=0, pool=None, blocks=None,
             least=None):
        """``out`` [rows, k]: the top k of the first min((positions + 1) // ratio, width) scores of each valid row.
        ``scores`` FP16: [rows, width]; [ranks, rows, width / ranks], key block b of ``group`` scores in shard b % ranks;
        or with ``world`` > 1 ``rank``'s share [rows, width / world] of such rows, and ``out`` gets each score with its
        index in the share (INT32 up to 2^16 scores, else INT64), ``merge``'s input. ``pool`` [rows, blocks]: ascending
        blocks of 8 positions, -1 padded, the newest visible one among them; ``scores`` are their slots', ``out`` gets
        positions. ``blocks`` [rows, k']: also the top k' blocks of 8 scores by their largest, the newest first of all."""
        extension().rank(scores, positions, valid, ratio, width, group, world, rank, pool, out, blocks, self.scratch,
                         least or least_chunks(len(out)))
        return out


def merge(out, lists, positions, valid, ratio, width, *, group=64, blocks=None, blocks_out=None):
    """``out`` [rows, k]: the top k of rows of which rank r of 8 ranked its share, ``lists[r]``; the same for blocks."""
    extension().merge(lists, positions, valid, ratio, width, group, out, blocks, blocks_out)
    return out
