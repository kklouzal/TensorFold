"""The DeepSeek-V4.1 decode indexer's selection on SM70 (``ds41_index_select.cu``): the top k of every row's scores as
ascending indices, -1 padded, under (score descending, index ascending). ``index_topk.index_topk_rows`` and ``merge_topk``
have the same outputs, in three launches and one of one program a row.

``Selection`` holds the scratch of rows split over CTAs; one stream at a time uses it. Its calls enqueue one kernel each,
allocate nothing and are graph-capturable once the extension is built (``prepare``). The caller retains operands until
current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

BLOCK = 8              # scores in a pool block
CUDA_FLAGS = ("-O3", "--fmad=false")
# Chunks of 8 scores a CTA ranks before a row is split over more of them.
LEAST = 4096


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 index selection requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    module = load_extension("tf_ds41_index_select_", [here / "ds41_index_select.cpp", here / "ds41_index_select.cu"],
                            [here / "ds41_index_select_launch.h", here / "ds41_meeting.cuh", here / "ds41_meeting.h"],
                            seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)
    module.prepare()
    return module


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


class Selection:
    def __init__(self, device):
        self.scratch = torch.zeros(extension().SCRATCH, dtype=torch.int32, device=device)

    def rank(self, out, scores, positions, valid, ratio, width, *, group=64, world=1, rank=0, pool=None, blocks=None,
             least=LEAST):
        """``out`` [rows, k]: the top k of the first min((positions + 1) // ratio, width) scores of each valid row.
        ``scores`` FP16: [rows, width]; [ranks, rows, width / ranks], key block b of ``group`` scores in shard b % ranks;
        or with ``world`` > 1 ``rank``'s share [rows, width / world] of such rows, and ``out`` gets each score with its
        index in the share (INT32 up to 2^16 scores, else INT64), ``merge``'s input. ``pool`` [rows, blocks]: ascending
        blocks of 8 positions, -1 padded, the newest visible one among them; ``scores`` are their slots', ``out`` gets
        positions. ``blocks`` [rows, k']: also the top k' blocks of 8 scores by their largest, the newest first of all."""
        extension().rank(scores, positions, valid, ratio, width, group, world, rank, pool, out, blocks, self.scratch, least)
        return out


def merge(out, lists, positions, valid, ratio, width, *, group=64, blocks=None, blocks_out=None):
    """``out`` [rows, k]: the top k of rows of which rank r of 8 ranked its share, ``lists[r]``; the same for blocks."""
    extension().merge(lists, positions, valid, ratio, width, group, out, blocks, blocks_out)
    return out
