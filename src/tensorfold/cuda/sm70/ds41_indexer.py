# SPDX-License-Identifier: Apache-2.0
"""The DeepSeek-V4.1 decode indexer in one launch on SM70 (``ds41_indexer.cu``): the ranks' exchange of queries, the scores of
all 32 heads, their exchange, and every row's top k, which ``kernels.index_shard.select_decode`` otherwise does in four
launches with the same result, bit for bit.

The rows' CTAs are resident together and wait for their peers', so one such launch, or other launch whose blocks meet
(``ds41_meeting.cuh``), is in flight on a device at a time, and every rank makes the same calls in the same order. A call is
one gather of the communicator, allocates nothing and is graph-capturable. The caller retains operands until current-stream
completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

# CTAs of a row at most, and groups (512 keys of a row) that one gets before a row takes another. Eight V100s, 200 W, CUDA
# graphs, 2026-12-23, us a call behind weight reads, four launches / one with 4, 2 / with 8, 2:
#   8K keys whole     6 rows 32.6 / 19.3 / 19.2, 22 rows 35.8 / 22.1 / 22.6, 44 rows 46.3 / 29.6 / 29.5
#   30K keys whole    6 rows 41.2 / 28.6 / 21.2, 22 rows 67.3 / 38.8 / 37.5, 44 rows 97.0 / 58.6 / 58.7
#   pool of 8K keys   6 rows 38.4 / 22.1 / 20.0, 22 rows 56.9 / 28.9 / 28.1, 44 rows 76.7 / 41.8 / 41.8
#   with pool, 30K    6 rows 44.5 / 53.4 / 37.8, 22 rows 110.1 / 78.9 / 68.8, 44 rows 173.2 / 108.5 / 108.6
PARTS, LEAST = 8, 2
# The same of wide rows, whose CTAs have an SM each. 2026-12-30, as above, six rows a chat, us, four launches / one:
#   rows of 150K keys (300K tokens at ratio 2)   6 rows 99 / 63, 16 rows 147 / 105, 40 rows 276 / 217
#   with pool, 300K keys                         6 rows 209 / 105, 16 rows 318 / 200
#   with pool, 1M keys                           6 rows 353 / 232, 16 rows 680 / 524
# One row of 1M keys takes 5 us longer. At 64K keys a row and more they also beat the whole form where its rows fit (6 rows of
# 100K keys with pool 70 instead of 100), at 32K keys the whole form is faster (8 rows 49 instead of 59).
WIDE_PARTS, WIDE_LEAST = 16, 2
CUDA_FLAGS = ("-O3", "--fmad=false", "--expt-relaxed-constexpr")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 indexer requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    headers = [here / name for name in ("ds41_indexer_launch.h", "ds41_index_scores.cuh", "ds41_index_scores_launch.h",
                                        "ds41_index_select.cuh", "ds41_index_select_launch.h", "ds41_meeting.cuh",
                                        "ds41_meeting.h")]
    headers += [here.parent / name for name in ("small_gather_launch.h", "small_gather_lines.cuh", "small_gather_lines128.cuh")]
    return load_extension("tf_ds41_indexer_", [here / "ds41_indexer.cpp", here / "ds41_indexer.cu"], headers,
                          seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


@lru_cache(maxsize=1)
def _ready(device):
    with torch.cuda.device(device):
        extension().prepare()           # the kernels' shared memory
    return extension()


def admitted(comm, rows, slots, *, most=None, least=None, wide=False, publishes=False):
    """Whether ``select`` takes ``rows`` rows with scores for up to ``slots`` keys each (the width, or a pool's blocks times
    8); the same on every rank. ``wide``: as wide rows, which publish a pool or not."""
    small = getattr(comm, "small_gather", None)
    if small is None or slots % 512:
        return False
    slot = small.gather128_slot()
    with torch.cuda.device(comm.device):
        parts, lines = extension().admission(rows, slots, most or (WIDE_PARTS if wide else PARTS),
                                             least or (WIDE_LEAST if wide else LEAST), wide, publishes, slot)
    return parts > 0 and lines <= slot


def select(packed, positions, valid, token_req, cache, table, out, *, comm, scratch, ratio, block_size, offset, width, pool=None,
           blocks=None, most=None, least=None, wide=False):
    """``out`` INT32 [T, k]: the top k keys of each row under (score descending, key ascending), ascending, -1 padded, of its
    first min((positions + 1) // ratio, width) keys, on pages that ``table`` [requests, pages] must have, or of those in
    ``pool`` INT32 [T, blocks] (ascending blocks of 8 keys, -1 padded: as many as the row's keys fill, or all, with the newest). ``packed`` FP16 [T, 516]: this rank's 4 heads' queries
    [T, 4, 128] and weights [T, 4]. ``blocks`` INT32 [T, blocks]: gets such a pool. ``scratch``:
    ``ds41_index_select.Selection``'s. ``wide``: the ranks exchange their own top k of each row instead of all scores."""
    native = _ready(packed.device)
    with comm.gather128_call() as call:
        native.select(packed, positions, valid, token_req, cache, table, ratio, block_size, offset, width, pool, out, blocks,
                      scratch, call, most or (WIDE_PARTS if wide else PARTS), least or (WIDE_LEAST if wide else LEAST), wide)
    return out
