"""DeepSeek-V4.1 decode index scores of all 32 indexer heads on the SM70 tensor cores (``ds41_index_scores.cu``),
bit for bit the Triton kernels they replaced (``index_shard._shard_scores``; ``mu_reindex._rx_scores`` at 32 heads
with FP16 scores and the -inf fill).

``shard``: a rank's key blocks of every row; ``candidates``: a rank's slots of the decoder candidate pool. Contract:
the queries are ``rope_qdq(..., fp4=True, group=32)``'s (E2M1 values times one power of two per 32-wide group), which
makes every group dot exact in FP32 in any order; arbitrary FP16 queries would be scored, but not to the replaced
kernels' last bit. Row lengths, pages and candidates are read on the device. Allocation-free, no host
synchronization, no state between calls: graph-capturable once the extension is built (``prepare`` before capture).
The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3", "--fmad=false")
# Programs per SM a launch divides over its rows' key blocks (three fit an SM at a time). More programs even out the
# end of a launch; each one past the rows' blocks still costs its launch.
WAVE = 12


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 index scores require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    return load_extension("tf_ds41_index_scores_", [here / "ds41_index_scores.cpp", here / "ds41_index_scores.cu"],
                          [here / "ds41_index_scores.cuh", here / "ds41_index_scores_launch.h"],
                          seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def shard(q, w, cache, table, positions, valid, token_req, out, *, ratio, block_size, offset, rank, used=None):
    """out[t, j * 64 + i] = the score of key (j * 8 + rank) * 64 + i for the keys before row t's length
    (positions[t] + 1) // ratio; -inf there for a valid row without a request; other slots stay unwritten.
    ``q`` [T, G, per, 128], ``w`` [T, G, per]: ``mu_reindex.query_heads``. ``used`` (INT32 [T]) gets the bytes at the start
    of each row that any rank fills, the same on every rank."""
    extension().scores(q, w, cache, table, positions, valid, token_req, None, out, ratio, block_size, offset, rank, 0,
                       WAVE, used)
    return out


def candidates(q, w, cache, table, positions, valid, token_req, cand, out, *, ratio, block_size, offset, block):
    """out[t, c * block + i] = the score of key cand[t, c] * block + i; -inf at every slot without a key (candidate
    -1, past the row's length, dead row). ``cand`` may be a column-strided view."""
    extension().scores(q, w, cache, table, positions, valid, token_req, cand, out, ratio, block_size, offset, 0, block,
                       WAVE, None)
    return out
