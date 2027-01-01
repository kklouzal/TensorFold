"""DeepSeek-V4.1 prompt index scores at the decoder candidate pool's slots on SM70 (``ds41_pool_scores.cu``).

The Reindex layers may select only inside the pool layer 20 published for each row (2,048 blocks of 8 positions), so
their prompt rows need 16,384 scores however long the context is; ``scores`` computes just those, each equal to the
full scan's (``ds41_index_scan``; the kernel header states when it is bit for bit). The scan's own ranking scores its
best blocks again the same way (``attention_ops._rank_in_blocks``).

Contract: a call allocates its output from the current stream's caching allocator and enqueues one kernel; no host
synchronization and no state across calls. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
import math
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3", "--fmad=false")


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 pool scores require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_pool_scores.cpp", here / "ds41_pool_scores.cu"]
    headers = [here / "ds41_pool_scores_launch.h"]
    return load_extension("p1_ds41_pool_scores_", sources, headers, seed=repr(CUDA_FLAGS).encode(),
                          cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving (otherwise the first call does)."""
    return extension()


@lru_cache(maxsize=8)
def _sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def rounds(rows, blocks, sms):
    """64-key tiles per warp of a program, a power of two as a pool's blocks are: about sqrt(0.6 n) of the n that each
    warp of an SM gets. Longer programs stage a row's queries less often, shorter ones let the SMs end together; the
    scan's best rounds, which were measured, lie on that curve (``ds41_index_scan``)."""
    n = rows * -(-blocks // 64) / sms
    return 1 << max(0, min(4, round(math.log2(0.6 * n) / 2)))


def scores(q, weights, keys, candidates, block, positions, ratio):
    """FP16 [R, C * block]: row r's score at slot j, position candidates[r, j // block] * block + j % block; ``block``
    must be 8. Slots of a negative block or at or past the row's (positions[r] + 1) // ratio visible positions stay
    uninitialized (``index_topk.candidate_topk`` ranks a row's visible slots only)."""
    out = torch.empty(q.shape[0], candidates.shape[1] * block, dtype=torch.float16, device=q.device)
    if out.numel():
        extension().scores(q, weights, keys, candidates, block, positions, ratio,
                           rounds(q.shape[0], candidates.shape[1], _sms(q.device)), out)
    return out
