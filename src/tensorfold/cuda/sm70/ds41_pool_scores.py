"""DeepSeek-V4.1 prompt index scores at the decoder candidate pool's slots on SM70 (``ds41_pool_scores.cu``).

The Reindex layers may select only inside the pool layer 20 published for each row (2,048 blocks of 8 positions), so
their prompt rows need 16,384 scores however long the context is; ``scores`` computes just those, each equal to the
full scan's (``attention_ops``: torch.mm, then ``_pf_combine``; the kernel header states when it is bit for bit).

Contract: a call allocates its output from the current stream's caching allocator and enqueues one kernel; no host
synchronization and no state across calls. The caller retains operands until current-stream completion.
"""

from functools import cache, lru_cache
from pathlib import Path

import torch

HEADS = 32      # every TP8 rank's 4 index heads of a row
CUDA_FLAGS = ("-O3",)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 pool scores require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_pool_scores.cpp", here / "ds41_pool_scores.cu"]
    headers = [here / "ds41_pool_scores_launch.h"]
    return load_extension("tf_ds41_pool_scores_", sources, headers, seed=repr(CUDA_FLAGS).encode(),
                          cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving (otherwise the first call does)."""
    return extension()


@cache
def _sm70(device):
    return torch.cuda.get_device_capability(device) == (7, 0)


def admits(q):
    """Whether ``scores`` takes rows of these [R, heads, 128] queries (all ranks' heads, on SM70)."""
    return q.is_cuda and q.dtype == torch.float16 and q.shape[1:] == (HEADS, 128) and _sm70(q.device)


def scores(q, weights, keys, candidates, block, positions, ratio):
    """FP16 [R, C * block]: row r's score at slot j, position candidates[r, j // block] * block + j % block. Slots
    of a negative block or at or past the row's (positions[r] + 1) // ratio visible positions stay uninitialized
    (``index_topk.candidate_topk`` ranks a row's visible slots only)."""
    out = torch.empty(q.shape[0], candidates.shape[1] * block, dtype=torch.float16, device=q.device)
    extension().scores(q, weights, keys, candidates, block, positions, ratio, out)
    return out
