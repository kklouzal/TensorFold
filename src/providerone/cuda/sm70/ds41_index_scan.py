"""DeepSeek-V4.1 prompt index scan on the SM70 tensor cores (``ds41_index_scan.cu``): prompt rows with all 32 indexer
heads against every visible index key, combined in registers, so no per-head score reaches memory.

``scores``: every visible key's FP16 score; ``block_maxima``: the largest score of each block of 8 visible keys, in the
top-k's order, an eighth of the memory. Contract: queries and keys are the indexer's FP4 operands (E2M1 values times
one power of two per 32-wide group), which makes every group dot exact in FP32 in any order (the kernel header states
the rest); lengths are read on the device. A call allocates its output from the current stream's caching allocator and
enqueues one kernel; no host synchronization and no state across calls. The caller retains operands until
current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

BLOCK = 8       # keys per block of ``block_maxima``
CUDA_FLAGS = ("-O3", "--fmad=false")
# A program takes 4 rows through ``rounds`` x 512 keys after staging the rows' queries once: up to ROUNDS_MAX rounds,
# fewer while that leaves an SM under PROGRAMS_MIN programs to even out the end of the launch. (On a V100, 1 to 16
# rounds: 16 are fastest at 64 or more programs per SM of 8 rounds each, 8 at 13 and 4 at 6.)
ROUNDS_MAX, PROGRAMS_MIN = 16, 12


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 index scan requires a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    return load_extension("p1_ds41_index_scan_", [here / "ds41_index_scan.cpp", here / "ds41_index_scan.cu"],
                          [here / "ds41_index_scan_launch.h", here / "ds41_index_tile.cuh"],
                          seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def prepare():
    """Build/load the extension before serving (otherwise the first call does)."""
    return extension()


@lru_cache(maxsize=8)
def _sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def rounds(rows, width, sms):
    """64-key tiles per warp of a program."""
    programs = -(-rows // 4) * -(-width // 512)
    return max(1, min(ROUNDS_MAX, programs // (PROGRAMS_MIN * sms)))


def _scan(q, weights, keys, lengths, width, blocks):
    columns = -(-width // BLOCK) if blocks else width
    # a row stride in steps of 16: Triton compiles the ranking kernels anew for strides that are not
    out = torch.empty(q.shape[0], -(-columns // 16) * 16, dtype=torch.float16, device=q.device)[:, :columns]
    extension().scan(q, weights, keys, lengths, width, blocks, rounds(q.shape[0], width, _sms(q.device)), out)
    return out


def scores(q, weights, keys, lengths, width):
    """FP16 [R, width]: row r's score of key n < lengths[r] (int32, at most ``width``); the rest is uninitialized.
    ``q`` [R, 32, 128], ``weights`` [R, 32], ``keys`` [>= width, 128]."""
    return _scan(q, weights, keys, lengths, width, False)


def block_maxima(q, weights, keys, lengths, width):
    """FP16 [R, ceil(width / 8)]: the largest score of row r's visible keys in each block of 8; blocks without a
    visible key are uninitialized."""
    return _scan(q, weights, keys, lengths, width, True)
