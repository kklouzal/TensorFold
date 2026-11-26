"""Private SM70 key-materialization probe for the exact Gemma K64 packet."""

import os

import torch
import triton
import triton.language as tl

from tensorfold.cuda.sm70.triton_options import COMPILER_OPTIONS


# Match the repository's pinned SM70 profile. Its CPU interpreter has no PTX option.
_OPTIONS = {} if os.environ.get("TRITON_INTERPRET") == "1" else COMPILER_OPTIONS
_WIDTH = 32768
_BLOCK = 1024


@triton.jit
def _key_words(score_bits, keys, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(score_bits + index)
    normalized = tl.where(bits == -2147483648, 0, bits)
    ordered = normalized ^ ((normalized >> 31) & 0x7fffffff)
    reverse_id = (WIDTH - 1 - (index & (WIDTH - 1))).to(tl.int64)
    # Sign extension and multiplication preserve the original signed sort;
    # the local column occupies only the low 15 bits.
    key = (ordered.to(tl.int64) * WIDTH) | reverse_id
    tl.store(keys + index, key)


def materialize_keys(logits):
    """Make signed int64 keys on the current stream for a trusted FP32 shard.

    Input is a plain contiguous FP32 [rows, 32768] tensor, with 1..48
    rows. A complete row is an integer number of blocks, so no block
    accesses padding. Logits remain the authoritative score bits.
    """
    keys = torch.empty_like(logits, dtype=torch.int64)
    _key_words[(logits.shape[0] * (_WIDTH // _BLOCK),)](logits.view(torch.int32), keys, WIDTH=_WIDTH,
                                                       BLOCK=_BLOCK, num_warps=4, **_OPTIONS)
    return keys
