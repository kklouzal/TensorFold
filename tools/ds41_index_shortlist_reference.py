"""Host reference for exact shortlist merge in the TP8 index producer.

Rows are grouped exactly like ``index_shard``. The supplied token scores
are the producer's native FP16 bits and the supplied block scores are the
native FP16 block maxima before pinning the newest block. This oracle tests
selection and ownership independently of the GPU's dot and max reduction.
"""

from heapq import nlargest
from itertools import chain
from typing import NamedTuple

_WORLD = 8
_OWNER_ROWS = 64
_POSITIVE_INFINITY = 0x7C00


class PublisherSelection(NamedTuple):
    tokens: tuple[int, ...]
    blocks: tuple[int, ...]


def _orderable(bits):
    if type(bits) is not int or not 0 <= bits <= 0xFFFF:
        raise ValueError("visible scores must be raw unsigned FP16 bits")
    return (0xFFFF - bits) if bits >= 0x8000 else (0x8000 | bits)


def _local_keys(scores, rank, visible, units, pinned):
    """Monotone compact-to-global map. No access to a causally dead column."""
    rounds, tail = divmod(visible, _WORLD * units)
    live = rounds * units + min(units, max(0, tail - rank * units))
    for local in range(live):
        chunk, offset = divmod(local, units)
        position = (chunk * _WORLD + rank) * units + offset
        bits = _POSITIVE_INFINITY if position == pinned else scores[local]
        yield _orderable(bits), -position


def _select(shards, visible, units, quota, pinned=None):
    if visible <= quota:
        return tuple(range(visible)) + (-1,) * (quota - visible)
    offers = (nlargest(quota, _local_keys(scores, rank, visible, units, pinned))
              for rank, scores in enumerate(shards))
    chosen = nlargest(quota, chain.from_iterable(offers))
    return tuple(sorted(-position for _, position in chosen))


def select_publisher(token_shards, block_shards, *, visible: int, block_size: int = 8,
                     token_quota: int = 512, block_quota: int = 2048) -> PublisherSelection:
    """Combine local token and block shortlists of exact score bits.

    Both inputs contain eight equally sized rank-local arrays. Shard rank r
    owns every eighth 64-token chunk from r. Each candidate block lies in
    one chunk, since the block size divides 64. Invisible tail scores can
    be unset. A padded or invalid target row has ``visible=0``.

    Each local shortlist uses the full global quota (or every live item if
    shorter). The merge orders by score bits and then by global position.
    It returns ascending positions with -1 padding, exactly like the native
    selectors. The newest block gets the literal native +inf bit pattern.
    """
    if (type(block_size) is not int or not 0 < block_size <= _OWNER_ROWS or _OWNER_ROWS % block_size
            or type(token_quota) is not int or token_quota < 1
            or type(block_quota) is not int or block_quota < 1
            or len(token_shards) != _WORLD or len(block_shards) != _WORLD):
        raise ValueError("shortlist needs TP8 shard geometry and positive quotas")
    part = len(token_shards[0])
    if (not part or part % _OWNER_ROWS or any(len(shard) != part for shard in token_shards)
            or any(len(shard) != part // block_size for shard in block_shards)
            or type(visible) is not int or not 0 <= visible <= part * _WORLD):
        raise ValueError("shortlist shards must tile the width and cover the visible prefix")
    live_blocks = -(-visible // block_size)
    return PublisherSelection(
        _select(token_shards, visible, _OWNER_ROWS, token_quota),
        _select(block_shards, live_blocks, _OWNER_ROWS // block_size, block_quota, pinned=live_blocks - 1),
    )
