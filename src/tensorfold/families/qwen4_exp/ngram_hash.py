"""Flash Next's n-gram hashing, shared by the Mac (``model``) and CUDA (``cuda.ngram``) embeddings: the
checkpoint's table sizes and layer multipliers derive from them, so both backends hash every row alike."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_PRIME = 10007


def _splitmix64(value: int) -> int:
    value = (value + _GOLDEN) & _MASK64
    value = ((value ^ (value >> 30)) * _MIX1) & _MASK64
    value = ((value ^ (value >> 27)) * _MIX2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


@lru_cache(maxsize=4096)
def _nth_prime_after(start: int, count: int) -> int:
    # Pure and deterministic; trial division costs milliseconds per head and
    # every State reset rebuilds its n-gram constants, so results are cached.
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def layer_multipliers(vocab: int, ngram: int, ple_index: int, seed: int) -> np.ndarray:
    half = max(1, (((1 << 63) - 1) // max(vocab, 1)) // 2)
    base = seed + _PRIME * ple_index
    return np.array([2 * (_splitmix64((base + _GOLDEN * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram)],
                    dtype=np.int64)


def head_tables(vocab_base: int, heads: int, ple_index: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Prime head sizes, their offsets in the concatenated table, and the unpadded total row count."""

    sizes, offsets, total = [], [], 0
    for head in range(heads):
        size = _nth_prime_after(vocab_base - 1, ple_index * heads + head + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return np.array(sizes, dtype=np.int64), np.array(offsets, dtype=np.int64), total


def ngram_rows(seq: np.ndarray, *, eos: int, n: int, per_ngram: int, multipliers: np.ndarray,
               head_sizes: np.ndarray, head_offsets: np.ndarray) -> np.ndarray:
    """Row ids [B, width, heads] at every position of ``seq`` [B, width] int64 (EOS resets the n-grams)."""

    batch, width = seq.shape
    pos = np.arange(width)
    eos_at = np.where(seq == eos, pos[None], -1)
    before = np.concatenate([np.full((batch, 1), -1), np.maximum.accumulate(eos_at, axis=1)[:, :-1]], axis=1)
    in_segment = pos[None] - (before + 1)
    shifted = []
    for shift in range(n):
        source = pos - shift
        taken = np.take_along_axis(seq, np.broadcast_to(np.maximum(source, 0)[None], seq.shape), axis=1)
        shifted.append(np.where((in_segment >= shift) & (source[None] >= 0), taken, eos))
    blocks = []
    with np.errstate(over="ignore"):
        for ngram in range(2, n + 1):
            first = (ngram - 2) * per_ngram
            mixed = shifted[0] * multipliers[0]
            for p in range(1, ngram):
                mixed = np.bitwise_xor(mixed, shifted[p] * multipliers[p])
            sizes = head_sizes[first:first + per_ngram]
            blocks.append(mixed[..., None] % sizes + head_offsets[first:first + per_ngram])
    return np.concatenate(blocks, axis=-1)
