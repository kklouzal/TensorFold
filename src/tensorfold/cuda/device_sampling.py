"""Keyed draws of decode rows on the device, each rank on its vocabulary shard, under the host sampler's rules.

Two families of positive-temperature policy (shared by DeepSeek V4.1 and Gemma 4 on V100s):

top_k off (``DeviceSampler.sample``): ``tensorfold.cuda.sampling.nucleus_rows`` (``_support``/``_draw_support``)
chooses a token from the full gathered row: FP64 scores centered on the row maximum and multiplied by the row's FP64
inverse temperature (CUDA's ``tensor / scalar``), fixed-point masses ``floor(exp(scaled) * 2**40)``, the nucleus as
the shortest (score desc, id asc) prefix whose exact integer mass reaches ``ceil(top_p * total)``, the min-p prefix
``scaled >= ln(min_p)``, and the keyed Gumbel argmax ``scaled - log(-log(uniform(seed, position, id)))`` over that
support. Here every rank keeps its contiguous vocabulary shard. The boundary of the nucleus is found by an exact
radix select over the monotone FP32 score key (four 8-bit passes, each an all-gathered integer mass histogram summed
in rank order, so every rank takes identical decisions), then the boundary's equal-score ties are taken in global ID
order. Triton kernels recompute each element's scaled score, mass and key in registers (no row-sized storage);
integer atomics keep every histogram deterministic. Integer masses and the exact limb product for ``top_p * total``
keep the support identical to the host's. The draw is the same keyed Gumbel per (seed, position, global ID); each
rank sends its best (score, key, id) and the first lexicographic maximum wins: the host's first maximum in support
order. When no row has a nucleus cut (top_p 1.0: every support term ``num == 0`` holds) the radix select decides
nothing, so the draw runs alone.

top_k on, 1 <= min(top_k, vocab) <= ``KMAX`` (``DeviceSampler.top_k``): ``tensorfold.engine.exact_sampling.
choose_rows`` over the complete row (``sample_rows``' candidates with exact tie repair): the top_k scores in (score
desc, id asc) order, FP64 ``(score - first) / max(temperature, 1e-6)`` (a true division), and with 0 < top_p < 1
the prefix of ``count(cumsum(p) < top_p) + 1`` terms, ``p = exp(scaled) / sum(exp(scaled))`` in NumPy's order (the
sum is NumPy's pairwise float64 add.reduce, which for at most 128 terms is one block of eight sequential
accumulators; the cumulative sum is sequential), then the min-p prefix ``scaled >= 0 + ln(min_p)`` and the same keyed
Gumbel argmax. Here each rank keys its shard's scores as distinct int64 ``(monotone FP32 score, ~id)``, so a top-k
over keys is the exact (score desc, id asc) order including ties; every rank's top min(k, shard) keys are
all-gathered and the global top k is taken from them (a global top-k element is in its rank's top k). One program
per row then replays the host arithmetic on those k candidates, term by term in the host's order.

Equality with the host: supports, scaled scores and fixed-point masses are bit-identical. Two transcendental
results come from the device's FP64 libdevice instead of the host's NumPy/libm: the Gumbel ``log`` (both families: a
last-ulp difference can only reorder two noisy scores equal to within one ulp) and, for top_k rows with a top_p cut,
the ``exp`` of the normalized weights (a last-ulp difference can only move the cut when a cumulative weight is within
a few ulps of top_p). Under the Triton CPU interpreter both are NumPy's, and the device draw equals the host draw
token for token.

No host synchronization: the result stays on the device. Rows whose inverse temperature word is zero are not sampled
by ``sample`` (their token comes from the greedy packet).
"""

from __future__ import annotations

import math
import struct
from typing import NamedTuple

import torch

from tensorfold.cuda.sampling import MASS
from tensorfold.cuda.triton_launch import jit, tl, tldevice, triton

if MASS != 1099511627776.0:          # _element's fixed-point scale is the host sampler's
    raise ImportError("device sampling assumes the host sampler's 2**40 fixed-point mass")

WORDS = 9                   # int32 words per row: seed (2), inverse temperature bits (2), top_p numerator (2),
                            # top_p denominator log2 (1), min_log bits (2)
MAX_SHIFT = 104             # top_p denominators up to 2**104 (every top_p >= 2**-51 that is a binary64 value)


def _signed(c: int) -> int:
    c &= (1 << 64) - 1
    return c - (1 << 64) if c >= 1 << 63 else c


def _split(value: int) -> tuple[int, int]:
    """A signed64 as (low, high) signed32 words."""
    value = _signed(value)
    low = value & 0xFFFFFFFF
    return (low - (1 << 32) if low >= 1 << 31 else low), value >> 32


def _bits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", x))[0]


def eligible(sampling) -> bool:
    """A policy this sampler draws: positive finite temperature, top_k off, a top_p it can represent exactly."""
    if (sampling is None or not math.isfinite(sampling.temperature) or sampling.temperature <= 0
            or sampling.top_k or not math.isfinite(sampling.top_p) or not math.isfinite(sampling.min_p)):
        return False
    if 0.0 < sampling.top_p < 1.0:
        _, den = float(sampling.top_p).as_integer_ratio()
        return den.bit_length() - 1 <= MAX_SHIFT
    return True


def row_words(sampling) -> list[int]:
    """The row's WORDS int32 control words; zeros (greedy) for None."""
    if sampling is None:
        return [0] * WORDS
    if not eligible(sampling):
        raise ValueError("device sampling needs positive temperature, top_k off and an exact top_p")
    inverse = 1.0 / max(float(sampling.temperature), 1e-6)      # CUDA's division by a Python scalar
    if 0.0 < sampling.top_p < 1.0:
        num, den = float(sampling.top_p).as_integer_ratio()
        shift = den.bit_length() - 1
    else:
        num, shift = 0, 0                                       # no nucleus cut
    return [*_split(int(sampling.seed)), *_split(_bits(inverse)), *_split(num), shift,
            *_split(_bits(sampling.min_log))]


def policy_values(words, rows: int) -> list[int]:
    """Host words [rows * WORDS] -> the device policy's rows * 5 int64 values, row-major: seed, inverse temperature
    FP64 bits, top_p numerator, its denominator's log2, min_log FP64 bits."""
    if len(words) != rows * WORDS:
        raise ValueError("device sampling needs WORDS control words per row")
    pair = lambda i: (words[i] & 0xFFFFFFFF) | (words[i + 1] << 32)
    return [v for r in range(0, rows * WORDS, WORDS)
            for v in (pair(r), pair(r + 2), pair(r + 4), words[r + 6], pair(r + 7))]


def nucleus_cut(words) -> bool:
    """Whether any row's words carry a top_p numerator (a nucleus cut the radix select must find)."""
    return any(words[r + 4] or words[r + 5] for r in range(0, len(words), WORDS))


class Policy(NamedTuple):
    rows: torch.Tensor          # device int64 [rows, 5] (``policy_values``)
    nucleus: bool               # ``nucleus_cut`` of its words


def lane_noise(words) -> tuple[int, int]:
    """A row's (keyed seed, inverse temperature FP64 bits) as signed64, from its words (draft proposals)."""
    pair = lambda i: _signed((words[i] & 0xFFFFFFFF) | (words[i + 1] << 32))
    return pair(0), pair(2)


KMAX = 128                  # widest device top_k: NumPy sums at most 128 weights as one 8-accumulator block
TOP_K_WORDS = 9             # int32 words per top-k row: seed (2), temperature bits (2), top_p bits (2), min_log
                            # bits (2), min(top_k, vocab) (1)


def top_k_eligible(sampling, vocab: int) -> bool:
    """A policy the device top-k draw serves: positive finite temperature, 1 <= min(top_k, vocab) <= KMAX, finite
    top_p and min_p (the server's ranges)."""
    return (sampling is not None and math.isfinite(sampling.temperature) and sampling.temperature > 0
            and 0 < min(sampling.top_k, vocab) <= KMAX and math.isfinite(sampling.top_p)
            and math.isfinite(sampling.min_p))


def top_k_words(sampling, vocab: int) -> list[int]:
    """The row's TOP_K_WORDS int32 control words (``top_k_eligible`` policies only)."""
    if not top_k_eligible(sampling, vocab):
        raise ValueError("device top-k sampling needs positive temperature and 1 <= min(top_k, vocab) <= KMAX")
    temperature = max(float(sampling.temperature), 1e-6)       # choose_rows' divisor
    return [*_split(int(sampling.seed)), *_split(_bits(temperature)), *_split(_bits(float(sampling.top_p))),
            *_split(_bits(sampling.min_log)), min(int(sampling.top_k), vocab)]


def top_k_values(words, rows: int) -> list[int]:
    """Host words [rows * TOP_K_WORDS] -> the device top-k policy's rows * 5 int64 values, row-major: seed,
    temperature FP64 bits, top_p FP64 bits, min_log FP64 bits, k."""
    if len(words) != rows * TOP_K_WORDS:
        raise ValueError("device top-k sampling needs TOP_K_WORDS control words per row")
    pair = lambda i: (words[i] & 0xFFFFFFFF) | (words[i + 1] << 32)
    values = [v for r in range(0, rows * TOP_K_WORDS, TOP_K_WORDS)
              for v in (pair(r), pair(r + 2), pair(r + 4), pair(r + 6), words[r + 8])]
    if not all(1 <= k <= KMAX for k in values[4::5]):
        raise ValueError("device top-k sampling needs 1 <= k <= KMAX")
    return values


class TopK(NamedTuple):
    rows: torch.Tensor          # device int64 [rows, 5] (``top_k_values``)
    width: int                  # the widest row's k


BLOCK = 1024


@jit
def _mix64(x):
    x = x ^ (x >> 30)
    x = x * 0xBF58476D1CE4E5B9
    x = x ^ (x >> 27)
    x = x * 0x94D049BB133111EB
    return x ^ (x >> 31)


@jit
def _uniform(seed, position, ids):
    """``exact_sampling.uniform``: the open-interval FP64 key of (seed, position, global token IDs as uint64)."""
    x = _mix64(seed.to(tl.uint64, bitcast=True) + 0x9E3779B97F4A7C15)
    x = _mix64(x ^ (position.to(tl.uint64, bitcast=True) * 0xD1B54A32D192ED03))
    x = _mix64(x ^ ids)
    return (x >> 12).to(tl.float64) * (2.0 ** -52) + (2.0 ** -53)


@jit
def _element(local, top, policy, b, v, valid, V: tl.constexpr):
    """The row's FP32 score -> (FP64 scaled score, fixed-point mass, monotone uint32 key as int64)."""
    raw = tl.load(local + b * V + v, valid, float("-inf"))
    inv = tl.load(policy + b * 5 + 1).to(tl.float64, bitcast=True)
    inv = tl.where(inv > 0, inv, 1.0)          # greedy rows: temperature one (finite; their result is unused)
    scaled = (raw.to(tl.float64) - tl.load(top + b).to(tl.float64)) * inv
    mass = tl.where(valid, tldevice.floor(tldevice.exp(scaled) * 1099511627776.0).to(tl.int64), 0)
    bits = (raw + 0.0).to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF   # +0.0: -0.0 and 0.0 are one key
    key = tl.where(bits >= 2147483648, (~bits) & 0xFFFFFFFF, bits | 2147483648)
    return scaled, mass, key


@jit
def _histogram(local, top, policy, state, hist, SHIFT: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    pid, b = tl.program_id(0), tl.program_id(1)
    v = pid * BLOCK + tl.arange(0, BLOCK)
    valid = v < V
    _, mass, key = _element(local, top, policy, b, v, valid, V)
    if SHIFT < 24:
        valid = valid & ((key >> (SHIFT + 8)) == tl.load(state + b * 4 + 2))
    tl.atomic_add(hist + b * 256 + ((key >> SHIFT) & 255), mass, mask=valid & (mass > 0), sem="relaxed")


@jit
def _need(total, num, shift):
    """ceil(num * total / 2**shift) exactly in int64 limbs (total < 2**58, num < 2**53, 1 <= shift <= 104)."""
    t1, t0 = total >> 26, total & 67108863
    n1, n0 = num >> 26, num & 67108863
    low = t0 * n0
    mid = t1 * n0 + t0 * n1 + (low >> 26)
    high = t1 * n1 + (mid >> 26)
    rest = ((mid & 67108863) << 26) | (low & 67108863)          # product = high * 2**52 + rest, rest < 2**52
    small = shift <= 52
    s1 = tl.where(small, shift, 0)
    s2 = tl.where(small, 0, shift - 52)
    q = tl.where(small, (high << (52 - s1)) + (rest >> s1), high >> s2)
    one = tl.full(shift.shape, 1, tl.int64)
    r = tl.where(small, rest & ((one << s1) - 1), (high & ((one << s2) - 1)) | rest)
    return q + (r != 0).to(tl.int64)


@jit
def _select(every, policy, state, WORLD: tl.constexpr, FIRST: tl.constexpr, LAST: tl.constexpr):
    """One radix pass's decision for row b from the ranks' histograms [WORLD, rows, 256] (summed in rank order).
    state int64 [rows, 4]: need, mass above the prefix, prefix, the boundary key's mass (last pass)."""
    b = tl.program_id(0)
    rows = tl.num_programs(0)
    bins = tl.arange(0, 256)
    hist = tl.zeros((256,), tl.int64)
    for r in tl.static_range(WORLD):
        hist += tl.load(every + (r * rows + b) * 256 + bins)
    if FIRST:
        total = tl.sum(hist, 0)
        num = tl.load(policy + b * 5 + 2)
        shift = tl.load(policy + b * 5 + 3)
        cut = (num > 0) & (tl.load(policy + b * 5 + 1).to(tl.float64, bitcast=True) > 0)
        need = tl.where(cut, _need(total, num, tl.where(cut, shift, 1)), total)
        above = total * 0
        prefix = total * 0
    else:
        need = tl.load(state + b * 4)
        above = tl.load(state + b * 4 + 1)
        prefix = tl.load(state + b * 4 + 2)
    reach = above + (tl.sum(hist, 0) - tl.cumsum(hist, 0) + hist)    # inclusive mass from the top bin down
    chosen = tl.maximum(tl.max(tl.where(reach >= need, bins, -1), 0), 0)
    above += tl.sum(tl.where(bins > chosen, hist, 0), 0)
    tl.store(state + b * 4, need)
    tl.store(state + b * 4 + 1, above)
    tl.store(state + b * 4 + 2, (prefix << 8) | chosen)
    if LAST:
        tl.store(state + b * 4 + 3, tl.sum(tl.where(bins == chosen, hist, 0), 0))


@jit
def _ties(local, state, counts, V: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr):
    pid, b = tl.program_id(0), tl.program_id(1)
    v = pid * BLOCK + tl.arange(0, BLOCK)
    valid = v < V
    raw = tl.load(local + b * V + v, valid, float("-inf"))
    bits = (raw + 0.0).to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    key = tl.where(bits >= 2147483648, (~bits) & 0xFFFFFFFF, bits | 2147483648)
    tie = valid & (key == tl.load(state + b * 4 + 2))
    tl.store(counts + b * BLOCKS + pid, tl.sum(tie.to(tl.int64), 0))


@jit
def _draw(local, top, policy, positions, state, every_counts, best, RANK: tl.constexpr, WORLD: tl.constexpr,
          FIRST_ID: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
          PB: tl.constexpr, NUCLEUS: tl.constexpr):
    """Each block's lexicographic best (keyed score, key, lowest id) over the row's support. NUCLEUS: some row has
    a cut (``state`` and ``every_counts`` hold the radix select); otherwise neither is read."""
    pid, b = tl.program_id(0), tl.program_id(1)
    v = pid * BLOCK + tl.arange(0, BLOCK)
    valid = v < V
    scaled, _, key = _element(local, top, policy, b, v, valid, V)
    min_log = tl.load(policy + b * 5 + 4).to(tl.float64, bitcast=True)
    support = valid & (scaled >= min_log)
    if NUCLEUS:
        rows = tl.num_programs(1)
        boundary = tl.load(state + b * 4 + 2)
        need = tl.load(state + b * 4)
        above = tl.load(state + b * 4 + 1)
        tie_mass = tl.load(state + b * 4 + 3)
        i = tl.arange(0, PB)
        tie_count = 0
        before = 0
        for r in tl.static_range(WORLD):
            c = tl.sum(tl.load(every_counts + (r * rows + b) * BLOCKS + i, i < BLOCKS, 0), 0)
            tie_count += c
            if r < RANK:
                before += c
        before += tl.sum(tl.load(every_counts + (RANK * rows + b) * BLOCKS + i, i < pid, 0), 0)
        tie_count = tl.maximum(tie_count, 1)
        each = tie_mass // tie_count                                 # equal scores: equal masses
        quota = tl.where(each > 0, (need - above + tl.maximum(each, 1) - 1) // tl.maximum(each, 1), tie_count)
        tie = valid & (key == boundary)
        rank = before + tl.cumsum(tie.to(tl.int64), 0)
        nucleus = (key > boundary) | (tie & (rank <= quota))
        support = support & ((tl.load(policy + b * 5 + 2) == 0) | nucleus)
    u = _uniform(tl.load(policy + b * 5), tl.load(positions + b), (v + FIRST_ID).to(tl.uint64))
    score = tl.where(support, scaled - tldevice.log(-tldevice.log(u)), float("-inf"))
    m = tl.max(score, 0)
    hit = score == m
    k = tl.max(tl.where(hit, key, -1), 0)
    idx = tl.min(tl.where(hit & (key == k), v, 2147483647), 0)
    out = best + (b * BLOCKS + pid) * 3
    tl.store(out, m.to(tl.int64, bitcast=True))
    tl.store(out + 1, k)
    tl.store(out + 2, idx.to(tl.int64) + FIRST_ID)


@jit
def _row_best(best, packet, BLOCKS: tl.constexpr, PB: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, PB)
    valid = i < BLOCKS
    score = tl.load(best + (b * BLOCKS + i) * 3, valid, 0).to(tl.float64, bitcast=True)
    score = tl.where(valid, score, float("-inf"))
    key = tl.load(best + (b * BLOCKS + i) * 3 + 1, valid, -1)
    ids = tl.load(best + (b * BLOCKS + i) * 3 + 2, valid, 9223372036854775807)
    m = tl.max(score, 0)
    hit = valid & (score == m)
    k = tl.max(tl.where(hit, key, -1), 0)
    idx = tl.min(tl.where(hit & (key == k), ids, 9223372036854775807), 0)
    tl.store(packet + b * 3, m.to(tl.int64, bitcast=True))
    tl.store(packet + b * 3 + 1, k)
    tl.store(packet + b * 3 + 2, idx)


@jit
def _merge(every, tokens, WORLD: tl.constexpr, PW: tl.constexpr):
    """The ranks' packets [WORLD, rows, 3] -> the first lexicographic maximum (ranks hold ascending ids)."""
    b = tl.program_id(0)
    rows = tl.num_programs(0)
    r = tl.arange(0, PW)
    valid = r < WORLD
    score = tl.where(valid, tl.load(every + (r * rows + b) * 3, valid, 0).to(tl.float64, bitcast=True),
                     float("-inf"))
    key = tl.load(every + (r * rows + b) * 3 + 1, valid, -1)
    ids = tl.load(every + (r * rows + b) * 3 + 2, valid, 9223372036854775807)
    m = tl.max(score, 0)
    hit = valid & (score == m)
    k = tl.max(tl.where(hit, key, -1), 0)
    tl.store(tokens + b, tl.min(tl.where(hit & (key == k), ids, 9223372036854775807), 0))


@jit
def _keys(local, keys, FIRST_ID: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    """Each score's top-k key ``monotone(score) * 2**32 + 0xFFFFFFFF - id`` (int64): descending keys are (score desc,
    id asc), -0.0 keyed as 0.0 (FP32 compares them equal), every key distinct."""
    pid, b = tl.program_id(0), tl.program_id(1)
    v = pid * BLOCK + tl.arange(0, BLOCK)
    valid = v < V
    bits = (tl.load(local + b * V + v, valid, 0.0) + 0.0).to(tl.int32, bitcast=True)
    monotone = tl.where(bits >= 0, bits, bits ^ 2147483647).to(tl.int64)
    tl.store(keys + b * V + v, monotone * 4294967296 + (4294967295 - (v + FIRST_ID).to(tl.int64)), valid)


@jit
def _value(key):
    """A top-k candidate key's FP32 score, widened to FP64 (the key's high word is the score's monotone int32)."""
    high = key >> 32
    bits = tl.where(high >= 0, high, high ^ 2147483647)
    return bits.to(tl.int32).to(tl.float32, bitcast=True).to(tl.float64)


@jit
def _top_k_keep(candidates, policy, keep, scratch, KP: tl.constexpr):
    """Per row: how many leading candidates (score desc, id asc) the host keeps: the top k, cut by top_p (when
    0 < top_p < 1: ``count(cumsum(weight / total) < top_p) + 1``) and by min_p (the prefix with ``scaled >=
    scaled[0] + min_log``). The weights ``exp((score - first) / temperature)`` (choose_rows' ``exp(scaled)``) and
    ``weight / total`` are computed lane-parallel, then the sums replay the host's order from ``scratch`` (FP64
    [rows, 2, KP]), unrolled so every load issues ahead of the dependent adds: ``total`` is NumPy's float64
    add.reduce of the k <= 128 weights (``pairwise_sum``: below eight terms one sequential sum, else eight strided
    accumulators combined as ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)), then the tail in order; the first weight is
    exp(0) = 1 and none is negative, so the reduction's signed-zero start changes nothing) and the cumulative sum is
    sequential. Adding a masked lane's +0.0 to a non-negative sum leaves it unchanged."""
    b = tl.program_id(0)
    row = candidates + b * KP
    k = tl.load(policy + b * 5 + 4)
    temperature = tl.load(policy + b * 5 + 1).to(tl.float64, bitcast=True)
    top_p = tl.load(policy + b * 5 + 2).to(tl.float64, bitcast=True)
    min_log = tl.load(policy + b * 5 + 3).to(tl.float64, bitcast=True)
    first = _value(tl.load(row))
    lane = tl.arange(0, KP)
    valid = lane < k
    scaled = (_value(tl.load(row + lane, valid, 0)) - first) / temperature
    floor = (first - first) / temperature + min_log
    kept = tl.minimum(tl.sum((valid & (scaled >= floor)).to(tl.int64), 0), k)
    if (top_p > 0.0) & (top_p < 1.0):
        weights = scratch + b * 2 * KP
        weight = tl.where(valid, tldevice.exp(scaled), 0.0)
        tl.store(weights + lane, weight)
        tl.debug_barrier()
        whole = k - k % 8
        r0 = tl.load(weights + 0)
        r1 = tl.load(weights + 1)
        r2 = tl.load(weights + 2)
        r3 = tl.load(weights + 3)
        r4 = tl.load(weights + 4)
        r5 = tl.load(weights + 5)
        r6 = tl.load(weights + 6)
        r7 = tl.load(weights + 7)
        if k < 8:                       # one sequential sum (lanes at or past k hold +0.0)
            total = ((((((r0 + r1) + r2) + r3) + r4) + r5) + r6) + r7
        else:
            for i in tl.static_range(8, KP, 8):
                inside = i < whole
                r0 += tl.load(weights + i, inside, 0.0)
                r1 += tl.load(weights + i + 1, inside, 0.0)
                r2 += tl.load(weights + i + 2, inside, 0.0)
                r3 += tl.load(weights + i + 3, inside, 0.0)
                r4 += tl.load(weights + i + 4, inside, 0.0)
                r5 += tl.load(weights + i + 5, inside, 0.0)
                r6 += tl.load(weights + i + 6, inside, 0.0)
                r7 += tl.load(weights + i + 7, inside, 0.0)
            total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
            for i in tl.static_range(8, KP):        # the tail: whole <= i < k (at most seven terms)
                total += tl.load(weights + i, (i >= whole) & (i < k), 0.0)
        shares = weights + KP
        tl.store(shares + lane, weight / total)
        tl.debug_barrier()
        reach = total * 0.0
        below = k * 0
        for i in tl.static_range(0, KP):
            reach += tl.load(shares + i, i < k, 0.0)
            below += ((i < k) & (reach < top_p)).to(tl.int64)
        kept = tl.minimum(kept, below + 1)
    tl.store(keep + b, kept)


@jit
def _top_k_draw(candidates, keep, policy, positions, tokens, KP: tl.constexpr):
    """Per row: the first maximum of ``scaled - log(-log(uniform))`` over the kept candidates."""
    b = tl.program_id(0)
    lane = tl.arange(0, KP)
    kept = lane < tl.load(keep + b)
    key = tl.load(candidates + b * KP + lane, kept, 0)
    temperature = tl.load(policy + b * 5 + 1).to(tl.float64, bitcast=True)
    first = _value(tl.load(candidates + b * KP))
    scaled = (_value(key) - first) / temperature
    ids = 4294967295 - (key & 4294967295)
    u = _uniform(tl.load(policy + b * 5), tl.load(positions + b), ids.to(tl.uint64))
    score = tl.where(kept, scaled - tldevice.log(-tldevice.log(u)), float("-inf"))
    best = tl.min(tl.where(score == tl.max(score, 0), lane, KP), 0)
    tl.store(tokens + b, tl.sum(tl.where(lane == best, ids, 0), 0))


@jit
def _lane_rows(staged, lanes, compact, positions, top, index, ROWS, RANK_STRIDE, WIDTH: tl.constexpr,
               WORLD: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.arange(0, BLOCK)
    valid = b < ROWS
    lane = tl.load(lanes + b // WIDTH, valid, 0)
    j = b % WIDTH
    row = lane * WIDTH + j
    m = tl.load(compact + row * 3, valid, 0.0)
    for r in tl.static_range(1, WORLD):              # torch.max over the ranks: NaN propagates
        v = tl.load(compact + r * RANK_STRIDE + row * 3, valid, 0.0)
        m = tl.where((v > m) | (v != v), v, m)      # noqa: PLR0124 -- the NaN test without libdevice
    tl.store(positions + b, tl.load(staged + lane, valid, 0) + j + 1, valid)
    tl.store(top + b, m, valid)
    tl.store(index + b, row, valid)


def lane_rows(staged, lanes, compact, width: int):
    """The verify rows of ``lanes`` (device int64 [k], ascending lane indices), lane-major: row j of lane i is
    verify row i * width + j at anchor position staged[i] (int64 [bucket]), drawn at staged[i] + 1 + j. ->
    (positions int64, top FP32: the row's maximum over the gathered packet ``compact`` [world, rows, 3],
    index int64: its verify row), each [k * width], in one launch."""
    if compact.dtype != torch.float32 or compact.dim() != 3 or not compact.is_contiguous():
        raise ValueError("draft row sampling needs the contiguous gathered FP32 packet")
    rows = lanes.numel() * width
    positions = torch.empty(rows, dtype=torch.int64, device=lanes.device)
    index = torch.empty(rows, dtype=torch.int64, device=lanes.device)
    top = torch.empty(rows, dtype=torch.float32, device=lanes.device)
    _lane_rows[(1,)](staged, lanes, compact, positions, top, index, rows, compact.stride(0), WIDTH=width,
                     WORLD=compact.shape[0], BLOCK=triton.next_power_of_2(max(rows, 1)), num_warps=1)
    return positions, top, index


class DeviceSampler:
    """One rank's part of the keyed draw over its contiguous vocabulary shard (every rank, the same calls)."""

    def __init__(self, comm, *, rank: int, world: int, shard: int, device):
        self.comm, self.rank, self.world, self.shard = comm, rank, world, shard
        self.device = torch.device(device)
        self.blocks = triton.cdiv(shard, BLOCK)

    def _gather(self, t):
        if self.world == 1:                    # one rank holds the whole row (``comm`` may be None)
            return t.unsqueeze(0)
        recv = torch.empty((self.world,) + tuple(t.shape), dtype=t.dtype, device=t.device)
        self.comm.all_gather(t, recv)
        return recv

    def upload(self, values):
        """A host int64 list on the device without a host wait: a pinned staging copy (the caching host
        allocator keeps the block until the copy completes), queued behind the stream's work. A CPU sampler (the
        Triton interpreter's tests) takes the host tensor itself."""
        values = torch.tensor(values, dtype=torch.int64)
        if self.device.type == "cpu":
            return values
        return values.pin_memory().to(self.device, non_blocking=True)

    def words(self, words, rows: int) -> Policy:
        """Host words [rows * WORDS] -> their ``Policy`` (the device rows behind one pinned staging copy)."""
        return Policy(self.upload(policy_values(words, rows)).view(rows, 5), nucleus_cut(words))

    def sample(self, local, top, positions, policy: Policy):
        """local FP32 [rows, shard] (contiguous); top FP32 [rows] (global row maxima); positions int64 [rows] (the
        drawn token's position); ``policy`` (``words``). -> int64 [rows] tokens, identical on every rank (rows with
        zero inverse temperature: arbitrary). Every rank's policy carries the same words, so all take the same
        collectives (the radix select's only with a nucleus cut)."""
        rows, width = local.shape
        if width != self.shard or not local.is_contiguous() or local.dtype != torch.float32:
            raise ValueError("device sampling needs this rank's contiguous FP32 vocabulary shard rows")
        words = policy.rows
        if words.shape != (rows, 5) or not words.is_contiguous() or words.dtype != torch.int64:
            raise ValueError("device sampling needs one contiguous int64 policy row per sampled row")
        dev = local.device
        top = top.contiguous()
        positions = positions.contiguous()
        grid = (self.blocks, rows)
        best = torch.empty((rows, self.blocks, 3), dtype=torch.int64, device=dev)
        state = every_counts = best             # not read without a cut
        if policy.nucleus:
            state = torch.empty((rows, 4), dtype=torch.int64, device=dev)
            hists = torch.zeros((4, rows, 256), dtype=torch.int64, device=dev)
            for n, shift in enumerate((24, 16, 8, 0)):
                _histogram[grid](local, top, words, state, hists[n], SHIFT=shift, V=width, BLOCK=BLOCK,
                                 num_warps=8)
                _select[(rows,)](self._gather(hists[n]), words, state, WORLD=self.world, FIRST=n == 0,
                                 LAST=n == 3, num_warps=4)
            counts = torch.empty((rows, self.blocks), dtype=torch.int64, device=dev)
            _ties[grid](local, state, counts, V=width, BLOCK=BLOCK, BLOCKS=self.blocks, num_warps=8)
            every_counts = self._gather(counts)
        pb = triton.next_power_of_2(self.blocks)
        _draw[grid](local, top, words, positions, state, every_counts, best, RANK=self.rank, WORLD=self.world,
                    FIRST_ID=self.rank * width, V=width, BLOCK=BLOCK, BLOCKS=self.blocks, PB=pb,
                    NUCLEUS=policy.nucleus, num_warps=8)
        packet = torch.empty((rows, 3), dtype=torch.int64, device=dev)
        _row_best[(rows,)](best, packet, BLOCKS=self.blocks, PB=pb, num_warps=1)
        tokens = torch.empty(rows, dtype=torch.int64, device=dev)
        _merge[(rows,)](self._gather(packet), tokens, WORLD=self.world, PW=triton.next_power_of_2(self.world),
                        num_warps=1)
        return tokens

    def top_k_policy(self, words, rows: int) -> TopK:
        """Host words [rows * TOP_K_WORDS] -> their ``TopK`` policy (one pinned staging copy)."""
        values = top_k_values(words, rows)
        if any(k > self.world * self.shard for k in values[4::5]):
            raise ValueError("device top-k sampling needs k at most the vocabulary")
        return TopK(self.upload(values).view(rows, 5), max(values[4::5]))

    def top_k_support(self, local, policy: TopK):
        """The rows' candidates and kept counts: (int64 keys [rows, KMAX], the top k in (score desc, id asc)
        order from the first column, identical on every rank; int64 [rows] how many lead the host's support).
        Columns at or past a row's k are not written."""
        rows, width = local.shape
        if width != self.shard or not local.is_contiguous() or local.dtype != torch.float32:
            raise ValueError("device sampling needs this rank's contiguous FP32 vocabulary shard rows")
        words = policy.rows
        if words.shape != (rows, 5) or not words.is_contiguous() or words.dtype != torch.int64:
            raise ValueError("device top-k sampling needs one contiguous int64 policy row per sampled row")
        keys = torch.empty((rows, width), dtype=torch.int64, device=local.device)
        _keys[(self.blocks, rows)](local, keys, FIRST_ID=self.rank * width, V=width, BLOCK=BLOCK, num_warps=8)
        mine = torch.topk(keys, min(policy.width, width), dim=-1, sorted=False).values
        pooled = self._gather(mine.contiguous()).permute(1, 0, 2).reshape(rows, -1)
        width = min(policy.width, pooled.shape[1])
        candidates = torch.empty((rows, KMAX), dtype=torch.int64, device=local.device)
        candidates[:, :width] = torch.topk(pooled, width, dim=-1).values
        keep = torch.empty(rows, dtype=torch.int64, device=local.device)
        scratch = torch.empty((rows, 2, KMAX), dtype=torch.float64, device=local.device)
        _top_k_keep[(rows,)](candidates, words, keep, scratch, KP=KMAX, num_warps=4, enable_fp_fusion=False)
        return candidates, keep

    def top_k(self, local, positions, policy: TopK):
        """local FP32 [rows, shard] (contiguous); positions int64 [rows] (the drawn token's position); ``policy``
        (``top_k_policy``, the same words on every rank: every rank takes the same all-gather). -> int64 [rows]
        tokens, identical on every rank."""
        candidates, keep = self.top_k_support(local, policy)
        tokens = torch.empty(local.shape[0], dtype=torch.int64, device=local.device)
        _top_k_draw[(local.shape[0],)](candidates, keep, policy.rows, positions.contiguous(), tokens, KP=KMAX,
                                       num_warps=4, enable_fp_fusion=False)
        return tokens
