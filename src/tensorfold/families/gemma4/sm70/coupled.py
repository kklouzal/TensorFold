"""Coupled DFlash proposals for sampled Gemma 4 SM70 streams (Gumbel-max coupling, Daliri et al. 2024).

A sampled stream's verify row j draws the target's token at position ``start + 1 + j`` with the keyed Gumbel noise
``-log(-log(uniform(seed, position, global id)))`` (``exact_sampling.choose_rows``, the device draws and the host
sampler alike). Proposal j sits in verify row j + 1, whose position is that same ``start + 1 + j``, so it takes the
maximum of ``value * inverse_temperature + noise`` over the drafter's scores with that key: whenever drafter and
target agree on the distribution they pick the same token, where an argmax proposal survives only with the target's
probability of the drafter's top token. Verification is unchanged (a proposal survives only the target's own keyed
draw), so replies are the serial sampler's whatever the drafter proposes; coupling changes acceptance only.

Rows with a zero inverse temperature (greedy streams, padding) keep the plain maximum. The score is not centered:
every rank's packet holds ``value * inverse_temperature + noise`` on one scale, so the all-gathered maximum is the
whole row's. ``LOG_RATIO`` (<= 0) drops the tokens more than that many nats (at the request's temperature) below this
rank's row maximum, hence at least that far below the row's: the drafter's tail, which the target's top-k/top-p
support almost never holds, then cannot be proposed. Per rank: the (score, lowest global index) packet the round graph
all-gathers, as for argmax proposals. Graph-capturable (no host reads).
"""

from __future__ import annotations

import math
import os

import torch

from tensorfold.cuda.device_sampling import _mix64  # the seeded draw hash, one definition
from tensorfold.cuda.triton_launch import jit, tl, tldevice

BLOCK = 2048
COUPLED_ENV = "TENSORFOLD_GEMMA_EXPERIMENT_COUPLED"           # "0": argmax proposals for every stream
LOG_RATIO_ENV = "TENSORFOLD_GEMMA_EXPERIMENT_COUPLED_LOG_RATIO"
LOG_RATIO = math.log(0.01)


def enabled() -> bool:
    """Coupled proposals (default on), or the experiment override "0"; read once at startup."""
    value = os.environ.get(COUPLED_ENV, "1")
    if value not in ("0", "1"):
        raise ValueError(f"{COUPLED_ENV} must be 0 or 1")
    return value == "1"


def log_ratio() -> float:
    """The tail cut in nats below the rank's row maximum (-inf: none), or its experiment override."""
    value = os.environ.get(LOG_RATIO_ENV)
    if value is None:
        return LOG_RATIO
    ratio = float(value)
    if not ratio <= 0.0:
        raise ValueError(f"{LOG_RATIO_ENV} must be <= 0 (or -inf)")
    return ratio


@jit
def _coupled_rows(logits, stride, seeds, inverse, positions, packet, first, cut, V: tl.constexpr,
                  BLOCK: tl.constexpr):
    b = tl.program_id(0)
    v = tl.arange(0, BLOCK)
    row = logits + b * stride
    top = tl.full((), float("-inf"), tl.float32)
    for start in range(0, V, BLOCK):
        top = tl.maximum(top, tl.max(tl.load(row + start + v, start + v < V, float("-inf")), 0))
    inv = tl.load(inverse + b)
    seed = tl.load(seeds + b).to(tl.uint64, bitcast=True)
    key = _mix64(_mix64(seed + 0x9E3779B97F4A7C15) ^ (tl.load(positions + b).to(tl.uint64, bitcast=True)
                                                       * 0xD1B54A32D192ED03))
    best = tl.full((), float("-inf"), tl.float32)
    index = tl.full((), 2147483647, tl.int32)
    for start in range(0, V, BLOCK):
        i = start + v
        valid = i < V
        value = tl.load(row + i, valid, float("-inf"))
        x = _mix64(key ^ (i + first).to(tl.uint64))
        u = (x >> 12).to(tl.float64) * (2.0 ** -52) + (2.0 ** -53)
        wide = value.to(tl.float64)
        noisy = (wide * inv - tldevice.log(-tldevice.log(u))).to(tl.float32)  # uncentered: ranks compare it
        noisy = tl.where(valid & ((wide - top) * inv >= cut), noisy, float("-inf"))
        score = tl.where(inv > 0, noisy, value)
        m = tl.max(score, 0)
        at = tl.min(tl.where(score == m, i, 2147483647), 0)
        index = tl.where(m > best, at, index)
        best = tl.maximum(best, m)
    tl.store(packet + b * 2, best)
    tl.store(packet + b * 2 + 1, (index + first).to(tl.float32))     # global ids < 2^24: exact in FP32


def coupled_packet(logits: torch.Tensor, seeds: torch.Tensor, inverse: torch.Tensor, positions: torch.Tensor,
                   first: int, cut: float) -> torch.Tensor:
    """FP32 [rows, 2] (score, global index) of this rank's shard ``logits`` FP32 [rows, V_local]: keyed rows (inverse
    FP64 > 0, seeds/positions int64) take the coupled score's maximum, the others the plain maximum; lowest index on
    ties. ``first``: the shard's first global id."""
    rows, vocab = logits.shape
    packet = torch.empty((rows, 2), dtype=torch.float32, device=logits.device)
    if rows:
        _coupled_rows[(rows,)](logits, logits.stride(0), seeds, inverse, positions, packet, first, cut, V=vocab,
                               BLOCK=BLOCK, num_warps=8)
    return packet
