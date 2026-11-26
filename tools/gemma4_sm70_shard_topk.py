"""Private Gemma SM70 diagnostic for a stable per-rank K64 shortlist.

A native comparison should cover C1/C4/C8/C16 at one serial row and three
verification rows per request. Measure the local key/shortlist kernels, TP8
transport and host choice separately, then the complete post-logit interval
against the existing full-row gather and sampler on the same frozen logits.
Include ordinary scores, cutoff ties and invalid/masked rows. Use warmed
current-stream events for GPU stages, synchronized host timings for readback/
choice, and record the collective backend and allocated/reserved peaks.
Compare captured serial gathering and eager post-replay gathering in their
respective regions. The local packet is 1,032 bytes per row per rank.
Runtime costs remain unmeasured.
"""
from collections.abc import Sequence

import numpy as np
import torch

from tensorfold.cuda.sampling import score_flags, valid_scores, validate_policy
from tensorfold.engine.exact_sampling import Sampling, choose_rows

SHARDS = 8
SHARD_WIDTH = 32_768
TOP_K = 64
PACKET_WORDS = 2 * TOP_K + 1


def rank_packet(logits: torch.Tensor, rank: int) -> torch.Tensor:
    """Select the exact local K64 by score then global ID, without changing score bits."""
    if type(rank) is not int or not 0 <= rank < SHARDS:
        raise ValueError("rank must identify one of the eight vocabulary shards")
    if (logits.ndim != 2 or logits.shape[1] != SHARD_WIDTH or logits.dtype != torch.float32
            or not logits.is_contiguous() or logits.is_neg()):
        raise ValueError("expected contiguous FP32 Gemma shard logits [rows, 32768]")

    bits = logits.view(torch.int32)
    # Both zero signs compare equal. Canonicalize only the key, preserving the
    # original signed-zero representation in the selected score word.
    bits = torch.where(bits == -(1 << 31), 0, bits)
    ordered = bits ^ ((bits >> 31) & 0x7fffffff)
    reverse = torch.arange(SHARD_WIDTH - 1, -1, -1, dtype=torch.int64, device=logits.device)
    # Multiplication gives the high 32-bit signed key followed by 15 zero
    # bits. The full key fits signed64 even for every possible FP32 bit pattern.
    keys = ordered.to(torch.int64).mul_(1 << 15).bitwise_or_(reverse)
    _, columns = torch.topk(keys, TOP_K, dim=-1, sorted=True)
    selected = logits.gather(1, columns)
    scores = selected.contiguous().view(torch.int32).to(torch.int64)
    ids = columns + rank * SHARD_WIDTH
    invalid = score_flags(logits)[:, None].to(torch.int64)
    return torch.cat((scores, ids, invalid), dim=1)


def packet_fields(packets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode trusted rank packets in rank order, retaining every raw FP32 score bit."""
    if (packets.ndim != 3 or packets.shape[0] != SHARDS or packets.shape[2] != PACKET_WORDS
            or packets.dtype != np.int64):
        raise ValueError("expected eight int64 rank packets [rank, rows, 129]")
    rows = packets.shape[1]
    scores = packets[:, :, :TOP_K].astype(np.int32).view(np.float32)
    ids = packets[:, :, TOP_K:2 * TOP_K]
    invalid = packets[:, :, -1].any(axis=0)
    return scores.swapaxes(0, 1).reshape(rows, SHARDS * TOP_K), ids.swapaxes(0, 1).reshape(
        rows, SHARDS * TOP_K), invalid


def sample_packets(packets: np.ndarray, positions: Sequence[int], sampling: Sampling | None) -> list[int]:
    """Choose from the exact K64 union using the existing position-keyed host rule."""
    scores, ids, invalid = packet_fields(packets)
    if len(positions) != len(scores):
        raise ValueError("one absolute position per shortlist row required")
    validate_policy(positions, sampling)
    if invalid.any():
        raise ValueError("sampling scores contain NaN or positive infinity")
    if sampling is None or sampling.temperature <= 0:
        maxima = scores.max(axis=1, keepdims=True)
        if not np.isfinite(maxima).all():
            raise ValueError("a complete vocabulary row needs at least one finite score")
        return np.where(scores == maxima, ids, np.iinfo(np.int64).max).min(axis=1).tolist()
    if sampling.top_k != TOP_K:
        raise ValueError("the Gemma shortlist diagnostic requires stochastic top_k=64")
    # Any token outside its rank's canonical K64 already loses to 64
    # global candidates. Even a cross-rank boundary tie needs no full row.
    valid_scores(scores)
    return choose_rows(scores, ids, np.asarray(positions, dtype=np.uint64), sampling)
