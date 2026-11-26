"""Exact rank-local candidates for the bounded TP8 Gemma verify experiment."""

WORLD, SHARD, K = 8, 32768, 64
WORDS = 2 * K + 1
BUCKETS = (4, 8, 16)
VERIFY_ROWS = 3


def eligible(streams):
    from tensorfold.engine.exact_sampling import Sampling

    return all(not stream.greedy and stream.constraint is None and stream.history is None
               and stream.probabilities is None and type(stream.sampling) is Sampling and stream.sampling.top_k == K
               for stream in streams)


def rank_packet(logits, rank):
    """Order FP32 scores by value then local column and transfer the original words."""
    import torch
    from tensorfold.cuda.sampling import score_flags

    if (logits.ndim != 2 or logits.shape[1] != SHARD or logits.dtype != torch.float32
            or not logits.is_contiguous() or logits.is_neg()):
        raise ValueError("expected contiguous FP32 Gemma shard logits")
    bits = logits.view(torch.int32)
    # Signed zero has one ordering key. Preserve its original score representation in the packet.
    bits = torch.where(bits == -(1 << 31), 0, bits)
    ordered = bits ^ ((bits >> 31) & 0x7fffffff)
    reverse = torch.arange(SHARD - 1, -1, -1, dtype=torch.int64, device=logits.device)
    keys = ordered.to(torch.int64).mul_(1 << 15).bitwise_or_(reverse)
    _, columns = torch.topk(keys, K, dim=-1, sorted=True)
    scores = logits.gather(1, columns).contiguous().view(torch.int32).to(torch.int64)
    ids = columns + rank * SHARD
    invalid = score_flags(logits)[:, None].to(torch.int64)
    return torch.cat((scores, ids, invalid), dim=1)


def choose_packet(landed, positions, sampling):
    """Choose one request's rows from the landed rank-major K64 packets."""
    import numpy as np
    from tensorfold.cuda.sampling import valid_scores, validate_policy
    from tensorfold.engine.exact_sampling import choose_rows

    validate_policy(positions, sampling)
    packets = landed.numpy()
    if packets[:, :, -1].any():
        raise ValueError("sampling scores contain NaN or positive infinity")
    scores = packets[:, :, :K].astype(np.int32).view(np.float32)
    ids = packets[:, :, K:2 * K]
    scores = scores.swapaxes(0, 1).reshape(len(positions), WORLD * K)
    ids = ids.swapaxes(0, 1).reshape(len(positions), WORLD * K)
    valid_scores(scores)
    # Every omitted token follows at least K from its own shard by score and global ID.
    # The same globally ordered K values enter FP64 temperature, nucleus and keyed choice.
    return choose_rows(scores, ids, np.asarray(positions, dtype=np.uint64), sampling)
