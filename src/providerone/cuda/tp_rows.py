"""Rank 0's decisions over vocabulary-parallel logits rows, shared by the TP8 lanes (Gemma 4 SM70, DeepSeek V4.1).

The compact greedy packet: per rank and row the maximum of its contiguous vocabulary shard, that maximum's first
column as a global ID and a NaN/+inf flag, all-gathered as [world, rows, 3] FP32. The first rank holding the global
maximum gives its first column: exactly ``argmax`` of the concatenated full row (the shards are contiguous in rank
order, every value is the same FP32 word), with ``sample_rows``' greedy errors. Also the probabilities sink's
per-token score and the teacher-forced score packet (each family keeps its own row chunking around ``score_rows``).
"""

from __future__ import annotations

import numpy as np
import torch

SCORE_TOP = 20             # top log probabilities per teacher-forced score row


def compact_packet(local: torch.Tensor, rank: int) -> torch.Tensor:
    """This rank's [rows, 3] FP32 packet of its contiguous vocabulary shard ``local`` [rows, vocab / world]: the
    maximum, its first column as a global ID (torch.max's documented first-maximum rule; IDs < 2**24 are exact
    in FP32) and a NaN/+inf flag. CUDA tensors take one launch (``tp_rows_triton.row_packet``, the same bits)."""
    if local.is_cuda and local.ndim == 2 and local.dtype == torch.float32 and local.stride(1) == 1:
        from providerone.cuda.tp_rows_triton import row_packet

        return row_packet(local, rank)
    values, index = local.max(dim=-1)
    bad = (torch.isnan(local) | torch.isposinf(local)).any(dim=-1)
    return torch.stack([values, (index + rank * local.shape[1]).float(), bad.float()], -1).contiguous()


def greedy_tokens(host: torch.Tensor, n: int):
    """The compact packet [world, bucket, 3] (on the host, landed) -> per real row (token, error or None)."""
    best = host.numpy()[:, :n]
    choice = best[:, :, 0].argmax(axis=0)                  # first (lowest) rank among equal maxima
    rows = np.arange(n)
    tokens = best[choice, rows, 1].astype(np.int64).tolist()
    finite = np.isfinite(best[choice, rows, 0]).tolist()
    bad = best[:, :, 2].any(axis=0).tolist()
    return [(None, ValueError("sampling scores contain NaN or positive infinity")) if b else
            (None, ValueError("a complete vocabulary row needs at least one finite score")) if not f else (t, None)
            for t, f, b in zip(tokens, finite, bad)]


def score_token(s, logits: torch.Tensor, position: int, token: int, origin) -> None:
    """``s``'s probabilities sink: the log probability of ``token`` after ``position`` (and the sink's top
    alternatives) from the last row of ``logits``; ``origin`` labels the row for a sink that records origins."""
    sink = s.probabilities
    lp = torch.log_softmax(logits[-1:].float(), -1)[0]
    if sink.top:
        values, ids = torch.topk(lp, sink.top)
        tops, topv = ids.tolist(), values.tolist()
    else:
        tops, topv = [], []
    nxt = position + 1
    if nxt < sink.start:
        return
    sink.add([nxt], [token], [float(lp[token])], [tops], [topv])
    if hasattr(sink, "origins"):
        sink.origins([nxt], [origin])


def score_rows(comm, rank: int, world: int, local: torch.Tensor, targets):
    """Per row of this rank's contiguous vocabulary shard ``local`` [rows, vocab / world]: (target log probability,
    top SCORE_TOP log probabilities, their ids) merged across the shards. Every rank sends its log-sum-exp, target
    logit (-inf outside its shard), top entries and their global IDs in one [rows, 2 + 2 * SCORE_TOP] packet, so
    every rank makes the same single ``comm.all_gather`` and returns the same lists."""
    rows, shard = local.shape
    base = rank * shard
    lse = torch.logsumexp(local, -1)
    t = torch.tensor(targets, dtype=torch.int64, device=local.device) - base
    inside = (t >= 0) & (t < shard)
    tl = torch.where(inside, local.gather(1, t.clamp(0, shard - 1)[:, None])[:, 0],
                     torch.full_like(lse, float("-inf")))
    tv, ti = torch.topk(local, SCORE_TOP, -1)
    packet = torch.cat([lse[:, None], tl[:, None], tv, (ti + base).float()], 1).contiguous()
    recv = torch.empty((world,) + tuple(packet.shape), dtype=torch.float32, device=local.device)
    comm.all_gather(packet, recv)
    glse = torch.logsumexp(recv[:, :, 0], 0)
    target = recv[:, :, 1].max(0).values - glse
    values = recv[:, :, 2:2 + SCORE_TOP].permute(1, 0, 2).reshape(rows, -1)
    index = recv[:, :, 2 + SCORE_TOP:].permute(1, 0, 2).reshape(rows, -1)
    top, order = torch.topk(values, SCORE_TOP, -1)
    return target.tolist(), (top - glse[:, None]).tolist(), index.gather(1, order).long().tolist()
