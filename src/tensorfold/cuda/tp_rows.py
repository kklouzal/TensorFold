"""Rank 0's decisions over vocabulary-parallel logits rows, shared by the TP8 lanes (Gemma 4 SM70, DeepSeek V4.1).

The compact greedy packet: per rank and row the maximum of its contiguous vocabulary shard, that maximum's first
column as a global ID and a NaN/+inf flag, all-gathered as [world, rows, 3] FP32. The first rank holding the global
maximum gives its first column: exactly ``argmax`` of the concatenated full row (the shards are contiguous in rank
order, every value is the same FP32 word), with ``sample_rows``' greedy errors. Also the probabilities sink's
per-token score.
"""

from __future__ import annotations

import numpy as np
import torch


def compact_packet(local: torch.Tensor, rank: int) -> torch.Tensor:
    """This rank's [rows, 3] FP32 packet of its contiguous vocabulary shard ``local`` [rows, vocab / world]: the
    maximum, its first column as a global ID (torch.max's documented first-maximum rule; IDs < 2**24 are exact
    in FP32) and a NaN/+inf flag."""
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
