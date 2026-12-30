"""Tensor-parallel arithmetic of the companion models.

Precision: matrices are FP16 (BF16 checkpoints convert exactly in FP16's normal range), every product accumulates and
returns FP32, and residuals, norms, RoPE, softmax and the sums over the ranks are FP32. V100 tensor cores take FP16
operands only. EmbeddingGemma 2's card warns of overflow with FP16 activations: here only a product's operands are FP16.

Placement: every rank holds an equal share of each split matrix and the same residual rows. A rank computes its part of
an attention or MLP block, and one FP32 sum over the ranks completes it."""

from __future__ import annotations

import json
import math
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

OPERANDS = torch.float16        # of every product; its sums are FP32
SCORE_ELEMENTS = 32 << 20       # attention scores held at once (FP32: 128 MiB), whatever the sequence length
PIECE_ROWS = 8192              # rows an MLP works on at once: a longer input's hidden rows would take the most memory
WINDOW_ROWS = 1024              # query rows of one step of windowed attention: its keys are these rows and both windows
WEIGHT_SCALE = 4096.0           # softmax weights are scaled into FP16's normal range, their product scaled back in FP32


def product(a, b):
    """[N, r, k] x [N, k, c] (or without N): FP16 operands, FP32 accumulation and result."""
    a, b = a.to(OPERANDS), b.to(OPERANDS)
    if a.device.type == "cuda":
        return (torch.mm if a.ndim == 2 else torch.bmm)(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()                        # the CPU has no mixed-precision product: the same operands


def linear(x, weight):
    """``x`` [..., k] times ``weight`` [n, k]^T, FP32."""
    return product(x.reshape(-1, x.shape[-1]), weight.t()).view(*x.shape[:-1], weight.shape[0])


def by_rows(run, x):
    """``run(x)`` for [B, n, d] ``x`` whose rows do not depend on each other, at most ``PIECE_ROWS`` at a time."""
    step = max(1, PIECE_ROWS // x.shape[0])
    if x.shape[1] <= step:
        return run(x)
    out = None
    for a in range(0, x.shape[1], step):
        part = run(x[:, a:a + step])
        if out is None:
            out = torch.empty((*x.shape[:2], part.shape[-1]), dtype=part.dtype, device=x.device)
        out[:, a:a + step] = part
    return out


def rms_norm(x, weight=None, eps=1e-6):
    y = x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    return y if weight is None else y * weight


def rotary(positions, dim: int, theta: float):
    """(cos, sin) [n, dim / 2] of each position."""
    inverse = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim)
    angles = positions.float()[:, None] * inverse
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    """RoPE of ``x`` [B, n, heads, dim] in the two-halves layout."""
    cos, sin = cos[:, None], sin[:, None]
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


@dataclass(frozen=True)
class HeadSplit:
    """One rank's attention work. Where the heads do not divide by the ranks, a head's query rows are cut into ``parts``
    and the ranks that share the head hold its weights and take different rows. ``runs``: (first, end) index into the
    rank's heads, then the (first, end) part of the rows those heads compute."""

    heads: range
    kv: range
    runs: tuple[tuple[int, int, int, int], ...]
    parts: int
    kv_index: tuple[int, ...]           # the rank's KV group of each of its heads

    @classmethod
    def of(cls, heads: int, kv_heads: int, rank: int, world: int) -> HeadSplit:
        if world < 1 or not 0 <= rank < world or heads < 1 or kv_heads < 1 or heads % kv_heads:
            raise ValueError(f"{heads} attention heads ({kv_heads} KV) do not split over rank {rank} of {world}")
        parts = math.lcm(heads, world) // heads
        units = heads * parts // world
        rows: dict[int, list[int]] = {}
        for unit in range(rank * units, (rank + 1) * units):
            rows.setdefault(unit // parts, []).append(unit % parts)
        own = list(rows)
        runs: list[tuple[int, int, int, int]] = []
        for i, head in enumerate(own):
            span = rows[head][0], rows[head][-1] + 1
            if runs and runs[-1][2:] == span:
                runs[-1] = (runs[-1][0], i + 1, *span)
            else:
                runs.append((i, i + 1, *span))
        groups = [head * kv_heads // heads for head in own]
        return cls(range(own[0], own[-1] + 1), range(groups[0], groups[-1] + 1), tuple(runs), parts,
                   tuple(g - groups[0] for g in groups))


def attend(q, k, v, *, first=0, scale=1.0, window=None, causal=False, lengths=None):
    """Attention of the query rows [first, first + r) of N sequences: ``q`` [N, r, d], ``k`` and ``v`` [N, n, d] -> FP32
    [N, r, d]. ``window``: keys at most that far away on either side; ``causal``: none after the row; ``lengths`` [N]:
    each sequence's keys, the rest is padding. Rows go in steps that bound the scores held at once."""
    count, rows, _ = q.shape
    n = k.shape[1]
    q, k, v = (t.to(OPERANDS) for t in (q, k, v))
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    step = max(1, SCORE_ELEMENTS // (count * n))
    if window is not None and n > window + 1:
        step = min(step, WINDOW_ROWS)
    keys = torch.arange(n, device=q.device)
    for a in range(0, rows, step):
        b = min(rows, a + step)
        lo = 0 if window is None else max(0, first + a - window)
        hi = min(n, first + b if causal else n if window is None else first + b + window)
        scores = product(q[:, a:b], k[:, lo:hi].transpose(1, 2))
        if scale != 1.0:
            scores.mul_(scale)
        # The least finite score, not -inf: a padding row may have no key left, and must stay finite.
        least = torch.finfo(torch.float32).min
        if causal and b - a > 1:
            scores.masked_fill_(keys[lo:hi] > keys[first + a:first + b, None], least)
        elif window is not None and hi - lo > window + 1:
            scores.masked_fill_((keys[lo:hi] - keys[first + a:first + b, None]).abs() > window, least)
        if lengths is not None:
            scores.masked_fill_(keys[None, None, lo:hi] >= lengths[:, None, None], least)
        weights = scores.softmax(-1).mul_(WEIGHT_SCALE)
        del scores                                          # each is up to ``SCORE_ELEMENTS``: never two steps' at once
        out[:, a:b] = product(weights, v[:, lo:hi]).div_(WEIGHT_SCALE)
        del weights
    return out


def split_attention(split: HeadSplit, q, k, v, *, lengths=None, **options):
    """The rank's part [B, n, own heads x d] of the attention output, zero in rows another rank computes. ``q``
    [B, n, own heads, d], ``k`` and ``v`` [B, n, own KV groups, d]."""
    batch, n, heads, dim = q.shape
    whole = split.parts == 1
    out = None if whole else torch.zeros((batch, n, heads, dim), dtype=torch.float32, device=q.device)

    for a, b, first, end in split.runs:
        r0, r1 = n * first // split.parts, n * end // split.parts
        if r0 == r1:
            continue
        keys, values = (torch.stack([t[:, :, group] for group in split.kv_index[a:b]], 1).flatten(0, 1) for t in (k, v))
        limit = None if lengths is None else lengths.repeat_interleave(b - a)
        part = attend(q[:, r0:r1, a:b].transpose(1, 2).flatten(0, 1), keys, values, first=r0, lengths=limit, **options)
        part = part.view(batch, b - a, r1 - r0, dim).transpose(1, 2)
        if whole:
            return part.reshape(batch, n, heads * dim)
        out[:, r0:r1, a:b] = part
    return out.view(batch, n, heads * dim)


class Weights:
    """One rank's reader of a checkpoint directory's ``model.safetensors``: only the rows or columns asked for are read."""

    def __init__(self, root, device):
        from safetensors import safe_open

        self.path = Path(root) / "model.safetensors"
        self.file = safe_open(self.path, framework="pt", device="cpu")
        self.names = frozenset(self.file.keys())
        self.device = torch.device(device)
        self.used: set[str] = set()
        self.bytes = 0

    def _read(self, name, rows=None, columns=None):
        self.used.add(name)
        if rows is None and columns is None:
            return self.file.get_tensor(name)
        part = self.file.get_slice(name)
        height, width = part.get_shape()
        rows, columns = rows or range(height), columns or range(width)
        if rows.stop > height or columns.stop > width:
            raise ValueError(f"{name} is {height} x {width}: rows {rows} and columns {columns} are outside it")
        return part[rows.start:rows.stop, columns.start:columns.stop]

    def _place(self, value):
        value = value.contiguous().to(self.device)
        self.bytes += value.numel() * value.element_size()
        return value

    def matrix(self, name, rows=None, columns=None):
        """An FP16 matrix (part). The conversion is exact but for values below FP16's normal range (within 2^-25)."""
        wide = self._read(name, rows, columns).float()
        half = wide.half()
        if not bool(torch.isfinite(half).all()) or float((half.float() - wide).abs().max()) > 2.0 ** -25:
            raise ValueError(f"{name} does not fit FP16")
        return self._place(half)

    def vector(self, name):
        """A norm, scale, convolution or table in FP32."""
        return self._place(self._read(name).float())

    def table(self, name, rows: int):
        """The first ``rows`` entries of a [pages, entries, width] table, in the checkpoint's type."""
        self.used.add(name)
        return self._place(self.file.get_slice(name)[:, :rows])

    def number(self, name) -> float:
        return float(self._read(name).float())

    def check_all_used(self, *ignored: str) -> None:
        left = sorted(n for n in self.names - self.used if not n.startswith(ignored))
        if left:
            raise ValueError(f"{self.path} has {len(left)} tensors this model does not know, such as {left[:3]}")


class TokenTable:
    """The checkpoint's BF16 token embeddings, mapped from the file (the ranks share its pages in host memory; a table
    on the GPUs would cost more than a model's split layers). ``rows(ids)``: FP32 rows on ``device``, exact."""

    def __init__(self, path, name: str, device):
        with open(path, "rb") as file:
            size = struct.unpack("<Q", file.read(8))[0]
            entry = json.loads(file.read(size))[name]
        if entry["dtype"] != "BF16" or len(entry["shape"]) != 2:
            raise ValueError(f"{name} must be a BF16 matrix, not {entry['dtype']} {entry['shape']}")
        self.vocabulary, self.width = entry["shape"]
        self.data = np.memmap(path, dtype="<i2", mode="r", offset=8 + size + entry["data_offsets"][0],
                              shape=(self.vocabulary, self.width))
        self.data.base.madvise(mmap.MADV_WILLNEED)          # a row read from the disk would hold up the main model's rounds
        self.device = torch.device(device)

    def rows(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size and not 0 <= int(ids.min()) <= int(ids.max()) < self.vocabulary:
            raise ValueError("a token id is outside the vocabulary")
        rows = torch.from_numpy(self.data[ids]).view(torch.bfloat16)
        if self.device.type == "cuda":
            rows = rows.pin_memory().to(self.device, non_blocking=True)
        return rows.float()


def share(total: int, rank: int, world: int) -> range:
    """Rank ``rank``'s equal part of ``total`` rows."""
    if total % world:
        raise ValueError(f"{total} rows do not split over {world} GPUs")
    part = total // world
    return range(rank * part, (rank + 1) * part)


def spread(groups: range, width: int) -> range:
    """The rows of whole heads ``groups`` of ``width`` rows each."""
    return range(groups.start * width, groups.stop * width)


def upload(values, device):
    """A few host integers as a device tensor. ``torch.tensor(values, device=...)`` would wait until the GPU has done all
    work launched before it, the main model's too."""
    return torch.tensor(values).to(device, non_blocking=True)
