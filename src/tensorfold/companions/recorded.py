"""A text model's whole pass over one size of batch, recorded at startup (CUDA graphs) and replayed.

A short input's few microseconds of arithmetic a launch are less than the launch itself costs the main model's thread. A replay
is one launch. Shapes and addresses are fixed: a batch is copied into the recorded ones, whose other rows hold nothing.
"""

from __future__ import annotations

import numpy as np
import torch

from . import arith as A
from .packed import Batch


class Recorded:
    """A pass of ``model`` (its ``embed``, ``state``, ``run``, ``finish``) over ``bins`` bins of ``length`` tokens, with the
    interface of a model of ``parts`` layers: a part, one replay, is that share of the model's layers, for a pass too long for one
    time slice. No other recording of the pool may run between its parts. Its result is overwritten by the next replay
    of any recording that shares its pool: the caller copies it first, on the same stream. ``beside``: a recording of the same
    model at least as large, whose input buffer this one uses too, so one's pass runs before the other's begins."""

    def __init__(self, model, length: int, bins: int = 1, parts: int = 1, beside: Recorded | None = None):
        self.model, self.length, self.bins, self.layers = model, length, bins, parts
        self.rows = bins * length
        self.inputs = max(1, self.rows // 8)            # a search has at least eight tokens with its instruction
        if beside is None:
            self.x = model.embed(np.zeros((bins, length), dtype=np.int64))
        else:
            width = beside.x.shape[-1]
            self.x = beside.x.view(-1)[:self.rows * width].view(bins, length, width)
        self.words = torch.zeros(5 * self.rows + 2 * self.inputs, dtype=torch.int32, device=self.x.device)
        self.table = self.words[:5 * self.rows].view(5, bins, length)
        self.spans = self.words[5 * self.rows:].view(2, self.inputs)
        self.graphs: list = []
        self.state = self.out = None

    def record(self, pool, stream) -> None:
        """Every rank at once: the pass sums over the ranks. After ``rehearse`` on the same stream."""
        stream.wait_stream(torch.cuda.current_stream())
        for part in range(self.layers):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                self._part(part)
            self.graphs.append(graph)
        torch.cuda.current_stream().wait_stream(stream)

    def rehearse(self, stream) -> None:
        """The pass unrecorded, every rank at once: compiles the kernels and grows every library's scratch, neither of which
        a recording may do."""
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for part in range(self.layers):
                self._part(part)
        torch.cuda.current_stream().wait_stream(stream)

    def _part(self, part: int) -> None:
        if not part:
            # On a copy: a model may add to its input in place, and what lies in unused rows must stay finite.
            self.state = self.model.state(self.x.clone(), self.table, self.spans)
        self.model.run(self.state, self.model.layers * (part + 1) // self.layers)
        if part + 1 == self.layers:
            self.out, self.state = self.model.finish(self.state), None

    def begin(self, batch: Batch) -> dict:
        bins, length = batch.ids.shape
        count = batch.spans.shape[1]
        if bins > self.bins or length > self.length or bins > 1 and length != self.length or count > self.inputs:
            raise ValueError(f"{count} inputs in {bins} x {length} tokens for a pass recorded for {self.bins} x {self.length}")
        words = np.zeros(len(self.words), dtype=np.int32)
        words[:5 * self.rows].reshape(self.table.shape)[:, :bins, :length] = batch.table
        words[5 * self.rows:].reshape(self.spans.shape)[:, :count] = batch.spans
        self.x[:bins, :length].copy_(self.model.embed(batch.ids))
        self.words.copy_(A.upload(words, self.words.device))
        return dict(count=count, next=0)

    def run(self, state: dict, stop: int) -> None:
        for part in range(state["next"], stop):
            if self.graphs:
                self.graphs[part].replay()
            else:
                self._part(part)
        state["next"] = max(state["next"], stop)

    def finish(self, state: dict):
        if state["next"] != self.layers:
            raise RuntimeError("the recorded pass has not run")
        return self.out[:state["count"]]
