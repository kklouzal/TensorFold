"""A text model's whole pass over a few short inputs, recorded at startup (a CUDA graph) and replayed.

A short input's few microseconds of arithmetic a launch are less than the launch itself costs the main model's thread. A replay
is one launch. Shapes and addresses are fixed: inputs are copied into the recorded ones, padded to the recorded size.
"""

from __future__ import annotations

import numpy as np
import torch

from . import arith as A


class Recorded:
    """Up to ``count`` inputs of up to ``length`` tokens through ``model`` (its ``embed``, ``state``, ``run``, ``finish``), with
    the interface of a model of one layer. Its result is overwritten by the next replay of any recording that shares its
    pool: the caller copies it first, on the same stream. ``beside``: a recording of the same model at least as large, whose
    input buffer this one uses too, so one's pass runs before the other's begins."""

    layers = 1

    def __init__(self, model, count: int, length: int, beside: Recorded | None = None):
        self.model, self.count, self.length = model, count, length
        if beside is None:
            self.x = model.embed(np.zeros((count, length), dtype=np.int64))
        else:
            width = beside.x.shape[-1]
            self.x = beside.x.view(-1)[:count * length * width].view(count, length, width)
        self.lengths = A.upload([length] * count, self.x.device)
        self.graph = self.out = None

    def record(self, pool, stream) -> None:
        """Every rank at once: the pass sums over the ranks. After ``rehearse`` on the same stream."""
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            self.out = self._pass()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = graph

    def rehearse(self, stream) -> None:
        """The pass unrecorded, every rank at once: compiles the kernels and grows every library's scratch, neither of which
        a recording may do."""
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._pass()
        torch.cuda.current_stream().wait_stream(stream)

    def _pass(self):
        # On a copy: a model may add to its input in place, and what lies in the padding must stay finite.
        state = self.model.state(self.x.clone(), self.lengths)
        self.model.run(state, self.model.layers)
        return self.model.finish(state)

    def begin(self, ids, lengths) -> dict:
        count, longest = ids.shape
        if not 0 < count <= self.count or longest > self.length or len(lengths) != count \
                or not all(0 < n <= longest for n in lengths):
            raise ValueError(f"{count} inputs of {longest} tokens for a pass recorded for {self.count} of {self.length}")
        self.x[:count, :longest].copy_(self.model.embed(ids))
        self.lengths.copy_(A.upload([*lengths, *[1] * (self.count - count)], self.x.device))
        return dict(count=count, next=0)

    def run(self, state: dict, stop: int) -> None:
        if self.graph is not None:
            self.graph.replay()
        else:
            self.out = self._pass()
        state["next"] = stop

    def finish(self, state: dict):
        if state["next"] != self.layers:
            raise RuntimeError("the recorded pass has not run")
        return self.out[:state["count"]]
