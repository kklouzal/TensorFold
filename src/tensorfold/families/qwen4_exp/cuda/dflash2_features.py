"""Target feature capture with bounded, transaction-owned frame storage.

Two pairing-declared feature boundaries exist for a tap ``L``:
``COMPLETED`` is the mean of the four completed HC streams after block ``L``
(the pending MoE write-back applied to a copy); ``ATTENTION_MIX`` is the mixed
attention input of block ``L + 1`` (its HC read-out, ``b.mixed``), which the
Qwen4-35B-A3B DFlash2 draft was trained on (llama.cpp 92dac8bf
``LLAMA_LAYER_INPUT_ATTN_MIX``: RadixArk taps 19..35 read blocks 20..36).
"""
from __future__ import annotations

import torch

COMPLETED = "completed-block-before-final-hc-output-mixer"
ATTENTION_MIX = "following-block-attention-mix"
BOUNDARIES = (COMPLETED, ATTENTION_MIX)


class FeatureFrame:
    def __init__(self, config, rows, device, *, target_dtype=torch.float16, boundary=COMPLETED):
        if type(rows) is not int or rows < 1:
            raise ValueError("DFlash2 feature frame rows must be positive")
        if boundary not in BOUNDARIES:
            raise ValueError("DFlash2 feature boundary is not an implemented capture point")
        self.config, self.rows, self.boundary = config, rows, boundary
        self.features = torch.empty((rows, len(config.taps), config.hidden), dtype=torch.float16, device=device)
        completed = boundary == COMPLETED  # the mix boundary reads the target's own read-out, no stream copy
        self.completed = torch.empty((rows if completed else 0, config.hc_streams * config.hidden),
                                     dtype=target_dtype, device=device)
        self.pss = torch.empty((rows if completed else 0, config.hidden // 256, config.hc_streams),
                               dtype=torch.float32, device=device)
        self.readers = 0
        self.generation = 0

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.features, self.completed, self.pss))

    def begin(self, segs, buffers):
        if self.readers:
            raise ValueError("DFlash2 feature frame still has an unresolved accepted-prefix reader")
        rows = segs[-1][2]
        if rows > self.rows:
            raise ValueError("DFlash2 target frame exceeds allocated feature capture rows")
        self.generation += 1
        return Capture(self, tuple(segs), buffers, self.generation)


class Capture:
    def __init__(self, owner, segs, buffers, generation):
        self.owner, self.segs, self.buffers, self.generation = owner, segs, buffers, generation
        self.seen = []
        self.published = False

    def _next_tap(self, layer):
        config = self.owner.config
        if layer not in config.taps:
            return False
        if self.owner.generation != self.generation or self.seen != list(config.taps[:len(self.seen)]):
            raise ValueError("DFlash2 target feature capture is stale or out of order")
        if len(self.seen) >= len(config.taps) or layer != config.taps[len(self.seen)]:
            raise ValueError("DFlash2 target feature tap order differs from the declared manifest")
        return True

    def attention_mix(self, layer, mixed):
        """Block ``layer``'s mixed attention input (``mixed[:R]``, before its attention): tap ``layer - 1``."""
        if self.owner.boundary != ATTENTION_MIX or not self._next_tap(layer - 1):
            return
        for _target, lo, hi in self.segs:
            self.owner.features[lo:hi, len(self.seen)].copy_(mixed[lo:hi])
        self.seen.append(layer - 1)

    def completed_layer(self, layer, weights, pending):
        if self.owner.boundary != COMPLETED or not self._next_tap(layer):
            return
        config = self.owner.config
        from .forward import _writeback

        for _target, lo, hi in self.segs:
            rows = hi - lo
            completed = self.owner.completed[lo:hi]
            completed.copy_(self.buffers.h[lo:hi])
            # Capturing a mixed frame must not perform draft feature work for
            # serial-only rows. The HC operator requires contiguous gathered
            # partials; only this enabled span is materialized, in rank order.
            if pending is not None:
                mode, values, weights0, inject = pending
                partial = values[:, lo:hi].contiguous() if mode in (3, 4) else values[lo:hi]
                part = (mode, partial, None if weights0 is None else weights0[lo:hi], inject[lo:hi])
                _writeback(completed, self.owner, rows, weights.cfg, part, pss=self.owner.pss[lo:hi])
            mean = completed.reshape(rows, config.hc_streams, config.hidden).float().mean(1).half()
            self.owner.features[lo:hi, len(self.seen)].copy_(mean)
        self.seen.append(layer)

    def finish(self):
        if self.published:
            raise ValueError("DFlash2 target feature frame was already published")
        if self.owner.generation != self.generation or tuple(self.seen) != self.owner.config.taps:
            raise ValueError("DFlash2 completed-layer feature capture is incomplete")
        self.published = True
        return self.owner.features[:self.segs[-1][2]].flatten(1)
