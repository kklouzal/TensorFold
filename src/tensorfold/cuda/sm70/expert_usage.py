"""Count sampled logical expert routes on the serving stream."""

import torch
import triton
import triton.language as tl

from .triton_options import COMPILER_OPTIONS


PREFILL = 0
DECODE = 1
_TILE = 512


@triton.jit(do_not_specialize=["n_routes"])
def _count_routes(ids, live, counts, n_routes, HAS_LIVE: tl.constexpr, TOP_K: tl.constexpr,
                  EXPERTS: tl.constexpr, TILE: tl.constexpr, LAYER_STRIDE: tl.constexpr = 0):
    if LAYER_STRIDE:
        layer = tl.program_id(1)
        ids += layer * LAYER_STRIDE
        counts += layer * EXPERTS
    route = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    valid = route < n_routes
    if HAS_LIVE:
        valid &= tl.load(live + route // TOP_K, mask=valid, other=False)
    expert = tl.load(ids + route, mask=valid, other=-1)
    valid &= (expert >= 0) & (expert < EXPERTS)
    # Put invalid lanes in the first unused bin. In particular, padding
    # with expert id zero must contribute nothing to expert zero.
    histogram = tl.histogram(tl.where(valid, expert, EXPERTS).to(tl.int32), TILE)
    bins = tl.arange(0, TILE)
    tl.atomic_add(counts + bins, histogram.to(tl.int64), mask=(bins < EXPERTS) & (histogram != 0), sem="relaxed")


class ExpertUsage:
    """One rank's route counter and at most one pinned CPU snapshot in flight.

    Capture may borrow ``counts`` and the validity mask for the lifetime of its
    graphs. Replay, eager writes, snapshots and resets use the same ordered
    serving stream. The caller keeps the counter alive until graphs retire.
    """

    def __init__(self, device, *, layers: int, experts: int, top_k: int):
        if (type(layers) is not int or layers <= 0 or type(experts) is not int or not 0 < experts < _TILE
                or type(top_k) is not int or not 0 < top_k <= experts):
            raise ValueError("unsupported expert usage geometry")
        self.layers, self.experts, self.top_k = layers, experts, top_k
        self.counts = torch.zeros((2, layers, experts), dtype=torch.int64, device=device)
        self._host = torch.empty(self.counts.shape, dtype=torch.int64, pin_memory=True)
        self._ready = torch.cuda.Event()
        self._pending = False

    def count_routes(self, ids, live=None, *, layer: int, phase: int) -> None:
        """Add global route IDs before rank-local remapping or masking.

        ``live`` excludes padding, unsampled rows and graph warm-ups. Omit it
        only for an eager call whose rows are all selected logical work.
        """
        if (type(phase) is not int or phase not in (PREFILL, DECODE)
                or type(layer) is not int or not 0 <= layer < self.layers):
            raise ValueError("invalid expert usage phase or layer")
        if (ids.ndim != 2 or ids.shape[1] != self.top_k or ids.device != self.counts.device
                or ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous()):
            raise ValueError("expert usage requires contiguous global route IDs on its counter device")
        if live is not None and (live.shape != (ids.shape[0],) or live.dtype != torch.bool
                                 or live.device != ids.device or not live.is_contiguous()):
            raise ValueError("expert usage requires one contiguous boolean validity value per route row")
        n_routes = ids.numel()
        if n_routes:
            _count_routes[(triton.cdiv(n_routes, _TILE),)](
                ids, ids if live is None else live, self.counts[phase, layer], n_routes, live is not None,
                self.top_k, self.experts, _TILE, **COMPILER_OPTIONS,
            )

    def count_decode_layers(self, ids, active_rows: int) -> None:
        """Count the populated row prefix of every layer in one launch after decode replay.

        The shared decode stream orders this launch before any shape reuses the ID bank.
        Zero rows warms the kernel with all loads and atomic updates masked.
        """
        if (ids.ndim != 3 or ids.shape[0] != self.layers or ids.shape[1] < 1 or ids.shape[2] != self.top_k
                or ids.device != self.counts.device or ids.dtype != torch.int32 or not ids.is_contiguous()
                or type(active_rows) is not int or not 0 <= active_rows <= ids.shape[1]):
            raise ValueError("decode route counts require a contiguous int32 [layers, rows, top_k] bank and a row prefix")
        routes = active_rows * self.top_k
        _count_routes[(max(1, triton.cdiv(routes, _TILE)), self.layers)](
            ids, ids, self.counts[DECODE], routes, False, self.top_k, self.experts, _TILE,
            ids.shape[1] * self.top_k, **COMPILER_OPTIONS,
        )

    def request_snapshot(self) -> bool:
        """Queue a copy and reset, or retain counts if a copy is already pending."""
        if self._pending:
            return False
        self._host.copy_(self.counts, non_blocking=True)
        self._ready.record(torch.cuda.current_stream(self.counts.device))
        self._pending = True
        self.counts.zero_()
        return True

    def poll_snapshot(self):
        """Return an independent CPU snapshot once its asynchronous copy has landed."""
        if not self._pending or not self._ready.query():
            return None
        result = self._host.clone()
        self._pending = False
        return result
