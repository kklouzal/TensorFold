"""The companion models beside the main model: every rank's operations, and rank 0's queue and time slices.

The ranks of the main model run a companion's layers in step, on the stream of the main model's own work: no second
CUDA context, and no order in which two sets of cross-GPU sums could wait for each other. Rank 0 decides everything
(``Work``); its operations reach the other ranks through the main model's control frames (``announce``).

Time: while the main model decodes, companion work runs in slices of about ``SLICE_MS`` of GPU time, and after each the
main model has the GPUs alone until the companions' share of the time is back at ``share``. With nothing else to do,
slices follow each other, at most two ahead of the GPU, so that an arriving prompt waits for little."""

from __future__ import annotations

import array
import threading
import time
from collections import deque
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch

from tensorfold.server.errors import CapacityError

from . import SHARE, fused
from .arith import OPERANDS
from .packed import Batch, Packing
from .recorded import Recorded

EMBED, RERANK, IMAGE, AUDIO = range(4)                  # the parts that run layers
BEGIN, RUN, FINISH = range(3)                           # operations
NAMES = {EMBED: "embedding", RERANK: "rerank", IMAGE: "image encoder", AUDIO: "audio encoder"}
RECORDED = 16                                           # the first kind of recorded pass

SLICE_MS = 16.0                 # GPU time of a slice beside live replies
IDLE_SLICE_MS = 30.0            # and with none
# Rows of one batch; one longer input runs alone. 16,384 embedding rows take 12% less than twice 8,192, rerank rows as long. While
# the other kind waits for its turn, a batch has no more than SHARED_TOKENS.
BATCH_TOKENS = {EMBED: 16384, RERANK: 8192}
SHARED_TOKENS = 8192
# Rows of a bin of an unrecorded batch: one of these or its longest input's. Attention looks at whole bins, so that 8,192 rows
# take 8 to 18% longer in bins of 2,048 than of 512; but of texts of 280 tokens a bin of 512 holds one, of 2,048 seven.
BINS = (512, 1024, 2048, 4096, 8192)
WAITING_TOKENS = 4 << 20        # accepted and not yet run: more is refused, to be retried
QUEUE_SEEN = 512                # waiting inputs looked at for one batch
SMALL_ROWS = 512                # rows of the small requests that overtake a long pass together
AHEAD = -1                      # the handle of their pass
# The (tokens of a bin, bins, parts) of the recorded passes: any inputs that fit. A part fits a time slice.
RECORDED_SHAPES = {EMBED: ((32, 1, 1), (64, 1, 1), (128, 1, 1), (256, 1, 1), (512, 1, 1), (1024, 1, 1), (512, 4, 2), (1024, 2, 2),
                           (2048, 1, 2)),
                   RERANK: ((64, 1, 1), (128, 1, 1), (256, 1, 1), (512, 1, 1), (1024, 1, 2), (512, 4, 3), (1024, 2, 3), (2048, 1, 3))}


class Companions:
    """One rank's models and what runs on them."""

    def __init__(self, config, *, rank: int, world: int, device, reduce=None, broadcast=None):
        from .embedding_gemma2 import EmbeddingGemma2
        from .qwen3_reranker import Qwen3Reranker

        self.config, self.rank, self.world, self.device = config, rank, world, torch.device(device)
        self.broadcast = broadcast
        options = dict(rank=rank, world=world, reduce=reduce, device=device)
        self.parts: dict[int, object] = {}
        self.bytes = 0
        if config.embedding is not None:
            model = EmbeddingGemma2(config.embedding, image_rows=config.encoder_rows, **options)
            self.parts.update({EMBED: model.text, IMAGE: model.image, AUDIO: model.audio})
            self.bytes += model.bytes
        if config.rerank is not None:
            self.parts[RERANK] = model = Qwen3Reranker(config.rerank, **options)
            self.bytes += model.bytes
        self.states: dict[int, dict] = {}
        self.features: dict[int, torch.Tensor] = {}
        self.costs: dict[int, Cost] = {}
        self.recorded: dict[int, list[int]] = {}        # a text model's kinds of recorded passes
        self.loaded_bytes = self.recorded_bytes = 0

    def record(self) -> None:
        """Build every kernel and record the short inputs' passes. Every rank at once, before the main model's KV pool takes
        the free memory: what they keep (``recorded_bytes``) is then no longer free. Nor is the code this loads
        (``loaded_bytes``: the kernels and the libraries' own), some of which the main model would load later."""
        cuda = self.device.type == "cuda"

        def free() -> int:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            return torch.cuda.mem_get_info()[0]

        shapes = sorted(((part, *shape) for part in RECORDED_SHAPES if part in self.parts for shape in RECORDED_SHAPES[part]),
                        key=lambda shape: -shape[1] * shape[2])         # the largest first: the others lie in its memory
        with torch.inference_mode():
            if cuda:
                at_first = free()
                pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
                self._build()
                for part, *shape in shapes:
                    Recorded(self.parts[part], *shape).rehearse(stream)
                before = free()
                self.loaded_bytes = at_first - before
            for part, *shape in shapes:
                largest = self.recorded.get(part)
                recorded = Recorded(self.parts[part], *shape, beside=self.parts[largest[0]] if largest else None)
                if cuda:
                    recorded.record(pool, stream)
                kind = RECORDED + sum(map(len, self.recorded.values()))
                self.recorded.setdefault(part, []).append(kind)
                self.parts[kind] = recorded
        if cuda:
            self.recorded_bytes = before - free()

    def pack(self, part: int, sequences, owners, rows: int | None = None) -> tuple[int, Packing, list[int]]:
        """(the kind of the next pass, its batch, the places in ``sequences`` of its inputs): the first input and those after it that
        still fit in ``rows`` (the kind's most where not given). It is the pass that does most of the waiting work per millisecond; what
        that leaves takes passes of its own, so one recorded pass that holds everything runs instead where it takes no longer than all
        of those. A recorded pass's parts cannot be cut and so must fit a slice; the other kind is ``part`` itself."""
        shortest = min(len(sequence) - sequence.shared for sequence in sequences)
        rows = rows or BATCH_TOKENS[part]

        def filled(left, length, bins, most):
            packing, places = Packing(length, bins), []
            for place in left:
                if packing.add(sequences[place].ids, sequences[place].shared, owners[place]):
                    places.append(place)
                if len(places) == most or (packing.opened == bins and length - packing.used < shortest):
                    break
            return packing, places

        def offers(left):
            """Every pass that could run the inputs ``left`` next: (kind, batch, places, ms)."""
            longest, found = max(BINS[0], max(len(sequences[place]) for place in left)), []
            for length in (longest, *(length for length in BINS if length > longest)):
                batch, places = filled(left, length, max(1, rows // length), len(left))
                found.append((part, batch, places, self.costs[part].layer(batch.rows, batch.width) * self.parts[part].layers))
            for kind in self.recorded.get(part, ()):
                recorded, each = self.parts[kind], self.costs[kind].layer(self.parts[kind].rows)
                if len(sequences[left[0]]) <= recorded.length and each <= SLICE_MS:
                    found.append((kind, *filled(left, recorded.length, recorded.bins, recorded.inputs), each * recorded.layers))
            return found

        def densest(found):
            return max(found, key=lambda offer: offer[1].asked / offer[3])

        everything = range(len(sequences))
        found = offers(everything)
        best, batch, places, ms = densest(found)
        whole = min((offer for offer in found if offer[0] != part and len(offer[2]) == len(sequences)),
                    key=lambda offer: offer[3], default=None)
        if whole is not None:
            left = sorted(set(everything).difference(places))
            while left and ms < whole[3]:
                _, _, after, more = densest(offers(left))
                left, ms = sorted(set(left).difference(after)), ms + more
            if ms >= whole[3]:
                best, batch, places, _ = whole
        for kind in (part, *self.recorded.get(part, ())):       # only a pass that runs is measured again: a slow moment must not rule it out for good
            if kind != best and (kind == part or len(sequences[0]) <= self.parts[kind].length):
                self.costs[kind].factor -= max(0.0, self.costs[kind].factor - 1.0) / 16
        return best, batch, places

    def run(self, op: int, part: int, handle: int, x: int = 0, ids=(), data=None):
        """One operation; every rank runs the same ones in the same order. ``ids`` of a BEGIN: an encoder input's shape
        and grid (``data``, rank 0's, is broadcast), else ``Packing.words``."""
        with torch.inference_mode():
            if op == RUN:
                return self.parts[part].run(self.states[handle], x)
            if op == FINISH:
                out = self.parts[part].finish(self.states.pop(handle))
                if part not in (IMAGE, AUDIO):
                    return out
                self.features[handle] = out
                return None
            if op != BEGIN or handle in self.states or handle in self.features:
                raise RuntimeError(f"invalid companion operation {op} on {handle}")
            model = self.parts[part]
            if part in (IMAGE, AUDIO):
                rows, width, *grid = ids
                if self.rank == 0:
                    value = data.to(self.device, non_blocking=True)
                else:
                    value = torch.empty((rows, width), dtype=torch.float32, device=self.device)
                if self.world > 1:
                    self.broadcast(value)
                self.states[handle] = model.begin(value, *grid) if part == IMAGE else model.begin(value)
                return None
            batch = Batch.of(ids, causal=(model.model if part >= RECORDED else model).causal)
            if part == EMBED:
                places = [(row, first, self.features.pop(piece)) for row, first, piece in batch.media]
                self.states[handle] = model.begin(batch, places)
            else:
                self.states[handle] = model.begin(batch)
            return None

    def summary(self, peak: int) -> str:
        names = " and ".join(n for n in (self.config.embedding_name, self.config.rerank_name) if n)
        recorded = ", ".join(f"{self.parts[kind].rows} {NAMES[part]} tokens {self.costs[kind].layer(1) * self.parts[kind].layers:.1f} ms"
                             for part, kinds in self.recorded.items() for kind in kinds)
        return (f"{names} beside it, {self.bytes / 2**20:.0f} MiB of FP16 weights per GPU, passes recorded in "
                f"{self.recorded_bytes / 2**20:.0f} MiB ({recorded}), "
                f"working memory up to {peak >> 20} MiB")

    # ---- startup, every rank at once
    def _sample(self, part: int, rows: int, length: int = 0):
        """A full-size BEGIN of about ``rows`` rows, a text's in bins of ``length``: (ids, rank 0's data, rows)."""
        if part == IMAGE:
            side = max(1, int(rows ** 0.5) // 3) * 3
            width = rows // side // 3 * 3
            shape = (width * side, self.parts[IMAGE].pixels)
            return (*shape, width, side), torch.zeros(shape), shape[0]
        if part == AUDIO:
            return (rows, 128), torch.zeros((rows, 128)), rows
        packing = Packing(self.parts[part].length, self.parts[part].bins) if part >= RECORDED else Packing(length, rows // length)
        while packing.rows < rows:
            packing.add(np.full(packing.length, 5, np.int32))
        return packing.words(), None, rows

    def _build(self) -> None:
        """The softmax kernel depends on an input's length: build all of it now, not while replies wait. A run of each part
        builds the other kernels."""
        with torch.inference_mode():
            fused.build_softmax(self.device, OPERANDS, table=torch.zeros((5, 1, 1), dtype=torch.int32, device=self.device))
            if IMAGE in self.parts:
                fused.build_softmax(self.device, OPERANDS)

    def warm(self) -> int:
        """Run every part at a small and at its largest size: its layers' GPU time (rank 0 plans slices by it) and the largest
        transient memory of any input, returned. After ``record``."""
        if self.device.type != "cuda":
            self.costs = {part: Cost([(1, 1.0)]) for part in self.parts}
            return 0
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        longest = self.parts[RERANK].context if RERANK in self.parts else 0            # a pair that runs alone
        recorded = [(kind, [(self.parts[kind].rows, 0)]) for kinds in self.recorded.values() for kind in kinds]
        texts = [(32, 32), (1024, BINS[0]), (4096, BINS[0]), *((BINS[-1], length) for length in BINS)]
        for part, sizes in ((EMBED, [*texts, *((BATCH_TOKENS[EMBED], length) for length in (BINS[0], BINS[-1]))]),
                            (RERANK, [*texts, (longest, longest)]),
                            (IMAGE, [(1260, 0), (9 * self.config.encoder_rows, 0)]), (AUDIO, [(100, 0), (2999, 0)]), *recorded):
            if part not in self.parts:
                continue
            anchors, wide = [], []
            for size, length in sizes:
                ids, data, rows = self._sample(part, size, length)
                # The first run also loads code and grows the pool, which the longest pair's seconds hide.
                for _ in range(1 if size == longest else 2):
                    self.run(BEGIN, part, 0, 0, ids, data if self.rank == 0 else None)
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    self.run(RUN, part, 0, self.parts[part].layers)
                    end.record()
                    out = self.run(FINISH, part, 0)
                    out = self.features.pop(0) if out is None else out
                    finite = torch.isfinite(out).all()
                    end.synchronize()
                    if not bool(finite):
                        raise RuntimeError(f"the {NAMES.get(part, 'recorded pass')} produced values that are not finite at startup")
                (wide if length > BINS[0] else anchors).append((rows, length, start.elapsed_time(end) / self.parts[part].layers))
            self.costs[part] = Cost([(rows, ms) for rows, _, ms in anchors], wide)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - before


def over_pipes(companions: Companions, pipes, head, code: int):
    """Rank 0's ``Companions.run`` on every rank: the other ranks get each operation as frame ``code`` of the main engine's
    control pipes (``head``: five integers), then its ids. After a failure some ranks may have run it and others not, so
    the group cannot go on."""

    def run(op, part, handle, x=0, ids=(), data=None):
        try:
            pipes.send(head.pack(code, op, part, handle, x) + array.array("i", ids).tobytes())
            return companions.run(op, part, handle, x, ids, data)
        except BaseException as primary:
            from tensorfold.cleanup import raise_failures
            from tensorfold.cuda.cohort import notify_failure

            pipes.broken = True
            try:
                notify_failure()
            except BaseException as cleanup:
                raise_failures(primary, [cleanup])
            raise

    return run


class Cost:
    """GPU time (ms) of one layer by its rows: measured sizes, linear between them, in proportion beyond the largest, and
    a factor that follows what live slices took. ``wide``: measured (rows, tokens of a bin, ms) with larger bins than the
    others': what they take longer is in proportion to the rows and linear between the bins' sizes."""

    def __init__(self, anchors, wide=()):
        self.anchors, self.factor, more = sorted(anchors), 1.0, {BINS[0]: 0.0}
        for rows, length, ms in wide:                   # a size measured at two numbers of rows counts as the slower
            more[length] = max(more.get(length, 0.0), (ms - self.layer(rows)) / rows)
        self.more = sorted(more.items())

    def layer(self, rows: int, length: int = 0) -> float:
        first, last = self.anchors[0], self.anchors[-1]
        if rows <= first[0]:
            ms = first[1]
        elif rows >= last[0]:
            ms = last[1] * rows / last[0]
        else:
            ms = next(a[1] + (b[1] - a[1]) * (rows - a[0]) / (b[0] - a[0])
                      for a, b in zip(self.anchors, self.anchors[1:]) if rows <= b[0])
        if length > BINS[0]:
            ms += rows * float(np.interp(length, *zip(*self.more)))
        return max(ms * self.factor, 1e-3)

    def measured(self, predicted: float, took: float) -> None:
        if predicted > 0 and took > 0:
            self.factor = min(4.0, max(0.25, self.factor * (0.8 + 0.2 * took / predicted)))


class Request:
    """A caller's inputs of one kind, answered together."""

    def __init__(self, part: int, sequences):
        self.part, self.sequences = part, sequences
        self.small = sum(len(s) - s.shared for s in sequences) + sequences[0].shared <= SMALL_ROWS and not any(s.media for s in sequences)
        self.results: list = [None] * len(sequences)
        self.left, self.error, self.cancelled = len(sequences), None, False
        self.done = threading.Event()

    def fail(self, error: BaseException) -> None:
        self.error = error
        self.done.set()


@dataclass
class _Item:
    request: Request
    index: int

    @property
    def sequence(self):
        return self.request.sequences[self.index]


class Work:
    """Rank 0's queue. ``submit`` on any thread; ``step`` and ``close`` on the thread that runs the main model."""

    def __init__(self, companions: Companions, announce=None, *, share: float = SHARE, wake=None):
        self.companions, self.announce = companions, announce or companions.run
        self.share, self.wake = share, wake
        self.queues = {part: deque() for part in (EMBED, RERANK) if part in companions.parts}
        self.lock = threading.Lock()
        self.waiting_tokens = 0
        self.closed: BaseException | None = None
        self.current, self.last = None, None            # the running batch's generator, the kind that ran last
        self.batch: list[_Item] = []
        self.divisible = self.overtaken = False         # the running batch stops between any two layers; others ran in its last slice
        self.left = self.spent = 0.0                    # GPU ms still allowed in, and launched by, this slice
        self.resume = 0.0                               # when the main model's part of the time is made up
        self.landing: deque = deque()                   # (event, host rows, items) of finished batches
        self.timed: deque = deque()                     # (cost, predicted ms, start, end) of launched slices
        self.counts = {NAMES[part]: dict(requests=0, inputs=0, tokens=0, batches=0, replayed=0, gpu_ms=0.0) for part in self.queues}

    # ---- any thread
    def submit(self, part: int, sequences) -> Request:
        request = Request(part, sequences)
        tokens = sum(len(s) for s in sequences)
        with self.lock:
            if self.closed is not None:
                raise CapacityError(f"embedding and reranking have ended: {self.closed}") from self.closed
            if self.waiting_tokens and self.waiting_tokens + tokens > WAITING_TOKENS:
                raise CapacityError("too much embedding and reranking work is waiting; retry later")
            self.waiting_tokens += tokens
            self.queues[part].extend(_Item(request, i) for i in range(len(sequences)))
            count = self.counts[NAMES[part]]
            count["requests"] += 1
            count["inputs"] += len(sequences)
            count["tokens"] += tokens
        if self.wake is not None:
            self.wake()
        return request

    def snapshot(self) -> dict:
        with self.lock:
            waiting = {NAMES[part]: len(queue) for part, queue in self.queues.items()}
            return {"share": self.share, "waiting_inputs": waiting, "waiting_tokens": self.waiting_tokens,
                    **{name: dict(count, gpu_ms=round(count["gpu_ms"], 1)) for name, count in self.counts.items()}}

    # ---- the main model's thread
    def pending(self) -> bool:
        return self.current is not None or bool(self.landing) or any(self.queues.values())

    def slice_ms(self) -> float:
        """What the next slice adds to a reply's gap: the main model plans a filling prompt's groups shorter by it."""
        return SLICE_MS if self.pending() else 0.0

    def step(self, busy: bool) -> bool:
        """At most one slice, and the finished results. ``busy``: replies are being decoded. Whether work remains."""
        self._settle()
        if self.current is None:
            self._next()
        if self.current is not None and (not busy or time.perf_counter() >= self.resume):
            began = time.perf_counter()
            self.left, self.spent = SLICE_MS if busy else IDLE_SLICE_MS, 0.0
            self.overtaken = self.divisible and not self.overtaken and self._overtake()
            if next(self.current, self) is self:
                self.current, self.batch = None, []
            # From the slice's start, which the GPUs may still be working on; the launch counts where it takes longer.
            self.resume = began + max(self.spent / 1000, time.perf_counter() - began) / self.share
            if not busy and len(self.timed) > 2:
                self.timed[-3][3].synchronize()
        elif not busy and self.landing:
            self.landing[0][0].synchronize()
            self._settle()
        return self.pending()

    def close(self, error: BaseException | None = None) -> None:
        """No more work: every waiting caller gets ``error``."""
        error = error or RuntimeError("the server stopped before this request ran")
        with self.lock:
            self.closed = error
            items = [item for queue in self.queues.values() for item in queue]
            for queue in self.queues.values():
                queue.clear()
            self.waiting_tokens = 0
        items += self.batch + [item for _, _, batch in self.landing for item in batch]
        self.current, self.batch = None, []
        self.landing.clear()
        for request in {id(item.request): item.request for item in items}.values():
            if not request.done.is_set():
                request.fail(error)

    def _next(self) -> None:
        """The next batch: the kinds take turns, requests of a kind in order of arrival. The first one's inputs, which are answered
        together, go longest first: that leaves the fewest rows free. Beside them run others that are not much longer than its first,
        so that none waits for far longer work than its own, and what fits into a recorded pass's free rows. A lone input no longer than
        any of the first request's, a search behind a list of documents, has a place in the next pass."""
        with self.lock:
            parts = [part for part in self.queues if self.queues[part]]
            if not parts:
                return
            part = next((p for p in parts if p != self.last), parts[0])
            queue, self.last = self.queues[part], part
            seen = []
            while queue and len(seen) < QUEUE_SEEN:
                item = queue.popleft()
                if item.request.cancelled:
                    self.waiting_tokens -= len(item.sequence)
                else:
                    seen.append(item)
            if not seen:
                return
            first, size = seen[0], len(seen[0].sequence)
            if first.sequence.media:                        # alone: its placeholders' rows arrive one encoder pass at a time
                kind, packing, batch = part, Packing(size), [first]
                packing.add(first.sequence.ids)
            else:
                texts = [item for item in seen if not item.sequence.media]
                near = sorted((item for item in texts if item.request is first.request), key=lambda item: -len(item.sequence))
                least, searches, others = len(near[-1].sequence), [], []
                for item in texts:
                    if item.request is not first.request and len(item.sequence) <= size + max(16, size // 4):
                        (searches if len(item.request.sequences) == 1 and len(item.sequence) <= least else others).append(item)
                near[1:] = searches + near[1:] + others
                rows = BATCH_TOKENS[part] if len(parts) == 1 else min(BATCH_TOKENS[part], SHARED_TOKENS)
                kind, packing, places = self.companions.pack(part, [item.sequence for item in near], [item.request for item in near], rows)
                if kind == part and self.companions.recorded.get(part):         # a long pass: small requests overtake it instead
                    long = [item for item in near if item.request is first.request or not item.request.small]
                    if len(long) < len(near):
                        near = long
                        kind, packing, places = self.companions.pack(part, [item.sequence for item in near], [item.request for item in near], rows)
                batch = [near[place] for place in places]
                if kind != part:
                    taken = set(map(id, batch))
                    for item in texts:
                        if packing.inputs == self.companions.parts[kind].inputs:
                            break
                        if id(item) not in taken and packing.add(item.sequence.ids, item.sequence.shared, item.request):
                            batch.append(item)
            taken = set(map(id, batch))
            queue.extendleft(item for item in reversed(seen) if id(item) not in taken)
            self.waiting_tokens -= sum(len(item.sequence) for item in batch)
        self.batch, self.current, self.divisible = batch, self._run(part, kind, packing, batch), kind == part

    def _overtake(self) -> bool:
        """Small requests that wait behind the running batch, which stops between any two layers, run first in this slice: a search
        does not wait for a list of documents. Whether any did; the next slice is then the running batch's alone."""
        with self.lock:
            for part, queue in self.queues.items():
                small, rows, last = [], 0, None
                for item in islice(queue, QUEUE_SEEN):
                    if item.request.small and not item.request.cancelled:
                        rows += len(item.sequence) - (item.sequence.shared if item.request is last else 0)
                        if rows > SMALL_ROWS or len(small) == SMALL_ROWS // 8:      # no more than a recorded pass of as many rows takes
                            break
                        small.append(item)
                        last = item.request
                if not small:
                    continue
                kind, packing, places = self.companions.pack(part, [item.sequence for item in small], [item.request for item in small])
                if kind == part or self.companions.parts[kind].layers > 1:      # it must end in this slice
                    continue
                batch = [small[place] for place in places]
                taken = set(map(id, batch))
                seen = [queue.popleft() for _ in range(min(len(queue), QUEUE_SEEN))]
                queue.extendleft(item for item in reversed(seen) if id(item) not in taken)
                self.waiting_tokens -= sum(len(item.sequence) for item in batch)
                break
            else:
                return False
        running, self.batch = self.batch, self.batch + batch
        for _ in self._run(part, kind, packing, batch, AHEAD):
            pass
        self.batch = running
        return True

    def _run(self, part: int, kind: int, packing: Packing, batch, own: int = 0):
        """One batch as a generator that yields where the slice is used up. ``own``: its handle."""
        media = []
        for piece in batch[0].sequence.media:
            encoder, handle = (IMAGE if piece.kind == "image" else AUDIO), 1 + len(media)
            data = piece.data.contiguous()
            if self.companions.device.type == "cuda":
                data = data.pin_memory()
            self.announce(BEGIN, encoder, handle, 0, (*data.shape, *(piece.grid if encoder == IMAGE else ())), data)
            yield from self._layers(part, encoder, handle, len(data), 0)
            self.announce(FINISH, encoder, handle)
            media.append((0, piece.first, handle))
        self.announce(BEGIN, kind, own, 0, packing.words(media))
        yield from self._layers(part, kind, own, packing.rows, packing.width)
        out = self.announce(FINISH, kind, own)
        event = None
        if out.device.type == "cuda":
            host = torch.empty(out.shape, dtype=out.dtype, pin_memory=True)
            host.copy_(out, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            out = host
        with self.lock:
            self.counts[NAMES[part]]["batches"] += 1
            self.counts[NAMES[part]]["replayed"] += kind != part
        self.landing.append((event or _Landed(), out, batch))

    def _layers(self, part: int, kind: int, handle: int, rows: int, length: int):
        cost, layers = self.companions.costs[kind], self.companions.parts[kind].layers
        done, timed = 0, self.companions.device.type == "cuda"
        while done < layers:
            each = cost.layer(rows, length)
            while self.spent and self.left < each:          # no layer fits any more; a slice's first runs whatever it takes
                yield
                each = cost.layer(rows, length)
            stop = min(layers, done + max(1, int(self.left / each)))
            predicted = each * (stop - done)
            if timed:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
            self.announce(RUN, kind, handle, stop)
            if timed:
                end.record()
                self.timed.append((cost, predicted, start, end))
            self.left -= predicted
            self.spent += predicted
            with self.lock:
                self.counts[NAMES[part]]["gpu_ms"] += predicted
            done = stop

    def _settle(self) -> None:
        while self.timed and self.timed[0][3].query():
            cost, predicted, start, end = self.timed.popleft()
            cost.measured(predicted, start.elapsed_time(end))
        while self.landing and self.landing[0][0].query():
            _, rows, batch = self.landing.popleft()
            values = rows.numpy()
            for value, item in zip(values, batch):
                request = item.request
                if not np.isfinite(value).all():
                    request.fail(RuntimeError(f"the {NAMES[request.part]} model produced a value that is not finite"))
                    continue
                request.results[item.index] = value.copy()
                request.left -= 1
                if not request.left:
                    request.done.set()


class _Landed:
    """The completion event of a CPU result."""

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None
