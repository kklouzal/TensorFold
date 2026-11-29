"""Rank-zero text D0 decoder for the shared CUDA FIFO scheduler."""

from dataclasses import dataclass, replace
from time import perf_counter

from tensorfold.cuda.memory_gate import NoRoom
from tensorfold.cuda.sampling import validate_policy
from tensorfold.cuda.streams import Stream
from tensorfold.engine.exact_sampling import Sampling

from .pipeline_dispatch import PipelineDispatch, PipelineDraftRequest, PipelineInput, PipelineSlot
from .target import BLOCK


@dataclass(slots=True)
class _Lane:
    pages: int
    handle: PipelineSlot | None = None
    prompt_rows: int = 0


class PipelineD0Decoder:
    """A FIFO scheduler worker's exclusive rank-zero dispatch and page claims.

    The launcher keeps the dispatcher and both communicators alive through
    Scheduler.close(). On a poisoned operation it aborts and fences the worlds
    before retiring the dispatcher, target and retained decoder. Healthy STOP
    is issued by the worker only at the drained FIFO shutdown boundary.
    """

    def __init__(self, dispatch: PipelineDispatch, *, eos: tuple[int, ...] = (), chunk_tokens: int | None = None,
                 request_context: int | None = None):
        capacity = dispatch.capacity
        chunk_tokens = capacity.max_tokens if chunk_tokens is None else chunk_tokens
        request_context = capacity.context if request_context is None else request_context
        if (type(chunk_tokens) is not int or not 0 < chunk_tokens <= capacity.max_tokens
                or type(request_context) is not int or not 2 <= request_context <= capacity.context
                or type(eos) is not tuple
                or any(type(token) is not int or not 0 <= token < capacity.vocabulary for token in eos)):
            raise ValueError("invalid DeepSeek PP2 FIFO prompt chunk, request context or end tokens")
        self.dispatch, self.capacity = dispatch, capacity
        self.eos, self.chunk_tokens, self.request_context = eos, chunk_tokens, request_context
        self._active: dict[int, Stream] = {}
        self._pages = self._next_fill = 0
        self._failure: BaseException | None = None
        self.stopped = False

    def validate_request(self, stream: Stream) -> None:
        """Only immutable request and model bounds are observed on the caller thread."""
        if (stream.draft or stream.vision is not None or stream.constraint is not None or stream.background
                or stream.probabilities is not None or stream.penalties is not None or stream.session is not None
                or stream.token_limit is not None):
            raise ValueError("the DeepSeek PP2 FIFO decoder accepts plain text target-only requests")
        if (not stream.prompt or type(stream.count) is not int or stream.count < 1
                or len(stream.prompt) + stream.count > self.request_context
                or any(type(token) is not int or not 0 <= token < self.capacity.vocabulary for token in stream.prompt)):
            raise ValueError("invalid DeepSeek PP2 prompt or reply context")
        if -(-(len(stream.prompt) + stream.count) // BLOCK) > self.capacity.pages:
            raise ValueError("the DeepSeek PP2 request exceeds the entire shared KV page pool")
        if stream.sampling is not None and type(stream.sampling) is not Sampling:
            raise ValueError("invalid DeepSeek PP2 sampling policy")
        validate_policy((len(stream.prompt),), stream.sampling)

    def _check(self):
        if self._failure is not None:
            raise RuntimeError("DeepSeek PP2 FIFO is poisoned and requires cohort retirement") from self._failure
        if self.stopped:
            raise RuntimeError("DeepSeek PP2 FIFO is stopped")

    def _command(self, run, *args):
        try:
            return run(*args)
        except BaseException as error:
            self._failure = error
            raise

    def live(self) -> int:
        return len(self._active)

    @property
    def streams(self):
        """Decode lanes, disjoint from prefill on the scheduler worker."""
        return {slot: stream for slot, stream in self._active.copy().items() if stream.out}

    @property
    def filling(self):
        return tuple(stream for stream in self._active.copy().values() if not stream.out)

    def kv_usage(self):
        pool = self.capacity.pages * BLOCK
        reserved = self._pages * BLOCK
        free = pool - reserved
        available = free if self.live() < self.capacity.slots else 0
        return {"pool_tokens": pool, "reserved_tokens": reserved, "free_tokens": free,
                "available_tokens": available, "max_request_tokens": min(self.request_context, available)}

    def usage(self):
        return {"kv": self.kv_usage()}

    def admit(self, stream: Stream) -> None:
        self._check()
        capacity = len(stream.prompt) + stream.count
        pages = -(-capacity // BLOCK)
        if self.live() >= self.capacity.slots or self._pages + pages > self.capacity.pages:
            raise NoRoom("DeepSeek PP2 is waiting for a slot or its full KV page grant")
        slot = next(i for i in range(self.capacity.slots) if i not in self._active)
        lane = _Lane(pages)
        # Keep the claim before ATTACH: an exception may leave rank-local
        # pages or a reset in progress even if rank zero got no handle.
        stream.sid, stream.st = slot, lane
        self._active[slot] = stream
        self._pages += pages
        lane.handle = self._command(self.dispatch.attach, slot, capacity)

    def _emit(self, stream, choice):
        stream.take([choice.token], self.eos if stream.stop_eos else ())

    def _prefill(self, stream):
        lane = stream.st
        end = min(len(stream.prompt), lane.prompt_rows + self.chunk_tokens)
        ids = tuple(stream.prompt[lane.prompt_rows:end])
        final = end == len(stream.prompt)
        start = perf_counter()
        if final:
            choice, = self._command(self.dispatch.step, (PipelineInput(lane.handle, ids, stream.sampling),))
        else:
            self._command(self.dispatch.append_prompt, lane.handle, ids)
        stream.prefill_s += perf_counter() - start
        lane.prompt_rows = end
        if stream.on_fill is not None:
            stream.on_fill(end)
        if final:
            stream.context = list(stream.prompt)
            stream.started = perf_counter()
            self._emit(stream, choice)

    def round(self):
        self._check()
        generating, filling = [], []
        for stream in self._active.values():
            # FIFO owns one output window even for a round with an
            # intermediate chunk. This decoder spends it only if it emits.
            if not stream.done and stream.production_budget:
                (generating if stream.out else filling).append(stream)
        if generating:
            inputs = tuple(PipelineInput(s.st.handle, (s.out[-1],), s.sampling) for s in generating)
            choices = self._command(self.dispatch.step, inputs)
            for stream, choice in zip(generating, choices, strict=True):
                stream.counted(1)
                self._emit(stream, choice)
        if filling:
            stream = min(filling, key=lambda s: (s.sid - self._next_fill) % self.capacity.slots)
            self._prefill(stream)
            self._next_fill = (stream.sid + 1) % self.capacity.slots
        return [s for s in self._active.values() if s.done]

    def cancel(self, streams):
        self._check()
        now = perf_counter()
        for stream in streams:
            stream.done, stream.finished = True, now
        return streams

    def retire_request(self, _stream) -> bool:
        # Scheduler._admit_fifo normally turns admit exceptions into local
        # request failures. A partially applied native operation is global.
        self._check()
        return True

    def finish(self, streams) -> None:
        self._check()
        for stream in streams:
            lane = stream.st
            self._command(self.dispatch.detach, lane.handle)
            del self._active[stream.sid]
            self._pages -= lane.pages
            stream.st = None

    def drop(self):
        # A healthy model can retire all slots after a request/callback
        # failure. When poisoned, leave requests, grants and handles owned
        # so Scheduler.close cannot report successful backend retirement.
        self._check()
        streams = list(self._active.values())
        self.finish(streams)
        return streams

    def retention_boundary(self, *, idle, needs_slot, shutdown):
        if shutdown and not self.stopped:
            self._check()
            if self._active or self._pages:
                raise RuntimeError("DeepSeek PP2 STOP requires an empty live page ledger")
            self._command(self.dispatch.stop)
            self.stopped = True
        return {"drained": True, "changed": False}


class PipelineSpeculativeDecoder(PipelineD0Decoder):
    """Private C1 FIFO settlement with an explicitly bound stage producer.

    The launcher owns the producer, FT staging/reset, and poisoned target
    resources through communicator abort. This adapter has no native default.
    """

    def __init__(self, dispatch, *, depth, **options):
        if (type(depth) is not int or not 1 <= depth <= 5 or dispatch.capacity.slots != 1
                or not dispatch.draft_settlement_enabled):
            raise ValueError("DeepSeek PP2 speculative FIFO requires one slot, a bound producer and depth 1–5")
        super().__init__(dispatch, **options)
        if self.eos != dispatch.draft_eos:
            raise ValueError("DeepSeek PP2 speculative FIFO and stage producer require the same EOS table")
        self.depth = depth

    def validate_request(self, stream: Stream) -> None:
        if type(stream.draft) is not bool:
            raise ValueError("DeepSeek PP2 speculative admission requires an explicit boolean draft policy")
        super().validate_request(replace(stream, draft=False) if stream.draft else stream)

    def output_need(self, stream: Stream) -> int:
        if (not stream.draft or not stream.out
                or len(stream.prompt) + len(stream.out) - 1 + 4 >= self.capacity.context):
            return 1
        return min(self.depth + 1, stream.count - len(stream.out), self.capacity.max_tokens, stream.output_capacity)

    def round(self):
        self._check()
        stream = self._active.get(0)
        if stream is None or stream.done or not stream.out:
            return super().round()
        cancelled = stream.cancel.is_set
        if cancelled():
            return self.cancel([stream])
        room = min(self.output_need(stream), stream.production_budget)
        if room <= 1:
            return super().round()
        position = len(stream.prompt) + len(stream.out) - 1
        request = PipelineDraftRequest(stream.st.handle, position, stream.out[-1], room - 1, room,
                                       stream.stop_eos, stream.sampling)
        result = self._command(self.dispatch.speculate, request, cancelled)
        if cancelled():
            return self.cancel([stream])
        stream.counted(room)
        stream.take(list(result), self.eos if stream.stop_eos else ())
        return [stream] if stream.done else []
