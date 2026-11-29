"""One exact C1/136-page eager-equivalent decode shape per private PP2 stage."""

import torch

from .target import BLOCK, PIPELINE_OPERANDS, PipelineBoundary, Step

PAGES = 136
CONTEXT = 1_048_576
SHAPE = (1, PAGES, CONTEXT)


class PipelineStageGraph:
    """Own static metadata, a local graph and the stage's stable boundary tensors.

    The caller enters only after all eight agree on the ordinary continuation.
    It holds the stage and graph through the outer transport fence. No Store,
    global P2P, sampling, credit or status readback is captured here.
    """

    def __init__(self, target):
        stage = target.w.stage
        if (stage is None or target.context != CONTEXT or target.index_context != CONTEXT
                or target.rotor_cache is None or target.engram_trace is not None):
            raise ValueError("the private PP2 decode graph needs the fixed 1M RotorQuant stage without Engram tracing")
        self.target, self.input_stage = target, stage.owns_input
        self.graph = self.output = None
        self.failed = self.closed = self.pending = False
        self.replays = 0
        dev = target.device
        self.host = torch.zeros(3, dtype=torch.int64, pin_memory=True)
        self.host_pages = torch.full((1, PAGES), -1, dtype=torch.int32, pin_memory=True)
        self.staged = torch.zeros(3, dtype=torch.int64, device=dev)
        self.rows = torch.zeros(1, dtype=torch.long, device=dev)
        self.step = Step(ids=self.staged[:1], positions=self.staged[1:2],
                         valid=torch.zeros(1, dtype=torch.bool, device=dev),
                         token_req=torch.zeros(1, dtype=torch.int32, device=dev),
                         qsl=torch.arange(2, dtype=torch.int32, device=dev), qsl_cpu=[0, 1],
                         num_reqs=1, req_slot=torch.full((9,), target.slots - 1, dtype=torch.int32, device=dev),
                         block_table=torch.full((1, PAGES), -1, dtype=torch.int32, device=dev),
                         prefill=[], decode_index=None, single_token_slots=True)
        # Stay on the eager PP2 ring arithmetic. TP8 Shape opts into fused
        # ring packing, which would confound a graph-only comparison.
        self.inbound = None if self.input_stage else tuple(
            torch.zeros((1, *shape), dtype=dtype, device=dev) for _, shape, dtype in PIPELINE_OPERANDS)

    def _body(self):
        if self.input_stage:
            return self.target.forward_stage(self.step)
        local = PipelineBoundary(self.target.w.rank, 1, *self.inbound)
        return self.target.forward_stage(self.step, self.rows, boundary=local)

    @torch.inference_mode()
    def capture(self):
        if self.graph is not None or self.closed or self.failed:
            raise RuntimeError("the private PP2 graph shape is already owned or retired")
        try:
            current = torch.cuda.current_stream(self.target.device)
            side = torch.cuda.Stream(device=self.target.device)
            side.wait_stream(current)
            with torch.inference_mode(), torch.cuda.stream(side):
                self._body()  # Warm every native and Triton path before capture.
            side.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self.graph, stream=side):
                self.output = self._body()
            current.wait_stream(side)
            # Exercise the scratch-only capture before the launcher signs GO.
            self.graph.replay()
            current.synchronize()
            self.target.lattice.check()
            if (int(self.target.rotor_cache.status[0])
                    or self.target.hash_state is not None and int(self.target.hash_state.err)
                    or any(int(state.err) for state in self.target.c2.values())):
                raise RuntimeError("the private PP2 graph scratch capture changed sticky target status")
            self.step.valid.fill_(True)
            current.synchronize()
        except BaseException:
            self.failed = True
            raise

    def run(self, slot, position, token, incoming):
        if self.graph is None or self.closed or self.failed or self.pending:
            raise RuntimeError("the private PP2 graph is not ready to replay")
        pages = self.target.pool.owned[slot]
        if len(pages) != PAGES or not 0 <= position < PAGES * BLOCK:
            raise ValueError("the private PP2 graph needs the exact live 136-page grant")
        if (incoming is None) != self.input_stage:
            raise ValueError("the private PP2 graph received a boundary on the wrong stage")
        self.pending = True
        try:
            self.host[0], self.host[1], self.host[2] = token, position, slot
            self.host_pages[0].copy_(torch.tensor(pages, dtype=torch.int32))
            self.staged.copy_(self.host, non_blocking=True)
            self.step.req_slot[:1].copy_(self.staged[2:3])
            self.step.block_table.copy_(self.host_pages, non_blocking=True)
            if self.inbound is not None:
                values = incoming.take(self.target.w.rank, 1, 1, self.target.device)
                for dest, value in zip(self.inbound, values, strict=True):
                    dest.copy_(value)
            self.graph.replay()
            self.replays += 1
            if not self.input_stage:
                return self.output
            # _consumed is a Python lease. Every replay offers a new lease
            # over the same graph-owned tensors, only until transport fences.
            return PipelineBoundary(self.target.w.rank, 1, *(getattr(self.output, name)
                                                            for name, _, _ in PIPELINE_OPERANDS))
        except BaseException:
            self.failed = True
            raise

    def complete(self) -> None:
        """The admitted transport and its result owner have already fenced this replay."""
        if not self.pending or self.failed:
            raise RuntimeError("the private PP2 graph has no completable replay")
        self.pending = False

    def close(self) -> None:
        if self.closed:
            return
        if self.failed or self.pending:
            raise RuntimeError("a poisoned private PP2 graph requires cohort process containment")
        try:
            torch.cuda.current_stream(self.target.device).synchronize()
            if self.graph is not None:
                self.graph.reset()
        except BaseException:
            self.failed = True
            raise
        self.graph = self.output = self.inbound = None
        self.step = self.rows = self.host = self.host_pages = self.staged = None
        self.closed = True
