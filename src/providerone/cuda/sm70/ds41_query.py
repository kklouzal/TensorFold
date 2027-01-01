"""DeepSeek-V4.1 decode rows from the attention's inputs to the scores' operands in one launch on SM70
(``ds41_query.cu``): the projections ``wq_a`` and ``wkv``, the query's RMS norm, ``wq_b``, RoPE and H64 basis, the
window row's RMS norm, RoPE and RotorQuant packing (8-bit codes) and an indexer layer's index query (projection of the
normalized low-rank query, RoPE, FP4) and head weights, for 1 to 64 rows. ``pack_window`` packs a prompt's window rows.

``QueryRows`` is one layer's: it keeps the layer's projections and RMS weights and uses ``wq_b``'s Scratch (workspace
and meeting counter), so its calls share the Scratch's stream order and no other launch whose blocks meet
(``ds41_meeting.cuh``) may run beside them. A call enqueues one kernel and allocates only its outputs from the current
stream's caching allocator; graph-capturable. The caller retains operands until current-stream completion.

``Shares`` says who computes ``wq_a`` and ``wkv``, and the compressor's projections (``ds41_compress``): the four fully linked
GPUs of a half a quarter each, which they store into each other's memory inside the launch, or a GPU by itself all of it. The
bits are the same.
"""

import math
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

CUDA_FLAGS = ("-O3",)
MAX_ROWS = 64
MAILBOX_LINES = MAX_ROWS * (32 + 36)        # a parity's, this launch's and the compressor's (ds41_shares.h); before the build
SHAPES = (1280, 5120), (512, 5120), (4096, 1280)


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 query rows require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    sources = [here / "ds41_query.cpp", here / "ds41_query.cu"]
    headers = [here / "ds41_query_launch.h", here / "ds41_shares.h", here / "ds41_dense_launch.h", here / "ds41_dense_planes.cuh",
               here / "ds41_row_ops.cuh", here / "onecat_dmv13_core.cuh", here / "rotorquant_q4.cuh", here / "rotorquant_q4_tables.cuh",
               here / "ds41_meeting.cuh", here / "ds41_meeting.h",
               *(here.parent / name for name in ("small_gather_launch.h", "small_gather_lines.cuh", "small_gather_lines128.cuh"))]
    module = load_extension("p1_ds41_query_", sources, headers, seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)
    if module.MAILBOX_LINES != MAILBOX_LINES:
        raise RuntimeError("the query launch's mailbox differs from its Python contract")
    return module


def prepare():
    """Build/load the extension before serving and graph capture (otherwise the first call does)."""
    return extension()


def rope_rows(positions, tables):
    """FP32 [2, T, 64]: the cosines and sines by which every layer of a frame turns its rows at ``positions`` INT64 [T <= 64],
    for each of two RoPE ``tables`` (``quant_rope.rope_table``). One launch; graph-capturable."""
    out = torch.empty((2, positions.shape[0], 64), dtype=torch.float32, device=positions.device)
    extension().rope_rows(positions, *tables, out)
    return out


def pack_window(values, valid, *, status, layer, out=None):
    """UINT8 [R, 528], in ``out`` when given: the window rows of ``values`` FP16 or FP32 [R, 512], normalized and turned by
    RoPE, with the bytes ``QueryRows`` writes for equal values: 512 evenly spaced 8-bit codes in the H64 basis, then eight
    FP16 scales, one per 64 values. ``valid`` BOOL [R]: other rows are those of zeros and are not read. ``status``,
    ``layer``: as ``QueryRows``. One launch; graph-capturable."""
    if out is None:
        out = torch.empty((values.shape[0], extension().ROW_BYTES), dtype=torch.uint8, device=values.device)
    extension().pack_window(values, valid, out, status, layer)
    return out


class Shares:
    """The mailbox of the launches of one stream order. With ``comm`` (``providerone.cuda.comm.NCCL``) that was opened with
    ``half128=MAILBOX_LINES`` on a cohort whose halves are fully linked, the ranks of a half share the projections: all of them
    make the same calls in the same order with the same rows, and a launch holds its GPU until every rank of the half has
    started the same one. Otherwise this GPU's own, 1.1 MB. ``member`` of ``members``: whose quarters this GPU computes."""

    def __init__(self, device, comm=None):
        small = getattr(comm, "small_gather", None)
        self.comm, self.own = comm if small is not None and small.half128_slot() else None, None
        self.members = 1 if self.comm is None else comm.world // 2
        self.member = 0 if self.comm is None else comm.rank % self.members
        if self.comm is None:
            self.box = torch.zeros(extension().OWN_MAILBOX // 8, dtype=torch.int64, device=device)
            self.own = extension().own_call(self.box)

    def call(self):
        """Context manager: the launch's mailbox parameters, for exactly one launch on the current stream."""
        return nullcontext(self.own) if self.comm is None else self.comm.half128_call()


class QueryRows:
    """``qa_kv`` and ``wq_b``: ``ds41_dense.Group``s of a [1280, 5120] and a [512, 5120] projection and of one [4096, 1280],
    each Q5_K or Q8_0; ``q_norm`` FP32 [1280], ``kv_norm`` FP32 [512]: the RMS weights; ``index``: an indexer layer's
    projections of this rank's 4 heads, (index query [512, 1280], head weights [4, 5120]) FP16. ``shares``: the lane's
    ``Shares``; None, one of its own for this GPU by itself. Built before graph capture (it reads ``q_norm``'s largest
    magnitude)."""

    def __init__(self, qa_kv, wq_b, q_norm, kv_norm, eps, index=None, shares=None):
        members = *qa_kv.members, *wq_b.members
        if tuple((m.n, m.k) for m in members) != SHAPES:
            raise ValueError(f"query rows need projections {SHAPES}, got {[(m.n, m.k) for m in members]}")
        largest = float(q_norm.abs().max())
        # The power of two at or above the weight's largest magnitude: FP16(low * weight / 2^k) cannot overflow.
        self.low_scale = 2.0 ** math.ceil(math.log2(largest)) if largest > 0 else 1.0
        self.low_weight, self.kv_weight, self.eps = q_norm.float() / self.low_scale, kv_norm.float().contiguous(), eps
        self.planes, self.scratch, self.index = [(m.codes, m.high, m.scale, m.fmt) for m in members], wq_b.scratch, index
        self.shares = shares or Shares(q_norm.device)
        self.scratch.reserve(extension().work_floats(MAX_ROWS // 8), 0)

    def __call__(self, x, positions, rope, valid, *, status, layer, window=None, ring=None, index=None):
        """``x`` FP16 [T, 5120], ``positions`` INT64 [T], ``rope`` FP32 [T, 64] (the layer's table's ``rope_rows`` of the
        positions), ``valid`` BOOL [T] (other rows' outputs are those of zeros) ->
        (query FP16 [T, 8, 512], packed window rows UINT8 [T, 528], in ``window`` when given). ``status``, ``layer``: the
        codec's error latch (``RotorCache.status``). ``ring``: (rings UINT8 [slots + 1, 128, 528], INT32 slots [>= T]): the
        valid tokens' window rows are stored there too, by slot and position; the tokens' (slot, position mod 128) are
        distinct and the last slot is the scratch one, not written. ``index``: FP16 [T, 516] for the index queries
        [T, 4, 128] and head weights [T, 4] of a layer that has them."""
        native, tokens = extension(), x.shape[0]
        query = torch.empty((tokens, 8, 512), dtype=torch.float16, device=x.device)
        if window is None:
            window = torch.empty((tokens, native.ROW_BYTES), dtype=torch.uint8, device=x.device)
        with self.shares.call() as call:
            native.run(x, *self.planes, self.low_weight, self.low_scale, self.kv_weight, self.eps, positions, valid,
                       rope, query, window, *(ring or (None, None)), self.scratch.ws, self.scratch.meeting, status, layer,
                       None if index is None else (*self.index, index), call)
        return query, window
