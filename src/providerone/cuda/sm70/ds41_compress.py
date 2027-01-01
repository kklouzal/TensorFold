"""DeepSeek-V4.1 compressor of decode rows in one launch on SM70 (``ds41_compress.cu``): a KV-owning layer's projections,
at ratio 2 the pooling of two positions with the requests' open groups, the latent's RMS norm, and both rows of it in the
requests' pages: RoPE and RotorQuant packing (codec 11), and the index key's projection, RMS norm, RoPE and FP4. The linked
GPUs of a half compute a quarter of the projections each (``ds41_query.Shares``).

``CompressRows`` is one layer's: it uses a ``ds41_dense`` Scratch (workspace and meeting counter), so its calls share that
Scratch's stream order and no other launch whose blocks meet (``ds41_meeting.cuh``) may run beside them. A call enqueues one
kernel and allocates nothing; graph-capturable. The caller retains operands until current-stream completion.
"""

from functools import lru_cache
from pathlib import Path

import torch

from . import ds41_query

CUDA_FLAGS = ("-O3",)
MAX_ROWS = 64


@lru_cache(maxsize=1)
def extension():
    from .source_cache import load_extension

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("the DeepSeek-V4.1 compressor rows require a Volta-enabled PyTorch build and SM70")
    here = Path(__file__).parent
    headers = [here / name for name in (
        "ds41_compress_launch.h", "ds41_shares.h", "ds41_row_ops.cuh", "ds41_dense_launch.h", "ds41_dense_planes.cuh",
        "onecat_dmv13_core.cuh", "rotorquant_q4.cuh", "rotorquant_q4_tables.cuh", "ds41_meeting.cuh", "ds41_meeting.h")]
    headers += [here.parent / name for name in ("small_gather_launch.h", "small_gather_lines.cuh", "small_gather_lines128.cuh")]
    return load_extension("p1_ds41_compress_", [here / "ds41_compress.cpp", here / "ds41_compress.cu"], headers,
                          seed=repr(CUDA_FLAGS).encode(), cuda_flags=CUDA_FLAGS)


def admits(ratio, values, shifts):
    """Whether a layer's projections have an instance: FP16 at ratio 1, BF16 that a power of two makes FP16 at ratio 2."""
    return (ratio == 1 and values.dtype == torch.float16
            or ratio == 2 and values.dtype == torch.bfloat16 and len(shifts) == 2 and None not in shifts)


def share_of(weight, shift, member, members):
    """FP16 [4 / members, 4, 160, 4, 32, 8]: rank ``member``'s of ``members`` part of ``weight`` [512, 5120] times 2^``shift``
    (exact), its output tiles of 32 by quarters, in the order in which the launch's warps read them: 32 columns at a time, for
    each eight of them the row of each lane (``tile_output``, ds41_row_ops.cuh)."""
    lane = torch.arange(32, device=weight.device)
    output = (lane >> 2 & 3) * 8 + (lane & 3) + (lane >> 4) * 4
    tiles = weight.view(16, 32, 5120).chunk(members)[member][:, output]
    return (tiles.float() * 2.0 ** shift).half().view(-1, 32, 160, 4, 8).permute(0, 2, 3, 1, 4).reshape(-1, 4, 160, 4, 32, 8)


class CompressRows:
    """``values`` (and at ratio 2 ``scores``) [512, 5120]: FP16, or BF16 with their ``shifts`` (``ds41_gate.fp16_shift``), of
    which this keeps a copy of its GPU's share; ``norm`` FP32 [512], ``key`` FP16 [128, 512], ``key_norm`` FP32 [128];
    ``state``: ratio 2's ``MuC2State``; ``shares``: the lane's ``ds41_query.Shares``; None, one of its own for this GPU by
    itself. Built before graph capture."""

    def __init__(self, values, norm, key, key_norm, eps, scratch, *, scores=None, shifts=(0, 0), state=None, shares=None):
        self.shares = shares or ds41_query.Shares(norm.device)
        matrices = [(values, shifts[0])] + ([] if scores is None else [(scores, shifts[1])])
        mine = [share_of(*matrix, self.shares.member, self.shares.members) for matrix in matrices]
        self.projections, self.scratch, self.state = (torch.cat(mine, 1), *shifts), scratch, state
        self.norms = norm, eps if state is None else state.eps, key, key_norm, eps
        scratch.reserve(extension().work_floats(MAX_ROWS // 8), 0)

    def __call__(self, x, positions, table, valid, token_req, cache, block_table, *, layout, status, layer, requests=None,
                 commit=False, kept=None, projected=None):
        """Store the compressed latents and index keys of rows ``x`` FP16 [T, 5120] at the ``positions`` INT64 [T] that end a
        group, for tokens ``valid`` BOOL [T] of a request (``token_req`` INT32 [>= T], -1 none), into the pages ``cache`` of
        ``layout`` (``mu_packed.PackedLayout``) by ``block_table`` INT32 [requests, blocks]. ``status``, ``layer``: the codec's
        error latch. Ratio 2 pools with the request's position before: ``requests``: (first tokens INT32 [requests + 1], slots
        INT32); ``commit``: the frame has one token a request and the slots' state takes it; ``kept``: (partials FP32 [slots
        + 1, J, 2, 512], positions INT64 [slots + 1, J]) of ``mu_state.MuSpeculation``, that take the state after 0, 1, ..
        J - 2 tokens of each request; ``projected`` FP32 [2, T, 512]: gets the values and scores (``MuC2State.commit_all``)."""
        _ratio, _rows, latent, key = layout.regions[layer]
        state = None
        if self.state is not None:
            state = *requests, self.state.partial, self.state.committed, self.state.err, commit
        with self.shares.call() as call:
            extension().run(x, self.projections, self.norms, (positions, valid, token_req, table),
                            (cache, block_table, layout.block_size, latent, key), state, kept, projected, self.scratch.ws,
                            self.scratch.meeting, status, layer, call)
