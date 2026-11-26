"""Rank-ordered greedy decisions from the SM70 eight-shard score packet."""

import os

import triton
import triton.language as tl

from .triton_options import COMPILER_OPTIONS


# Triton 3.2's interpreter has no PTX option and uses the same kernel body.
_LAUNCH_OPTIONS = {} if os.environ.get("TRITON_INTERPRET") == "1" else COMPILER_OPTIONS


@triton.jit(do_not_specialize=["packet", "decisions", "rows"])
def _finish_tp8_packet(packet, decisions, rows):
    row = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    rank = tl.arange(0, 8)
    live = row < rows
    base = (rank[None, :].to(tl.int64) * rows + row[:, None]) * 3
    value = tl.load(packet + base, live[:, None], float("-inf"))
    flag = tl.load(packet + base + 2, live[:, None], 0.0)
    nan = value != value
    score = tl.where(nan, float("-inf"), value)
    best = tl.max(score, 1)
    owner = tl.min(tl.where(score == best[:, None], rank[None, :], 8), 1)
    bad = tl.sum((nan | (flag != 0.0)).to(tl.int32), 1) > 0
    valid = (bad == 0) & (best > float("-inf")) & (best < float("inf"))
    token = tl.load(packet + (owner.to(tl.int64) * rows + row) * 3 + 1, live & valid, 0.0)
    tl.store(decisions + row, tl.where(valid, token.to(tl.int32), -1), live)


def finish_tp8_packet(packet, decisions):
    """Finish a contiguous FP32 [8, rows, 3] packet into disjoint int32 [rows] on its current stream.

    The owned shapes provide positive rows and same-device storage. Packet columns are shard max,
    global token ID exactly representable as FP32, and the shard's nonfinite error flag.
    A decision of -1 retains the full request's invalid-score check.
    """
    rows = packet.shape[1]
    _finish_tp8_packet[(triton.cdiv(rows, 4),)](packet, decisions, rows, num_warps=1, **_LAUNCH_OPTIONS)
