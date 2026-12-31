"""Run a row-exact DeltaNet chain and retain normalized k, v, g and beta so replaying any accepted prefix reconstructs serial state with the same update routine."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import torch

NK, NV, DK, DV = 16, 48, 128, 128
CONV = 2 * NK * DK + NV * DV
PW = CONV + NV * DV + 2 * NV


def widths(nk: int, nv: int) -> tuple[int, int]:
    """(conv channels, projection row width) for nk key heads and nv value heads."""

    conv = 2 * nk * DK + nv * DV
    return conv, conv + nv * DV + 2 * nv


@lru_cache(maxsize=1)
def _ext():
    from providerone.cuda.build import load

    here = Path(__file__).parent
    sources = [here / "gdn.cpp", here / "gdn.cu"]
    header = here.parents[2] / "cuda/kernels/gdn_recurrence.cuh"
    flags = ["-O3", "--fmad=false"]
    identity = hashlib.sha256(repr(flags).encode())
    for source in [*sources, header]:
        identity.update(source.name.encode() + b"\0" + source.read_bytes())
    return load(name="providerone_qwen4_exp_gdn_" + identity.hexdigest()[:20], sources=list(map(str, sources)),
                extra_cuda_cflags=flags, verbose=False)


class GDNScratch:
    """A sequence's replay inputs for its last window of up to ``rows`` rows."""

    def __init__(self, rows: int, device, nk: int = NK, nv: int = NV, *, dtype=torch.bfloat16) -> None:
        self.k = torch.empty((rows, nk, DK), dtype=torch.float32, device=device)
        self.v = torch.empty((rows, nv, DV), dtype=dtype, device=device)
        self.g = torch.empty((rows, nv), dtype=torch.float32, device=device)
        self.b = torch.empty((rows, nv), dtype=torch.float32, device=device)


def chain(p: torch.Tensor, conv_state: torch.Tensor, conv_w: torch.Tensor, state_in: torch.Tensor,
          a_log: torch.Tensor | None, dt_bias: torch.Tensor, norm_w: torch.Tensor, eps: float, rows: int,
          scratch: GDNScratch, state_out: torch.Tensor, out: torch.Tensor, xs: torch.Tensor,
          *, a_neg: torch.Tensor | None = None) -> None:
    """``out`` [rows, NV*DV] bf16 and ``xs`` (its 32-group sums) may be row views of a larger buffer."""

    if (a_log is None) == (a_neg is None):
        raise ValueError("GDN requires exactly one declared decay representation")
    if a_neg is not None and p.dtype != torch.float16:
        raise ValueError("stored negative GDN decay requires the FP16 provider")
    if p.dtype == torch.float16:
        if p.is_cuda:
            from providerone.cuda.sm70.gdn_native import chain as gdn_chain
        else:
            from providerone.cuda.sm70.family_ops import gdn_chain

        return gdn_chain(p, conv_state, conv_w, state_in, a_log if a_neg is None else a_neg,
                         dt_bias, norm_w, eps, rows, scratch, state_out, out, xs,
                         negative_decay=a_neg is not None)

    _ext().chain(p, conv_state, conv_w, state_in, a_log, dt_bias, norm_w, float(eps), int(rows), out, xs,
                 state_out, scratch.k, scratch.v, scratch.g, scratch.b)


def replay(state_in: torch.Tensor, scratch: GDNScratch, rows: int, state_out: torch.Tensor) -> None:
    if scratch.v.dtype == torch.float16:
        if state_in.is_cuda:
            from providerone.cuda.sm70.gdn_native import replay as gdn_replay
        else:
            from providerone.cuda.sm70.family_ops import gdn_replay

        return gdn_replay(state_in, scratch, rows, state_out)
    _ext().replay(state_in, scratch.k, scratch.v, scratch.g, scratch.b, int(rows), state_out)
