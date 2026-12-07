"""DeepSeek-V4.1 DSpark routed experts on SM70: MXFP4 banks, exact weight decode (``mxfp4_ds41.cu``).

Banks are one rank's original checkpoint bytes: gate/up uint8 [E, N, K/2] (two E2M1 codes per byte, low nibble =
even input) with E8M0 scales uint8 [E, N, K/32]; down uint8 [E, H, Kd/2] with scales [E, H, Kd/32]. Route ids are
int32 local expert indices, -1 for a route another rank owns (exactly zero contribution, no reads).

Arithmetic: the reference contract of 1Cat-vLLM's TurboMind MXFP4 path (``mxfp4_sm70_moe.py`` @4d57473d):
FP16 activations x exact weights, FP32 accumulation. Expected to differ from TurboMind only by FP32 summation
order, with one unverified caveat: the release's expert scales span 2^[-16, 0] (``dspark_weights.Audit``) while
TurboMind decodes scales into an FP16 exponent field (2^[-14, 15] normal; ``e8m0_to_half2`` /
``AdjustUe8m0ScaleForHalf``); unless its global-factor rebasing covers them, its 91,072 blocks at 2^-15/2^-16
(of 467M) would differ there. Here every block is exact.
Rounding boundaries: FP16 gate/up; vLLM ``silu_and_mul_with_clamp`` SwiGLU (limit 10); FP16 per-route down; FP32
route-weighted sum in route order rounded once to FP16 -- the stages of upstream ``execute_fp4``.
Split ETP can defer the two routed casts with ``experts_partials`` and ``finish_partials``. The collective
sums unweighted FP32 down planes per route and the separate shared-down plane before either is finalized.

Schedule: expert-major (each active local expert's weights are read and decoded once per unit of up to four of
its routes); every output element is one fixed FP32 operation sequence of its own route, so results are
independent of the batch and of the other routes (the route-major kernels this replaced give identical bits).

All operands CUDA, contiguous, one device. Each call allocates its scratch (and returned output) from the
current-stream caching allocator and enqueues 3-4 kernels with grids fixed by the shapes (capturable, any
routing on replay); ``experts_partials`` fully writes the caller's ``out``. The caller retains operands until
current-stream completion.
"""

from functools import lru_cache
import hashlib
from pathlib import Path

import torch

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


@lru_cache(maxsize=1)
def extension():
    from tensorfold.cuda import build
    from .source_cache import stage_sources, update_source_digest

    if torch.cuda.get_device_capability() != (7, 0) or "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError("DeepSeek-V4.1 MXFP4 operators require a Volta-enabled PyTorch build and SM70 device")
    here = Path(__file__).parent
    sources = [here / "mxfp4_ds41.cpp", here / "mxfp4_ds41.cu"]
    headers = [here / "mxfp4_ds41_launch.h"]
    flags = ["-O3"]
    identity = hashlib.sha256(repr(flags).encode())
    update_source_digest(identity, [*sources, *headers])
    staged = stage_sources(sources, headers=headers)
    return build.load("tf_mxfp4_ds41_" + identity.hexdigest()[:20], staged, need=(7, 0),
                      extra_cflags=["-O3"], extra_cuda_cflags=flags)


def prepare():
    """Build/load the extension outside capture (otherwise the first call does)."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare the DeepSeek-V4.1 MXFP4 extension before graph capture")
    return extension()


def _gate_up(ext, x, ids, gate, gate_s, up, up_s):
    """The expert-major plan and the SwiGLU rows FP16 [routes, N] (rows of unowned routes are never written)."""
    if (x.dtype != torch.float16 or x.ndim != 2 or ids.dtype != torch.int32 or ids.ndim != 2
            or ids.shape[0] != x.shape[0] or any(t.device != x.device for t in (ids, gate, gate_s, up, up_s))):
        raise ValueError("MXFP4 experts take same-device FP16 [M, K] activations with int32 [M, top] ids")
    routes, top = ids.numel(), ids.shape[1]
    plan = torch.empty(ext.workspace_ints(routes), dtype=torch.int32, device=x.device)
    ext.plan(plan, ids.contiguous(), gate.shape[0])
    inter = torch.empty((routes, gate.shape[1]), dtype=torch.float16, device=x.device)
    ext.gate_up(inter, x.contiguous(), plan, top, gate, gate_s, up, up_s)
    return plan, inter


def experts(x, ids, probs, gate, gate_s, up, up_s, down, down_s):
    """Routed experts: FP16 x [M, K], int32 ids / FP32 probs [M, top] -> FP16 [M, H] (this rank's partial)."""
    if probs.dtype != torch.float32 or probs.shape != ids.shape:
        raise ValueError("MXFP4 experts take FP32 probabilities shaped like the ids")
    ext = extension()
    plan, inter = _gate_up(ext, x, ids, gate, gate_s, up, up_s)
    rows = torch.empty((ids.numel(), down.shape[1]), dtype=torch.float16, device=x.device)
    ext.down(rows, inter, plan, ids.shape[1], down, down_s, False)
    out = torch.empty((x.shape[0], down.shape[1]), dtype=torch.float16, device=x.device)
    ext.combine(out, rows, ids.contiguous(), probs.contiguous())
    return out


def experts_partials(x, ids, gate, gate_s, up, up_s, down, down_s, *, out):
    """Write one unweighted FP32 down plane per route, with +0 for unowned expert ids."""
    if out.device != x.device:
        raise ValueError("MXFP4 split experts require a same-device output")
    ext = extension()
    plan, inter = _gate_up(ext, x, ids, gate, gate_s, up, up_s)
    ext.down(out, inter, plan, ids.shape[1], down, down_s, True)


def finish_partials(planes, ids, probs, *, experts):
    """Complete the expert, routed and shared FP16 boundaries after the FP32 collective."""
    if planes.ndim != 3:
        raise ValueError("MXFP4 complete partials need [top+1,M,H] planes")
    out = torch.empty(planes.shape[1:], dtype=torch.float32, device=planes.device)
    extension().finish_partials(out, planes, ids, probs, experts)
    return out


# ------------------------------------------------------------------------------------- torch reference
def decode(codes, scales, dtype=torch.float32):
    """MXFP4 bytes [..., N, K/2] + E8M0 [..., N, K/32] -> exact values [..., N, K] (FP32 or FP64)."""
    table = torch.tensor(E2M1, dtype=dtype, device=codes.device)
    c = codes.long()
    values = torch.stack((table[c & 15], table[c >> 4]), dim=-1).flatten(-2)
    scale = torch.ldexp(torch.ones((), dtype=dtype, device=codes.device), scales.to(dtype) - 127)
    return values * scale.repeat_interleave(32, dim=-1)


def silu_and_mul_clamp(gate, up, limit=10.0):
    """vLLM silu_and_mul_with_clamp on FP16 operands (clamp, FP32 silu rounded to FP16, FP16 product)."""
    g = gate.float().clamp(max=limit).half().float()
    u = up.float().clamp(-limit, limit).half()
    return ((g / (1.0 + torch.exp(-g))).half().float() * u.float()).half()


def reference(x, ids, probs, gate, gate_s, up, up_s, down, down_s, *, dtype=torch.float32):
    """Torch model of the kernel contract with the same rounding boundaries; ``dtype`` FP64 gives the near-exact
    reference for error budgets (FP16 boundaries kept)."""
    m, top = ids.shape
    out = torch.zeros(m, down.shape[1], dtype=dtype, device=x.device)
    for t in range(m):
        xin = x[t:t + 1].float()
        for r in range(top):
            e = int(ids[t, r])
            if e < 0:
                continue
            g = (xin.to(dtype) @ decode(gate[e], gate_s[e], dtype).T).half()
            u = (xin.to(dtype) @ decode(up[e], up_s[e], dtype).T).half()
            h = silu_and_mul_clamp(g, u)
            hin = h.float()
            y = (hin.to(dtype) @ decode(down[e], down_s[e], dtype).T).half()
            out[t] += y[0].to(dtype) * probs[t, r].to(dtype)
    return out.half()
