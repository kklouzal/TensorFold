# SPDX-License-Identifier: Apache-2.0
"""TensorFold-owned fusions of the V4.1 RoPE / attention QDQ (``quant_rope``, ``rope_qdq``) with the SM70 H64
RotorQuant basis (``tensorfold.cuda.sm70.rotorquant_q4_native.rotate_h64``): one launch per chain of an attention
layer.

* ``rope_rotate``: ``rotate_h64(apply_rope(q))``, the query into the H64 basis.
* ``rotate_rope_qdq``: ``rope_qdq(rotate_h64(o, inverse=True), inverse=True, group=32)``, the attention output back
  to the physical basis with its FP8 QDQ.

Bitwise the compositions (tests/cuda/deepseek_v41/test_ds41_rotor_fusion.py checks them against the separate
kernels):

* RoPE and QDQ are the ``_rotate`` / ``_rope_qdq`` Triton expressions verbatim (same libdevice lowering), with the
  FP16 rounding of each former store kept as an explicit ``.to(tl.float16)``. A decode program holds one 128-value
  group of a (row, head); a prompt program (``*_groups``, from GROUPED_ROWS rows) holds G consecutive (head,
  group) items of one row as [G, 128], every expression per group, so G changes no bit. RoPE pairs (columns
  448..511 of a head) and the 32-value QDQ groups never cross a 128-value group.
* The H64 basis (``tf_rq4::rotate_component<11>``, the Iso64 basis of codec 3: quaternion stages 1, 4, 16 per 128
  values; inverse 16, 4, 1) is the CUDA source's FP32 expressions in its order, as separate round-to-nearest
  operations (launched with ``enable_fp_fusion=False``, Triton's FP32 ``+ - *`` emit ``add/sub/mul.rn.f32`` without
  FTZ, as nvcc's ``__fadd_rn`` etc. under ``--ftz=false``). Negation multiplies by -1.0 (exact and keeps the sign of
  zero; Triton's unary minus is 0 - x).
* Holes (invalid rows) transform positive zero without reading the source, like ``rotate_h64``.
* Errors keep ``rotate_h64``'s contract: a nonfinite source value in a 128-value group or a result outside FP16
  latches ``status`` (bit 1, first layer) and traps before the store.
"""

import torch

from .fp8_software import fp8_e4m3fn_bits_to_fp32_bitcast, fp32_to_fp8_e4m3fn_bits
from .quant_rope import ATTENTION_FP8_GROUP, _ceil_power_two
from .shared_protocol import _fail_if
from .triton_utils import jit, on_triton_device, tl

if ATTENTION_FP8_GROUP != 32:
    raise ImportError("rotate_rope_qdq's QDQ groups are the 32-channel attention output groups")
# Warps per 128-value program by kernel and row count. No reduction depends on them (the QDQ maximum is exact in
# any order), so neither do the bits. Two CUDA-graph sweeps on one V100 (ds41_rotor_fusion_bench.py, 2026-12-05):
# one warp is best or within noise for the query at 1..2,048 rows and for the output from 16 rows; two warps are
# best for the output at 1..8 rows.
WARPS = {"query": (1, 1), "output": (2, 1)}      # (rows <= 8, rows > 8)
# Prompt rows (from GROUPED_ROWS): (groups per program, warps) of the [G, 128] kernels. prefill2 call 5 (one V100,
# 185 W, CUDA graphs of 10 launches, 8 heads, us per launch, one-group kernel -> selected): query G8 x 8 warps 256
# rows 33.6 -> 30.9, 1024 114.3 -> 101.1, 4096 417.6 -> 415.9, 8192 861.7 -> 832.2; output G16 x 8 warps 256 35.9 ->
# 33.8, 1024 127.7 -> 108.5, 4096 529.0 -> 442.9, 8192 1133.9 -> 926.0. At 64 rows both were slower (10.7 -> 11.1,
# 12.5 -> 13.0) and the [1, 128] form was 3-38% slower at every size, so up to 255 rows (decode, verify frames and
# short prompts; 65..255 unmeasured) keep the one-group kernels. Every shape bitwise equal (holes, positions past
# the table, strided outputs).
GROUPED_ROWS = 256
GROUPS = {"query": (8, 8), "output": (16, 8)}


def _warps(kind, rows):
    return WARPS[kind][rows > 8]


def _groups(kind, heads):
    groups, warps = GROUPS[kind]
    while (heads * 4) % groups:          # whole programs per row
        groups //= 2
    return groups, warps


@jit
def _finite(x):
    return (x.to(tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000


@jit
def _finite_half(x):
    return (x.to(tl.int16, bitcast=True).to(tl.int32) & 0x7C00) != 0x7C00


@jit
def _quaternion(x, G: tl.constexpr, LOW: tl.constexpr, INVERSE: tl.constexpr):
    """``tf_rq4::quaternion<LOW, INVERSE>`` on FP32 [G, 128]: within each 4*LOW block, component k of offset l is
    value k*LOW + l; every result is ``op(op(op(a, b), c), d) * 0.5`` in the CUDA order."""
    ordered = tl.trans(tl.reshape(x, (G, 32 // LOW, 4, LOW)), 0, 1, 3, 2)
    ac, bd = tl.split(tl.reshape(ordered, (G * 32, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    if INVERSE:
        na = a * -1.0
        first = ((a + b) + c) + d
        second = ((na + b) + c) - d
        third = ((na - b) + c) + d
        fourth = ((na + b) - c) + d
    else:
        first = ((a - b) - c) - d
        second = ((a + b) - c) + d
        third = ((a + b) + c) - d
        fourth = ((a - b) + c) + d
    # Joining (0, 2) with (1, 3) restores the component order 0, 1, 2, 3.
    out = tl.join(tl.join(first, third), tl.join(second, fourth)) * 0.5
    return tl.reshape(tl.trans(tl.reshape(out, (G, 32 // LOW, LOW, 4)), 0, 1, 3, 2), (G, 128))


@jit
def _h64_basis(x, G: tl.constexpr, INVERSE: tl.constexpr):
    """``tf_rq4::rotate_component<11, INVERSE>`` (the Iso64 basis of codec 3) on FP32 [G, 128]."""
    if INVERSE:
        x = _quaternion(x, G, 16, True)
        x = _quaternion(x, G, 4, True)
        x = _quaternion(x, G, 1, True)
    else:
        x = _quaternion(x, G, 1, False)
        x = _quaternion(x, G, 4, False)
        x = _quaternion(x, G, 16, False)
    return x


@jit
def _report(status, errors, LAYER):
    """``report_error<true>``: latch the error bits and the first layer, then trap (before any store)."""
    if errors != 0:
        tl.atomic_or(status, errors)
        tl.atomic_cas(status + 1, -2, LAYER)
        _fail_if(errors)


@jit
def _rope_pairs(value, position, table, LENGTH, ROTARY_FIRST: tl.constexpr, N: tl.constexpr,
                INVERSE: tl.constexpr, ROTARY_ON):
    """``_rope_qdq``'s RoPE on FP16 ``value`` [N]: columns >= ROTARY_FIRST (and ``ROTARY_ON``) rotated, rounded."""
    col = tl.arange(0, N)
    rotary = (col >= ROTARY_FIRST) & ROTARY_ON
    pair = tl.where(rotary, (col - ROTARY_FIRST) // 2, 0)
    if position < LENGTH:
        c = tl.load(table + position * 64 + pair)
        s = tl.load(table + position * 64 + 32 + pair)
    else:
        angle = position.to(tl.float32) * tl.load(table + LENGTH * 64 + pair)
        c, s = tl.cos(angle), tl.sin(angle)
    if INVERSE:
        s = -s
    odd = (col % 2) == 1
    even_value, odd_value = tl.split(tl.reshape(value, (N // 2, 2)))
    partner = tl.reshape(tl.join(odd_value, even_value), (N,)).to(tl.float32)
    own = value.to(tl.float32)
    a = tl.where(odd, partner, own)
    b = tl.where(odd, own, partner)
    turned = tl.where(odd, a * s + b * c, a * c - b * s)
    return tl.where(rotary, turned.to(tl.float16), value)


@jit
def _rope_rotate(x, positions, table, valid, out, status, LENGTH, LAYER, VALID_STRIDE, HEADS: tl.constexpr):
    """One program per (row, head, 128-value group) of FP16 [T, HEADS, 512]."""
    token, program = tl.program_id(0), tl.program_id(1)
    head, group = program // 4, program % 4
    col = tl.arange(0, 128)
    at = (token * HEADS + head) * 512 + group * 128 + col
    value = tl.load(x + at)
    position = tl.load(positions + token).to(tl.int64)
    roped = _rope_pairs(value, position, table, LENGTH, 64, 128, False, group == 3)
    live = tl.load(valid + token * VALID_STRIDE) != 0
    source = tl.where(live, roped.to(tl.float32), 0.0)
    bad_source = tl.max((~_finite(source)).to(tl.int32), 0)
    source = tl.where(bad_source != 0, 0.0, source)
    turned = tl.reshape(_h64_basis(tl.reshape(source, (1, 128)), 1, False), (128,))
    result = turned.to(tl.float16)
    bad_output = tl.max((~(_finite(turned) & _finite_half(result))).to(tl.int32), 0)
    _report(status, tl.where((bad_source | bad_output) != 0, 1, 0), LAYER)
    tl.store(out + at, result)


@jit
def _rotate_rope_qdq(x, positions, table, valid, out, status, LENGTH, LAYER, X_ROW, X_HEAD, X_COL, VALID_STRIDE,
                     HEADS: tl.constexpr):
    """One program per (row, head, 128-value group); FP8 QDQ groups of 32 never cross a program."""
    token, program = tl.program_id(0), tl.program_id(1)
    head, group = program // 4, program % 4
    col = tl.arange(0, 128)
    live = tl.load(valid + token * VALID_STRIDE) != 0
    source = tl.load(x + token.to(tl.int64) * X_ROW + head * X_HEAD + (group * 128 + col) * X_COL, live, 0.0)
    source = source.to(tl.float32)
    bad_source = tl.max((~_finite(source)).to(tl.int32), 0)
    source = tl.where(bad_source != 0, 0.0, source)
    turned = tl.reshape(_h64_basis(tl.reshape(source, (1, 128)), 1, True), (128,))
    value = turned.to(tl.float16)
    bad_output = tl.max((~(_finite(turned) & _finite_half(value))).to(tl.int32), 0)
    _report(status, tl.where((bad_source | bad_output) != 0, 1, 0), LAYER)
    position = tl.load(positions + token).to(tl.int64)
    result = _rope_pairs(value, position, table, LENGTH, 64, 128, True, group == 3)
    # _rope_qdq's FP8 QDQ (FP4 False), verbatim.
    groups = tl.reshape(result.to(tl.float32), (128 // 32, 32))
    amax = tl.max(tl.abs(groups), 1)
    amax = tl.maximum(amax, 1e-4)
    scale = _ceil_power_two(amax * (1.0 / 448.0))
    quant = fp8_e4m3fn_bits_to_fp32_bitcast(fp32_to_fp8_e4m3fn_bits(tl.div_rn(groups, scale[:, None])))
    result = tl.reshape(quant * scale[:, None], (128,)).to(tl.float16)
    tl.store(out + (token * HEADS + head) * 512 + group * 128 + col, result)


@jit
def _rope_pairs_groups(value, position, table, LENGTH, ROTARY_FIRST: tl.constexpr, G: tl.constexpr, N: tl.constexpr,
                INVERSE: tl.constexpr, ROTARY_ON):
    """``_rope_qdq``'s RoPE on FP16 ``value`` [G, N]: columns >= ROTARY_FIRST of the groups with ``ROTARY_ON`` [G]
    rotated, rounded."""
    col = tl.arange(0, N)[None, :]
    rotary = (col >= ROTARY_FIRST) & ROTARY_ON[:, None]
    pair = tl.where(rotary, (col - ROTARY_FIRST) // 2, 0)
    if position < LENGTH:
        c = tl.load(table + position * 64 + pair)
        s = tl.load(table + position * 64 + 32 + pair)
    else:
        angle = position.to(tl.float32) * tl.load(table + LENGTH * 64 + pair)
        c, s = tl.cos(angle), tl.sin(angle)
    if INVERSE:
        s = -s
    odd = (col % 2) == 1
    even_value, odd_value = tl.split(tl.reshape(value, (G, N // 2, 2)))
    partner = tl.reshape(tl.join(odd_value, even_value), (G, N)).to(tl.float32)
    own = value.to(tl.float32)
    a = tl.where(odd, partner, own)
    b = tl.where(odd, own, partner)
    turned = tl.where(odd, a * s + b * c, a * c - b * s)
    return tl.where(rotary, turned.to(tl.float16), value)


@jit
def _rope_rotate_groups(x, positions, table, valid, out, status, LENGTH, LAYER, VALID_STRIDE, HEADS: tl.constexpr,
                 G: tl.constexpr):
    """One program per (row, G consecutive (head, 128-value group) items) of FP16 [T, HEADS, 512]."""
    token, program = tl.program_id(0), tl.program_id(1)
    item = program * G + tl.arange(0, G)
    head, group = item // 4, item % 4
    col = tl.arange(0, 128)[None, :]
    at = (token * HEADS + head[:, None]) * 512 + group[:, None] * 128 + col
    value = tl.load(x + at)
    position = tl.load(positions + token).to(tl.int64)
    roped = _rope_pairs_groups(value, position, table, LENGTH, 64, G, 128, False, group == 3)
    live = tl.load(valid + token * VALID_STRIDE) != 0
    source = tl.where(live, roped.to(tl.float32), 0.0)
    bad_source = tl.max((~_finite(source)).to(tl.int32), 1)
    source = tl.where(bad_source[:, None] != 0, 0.0, source)
    turned = _h64_basis(source, G, False)
    result = turned.to(tl.float16)
    bad_output = tl.max((~(_finite(turned) & _finite_half(result))).to(tl.int32), 1)
    _report(status, tl.max(tl.where((bad_source | bad_output) != 0, 1, 0), 0), LAYER)
    tl.store(out + at, result)


@jit
def _rotate_rope_qdq_groups(x, positions, table, valid, out, status, LENGTH, LAYER, X_ROW, X_HEAD, X_COL, VALID_STRIDE,
                     HEADS: tl.constexpr, G: tl.constexpr):
    """One program per (row, G consecutive (head, 128-value group) items); FP8 QDQ groups of 32 never cross a
    128-value group."""
    token, program = tl.program_id(0), tl.program_id(1)
    item = program * G + tl.arange(0, G)
    head, group = item // 4, item % 4
    col = tl.arange(0, 128)[None, :]
    live = tl.load(valid + token * VALID_STRIDE) != 0
    source = tl.load(x + token.to(tl.int64) * X_ROW + head[:, None] * X_HEAD + (group[:, None] * 128 + col) * X_COL,
                     live, 0.0)
    source = source.to(tl.float32)
    bad_source = tl.max((~_finite(source)).to(tl.int32), 1)
    source = tl.where(bad_source[:, None] != 0, 0.0, source)
    turned = _h64_basis(source, G, True)
    value = turned.to(tl.float16)
    bad_output = tl.max((~(_finite(turned) & _finite_half(value))).to(tl.int32), 1)
    _report(status, tl.max(tl.where((bad_source | bad_output) != 0, 1, 0), 0), LAYER)
    position = tl.load(positions + token).to(tl.int64)
    result = _rope_pairs_groups(value, position, table, LENGTH, 64, G, 128, True, group == 3)
    # _rope_qdq's FP8 QDQ (FP4 False), verbatim.
    groups = tl.reshape(result.to(tl.float32), (G * 128 // 32, 32))
    amax = tl.max(tl.abs(groups), 1)
    amax = tl.maximum(amax, 1e-4)
    scale = _ceil_power_two(amax * (1.0 / 448.0))
    quant = fp8_e4m3fn_bits_to_fp32_bitcast(fp32_to_fp8_e4m3fn_bits(tl.div_rn(groups, scale[:, None])))
    result = tl.reshape(quant * scale[:, None], (G, 128)).to(tl.float16)
    tl.store(out + (token * HEADS + head[:, None]) * 512 + group[:, None] * 128 + col, result)


def _check_rows(x, positions, table, valid, heads):
    if (x.ndim != 3 or x.shape[1] != heads or x.shape[2] != 512 or x.dtype != torch.float16
            or not on_triton_device(x) or positions.shape != (x.shape[0],)
            or positions.dtype not in (torch.int32, torch.int64) or valid.ndim != 1 or valid.dtype != torch.bool
            or valid.shape[0] < x.shape[0] or table.ndim != 2 or table.shape[1] != 64 or table.dtype != torch.float32
            or any(t.device != x.device for t in (positions, table, valid)) or not table.is_contiguous()):
        raise ValueError("V4.1 H64 RoPE fusion requires FP16 [T, H, 512] rows, positions, bool rows and the table")


def rope_rotate(x, positions, table, valid, *, status, layer):
    """``rotate_h64(apply_rope(x, positions, table), valid)`` for contiguous FP16 [T, H, 512] queries in one launch.
    Positions are nonnegative (as ``apply_rope`` requires); holes rotate positive zero."""
    _check_rows(x, positions, table, valid, x.shape[1] if x.ndim == 3 else 0)
    if not x.is_contiguous():
        raise ValueError("V4.1 H64 query RoPE requires contiguous rows")
    out = torch.empty_like(x)
    if x.shape[0] >= GROUPED_ROWS:
        groups, warps = _groups("query", x.shape[1])
        _rope_rotate_groups[(x.shape[0], x.shape[1] * 4 // groups)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, valid.stride(0), HEADS=x.shape[1],
            G=groups, num_warps=warps, enable_fp_fusion=False)
    elif x.shape[0]:
        _rope_rotate[(x.shape[0], x.shape[1] * 4)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, valid.stride(0), HEADS=x.shape[1],
            num_warps=_warps("query", x.shape[0]), enable_fp_fusion=False)
    return out


def rotate_rope_qdq(x, positions, table, valid, *, status, layer):
    """``rope_qdq(rotate_h64(x, valid, inverse=True), positions, table, inverse=True, group=32)`` for FP16
    [T, H, 512] attention outputs (any strides) in one launch; a contiguous result."""
    _check_rows(x, positions, table, valid, x.shape[1] if x.ndim == 3 else 0)
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    if x.shape[0] >= GROUPED_ROWS:
        groups, warps = _groups("output", x.shape[1])
        _rotate_rope_qdq_groups[(x.shape[0], x.shape[1] * 4 // groups)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, x.stride(0), x.stride(1),
            x.stride(2), valid.stride(0), HEADS=x.shape[1], G=groups, num_warps=warps, enable_fp_fusion=False)
    elif x.shape[0]:
        _rotate_rope_qdq[(x.shape[0], x.shape[1] * 4)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, x.stride(0), x.stride(1),
            x.stride(2), valid.stride(0), HEADS=x.shape[1], num_warps=_warps("output", x.shape[0]),
            enable_fp_fusion=False)
    return out


__all__ = ["rope_rotate", "rotate_rope_qdq"]
