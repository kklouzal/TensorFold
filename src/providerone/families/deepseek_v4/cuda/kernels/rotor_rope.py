# SPDX-License-Identifier: Apache-2.0
"""ProviderOne-owned fusions of the V4.1 RoPE / attention QDQ (``quant_rope``, ``rope_qdq``) with the SM70 H64
RotorQuant basis (``providerone.cuda.sm70.rotorquant_q4_native.rotate_h64``): one launch per chain of an attention
layer.

* ``rope_rotate``: ``rotate_h64(apply_rope(q))``, the query into the H64 basis.
* ``rotate_rope_qdq``: ``rope_qdq(rotate_h64(o, inverse=True), inverse=True, group=32)``, the attention output back
  to the physical basis with its FP8 QDQ.

Bitwise the compositions (tests/cuda/deepseek_v41/test_ds41_rotor_fusion.py checks them against the separate
kernels):

* RoPE and QDQ are the ``_rotate`` / ``_rope_qdq`` Triton expressions verbatim (same libdevice lowering), with the
  FP16 rounding of each former store kept as an explicit ``.to(tl.float16)``. A program holds one 128-value group
  of a (row, head). RoPE pairs (columns 448..511 of a head) and the 32-value QDQ groups never cross a 128-value
  group.
* The H64 basis (``p1_rq4::rotate_component<11>``, the Iso64 basis of codec 3: quaternion stages 1, 4, 16 per 128
  values; inverse 16, 4, 1) is the CUDA source's FP32 expressions in its order, as separate round-to-nearest
  operations (launched with ``enable_fp_fusion=False``, Triton's FP32 ``+ - *`` emit ``add/sub/mul.rn.f32`` without
  FTZ, as nvcc's ``__fadd_rn`` etc. under ``--ftz=false``). Negation multiplies by -1.0 (exact and keeps the sign of
  zero; Triton's unary minus is 0 - x).
* Holes (invalid rows) transform positive zero without reading the source, like ``rotate_h64``.
* Errors keep ``rotate_h64``'s contract: a nonfinite source value in a 128-value group or a result outside FP16
  latches ``status`` (bit 1, first layer) and traps before the store.

From PROMPT_ROWS rows, and the target gives them no fewer, both chains run natively
(``providerone.cuda.sm70.ds41_rotor_rope``: one thread per 64-value block, the chain in registers) after ``rope_cs``,
which evaluates ``_rope_pairs``'s cosine / sine expressions once per row and pair (Target.attention: once per forward
and table). The native chain restates these kernels' operations in order, except that the H64 basis applies its three
stage halvings as one exact * 0.125 up front, the FP8 QDQ divides by the power-of-two scale as a multiplication by its
exact inverse, and the E4M3 rounding needs no log2f; the equalities are proved in ``ds41_rotor_rope.cuh``, the QDQ ones
also checked exhaustively on the GPU (tests/cuda/deepseek_v41/test_ds41_rotor_rope_rows.py), and every chain is checked
against these kernels. That is what the Triton chains are still for: only GPU tests call them, also as the reference of
the decode rows' launches (``ds41_query``, ``ds41_sparse_attention``).
"""

import torch
import triton

from .fp8_software import fp8_e4m3fn_bits_to_fp32_bitcast, fp32_to_fp8_e4m3fn_bits
from .quant_rope import ATTENTION_FP8_GROUP, _ceil_power_two
from .shared_protocol import _fail_if
from .triton_utils import jit, on_triton_device, tl

if ATTENTION_FP8_GROUP != 32:
    raise ImportError("rotate_rope_qdq's QDQ groups are the 32-channel attention output groups")
# Warps per 128-value program by kernel and row count. No reduction depends on them (the QDQ maximum is exact in
# any order), so neither do the bits. Two CUDA-graph sweeps on one V100 (2026-12-05):
# one warp is best or within noise for the query at 1..2,048 rows and for the output from 16 rows; two warps are
# best for the output at 1..8 rows.
WARPS = {"query": (1, 1), "output": (2, 1)}      # (rows <= 8, rows > 8)
# Fewest rows of the native prompt chains (_prompt_chain). Up to 64 rows the target's query and attention launches turn
# their own rows (``ds41_query``, ``ds41_sparse_attention``). One V100, 200 W, 2026-12-31, us a query launch, Triton / native,
# with rope_cs (7 us) made once a forward: 65 rows 15.4 / 12.3, 80 17.4 / 11.8, 127 23.5 / 11.8, 200 32.3 / 12.8, 255 38.9 / 13.8.
# More rows, rotor-prompt call 2 (one V100, 185 W, 8 heads, CUDA graphs of 10 calls,
# us per call incl. rope_cs, the former grouped Triton kernels -> native): query 256 rows 28.2 -> 11.3, 1024 101.4
# -> 34.7, 2048 206.6 -> 56.3, 4096 425.6 -> 102.7, 8192 894.9 -> 191.1; output 256 38.5 -> 14.5, 1024 113.9 -> 42.5,
# 2048 229.4 -> 71.0, 4096 458.7 -> 127.7, 8192 984.9 -> 234.9 (the HBM floor at 8192 rows is ~170 us: 64 MiB in,
# 64 MiB out). Eager with one rope_cs per forward: 256 rows 39.4 -> 18.1 (query), 43.1 -> 17.3 (output).
PROMPT_ROWS = 65
CS_ROWS = 32                                     # rows per _rope_cs program


def _warps(kind, rows):
    return WARPS[kind][rows > 8]


@jit
def _finite(x):
    return (x.to(tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000


@jit
def _finite_half(x):
    return (x.to(tl.int16, bitcast=True).to(tl.int32) & 0x7C00) != 0x7C00


@jit
def _quaternion(x, G: tl.constexpr, LOW: tl.constexpr, INVERSE: tl.constexpr):
    """``p1_rq4::quaternion<LOW, INVERSE>`` on FP32 [G, 128]: within each 4*LOW block, component k of offset l is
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
    """``p1_rq4::rotate_component<11, INVERSE>`` (the Iso64 basis of codec 3) on FP32 [G, 128]."""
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


@jit(do_not_specialize=["ROWS"])        # one kernel for every row count, loaded at startup
def _rope_cs(positions, table, cs, LENGTH, ROWS, BLOCK: tl.constexpr):
    """``_rope_pairs``'s cosines and sines of each row's 32 RoPE pairs, the same expressions element for element:
    cs[r, 0:32] = c, cs[r, 32:64] = s (before the inverse's negation) for BLOCK rows per program."""
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    pair = tl.arange(0, 32)[None, :]
    inside = row < ROWS
    position = tl.load(positions + row, inside, 0).to(tl.int64)
    stored = position < LENGTH
    c = tl.load(table + position * 64 + pair, inside & stored, 0.0)
    s = tl.load(table + position * 64 + 32 + pair, inside & stored, 0.0)
    angle = position.to(tl.float32) * tl.load(table + LENGTH * 64 + pair)
    c = tl.where(stored, c, tl.cos(angle))
    s = tl.where(stored, s, tl.sin(angle))
    tl.store(cs + row * 64 + pair, c, inside)
    tl.store(cs + row * 64 + 32 + pair, s, inside)


def rope_cs(positions, table):
    """The RoPE operand of the native prompt launches and of the split attention's ``turn`` for these rows: FP32 [T, 64]
    cosines and sines of ``_rope_pairs`` (``_rope_cs``). One result serves every chain of the same positions and table (a
    forward's layers of one table)."""
    rows = positions.shape[0]
    cs = torch.empty((rows, 64), dtype=torch.float32, device=positions.device)
    _rope_cs[(triton.cdiv(rows, CS_ROWS),)](positions, table, cs, table.shape[0] - 1, rows, BLOCK=CS_ROWS,
                                            num_warps=4, enable_fp_fusion=False)
    return cs


def _prompt_chain(x, positions, table, valid, status, layer, output, cs):
    """From PROMPT_ROWS: the native chain (providerone.cuda.sm70.ds41_rotor_rope), the Triton kernels' bits."""
    from providerone.cuda.sm70 import ds41_rotor_rope as native

    if cs is None:
        cs = rope_cs(positions, table)
    elif cs.shape != (x.shape[0], 64) or cs.dtype != torch.float32 or cs.device != x.device:
        raise ValueError("V4.1 prompt H64 chains require rope_cs(positions, table) of these rows")
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    return native.rows(x, cs, valid, out, status, output=output, layer=layer)


def _check_rows(x, positions, table, valid, heads):
    if (x.ndim != 3 or x.shape[1] != heads or x.shape[2] != 512 or x.dtype != torch.float16
            or not on_triton_device(x) or positions.shape != (x.shape[0],)
            or positions.dtype not in (torch.int32, torch.int64) or valid.ndim != 1 or valid.dtype != torch.bool
            or valid.shape[0] < x.shape[0] or table.ndim != 2 or table.shape[1] != 64 or table.dtype != torch.float32
            or any(t.device != x.device for t in (positions, table, valid)) or not table.is_contiguous()):
        raise ValueError("V4.1 H64 RoPE fusion requires FP16 [T, H, 512] rows, positions, bool rows and the table")


def rope_rotate(x, positions, table, valid, *, status, layer, cs=None):
    """``rotate_h64(apply_rope(x, positions, table), valid)`` for contiguous FP16 [T, H, 512] queries in one launch.
    Positions are nonnegative (as ``apply_rope`` requires); holes rotate positive zero. From PROMPT_ROWS ``cs`` may
    carry ``rope_cs(positions, table)`` of the same positions and table (computed here when None)."""
    _check_rows(x, positions, table, valid, x.shape[1] if x.ndim == 3 else 0)
    if not x.is_contiguous():
        raise ValueError("V4.1 H64 query RoPE requires contiguous rows")
    if x.shape[0] >= PROMPT_ROWS:
        return _prompt_chain(x, positions, table, valid, status, layer, False, cs)
    out = torch.empty_like(x)
    if x.shape[0]:
        _rope_rotate[(x.shape[0], x.shape[1] * 4)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, valid.stride(0), HEADS=x.shape[1],
            num_warps=_warps("query", x.shape[0]), enable_fp_fusion=False)
    return out


def rotate_rope_qdq(x, positions, table, valid, *, status, layer, cs=None):
    """``rope_qdq(rotate_h64(x, valid, inverse=True), positions, table, inverse=True, group=32)`` for FP16
    [T, H, 512] attention outputs (any strides) in one launch; a contiguous result. ``cs``: as ``rope_rotate``."""
    _check_rows(x, positions, table, valid, x.shape[1] if x.ndim == 3 else 0)
    if x.shape[0] >= PROMPT_ROWS:
        return _prompt_chain(x, positions, table, valid, status, layer, True, cs)
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    if x.shape[0]:
        _rotate_rope_qdq[(x.shape[0], x.shape[1] * 4)](
            x, positions, table, valid, out, status, table.shape[0] - 1, layer, x.stride(0), x.stride(1),
            x.stride(2), valid.stride(0), HEADS=x.shape[1], num_warps=_warps("output", x.shape[0]),
            enable_fp_fusion=False)
    return out


__all__ = ["rope_cs", "rope_rotate", "rotate_rope_qdq"]
