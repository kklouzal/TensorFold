"""Private untimed Gemma Q4 raw-key observation and fixed-QV replay."""

from math import isfinite

from gemma4_v_only_q4_diagnostic import (
    CODE_BYTES, CONTINUATION, PROMPT, ROW_BYTES, WIDTH, _fixed_operand_reference, _require_eager,
)


def _projection_rows(projection, eps):
    import torch

    if (not isinstance(projection, torch.Tensor) or projection.ndim != 2 or projection.dtype != torch.float32
            or not 0 < projection.shape[0] <= 1024 or projection.shape[1] < 3 * WIDTH
            or projection.stride(1) != 1 or projection.stride(0) < projection.shape[1] or projection.is_neg()
            or not isfinite(eps) or eps <= 0):
        raise ValueError("expected the owned FP32 QKV projection and positive RMS epsilon")
    _require_eager(projection)
    return projection.shape[0]


def _matches(tensor, device, dtype, shape):
    import torch

    return (isinstance(tensor, torch.Tensor) and tensor.device == device and tensor.dtype == dtype
            and tensor.shape == shape and tensor.is_contiguous() and not tensor.is_neg())


def recover_raw_k(ext, projection, key_norm, inverse, positions, stock_k, eps):
    """Recover the writer's real post-RoPE, pre-RotorQuant K on private scratch.

    The original FP32 projection is still live. The existing format-0 writer
    uses the same native learned RMS and RoPE for Q and K. Feeding the live
    K projection and KW through its FP32 Q output retains that value before
    the separate format-0 cache write rounds to half. An independent
    format-11 encode must reproduce the real K bytes before this is exposed.
    """
    import torch
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq

    rows = _projection_rows(projection, eps)
    device = projection.device
    if (not _matches(positions, device, torch.int32, (rows,))
            or not _matches(key_norm, device, torch.bfloat16, (WIDTH,))
            or not _matches(inverse, device, torch.float32, (WIDTH // 2,))
            or not _matches(stock_k, device, torch.uint8, (rows, ROW_BYTES))):
        raise ValueError("expected actual FP32 QKV writer inputs and matching packed K rows")

    first, *tail = positions.tolist()
    end = first + rows
    if not 0 <= first < end <= PROMPT + CONTINUATION or tail != list(range(first + 1, end)):
        raise ValueError("raw K recovery requires one in-bounds contiguous writer span")
    projected_k = projection[:, 2 * WIDTH:3 * WIDTH]
    private = torch.cat((projected_k, projected_k, projected_k), dim=1)
    q32 = torch.empty((rows, 2, WIDTH), dtype=torch.float32, device=projection.device)
    scratch_k = torch.empty((end, WIDTH), dtype=torch.float16, device=projection.device)
    scratch_v = torch.empty_like(scratch_k)
    kt = torch.tensor([scratch_k.data_ptr()], dtype=torch.int64, device=projection.device)
    vt = torch.tensor([scratch_v.data_ptr()], dtype=torch.int64, device=projection.device)
    ext.qkv_prep(private, rows, 2, WIDTH, 0, key_norm, key_norm, inverse, positions, torch.zeros_like(positions),
                 q32, kt, vt, None, 0, eps, 0)
    raw = q32[:, 0].contiguous()
    codes = torch.empty((rows, 1, CODE_BYTES), dtype=torch.uint8, device=projection.device)
    scales = torch.empty((rows, 1, WIDTH // 128), dtype=torch.float32, device=projection.device)
    status = torch.tensor([0, -2], dtype=torch.int32, device=projection.device)
    rq.encode(raw[:, None, :], codes, scales, codec=11, status=status)
    if (int(status[0]) or not torch.equal(codes[:, 0], stock_k[:, :CODE_BYTES])
            or not torch.equal(scales.view(torch.uint8).view(rows, ROW_BYTES - CODE_BYTES), stock_k[:, CODE_BYTES:])):
        raise ValueError("recovered native K does not reproduce the actual format-11 codes and scales")
    return raw


def capture_raw_k(frame, target, layout, tape_path, args):
    """Replace the private actor's writer call with the unchanged stock write plus K observation."""
    import torch

    (proj, rows, _heads, _width, _vmode, qw, kw, inv, positions, slots, qout,
     ktab, vtab, _ptab, _ring, eps, _fmt) = args
    if type(rows) is not int or rows != _projection_rows(proj, eps):
        raise ValueError("QKV writer row count differs from its projection")
    device = proj.device
    table_shape = (target.pool.slots,)
    if (not _matches(qw, device, torch.bfloat16, (WIDTH,)) or not _matches(kw, device, torch.bfloat16, (WIDTH,))
            or not _matches(inv, device, torch.float32, (WIDTH // 2,))
            or not _matches(positions, device, torch.int32, (rows,)) or not _matches(slots, device, torch.int32, (rows,))
            or not _matches(qout, device, torch.float16, (rows, 2, WIDTH))
            or not _matches(ktab, device, torch.int64, table_shape)
            or not _matches(vtab, device, torch.int64, table_shape)):
        raise ValueError("expected the owned linear format-11 QKV writer buffers")
    # Target._buf returns a view of the prefix of this distinct scratch
    # allocation. Shape and disjoint current-row writes alone would allow a
    # forged Q view into retained KV rows or a different slot's history.
    q_scratch = target._scratch.get(("q", torch.float16))
    if q_scratch is None or qout.data_ptr() != q_scratch.data_ptr() or qout.numel() > q_scratch.numel():
        raise ValueError("Q output does not belong to the target's Q scratch allocation")
    full = frame._validate_writer(target, layout, tape_path, args)
    first = frame.start
    if positions.tolist() != list(range(first, first + rows)) or slots.tolist() != [frame.slot] * rows:
        raise ValueError("actual writer positions and slot differ from the authorized frame")

    pool = target.pool
    backing = pool.full[frame.slot]
    if not _matches(backing, device, torch.uint8, (pool.full_layers, 2, pool.capacity[frame.slot], ROW_BYTES)):
        raise ValueError("expected the owned format-11 cache backing for the selected slot")
    k, v = backing[full]
    if int(ktab[frame.slot]) != k.data_ptr() or int(vtab[frame.slot]) != v.data_ptr():
        raise ValueError("format-11 tables do not address the selected slot's live cache")

    # The stock CUDA writer uses restrict pointers and mutates only Q and the
    # selected linear cache rows. Prove those writes do not alias its inputs.
    def span(tensor, count=None):
        start = tensor.data_ptr()
        return start, start + (tensor.numel() if count is None else count) * tensor.element_size()

    reads = [span(proj, (rows - 1) * proj.stride(0) + 3 * WIDTH)]
    reads += [span(tensor) for tensor in (qw, kw, inv, positions, slots, ktab, vtab)]
    packed = k[first:first + rows]
    writes = (span(qout), span(packed), span(v[first:first + rows]))
    for index, (start, end) in enumerate(writes):
        if any(start < right and left < end for left, right in (*reads, *writes[:index])):
            raise ValueError("format-11 QKV writer buffers overlap")
    target.ext.qkv_prep(*args)
    return recover_raw_k(target.ext, proj, kw, inv, positions, packed, target.c.eps)


def fixed_qv_raw_k_reference(ext, q, stock_k, v, raw_k, stock_pm, stock_pl, stock_live_po, stock_out, *,
                             seg, slot, slots, small, tiles, chunks, splits, valid_rows):
    """Replace only live K after bitwise format-11 calibration of the stock frame.

    Keep the genuine already-rotated Q and the decoded stock V, including its
    visited but masked rows. New K is the calibrated post-RoPE FP32 K rotated
    into the format-11 working basis and rounded once to the native WMMA FP16
    operand. Split normalizers may change with K.
    """
    return _fixed_operand_reference(ext, q, stock_k, v, raw_k, stock_pm, stock_pl, stock_live_po, stock_out,
                                    seg=seg, slot=slot, slots=slots, small=small, tiles=tiles, chunks=chunks,
                                    splits=splits, valid_rows=valid_rows, replace_key=True)
