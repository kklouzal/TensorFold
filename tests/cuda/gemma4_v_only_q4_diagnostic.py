"""Private source for untimed c56 Gemma V capture and fixed-QK replay."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


TAPE_SHA256 = "a38dc6074d77120ac48d6c7214eccc086b27a4b7e412127a84310afcaf77e822"
PROMPT = 7505
CONTINUATION = 32
WIDTH, CODE_BYTES, ROW_BYTES = 512, 256, 272


def crl07_tokens(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(64 * 1024 + 1)
    if len(raw) > 64 * 1024 or hashlib.sha256(raw).hexdigest() != TAPE_SHA256:
        raise ValueError("expected the exact frozen crl-07 tape")
    (doc,) = json.loads(raw)["documents"]
    if doc["id"] != "crl-07" or len(doc["prompt"]) != PROMPT or len(doc["continuation"]) != CONTINUATION:
        raise ValueError("unexpected crl-07 coordinates")
    return tuple(doc["prompt"] + doc["continuation"])


@dataclass(frozen=True)
class CaptureFrame:
    layer: int
    slot: int
    start: int
    tokens: tuple[int, ...]

    def capture(self, target, layout, tape_path, args):
        """Called only by the private rank-zero actor on its live Target.layers path.

        args are the actual stock qkv_prep inputs. The actor owns the cache,
        keeps the returned observation alive and reads it on the same stream
        before reusing the borrowed projection, Q and cache history.
        """
        self._validate_writer(target, layout, tape_path, args)
        (proj, rows, _heads, _width, _vmode, qw, kw, inv, pos, slots, qout,
         ktab, vtab, _ptab, _ring, eps, _fmt) = args
        return target.ext._qkv_prep_observe_q4_v(proj, qw, kw, inv, pos, slots, qout, ktab, vtab, eps,
                                                  0, rows, self.start, self.slot)

    def _validate_writer(self, target, layout, tape_path, args):
        from tensorfold.families.gemma4.sm70.target import KV_FORMATS, PROMPT_ROWS

        expected_fmt = KV_FORMATS["rotorquant-iso64-norm4-h64"]
        if (target.rank != 0 or target.world != 8 or target.pool.fmt != expected_fmt
                or target.w.expert_width != target.c.moe_width // 4 or target.prompt_rows != PROMPT_ROWS):
            raise ValueError("wrong target for crl-07 capture")
        full_layers = [index for index, layer in enumerate(target.w.layers) if not layer.sliding]
        if not full_layers or self.layer not in (full_layers[0], full_layers[-1]):
            raise ValueError("capture is limited to the first and final full-attention layers")
        layer = target.w.layers[self.layer]
        if not 0 <= self.slot < target.pool.slots:
            raise ValueError("capture requires a linear full-attention slot")
        (proj, rows, heads, width, vmode, qw, kw, inv, pos, slots, qout,
         ktab, vtab, ptab, ring, eps, fmt) = args
        tape = crl07_tokens(tape_path)
        end = self.start + rows
        if (rows != len(self.tokens) or rows > PROMPT_ROWS or not 0 <= self.start < end < len(tape)
                or self.tokens != tape[self.start:end]
                or layout.count != 1 or layout.rows != rows or layout.slots != [self.slot]
                or layout.positions != [self.start] or pos is not layout.row_pos or slots is not layout.row_slot
                or tuple(layout.ids32.tolist()) != self.tokens):
            raise ValueError("capture must belong to the frozen crl-07 score inputs")
        full = target._layer_index[self.layer]
        if ((heads, width, vmode, ring, fmt) != (2, WIDTH, 0, 0, expected_fmt) or ptab is not None
                or qw is not layer.norms["q"] or kw is not layer.norms["k"] or inv is not target.inverse["full"]
                or ktab.data_ptr() != target.pool.fk_tab[full].data_ptr()
                or vtab.data_ptr() != target.pool.fv_tab[full].data_ptr()
                or proj.shape[0] != rows or eps != target.c.eps or end > target.pool.capacity[self.slot]):
            raise ValueError("capture must use the actual full-attention writer operands")
        return full

    def verify_coordinates(self, coordinates):
        expected = [[p, self.slot] for p in range(self.start, self.start + len(self.tokens))]
        if coordinates.tolist() != expected:
            raise ValueError("actual writer positions and slot differ from the authorized frame")


def _tree64(a):
    for width in (32, 16, 8, 4, 2, 1):
        a = a[..., :width] + a[..., width:2 * width]
    return a


def recode_v(raw, stock):
    """Produce diagnostic format-11 rows from real pre-encoder V and native stock bytes.

    The caller has verified the observation coordinates and owns all history
    in one contiguous same-rank, same-layer capture. Invalid input aborts the
    comparison before any replay and has no effect on the stock writer.
    """
    import torch
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    from tensorfold.families.qwen4_exp.cuda.rotorquant_ref import CENTROIDS_4, THRESHOLDS_4

    if (raw.ndim != 2 or raw.size(1) != WIDTH or raw.dtype != torch.float32 or not raw.is_cuda
            or not raw.is_contiguous() or not 0 < raw.size(0) < PROMPT + CONTINUATION
            or stock.shape != (raw.size(0), ROW_BYTES)
            or stock.device != raw.device or stock.dtype != torch.uint8 or not stock.is_contiguous()):
        raise ValueError("expected the bounded native V capture and matching format-11 rows")
    rows = raw.size(0)
    codes = stock[:, :CODE_BYTES]
    scales = stock[:, CODE_BYTES:].contiguous().view(torch.float16).view(rows, 8, 1)
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("a nonfinite source row cannot be used for the V diagnostic")
    expected_codes = torch.empty((rows, 1, CODE_BYTES), dtype=torch.uint8, device=raw.device)
    expected_scales = torch.empty((rows, 1, 4), dtype=torch.float32, device=raw.device)
    status = torch.tensor([0, -2], dtype=torch.int32, device=raw.device)
    rq.encode(raw[:, None, :], expected_codes, expected_scales, codec=11, status=status)
    if (int(status[0]) or not torch.equal(expected_codes[:, 0], codes)
            or not torch.equal(expected_scales.view(torch.uint8).view(rows, 16), stock[:, CODE_BYTES:])):
        raise ValueError("actual format-11 writer bytes differ from the independent stock codec")

    group = raw.view(rows, 8, 64)
    peak = group.abs().amax(-1, keepdim=True)
    live = peak > 0
    scaled = group / torch.where(live, peak, 1)
    rms = (_tree64(scaled * scaled) * (1 / 64)).sqrt()
    unit = (scaled / torch.where(live, rms, 1)).view(rows, 1, WIDTH)
    rotated = rq.rotate(unit, torch.empty_like(unit), codec=11, status=status).view(rows, 8, 64)
    if int(status[0]):
        raise ValueError("format-11 rotation rejected the observation")
    centers = torch.tensor(CENTROIDS_4, dtype=torch.float32, device=raw.device)
    thresholds = torch.tensor(THRESHOLDS_4, dtype=torch.float32, device=raw.device)
    original = torch.stack((codes & 15, codes >> 4), dim=-1).view(rows, 8, 64).long()
    c0 = centers[original].double()
    r = rotated.double()
    dot0 = (r * c0).sum(-1, keepdim=True)
    energy0 = (c0 * c0).sum(-1, keepdim=True)
    if bool((live & (dot0 <= 0)).any()):
        raise ValueError("historical fit requires positive stock alignment on every live half-group")
    fit = torch.where(live, dot0 / energy0, 1)
    proposal = torch.searchsorted(thresholds.double(), r / fit, right=False)
    c1 = centers[proposal].double()
    dot1 = (r * c1).sum(-1, keepdim=True)
    energy1 = (c1 * c1).sum(-1, keepdim=True)
    use = live & (dot1 > 0) & (dot1.square() * energy0 > dot0.square() * energy1)
    chosen = torch.where(use, proposal, original)
    selected = centers[chosen]
    corrected = (peak * rms * (64 / _tree64(selected * selected)).sqrt()).half()
    stored = torch.where(use, corrected, scales)
    if (not bool(torch.isfinite(stored).all()) or bool((stored < 0).any())
            or bool((live & (stored == 0)).any()) or not bool(torch.isfinite((selected * stored.float()).half()).all())):
        raise ValueError("candidate changes the format-11 scale or FP16 working-range contract")
    chosen = chosen.view(rows, WIDTH).to(torch.uint8)
    nibble = chosen[:, ::2] | (chosen[:, 1::2] << 4)
    return torch.cat((nibble, stored.contiguous().view(torch.uint8).view(rows, 16)), dim=1)


def _check_replay_geometry(q, k, stock_v, stock_pm, stock_pl, stock_out, *,
                           seg, slot, slots, small, tiles, chunks, splits, valid_rows):
    import torch

    def owned(t, dtype):
        return t.device == q.device and t.dtype == dtype and t.is_contiguous()

    if not (q.is_cuda and owned(q, torch.float16) and q.ndim == 3 and q.shape[1:] == (2, WIDTH)
            and q.data_ptr() % 16 == 0 and 0 < q.size(0) <= 1024 and 0 <= slot < 17
            and q.size(0) <= valid_rows < PROMPT + CONTINUATION
            and k.ndim == 2 and valid_rows <= slots <= k.size(0) <= 262400 and slots % 256 == 0
            and k.shape == stock_v.shape and k.size(1) == ROW_BYTES
            and all(owned(t, torch.uint8) and t.data_ptr() % 16 == 0 for t in (k, stock_v))
            and small == (q.size(0) <= 8) and tiles == (q.size(0) + 7) // 8
            and chunks == slots // (64 if small else 256) and splits == min(chunks, (160 + tiles - 1) // tiles)
            and seg.shape == (6, tiles) and owned(seg, torch.int32)
            and stock_pm.shape == stock_pl.shape == (splits, tiles * 16)
            and owned(stock_pm, torch.float32) and owned(stock_pl, torch.float32)
            and stock_out.shape == (q.size(0), 2 * WIDTH) and stock_out.dtype in (torch.float16, torch.float32)
            and owned(stock_out, stock_out.dtype)):
        raise ValueError("expected the exact same live attention layout and full backing storage")
    starts, positions, counts, row0, segments, offsets = seg.tolist()
    if ((starts[0], positions[0], counts[0], row0[0]) != (slot, valid_rows - q.size(0), q.size(0), 0)
            or any(segments) or offsets != list(range(0, 16 * tiles, 16))):
        raise ValueError("actual attention segments differ from the authorized row positions")


def replay_attention(ext, q, k, stock_v, changed_v, stock_pm, stock_pl, stock_out, *,
                     seg, slot, slots, small, tiles, chunks, splits, valid_rows):
    """Replay the live frame's native split with an unchanged and a recoded packed V.

    The same-stream caller owns the borrowed inputs and the original capture.
    """
    import torch

    _check_replay_geometry(q, k, stock_v, stock_pm, stock_pl, stock_out, seg=seg, slot=slot, slots=slots,
                           small=small, tiles=tiles, chunks=chunks, splits=splits, valid_rows=valid_rows)
    if (changed_v.shape != stock_v.shape or changed_v.device != q.device or changed_v.dtype != torch.uint8
            or not changed_v.is_contiguous() or changed_v.data_ptr() % 16
            or not torch.equal(stock_v[valid_rows:], changed_v[valid_rows:])):
        raise ValueError("expected unchanged inactive V bytes")
    kt = torch.zeros(slot + 1, dtype=torch.int64, device=q.device)
    vt = torch.zeros_like(kt)
    kt[slot] = k.data_ptr()
    pm, pl = torch.empty_like(stock_pm), torch.empty_like(stock_pl)
    po = torch.empty((*pm.shape, WIDTH), dtype=torch.float32, device=q.device)
    out = torch.empty_like(stock_out)

    def run(v):
        vt[slot] = v.data_ptr()
        ext.attn(q, 2, WIDTH, kt, vt, None, seg, tiles, small, slots, 0, 0, 1.0,
                 chunks, splits, po, pm, pl, out, 11)
        if not (torch.equal(pm.view(torch.int32), stock_pm.view(torch.int32))
                and torch.equal(pl.view(torch.int32), stock_pl.view(torch.int32))):
            raise ValueError("stock QK normalizer changed during fixed-QK replay")

    run(stock_v)
    if not torch.equal(out.view(torch.uint8), stock_out.view(torch.uint8)):
        raise ValueError("stock replay does not reproduce the actual captured attention output")
    run(changed_v)
    if not bool(torch.isfinite(out).all()):
        raise ValueError("changed V replay produced a nonfinite attention output")
    return out


def _require_eager(tensor):
    import torch

    if (not tensor.is_cuda or torch.cuda.current_device() != tensor.get_device()
            or torch.cuda.is_current_stream_capturing()):
        raise ValueError("fixed-QK diagnostics require the target's current eager CUDA stream")


def capture_live_partials(po, pl):
    """Own only PV partials read by the native merge, in split/row order."""
    import torch

    _require_eager(po)
    if (po.device != pl.device or po.dtype != torch.float32 or pl.dtype != torch.float32
            or po.ndim != 3 or po.shape != (*pl.shape, WIDTH) or pl.ndim != 2
            or not po.is_contiguous() or not pl.is_contiguous()):
        raise ValueError("expected owned native split PV and sum storage")
    # A skipped split may leave po uninitialized. Index first; do not mask po values.
    indices = torch.nonzero(pl > 0, as_tuple=True)
    return po[indices]


def fixed_qk_raw_v_reference(ext, q, k, stock_v, raw_v, stock_pm, stock_pl, stock_live_po, stock_out, *,
                             seg, slot, slots, small, tiles, chunks, splits, valid_rows):
    """Run a dense fixed-QK V reference after bitwise calibration against the genuine format-11 frame.

    All borrowed tensors are on this rank's current stream. Capture Q, segment data, original normalizers, live
    PV partials and output before scratch reuse. Packed planes physically cover the original logical extent and
    contain the original bytes through the last visited chunk, including masked lanes. The diagnostic keeps both
    dense planes for this call, reusing only the V plane after calibration, and returns the original output dtype.
    """
    return _fixed_operand_reference(ext, q, k, stock_v, raw_v, stock_pm, stock_pl, stock_live_po, stock_out,
                                    seg=seg, slot=slot, slots=slots, small=small, tiles=tiles, chunks=chunks,
                                    splits=splits, valid_rows=valid_rows, replace_key=False)


def _fixed_operand_reference(ext, q, k, stock_v, source, stock_pm, stock_pl, stock_live_po, stock_out, *,
                             seg, slot, slots, small, tiles, chunks, splits, valid_rows, replace_key):
    import torch
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq

    _require_eager(q)
    _check_replay_geometry(q, k, stock_v, stock_pm, stock_pl, stock_out, seg=seg, slot=slot, slots=slots,
                           small=small, tiles=tiles, chunks=chunks, splits=splits, valid_rows=valid_rows)
    if (source.shape != (valid_rows, WIDTH) or source.device != q.device or source.dtype != torch.float32
            or not source.is_contiguous() or not bool(torch.isfinite(source).all())):
        axis = "K" if replace_key else "V"
        raise ValueError(f"expected finite captured FP32 {axis} for exactly the live history")
    if (stock_live_po.device != q.device or stock_live_po.dtype != torch.float32 or stock_live_po.ndim != 2
            or stock_live_po.shape[1] != WIDTH or not stock_live_po.is_contiguous()
            or not bool(torch.isfinite(stock_live_po).all()) or not bool(torch.isfinite(stock_out).all())):
        raise ValueError("expected finite stock attention and owned live PV partials")

    chunk = 64 if small else 256
    visited = -(-valid_rows // chunk) * chunk
    # Causal attention skips chunks wholly after the last query, but tensor-core loads see all
    # rows of each visited chunk. Decode masked rows too: zero packed bytes need not mean +0.
    dense_k = torch.zeros((slots, 1, WIDTH), dtype=torch.float16, device=q.device)
    dense_v = torch.zeros_like(dense_k)
    status = torch.tensor([0, -2], dtype=torch.int32, device=q.device)
    for packed, dense in ((k, dense_k), (stock_v, dense_v)):
        codes = packed[:visited, :CODE_BYTES].contiguous().view(visited, 1, CODE_BYTES)
        scales = packed[:visited, CODE_BYTES:].contiguous().view(torch.float32).view(visited, 1, WIDTH // 128)
        rq.decode(codes, scales, dense[:visited], codec=11, inverse=False, status=status)
        if int(status[0]):
            raise ValueError("stock format-11 operands could not be reconstructed")

    kt = torch.zeros(slot + 1, dtype=torch.int64, device=q.device)
    vt = torch.zeros_like(kt)
    kt[slot], vt[slot] = dense_k.data_ptr(), dense_v.data_ptr()
    pm, pl = torch.empty_like(stock_pm), torch.empty_like(stock_pl)
    po = torch.empty((*pm.shape, WIDTH), dtype=torch.float32, device=q.device)
    rotated_out = torch.empty(stock_out.shape, dtype=torch.float32, device=q.device)
    out = torch.empty_like(stock_out)

    def replay(check_normalizers):
        ext.attn(q, 2, WIDTH, kt, vt, None, seg, tiles, small, slots, 0, 0, 1.0,
                 chunks, splits, po, pm, pl, rotated_out, 0)
        if check_normalizers and not (torch.equal(pm.view(torch.int32), stock_pm.view(torch.int32))
                                      and torch.equal(pl.view(torch.int32), stock_pl.view(torch.int32))):
            raise ValueError("dense fixed-QK replay changed the native split normalizers")

    def inverse():
        rq.rotate(rotated_out.view(-1, 1, WIDTH), out.view(-1, 1, WIDTH),
                  codec=11, inverse=True, status=status)
        if int(status[0]):
            raise ValueError("fixed-QK replay result is nonfinite or outside the native output range")

    replay(True)
    dense_live_po = capture_live_partials(po, pl)
    if not torch.equal(dense_live_po.view(torch.int32), stock_live_po.view(torch.int32)):
        raise ValueError("dense stock calibration changed the native live PV partials")
    del dense_live_po
    inverse()
    if not torch.equal(out.view(torch.uint8), stock_out.view(torch.uint8)):
        raise ValueError("dense stock calibration changed the native attention output")

    # Leave the other owned plane and both decoded masked tails in place.
    # Forward rotation rounds directly to the attention kernel's WMMA FP16.
    destination = dense_k if replace_key else dense_v
    rq.rotate(source.view(-1, 1, WIDTH), destination[:valid_rows], codec=11, inverse=False, status=status)
    if int(status[0]):
        axis = "K" if replace_key else "V"
        raise ValueError(f"raw {axis} cannot be represented in the native rotated FP16 basis")
    replay(not replace_key)
    inverse()
    return out
