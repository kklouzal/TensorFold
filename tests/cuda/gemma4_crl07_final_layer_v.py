"""Private rank-zero final-layer raw-V witness for the authentic crl-07 score."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
import re

from gemma4_v_only_q4_diagnostic import (
    CODE_BYTES,
    CONTINUATION,
    PROMPT,
    ROW_BYTES,
    WIDTH,
    CaptureFrame,
    _require_eager,
    capture_live_partials,
    crl07_tokens,
    fixed_qk_raw_v_reference,
)

FULL_LAYERS = (5, 11, 17, 23, 29)
FINAL_LAYER = FULL_LAYERS[-1]
PROMPT_ROWS = 1024
CONTEXT = 262144
SERIAL_EXTENT = 262400
SELECTED = (0, 7168, 7505, 7512, 7535)
TAPS = (1, 6, 11, 17, 22, 27)


@dataclass(frozen=True)
class Frame:
    start: int
    end: int
    prompt: bool
    selected: bool


def frames():
    prompt = (Frame(start, min(PROMPT, start + PROMPT_ROWS), True, start in SELECTED)
              for start in range(0, PROMPT, PROMPT_ROWS))
    serial = (Frame(start, start + 1, False, start in SELECTED)
              for start in range(PROMPT, PROMPT + CONTINUATION - 1))
    return (*prompt, *serial)


def replay_payload_bytes(frame):
    """Payload of both packed and dense replay planes; scratch and allocator are separate."""
    slots = -(-frame.end // 256) * 256 if frame.prompt else SERIAL_EXTENT
    return 2 * slots * (ROW_BYTES + 2 * WIDTH)


def _same_bits(left, right):
    import torch

    return torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def _digest(value):
    import torch

    return sha256(value.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def _verify_observation(raw, stock):
    import torch
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq

    rows = raw.size(0)
    codes = torch.empty((rows, 1, CODE_BYTES), dtype=torch.uint8, device=raw.device)
    scales = torch.empty((rows, 1, WIDTH // 128), dtype=torch.float32, device=raw.device)
    status = torch.tensor([0, -2], dtype=torch.int32, device=raw.device)
    rq.encode(raw[:, None, :], codes, scales, codec=11, status=status)
    if (int(status[0]) or not torch.equal(codes[:, 0], stock[:, :CODE_BYTES])
            or not torch.equal(scales.view(torch.uint8).view(rows, ROW_BYTES - CODE_BYTES), stock[:, CODE_BYTES:])):
        raise ValueError("actual pre-encoder V does not reproduce the original format-11 bytes")


class FinalLayerVProbe:
    """An exclusive eager scorer may wrap this target instance for one cold tape.

    The enclosing all-rank actor owns admission, phase agreement, stream and
    teardown. Serial observations require its independently verified eager C1
    twin. This leaf keeps actual stock writers and touches only rank-zero
    output of layer 29 after dense calibration and before stock projection.
    """

    def __init__(self, target, tape_path, slot, *, inject_raw_v):
        layers = target.w.layers
        full = tuple(i for i, layer in enumerate(layers) if not layer.sliding)
        if ((target.rank, target.world, len(layers), full, tuple(target.tap_layers)) != (0, 8, 30, FULL_LAYERS, TAPS)
                or target.w.expert_width * 4 != target.c.moe_width or target.c.global_head_dim != WIDTH
                or target.context != CONTEXT or target.alloc != SERIAL_EXTENT or target.prompt_rows != PROMPT_ROWS
                or target.pool.fmt != 11 or target._layer_index[FINAL_LAYER] != 4):
            raise ValueError("raw-V scoring requires the admitted AEON TP8/ETP4 final full layer and native context")
        if (type(slot) is not int or not 0 <= slot < min(17, target.pool.slots - 1)
                or type(inject_raw_v) is not bool or not target.frozen):
            raise ValueError("raw-V scoring requires a private live slot and completed graph initialization")
        self.target = target
        self.tape_path = tape_path
        self.tokens = crl07_tokens(tape_path)
        self.slot = slot
        self.inject_raw_v = inject_raw_v
        self.stock_layers = target.layers
        self.frame_order = frames()
        self.next_frame = 0
        self.history = None
        self.records = []
        self.busy = False
        self.failed = False

    def layers(self, state, stop, marks=None):
        """Use as the private rank's bound method only during the score request."""
        if self.busy or self.failed:
            raise RuntimeError("raw-V probe is reentrant or failed")
        if stop <= FINAL_LAYER:
            return self.stock_layers(state, stop, marks)
        if stop != len(self.target.w.layers) or state["next"] > FINAL_LAYER or self.next_frame >= len(self.frame_order):
            raise ValueError("raw-V probe saw a stale or wrong final-layer forward")
        frame = self.frame_order[self.next_frame]
        lay = state["lay"]
        rows = frame.end - frame.start
        if (state["prompt"] is not frame.prompt or state["rows"] != rows or lay.rows != rows or lay.count != 1
                or lay.slots != [self.slot] or lay.positions != [frame.start] or state["logits"] != "all"):
            raise ValueError("expected the next exact cold crl-07 score frame")
        _require_eager(state["x"])
        target = self.target
        original = target.ext
        wrapper = _FinalCalls(self, original, frame, lay)
        self.busy = True
        target.ext = wrapper
        try:
            self.stock_layers(state, stop, marks)
            if not wrapper.finished:
                raise RuntimeError("final-layer stock attention did not close the selected frame")
            self.next_frame += 1
        except BaseException:
            self.failed = True
            raise
        finally:
            target.ext = original
            self.busy = False

    def finish(self):
        if (self.busy or self.failed or self.next_frame != len(self.frame_order)
                or tuple(row["first_pos"] for row in self.records) != SELECTED):
            raise RuntimeError("raw-V score is missing an original frame or calibrated witness")
        self.history = None
        return tuple(self.records)


class _FinalCalls:
    def __init__(self, probe, ext, frame, lay):
        self.probe, self.ext, self.frame, self.lay = probe, ext, frame, lay
        self.key_table = probe.target.pool.fk_tab[4].data_ptr()
        self.written = None
        self.finished = False

    def __getattr__(self, name):
        return getattr(self.ext, name)

    def qkv_prep(self, *args):
        if args[11].data_ptr() != self.key_table:
            return self.ext.qkv_prep(*args)

        probe, frame = self.probe, self.frame
        target, slot = probe.target, probe.slot
        first, end = frame.start, frame.end
        proj, rows, heads, width, mode, qw, kw, inv, pos, row_slots, q, kt, vt, pt, ring, eps, fmt = args
        if self.written is not None or self.finished or (heads, width, mode, pt, ring, fmt) != (2, WIDTH, 0, None, 0, 11):
            raise ValueError("wrong or duplicate final-layer stock writer")
        import torch

        authority = CaptureFrame(FINAL_LAYER, slot, first, probe.tokens[first:end])
        index = authority._validate_writer(target, self.lay, probe.tape_path, args)
        if (index != 4 or pos.tolist() != list(range(first, end)) or row_slots.tolist() != [slot] * rows
                or proj.device != q.device or q.device != target.device or proj.dtype != torch.float32
                or proj.ndim != 2 or proj.is_neg()
                or proj.size(1) < 3 * WIDTH or proj.stride(1) != 1 or proj.stride(0) < proj.size(1)
                or not q.is_contiguous() or q.is_neg() or q.dtype != torch.float16 or q.shape != (rows, 2, WIDTH)):
            raise ValueError("final stock writer buffers or coordinates changed")
        scratch = target._scratch[("q", torch.float16)]
        backing = target.pool.full[slot]
        if (q.data_ptr() != scratch.data_ptr() or q.numel() > scratch.numel()
                or backing.device != q.device or backing.dtype != torch.uint8 or not backing.is_contiguous()
                or backing.shape != (5, 2, target.pool.capacity[slot], ROW_BYTES)):
            raise ValueError("final stock Q or cache is outside its actual owner")
        k, v = backing[index].unbind()
        if int(kt[slot]) != k.data_ptr() or int(vt[slot]) != v.data_ptr():
            raise ValueError("final writer table entries differ from live cache")
        inputs = (proj, qw, kw, inv, pos, row_slots, kt, vt)
        extents = (((rows - 1) * proj.stride(0) + 3 * WIDTH) * proj.element_size(),
                   *(tensor.numel() * tensor.element_size() for tensor in inputs[1:]))
        read = [(tensor.data_ptr(), tensor.data_ptr() + size) for tensor, size in zip(inputs, extents, strict=True)]
        outputs = [(q.data_ptr(), q.numel() * q.element_size()), (k[first:].data_ptr(), rows * ROW_BYTES),
                   (v[first:].data_ptr(), rows * ROW_BYTES)]
        for start, count in outputs:
            if any(start < right and left < start + count for left, right in read):
                raise ValueError("final stock writer output aliases a live operand")
            read.append((start, start + count))

        self.ext.qkv_prep(*args)
        stock_q, stock_k, stock_v = (x.clone() for x in (q, k[first:end], v[first:end]))
        raw, coordinates = self.ext._qkv_prep_observe_q4_v(
            proj, qw, kw, inv, pos, row_slots, q, kt, vt, eps, 0, rows, first, slot)
        authority.verify_coordinates(coordinates)
        if (raw.device != q.device or raw.dtype != torch.float32 or raw.shape != (rows, WIDTH)
                or not raw.is_contiguous() or not bool(torch.isfinite(raw).all())
                or not all(_same_bits(a, b) for a, b in ((q, stock_q), (k[first:end], stock_k), (v[first:end], stock_v)))):
            raise ValueError("observed writer did not preserve stock Q/K/V bytes")
        _verify_observation(raw, stock_v)
        if probe.history is None:
            probe.history = torch.empty((PROMPT + CONTINUATION - 1, WIDTH), dtype=torch.float32, device=q.device)
        probe.history[first:end].copy_(raw)
        self.written = q, k, v

    def attn(self, *args):
        if args[3].data_ptr() != self.key_table:
            return self.ext.attn(*args)
        if self.written is None or self.finished:
            raise ValueError("final attention has no fresh writer receipt")
        import torch

        q, heads, width, kt, vt, pt, seg, tiles, small, slots, window, noncausal, scale, chunks, splits, po, pm, pl, out, fmt = args
        expected_q, k, v = self.written
        probe, frame = self.probe, self.frame
        expected_slots = -(-frame.end // 256) * 256 if frame.prompt else SERIAL_EXTENT
        if (q.data_ptr() != expected_q.data_ptr() or int(kt[probe.slot]) != k.data_ptr()
                or int(vt[probe.slot]) != v.data_ptr() or seg.data_ptr() != self.lay.seg(2).data_ptr()
                or (heads, width, pt, slots, window, noncausal, scale, fmt) != (2, WIDTH, None, expected_slots, 0, 0, 1.0, 11)
                or out.dtype != (torch.float16 if frame.prompt else torch.float32)):
            raise ValueError("final attention differs from the original authorized view")
        self.ext.attn(*args)
        if frame.selected:
            chunk = 64 if small else 256
            visited = -(-frame.end // chunk) * chunk
            if visited > k.size(0):
                raise ValueError("live cache does not contain the original visited masked tail")
            packed_k = torch.zeros((slots, ROW_BYTES), dtype=torch.uint8, device=q.device)
            packed_v = torch.zeros_like(packed_k)
            packed_k[:visited].copy_(k[:visited])
            packed_v[:visited].copy_(v[:visited])
            raw = probe.history[:frame.end]
            alternate = fixed_qk_raw_v_reference(
                self.ext, q, packed_k, packed_v, raw, pm, pl, capture_live_partials(po, pl), out,
                seg=seg, slot=probe.slot, slots=slots, small=small, tiles=tiles,
                chunks=chunks, splits=splits, valid_rows=frame.end)
            receipt = {
                "first_pos": frame.start, "end_pos": frame.end, "slots": slots, "chunks": chunks, "splits": splits,
                "visited_rows": visited, "dtype": str(out.dtype), "injected_raw_v": probe.inject_raw_v,
                "q_sha256": _digest(q), "k_sha256": _digest(k[:visited]), "stock_v_sha256": _digest(v[:visited]),
                "raw_v_sha256": _digest(raw), "pm_sha256": _digest(pm), "pl_sha256": _digest(pl),
                "stock_attention_sha256": _digest(out), "raw_v_attention_sha256": _digest(alternate),
            }
            if probe.inject_raw_v:
                out.copy_(alternate)
            probe.records.append(receipt)
        self.finished = True


def match_receipts(stock, raw):
    """Require the two observed arms to borrow identical operands and calibration."""
    if len(stock) != len(SELECTED) or len(raw) != len(SELECTED):
        raise ValueError("missing rank-zero final-layer controls")
    digests = ("q", "k", "stock_v", "raw_v", "pm", "pl", "stock_attention", "raw_v_attention")
    for frame, a, b in zip((row for row in frames() if row.selected), stock, raw, strict=True):
        rows = frame.end - frame.start
        tiles = -(-rows // 8)
        cut = 64 if rows <= 8 else 256
        slots = -(-frame.end // 256) * 256 if frame.prompt else SERIAL_EXTENT
        chunks = slots // cut
        geometry = {"first_pos": frame.start, "end_pos": frame.end, "slots": slots, "chunks": chunks,
                    "splits": min(chunks, -(-160 // tiles)), "visited_rows": -(-frame.end // cut) * cut,
                    "dtype": "torch.float16" if frame.prompt else "torch.float32"}
        if (any(a.get(name) != value for name, value in geometry.items()) or a.get("injected_raw_v") is not False
                or b != a | {"injected_raw_v": True}
                or any(not re.fullmatch(r"[a-f0-9]{64}", a.get(f"{key}_sha256", "")) for key in digests)):
            raise ValueError(f"raw-V arms differ outside the final-layer intervention at {frame.start}")


def _score_rows(tape, sink):
    if (sink.top != 20 or sink.reuse is not False or tuple(sink.prompt) != tape[:PROMPT]
            or tuple(sink.forced) != tape[PROMPT:] or set(sink.prompt_rows) != set(range(1, PROMPT))
            or set(sink.rows) != set(range(PROMPT, len(tape)))
            or sink.where != {p: "prompt-end" if p == PROMPT else (0, 1) for p in range(PROMPT, len(tape))}):
        raise ValueError("expected complete cold top20 teacher-forced prompt and serial rows")
    rows = sink.prompt_rows | sink.rows
    for pos, row in rows.items():
        if (type(row["id"]) is not int or row["id"] != tape[pos] or type(row["logprob"]) is not float
                or not isfinite(row["logprob"]) or len(row["top"]) != 20
                or any(type(token) is not int or not 0 <= token < 262144 or type(value) is not float or not isfinite(value)
                       for token, value in row["top"])):
            raise ValueError(f"invalid frozen model score row {pos}")
    return rows


def compare_scores(tape_path, captured_stock, eager_stock, eager_raw, *, stock_receipts, raw_receipts):
    """Join actual score sinks before emitting the selected final-layer NLL deltas."""
    match_receipts(stock_receipts, raw_receipts)
    tape = crl07_tokens(tape_path)
    captured, stock, raw = (_score_rows(tape, sink) for sink in (captured_stock, eager_stock, eager_raw))

    def encode(row):
        return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)

    selected = {pos for frame in frames() if frame.selected for pos in range(frame.start + 1, frame.end + 1)}
    deltas = []
    for pos in range(1, len(tape)):
        expected = encode(captured[pos])
        if encode(stock[pos]) != expected:
            raise ValueError(f"observed eager stock score differs from captured control at {pos}")
        if pos not in selected and encode(raw[pos]) != expected:
            raise ValueError(f"raw-V intervention changed a nonselected score at {pos}")
        if pos in selected:
            nll = -stock[pos]["logprob"]
            raw_nll = -raw[pos]["logprob"]
            deltas.append({"target_pos": pos, "phase": "prefill" if pos <= PROMPT else "decode", "token": tape[pos],
                           "stock_nll": nll, "raw_v_nll": raw_nll, "delta_raw_v_minus_stock_nats": raw_nll - nll})
    return deltas
