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
        return target.ext._qkv_prep_observe_q4_v(proj, qw, kw, inv, pos, slots, qout, ktab, vtab, eps,
                                                  0, rows, self.start, self.slot)

    def verify_coordinates(self, coordinates):
        expected = [[p, self.slot] for p in range(self.start, self.start + len(self.tokens))]
        if coordinates.tolist() != expected:
            raise ValueError("actual writer positions and slot differ from the authorized frame")


def _tree64(a):
    for width in (32, 16, 8, 4, 2, 1):
        a = a[..., :width] + a[..., width:2 * width]
    return a


def _observed_v(raw, stock):
    """Verify the actual pre-encoder V and return its original quantized representation.

    The caller has verified the observation coordinates and owns all history
    in one contiguous same-rank, same-layer capture. Invalid input aborts the
    comparison before any replay and has no effect on the stock writer.
    """
    import torch
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    from tensorfold.families.qwen4_exp.cuda.rotorquant_ref import CENTROIDS_4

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
    original = torch.stack((codes & 15, codes >> 4), dim=-1).view(rows, 8, 64).long()
    return codes, scales, peak, rms, live, rotated, centers, original


def recode_v(raw, stock):
    """Replay the original code reassignment with the norm-corrected scale."""
    import torch
    from tensorfold.families.qwen4_exp.cuda.rotorquant_ref import THRESHOLDS_4

    _, scales, peak, rms, live, rotated, centers, original = _observed_v(raw, stock)
    thresholds = torch.tensor(THRESHOLDS_4, dtype=torch.float32, device=raw.device)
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
    chosen = chosen.view(raw.size(0), WIDTH).to(torch.uint8)
    nibble = chosen[:, ::2] | (chosen[:, 1::2] << 4)
    return torch.cat((nibble, stored.contiguous().view(torch.uint8).view(raw.size(0), 16)), dim=1)


def _fit_scale(rotated, centers, amplitude, stock, live):
    """Try the FP16-rounded least-squares scalar against the actual reader precision."""
    import torch

    target = rotated.double() * amplitude.double()
    centroid = centers.double()
    energy = centroid.square().sum(-1, keepdim=True)
    fit = ((target * centroid).sum(-1, keepdim=True) / energy).half()
    reference = (centers * stock.float()).half()
    proposed = (centers * fit.float()).half()
    reference_error = (target - reference.double()).square().sum(-1, keepdim=True)
    proposed_error = (target - proposed.double()).square().sum(-1, keepdim=True)
    # Preserve the original valid metadata unless the alternative has a strictly
    # smaller error after the same FP32 multiply and FP16 working reconstruction.
    use = (live & torch.isfinite(fit) & (fit > 0) & torch.isfinite(proposed).all(-1, keepdim=True)
           & (proposed_error < reference_error))
    return torch.where(use, fit, stock)


def scale_fit_v(raw, stock):
    """Inspect an alternative scale at exactly the same format-11 V codes and size."""
    import torch

    codes, scales, peak, rms, live, rotated, centers, original = _observed_v(raw, stock)
    stored = _fit_scale(rotated, centers[original], peak * rms, scales, live)
    return torch.cat((codes, stored.contiguous().view(torch.uint8).view(raw.size(0), 16)), dim=1)


def replay_attention(ext, q, k, stock_v, changed_v, stock_pm, stock_pl, stock_out, *,
                     seg, slot, slots, small, tiles, chunks, splits, valid_rows):
    """Use the live frame's exact stock split geometry and one disjoint V alternative.

    q/K/V and the stock normalizer/output are owned snapshots taken at the
    observed layer, with their native dtypes. Layout descriptors are copied
    unchanged and their single live slot is passed separately by that owner.
    """
    import torch

    def owned(t, dtype):
        return t.device == q.device and t.dtype == dtype and t.is_contiguous()

    if not (q.is_cuda and owned(q, torch.float16) and q.ndim == 3 and q.shape[1:] == (2, WIDTH)
            and 0 < q.size(0) <= 1024 and 0 <= slot < 17
            and q.size(0) <= valid_rows < PROMPT + CONTINUATION
            and k.ndim == 2 and valid_rows <= slots <= k.size(0) <= 262400 and slots % 256 == 0
            and k.shape == stock_v.shape == changed_v.shape and k.size(1) == ROW_BYTES
            and all(owned(t, torch.uint8) and t.data_ptr() % 16 == 0 for t in (k, stock_v, changed_v))
            and small == (q.size(0) <= 8) and tiles == (q.size(0) + 7) // 8
            and chunks == slots // (64 if small else 256) and splits == min(chunks, (160 + tiles - 1) // tiles)
            and seg.shape == (6, tiles) and owned(seg, torch.int32)
            and stock_pm.shape == stock_pl.shape == (splits, tiles * 16)
            and owned(stock_pm, torch.float32) and owned(stock_pl, torch.float32)
            and stock_out.shape == (q.size(0), 2 * WIDTH) and stock_out.dtype in (torch.float16, torch.float32)
            and owned(stock_out, stock_out.dtype)
            and torch.equal(stock_v[valid_rows:], changed_v[valid_rows:])):
        raise ValueError("expected the exact same live layout and unchanged inactive V bytes")
    starts, positions, counts, row0, segments, offsets = seg.tolist()
    if ((starts[0], positions[0], counts[0], row0[0]) != (slot, valid_rows - q.size(0), q.size(0), 0)
            or any(segments) or offsets != list(range(0, 16 * tiles, 16))):
        raise ValueError("actual attention segments differ from the authorized row positions")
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
