"""The packed DSpark head (``dspark_fused``) of one TP8 x ETP4 rank against the pure-torch oracle ``dspark_reference``.

One GPU: every cross-rank sum is this rank's partial, in the head and in the oracle. The three-stage function is
discontinuous (FP8 codes, top-3 routes), so each stage starts from the oracle's state; test_dspark_reference.py explains
the bounds. Rows whose routed experts differ from the oracle's (a near tie) are counted, not bounded.

``TENSORFOLD_DS41_DSPARK_ROOT``: a DSpark GGUF file or a bundle directory. As a script: OUTPUT.json gets the times of the
draft forward and the context rows of the packed and the former head."""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import dspark_reference as ref
from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw

ROOT = Path(os.environ.get("TENSORFOLD_DS41_DSPARK_ROOT", "/nonexistent"))
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                       reason="needs a V100"),
    pytest.mark.skipif(not ROOT.exists(), reason="TENSORFOLD_DS41_DSPARK_ROOT names no DSpark head"),
]
# (median row, any row) of a case. A cut inside a stage (an FP8 code, an FP16 rounding) that falls the other way moves
# single rows: on a V100 with the 1214 head up to 1.6e-2 here, and the former kernels' same row by the same amount; the
# median row stays below 4.2e-3. The defects test_dspark_reference.py injects move every row, by 1.06e-2 or more.
STAGE_REL, PRE_REL, CONTEXT_REL = (5e-3, 2e-2), (1e-3, 5e-3), 1e-2


class OneRank:
    """Sums of one rank's partials; ``others``: the other ranks' column blocks of the next gather."""

    others = None

    def sum(self, partial, dtype=None):
        return partial.float().to(dtype or partial.dtype)

    def sum_half(self, partial):
        return partial

    def sum_half_pair(self, a, b):
        return (a.float() + b.float()).half()

    def gather(self, part):
        return torch.cat(list(self.gather_rank_major(part)), -1)

    def gather_rank_major(self, part):
        return torch.cat((part[None], self.others if self.others is not None else part[None].expand(7, -1, -1)))


def load(device="cuda"):
    if ROOT.is_file():
        return dw.load(ROOT, layout=dw.Layout(0, 8, 4), device=device)
    return dw.load(ROOT / "ft", layout=dw.Layout(0, 8, 4), device=device, config_dir=ROOT / "official")


def build(slots=16, packed=True):
    from tensorfold.cuda.sm70 import ds41_dense
    from tensorfold.families.deepseek_v4.cuda.dspark_fused import Weights
    from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead

    w = load()
    if packed:
        w.packed = Weights(w, ds41_dense.Scratch("cuda", 0))
        assert not w.packed.inexact
    return DSparkHead(w, slots=slots, comm=OneRank(), device="cuda")


@pytest.fixture(scope="module")
def heads():
    """The packed head, and the same weights unpacked for the oracle and the former kernels."""
    return build(), build(packed=False)


def fill(head, slot, anchor, seed):
    """Random window rows for a request at ``anchor`` -> per stage FP16 [128, 512], which rows are valid."""
    g = torch.Generator("cuda").manual_seed(seed)
    at = torch.arange(anchor - 128, anchor, device="cuda")
    valid = at >= 0
    rows = [ref.qdq_fp8((torch.randn(128, 512, generator=g, device="cuda") * 0.05).half()) for _ in range(dw.STAGES)]
    head.ring[slot] = 77.0      # rows outside the window are not read
    head.window_start[slot] = 0
    for i, r in enumerate(rows):
        head.ring[slot, i, at[valid] % dw.RING] = r[valid]
    return rows, valid


def embeds(seed):
    g = torch.Generator("cuda").manual_seed(1000 + seed)
    return (torch.randn(dw.BLOCK, dw.HIDDEN, generator=g, device="cuda") * 0.02).half()


def rel(a, b):
    return (a.float() - b.float()).flatten(1).norm(dim=1) / b.float().flatten(1).norm(dim=1).clamp_min(1e-12)


def follows(error, bounds):
    return bool(not error.numel() or (error.median() <= bounds[0] and error.max() <= bounds[1]))


def int64(*values):
    return torch.tensor(values, dtype=torch.int64, device="cuda")


@pytest.mark.parametrize("anchor,seed", [(4096, 1), (130, 2), (40, 3), (20000, 4), (700000, 5)])
def test_a_stage_follows_the_oracle(heads, anchor, seed):
    from tensorfold.cuda.sm70 import ds41_hc

    head, raw = heads
    slot, table = seed, embeds(seed)
    windows, valid = fill(head, slot, anchor, seed)
    fill(raw, slot, anchor, seed)
    positions = anchor + torch.arange(dw.BLOCK, device="cuda")
    forward, w = head.fused, raw.w
    with torch.inference_mode():
        hidden, pre = ref.initial(table)
        flips = 0
        for s, k, plain, window in zip(head.w.stages, head.w.packed.stages, w.stages, windows, strict=True):
            out, next_pre, keys = ref.stage(w, plain, hidden, pre, positions, window, valid)
            got = hidden.contiguous().clone()
            if plain.index:     # the oracle's state: nothing left to add
                p = pre.double() - 1e-6
                boundary = None, torch.cat((torch.log(p / (1 - p)), p.new_zeros(dw.BLOCK, 20)), 1).float()
            else:
                boundary = table, None
                got.fill_(float("nan"))
            boundary = forward.stage(s, k, got, boundary, int64(slot), int64(anchor))
            final, _ = ds41_hc.transition(got, *boundary, head.w.norm, forward.meeting)
            got_pre = ds41_hc.mixes(boundary[1])[0]
            old, old_pre = raw._stage(plain, hidden.contiguous(), positions, pre, int64(slot), int64(anchor))
            errors = {name: (got_ - out).flatten(1).norm(dim=1) / (out - hidden).flatten(1).norm(dim=1)
                      for name, got_ in (("packed", got), ("former", old))}
            print(f"\nstage {plain.index} p={anchor}: " + ", ".join(
                f"{name} {[f'{v:.1e}' for v in e.tolist()]}" for name, e in errors.items())
                  + f"; pre-mix {[f'{v:.1e}' for v in rel(got_pre, next_pre).tolist()]}")
            assert torch.isfinite(got).all() and torch.isfinite(final).all()
            third, fourth = keys.topk(4, -1).values[:, 2:].unbind(-1)
            clear = third - fourth > 2e-2       # no near tie: the same experts
            flips += int((~clear).sum())
            assert follows(errors["packed"][clear], STAGE_REL), errors
            assert follows(rel(got_pre, next_pre)[clear], PRE_REL)
            assert follows(rel(final, ref.collapse(out, next_pre, w.norm))[clear], STAGE_REL)
            hidden, pre = out, next_pre
        assert flips <= 5


def test_a_request_is_independent_of_the_others(heads):
    head, _ = heads
    anchors = [4096, 130, 40, 20000, 700000, 128, 1, 5000, 129, 64, 900, 901, 902, 903, 904]
    for i, anchor in enumerate(anchors):
        fill(head, i, anchor, i)
    table = torch.cat([embeds(i) for i in range(len(anchors))])
    slots, starts = torch.arange(len(anchors), device="cuda"), int64(*anchors)
    with torch.inference_mode():
        whole = head.fused.draft_rows(table, slots, starts)
        for first, last in ((0, 1), (3, 5), (2, 10), (14, 15)):
            rows = slice(first * dw.BLOCK, last * dw.BLOCK)
            part = head.fused.draft_rows(table[rows].contiguous(), slots[first:last], starts[first:last])
            for a, b in zip(part, whole):
                assert torch.equal(a, b[rows])


@pytest.mark.parametrize("rows", [1, 6, 40, 128])
def test_context_rows_follow_the_oracle(heads, rows):
    from types import SimpleNamespace

    head, raw = heads
    g = torch.Generator("cuda").manual_seed(rows)
    taps = (torch.randn(rows, 3 * dw.HIDDEN, generator=g, device="cuda") * 0.1).half()
    slots = torch.arange(rows, device="cuda") % 3
    positions = 100000 + torch.arange(rows, device="cuda")
    scratch = 2, torch.arange(rows, device="cuda")
    others = torch.randn(7, 640, 3 * dw.HIDDEN, generator=g, device="cuda").half() * 0.01
    every = torch.cat((raw.w.main_proj, *others))
    want = ref.context_rows(SimpleNamespace(main_proj=every, main_norm=raw.w.main_norm, stages=raw.w.stages), taps,
                            positions)
    head.ring.fill_(3.0)
    head.comm.others = torch.stack([ref.linear(taps, o) for o in others])
    try:
        with torch.inference_mode():
            head.insert_context(slots, taps, positions, padding=scratch)
    finally:
        head.comm.others = None
    at = torch.where(slots == 2, scratch[1], positions % dw.RING)
    for i in range(dw.STAGES):
        got = head.ring[slots, i, at]
        assert (rel(got, want[i]) <= CONTEXT_REL).all()
    written = torch.zeros(head.ring.shape[0], dw.RING, dtype=torch.bool, device="cuda")
    written[slots, at] = True
    assert (head.ring.permute(0, 2, 1, 3)[~written] == 3.0).all()


def test_a_captured_draft_follows_its_operands(heads):
    head, _ = heads
    table, slots, starts = torch.cat([embeds(i) for i in range(3)]), int64(0, 1, 2), int64(4096, 130, 40)
    for i, anchor in enumerate(starts.tolist()):
        fill(head, i, anchor, i)
    with torch.inference_mode():
        head.fused.draft_rows(table, slots, starts)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = head.fused.draft_rows(table, slots, starts)
        for turn in range(3):
            table.copy_(torch.cat([embeds(10 * turn + i) for i in range(3)]))
            starts.copy_(int64(5000 + turn, 128, 77))
            for i, anchor in enumerate(starts.tolist()):
                fill(head, i, anchor, 10 * turn + i)
            graph.replay()
            for a, b in zip(out, head.fused.draft_rows(table, slots, starts)):
                assert torch.equal(a, b)


def bench(path):
    def timed(call):
        for _ in range(4):
            call()
        times = []
        for _ in range(7):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                call()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 100)
        return round(sorted(times)[3], 1)

    rows = []
    with torch.inference_mode():
        for packed in (True, False):
            head = build(packed=packed)
            for requests in (1, 2, 4, 6, 8, 12, 16):
                table = torch.cat([embeds(i) for i in range(requests)])
                slots, starts = torch.arange(requests, device="cuda"), 5000 + 77 * torch.arange(requests, device="cuda")
                taps = torch.randn(requests * 4, 3 * dw.HIDDEN, device="cuda").half() * 0.1
                owners = slots.repeat_interleave(4)
                at = (starts[:, None] + torch.arange(4, device="cuda")).flatten()
                if packed:
                    draft = lambda: head.fused.draft_rows(table, slots, starts)
                else:
                    draft = lambda: head.head_input(head.forward(starts, starts, slots, lambda ids: table))
                rows.append({"packed": packed, "requests": requests, "draft_us": timed(draft),
                             "context_us": timed(lambda: head.insert_context(owners, taps, at)),
                             "MiB": round(torch.cuda.memory_allocated() / 2**20)})
                print(rows[-1], flush=True)
            del head, draft
            torch.cuda.empty_cache()
    with open(path, "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    bench(sys.argv[1])
