"""ds41_compress (a KV-owning layer's decode rows from the attention's inputs into the pages in one launch) against FP64
arithmetic, the launches it replaces, their kernels of the slots' state, itself on fewer rows and in graphs.
``python test_ds41_compress.py OUTPUT.json`` times it beside those launches."""

import json
import statistics
import sys
from types import SimpleNamespace

import pytest
import torch
from test_ds41_query import basis, fp4, off, roped, status, table

from providerone.cuda.sm70 import ds41_compress
from providerone.cuda.sm70 import ds41_dense as dense
from providerone.families.deepseek_v4.cuda.kernels import mu_packed as pk
from providerone.families.deepseek_v4.cuda.kernels import mu_state

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
EPS, PAGE, LAYER, SLOTS, KEPT = 1e-6, 64, 3, 6, 8


def decoded(packed):
    """The pages' rows' values before the basis' inverse, FP64 [rows, 512]."""
    from providerone.families.qwen4_exp.cuda.rotorquant_ref import CENTROIDS_4

    centers = torch.tensor(CENTROIDS_4, dtype=torch.float32, device="cuda").double()
    codes = torch.stack((packed[:, :256] & 15, packed[:, :256] >> 4), 2).flatten(1).long()
    scales = packed[:, 256:].contiguous().view(torch.float16).double()
    return centers[codes] * scales.repeat_interleave(64, 1)


def layer(ratio, seed=0, scratch=None, shares=None):
    """(CompressRows, its weights) of random projections."""
    from providerone.cuda.sm70.ds41_gate import fp16_shift

    g = torch.Generator(device="cuda").manual_seed(seed)
    normal = lambda n, k, scale: scale * torch.randn(n, k, generator=g, device="cuda")
    kind = torch.bfloat16 if ratio == 2 else torch.float16
    w = SimpleNamespace(ratio=ratio, values=normal(512, 5120, 0.02).to(kind), scores=None, key=normal(128, 512, 0.05).half(),
                        norm=0.3 + torch.rand(512, generator=g, device="cuda"),
                        key_norm=0.3 + torch.rand(128, generator=g, device="cuda"), state=None)
    more = {}
    if ratio == 2:
        w.scores, w.state = normal(512, 5120, 0.01).to(kind), mu_state.MuC2State(w.norm, slots=SLOTS, trap=True)
        w.shifts = fp16_shift(w.values), fp16_shift(w.scores)
        w.state.partial.copy_(torch.randn(SLOTS + 1, 2, 512, generator=g, device="cuda"))
        more = dict(scores=w.scores, shifts=w.shifts, state=w.state)
    assert ds41_compress.admits(ratio, w.values, getattr(w, "shifts", ()))
    return ds41_compress.CompressRows(w.values, w.norm, w.key, w.key_norm, EPS, scratch or dense.Scratch("cuda", 0),
                                      shares=shares, **more), w


def frame(counts, starts, seed=0, slots=None):
    """Rows of requests with ``counts`` tokens from positions ``starts``, their metadata and pages of random bytes."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    normal = lambda *s: torch.randn(*s, generator=g, device="cuda")
    rows, requests = sum(counts), len(counts)
    x = (normal(rows, 5120) * torch.exp(normal(5120)) * torch.exp(normal(rows, 1))).half()
    ints = lambda v, kind=torch.int32: torch.tensor(v, dtype=kind, device="cuda")
    f = SimpleNamespace(x=x, rows=rows, requests=requests, layout=None)
    f.first = ints([sum(counts[:r]) for r in range(requests + 1)])
    f.request = ints([r for r, n in enumerate(counts) for _ in range(n)])
    f.positions = ints([s + i for s, n in zip(starts, counts) for i in range(n)], torch.int64)
    f.slot = ints(slots if slots is not None else [r % SLOTS for r in range(requests)])
    f.valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    blocks = max(s + n for s, n in zip(starts, counts)) // PAGE + 1
    f.table = torch.full((requests, blocks), -1, dtype=torch.int32, device="cuda")
    touched = sorted({(r, (s + i) // PAGE) for r, (s, n) in enumerate(zip(starts, counts)) for i in range(n)})
    for page, (r, block) in enumerate(reversed(touched)):
        f.table[r, block] = page
    f.pages = len(touched)
    return f


def layout(ratio):
    return pk.PackedLayout({LAYER: ratio}, PAGE, rotorquant=True)


def cache(f, ratio):
    return torch.full((f.pages, layout(ratio).page_bytes), 0xA5, dtype=torch.uint8, device="cuda")


def separate(w, f, rope, pages, latch):
    """The launches of Target._compress and Target.attention; returns ratio 2's values and scores."""
    from providerone.cuda.sm70 import rotorquant_q4_native as native
    from providerone.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from providerone.families.deepseek_v4.cuda.kernels.quant_rope import apply_rope
    from providerone.families.deepseek_v4.cuda.target import Target

    values = scores = None
    if w.ratio == 1:
        latent = rms_norm(f.x @ w.values.t(), w.norm, EPS)
    else:
        values, scores = Target._fp32_linear(f.x, w.values, w.scores, shifts=w.shifts)
        latent, _ = w.state(values, scores, f.positions, f.request, f.first, f.slot)
    key = apply_rope(rms_norm(latent @ w.key.t(), w.key_norm, EPS), f.positions, rope, shift=w.ratio - 1)
    pk.insert_rows(pages, key, f.positions, f.valid, f.request, f.table, layout=layout(w.ratio), layer=LAYER, compressed=False)
    live = f.valid if w.ratio == 1 else f.valid & ((f.positions + 1) % 2 == 0)
    packed = native.pack_h64(apply_rope(latent, f.positions, rope, shift=w.ratio - 1), live,
                             torch.empty(f.rows, 272, dtype=torch.uint8, device="cuda"), status=latch, layer=LAYER)
    pk.insert_rows(pages, packed, f.positions, f.valid, f.request, f.table, layout=layout(w.ratio), layer=LAYER, compressed=True)
    return values, scores


def one(call, w, f, rope, pages, latch, **more):
    if w.ratio == 2:
        more["requests"] = f.first, f.slot
    call(f.x, f.positions, rope, f.valid, f.request, pages, f.table, layout=layout(w.ratio), status=latch, layer=LAYER, **more)


def stored(f, ratio, pages):
    """(tokens that end a group, their packed latents [n, 272], their index keys [n, 68]) in ``pages``."""
    ends = torch.nonzero((f.positions + 1) % ratio == 0).flatten()
    positions = f.positions[ends]
    page = pages[f.table[f.request[ends].long(), positions // PAGE].long()]
    _, _, latent, key = layout(ratio).regions[LAYER]
    at = positions % PAGE // ratio
    pick = lambda offset, size: page.gather(1, (offset + at * size)[:, None] + torch.arange(size, device="cuda"))
    return ends, pick(latent, 272), pick(key, 68)


def key_values(rows):
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64, device="cuda")
    codes = torch.stack((rows[:, :64] & 15, rows[:, :64] >> 4), 2).flatten(1).long()
    scale = torch.exp2(rows[:, 64:].double() - 127).repeat_interleave(32, 1)
    return levels[codes & 7] * scale * (1 - 2 * (codes >> 3))


def exact(w, f, rope):
    """The turned latents [T, 512] and index keys [T, 128] in FP64; and ratio 2's values and scores."""
    x, extra = f.x.double(), None
    z = x @ w.values.double().t()
    if w.ratio == 2:
        s = x @ w.scores.double().t()
        extra = z, s
        inner = torch.arange(f.rows, device="cuda") > f.first[f.request.long()]
        old = w.state.partial[f.slot[f.request.long()].long()].double()
        before = torch.where(inner[:, None], z.roll(1, 0), old[:, 0])
        weight = torch.where(inner[:, None], s.roll(1, 0), old[:, 1])
        share = torch.softmax(torch.stack((weight, s)), 0)
        z = share[0] * before + share[1] * z
    normed = lambda v, by, eps: v / (v.square().mean(1, keepdim=True) + eps).sqrt() * by.double()
    latent = normed(z, w.norm, EPS if w.ratio == 1 else w.state.eps)
    start = (f.positions - (w.ratio - 1)).clamp(min=0)
    key = torch.nn.functional.pad(normed(latent @ w.key.double().t(), w.key_norm, EPS), (384, 0))
    return roped(latent, start, rope), roped(key, start, rope)[:, 384:], extra


FRAMES = {1: ([1], [127]), 6: ([6], [16_379]), 8: ([5, 3], [0, 64]), 13: ([6, 1, 6], [99_999, 70_000, 126]),
          24: ([6] * 4, [1, 2, 640, 16_383]), 40: ([6, 6, 6, 6, 6, 5, 5], [5, 60, 63, 100, 1000, 40_000, 65_535]),
          64: ([1] * 64, list(range(3, 67)))}


@pytest.mark.parametrize("ratio", [1, 2])
def test_rows_are_at_least_as_accurate_as_the_separate_launches(ratio):
    (call, w), rope = layer(ratio), table()
    totals, wrong, same = torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.long), torch.zeros(3)
    for rows, (counts, starts) in FRAMES.items():
        for seed in range(3):
            starts_now = [s + seed * (ratio == 2) for s in starts]
            f, latch = frame(counts, starts_now, rows + seed), status()
            if ratio == 2:
                for r, slot in enumerate(f.slot.tolist()):
                    w.state.committed[slot] = starts_now[r]
            mine, theirs = cache(f, ratio), cache(f, ratio)
            projected = torch.empty(2, rows, 512, device="cuda") if ratio == 2 else None
            distinct = len(counts) <= SLOTS
            if ratio == 2 and not distinct:
                f.slot.fill_(SLOTS)                     # the scratch slot: read, never checked or written
            one(call, w, f, rope, mine, latch, projected=projected)
            values, scores = separate(w, f, rope, theirs, latch)
            turned, key, extra = exact(w, f, rope)
            assert latch.tolist() == [0, -2]
            if ratio == 2:
                for i, former in enumerate((values, scores)):
                    assert off(projected[i], extra[i]) <= 1.5 * off(former, extra[i]) + 1e-13
            ends, latents, keys = stored(f, ratio, mine)
            _, former_latents, former_keys = stored(f, ratio, theirs)
            if not len(ends):
                assert torch.equal(mine, theirs)
                continue
            want = basis(turned[ends])
            totals[0] += len(ends) * off(decoded(latents), want)
            totals[1] += len(ends) * off(decoded(former_latents), want)
            value, distance, _scale = fp4(key[ends])
            clear = distance > 5e-3
            miss = key_values(keys) != value
            wrong += torch.tensor([miss.sum(), (key_values(former_keys) != value).sum()])
            assert (miss & clear).float().mean() < 1e-3         # a group whose scale is a tie
            same += torch.tensor([(latents == former_latents).float().mean(1).sum(), (keys == former_keys).float().mean(1).sum(),
                                  len(ends)])
            assert ((mine != 0xA5) & (theirs == 0xA5)).float().mean() < 0.01
    print(f"ratio {ratio}: latents {totals[0] ** 0.5:.6f} (separate {totals[1] ** 0.5:.6f}); keys off the exact level "
          f"{wrong[0]} (separate {wrong[1]})")
    assert (same[:2] / same[2] > 0.97).all()
    assert totals[0] <= totals[1] * (1 + 1e-3) and wrong[0] <= wrong[1] + 2 * wrong[1].double().sqrt()


@pytest.mark.parametrize("ratio", [1, 2])
def test_only_complete_live_groups_with_a_page_are_written(ratio):
    (call, w), rope, latch = layer(ratio, 1), table(), status()
    f = frame([6, 6, 1, 1, 6], [58, 0, 8, 9, 126], 2)
    if ratio == 2:
        w.state.committed[:5] = torch.tensor([58, 0, 8, 9, 126])
    whole = cache(f, ratio)
    one(call, w, f, rope, whole, latch)
    f.valid[3], f.table[4, 126 // PAGE] = False, -1
    some = cache(f, ratio)
    one(call, w, f, rope, some, latch)
    expected, changed = whole.clone(), torch.zeros_like(whole, dtype=torch.bool)
    _, _, latent, key = layout(ratio).regions[LAYER]
    alive = []
    for t, (r, p) in enumerate(zip(f.request.tolist(), f.positions.tolist())):
        if (p + 1) % ratio == 0:
            page, at = int(f.table[r, p // PAGE]), p % PAGE // ratio
            if t != 3 and page >= 0:
                alive.append(t)
                changed[page, latent + at * 272:latent + (at + 1) * 272] = True
                changed[page, key + at * 68:key + (at + 1) * 68] = True
    expected[~changed] = 0xA5
    assert alive and torch.equal(some, expected) and latch.tolist() == [0, -2]


@pytest.mark.parametrize("ratio", [1, 2])
def test_a_request_does_not_depend_on_its_batch(ratio):
    (call, w), rope, latch = layer(ratio, 2), table(), status()
    counts, starts = [6, 5, 6, 3, 6, 6], [7, 70_000, 16_380, 64, 0, 129]
    f = frame(counts, starts, 3)
    if ratio == 2:
        w.state.committed[:6] = torch.tensor(starts)
    whole = cache(f, ratio)
    one(call, w, f, rope, whole, latch)
    ends, latents, keys = stored(f, ratio, whole)
    for r, (count, start) in enumerate(zip(counts, starts)):
        g, cut = frame([count], [start], 0, [r]), slice(int(f.first[r]), int(f.first[r + 1]))
        g.x = f.x[cut].clone()
        alone = cache(g, ratio)
        one(call, w, g, rope, alone, latch)
        mine = (ends >= cut.start) & (ends < cut.stop)
        _, latent, key = stored(g, ratio, alone)
        assert torch.equal(latent, latents[mine]) and torch.equal(key, keys[mine])


@pytest.mark.parametrize("counts,starts", [([6, 1, 5, 6], [0, 9, 14, 1001]), ([1] * 6, [0, 1, 2, 3, 700, 16_384])])
def test_state_after_a_frame_is_the_state_kernels(counts, starts):
    """The kept rows of a verify frame and the committed ones, bit for bit those of mu_state's kernels on the same values."""
    (call, w), rope, latch = layer(2, 4), table(), status()
    f = frame(counts, starts, 5, [4, 0, SLOTS, 2, 1, 3][:len(counts)])
    w.state.committed[f.slot.long()] = torch.tensor(starts, device="cuda")
    state, projected = w.state, torch.empty(2, f.rows, 512, device="cuda")
    fresh = lambda: (torch.full((SLOTS + 1, KEPT, 2, 512), 7.0, device="cuda"),
                     torch.full((SLOTS + 1, KEPT), 7, dtype=torch.int64, device="cuda"))
    kept, want = fresh(), fresh()
    before = state.partial.clone(), state.committed.clone()
    pages = cache(f, 2)
    one(call, w, f, rope, pages, latch, projected=projected, kept=kept)
    assert torch.equal(state.partial, before[0]) and torch.equal(state.committed, before[1])
    mu_state._mu_c2_candidates[(f.requests, KEPT)](
        projected[0], projected[1], f.positions, f.first, f.slot, f.request, state.partial, *want, S=SLOTS, J=KEPT, D=512, BLOCK=512)
    assert torch.equal(kept[0], want[0]) and torch.equal(kept[1], want[1])
    if max(counts) == 1:
        again = cache(f, 2)
        one(call, w, f, rope, again, latch, commit=True)
        mine = state.partial.clone(), state.committed.clone()
        state.partial.copy_(before[0]), state.committed.copy_(before[1])
        state.commit_all(*projected, f.positions, f.first, f.slot, f.requests, f.request)
        assert torch.equal(mine[0], state.partial) and torch.equal(mine[1], state.committed) and torch.equal(again, pages)
    assert latch.tolist() == [0, -2] and state.err.item() == 0


def test_padding_rows_store_nothing():
    (call, w), rope, latch = layer(2, 6), table(), status()
    f = frame([1] * 4, [3, 5, 7, 9], 6, [0, 1, SLOTS, SLOTS])
    w.state.committed[:2] = torch.tensor([3, 5])
    f.request[2:], f.valid[2:], f.x[3] = -1, False, float("nan")
    pages, before = cache(f, 2), w.state.partial.clone()
    one(call, w, f, rope, pages, latch, commit=True)
    ends, latents, keys = stored(f, 2, pages)
    assert (latents[2:] == 0xA5).all() and (keys[2:] == 0xA5).all() and not (latents[:2] == 0xA5).all()
    assert torch.equal(w.state.partial[2:], before[2:]) and not w.state.partial[:2].any()
    assert w.state.committed.tolist() == [4, 6] + [0] * (SLOTS - 1) and latch.tolist() == [0, -2]


@pytest.mark.parametrize("ratio", [1, 2])
def test_graph_replays_go_on_from_the_slots(ratio):
    (call, w), rope, latch = layer(ratio, 7), table(), status()
    starts = [0, 5, 130]
    f = frame([1] * 3, starts, 8)
    f.table = torch.arange(3 * 8, dtype=torch.int32, device="cuda").view(3, 8)
    f.pages = 24
    if ratio == 2:
        w.state.committed[:3] = torch.tensor(starts)
        twin = mu_state.MuC2State(w.norm, slots=SLOTS)
        twin.partial.copy_(w.state.partial), twin.committed.copy_(w.state.committed)
    pages, eager = cache(f, ratio), cache(f, ratio)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        one(call, w, f, rope, pages, latch, **(dict(commit=True) if ratio == 2 else {}))
    if ratio == 2:
        other = ds41_compress.CompressRows(w.values, w.norm, w.key, w.key_norm, EPS, dense.Scratch("cuda", 0), scores=w.scores,
                                           shifts=w.shifts, state=twin)
    for step in range(12):
        f.x.copy_(frame([1] * 3, starts, 50 + step).x)
        f.positions.copy_(torch.tensor(starts) + step)
        graph.replay()
        one(call if ratio == 1 else other, w, f, rope, eager, latch, **(dict(commit=True) if ratio == 2 else {}))
    assert torch.equal(pages, eager) and latch.tolist() == [0, -2] and (pages != 0xA5).any()
    if ratio == 2:
        assert torch.equal(w.state.partial, twin.partial) and w.state.committed[:3].tolist() == [12, 17, 142]


def bench(path):
    """us per call in CUDA graphs of 16 layers' weights (no call finds its own in L2): the separate launches with the frame's
    candidate rows, one launch."""
    calls, rope, found, scratch = 16, table(), [], dense.Scratch("cuda", 0)
    for ratio in (2, 1):
        layers = [layer(ratio, i, scratch) for i in range(calls)]
        for counts in ([1], [1] * 4, [6], [6] * 2, [6] * 4, [6] * 6, [5] * 8, [4] * 12, [1] * 32, [1] * 64):
            f, latch = frame(counts, [1000 + 97 * r for r in range(len(counts))], 1, [SLOTS] * len(counts)), status()
            pages, row = cache(f, ratio), {"ratio": ratio, "rows": f.rows, "requests": len(counts)}
            kept = (torch.empty(SLOTS + 1, KEPT, 2, 512, device="cuda"), torch.empty(SLOTS + 1, KEPT, dtype=torch.int64, device="cuda"))

            def apart(i):
                w = layers[i][1]
                values, scores = separate(w, f, rope, pages, latch)
                if ratio == 2:
                    mu_state._mu_c2_candidates[(f.requests, KEPT)](
                        values, scores, f.positions, f.first, f.slot, f.request, w.state.partial, *kept, S=SLOTS, J=KEPT, D=512,
                        BLOCK=512)
            more = dict(kept=kept) if ratio == 2 else {}
            for name, fn in (("separate", apart), ("one", lambda i: one(*layers[i], f, rope, pages, latch, **more))):
                for i in range(2):
                    fn(i)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for i in range(calls):
                        fn(i)
                times = []
                for _ in range(11):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    graph.replay()
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b) * 1e3 / calls)
                row[name] = round(statistics.median(times), 2)
            print(json.dumps(row), flush=True)
            found.append(row)
        del layers
    with open(path, "w") as out:
        json.dump({"device": torch.cuda.get_device_name(), "us": found}, out, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
