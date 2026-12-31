"""ds41_round (the launches between the forwards of two DSpark verify frames) against the host's rules: a frame's packet
against torch and exact_sampling's keyed noise, the acceptance against plain Python, the commit against mu_state's kernels and
a plain restore of the window rings. ``python test_ds41_round.py OUTPUT.json`` times the three."""

import json
import math
import random
import statistics
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from providerone.cuda.sm70 import ds41_round
from providerone.cuda.tp_rows import compact_packet
from providerone.engine.exact_sampling import uniform

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
WIDTH, WORLD = 16_160, 8
bits = lambda x: struct.unpack("<q", struct.pack("<d", x))[0]
ints = lambda v, kind=torch.int64: torch.tensor(v, dtype=kind, device="cuda")


def split(rng, lanes, block, rows):
    counts = [1] * lanes
    while sum(counts) < rows:
        i = rng.randrange(lanes)
        counts[i] += counts[i] < block
    return counts


def frame(counts, block, seed, rank=3, temperatures=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, lanes, rng = sum(counts), len(counts), random.Random(seed)
    f = SimpleNamespace(rows=rows, lanes=lanes, block=block, first_id=rank * WIDTH, counts=counts, rank=rank)
    f.logits = 6 * torch.randn(rows, WIDTH, generator=g, device="cuda").half().float()       # FP16 values: ties occur
    f.first = ints([sum(counts[:i]) for i in range(lanes + 1)], torch.int32)
    f.token_req = ints([i for i, n in enumerate(counts) for _ in range(n)], torch.int32)
    f.positions = ints([1000 * i + j for i, n in enumerate(counts) for j in range(n)])
    f.temperatures = temperatures or [rng.choice((0.0, 1.0, 0.7, 1e-6, 3.0)) for _ in counts]
    f.seeds = [rng.randrange(-(1 << 63), 1 << 63) for _ in counts]
    f.noise = ints([f.seeds, [bits(1 / t if t else 0.0) for t in f.temperatures]])
    f.status = [ints([0], torch.int32) for _ in range(4)]
    f.row_of = [int(f.first[i]) + min(j, n - 1) for i, n in enumerate(counts) for j in range(block)]
    f.out = torch.full((ds41_round.packet_words(lanes * block),), 7.0, device="cuda")
    return f


def finish(call, f):
    return call(f.logits, f.token_req, f.first, f.positions, f.noise, f.status, f.out, block=f.block, first_id=f.first_id)


def check(f, out):
    n = f.lanes * f.block
    want = compact_packet(f.logits.cpu(), 0)[f.row_of]
    want[:, 1] += f.first_id
    assert torch.equal(out[:n * 3].view(n, 3).cpu().nan_to_num(nan=123.0), want.nan_to_num(nan=123.0))
    drawn = out[(n + 1) * 3:].view(n, 3).cpu()
    scores = drawn[:, :2].contiguous().numpy().tobytes()
    scores, logits = np.frombuffer(scores, dtype=np.float64), f.logits.double().cpu().numpy()
    ids = np.arange(f.first_id, f.first_id + WIDTH)
    for i, row in enumerate(f.row_of):
        lane = i // f.block
        inverse = 1 / f.temperatures[lane] if f.temperatures[lane] else 0.0
        if not inverse:
            assert scores[i] == -math.inf and drawn[i, 2] == 0
            continue
        noisy = logits[row] * inverse - np.log(-np.log(uniform(f.seeds[lane], int(f.positions[row]) + 1, ids)))
        assert int(drawn[i, 2]) == ids[noisy.argmax()], (i, inverse)
        assert scores[i] == noisy.max() or abs(scores[i] - noisy.max()) <= 1e-12 * max(1, abs(noisy.max()))


@pytest.mark.parametrize("lanes,block,rows", [(1, 6, 6), (1, 6, 2), (1, 32, 32), (3, 6, 11), (4, 6, 24), (4, 21, 24), (12, 6, 48), (16, 5, 80)])
def test_packet_holds_each_rows_maximum_and_keyed_draw(lanes, block, rows):
    rng, call = random.Random(rows), ds41_round.Finish(rows, "cuda")
    for seed in range(4):
        f = frame(split(rng, lanes, block, rows), block, seed, rank=seed * 2)
        if seed == 1:       # ties of the maximum, signed zeros, and every kind of value a row may hold
            f.logits[0].clamp_(max=0.0)
            f.logits[0, 5000:5010] *= -0.0
            f.logits[-1] = float("-inf")
        if seed == 2:
            f.logits[0, [15_000, 700]] = float("nan")
            f.logits[-1, 9] = float("inf")
            f.status = [ints([w], torch.int32) for w in (4, 0, 2, 6)]
        out = finish(call, f)
        if seed == 2:
            assert out[(lanes * block) * 3:][:3].tolist() == [3.0, 4.0, 6.0]
            f.temperatures = [0.0] * lanes      # draws over such values are never read
            finish(call, SimpleNamespace(**{**vars(f), "noise": torch.zeros_like(f.noise)}))
        else:
            assert out[(lanes * block) * 3:][:3].tolist() == [0.0, 0.0, 0.0]
        check(f, out)
    assert not call.arrived.any()


@pytest.mark.parametrize("counts,block", [([6], 6), ([2, 6, 1], 6), ([16], 16), ([5] * 16, 5)])
def test_a_masked_row_is_chosen_from_its_allowed_tokens(counts, block):
    """The packet of a frame prepared for more rows, again under masks: the rows a mask names lose every other token, in the
    logits as well, and the rest of the packet is that of the frame alone."""
    rng = random.Random(len(counts) * block)
    most = len(counts) * block
    call = ds41_round.Finish(most, "cuda")
    for seed in range(4):
        f = frame(counts, block, seed, rank=seed * 2, temperatures=[1.0, 0.0, 0.7][:len(counts)] if len(counts) < 4 else None)
        filler = frame([block] * len(counts), block, 99)            # the rows past the frame's: whatever ran before
        logits = torch.cat((f.logits, filler.logits[f.rows:]))
        token_req = torch.cat((f.token_req, filler.token_req[f.rows:]))
        positions = torch.cat((f.positions, filler.positions[f.rows:]))
        untouched = logits[f.rows:].clone()
        which, masks, keep = [-1] * most, [], torch.ones(f.rows, WIDTH, dtype=torch.bool, device="cuda")
        for lane, count in enumerate(counts):
            for j in range(count):
                if rng.random() < 0.7:
                    allowed = torch.rand(WIDTH, device="cuda") < rng.choice((0.5, 0.001, 0.0))
                    allowed[rng.randrange(WIDTH)] = True
                    which[lane * block + j] = len(masks)
                    masks.append(np.packbits(allowed.cpu().numpy(), bitorder="little").view(np.int32))
                    keep[int(f.first[lane]) + j] = allowed
        if seed == 3:           # a broken value under a mask is no error of the row's
            row = next((r for r in range(f.rows) if not keep[r].all()), None)
            if row is not None:
                logits[row, (~keep[row]).nonzero()[0]] = float("nan")
        words = torch.from_numpy(np.concatenate((np.array(which, dtype=np.int32), *masks))).cuda()
        f.logits = f.logits.masked_fill(~keep, float("-inf"))
        call(logits, token_req, f.first, positions, f.noise, f.status, f.out, block=block, first_id=f.first_id, masks=words)
        assert torch.equal(logits[:f.rows], f.logits) and torch.equal(logits[f.rows:], untouched)
        check(f, f.out)
    assert not call.arrived.any()


def test_packets_replay_in_a_graph():
    call, f = ds41_round.Finish(24, "cuda"), frame([6, 6, 6, 6], 6, 1)
    finish(call, f)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        finish(call, f)
    for seed in range(5):
        fresh = frame([6, 6, 6, 6], 6, 10 + seed, temperatures=[1.0, 0.0, 0.5, 2.0])
        f.logits.copy_(fresh.logits), f.noise.copy_(fresh.noise)
        f.seeds, f.temperatures = fresh.seeds, fresh.temperatures
        graph.replay()
        check(f, f.out)


def test_acceptance_matches_the_host_rule():
    from tests.test_ds41_verify_graph import _host_acceptance, coded_block

    rng, native = random.Random(7), ds41_round.extension()
    special = (float("nan"), float("inf"), float("-inf"))
    for trial in range(600):
        bucket, block = rng.choice(((3, 4), (1, 6), (3, 2), (16, 16), (12, 6), (1, 32), (8, 32), (4, 21)))
        n, rows = rng.randint(1, bucket), bucket * block
        compact = [[[float(rng.choice((0, 1, 2, 3))), float(rng.randrange(12)), float(rng.random() < 0.02)]
                    for _ in range(rows + 1)] for _ in range(WORLD)]
        for _ in range(rng.choice((0, 0, 1, 2))):
            compact[rng.randrange(WORLD)][rng.randrange(n * block)][0] = rng.choice(special)
        draws = [[(rng.choice((-1e9, 0.25, 0.5 + 1e-15, 0.5, 2.0)), float(rng.randrange(12))) for _ in range(rows)]
                 for _ in range(WORLD)]
        packets = torch.tensor([[*(v for row in compact[r] for v in row), *(v for _, t in draws[r] for v in (0.0, 0.0, t))]
                                for r in range(WORLD)], dtype=torch.float32)
        words = np.array([[s for s, _ in draws[r]] for r in range(WORLD)], dtype=np.float64).tobytes()
        packets[:, (rows + 1) * 3:].view(WORLD, rows, 3)[:, :, :2] = torch.frombuffer(bytearray(words), dtype=torch.float32).view(
            WORLD, rows, 2)
        eos = rng.sample(range(12), rng.choice((0, 1, 2, 3)))
        stops, rooms = [rng.randrange(1 << len(eos)) for _ in range(n)], [rng.choice((0, 1, 2, 3, 5, 9, 40)) for _ in range(n)]
        kinds, picks, sampled, drawn = [rng.choice(("greedy", "frame", "drawn")) for _ in range(n)], [], {}, []
        for i, kind in enumerate(kinds):
            picks.append({"greedy": -1, "frame": ds41_round.FRAME_DRAW, "drawn": len(drawn) // block}[kind])
            if kind == "frame":
                best = [max(range(WORLD), key=lambda r, at=i * block + j: draws[r][at][0]) for j in range(block)]     # first maximum
                sampled[i] = [int(draws[r][i * block + j][1]) for j, r in enumerate(best)]
            if kind == "drawn":
                sampled[i] = [rng.randrange(12) for _ in range(block)]
                drawn += sampled[i]
        argmax = torch.tensor(compact)[:, :, 0].nan_to_num(nan=float("inf")).argmax(0).tolist()
        follow = [[int(compact[argmax[i * block + j]][i * block + j][1]) for j in range(block)] for i in range(bucket)]
        drafts = [[(sampled.get(i) or follow[i])[j] if rng.random() < 0.8 else rng.randrange(12) for j in range(block - 1)]
                  for i in range(bucket)]
        for row in drafts:
            cut = rng.randint(0, 3 * block)
            row[cut:] = [-1] * len(row[cut:])
        for i, kind in enumerate(kinds):        # some lanes' draws are a block's (ds41_reject): the best rank's token is coded
            if kind == "frame" and rng.random() < 0.5:
                coded, sampled[i] = coded_block(rng, drafts[i], sampled[i])
                for j, token in enumerate(coded):
                    at = i * block + j
                    best = max(range(WORLD), key=lambda r: draws[r][at][0])
                    packets[best, (rows + 1 + at) * 3 + 2] = token
        staged = [[rng.randrange(100) for _ in range(bucket)] for _ in range(8)]
        now, counts, flag = ints(staged), torch.empty(n, dtype=torch.int64, device="cuda"), rng.choice((-1, 7))
        native.accept(packets.cuda(), ints(drafts), ints(drawn) if drawn else None, now, counts, rooms, picks, stops, eos, flag, 2)
        want, want_staged = _host_acceptance(compact, drafts, sampled, rooms, stops, eos, staged, block)
        if flag == 7:
            want_staged[7][0] = 2
        assert counts.tolist() == want, trial
        assert now.tolist() == want_staged, trial


def speculation(slots=5, layers=7, max_rows=8, words=132, seed=0):
    """A stand-in for speculation.Speculation's tensors: random kept rows and rings."""
    from providerone.families.deepseek_v4.cuda.kernels import mu_state

    g = torch.Generator(device="cuda").manual_seed(seed)
    normal = lambda *s: torch.randn(*s, generator=g, device="cuda")
    whole = lambda *s: torch.randint(-(1 << 31), 1 << 31, s, generator=g, device="cuda", dtype=torch.int64).to(torch.int32)
    s = SimpleNamespace(slots=slots, layers=layers, rows=max_rows, words=words)
    hashes = SimpleNamespace(history=torch.randint(0, 99, (slots + 1, 4), generator=g, device="cuda"),
                             err=ints([0], torch.int32))
    states = [mu_state.MuC2State(torch.ones(512, device="cuda"), slots=slots) for _ in range(3)]
    s.kept = mu_state.MuSpeculation(hashes, states, slots=slots, max_inputs=max_rows)
    s.kept.history.random_(0, 1000, generator=g)
    for state, partial, position in zip(states, s.kept.partials, s.kept.positions):
        state.partial.copy_(normal(slots + 1, 2, 512)), partial.normal_(generator=g), position.random_(0, 1000, generator=g)
    s.rings = [whole(slots + 1, 128, words) for _ in range(layers)]
    s.backup = whole(layers, slots + 1, max_rows, words)
    first = torch.randint(0, 5000, (slots + 1, 1), device="cuda", generator=g)
    s.saved = first + torch.arange(max_rows, device="cuda")         # a block's rows are consecutive: no two share a ring row
    s.addresses = ints([ring.data_ptr() for ring in s.rings])
    return s


def commit(s, slots, counts, frame=None):
    k = s.kept
    ds41_round.extension().commit(
        slots, counts, frame, (k.hash_state.history, k.history, k.cand_n, k.hash_state.err),
        [(c.partial, c.committed, p, at, c.err) for c, p, at in zip(k.c2_states, k.partials, k.positions)],
        (s.addresses, s.backup, s.saved, 128))


@pytest.mark.parametrize("words", [132, 256])
def test_commit_is_the_state_kernels_and_restores_rejected_ring_rows(words):
    rng = random.Random(words)
    for trial in range(40):
        s = speculation(words=words, seed=trial)
        lanes = rng.choice((1, 2, 5, 6))
        slots = rng.sample(range(5), min(lanes, 5)) + [5] * (lanes - 5)         # 5: the scratch slot
        kept = [rng.choice((0, 1, 2, 5, 8, 9, 12)) if trial % 4 == 3 else rng.randint(1, 8) for _ in range(6)]
        s.kept.cand_n.copy_(ints(kept))
        counts = [rng.choice((-1, 0, 1, kept[slot], max(kept[slot] - 1, 0), kept[slot] + (trial % 4 == 3))) for slot in slots]
        for _ in range(3):
            s.saved[rng.randrange(6), rng.randrange(8)] = -1
        k = s.kept
        live = [k.hash_state.history, k.hash_state.err, *(t for c in k.c2_states for t in (c.partial, c.committed, c.err))]
        before, rings = [t.clone() for t in live], [ring.clone() for ring in s.rings]
        k.commit(ints(slots, torch.int32), ints(counts), lanes)
        want = [t.clone() for t in live]
        for t, old in zip(live, before):
            t.copy_(old)
        for slot, count in zip(slots, counts):
            for j in range(max(count, 0), kept[slot]):
                position = int(s.saved[slot, j]) if j < 8 else -1
                if slot < 5 and count >= 0 and kept[slot] <= 8 and position >= 0:
                    for layer, ring in enumerate(rings):
                        ring[slot, position % 128] = s.backup[layer, slot, j]
        requests, following = torch.full((lanes + 3,), 77, dtype=torch.int32, device="cuda"), [(3 * i + trial) % 6 for i in range(lanes)]
        width = rng.choice((1, 700, 2048, 5000))
        pages = torch.randint(-1, 1 << 30, (6, width), dtype=torch.int32, device="cuda")
        tables = torch.full((lanes, width), -7, dtype=torch.int32, device="cuda")
        commit(s, ints(slots), ints(counts), (ints(following), requests[:lanes], pages, tables) if trial % 2 else None)
        assert all(torch.equal(a, b) for a, b in zip(live, want)), trial
        assert all(torch.equal(a, b) for a, b in zip(s.rings, rings)), trial
        assert requests.tolist() == (following + [77] * 3 if trial % 2 else [77] * (lanes + 3))
        assert torch.equal(tables, pages[following]) if trial % 2 else (tables == -7).all()


def timed(fn, calls=16):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    times = []
    for _ in range(11):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(), graph.replay(), b.record(), b.synchronize()
        times.append(a.elapsed_time(b) * 1e3 / calls)
    return round(statistics.median(times), 2)


def bench(path):
    found = []
    for lanes in (1, 2, 4, 8, 12):
        block, rows = 6, min(lanes * 6, 48)
        f = frame(split(random.Random(1), lanes, block, rows), block, 1, temperatures=[1.0] * lanes)
        call, s = ds41_round.Finish(rows, "cuda"), speculation(slots=16, layers=40, seed=1)
        s.kept.cand_n.fill_(6)
        slots, counts = ints(list(range(lanes))), ints([3] * lanes)
        pages = torch.zeros(17, 512, dtype=torch.int32, device="cuda")
        following = slots, torch.empty(lanes, dtype=torch.int32, device="cuda"), pages, pages[:lanes].clone()
        packets = torch.zeros(WORLD, ds41_round.packet_words(lanes * block), device="cuda")
        staged, out = torch.zeros(8, lanes, dtype=torch.int64, device="cuda"), torch.empty(lanes, dtype=torch.int64, device="cuda")
        drafts, accept = torch.zeros(lanes, block - 1, dtype=torch.int64, device="cuda"), ds41_round.extension().accept
        row = {"lanes": lanes, "rows": rows, "finish": timed(lambda: finish(call, f)), "commit": timed(lambda: commit(s, slots, counts, following)),
               "accept": timed(lambda: accept(packets, drafts, None, staged, out, [99] * lanes, [-2] * lanes, [1] * lanes, [1], 7, 0))}
        print(json.dumps(row), flush=True)
        found.append(row)
    with open(path, "w") as out:
        json.dump({"device": torch.cuda.get_device_name(), "us": found}, out, indent=1)


if __name__ == "__main__":
    bench(sys.argv[1])
