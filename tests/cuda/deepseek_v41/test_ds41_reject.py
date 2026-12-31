"""ds41_reject (rejection sampling of DSpark's drafts) against its law: eight ranks' launches run one after another on one
GPU, each over its shard, with their terms gathered by hand. A tested row's draw must follow the target's softmax p whatever
the drafter's q, and equal the draft with chance sum(min(p, q)); every other row keeps ``ds41_round``'s keyed draw. A lane
verified as a block follows the target jointly, and its packet is what the rule gives in plain FP64 numpy."""

import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from providerone.cuda.sm70 import ds41_reject, ds41_round

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
WIDTH, WORLD, HEAD = 16_160, 8, 5
bits = lambda x: struct.unpack("<q", struct.pack("<d", x))[0]
dev = lambda v, kind=torch.int64: torch.tensor(v, dtype=kind, device="cuda")


def laws(kind, live, rng):
    """Logits of the ``live`` token ids of a target and a drafter; every other token is out of reach."""
    n = len(live)
    p = rng.normal(0, 1.5, n)
    q = {"near": p + rng.normal(0, 0.4, n), "far": rng.normal(0, 1.5, n), "same": p,
         "apart": np.where(np.arange(n) % 2, p, -200.0)}[kind]
    if kind == "apart":
        p = np.where(np.arange(n) % 2, -200.0, p)
    return p, q


@pytest.mark.parametrize("kind,temperature", [("near", 1.0), ("far", 1.0), ("same", 1.0), ("apart", 1.0), ("near", 0.6)])
def test_tested_rows_follow_the_target_and_keep_the_most_drafts(kind, temperature):
    lanes, block, rounds = 16, 6, 250
    rng = np.random.default_rng(len(kind) + int(10 * temperature))
    live = np.sort(rng.choice(WIDTH * WORLD, 12, replace=False))
    p_logits, q_scores = laws(kind, live, rng)
    softmax = lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    p, q = softmax(p_logits / temperature), softmax(q_scores)
    rows = lanes * block
    shards = []
    for r in range(WORLD):
        logits = torch.full((rows, WIDTH), -200.0, device="cuda")
        scores = torch.full((lanes * HEAD, WIDTH), -200.0, device="cuda")
        for token, a, b in zip(live, p_logits, q_scores):
            if token // WIDTH == r:
                logits[:, token % WIDTH], scores[:, token % WIDTH] = float(a), float(b)
        shards.append((logits, scores))
    first = dev([i * block for i in range(lanes + 1)], torch.int32)
    token_req = dev([i for i in range(lanes) for _ in range(block)], torch.int32)
    status = [dev([0], torch.int32) for _ in range(4)]
    flags = dev([1] * (lanes - 1) + [0])                    # the last lane is not tested
    finish, keep = ds41_round.Finish(rows, "cuda"), ds41_reject.Reject(rows, SimpleNamespace(world=WORLD), "cuda")
    native, seen, kept, tested = ds41_reject.extension(), np.zeros(12), 0, 0
    index = {int(t): i for i, t in enumerate(live)}
    for n in range(rounds):
        positions = dev([10_000 * n + 100 * i + j for i in range(lanes) for j in range(block)])
        noise = dev([[int(s) for s in rng.integers(-(1 << 62), 1 << 62, lanes)], [bits(1 / temperature)] * lanes])
        drafts = rng.choice(live, (lanes, block - 1), p=q)
        drafts[0, 3:] = -1                                  # not verified: keyed rows
        frame = token_req, first, positions, noise, flags, dev(drafts.tolist())
        packets, terms = [], []
        for r, (logits, scores) in enumerate(shards):
            packet = torch.zeros(ds41_round.packet_words(rows), device="cuda")
            finish(logits, token_req, first, positions, noise, status, packet, block=block, first_id=r * WIDTH)
            own = torch.zeros((rows, 4), dtype=torch.float64, device="cuda")
            native.terms(logits, scores, frame, keep.found, keep.arrived, r * WIDTH, own)
            packets.append(packet)
            terms.append(own)
        keyed, every = draws(packets, rows), torch.stack(terms)
        for r, (logits, scores) in enumerate(shards):
            native.draw(logits, scores, frame, keep.found, keep.arrived, r * WIDTH, every, packets[r])
        after = draws(packets, rows)
        for i in range(lanes):
            for j in range(block):
                at = i * block + j
                if i == lanes - 1 or j == block - 1 or drafts[i, j] < 0:
                    assert after[at] == keyed[at]
                else:
                    seen[index[int(after[at])]] += 1
                    kept, tested = kept + (after[at] == drafts[i, j]), tested + 1
    assert not keep.arrived.any()
    want = p * tested
    use = want > 1
    chi = ((seen - want)[use] ** 2 / want[use]).sum()
    assert chi < 45, (chi, seen, want)                      # 11 degrees of freedom: chance 5e-6
    assert seen[~use].sum() <= 25
    best = np.minimum(p, q).sum()
    assert abs(kept / tested - best) < 5 * math.sqrt(max(best * (1 - best), 1e-4) / tested), (kept / tested, best)
    print(f"{kind} T{temperature}: kept {kept / tested:.4f}, possible {best:.4f}, chi2 {chi:.1f} of {tested} rows")


def draws(packets, rows):
    drawn = np.stack([x.cpu().numpy() for x in packets])[:, (rows + 1) * 3:].reshape(len(packets), rows, 3)
    score = np.ascontiguousarray(drawn[:, :, :2]).view(np.float64)[:, :, 0]
    return drawn[score.argmax(0), np.arange(rows), 2].astype(np.int64)


def staged_frame(anchors, positions, slots, flags):
    """The staged rows that the layout reads: the first three, and the lanes' flags in row 8."""
    unread = [[0] * len(anchors)] * 5
    return dev([anchors, positions, slots, *unread, flags])


@pytest.mark.parametrize("flagged", ["all", "one", "none"])
@pytest.mark.parametrize("lanes,sizes,price", [(2, (8, 12), .26), (3, (8, 14, 16), .24), (5, (16, 24), .32)])
def test_the_row_count_is_chosen_step_by_step_where_a_lane_is_tested(lanes, sizes, price, flagged):
    """``tests/test_ds41_row_choice.py`` has the law of this choice, and runs the launch on the CPU."""
    from providerone.families.deepseek_v4.cuda.dspark_graph import chosen_size, shared_rows, stepwise_size

    seen = set()

    g = torch.Generator().manual_seed(lanes)
    for _ in range(200):
        real, steady = (3 * torch.randn(lanes, HEAD, generator=g) + 1 for _ in range(2))
        flags = {"all": [2] * lanes, "one": [0] * (lanes - 1) + [1], "none": [0] * lanes}[flagged]
        staged = staged_frame([7] * lanes, [100 * i for i in range(lanes)], list(range(lanes)), flags)
        frame = tuple(torch.zeros(sizes[-1], dtype=kind, device="cuda") for kind in
                      (torch.int64, torch.int64, torch.bool, torch.int32, torch.int64))
        qsl, row_of = dev([0] * (lanes + 1), torch.int32), dev([0] * lanes * (HEAD + 1))
        kept, ran = dev([[0] * HEAD] * lanes), torch.zeros(len(sizes), dtype=torch.bool, device="cuda")
        drafts = dev([[10 * i + j for j in range(HEAD)] for i in range(lanes)])
        ds41_round.extension().layout(drafts, real.cuda(), None, staged, 99, sizes, price, -1, frame, qsl, row_of, kept, ran,
                                      None, steady.cuda())
        live = torch.ones(lanes, dtype=torch.bool)
        size = (chosen_size(real, live, sizes, price) if flagged == "none" else
                stepwise_size(real, steady, torch.tensor(flags) != 0, live, sizes, price))
        seen.add(size)
        assert ran.tolist() == [i == size for i in range(len(sizes))]
        rows = shared_rows(real, live, sizes[size] - lanes)
        assert (qsl[1:] - qsl[:-1]).tolist() == rows.tolist()
    assert seen == set(range(len(sizes)))


def test_time_of_both_launches_at_a_one_and_a_four_stream_frame():
    for lanes, rows in ((1, 6), (4, 16)):
        counts = [rows // lanes] * lanes
        first = dev([sum(counts[:i]) for i in range(lanes + 1)], torch.int32)
        frame = (dev([i for i, n in enumerate(counts) for _ in range(n)], torch.int32), first, dev(list(range(rows))),
                 dev([[3] * lanes, [bits(1.0)] * lanes]), dev([1] * lanes), dev([[5] * HEAD] * lanes))
        logits, scores = torch.randn(rows, WIDTH, device="cuda"), torch.randn(lanes * HEAD, WIDTH, device="cuda")
        keep = ds41_reject.Reject(rows, SimpleNamespace(world=1), "cuda")
        packet, native = torch.zeros(ds41_round.packet_words(lanes * (HEAD + 1)), device="cuda"), ds41_reject.extension()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for n in range(1100):
            if n == 100:
                begin.record()
            native.terms(logits, scores, frame, keep.found, keep.arrived, 0, keep.terms)
            native.draw(logits, scores, frame, keep.found, keep.arrived, 0, keep.terms[None], packet)
        end.record()
        torch.cuda.synchronize()
        print(f"{lanes} lanes, {rows} rows: {begin.elapsed_time(end):.1f} us")


def test_a_lanes_copies_count_for_the_row_count_once_its_own_drafts_are_all_verified():
    from providerone.families.deepseek_v4.cuda.dspark_graph import COPY_BREAK, COPY_PRICE, shared_rows, stepwise_size

    lanes, sizes, price, depth = 2, (8, 12, 24), 0.28, 15
    g, seen = torch.Generator().manual_seed(1), set()
    drafts = torch.tensor([[10 * i + j for j in range(HEAD)] for i in range(lanes)])
    copies = torch.full((lanes + 1, 1 + depth), -1, dtype=torch.int64)
    copies[0] = torch.tensor([1, *range(HEAD), *range(50, 50 + depth - HEAD)])      # lane 0 is at position 0
    since = torch.tensor([-12] + [0] * lanes)       # twelve repeated tokens before it
    staged = staged_frame([7] * lanes, [0, 100], [0, 1], [1] * lanes)
    live = torch.ones(lanes, dtype=torch.bool)
    for _ in range(200):
        real, steady = (3 * torch.randn(lanes, HEAD, generator=g) + 3 for _ in range(2))
        told = extended_real(copies, staged.cpu(), drafts, real, depth, since, COPY_BREAK)
        frame = tuple(torch.zeros(sizes[-1], dtype=kind, device="cuda") for kind in
                      (torch.int64, torch.int64, torch.bool, torch.int32, torch.int64))
        qsl, row_of = dev([0] * (lanes + 1), torch.int32), dev([0] * lanes * (depth + 1))
        kept, flags = dev([[0] * depth] * lanes), torch.zeros(len(sizes), dtype=torch.bool, device="cuda")
        ds41_round.extension().layout(drafts.cuda(), real.cuda(), (copies.cuda(), since.cuda(), COPY_BREAK, COPY_PRICE), staged, lanes, sizes,
                                      price, -1, frame, qsl, row_of, kept, flags, None, steady.cuda())
        size = stepwise_size(told, steady, live, live, sizes, price)
        assert flags.tolist() == [i == size for i in range(len(sizes))]
        rows = (qsl[1:] - qsl[:-1]).tolist()
        assert rows == shared_rows(told, live, sizes[size] - lanes).tolist()
        seen.add((size, rows[0] > HEAD + 1))
    assert {(0, False), (1, False), (1, True), (2, True)} <= seen


def extended_real(copies, staged, drafts, real, depth, since, breaks):
    more = copies[staged[2], 1 + HEAD:] >= 0
    n = staged[1][:, None] + 1 + torch.arange(HEAD, depth) - since[staged[2]][:, None]
    return torch.cat((real, torch.where(more, (n.float() / breaks - 1).log(), float("-inf"))), 1)


def block_frame(seed, lanes=16, block=6, alike=1.2):
    """A frame of 5 live tokens over all shards, other tokens out of reach: every lane verifies a number of drafts of its own,
    which it draws from the drafter's own softmax, and is flagged ``BLOCK``, ``TOKEN`` or not at all."""
    rng = np.random.default_rng(seed)
    live = np.sort(rng.choice(WIDTH * WORLD, 5, replace=False))
    drafted = [int(rng.integers(0, block)) for _ in range(lanes)]
    first = np.r_[0, np.cumsum([n + 1 for n in drafted])]
    rows, inverse = lanes * block, rng.choice([1.0, 1 / 0.6, 0.5], lanes)
    p = rng.normal(0, 1.5, (rows, 5))
    q = np.zeros((lanes * HEAD, 5))
    drafts = np.full((lanes, block - 1), -1)
    softmax = lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    for i, n in enumerate(drafted):
        for j in range(n):
            q[i * HEAD + j] = p[first[i] + j] * inverse[i] + rng.normal(0, alike, 5)
            drafts[i, j] = rng.choice(live, p=softmax(q[i * HEAD + j]))
    p, q = p.astype(np.float32), q.astype(np.float32)
    token_req = np.zeros(rows, int)
    for i in range(lanes):
        token_req[first[i]:first[i + 1]] = i
    positions = np.zeros(rows, int)
    for i, at in enumerate(rng.integers(0, 1 << 20, lanes)):
        positions[first[i]:first[i + 1]] = at + np.arange(drafted[i] + 1)
    f = SimpleNamespace(live=live, first=first, p=p, q=q, drafts=drafts, inverse=inverse, positions=positions, rows=rows,
                        lanes=lanes, block=block, token_req=token_req, seeds=rng.integers(-(1 << 62), 1 << 62, lanes),
                        flags=np.array([ds41_reject.BLOCK, ds41_reject.BLOCK, ds41_reject.TOKEN, 0])[np.arange(lanes) % 4])
    f.shards = []
    for r in range(WORLD):
        logits, scores = torch.full((rows, WIDTH), -200.0), torch.full((lanes * HEAD, WIDTH), -200.0)
        for k, token in enumerate(live):
            if token // WIDTH == r:
                logits[:, token % WIDTH] = torch.from_numpy(p[:, k])
                scores[:, token % WIDTH] = torch.from_numpy(q[:, k])
        f.shards.append((logits.cuda(), scores.cuda()))
    f.frame = (dev(token_req.tolist(), torch.int32), dev(first.tolist(), torch.int32), dev(positions.tolist()),
               dev([f.seeds.tolist(), [bits(x) for x in inverse]]), dev(f.flags.tolist()), dev(drafts.tolist()))
    return f


def launches(f, finish, keep, status):
    """The eight ranks' packets, one after another; the terms' gather is a stack."""
    native, packets, terms = ds41_reject.extension(), [], []
    token_req, first, positions, noise = f.frame[:4]
    for r, (logits, scores) in enumerate(f.shards):
        packet = torch.zeros(ds41_round.packet_words(f.rows), device="cuda")
        finish(logits, token_req, first, positions, noise, status, packet, block=f.block, first_id=r * WIDTH)
        own = torch.zeros((f.rows, 4), dtype=torch.float64, device="cuda")
        native.terms(logits, scores, f.frame, keep.found, keep.arrived, r * WIDTH, own)
        packets.append(packet), terms.append(own)
    every = torch.stack(terms)
    for r, (logits, scores) in enumerate(f.shards):
        native.draw(logits, scores, f.frame, keep.found, keep.arrived, r * WIDTH, every, packets[r])
    return packets


BLOCK_SALT, U64 = 0x3C79AC492BA7B653, (1 << 64) - 1


def uniforms(seed, position, ids):
    def mix(x):
        x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & U64
        x = (x ^ x >> 27) * 0x94D049BB133111EB & U64
        return x ^ x >> 31
    key = mix(mix((seed & U64) + 0x9E3779B97F4A7C15 & U64) ^ position * 0xD1B54A32D192ED03 & U64)
    return np.array([(mix(key ^ int(i)) >> 12) * 2.0 ** -52 + 2.0 ** -53 for i in ids])


def reference(f, i):
    """(the coded draws of lane ``i``'s block, its w after every draft): the rule in numpy, over the five live tokens."""
    at, n, w, out, ws = f.first[i], f.first[i + 1] - f.first[i] - 1, 1.0, [], [1.0]
    softmax = lambda x: np.exp(x) / np.exp(x).sum()
    for j in range(n + 1):
        mass = w * softmax(f.p[at + j].astype(float) * f.inverse[i])
        if j < n:
            q = softmax(f.q[i * HEAD + j].astype(float))
            mine = int(np.flatnonzero(f.live == f.drafts[i, j])[0])
            following = min(1.0, mass[mine] / q[mine])
            mass = np.maximum(mass - q, 0)
        u = uniforms(int(f.seeds[i]) ^ BLOCK_SALT, int(f.positions[at]) * 16 + j, [*f.live, ds41_reject.BLOCK_TOKEN])
        with np.errstate(divide="ignore"):
            pick = int((np.log([*mass, 1 - w]) - np.log(-np.log(u))).argmax())
        out.append(-1 if pick == 5 else int(f.live[pick]) + ds41_reject.BLOCK_TOKEN)
        if j < n:
            w = following
            ws.append(w)
    return out, ws


def tools(rows):
    return (ds41_round.Finish(rows, "cuda"), ds41_reject.Reject(rows, SimpleNamespace(world=WORLD), "cuda"),
            [dev([0], torch.int32) for _ in range(4)])


def test_a_blocks_packet_is_the_rule_in_plain_numpy():
    own = tools(96)
    for seed in range(40):
        f = block_frame(seed)
        got, off = draws(launches(f, *own), f.rows), SimpleNamespace(**vars(f))
        off.frame = (*f.frame[:4], dev([0] * f.lanes), f.frame[5])
        keyed = draws(launches(off, *own), f.rows)
        for i in range(f.lanes):
            rows = slice(i * f.block, (i + 1) * f.block)
            if f.flags[i] == ds41_reject.BLOCK:
                want = reference(f, i)[0]
                assert got[rows][:len(want)].tolist() == want, (seed, i)
                assert got[rows][len(want):].tolist() == keyed[rows][len(want):].tolist()
            else:
                assert got[rows].max() < ds41_reject.BLOCK_TOKEN and got[rows].min() >= 0
                assert f.flags[i] or got[rows].tolist() == keyed[rows].tolist()
    assert not own[1].arrived.any()


def test_a_block_follows_the_target_and_keeps_what_its_weights_say():
    """Joint law of a block's first two tokens, and P(at least i drafts kept | the drafts) = w_i."""
    own, rounds, block = tools(96), 260, 6
    f = block_frame(5)
    lanes = [i for i in range(f.lanes) if f.first[i + 1] - f.first[i] > 2 and f.flags[i] == ds41_reject.BLOCK]
    softmax = lambda x: np.exp(x) / np.exp(x).sum()
    rng, seen, off, spread = np.random.default_rng(1), {i: np.zeros((5, 5)) for i in lanes}, 0.0, 0.0
    index = {int(t): k for k, t in enumerate(f.live)}
    for _ in range(rounds):
        for i in range(f.lanes):
            for j in range(f.first[i + 1] - f.first[i] - 1):
                f.drafts[i, j] = rng.choice(f.live, p=softmax(f.q[i * HEAD + j].astype(float)))
        f.seeds = rng.integers(-(1 << 62), 1 << 62, f.lanes)
        f.frame = (*f.frame[:3], dev([f.seeds.tolist(), [bits(x) for x in f.inverse]]), f.frame[4], dev(f.drafts.tolist()))
        got = draws(launches(f, *own), f.rows)
        for i in lanes:
            n, at = f.first[i + 1] - f.first[i] - 1, f.first[i]
            tokens, broken = ds41_reject.resolve_block(got[i * block:i * block + n + 1].tolist(), f.drafts[i].tolist())
            assert not broken[0]
            kept = broken.index(True) - 1 if True in broken else n
            w = np.array(reference(f, i)[1][1:])
            off += kept - w.sum()
            law = [softmax(f.p[at + j].astype(float) * f.inverse[i]) for j in range(2)]
            if kept == 0:                                   # the next round's token follows p
                tokens[1] = int(rng.choice(f.live, p=law[1]))
            seen[i][index[tokens[0]], index[tokens[1]]] += 1
            spread += ((2 * np.arange(len(w)) + 1) * w).sum() - w.sum() ** 2      # the count's variance, for P(at least i) = w_i
    assert abs(off) < 5 * spread ** 0.5, (off, spread ** 0.5)
    chi = cells = 0
    for i, counts in seen.items():
        want = rounds * np.outer(*(softmax(f.p[f.first[i] + j].astype(float) * f.inverse[i]) for j in range(2)))
        use = want > 4
        chi += ((counts - want)[use] ** 2 / want[use]).sum()
        cells += use.sum()
    assert chi < cells + 5 * (2 * cells) ** 0.5, (chi, cells)
    print(f"block law: {len(lanes)} lanes, chi2 {chi:.1f} of {cells} cells; kept off by {off:+.1f} +-{spread ** 0.5:.1f}")


def test_replayed_launches_read_new_inputs():
    """A captured graph of ``finish`` and both launches, on frames of other rows, drafts, flags, seeds and temperatures."""
    own, f = tools(96), block_frame(100)
    launches(f, *own)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packets = launches(f, *own)
    for seed in range(101, 113):
        fresh = block_frame(seed)
        want = launches(fresh, *own)
        for old, new in zip((*f.frame, *(t for shard in f.shards for t in shard)),
                            (*fresh.frame, *(t for shard in fresh.shards for t in shard)), strict=True):
            old.copy_(new)
        graph.replay()
        assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(packets, want, strict=True)), seed


def test_a_lane_with_weights_beyond_fp64_keeps_its_keyed_draws():
    own, f = tools(96), block_frame(7)
    lane = next(i for i in range(f.lanes) if f.flags[i] == ds41_reject.BLOCK and f.first[i + 1] - f.first[i] > 3)
    f.shards[0][0][int(f.first[lane]) + 2, 0] = float("inf")
    got, off = draws(launches(f, *own), f.rows), SimpleNamespace(**vars(f))
    off.frame = (*f.frame[:4], dev([0] * f.lanes), f.frame[5])
    rows = slice(lane * f.block, (lane + 1) * f.block)
    assert got[rows].tolist() == draws(launches(off, *own), f.rows)[rows].tolist()


def test_equal_sure_tokens_pass_through_a_block():
    """p = q, one token of chance 1: no row but the last has anything to offer, and none of them says "not here"."""
    own, f = tools(96), block_frame(8)
    for logits, scores in f.shards:
        logits.fill_(-1e5), scores.fill_(-1e5)
    f.shards[3][0][:, 9], f.shards[3][1][:, 9] = 0.0, 0.0
    token = 3 * WIDTH + 9
    drafts = torch.where(f.frame[5] >= 0, token, -1)
    f.frame = (*f.frame[:5], drafts)
    got = draws(launches(f, *own), f.rows)
    for i in range(f.lanes):
        n = f.first[i + 1] - f.first[i] - 1
        tokens, broken = ds41_reject.resolve_block(got[i * f.block:i * f.block + n + 1].tolist(), drafts[i].tolist())
        assert tokens == [token] * (n + 1) and not any(broken)


def recorded(f, sums, copies=True):
    """The passive record of frame ``f`` (``ds41_record_reference``), rank after rank, into ``sums`` [WORLD, ...]."""
    from providerone.cuda.sm70.ds41_reject import BONUSES, FACTORS, TEMPERED

    native, keep = ds41_reject.extension(), ds41_reject.Reject(f.rows, SimpleNamespace(world=WORLD), "cuda")
    parts = torch.empty(f.rows * native.PARTS * (len(FACTORS) - 1), dtype=torch.float64, device="cuda")
    rows = (dev(f.token_req.tolist(), torch.int32), dev(f.first.tolist(), torch.int32), dev(f.positions.tolist()),
            dev([f.seeds.tolist(), [bits(x) for x in f.inverse]]), dev(f.flags.tolist()), dev(f.drafts.tolist()))
    lanes = (torch.from_numpy(f.confidence).cuda(), dev(f.anchors.tolist()), dev(f.slots.tolist()),
             dev(f.copies.tolist()) if copies else None)
    shards = [(torch.from_numpy(f.p[:, r * WIDTH:(r + 1) * WIDTH].copy()).cuda(),
               torch.from_numpy(f.q[:, r * WIDTH:(r + 1) * WIDTH].copy()).cuda()) for r in range(WORLD)]
    terms, more = (torch.zeros((WORLD, f.rows, n), dtype=torch.float64, device="cuda") for n in (4, TEMPERED))
    shared = lambda r: (*shards[r], rows, keep.found, keep.arrived, r * WIDTH, lanes, list(FACTORS), list(BONUSES))
    for r in range(WORLD):
        native.terms(*shards[r], rows, keep.found, keep.arrived, r * WIDTH, terms[r])
        native.tempered(*shared(r), parts, more[r])
    before = [x.clone() for x in (*rows, *lanes[:3], terms, more, *shards[0])]
    for r in range(WORLD):
        native.record(*shared(r), terms, more, sums[r])
    assert not keep.arrived.any()
    assert all(torch.equal(a, b) for a, b in zip(before, (*rows, *lanes[:3], terms, more, *shards[0])))


@pytest.mark.parametrize("lanes", [1, 2, 4, 8, 16])
def test_the_record_is_the_reference_summed_over_the_ranks(lanes):
    from ds41_record_reference import frame, record

    sums = torch.zeros((WORLD, *ds41_reject.RECORD_SHAPE), dtype=torch.float64, device="cuda")
    want = 0
    for seed in range(5):
        f = frame(100 * lanes + seed, lanes, WIDTH * WORLD)
        if lanes == 8 and seed == 0:
            f.copies = None
        recorded(f, sums, f.copies is not None)
        want = want + record(f)
    got = sums.sum(0).cpu().numpy()
    assert ((got != 0) == (want != 0)).all()
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


def test_time_of_the_record_at_a_one_and_a_four_stream_frame():
    """Two launches; the all-gather between them and the ranks' sums now and then come on top."""
    from ds41_record_reference import frame

    from providerone.cuda.sm70.ds41_reject import BONUSES, FACTORS, RECORD_SHAPE

    native = ds41_reject.extension()
    for lanes in (1, 4, 8):
        f = frame(5, lanes, WIDTH, whole=True)
        f.flags[:] = 1
        keep = ds41_reject.Reject(f.rows, SimpleNamespace(world=1), "cuda")
        rows = (dev(f.token_req.tolist(), torch.int32), dev(f.first.tolist(), torch.int32), dev(f.positions.tolist()),
                dev([f.seeds.tolist(), [bits(x) for x in f.inverse]]), dev(f.flags.tolist()), dev(f.drafts.tolist()))
        shared = (torch.from_numpy(f.p).cuda(), torch.from_numpy(f.q).cuda(), rows, keep.found, keep.arrived, 0,
                  (torch.from_numpy(f.confidence).cuda(), dev(f.anchors.tolist()), dev(f.slots.tolist()), dev(f.copies.tolist())),
                  list(FACTORS), list(BONUSES))
        parts, own = (torch.zeros(n, dtype=torch.float64, device="cuda") for n in (f.rows * native.PARTS * 4, (f.rows, 6)))
        sums = torch.zeros(RECORD_SHAPE, dtype=torch.float64, device="cuda")
        native.terms(*shared[:6], keep.terms)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for n in range(1100):
            if n == 100:
                begin.record()
            native.tempered(*shared, parts, own)
            native.record(*shared, keep.terms[None], own[None], sums)
        end.record()
        torch.cuda.synchronize()
        print(f"{lanes} lanes, {f.rows} rows: {begin.elapsed_time(end):.1f} us")
