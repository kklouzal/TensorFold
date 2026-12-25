"""ds41_reject (rejection sampling of DSpark's drafts) against its law: eight ranks' launches run one after another on one
GPU, each over its shard, with their terms gathered by hand. A tested row's draw must follow the target's softmax p whatever
the drafter's q, and equal the draft with chance sum(min(p, q)); every other row keeps ``ds41_round``'s keyed draw."""

import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorfold.cuda.sm70 import ds41_reject, ds41_round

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


def test_the_drafters_noise_is_its_own_for_every_round_and_step():
    seeds, keys = ds41_reject.draft_noise(dev([1, 0]), dev([5, 6]), dev([40, 41]))
    assert seeds.tolist() == [5 ^ ds41_reject.DRAFT_SALT, 6] and keys.tolist() == [319, 41]


@pytest.mark.parametrize("lanes,sizes,price", [(2, (8, 12), .26), (3, (8, 14, 16), .24), (5, (16, 24), .32)])
def test_the_row_count_reads_only_the_steady_confidences_and_the_rows_the_real_ones(lanes, sizes, price):
    from tensorfold.families.deepseek_v4.cuda.dspark_graph import chosen_size, shared_rows

    g = torch.Generator().manual_seed(lanes)
    for _ in range(200):
        real, steady = (3 * torch.randn(lanes, HEAD, generator=g) + 1 for _ in range(2))
        staged = dev([[7] * lanes, [100 * i for i in range(lanes)], list(range(lanes))])
        frame = tuple(torch.zeros(sizes[-1], dtype=kind, device="cuda") for kind in
                      (torch.int64, torch.int64, torch.bool, torch.int32, torch.int64))
        qsl, row_of = dev([0] * (lanes + 1), torch.int32), dev([0] * lanes * (HEAD + 1))
        kept, flags = dev([[0] * HEAD] * lanes), torch.zeros(len(sizes), dtype=torch.bool, device="cuda")
        drafts = dev([[10 * i + j for j in range(HEAD)] for i in range(lanes)])
        ds41_round.extension().layout(drafts, real.cuda(), None, staged, 99, sizes, price, -1, frame, qsl, row_of, kept, flags,
                                      None, steady.cuda())
        live = torch.ones(lanes, dtype=torch.bool)
        size = chosen_size(steady, live, sizes, price)
        assert flags.tolist() == [i == size for i in range(len(sizes))]
        rows = shared_rows(real, live, sizes[size] - lanes)
        assert (qsl[1:] - qsl[:-1]).tolist() == rows.tolist()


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


def test_one_lanes_copies_never_let_another_lanes_drafts_choose_the_row_count():
    """Counts that hold every draft of the head still share their rows with copies, which can push another lane's drafts out."""
    from tensorfold.families.deepseek_v4.cuda.dspark_graph import COPY_CONFIDENCE, chosen_size

    lanes, sizes, price, depth = 2, (12, 24), 0.28, 15
    g, seen = torch.Generator().manual_seed(1), set()
    steady = torch.ones(lanes, HEAD)
    drafts = torch.tensor([[10 * i + j for j in range(HEAD)] for i in range(lanes)])
    copies = torch.full((lanes + 1, 1 + depth), -1, dtype=torch.int64)
    copies[0] = torch.tensor([1, *range(HEAD), *range(50, 50 + depth - HEAD)])      # lane 0 is at position 0
    staged = torch.tensor([[7] * lanes, [0, 100], [0, 1]])
    for _ in range(100):
        real = 3 * torch.randn(lanes, HEAD, generator=g) + 4
        told = extended_real(copies, staged, drafts, real, depth, COPY_CONFIDENCE)
        seen.add(chosen_size(told, torch.ones(lanes, dtype=torch.bool), sizes, price))
        frame = tuple(torch.zeros(sizes[-1], dtype=kind, device="cuda") for kind in
                      (torch.int64, torch.int64, torch.bool, torch.int32, torch.int64))
        qsl, row_of = dev([0] * (lanes + 1), torch.int32), dev([0] * lanes * (depth + 1))
        kept, flags = dev([[0] * depth] * lanes), torch.zeros(len(sizes), dtype=torch.bool, device="cuda")
        ds41_round.extension().layout(drafts.cuda(), real.cuda(), (copies.cuda(), COPY_CONFIDENCE), staged.cuda(), lanes, sizes,
                                      price, -1, frame, qsl, row_of, kept, flags, None, steady.cuda())
        assert flags.tolist() == [True, False]
    assert seen == {0, 1}                       # the real confidences would have chosen both


def extended_real(copies, staged, drafts, real, depth, sure):
    more = copies[staged[2], 1 + HEAD:] >= 0
    return torch.cat((real, torch.where(more, sure, float("-inf"))), 1)
