"""DeepSeek-V4.1 device decode sampling on the GPU against the host nucleus sampler (ranks simulated by threads)."""

import threading

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from providerone.engine.exact_sampling import Sampling
from providerone.cuda import device_sampling as ds
from providerone.families.deepseek_v4.cuda.kernels.triton_utils import jit, tl


class ThreadComm:
    """all_gather across ``world`` threads on one device (each thread one rank), in call order."""

    def __init__(self, world):
        self.world, self.slots, self.barrier = world, [None] * world, threading.Barrier(world)

    def view(self, rank):
        comm = self

        class View:
            def all_gather(self, send, recv):
                torch.cuda.synchronize()
                comm.slots[rank] = send.clone()
                torch.cuda.synchronize()
                comm.barrier.wait()
                for r in range(comm.world):
                    recv[r].copy_(comm.slots[r])
                torch.cuda.synchronize()
                comm.barrier.wait()
        return View()


def device_tokens(logits, positions, samplings, world):
    rows, vocab = logits.shape
    shard = vocab // world
    top = logits.max(-1).values
    words = [w for s in samplings for w in ds.row_words(s)]
    comm = ThreadComm(world)
    out, errors = [None] * world, []

    def run(rank):
        try:
            sampler = ds.DeviceSampler(comm.view(rank), rank=rank, world=world, shard=shard, device="cuda")
            local = logits[:, rank * shard:(rank + 1) * shard].contiguous()
            out[rank] = sampler.sample(local, top, torch.tensor(positions, device="cuda"),
                                       sampler.words(words, rows)).cpu()
        except BaseException as error:   # noqa: BLE001
            errors.append(error)
            comm.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for r in range(1, world):
        assert torch.equal(out[r], out[0])                  # every rank takes the same token
    return out[0].tolist()


def host_tokens(logits, positions, policy):
    from providerone.cuda.sampling import nucleus_rows

    return [nucleus_rows(logits[r:r + 1], [positions[r]], policy)[0] for r in range(logits.shape[0])]


POLICIES = [
    Sampling(11, temperature=1.0, top_k=0, top_p=0.95),
    Sampling(12, temperature=1.0, top_k=0, top_p=1.0),
    Sampling(13, temperature=0.6, top_k=0, top_p=0.5),
    Sampling(14, temperature=1.3, top_k=0, top_p=0.9999),
    Sampling(15, temperature=1.0, top_k=0, top_p=0.95, min_p=0.05),
    Sampling(2 ** 63 + 17, temperature=0.8, top_k=0, top_p=0.7),
]


@pytest.mark.parametrize("world", [1, 8])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("flat", [False, True])
def test_device_draws_equal_host_draws(policy, flat, world):
    g = torch.Generator(device="cuda").manual_seed(int(policy.seed) % 1000 + flat)
    rows, vocab = 24, 8 * 2020
    logits = (torch.randn((rows, vocab), generator=g, device="cuda") * (0.5 if flat else 4.0)).half().float()
    logits[3, ::3] = float("-inf")
    logits[5, :] = logits[5, 0]                                     # one all-tied row
    logits[7, 100:] = -30.0
    logits[9, 4000:4100] = logits[9].max()                          # a wide tie at the top across shards
    positions = [1000 + 7 * r for r in range(rows)]
    assert device_tokens(logits, positions, [policy] * rows, world) == host_tokens(logits, positions, policy)


def test_greedy_rows_are_ignored_and_mixed_policies_follow_their_rows():
    g = torch.Generator(device="cuda").manual_seed(5)
    logits = (torch.randn((6, 8 * 2020), generator=g, device="cuda") * 3).float()
    positions = list(range(50, 56))
    policies = [POLICIES[0], None, POLICIES[2], POLICIES[4], None, POLICIES[1]]
    got = device_tokens(logits, positions, policies, 8)
    for r, policy in enumerate(policies):
        if policy is not None:
            assert got[r] == host_tokens(logits[r:r + 1], [positions[r]], policy)[0]


@jit
def _probe_need(total, num, shift, out):
    i = tl.program_id(0)
    tl.store(out + i, ds._need(tl.load(total + i), tl.load(num + i), tl.load(shift + i)))


def test_exact_need_limbs():
    import random

    rng = random.Random(3)
    totals, nums, shifts, want = [], [], [], []
    for _ in range(2000):
        p = rng.choice([0.95, 0.5, 0.9999, 1e-9, 0.123456789, 1 - 2 ** -53, 2 ** -51])
        num, den = p.as_integer_ratio()
        total = rng.randrange(1, 1 << 57)
        totals.append(total)
        nums.append(num)
        shifts.append(den.bit_length() - 1)
        want.append(-(-num * total // den))
    t = lambda v: torch.tensor(v, dtype=torch.int64, device="cuda")
    out = torch.empty(len(want), dtype=torch.int64, device="cuda")
    _probe_need[(len(want),)](t(totals), t(nums), t(shifts), out)
    assert out.tolist() == want


def test_one_rank_full_rows_match_serial_draws_and_keep_row_errors():
    from providerone.cuda.sampling import sample_rows

    sampler = ds.DeviceSampler(None, rank=0, world=1, shard=129280, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(8)
    for policy in (POLICIES[0], POLICIES[1], POLICIES[4]):
        rows = (torch.randn((4, 129280), generator=g, device="cuda") * 3).half().float()
        rows[1, ::2] = float("-inf")                              # a grammar mask
        rows[2, :] = float("-inf")
        rows[2, 77] = 1.5                                         # one allowed token
        got = ds.drawn(sampler.packet(rows.clone(), [501, 502, 503, 504], [policy] * 4))
        want = [sample_rows(rows[j:j + 1], [501 + j], policy)[0] for j in range(4)]
        assert [t for t, _ in got] == want and all(e is None for _, e in got)
    rows[3, :] = float("-inf")
    rows[0, 5] = float("nan")
    got = ds.drawn(sampler.packet(rows, [501, 502, 503, 504], [POLICIES[0]] * 4))
    assert "NaN" in str(got[0][1]) and "finite" in str(got[3][1]) and got[1][1] is None


def test_draw_without_a_cut_equals_the_radix_select_draw():
    """top_p 1.0 everywhere: the draw alone (no radix collectives) takes the tokens the full select takes."""
    g = torch.Generator(device="cuda").manual_seed(21)
    rows, shard = 12, 2020
    logits = (torch.randn((rows, 8 * shard), generator=g, device="cuda") * 3).half().float()
    logits[2, 50:] = logits[2].max()                                # a wide top tie
    top, positions = logits.max(-1).values, torch.arange(300, 300 + rows, device="cuda")
    policies = [POLICIES[1], Sampling(9, temperature=0.7, top_k=0, top_p=1.0, min_p=0.05), None]
    words = [w for r in range(rows) for w in ds.row_words(policies[r % 3])]
    sampler = ds.DeviceSampler(None, rank=0, world=1, shard=8 * shard, device="cuda")
    policy = sampler.words(words, rows)
    assert not policy.nucleus
    alone = sampler.sample(logits, top, positions, policy)
    full = sampler.sample(logits, top, positions, policy._replace(nucleus=True))
    live = [r for r in range(rows) if policies[r % 3] is not None]
    assert alone[live].tolist() == full[live].tolist()


def test_lane_rows_are_the_lanes_verify_rows_positions_and_packet_maxima():
    from providerone.cuda.device_sampling import lane_rows

    g = torch.Generator(device="cuda").manual_seed(3)
    bucket, width, world = 4, 5, 8
    compact = torch.randn((world, bucket * width + 1, 3), generator=g, device="cuda")
    compact[3, 7, 0] = float("nan")
    compact[:, 8, 0] = float("-inf")
    staged = torch.tensor([40, 7, 1000, 3], device="cuda")
    for chosen in ([0], [1, 3], [0, 1, 2, 3], [2]):
        positions, top, index = lane_rows(staged, torch.tensor(chosen, device="cuda"), compact, width)
        want = torch.tensor([i * width + j for i in chosen for j in range(width)], device="cuda")
        assert index.tolist() == want.tolist()
        assert positions.tolist() == [int(staged[i]) + 1 + j for i in chosen for j in range(width)]
        torch.testing.assert_close(top, compact[:, want, 0].max(0).values, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("shared", (False, True))
def test_draft_rows_draw_each_cut_lane_at_its_positions(shared):
    """``DS41Engine._sample_draft_rows``: row j of keyed lane i draws position staged[i] + 1 + j from its output row
    i * rows + j, under the lane's own policy (one rank: the host nucleus is the oracle); a lane without a nucleus or
    min-p cut drew in the frame."""
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda.dspark_graph import VerifyOutput
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine
    from providerone.cuda.tp_rows import compact_packet

    g = torch.Generator(device="cuda").manual_seed(13)
    bucket, width, vocab = 3, 4, 8 * 2020
    local = (torch.randn((bucket * width, vocab), generator=g, device="cuda") * 3).half().float()
    packets = torch.cat((compact_packet(local, 0), torch.zeros((bucket * width + 1, 3), device="cuda"))).view(1, -1)
    order = torch.randperm(bucket * width, generator=g, device="cuda") if shared else None
    raw = local if order is None else torch.empty_like(local).index_copy_(0, order, local)
    staged = torch.zeros((7, bucket), dtype=torch.int64, device="cuda")
    staged[1] = torch.tensor([90, 7, 512])
    engine = DS41Engine.__new__(DS41Engine)
    engine.sampler = ds.DeviceSampler(None, rank=0, world=1, shard=vocab, device="cuda")
    verifier = SimpleNamespace(pending_shape=SimpleNamespace(rows=width, _staged=staged))
    output = VerifyOutput(packets, torch.zeros((bucket, width - 1), dtype=torch.int64, device="cuda"), raw, order)
    lanes_policies = {0: POLICIES[1], 1: POLICIES[0], 2: POLICIES[4]}
    for mask in (0b001, 0b011, 0b101, 0b110, 0b111):
        chosen = [i for i in range(bucket) if mask >> i & 1]
        words = [w for i in chosen for w in ds.row_words(lanes_policies[i])]
        cut = [i for i in chosen if not ds.whole_row(ds.row_words(lanes_policies[i]))]
        got = engine._sample_draft_rows(output, verifier, bucket, mask, words).sampled
        got = [] if got is None else got.tolist()
        want = [host_tokens(local[i * width + j:i * width + j + 1], [int(staged[1, i]) + 1 + j],
                            lanes_policies[i])[0] for i in cut for j in range(width)]
        assert got == want, mask
