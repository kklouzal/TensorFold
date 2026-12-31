"""Native device top-k draws (``DeviceSampler.top_k``, providerone.cuda.sm70.topk_draw_native) on an SM70 GPU against
the host sampler, ranks simulated by threads on one device. The host oracles are the serving host paths themselves:
``sample_rows`` (candidates plus exact tie repair, then ``choose_rows``) and ``proposal_row`` (the target sampler's
filtered, normalized distribution) for the support. The device's FP64 exp/log are libdevice's, so a draw may differ
from the host's only at a last-ulp near tie (none occurs in these fixed cases)."""

import math
import threading

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("an SM70 CUDA device required", allow_module_level=True)

from providerone.cuda import device_sampling as ds
from providerone.cuda import sampling as host
from providerone.engine.exact_sampling import Sampling
from providerone.engine.rejection import ProbabilityRow, proposal_row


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


def top_k_device(logits, positions, samplings, world):
    """-> (tokens, candidates [rows, width] keys, keep) of rank 0 on the CPU; every rank's results agree."""
    rows, vocab = logits.shape
    shard = vocab // world
    words = [w for s in samplings for w in ds.top_k_words(s, vocab)]
    width = max(min(s.top_k, vocab) for s in samplings)
    comm = ThreadComm(world)
    out, errors = [None] * world, []

    def run(rank):
        try:
            sampler = ds.DeviceSampler(comm.view(rank) if world > 1 else None, rank=rank, world=world, shard=shard,
                                       device="cuda")
            local = logits[:, rank * shard:(rank + 1) * shard].contiguous()
            tokens, candidates, keep = sampler.top_k(local, torch.tensor(positions, device="cuda"),
                                                     sampler.top_k_policy(words, rows))
            out[rank] = tokens.cpu(), candidates[:, :width].cpu(), keep.cpu()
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
    for tokens, candidates, keep in out[1:]:
        assert torch.equal(tokens, out[0][0]) and torch.equal(candidates, out[0][1]) and torch.equal(keep, out[0][2])
    return out[0]


def decoded(candidates):
    """Candidate keys -> (FP32 scores, global ids), as the kernels decode them."""
    high = candidates >> 32
    bits = torch.where(high >= 0, high, high ^ 0x7FFFFFFF).to(torch.int32)
    return bits.view(torch.float32), 0xFFFFFFFF - (candidates & 0xFFFFFFFF)


def rows_with_edges(rows, vocab, seed, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, vocab), generator=g) * scale
    x[0] = x[0].half().float()                                  # many FP16-rounded ties
    x[1, ::3] = float("-inf")                                   # masked columns
    x[2, :] = x[2, 0]                                           # one all-tied row
    x[3, 5:] = -30.0                                            # few finite heads, a long tied tail
    x[4, vocab // 3:vocab // 3 + 40] = x[4].max() + 1.0         # a wide top tie across shards
    x[5, :] = 0.0
    x[5, 1::2] = -0.0                                           # signed zeros compare equal
    x[6] = x[6] + 1.0e4                                         # a large common offset
    x[7, :vocab - 3] = float("-inf")                            # fewer finite scores than k
    return x


TOP_K_POLICIES = [
    Sampling(11, temperature=1.0, top_k=64, top_p=0.95),        # Gemma 4's generation_config
    Sampling(12, temperature=1.0, top_k=1, top_p=1.0),
    Sampling(13, temperature=0.6, top_k=7, top_p=0.5, min_p=0.05),
    Sampling(14, temperature=1.7, top_k=8, top_p=0.9999),
    Sampling(15, temperature=1.0, top_k=9, top_p=1e-9),         # the cut keeps one token
    Sampling(16, temperature=1.0, top_k=16, top_p=0.0),         # top_p 0: no cut (the host's 0 < top_p < 1)
    Sampling(17, temperature=1e-9, top_k=40, top_p=0.9),        # below the 1e-6 temperature floor
    Sampling(18, temperature=100.0, top_k=100, top_p=0.95, min_p=0.5),
    Sampling(19, temperature=0.8, top_k=128, top_p=0.7, min_p=1.0),
    Sampling(2 ** 63 + 17, temperature=1.3, top_k=33, top_p=0.95),
]


def host_tokens(logits, positions, policy):
    return [host.sample_rows(logits[r:r + 1], [positions[r]], policy)[0] for r in range(logits.shape[0])]


@pytest.mark.parametrize("world", [1, 4, 8])
@pytest.mark.parametrize("policy", TOP_K_POLICIES, ids=lambda s: f"k{s.top_k}-t{s.temperature}-p{s.top_p}-m{s.min_p}")
def test_top_k_draws_and_supports_equal_the_host(policy, world):
    rows, vocab = 8, 8 * 24                                    # shard 24 (< k for most policies), 3 shards of 64
    logits = rows_with_edges(rows, vocab, policy.seed % 1000).cuda()
    positions = [1000 + 7 * r for r in range(rows)]
    tokens, candidates, keep = top_k_device(logits, positions, [policy] * rows, world)
    k = min(policy.top_k, vocab)
    values, ids = decoded(candidates)
    for r in range(rows):
        row = logits[r].cpu().numpy()
        order = np.lexsort((np.arange(vocab), -row))[:k]
        assert ids[r, :k].tolist() == order.tolist()            # exact top-k: (score desc, id asc)
        assert (values[r, :k].numpy() == row[order]).all()
        want = proposal_row(row, np.arange(vocab), policy)        # the host's filtered, normalized distribution
        kept = ids[r, :int(keep[r])].numpy()
        scaled = (row[order].astype(np.float64) - float(row[order[0]])) / max(policy.temperature, 1e-6)
        weights = np.exp(scaled)
        weights /= weights.sum()
        assert ProbabilityRow(kept, weights[:len(kept)]) == want
    assert tokens.tolist() == host_tokens(logits, positions, policy)


@pytest.mark.parametrize("world, rows", [(8, 32), (1, 4)])
def test_top_k_full_vocabulary_rows_equal_the_host(world, rows):
    """Gemma 4's vocabulary: shards of 32768 (four segments a row, then the merge of their keys) on eight ranks, and
    the complete 262144-score row (32 segments) of rank 0's sampler, mixed policies up to KMAX."""
    vocab = 262144
    g = torch.Generator().manual_seed(rows)
    logits = (torch.randn((rows, vocab), generator=g) * 4.0)
    logits[0] = logits[0].half().float()                       # ties
    logits[1, 1000:1200] = logits[1].max() + 0.5               # a top tie wider than k, across segment bounds
    logits = logits.cuda()
    policies = [TOP_K_POLICIES[r % len(TOP_K_POLICIES)] for r in range(rows)]
    positions = [5 + 31 * r for r in range(rows)]
    tokens, candidates, _ = top_k_device(logits, positions, policies, world)
    for r, policy in enumerate(policies):
        row = logits[r].cpu().numpy()
        order = np.lexsort((np.arange(vocab), -row))[:policy.top_k]
        assert decoded(candidates)[1][r, :policy.top_k].tolist() == order.tolist()
    assert tokens.tolist() == [host_tokens(logits[r:r + 1], [positions[r]], policies[r])[0] for r in range(rows)]


def test_top_k_many_positions_and_mixed_policies_follow_their_rows():
    rows, vocab = 48, 8 * 40
    logits = rows_with_edges(rows, vocab, 5, scale=1.5).cuda()
    policies = [TOP_K_POLICIES[r % len(TOP_K_POLICIES)] for r in range(rows)]
    positions = [3 + 101 * r for r in range(rows)]
    tokens, _, _ = top_k_device(logits, positions, policies, 8)
    assert tokens.tolist() == [host_tokens(logits[r:r + 1], [positions[r]], policies[r])[0] for r in range(rows)]


def test_top_k_larger_than_the_vocabulary_is_the_whole_row():
    logits = rows_with_edges(8, 8 * 12, 9).cuda()
    policy = Sampling(4, temperature=1.0, top_k=500, top_p=0.95)     # eligible: min(500, 96) <= KMAX
    assert ds.top_k_eligible(policy, 96) and not ds.top_k_eligible(policy, 4096)
    positions = list(range(8))
    tokens, _, _ = top_k_device(logits, positions, [policy] * 8, 8)
    assert tokens.tolist() == host_tokens(logits, positions, policy)


def chi_square_p(observed, expected):
    """Upper tail of the chi-square statistic (dof = cells - 1) by the regularized lower incomplete gamma series."""
    stat = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    a, x = (len(observed) - 1) / 2, stat / 2
    term = total = 1.0 / a
    for n in range(1, 2000):
        term *= x / (a + n)
        total += term
    return 1.0 - math.exp(a * math.log(x) - x - math.lgamma(a)) * total


def test_draw_frequencies_match_the_host_distribution():
    """Draws over 2,000 positions of one row (4 shards): device frequencies against the host's exact filtered
    probabilities (chi-square, cells with expected count >= 5 pooled)."""
    policy = Sampling(31, temperature=0.8, top_k=10, top_p=0.9)
    vocab, draws = 4 * 16, 2000
    g = torch.Generator().manual_seed(8)
    row = (torch.randn(vocab, generator=g) * 1.2).float()
    logits = row.expand(draws, vocab).contiguous().cuda()
    positions = list(range(5, 5 + draws))
    device_tokens = top_k_device(logits, positions, [policy] * draws, 4)[0].tolist()
    law = proposal_row(row.numpy(), np.arange(vocab), policy)
    ids, probs = law.ids.tolist(), (law.probs / law.probs.sum()).tolist()
    assert device_tokens == [host.sample_rows(logits[:1], [p], policy)[0] for p in positions]
    assert set(device_tokens) <= set(ids)
    cells = sorted(zip(probs, ids), reverse=True)
    big = [(p, i) for p, i in cells if p * draws >= 5]
    rest = sum(p for p, _ in cells if p * draws < 5)
    observed = [device_tokens.count(i) for _, i in big] + ([draws - sum(device_tokens.count(i) for _, i in big)]
                                                           if rest else [])
    expected = [p * draws for p, _ in big] + ([rest * draws] if rest else [])
    assert len(observed) >= 3
    assert chi_square_p(observed, expected) > 1e-3
