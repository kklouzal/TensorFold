"""Keyed device sampling (``tensorfold.cuda.device_sampling``) against the host samplers, on CPU under the Triton
interpreter, with vocabulary shards on simulated ranks (threads in lockstep at each all-gather).

Under the interpreter the device's exp/log are NumPy's, so the device draw must equal the host draw token for token;
compiled GPU runs differ from the host only in libdevice's last-ulp exp/log (module docstring). The host oracles are
the serving host paths themselves: ``sample_rows`` (top_k on: candidates plus exact tie repair, then
``choose_rows``) and ``nucleus_rows`` (top_k off), with their CUDA-device check lifted, plus ``proposal_row`` (the
target sampler's filtered, normalized distribution) for the top-k support.

Run: TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= pytest tests/test_device_sampling_interpret.py
"""

import math
import os
import sys
import threading
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET", "0") != "1",
                                reason="Triton interpreter (TRITON_INTERPRET=1) required")
torch = pytest.importorskip("torch")
pytest.importorskip("triton")
np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).parent / "cuda" / "deepseek_v41"))
from v41_interpreter import install  # noqa: E402  (interpreter harness fixes before any kernel runs)

install()

from tensorfold.cuda import device_sampling as ds  # noqa: E402
from tensorfold.cuda import sampling as host  # noqa: E402
from tensorfold.engine.exact_sampling import Sampling  # noqa: E402
from tensorfold.engine.rejection import ProbabilityRow, proposal_row  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_host_sampler(monkeypatch):
    """The host samplers' own arithmetic on CPU tensors: only their CUDA-placement check is lifted."""
    check = host.validate_policy
    monkeypatch.setattr(host, "validate_rows", lambda logits, positions, sampling: check(positions, sampling))


class Lockstep:
    """all_gather across ``world`` rank threads; one thread runs kernels at a time (the interpreter is not
    thread-safe), each gather releases it until every rank has sent, then every rank reads every slot."""

    def __init__(self, world):
        self.world, self.slots = world, [None] * world
        self.barrier, self.turn = threading.Barrier(world), threading.Lock()

    def view(self, rank):
        comm = self

        class View:
            def all_gather(self, send, recv):
                comm.slots[rank] = send.clone()
                comm.turn.release()
                comm.barrier.wait()
                with comm.turn:
                    recv.copy_(torch.stack(comm.slots))
                comm.barrier.wait()
                comm.turn.acquire()
        return View()


def on_ranks(world, vocab, work):
    """``work(sampler, rank, shard)`` on every simulated rank; returns the ranks' results."""
    shard = vocab // world
    comm = Lockstep(world)
    out, errors = [None] * world, []

    def run(rank):
        try:
            with comm.turn:
                sampler = ds.DeviceSampler(comm.view(rank) if world > 1 else None, rank=rank, world=world,
                                           shard=shard, device="cpu")
                out[rank] = work(sampler, rank, shard)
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
    return out


def top_k_device(logits, positions, samplings, world):
    """-> (tokens, candidates [rows, KMAX] keys, keep) of rank 0; every rank's tokens and support agree."""
    rows, vocab = logits.shape
    words = [w for s in samplings for w in ds.top_k_words(s, vocab)]

    def work(sampler, rank, shard):
        local = logits[:, rank * shard:(rank + 1) * shard].contiguous()
        policy = sampler.top_k_policy(words, rows)
        candidates, keep = sampler.top_k_support(local, policy)
        tokens = sampler.top_k(local, torch.tensor(positions), policy)
        width = max(min(s.top_k, vocab) for s in samplings)
        return tokens, candidates[:, :width].clone(), keep
    out = on_ranks(world, vocab, work)
    for tokens, candidates, keep in out[1:]:
        assert torch.equal(tokens, out[0][0]) and torch.equal(candidates, out[0][1]) and torch.equal(keep, out[0][2])
    return out[0]


def nucleus_device(logits, positions, samplings, world):
    rows, vocab = logits.shape
    words = [w for s in samplings for w in ds.row_words(s)]
    top = logits.max(-1).values

    def work(sampler, rank, shard):
        local = logits[:, rank * shard:(rank + 1) * shard].contiguous()
        return sampler.sample(local, top, torch.tensor(positions), sampler.words(words, rows))
    out = on_ranks(world, vocab, work)
    for tokens in out[1:]:
        assert torch.equal(tokens, out[0])
    return out[0].tolist()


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
    Sampling(11, temperature=1.0, top_k=64, top_p=0.95),        # Gemma 4's generation_config defaults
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


@pytest.mark.parametrize("world", [1, 4, 8])
@pytest.mark.parametrize("policy", TOP_K_POLICIES, ids=lambda s: f"k{s.top_k}-t{s.temperature}-p{s.top_p}-m{s.min_p}")
def test_top_k_draws_and_supports_equal_the_host(policy, world):
    rows, vocab = 8, 8 * 24                                    # shard 24 (< k for most policies), 3 shards of 64
    logits = rows_with_edges(rows, vocab, policy.seed % 1000)
    positions = [1000 + 7 * r for r in range(rows)]
    tokens, candidates, keep = top_k_device(logits, positions, [policy] * rows, world)
    k = min(policy.top_k, vocab)
    values, ids = decoded(candidates)
    for r in range(rows):
        row = logits[r].numpy()
        order = np.lexsort((np.arange(vocab), -row))[:k]
        assert ids[r, :k].tolist() == order.tolist()            # exact top-k: (score desc, id asc)
        assert (values[r, :k].numpy() == row[order]).all()
        want = proposal_row(row, np.arange(vocab), policy)        # the host's filtered, normalized distribution
        kept = ids[r, :int(keep[r])].numpy()
        scaled = (row[order].astype(np.float64) - float(row[order[0]])) / max(policy.temperature, 1e-6)
        weights = np.exp(scaled)
        weights /= weights.sum()
        assert ProbabilityRow(kept, weights[:len(kept)]) == want
        assert tokens[r].item() == host.sample_rows(logits[r:r + 1], [positions[r]], policy)[0]


def test_top_k_many_positions_and_mixed_policies_follow_their_rows():
    rows, vocab = 48, 8 * 40
    logits = rows_with_edges(rows, vocab, 5, scale=1.5)
    policies = [TOP_K_POLICIES[r % len(TOP_K_POLICIES)] for r in range(rows)]
    positions = [3 + 101 * r for r in range(rows)]
    tokens, _, _ = top_k_device(logits, positions, policies, 8)
    assert tokens.tolist() == [host.sample_rows(logits[r:r + 1], [positions[r]], policies[r])[0]
                               for r in range(rows)]


def test_top_k_larger_than_the_vocabulary_is_the_whole_row():
    logits = rows_with_edges(8, 8 * 12, 9)
    policy = Sampling(4, temperature=1.0, top_k=500, top_p=0.95)     # eligible: min(500, 96) <= KMAX
    assert ds.top_k_eligible(policy, 96) and not ds.top_k_eligible(policy, 4096)
    positions = list(range(8))
    tokens, _, _ = top_k_device(logits, positions, [policy] * 8, 8)
    assert tokens.tolist() == [host.sample_rows(logits[r:r + 1], [r], policy)[0] for r in range(8)]


NUCLEUS_POLICIES = [   # temperatures with an exact reciprocal: CPU torch divides, CUDA multiplies by 1 / T
    Sampling(21, temperature=1.0, top_k=0, top_p=0.95),
    Sampling(22, temperature=1.0, top_k=0, top_p=1.0),
    Sampling(23, temperature=0.5, top_k=0, top_p=0.5),
    Sampling(24, temperature=2.0, top_k=0, top_p=0.9999, min_p=0.05),
]


@pytest.mark.parametrize("world", [1, 4])
@pytest.mark.parametrize("policy", NUCLEUS_POLICIES, ids=lambda s: f"t{s.temperature}-p{s.top_p}-m{s.min_p}")
def test_keyed_top_k_off_draws_equal_the_host(policy, world):
    rows, vocab = 8, 4 * 300
    logits = rows_with_edges(rows, vocab, policy.seed)
    positions = [77 + r for r in range(rows)]
    got = nucleus_device(logits, positions, [policy] * rows, world)
    assert got == [host.nucleus_rows(logits[r:r + 1], [positions[r]], policy)[0] for r in range(rows)]


def chi_square_p(observed, expected):
    """Upper tail of the chi-square statistic (dof = cells - 1) by the regularized lower incomplete gamma series."""
    stat = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    a, x = (len(observed) - 1) / 2, stat / 2
    term = total = 1.0 / a
    for n in range(1, 2000):
        term *= x / (a + n)
        total += term
    return 1.0 - math.exp(a * math.log(x) - x - math.lgamma(a)) * total


@pytest.mark.parametrize("policy", [Sampling(31, temperature=0.8, top_k=10, top_p=0.9),
                                    Sampling(32, temperature=1.0, top_k=0, top_p=0.9)], ids=["top_k", "keyed"])
def test_draw_frequencies_match_the_host_distribution(policy):
    """Draws over 2,000 positions of one row (4 shards): device and host frequencies against the host's exact
    filtered probabilities (chi-square, cells with expected count >= 5 pooled)."""
    vocab, draws = 4 * 16, 2000
    g = torch.Generator().manual_seed(8)
    row = (torch.randn(vocab, generator=g) * 1.2).float()
    logits = row.expand(draws, vocab).contiguous()
    positions = list(range(5, 5 + draws))
    if policy.top_k:
        device_tokens = top_k_device(logits, positions, [policy] * draws, 4)[0].tolist()
        law = proposal_row(row.numpy(), np.arange(vocab), policy)
        ids, probs = law.ids.tolist(), (law.probs / law.probs.sum()).tolist()
    else:
        device_tokens = nucleus_device(logits, positions, [policy] * draws, 4)
        support = host.nucleus_rows(row[None], [0], policy, _effective=True)[0]
        ids, probs = support.ids.tolist(), (support.probs / support.probs.sum()).tolist()
    host_tokens = [host.sample_rows(row[None], [p], policy)[0] for p in positions]
    assert device_tokens == host_tokens
    assert set(device_tokens) <= set(ids)
    cells = sorted(zip(probs, ids), reverse=True)
    big = [(p, i) for p, i in cells if p * draws >= 5]
    rest = sum(p for p, _ in cells if p * draws < 5)
    observed = [device_tokens.count(i) for _, i in big] + ([draws - sum(device_tokens.count(i) for _, i in big)]
                                                           if rest else [])
    expected = [p * draws for p, _ in big] + ([rest * draws] if rest else [])
    assert len(observed) >= 3
    assert chi_square_p(observed, expected) > 1e-3


def test_top_k_words_and_eligibility():
    vocab = 262144
    s = Sampling(2 ** 64 - 1, temperature=0.7, top_k=64, top_p=0.95, min_p=0.05)
    words = ds.top_k_words(s, vocab)
    assert len(words) == ds.TOP_K_WORDS and all(-(1 << 31) <= w < 1 << 31 for w in words)
    seed, temperature, top_p, min_log, k = ds.top_k_values(words, 1)
    as_float = lambda bits: np.array([bits], dtype=np.int64).view(np.float64)[0]
    assert seed & (2 ** 64 - 1) == 2 ** 64 - 1 and k == 64
    assert as_float(temperature) == 0.7 and as_float(top_p) == 0.95 and as_float(min_log) == math.log(0.05)
    assert as_float(ds.top_k_values(ds.top_k_words(Sampling(1, temperature=1e-9, top_k=5), vocab), 1)[1]) == 1e-6
    assert ds.top_k_eligible(Sampling(1, temperature=1.0, top_k=ds.KMAX), vocab)
    assert not ds.top_k_eligible(Sampling(1, temperature=1.0, top_k=ds.KMAX + 1), vocab)
    assert not ds.top_k_eligible(Sampling(1, temperature=1.0, top_k=0), vocab)
    assert not ds.top_k_eligible(Sampling(1, temperature=0.0, top_k=5), vocab)
    assert not ds.top_k_eligible(None, vocab)
    with pytest.raises(ValueError):
        ds.top_k_words(Sampling(1, temperature=1.0, top_k=0), vocab)
    with pytest.raises(ValueError):
        ds.top_k_values(words[:-1], 1)
