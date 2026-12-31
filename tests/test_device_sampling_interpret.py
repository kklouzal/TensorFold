"""Keyed device sampling (``providerone.cuda.device_sampling``, top_k off) against the host sampler, on CPU under the
Triton interpreter, with vocabulary shards on simulated ranks (threads in lockstep at each all-gather). The native
top-k draw is checked on the GPU (tests/cuda/test_device_top_k_cuda.py).

Under the interpreter the device's exp/log are NumPy's, so the device draw must equal the host draw token for token;
compiled GPU runs differ from the host only in libdevice's last-ulp exp/log (module docstring). The host oracle is
the serving host path itself, ``nucleus_rows`` (through ``sample_rows``), with its CUDA-device check lifted.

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

from providerone.cuda import device_sampling as ds  # noqa: E402
from providerone.cuda import sampling as host  # noqa: E402
from providerone.engine.exact_sampling import Sampling  # noqa: E402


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


@pytest.mark.parametrize("seed", [0, 1])
def test_first_tokens_and_masked_rows_draw_and_fail_as_the_host(seed, monkeypatch):
    """DeepSeek-V4.1's ``Decoder._choose`` (a reply's first token) and ``RowSampling`` (a round's full rows, one joint
    packet) against ``sample_rows``: tokens, and each bad row's own error text beside good rows of the same packet. A
    policy the device cannot draw (top_p far below 2**-51) and a top-k one stay on the host."""
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda import engine, round_sampling

    monkeypatch.setattr(round_sampling, "validate_rows", host.validate_rows)
    vocab = 1200
    keyed = [Sampling(50 + seed, 1.0, 0, 1.0), Sampling(2 ** 64 - 1 - seed, 0.5, 0, 0.9),
             Sampling(3, 2.0, 0, 1.0, 0.05), Sampling(4, 1.0, 0, 0.0),
             Sampling(5, 1.0, 0, 0.95), Sampling(6, 1.0, 0, 0.95), Sampling(7, 1.0, 0, 1.0)]
    policies = [*keyed, Sampling(8, 1.0, 0, 1e-40), Sampling(9, 1.0, 20, 0.95), None]
    assert [ds.eligible(p) for p in policies] == [True] * len(keyed) + [False] * 3
    rows = torch.randn((len(policies), vocab), generator=torch.Generator().manual_seed(seed)) * 3
    rows[1, ::2] = float("-inf")
    rows[4, 9], rows[5, 9], rows[6] = float("nan"), float("inf"), float("-inf")
    positions = [1000 + 7 * g for g in range(len(policies))]
    live = [SimpleNamespace(forced=None, constraint=None, history=None, probabilities=None, sampling=p)
            for p in policies]
    sampler = ds.DeviceSampler(None, rank=0, world=1, shard=vocab, device="cpu")
    decoder = SimpleNamespace(e=SimpleNamespace(full_sampler=sampler))

    def outcome(draw):
        try:
            return draw()
        except ValueError as error:
            return str(error)

    want = [outcome(lambda: host.sample_rows(rows[g:g + 1], [positions[g]], p)[0]) for g, p in enumerate(policies)]
    assert [g for g, w in enumerate(want) if isinstance(w, str)] == [4, 5, 6]
    joint = round_sampling.RowSampling(live, positions, rows, list(range(len(policies))), sampler).choose()
    assert [str(joint[g]) if isinstance(joint[g], ValueError) else joint[g] for g in range(len(policies))] == want
    first = [outcome(lambda: engine.Decoder._choose(decoder, s, rows[g:g + 1], positions[g]))
             for g, s in enumerate(live)]
    assert first == want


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
    """Draws over 2,000 positions of one row (4 shards): device and host frequencies against the host's exact
    filtered probabilities (chi-square, cells with expected count >= 5 pooled)."""
    policy = Sampling(32, temperature=1.0, top_k=0, top_p=0.9)
    vocab, draws = 4 * 16, 2000
    g = torch.Generator().manual_seed(8)
    row = (torch.randn(vocab, generator=g) * 1.2).float()
    logits = row.expand(draws, vocab).contiguous()
    positions = list(range(5, 5 + draws))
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
