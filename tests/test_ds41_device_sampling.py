"""DeepSeek-V4.1 device decode sampling: policy eligibility and control words (CPU)."""

import pytest

pytest.importorskip("torch")

from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.deepseek_v4.cuda import device_sampling as ds


def test_eligibility_and_words():
    assert not ds.eligible(None)
    assert not ds.eligible(Sampling(1, temperature=0.0, top_k=0))
    assert not ds.eligible(Sampling(1, temperature=1.0, top_k=20))
    assert not ds.eligible(Sampling(1, temperature=float("nan"), top_k=0))
    assert not ds.eligible(Sampling(1, temperature=1.0, top_k=0, top_p=3 * 2.0 ** -110))
    assert ds.eligible(Sampling(1, temperature=1.0, top_k=0, top_p=0.95))
    assert ds.eligible(Sampling(1, temperature=1.0, top_k=0, top_p=2.0 ** -60))
    assert ds.row_words(None) == [0] * ds.WORDS
    with pytest.raises(ValueError):
        ds.row_words(Sampling(1, temperature=1.0, top_k=5))


def test_words_round_trip_seed_and_temperature():
    import struct

    for seed in (0, 7, 2 ** 63 + 17, -5, 2 ** 64 - 1):
        policy = Sampling(seed, temperature=0.7, top_k=0, top_p=0.95, min_p=0.05)
        words = ds.row_words(policy)
        assert all(-(1 << 31) <= w < 1 << 31 for w in words)
        got_seed, inverse = ds.lane_noise(words)
        assert got_seed & (2 ** 64 - 1) == seed & (2 ** 64 - 1)
        assert struct.unpack("<d", struct.pack("<q", inverse))[0] == 1.0 / 0.7
        num, den = (0.95).as_integer_ratio()
        assert (words[4] & 0xFFFFFFFF) | (words[5] << 32) == num and 1 << words[6] == den


def test_policy_values_pack_the_words_and_flag_a_nucleus_cut():
    import random

    import torch

    rng = random.Random(4)
    policies = [Sampling(rng.randrange(2 ** 64), temperature=rng.choice((0.3, 1.0, 1.7)), top_k=0,
                         top_p=rng.choice((1.0, 0.95, 2.0 ** -60)), min_p=rng.choice((0.0, 0.05)))
                for _ in range(40)]
    words = [w for p in policies for w in ds.row_words(p)] + ds.row_words(None)
    rows = len(policies) + 1
    # the device policy layout: seed, inverse temperature bits, top_p numerator, its log2 denominator, min_log bits
    w = torch.tensor(words, dtype=torch.int64).view(rows, ds.WORDS)
    pair = lambda i: (w[:, i] & 0xFFFFFFFF) | (w[:, i + 1] << 32)
    want = torch.stack([pair(0), pair(2), pair(4), w[:, 6], pair(7)], 1)
    assert ds.policy_values(words, rows) == want.flatten().tolist()
    full = Sampling(1, temperature=1.0, top_k=0, top_p=1.0, min_p=0.05)
    assert ds.nucleus_cut(words) and not ds.nucleus_cut(ds.row_words(None) + ds.row_words(full))
    with pytest.raises(ValueError):
        ds.policy_values(words[:-1], rows)


def test_startup_warm_draws_with_and_without_a_nucleus_cut_on_every_sampler(monkeypatch):
    """The first top_p < 1 request compiles nothing at serving time: startup runs the sharded sampler (every rank,
    the same collectives) and rank 0's full-row sampler with and without a nucleus cut, each policy aligned and
    unaligned (the calls only: the kernels need CUDA)."""
    from types import SimpleNamespace

    import torch

    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    calls = []

    def sampler(name, shard):
        def sample(local, top, positions, policy):
            assert local.shape == (1, shard) and top.shape == positions.shape == (1,)
            calls.append((name, policy.nucleus, policy.rows.data_ptr() % 16 == 0, policy.rows.tolist()))
        return SimpleNamespace(shard=shard, sample=sample)

    engine = SimpleNamespace(_draft_verify=SimpleNamespace(shapes=[]), target=SimpleNamespace(device="cpu"),
                             sampler=sampler("shard", 1024), full_sampler=sampler("full", 2048))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    DS41Engine._warm_draft_eager(engine)
    cut = ds.policy_values(ds.row_words(Sampling(0, temperature=1.0, top_k=0, top_p=0.5)), 1)
    assert ds.nucleus_cut(ds.row_words(Sampling(0, temperature=1.0, top_k=0, top_p=0.5)))
    want = [(name, nucleus, aligned, [cut] if nucleus else [[0] * 5])
            for name in ("shard", "full") for nucleus in (False, True) for aligned in (True, False)]
    assert calls == want
    calls.clear()
    engine.full_sampler = None                                  # ranks other than 0
    DS41Engine._warm_draft_eager(engine)
    assert [call[0] for call in calls] == ["shard"] * 4
