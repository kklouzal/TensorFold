"""Gemma rank-zero grouping keeps stream identity and original score rows."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensorfold.cuda import sampling as cuda_sampling
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.gemma4.sm70.engine import Decoder
from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND, MODE_SERIAL


def stream(sid, **changes):
    base = {
        "sid": sid, "sampling": Sampling(299 + sid, 0.8 + sid * 0.4, 64, .91, .03),
        "done": False, "greedy": False, "constraint": None, "history": None, "probabilities": None,
        "forced": None, "out": [101], "count": 12, "counted": lambda _: None, "drafts": True, "stop_eos": False,
    }
    return SimpleNamespace(**(base | changes))


def test_only_adjacent_ordinary_spans_borrow_full_rows():
    decoder = object.__new__(Decoder)
    group = [
        stream(0), stream(1, greedy=True), stream(2), stream(3, sampling=Sampling(22, top_k=0)),
        stream(4, constraint=object()), stream(5, history=object()), stream(6, probabilities=object()),
        stream(7, greedy=True, forced=[23]), stream(8, sampling=Sampling(36, top_k=96)), stream(9, done=True),
        stream(10),
    ]
    decoder.streams = {s.sid: s for s in group if s.sid != 10}
    # The compact greedy segment is absent from the full gather. The two
    # eligible streams therefore own adjacent score spans even with that gap.
    fullrow = {g: i for i, g in enumerate(g for g in range(len(group)) if g != 1)}
    n = 3
    rows = torch.randn(len(fullrow) * n, 96)
    raw = rows.clone()
    packets = decoder._sample_packets(group, fullrow, rows, n)
    assert set(packets) == {0, 2}
    assert packets[0][2].base is packets[2][2].base
    for g, (_, scores, _, kept) in packets.items():
        assert scores.data_ptr() == rows[fullrow[g] * n].data_ptr()
        assert scores.shape == (n, rows.shape[1]) and kept == 72
    assert torch.equal(raw, rows)


@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_grouped_round_matches_independent_seeds_ties_and_request_failures(monkeypatch, n, bad):
    def validate_cpu_rows(rows, positions, sampling):
        # Exercise unchanged policy and choice on CPU. Native allocation,
        # current-stream synchronization and placement are separate tests.
        assert rows.ndim == 2 and rows.shape[0] == len(positions)
        cuda_sampling.validate_policy(positions, sampling)

    monkeypatch.setattr(cuda_sampling, "validate_rows", validate_cpu_rows)
    group = [stream(i) for i in range(3)]
    mode = MODE_SERIAL if n == 1 else MODE_ROUND
    entries = [(i, start, 101) for i, start in enumerate((57, 197, 123456))]
    rng = torch.Generator().manual_seed(199)
    rows = torch.randn(len(group) * n, 96, generator=rng)
    rows[:n].fill_(1)  # More tied IDs than fit in the provisional K64+8 packet.
    if bad < 0:
        rows[n:2 * n].fill_(bad)
    else:
        rows[n, 17] = bad
    complete = rows.clone()

    def baseline(g):
        start = entries[g][1]
        return cuda_sampling.sample_rows(rows[g * n:(g + 1) * n], list(range(start + 1, start + n + 1)),
                                         group[g].sampling)

    first, last = baseline(0), baseline(2)
    with pytest.raises(ValueError) as failure:
        baseline(1)
    proposals = None if n == 1 else torch.tensor([first[:-1], [1] * (n - 1), last[:-1]]).flatten()
    decoder = object.__new__(Decoder)
    decoder.e = SimpleNamespace(block=n)
    decoder.done = SimpleNamespace(synchronize=lambda: None)
    decoder.started = SimpleNamespace(elapsed_time=lambda _: 1.0)
    decoder.round_ms, decoder.costs, decoder.tokens_per_round = 1.0, {(mode, 3): 1.0}, 1.0
    decoder.streams = {s.sid: s for s in group}
    compact = torch.zeros((8, 3 * n, 3)) if mode == MODE_ROUND else None
    decoder.inflight = [(mode, 3, group, entries, [0, 1, 2], (compact, proposals, rows, mode == MODE_SERIAL), 0.0)]

    assert decoder._collect() == [(group[0], first), (group[1], None), (group[2], last)]
    assert group[1].done is True and group[1].error.args == failure.value.args
    assert not group[0].done and not group[2].done and decoder.inflight == []
    torch.testing.assert_close(rows, complete, rtol=0, atol=0, equal_nan=True)
