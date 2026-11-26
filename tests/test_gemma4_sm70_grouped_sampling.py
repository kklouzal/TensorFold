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


def decoder_for(group, n):
    decoder = object.__new__(Decoder)
    decoder.e = SimpleNamespace(block=n, streams=3)
    decoder.done = SimpleNamespace(synchronize=lambda: None, record=lambda: None)
    decoder.started = SimpleNamespace(elapsed_time=lambda _: 1.0, record=lambda: None)
    decoder.round_ms = decoder.tokens_per_round = 1.0
    decoder.costs = {(MODE_SERIAL, 1): 1.0, (MODE_SERIAL, 3): 1.0, (MODE_ROUND, 3): 1.0}
    decoder.streams = {s.sid: s for s in group}
    return decoder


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
    packets = decoder._sample_packets(group, [0, 2, 9, 10], fullrow, rows, n)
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
    decoder = decoder_for(group, n)
    compact = torch.zeros((8, 3 * n, 3)) if mode == MODE_ROUND else None
    full = [0, 1, 2]
    decoder.inflight = [(mode, 3, group, entries, full, (compact, proposals, rows, mode == MODE_SERIAL), 0.0, full)]

    assert decoder._collect() == [(group[0], first), (group[1], None), (group[2], last)]
    assert group[1].done is True and group[1].error.args == failure.value.args
    assert not group[0].done and not group[2].done and decoder.inflight == []
    torch.testing.assert_close(rows, complete, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("kind", ["c1", "greedy", "grammar"])
def test_serial_collection_skips_packet_planning_without_multiple_eligible_streams(monkeypatch, kind):
    size = 1 if kind == "c1" else 3
    group = [stream(i, slot=i, prompt=[1, 2], drafts=False, greedy=kind != "c1",
                    full=kind != "greedy", grouped_sampling=kind == "c1",
                    constraint=SimpleNamespace(advance=lambda _: None) if kind == "grammar" else None)
             for i in range(size)]
    decoder = decoder_for(group, 1)
    rows = torch.zeros(size, 96)
    decoder.e.announce = lambda *args: (None, None, rows, True)
    monkeypatch.setattr(decoder, "_shape", lambda s, logits: logits)

    def unexpected(*args):
        pytest.fail("unqualified serial group planned a candidate packet")

    monkeypatch.setattr(decoder, "_sample_packets", unexpected)
    monkeypatch.setattr(cuda_sampling, "sample_rows", lambda rows, positions, sampling: [42])
    decoder._launch(group, {})
    assert decoder._collect() == [(s, [42]) for s in group]


@pytest.mark.parametrize("packet_error", [torch.OutOfMemoryError, RuntimeError])
def test_group_packet_oom_uses_the_original_request_error_boundary(monkeypatch, packet_error):
    group = [stream(i) for i in range(3)]
    decoder = decoder_for(group, 1)
    rows = torch.zeros(3, 96)
    full = [0, 1, 2]
    entries = [(i, 10 + i, 101) for i in full]
    decoder.inflight = [(MODE_SERIAL, 3, group, entries, full, (None, None, rows, True), 0.0, full)]
    failure = packet_error("group packet")
    request_failure = ValueError("individual sampler error")
    individual = []

    def grouped(*args):
        raise failure

    def sample(logits, positions, sampling):
        individual.append((logits.data_ptr(), positions, sampling))
        if sampling is group[1].sampling:
            raise request_failure
        return [42]

    monkeypatch.setattr(cuda_sampling, "_group_packet", grouped)
    monkeypatch.setattr(cuda_sampling, "sample_rows", sample)
    if packet_error is RuntimeError:
        with pytest.raises(RuntimeError) as error:
            decoder._collect()
        assert error.value is failure and not individual
    else:
        assert decoder._collect() == [(group[0], [42]), (group[1], None), (group[2], [42])]
        assert individual == [(rows[i].data_ptr(), [11 + i], group[i].sampling) for i in full]
        assert group[1].error is request_failure and not group[0].done and not group[2].done
