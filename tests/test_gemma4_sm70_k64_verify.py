from types import SimpleNamespace

import pytest


def test_shortlist_routing_requires_an_exact_complete_supported_verify_bucket():
    pytest.importorskip('torch')
    from tensorfold.engine.exact_sampling import Sampling
    from tensorfold.families.gemma4.sm70.engine import Decoder, F_BATCH_K64
    from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND, MODE_SERIAL_TAPS

    calls = []
    d = object.__new__(Decoder)
    d.started = d.done = SimpleNamespace(record=lambda: None)
    d.e = SimpleNamespace(streams=16, _k64_landing=object(), announce=lambda *args: calls.append(args))
    d._mode = lambda count: MODE_ROUND
    default = Sampling(14, .83, 64, .92, .05)

    def group(width):
        return [SimpleNamespace(slot=i, prompt=[1, 2], out=[3], drafts=True, full=True, greedy=False,
                                constraint=None, history=None, probabilities=None, sampling=default)
                for i in range(width)]

    def launch(streams):
        calls.clear()
        d._launch(streams, {})
        assert len(calls) == 1
        return calls[0][4]

    for width in range(1, 17):
        assert launch(group(width)) == (F_BATCH_K64 if width in (4, 8, 16) else 0)
    for field, value in (('sampling', Sampling(14, .83, 0, .92, .05)),
                         ('sampling', Sampling(14, .83, 65, .92, .05)),
                         ('constraint', object()), ('history', object()), ('probabilities', object()),
                         ('greedy', True), ('full', False)):
        streams = group(4)
        setattr(streams[-1], field, value)
        assert launch(streams) == 0
    d._mode = lambda count: MODE_SERIAL_TAPS
    assert launch(group(4)) == 0
    d._mode = lambda count: MODE_ROUND
    d.e._k64_landing = None
    assert launch(group(4)) == 0


def test_rank_packets_preserve_exact_keyed_choice_and_reject_bad_rows():
    torch = pytest.importorskip('torch')
    import numpy as np
    from tensorfold.engine.exact_sampling import Sampling, choose_rows
    from tensorfold.families.gemma4.sm70 import shortlist as k64

    # Full-cutoff ties are larger than one shard's packet. Include signed zero,
    # masked columns, and finite negative values across all eight shard owners.
    full = torch.full((3, k64.WORLD * k64.SHARD), -torch.inf, dtype=torch.float32)
    for rank in range(k64.WORLD):
        start = rank * k64.SHARD
        full[0, start:start + 80] = 2.0
        full[1, start:start + 32] = -0.0 if rank % 2 else 0.0
        full[2, start:start + 64] = -torch.arange(64, dtype=torch.float32) + rank * 0.02
    positions = (0, 131071, 2**64 - 1)
    ids = np.broadcast_to(np.arange(full.shape[1], dtype=np.int64), full.shape)
    sampling = Sampling(806, .82, 64, .92, .02)

    def packets():
        return torch.stack(tuple(k64.rank_packet(shard.contiguous(), rank)
                                 for rank, shard in enumerate(full.split(k64.SHARD, dim=1))))

    assert k64.choose_packet(packets(), positions, sampling) == choose_rows(
        full.numpy(), ids, np.asarray(positions, dtype=np.uint64), sampling)
    for invalid in (torch.inf, torch.nan):
        full[1, -1] = invalid
        with pytest.raises(ValueError, match='NaN or positive infinity'):
            k64.choose_packet(packets(), positions, sampling)
    full[1].fill_(-torch.inf)
    with pytest.raises(ValueError, match='one finite score'):
        k64.choose_packet(packets(), positions, sampling)
