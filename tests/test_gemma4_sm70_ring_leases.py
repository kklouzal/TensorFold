from types import SimpleNamespace

import pytest


def test_sliding_slots_lease_at_most_one_bank_per_live_request():
    pytest.importorskip("torch")
    from tensorfold.families.gemma4.sm70.rings import RingLeases

    rings = RingLeases(2, pad=4)
    assert rings.physical(4) == 2
    assert rings.bind(3) == 0
    assert rings.bind(1) == 1
    with pytest.raises(RuntimeError, match="cannot acquire"):
        rings.bind(2)
    with pytest.raises(RuntimeError, match="cannot release"):
        rings.release(4)
    assert rings.release(3) == 0
    with pytest.raises(RuntimeError, match="no active"):
        rings.physical(3)
    assert rings.bind(2) == 0
    with pytest.raises(RuntimeError, match="cannot acquire"):
        rings.bind(1)


def test_rebinding_pointer_columns_scrubs_only_retired_sliding_payload():
    torch = pytest.importorskip("torch")
    from tensorfold.families.gemma4.sm70.rings import SlidingRings

    rings = SlidingRings((0, 2), 3, 6, 16, 8, "cpu", physical_slots=2)
    fixed = SlidingRings((0, 2), 3, 6, 16, 8, "cpu")
    buffers = (rings.keys, rings.values, rings.positions)
    for active, inactive in zip(buffers, (fixed.keys, fixed.values, fixed.positions), strict=True):
        assert active[:, 0].is_contiguous() and active[0, 0].is_contiguous()
        assert inactive.is_contiguous() and not inactive[:, 0].is_contiguous()
    tables = rings.tables
    storage = tuple(table.data_ptr() for table in tables)
    for table in tables:
        table[1].fill_(99)  # this row belongs to a full-attention layer
    rings.bind(5, 0)
    rings.bind(3, 1)
    for buffer, table in zip(buffers, tables, strict=True):
        assert table[:, 5].tolist() == [buffer[0, 0].data_ptr(), 99, buffer[1, 0].data_ptr()]
        assert table[:, 3].tolist() == [buffer[0, 1].data_ptr(), 99, buffer[1, 1].data_ptr()]
        buffer.fill_(10)
    rings.keys[:, 0, 0].fill_(float("nan"))
    rings.values[:, 0, 0].fill_(float("inf"))
    rings.keys[:, 1, 0].fill_(-0.0)
    rings.values[:, 1, 0].fill_(-0.0)
    neighbour = (rings.keys[:, 1].view(torch.int16), rings.values[:, 1].view(torch.int16), rings.positions[:, 1])
    before_retire = tuple(plane.clone() for plane in neighbour)
    rings.retire(5, 0)
    assert torch.count_nonzero(rings.keys[:, 0]) == torch.count_nonzero(rings.values[:, 0]) == 0
    assert (rings.positions[:, 0] == -1).all()
    for table in tables:
        assert table[:, 5].tolist() == [0, 99, 0]
    for before, after in zip(before_retire, neighbour, strict=True):
        assert torch.equal(before, after)
    rings.bind(1, 0)
    assert tuple(table.data_ptr() for table in tables) == storage
    for buffer, table in zip(buffers, tables, strict=True):
        assert table[:, 1].tolist() == [buffer[0, 0].data_ptr(), 99, buffer[1, 0].data_ptr()]


def _admission_decoder():
    from tensorfold.families.gemma4.sm70.engine import Decoder

    decoder = object.__new__(Decoder)
    decoder._broken = None
    decoder.e = SimpleNamespace(limit=16, block=1, head=None)
    decoder._cap = lambda n: n
    decoder.filling = []
    decoder.next_id = 0
    return decoder


def test_bad_penalty_history_does_not_acquire_a_ring():
    from tensorfold.cuda.streams import Stream
    from tensorfold.engine.penalties import Penalties

    decoder = _admission_decoder()
    placed = []
    decoder.place = lambda *args: placed.append(args)
    stream = Stream([0, 1], 2, penalties=Penalties(repetition=1.1, prompt_length=3))
    with pytest.raises(ValueError, match="prompt length exceeds"):
        decoder.admit(stream)
    assert not placed and not decoder.filling and decoder.broken is None


def test_memory_wait_reuses_unmodified_request_history():
    from tensorfold.cuda.memory_gate import NoRoom
    from tensorfold.cuda.streams import Stream
    from tensorfold.engine.penalties import Penalties

    decoder = _admission_decoder()
    attempts = []

    def place(stream, _capacity, _reuse):
        attempts.append(stream.history)
        if len(attempts) == 1:
            raise NoRoom("fixture waiting for cache memory")

    decoder.place = place
    stream = Stream([0, 1], 2, penalties=Penalties(repetition=1.1, prompt_length=1))
    with pytest.raises(NoRoom):
        decoder.admit(stream)
    assert not decoder.filling and decoder.broken is None
    decoder.admit(stream)
    assert attempts[0] is attempts[1] is stream.history
    assert stream.history.count(1) == 1
    assert decoder.filling == [stream]
