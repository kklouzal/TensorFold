from types import SimpleNamespace

import pytest


def decoder_at_boundary(monkeypatch):
    torch = pytest.importorskip("torch")
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder

    events = []
    device = object()
    decoder = object.__new__(Decoder)
    decoder.e = SimpleNamespace(part=None, layer_marks=None, image_features=None, tower_states={}, tower_spans={},
                                target=SimpleNamespace(device=device))
    decoder._broken = None
    decoder.streams, decoder.filling = {}, []
    decoder.inflight = decoder.ahead = decoder.split = decoder.finishing = decoder.timing = None
    decoder.timed = []

    def stream(bound_device):
        assert bound_device is device
        return SimpleNamespace(synchronize=lambda: events.append("fence"))

    monkeypatch.setattr(torch.cuda, "current_stream", stream)
    return decoder, events


def test_rebalance_drains_orphaned_run_ahead_before_retiring_timing(monkeypatch):
    decoder, events = decoder_at_boundary(monkeypatch)
    decoder.inflight = object()
    decoder.finishing = (None, None, None)
    decoder.timed = [object()]

    def collect():
        events.append("collect")
        decoder.inflight = None
        return []

    def absorb():
        assert decoder.finishing is None
        events.append("absorb")
        decoder.timed.clear()

    decoder._collect, decoder._absorb = collect, absorb
    decoder.drain_idle_work("expert placement")
    assert events == ["collect", "fence", "absorb"]
    assert decoder.inflight is None and not decoder.timed


@pytest.mark.parametrize("owner", ("streams", "filling", "split", "ahead", "finishing", "part", "tower_states"))
def test_rebalance_refuses_active_work_before_fencing(monkeypatch, owner):
    decoder, events = decoder_at_boundary(monkeypatch)
    if owner in ("streams", "tower_states"):
        getattr(decoder if owner == "streams" else decoder.e, owner)[0] = object()
    elif owner == "filling":
        decoder.filling.append(object())
    elif owner == "part":
        decoder.e.part = object()
    else:
        setattr(decoder, owner, object())

    with pytest.raises(RuntimeError, match="requires drained"):
        decoder.drain_idle_work("expert placement")
    assert events == []


def _engine_closing(decoder, events):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    engine = object.__new__(DS41Engine)
    engine.decoder, engine.pipes = decoder, SimpleNamespace(broken=None)
    engine._kv_persist = object()
    decoder.persist_prefixes = lambda persist: events.append("persist") or True
    return engine


def test_shutdown_persists_after_fencing_an_eos_orphaned_run_ahead_batch(monkeypatch):
    decoder, events = decoder_at_boundary(monkeypatch)
    decoder.inflight = object()          # the last reply ended on EOS after its successor was launched

    def collect():
        events.append("collect")
        decoder.inflight = None
        return []

    decoder._collect, decoder._absorb = collect, lambda: events.append("absorb")
    assert _engine_closing(decoder, events).before_close() is True
    assert events == ["collect", "fence", "absorb", "persist"]


@pytest.mark.parametrize("owner", ("streams", "split", "ahead"))
def test_shutdown_skips_the_image_while_work_remains(monkeypatch, capsys, owner):
    decoder, events = decoder_at_boundary(monkeypatch)
    if owner == "streams":
        decoder.streams[0] = object()
    else:
        setattr(decoder, owner, object())
    assert _engine_closing(decoder, events).before_close() is False
    assert events == [] and "not persisted (the decoder is not idle)" in capsys.readouterr().out
