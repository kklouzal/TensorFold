"""Owner and stream contracts of the portable SM70 expert observer."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def observer_parts(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from tensorfold.cuda.sm70 import expert_observer as module

    calls = []
    now = [0.0]

    class Usage:
        counts = SimpleNamespace(device="test-device")

        def __init__(self, device, **geometry):
            assert device == "test-device" and geometry == dict(layers=30, experts=128, top_k=8)
            self.requested = 0
            self.ready = False

        def request_snapshot(self):
            self.requested += 1
            calls.append(("snapshot", self.requested))
            return True

        def poll_snapshot(self):
            if self.ready:
                value = self.requested
                return SimpleNamespace(tolist=lambda: value)

    class History:
        def record(self, raw):
            calls.append(("record", raw))
            return raw == 1

        def flush(self):
            calls.append("flush")

        def close(self):
            calls.append("close")

    monkeypatch.setattr(module, "ExpertUsage", Usage)
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    monkeypatch.setattr(module.torch.cuda, "current_stream", lambda device: SimpleNamespace(
        synchronize=lambda: calls.append(("fence", device))))
    return module, History(), now, calls


def test_observer_excludes_startup_and_drains_both_boundaries(observer_parts):
    module, history, now, calls = observer_parts
    observer = module.ExpertObserver("test-device", history, layers=30, experts=128, top_k=8, sample_every=1)
    assert observer.sample(module.PREFILL, may_copy=True) == 0
    assert observer.sample(module.DECODE, may_copy=True) == 0
    observer.resume_after_placement()
    with pytest.raises(RuntimeError, match="inactive and drained"):
        observer.resume_after_placement()
    now[0] = 60.0
    assert observer.sample(module.PREFILL, may_copy=False) == 1
    assert not calls
    assert observer.sample(module.DECODE, may_copy=True) == 2
    assert calls == [("snapshot", 1)]
    now[0] = 61.0
    observer.sample(module.PREFILL, may_copy=True)  # incomplete copy stays owned
    assert calls == [("snapshot", 1)]
    observer.usage.ready = True
    now[0] = 62.0
    observer.sample(module.PREFILL, may_copy=True)
    observer.pause_for_placement()                 # waits one write, then drains the final old-epoch counts
    assert observer.sample(module.DECODE, may_copy=True) == 0
    assert calls == [("snapshot", 1), ("record", 1), "flush", ("snapshot", 2), ("fence", "test-device"), ("record", 2)]
    observer.resume_after_placement()
    observer.finish()
    assert calls[-5:] == [("snapshot", 3), ("fence", "test-device"), ("record", 3), "flush", "close"]
    observer.finish()
    assert calls.count("close") == 1


def test_abort_unstarted_observer_owns_no_device_work(observer_parts):
    module, history, _now, calls = observer_parts
    with pytest.raises(ValueError, match="positive integer"):
        module.ExpertObserver("test-device", history, layers=30, experts=128, top_k=8, sample_every=False)
    observer = module.ExpertObserver("test-device", history, layers=30, experts=128, top_k=8)
    observer.abort_startup()
    with pytest.raises(RuntimeError, match="open"):
        observer.resume_after_placement()
    assert calls == ["close"]


def test_history_worker_failure_survives_close(observer_parts):
    module, history, now, calls = observer_parts
    error = OSError("history write failed")

    def fail(raw):
        assert raw == 1
        raise error

    history.record = fail
    observer = module.ExpertObserver("test-device", history, layers=30, experts=128, top_k=8)
    observer.resume_after_placement()
    now[0] = 60.0
    observer.sample(module.PREFILL, may_copy=True)
    observer.usage.ready = True
    now[0] = 61.0
    observer.sample(module.PREFILL, may_copy=True)
    with pytest.raises(OSError) as caught:
        observer.finish()
    assert caught.value is error and calls == [("snapshot", 1), "close"]
