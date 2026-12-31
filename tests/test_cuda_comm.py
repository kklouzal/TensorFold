"""The CUDA communicator: NCCL only, and the ranks agree on their Store policy before any collective."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from providerone.cuda import comm  # noqa: E402


def test_open_comm_is_nccl_and_other_backends_are_refused(monkeypatch):
    made, calls = [], []
    class Owner:
        store = None
        def open(self, *args, **kwargs):
            calls.append((args, kwargs))
        def close(self, *, abort=False):
            calls.append(("close", abort))
    def constructor():
        owner = Owner()
        made.append(owner)
        return owner
    monkeypatch.setattr(comm, "NCCL", constructor)
    monkeypatch.delenv(comm.BACKEND_ENV, raising=False)
    assert comm.open_comm(0, 2, "192.0.2.1", 29551) is made[0]
    monkeypatch.setenv(comm.BACKEND_ENV, " NCCL ")
    assert comm.open_comm(1, 2, "192.0.2.1", 29551, timeout_s=900) is made[-1]
    assert calls[-1] == ((1, 2, "192.0.2.1", 29551), {"timeout_s": 900})
    monkeypatch.setenv(comm.BACKEND_ENV, "roce")
    with pytest.raises(ValueError, match="P1_COMM_BACKEND='roce': expected nccl"):
        comm.open_comm(0, 2, "192.0.2.1", 29551)
    assert len(made) == 2


class Store:
    def __init__(self, keys):
        self.keys = keys

    def set(self, key, value):
        self.keys[key] = value.encode()

    def get(self, key):
        return self.keys[key]


@pytest.mark.parametrize("other", ["nccl", "fast"])
def test_the_ranks_must_advertise_the_same_store_policy(monkeypatch, other):
    keys = {"p1_comm_backend/1": other.encode()}
    closed = []
    made = SimpleNamespace(rank=0, world=2, store=Store(keys), open=lambda *a, **k: None,
                           close=lambda **kwargs: closed.append(kwargs["abort"]))
    monkeypatch.setattr(comm, "NCCL", lambda *a, **k: made)
    monkeypatch.delenv(comm.BACKEND_ENV, raising=False)
    if other == "nccl":
        assert comm.open_comm(0, 2, "192.0.2.1", 29551) is made and keys["p1_comm_backend/0"] == b"nccl"
    else:
        with pytest.raises(RuntimeError, match="different communication or adaptive unique profile Store policies"):
            comm.open_comm(0, 2, "192.0.2.1", 29551)
        assert closed == [True]
