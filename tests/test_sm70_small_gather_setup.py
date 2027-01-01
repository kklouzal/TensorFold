"""CPU checks of the opt-in small all-gather's configuration and Store rendezvous (no CUDA is used)."""

import pytest

from providerone.cuda import small_gather


@pytest.mark.parametrize("raw,expected", [("", 0), ("  ", 0), ("0", 0), ("8", 8), ("131072", 131072),
                                          (str(small_gather.MAX_CAPACITY), small_gather.MAX_CAPACITY)])
def test_capacity_accepts_zero_and_multiples_of_eight_up_to_the_ceiling(monkeypatch, raw, expected):
    monkeypatch.setenv(small_gather.ENV, raw)
    assert small_gather.configured_capacity() == expected


@pytest.mark.parametrize("raw", [str(small_gather.MAX_CAPACITY + 8), str(1 << 30), "12", "-8", "abc", "8.0"])
def test_capacity_rejects_values_outside_the_contract(monkeypatch, raw):
    monkeypatch.setenv(small_gather.ENV, raw)
    with pytest.raises(ValueError, match=small_gather.ENV):
        small_gather.configured_capacity()


def test_mailbox_bytes_are_two_parities_of_sixteen_byte_lines():
    assert small_gather.mailbox_bytes(8, 131072) == 2 * 8 * (131072 // 8) * 16 == 4 * 1024 * 1024


@pytest.mark.parametrize("world,raw,expected", [(8, "", 1638400), (6, "", 1638336), (7, "", 1638336), (8, "0", 0),
                                                (8, "128", 128), (8, str(small_gather.MAX_BULK), small_gather.MAX_BULK)])
def test_bulk_capacity_defaults_to_160_rows_of_2560_and_accepts_zero(monkeypatch, world, raw, expected):
    monkeypatch.setenv(small_gather.BULK_ENV, raw)
    assert small_gather.configured_bulk(world) == expected


@pytest.mark.parametrize("raw", ["64", "-128", "abc", str(small_gather.MAX_BULK + 128)])
def test_bulk_capacity_rejects_values_outside_the_contract(monkeypatch, raw):
    monkeypatch.setenv(small_gather.BULK_ENV, raw)
    with pytest.raises(ValueError, match=small_gather.BULK_ENV):
        small_gather.configured_bulk(8)


def test_bulk_mailbox_bytes_at_the_default_on_the_v100_cube_mesh():
    # 3 transit regions (non-neighbours per rank): 2 x (8 x 4 x 204800 + 8 x 102400) + flags 2 x 8 x 5 x 4 x 4.
    assert small_gather.bulk_mailbox_bytes(8, 1638400, 3) == 14745600 + 1280
    # wide (FP32 sums): phase-2 slots of 204800 bytes.
    assert small_gather.bulk_mailbox_bytes(8, 1638400, 3, wide=True) == 16384000 + 1280


def test_hier128_mailbox_bytes_at_64_rows_on_eight_ranks():
    # 64 rows x 22 line pairs of 60 columns: slots of 2816 lines, 2 x (4 + 1 + 4 / 2) of them, 3 x 4 x 64 lines of a row each
    # (two parities of logits, one of gates), and the 24-byte state.
    assert small_gather.hier128_mailbox_bytes(8, 64, 5120) == (2 * 7 * 2816 + 3 * 4 * 64) * 128 + 24
    # FP16 parts take half the lines: 320 rows want the slots of 160 FP32 ones, 128 rows those of these 64, 1 row 24 lines.
    assert small_gather.hier128_mailbox_bytes(8, 64, 5120, 320) == small_gather.hier128_mailbox_bytes(8, 160, 5120)
    assert small_gather.hier128_mailbox_bytes(8, 64, 5120, 128) == small_gather.hier128_mailbox_bytes(8, 64, 5120)
    assert small_gather.hier128_mailbox_bytes(8, 1, 5120, 3) == (2 * 7 * 72 + 3 * 4 * 1) * 128 + 24


def test_gather128_mailbox_bytes_at_the_decode_indexers_capacity():
    # 64 rows of 69 lines with 120 payload bytes: 2 parities x 8 ranks' slots of 4,416 lines, and the 16-byte state.
    assert small_gather.gather128_mailbox_bytes(8, 64 * 69 * 120) == 2 * 8 * 4416 * 128 + 16
    assert small_gather.gather128_mailbox_bytes(8, 121) == 2 * 8 * 2 * 128 + 16         # a begun line is a whole one


def test_half128_mailbox_bytes_of_the_query_launch():
    # 64 rows of 1,792 FP16 values, 56 a line: 2 parities of 2,048 lines, and the 8-byte state.
    from providerone.cuda.sm70 import ds41_query

    assert ds41_query.MAILBOX_LINES == 64 * 32
    assert small_gather.half128_mailbox_bytes(ds41_query.MAILBOX_LINES) == 512 * 1024 + 8


def test_each_open_has_its_own_store_namespace():
    first = small_gather.store_prefix("p1_nccl_uid", "a" * 32)
    second = small_gather.store_prefix("p1_nccl_uid", "b" * 32)
    assert first.startswith("p1_nccl_uid/small_gather/") and first != second
    for nonce in ("", "a/b", None):
        with pytest.raises(ValueError):
            small_gather.store_prefix("p1_nccl_uid", nonce)


class _Store:
    """Non-blocking stand-in: a missing key fails the test instead of waiting for a timeout."""

    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = value.encode() if isinstance(value, str) else bytes(value)

    def get(self, key):
        return self.values[key]


class _Native:
    released, split = 0, 4

    def __init__(self, rank, world, capacity):
        self.rank = rank

    def pci_bus_id(self):
        return f"0000:{self.rank + 1:02X}:00.0"

    def handle(self):
        return bytes(64)

    def connect(self, *args):
        raise AssertionError("no plan exists when a peer failed")

    def release(self):
        type(self).released += 1


class _Extension:
    SmallGather = _Native


def test_local_setup_failure_publishes_markers_so_peers_return_none_without_waiting(monkeypatch):
    store, nonce, world, capacity = _Store(), "c" * 32, 2, 4096
    prefix = small_gather.store_prefix("key", nonce)
    store.set(prefix + "capacity/1", f"{capacity}/0")  # The peer reached the rendezvous first (no bulk mailbox).

    def broken():
        raise RuntimeError("extension build failed")

    monkeypatch.setattr(small_gather, "extension", broken)
    with pytest.raises(RuntimeError, match="extension build failed"):
        small_gather.open_small_gather(store, "key", 0, world, capacity, nonce)
    assert store.get(prefix + "topology/0") == b"failed"
    assert store.get(prefix + "handle/0") == b""
    assert store.get(prefix + "ok/0") == b"0"

    monkeypatch.setattr(small_gather, "extension", lambda: _Extension)
    monkeypatch.setattr(small_gather, "nvlink_neighbours", lambda bus: ["0000:01:00.0"])
    before = _Native.released
    assert small_gather.open_small_gather(store, "key", 1, world, capacity, nonce) is None
    assert store.get(prefix + "ok/1") == b"0" and _Native.released == before + 1
    # A later open (new nonce) never reads these keys.
    assert not any(key.startswith(small_gather.store_prefix("key", "d" * 32)) for key in store.values)


def test_mismatched_capacity_fails_every_rank_before_native_setup(monkeypatch):
    store, nonce = _Store(), "e" * 32
    prefix = small_gather.store_prefix("key", nonce)
    store.set(prefix + "capacity/1", "8")
    monkeypatch.setattr(small_gather, "extension", lambda: pytest.fail("native setup must not start"))
    with pytest.raises(RuntimeError, match="different"):
        small_gather.open_small_gather(store, "key", 0, 2, 16, nonce)


def test_extension_builds_from_a_content_addressed_copy_keyed_by_source_and_flags(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    installed = Path(small_gather.__file__).parent
    name, staged = small_gather._staged()
    staged = [Path(path) for path in staged]
    assert [path.name for path in staged] == ["small_gather.cpp", "small_gather.cu"]
    root = staged[0].parent
    assert root.parent == tmp_path / "_sm70_sources" and all(path.parent == root for path in staged)
    for path in [*staged, root / "small_gather_launch.h"]:
        assert path.read_bytes() == (installed / path.name).read_bytes()
    before = [path.stat().st_mtime_ns for path in staged]
    # Same bytes (e.g. a new image with a fresh install mtime): same module name, same paths, untouched mtimes.
    assert small_gather._staged() == (name, [str(path) for path in staged])
    assert [path.stat().st_mtime_ns for path in staged] == before
    monkeypatch.setattr(small_gather, "_FLAGS", ["-O2"])
    other, sources = small_gather._staged()
    assert other != name and other.startswith("p1_small_gather_") and sources == [str(path) for path in staged]
