"""CPU checks of the opt-in small all-gather's configuration and Store rendezvous (no CUDA is used)."""

from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tensorfold.cuda import small_gather


@pytest.mark.skipif(sys.platform != "linux", reason="Linux small-gather cache integration")
@pytest.mark.parametrize("platform, capability, staged", [("linux", (7, 0), True),
                                                          ("linux", (8, 0), False),
                                                          ("win32", (7, 0), False)])
@pytest.mark.parametrize("configured_root", [True, False])
def test_small_gather_uses_stable_source_only_for_linux_sm70(monkeypatch, tmp_path, platform, capability,
                                                            staged, configured_root):
    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension
    from tensorfold.cuda import build

    original = Path(small_gather.__file__).with_name("small_gather.cu")
    expected = original.read_bytes()
    called, roots = [], []
    native = SimpleNamespace(max_capacity=small_gather.MAX_CAPACITY, max_bulk=small_gather.MAX_BULK)
    original_directory = cpp_extension._get_build_directory

    def mock_directory(name, *, verbose):
        assert name == "_sm70_staged" and not verbose
        directory = Path(original_directory(name, verbose=verbose)).resolve()
        roots.append(directory)
        return str(directory)

    def mock_load(name, sources, **options):
        assert name == "tf_small_gather_" + sha256(expected).hexdigest()[:20]
        assert options["need"] == (7, 0)
        assert options["extra_cuda_cflags"] == options["extra_cflags"] == ["-O3"]
        [source] = map(Path, sources)
        assert source.read_bytes() == expected
        called.append((source, source.stat().st_mtime_ns, options.get("build_directory")))
        return SimpleNamespace(SmallGather=native)

    if configured_root:
        monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "configured"))
    else:
        monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    monkeypatch.setattr(cpp_extension, "get_default_build_root", lambda: str(tmp_path / "default"))
    monkeypatch.setattr(cpp_extension, "_get_build_directory", mock_directory)
    monkeypatch.setattr(small_gather.sys, "platform", platform)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(build, "load", mock_load)
    try:
        for _ in range(2):
            small_gather.extension.cache_clear()
            small_gather.extension()
    finally:
        small_gather.extension.cache_clear()
    assert called[0] == called[1]
    source, _, directory = called[0]
    if staged:
        assert roots == [directory, directory] and directory.name == "_sm70_staged"
        if configured_root:
            assert directory.parent == tmp_path / "configured"
        else:
            assert directory.parent.parent == tmp_path / "default"
            assert directory.parent.name.startswith("py")
        assert source.is_relative_to(directory.parent / "_sm70_sources")
    else:
        assert not roots and source == original and directory is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux small-gather cache integration")
def test_small_gather_rejects_a_staged_build_link_to_the_legacy_root(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from tensorfold.cuda import build

    (tmp_path / "_sm70_staged").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 0))
    monkeypatch.setattr(build, "load", lambda *args, **kwargs: pytest.fail("staged build must remain isolated"))
    small_gather.extension.cache_clear()
    try:
        with pytest.raises(ValueError, match="requires an owned directory"):
            small_gather.extension()
    finally:
        small_gather.extension.cache_clear()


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


def test_each_open_has_its_own_store_namespace():
    first = small_gather.store_prefix("tf_nccl_uid", "a" * 32)
    second = small_gather.store_prefix("tf_nccl_uid", "b" * 32)
    assert first.startswith("tf_nccl_uid/small_gather/") and first != second
    for nonce in ("", "a/b", None):
        with pytest.raises(ValueError):
            small_gather.store_prefix("tf_nccl_uid", nonce)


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
