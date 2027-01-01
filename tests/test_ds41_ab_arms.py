"""Experiment only: which native module a launch is made from while a variant is captured."""
from collections import Counter
from importlib import import_module
import os
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda import build
from providerone.cuda.sm70 import source_cache
from providerone.families.deepseek_v4.cuda import ab

# the modules of the arms, and one of the server's others
OWN = {"ds41_hc": "p1_ds41_hc_", "ds41_sparse_attention": "p1_ds41_sparse_attention_", "ds41_indexer": "p1_ds41_indexer_"}


@pytest.fixture
def wrappers(monkeypatch):
    """The wrappers over stand-in modules that know the prefix, files, flags and folder they were built with."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 0))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_70"])
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", "/shared")
    monkeypatch.setenv("PROVIDERONE_DS41_AB_EXT", "/arms")

    def load(prefix, sources, headers, *, seed, cuda_flags, source_root=ab.PACKAGE):
        files = [path.relative_to(source_root) for path in (*sources, *headers)]
        assert all((source_root / path).is_file() for path in files)
        return SimpleNamespace(prefix=prefix, root=source_root, files=files, flags=(seed, tuple(cuda_flags)),
                               folder=os.environ["TORCH_EXTENSIONS_DIR"])

    monkeypatch.setattr(source_cache, "load_extension", load)
    trims = []
    monkeypatch.setattr(build, "load", lambda name, **_: SimpleNamespace(
        prefix=name, folder=os.environ["TORCH_EXTENSIONS_DIR"], trim=lambda *streams: trims.append(streams)))
    modules = {name: import_module(f"providerone.cuda.sm70.{name}") for name in (*OWN, "ds41_fork")}
    cached = [module.extension for module in modules.values()]
    for call in cached:
        call.cache_clear()
    for module in modules.values():
        monkeypatch.setattr(module, "extension", module.extension)
    monkeypatch.setattr(ab, "current", "base")
    monkeypatch.setattr(ab, "calls", Counter())
    yield SimpleNamespace(modules=modules, load=load, trims=trims)
    for call in cached:
        call.cache_clear()


def test_every_variant_launches_its_own_modules_and_the_servers_otherwise(monkeypatch, wrappers):
    monkeypatch.setattr(ab, "VARIANTS", ["base", "sum", "permute", "edges", "eng", "none", "sum2", "permute3", "sum+eng",
                                         "sum+permute"])
    own = {name: wrappers.modules[name].extension() for name in OWN}
    ab.install()
    assert source_cache.load_extension is wrappers.load and os.environ["TORCH_EXTENSIONS_DIR"] == "/shared"
    runs = {"sum": {"ds41_hc": "sum"}, "sum2": {"ds41_hc": "sum2"}, "sum+eng": {"ds41_hc": "sum"},
            "permute": {"ds41_sparse_attention": "permute"}, "permute3": {"ds41_sparse_attention": "permute3"},
            "none": {"ds41_hc": "none", "ds41_sparse_attention": "none"},
            "sum+permute": {"ds41_hc": "sum", "ds41_sparse_attention": "permute"}}
    for variant in ab.VARIANTS:
        ab.choose(variant)
        assert ab.on("eng") == (variant in ("eng", "sum+eng")) and ab.on("edges") == (variant == "edges")
        for name, servers in own.items():
            used = wrappers.modules[name].extension()
            if (feature := runs.get(variant, {}).get(name)) is None:
                assert used is servers
                continue
            assert used.prefix == f"ab_{feature}_{OWN[name]}" and used.folder == "/arms"
            assert used.root == (ab.PACKAGE if feature == "none" else ab.PACKAGE / "arms" / feature.rstrip("23"))
            assert (used.files, used.flags) == (servers.files, servers.flags)
        assert {name for of, name in ab.calls if of == variant} == set(runs.get(variant, {}))


@pytest.mark.parametrize("capturing", (True, False))
def test_only_the_variant_edges_drops_a_captured_forks_spare_edges(monkeypatch, wrappers, capturing):
    monkeypatch.setattr(ab, "VARIANTS", ["base", "sum", "permute", "edges", "eng", "none"])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    ab.install()
    fork, waits = wrappers.modules["ds41_fork"], []
    main, side = SimpleNamespace(cuda_stream=1), SimpleNamespace(cuda_stream=2, wait_stream=waits.append)
    for variant in ab.VARIANTS:
        ab.choose(variant)
        fork.fork(side, main)
        assert waits.pop() is main and not waits
        dropped = variant == "edges" and capturing
        assert wrappers.trims == ([(2, 1)] if dropped else [])
        assert {name for of, name in ab.calls if of == variant} == ({"ds41_fork"} if dropped else set())
        wrappers.trims.clear()
    ab.choose("edges")
    module = fork.extension()
    assert module.prefix == "p1_ds41_fork_v1" and module.folder == "/arms"


def test_a_server_without_variants_keeps_its_modules_and_a_wrong_name_is_refused(monkeypatch, wrappers):
    before = {name: module.extension for name, module in wrappers.modules.items()}
    monkeypatch.setattr(ab, "VARIANTS", ["base"])
    ab.install()
    assert {name: module.extension for name, module in wrappers.modules.items()} == before
    monkeypatch.setattr(ab, "VARIANTS", ["base", "sums"])
    with pytest.raises(ValueError, match="sums"):
        ab.install()
    monkeypatch.setattr(ab, "VARIANTS", ["base", "eng+edges"])      # eng makes a fork that ds41_fork does not see
    with pytest.raises(ValueError, match="eng"):
        ab.install()


@pytest.mark.parametrize("feature, files", [
    ("sum", {"small_gather_lines.cuh", "small_gather_lines128.cuh", "sm70/ds41_hc.cu", "sm70/ds41_hc_launch.h"}),
    ("permute", {"sm70/ds41_sparse_attention.cu"})])
def test_an_arm_differs_from_the_servers_sources_only_where_its_branch_does(feature, files):
    root = ab.PACKAGE / "arms" / feature
    differ = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
              and path.read_bytes() != (ab.PACKAGE / path.relative_to(root)).read_bytes()}
    assert differ == files
