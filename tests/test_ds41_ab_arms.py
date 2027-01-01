"""Experiment only: which native module a launch is made from while a variant is captured."""
from importlib import import_module
import os
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda.sm70 import source_cache
from providerone.families.deepseek_v4.cuda import ab

OWN = {"ds41_hc": "p1_ds41_hc_", "ds41_indexer": "p1_ds41_indexer_"}      # the module of the arms, and one of the server's others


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
    modules = {name: import_module(f"providerone.cuda.sm70.{name}") for name in OWN}
    cached = [module.extension for module in modules.values()]
    for call in cached:
        call.cache_clear()
    for module in modules.values():
        monkeypatch.setattr(module, "extension", module.extension)
    monkeypatch.setattr(ab, "current", "base")
    yield SimpleNamespace(modules=modules, load=load)
    for call in cached:
        call.cache_clear()


def test_every_variant_launches_its_own_modules_and_the_servers_otherwise(monkeypatch, wrappers):
    monkeypatch.setattr(ab, "VARIANTS", ["base", "sum", "eng", "sumfirst", "none", "sum2", "sum+eng"])
    own = {name: module.extension() for name, module in wrappers.modules.items()}
    ab.install()
    assert source_cache.load_extension is wrappers.load and os.environ["TORCH_EXTENSIONS_DIR"] == "/shared"
    runs = {"sum": "sum", "sumfirst": "sumfirst", "none": "none", "sum2": "sum2", "sum+eng": "sum"}
    for variant in ab.VARIANTS:
        ab.choose(variant)
        assert ab.on("eng") == (variant in ("eng", "sum+eng"))
        assert wrappers.modules["ds41_indexer"].extension() is own["ds41_indexer"]
        used = wrappers.modules["ds41_hc"].extension()
        if (feature := runs.get(variant)) is None:
            assert used is own["ds41_hc"]
        else:
            assert used.prefix == f"ab_{feature}_p1_ds41_hc_" and used.folder == "/arms"
            assert used.root == (ab.PACKAGE if feature == "none" else ab.PACKAGE / "arms" / feature.rstrip("2"))
            assert (used.files, used.flags) == (own["ds41_hc"].files, own["ds41_hc"].flags)
        assert {name for of, name in ab.calls if of == variant} == ({"ds41_hc"} if variant in runs else set())


def test_a_server_without_variants_keeps_its_modules_and_a_wrong_name_is_refused(monkeypatch, wrappers):
    before = {name: module.extension for name, module in wrappers.modules.items()}
    monkeypatch.setattr(ab, "VARIANTS", ["base"])
    ab.install()
    assert {name: module.extension for name, module in wrappers.modules.items()} == before
    monkeypatch.setattr(ab, "VARIANTS", ["base", "sums"])
    with pytest.raises(ValueError, match="sums"):
        ab.install()


@pytest.mark.parametrize("feature", ["sum", "sumfirst"])
def test_an_arm_differs_from_the_servers_sources_only_where_its_branch_does(feature):
    root = ab.PACKAGE / "arms" / feature
    differ = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
              and path.read_bytes() != (ab.PACKAGE / path.relative_to(root)).read_bytes()}
    assert differ == {"small_gather_lines.cuh", "small_gather_lines128.cuh", "sm70/ds41_hc.cu", "sm70/ds41_hc_launch.h"}
