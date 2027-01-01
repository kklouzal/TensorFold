"""Experiment only: which native module a launch is made from while a variant is captured."""
from contextlib import nullcontext
from importlib import import_module
import os
from types import SimpleNamespace

import pytest
import torch

from providerone.cuda.sm70 import source_cache
from providerone.families.deepseek_v4.cuda import ab

OWN = {"ds41_hc": "p1_ds41_hc_", "ds41_indexer": "p1_ds41_indexer_", "ds41_sparse_attention": "p1_ds41_sparse_attention_",
       "ds41_query": "p1_ds41_query_"}


@pytest.fixture
def wrappers(monkeypatch):
    """The four wrappers over stand-in modules that know the prefix, files, flags and folder they were built with."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 0))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_70"])
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", "/shared")
    monkeypatch.setenv("PROVIDERONE_DS41_AB_EXT", "/arms")
    ready = []

    def load(prefix, sources, headers, *, seed, cuda_flags, source_root=ab.PACKAGE):
        files = [path.relative_to(source_root) for path in (*sources, *headers)]
        assert all((source_root / path).is_file() for path in files)
        return SimpleNamespace(prefix=prefix, root=source_root, files=files, flags=(seed, tuple(cuda_flags)), MAILBOX_LINES=mail,
                               folder=os.environ["TORCH_EXTENSIONS_DIR"], prepare=lambda: ready.append(prefix))

    monkeypatch.setattr(source_cache, "load_extension", load)
    modules = {name: import_module(f"providerone.cuda.sm70.{name}") for name in OWN}
    mail = modules["ds41_query"].MAILBOX_LINES
    cached = [modules["ds41_indexer"]._ready, *(module.extension for module in modules.values())]
    for call in cached:
        call.cache_clear()
    for module in modules.values():
        monkeypatch.setattr(module, "extension", module.extension)
    monkeypatch.setattr(modules["ds41_indexer"], "_ready", modules["ds41_indexer"]._ready)
    monkeypatch.setattr(ab, "current", "base")
    yield SimpleNamespace(modules=modules, ready=ready, load=load)
    for call in cached:
        call.cache_clear()


def test_every_variant_launches_its_own_modules_and_the_servers_otherwise(monkeypatch, wrappers):
    monkeypatch.setattr(ab, "VARIANTS", ["base", "sum", "values", "tap", "qwin", "none", "sum2", "sum+values+tap+qwin"])
    own = {name: module.extension() for name, module in wrappers.modules.items()}
    ab.install("gpu")
    assert source_cache.load_extension is wrappers.load and os.environ["TORCH_EXTENSIONS_DIR"] == "/shared"
    changed = {"base": {}, "tap": {}, "sum": dict.fromkeys(("ds41_hc", "ds41_indexer"), "sum"),
               "sum2": dict.fromkeys(("ds41_hc", "ds41_indexer"), "sum2"), "values": {"ds41_sparse_attention": "values"},
               "qwin": {"ds41_query": "qwin"}, "none": dict.fromkeys(OWN, "none")}
    changed["sum+values+tap+qwin"] = changed["sum"] | changed["values"] | changed["qwin"]
    for variant in ab.VARIANTS:
        ab.choose(variant)
        for name, module in wrappers.modules.items():
            used = module.extension()
            if name == "ds41_indexer":
                assert module._ready("gpu") is used
            if name not in changed[variant]:
                assert used is own[name]
                continue
            feature = changed[variant][name]
            assert used.prefix == f"ab_{feature}_{OWN[name]}" and used.folder == "/arms"
            assert used.root == (ab.PACKAGE if feature == "none" else ab.PACKAGE / "arms" / feature.rstrip("2"))
            assert (used.files, used.flags) == (own[name].files, own[name].flags)
        assert {name for of, name in ab.calls if of == variant} == set(changed[variant])
    ab.choose("base")
    indexers = ["p1_ds41_indexer_", *(f"ab_{feature}_p1_ds41_indexer_" for feature in ("sum", "none", "sum2"))]
    assert wrappers.ready == indexers


def test_a_server_without_variants_keeps_its_modules_and_a_wrong_name_is_refused(monkeypatch, wrappers):
    before = {name: module.extension for name, module in wrappers.modules.items()}
    monkeypatch.setattr(ab, "VARIANTS", ["base"])
    ab.install("cpu")
    assert {name: module.extension for name, module in wrappers.modules.items()} == before and not wrappers.ready
    monkeypatch.setattr(ab, "VARIANTS", ["base", "sums"])
    with pytest.raises(ValueError, match="sums"):
        ab.install("gpu")


@pytest.mark.parametrize("feature", ["sum", "values", "qwin", "qwinup"])
def test_an_arm_differs_from_the_servers_sources_only_where_its_branch_does(feature):
    root = ab.PACKAGE / "arms" / feature
    differ = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
              and path.read_bytes() != (ab.PACKAGE / path.relative_to(root)).read_bytes()}
    query = {"sm70/ds41_query.cu", "sm70/ds41_query_launch.h", "sm70/ds41_row_ops.cuh"}
    assert differ == {"sum": {"small_gather_launch.h", "small_gather_lines128.cuh", "sm70/ds41_indexer.cu"},
                      "values": {"sm70/ds41_sparse_attention.cu"}, "qwin": query, "qwinup": query}[feature]
