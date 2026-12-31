"""Gemma 4 launches that leave options out get the measured values (docs/recipes/gemma-4.md)."""

from __future__ import annotations

import pytest

from providerone import cli, families, hub
from providerone.families.gemma4 import CUDA_DRAFTER, cuda_serve_defaults
from providerone.families.gemma4.cuda import capacity, e2b_metadata

MEASURED = {"drafter_bits": 8, "draft_rows": 5}


def chosen(*flags):
    return cuda_serve_defaults(cli.build_parser().parse_args(["serve", "m", *flags]), "m")


@pytest.fixture
def checkpoint(monkeypatch):
    """A 26B NVFP4 checkpoint whose drafter has been downloaded; the test may change both."""
    state = {"dense": False, "method": "compressed-tensors", "cached": True}
    monkeypatch.setattr(families, "read_config", lambda _: {})
    monkeypatch.setattr(families, "quant_method", lambda _: state["method"])
    monkeypatch.setattr(e2b_metadata, "is_dense_gemma", lambda _: state["dense"])
    monkeypatch.setattr(hub, "cached", lambda _: state["cached"] or None)
    monkeypatch.setattr(hub, "_cached_weights_complete", lambda _: True)
    return state


def test_eight_gpus_serve_eight_requests():
    assert chosen("--tp", "8") == {"parallel": "8"}
    assert chosen("--tp", "8", "--parallel", "2") == {}


def test_one_gpu_drafts_with_the_measured_precision_and_rows(checkpoint, tmp_path, monkeypatch):
    assert chosen() == chosen("--drafter", CUDA_DRAFTER) == MEASURED
    assert chosen("--drafter-bits", "16") == {"draft_rows": 5}
    assert chosen("--draft-rows", "3") == {"drafter_bits": 8}
    for kind, expected in (("dflash", MEASURED), ("sparkulator", {})):
        monkeypatch.setattr(capacity, "companion_kind", lambda _, k=kind: k)
        assert chosen("--drafter", str(tmp_path)) == expected


def test_nothing_is_chosen_where_it_was_not_measured_or_nothing_drafts(checkpoint):
    assert chosen("--no-drafts") == chosen("--drafter", "none") == {}
    for name, value in (("cached", False), ("dense", True), ("method", "modelopt")):
        before = checkpoint[name]
        checkpoint[name] = value
        assert chosen() == {}, name
        checkpoint[name] = before


def test_only_values_that_change_are_named_at_startup(capsys):
    from types import SimpleNamespace

    args = SimpleNamespace(rank=0, draft_method="dspark", parallel=None)
    package = SimpleNamespace(cuda_serve_defaults=lambda args, _: {"draft_method": "dspark", "parallel": 16})
    cli._family_defaults(args, SimpleNamespace(package=package), "m")
    assert args.parallel == 16 and capsys.readouterr().out.strip().endswith("measured values: --parallel 16")
    cli._family_defaults(args, SimpleNamespace(package=package), "m")
    assert capsys.readouterr().out == ""
