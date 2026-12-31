"""Gemma 4 CUDA RotorQuant full-attention KV: format identity, State storage and copies, admission and refusals.

CPU only: the State payloads are ordinary tensors, the copies are format-generic slicing, and admission is
header-only. The kernels' numerics are tested on the GPU (tests/cuda/test_gemma_rotorquant_attention.py).
"""

import importlib
import sys
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

from gemma_cuda_target_nvfp4_metadata_test import fixture

from providerone.cuda import capacity as common
from providerone.families.gemma4.cuda import capacity
from providerone.families.gemma4.cuda.state import (
    FULL_KV_FORMATS,
    ROTOR_GROUPS,
    State,
    capacity_bytes,
    full_format,
    full_row_bytes,
    widest_forward,
)
from providerone.families.gemma4.cuda.weights import Config

Q8, Q4 = "rotorquant8-norm", "rotorquant-iso64-norm4"


def config(layers=("sliding_attention",) * 5 + ("full_attention",)):
    return Config(hidden=2816, layers=len(layers), vocab=262144, heads=16, kv_heads=8, global_kv_heads=2,
                  head_dim=256, global_head_dim=512, intermediate=2112, moe_width=704, experts=128, top_k=8,
                  window=1024, max_position=262144, eps=1e-6, softcap=30.0, layer_types=tuple(layers),
                  rope_theta=1e4, global_rope_theta=1e6, global_rotary_fraction=0.25, vision_bidirectional=True)


def test_full_row_bytes_follow_layout_l1():
    c = config()
    # BF16: one raw row and an FP32 reciprocal RMS a head. RotorQuant: five 128-coordinate groups (rotated unit-RMS
    # V in R/U1/U2/U3 and post-RoPE K_R), each its packed codes and one FP32 scale.
    assert full_row_bytes(c) == 2 * (512 * 2 + 4) == 2056
    assert full_row_bytes(c, Q8) == 2 * ROTOR_GROUPS * (128 + 4) == 1320
    assert full_row_bytes(c, Q4) == 2 * ROTOR_GROUPS * (64 + 4) == 680
    assert full_format("bf16") is None
    assert (full_format(Q8).bits, full_format(Q8).codec) == (8, 8)
    assert (full_format(Q4).bits, full_format(Q4).codec) == (4, 3)
    # The sliding rings stay BF16: only the full layers' bytes change.
    ring = capacity_bytes(c, 262144, 1024) - 262144 * full_row_bytes(c)
    for name in (Q8, Q4):
        assert capacity_bytes(c, 262144, 1024, name) == ring + 262144 * full_row_bytes(c, name)


@pytest.mark.parametrize("name", ["rotorquant-iso64-norm4-h64", "rotorquant8", "fp16", "int8", "", None])
def test_other_formats_are_refused(name):
    with pytest.raises(ValueError, match="full-attention KV"):
        full_format(name)
    with pytest.raises(ValueError):
        State(config(), "cpu", 64, rows=16, kv_format=name)


def test_rotorquant_needs_the_512_wide_k_eq_v_head():
    c = Config(**{**config().__dict__, "global_head_dim": 256})
    with pytest.raises(ValueError, match="512-wide"):
        full_row_bytes(c, Q8)


def test_derived_global_caches_and_trig_tables_are_refused():
    with pytest.raises(ValueError, match="RotorQuant"):
        State(config(), "cpu", 64, rows=16, global_cache="k", cache_owner=object(), kv_format=Q8)
    for options in ({"global_cache": "kv"}, {"global_trig": True}):
        with pytest.raises(ValueError, match="BF16 raw rows"):
            capacity.check_rotor_options(Q4, **options)
    capacity.check_rotor_options("bf16", global_cache="kv", global_trig=True)


@pytest.mark.parametrize("name", FULL_KV_FORMATS)
def test_state_storage_snapshot_restore_and_archive_rows_are_format_generic(name):
    c = config()
    st = State(c, "cpu", 256, rows=16, kv_format=name)
    fmt = full_format(name)
    width = 512 if fmt is None else ROTOR_GROUPS * 128 * fmt.bits // 8
    assert st.raw.shape == (1, 256, 2, width)
    assert st.raw.dtype == (torch.bfloat16 if fmt is None else torch.uint8)
    assert st.inv.shape == ((1, 256, 2) if fmt is None else (1, 256, 2, ROTOR_GROUPS))
    assert st.nbytes == capacity_bytes(c, 256, 16, name) + st.pos.numel() * 4
    assert st.cache_group_bytes(16)["target_full"] == 16 * full_row_bytes(c, name)

    g = torch.Generator().manual_seed(1)

    def fill(t):
        if t.dtype == torch.uint8:
            t.copy_(torch.randint(0, 256, t.shape, generator=g, dtype=torch.uint8))
        else:
            t.copy_(torch.randn(t.shape, generator=g).to(t.dtype))

    for t in (st.raw, st.inv, st.keys, st.values):
        fill(t)
    st.advance(40)
    snap = st.snapshot()
    assert snap.kv_format == name
    saved = st.raw[:, :40].clone(), st.inv[:, :40].clone()
    fill(st.raw)
    fill(st.inv)
    st.restore(snap)
    assert torch.equal(st.raw[:, :40], saved[0]) and torch.equal(st.inv[:, :40], saved[1])
    # Archive export/import: the same rows through a poisoned destination.
    rows = st.cache_export_rows(8, 24, groups=("target_full",))["target_full"]
    other = State(c, "cpu", 256, rows=16, kv_format=name)
    other.poisoned = True
    other.cache_import_rows("target_full", 8, rows, 0, 16)
    other.cache_finish_restore(24)
    assert torch.equal(other.raw[:, 8:24], st.raw[:, 8:24]) and torch.equal(other.inv[:, 8:24], st.inv[:, 8:24])
    # A snapshot of another format is a different cache contract.
    for other_name in FULL_KV_FORMATS:
        if other_name != name:
            with pytest.raises(ValueError, match="cache contract"):
                State(c, "cpu", 256, rows=16, kv_format=other_name).restore(snap)


def _admit(monkeypatch, raw, headers, **options):
    # admit's lazy imports load with the real torch first: a module first imported under the stand-in below would
    # keep it after the test (later tests' sampling would see an empty torch).
    for name in ("providerone.cuda.sampling", "providerone.cuda.speculative"):
        importlib.import_module(name)
    full_format(Q8)
    metadata = ModuleType("providerone.checkpoint_metadata")
    metadata.read_config = lambda directory: raw
    monkeypatch.setitem(sys.modules, "providerone.checkpoint_metadata", metadata)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setattr(common, "headers", lambda directory: headers)

    def admitted(directory, context, explicit, torch, geometry, rule, *, weight_estimator,
                 device_workspace_bytes, host_workspace_bytes):
        return {"context_window": context, "geometry": geometry}

    monkeypatch.setattr(common, "admit", admitted)
    return capacity.admit("unused", 128, True, **options)


GEOMETRY = {"num_global_key_value_heads": 2, "global_head_dim": 512}


@pytest.mark.parametrize("name", [Q8, Q4])
@pytest.mark.parametrize("prepared", [False, True])
def test_admission_charges_the_format_for_live_state_archive_and_prepared_scratch(monkeypatch, name, prepared):
    raw, headers = fixture(**GEOMETRY)
    c = Config.from_dict(raw)
    options = {"prepare_global_prompt": True} if prepared else {}
    base = _admit(monkeypatch, raw, headers, keep=3, **options)
    plan = _admit(monkeypatch, raw, headers, keep=3, kv_dtype=name, **options)
    assert "kv_dtype" not in base and plan["kv_dtype"] == name
    rows = widest_forward(16)
    live = capacity_bytes(c, 128, rows, name)
    assert plan["prefix_cache_default_bytes"] == plan["prefix_cache_bytes"] == 3 * live
    assert base["prefix_cache_default_bytes"] == 3 * capacity_bytes(c, 128, rows)
    saved = 128 * (full_row_bytes(c) - full_row_bytes(c, name))   # one full layer in the tiny checkpoint
    scratch = 128 * 2 * (512 * 4 - 640 * 2) if prepared else 0
    # One live State and three archive copies (keep=3), the prepared scratch, plus the eight-bit codec tables.
    tables = capacity.ROTOR_TABLE_BYTES if name == Q8 else 0
    assert base["geometry"].needed(128) - plan["geometry"].needed(128) == 4 * saved + scratch - tables


def test_admission_refuses_rotorquant_outside_ct_numerics_and_with_derived_tables(monkeypatch):
    raw, headers = fixture(**GEOMETRY)
    for options in ({"global_trig": True}, {"global_cache": "k"}):
        with pytest.raises(ValueError, match="BF16 raw rows"):
            _admit(monkeypatch, raw, headers, kv_dtype=Q8, **options)
    with pytest.raises(ValueError, match="full-attention KV"):
        _admit(monkeypatch, raw, headers, kv_dtype="rotorquant-iso64-norm4-h64")
    from gemma_cuda_target_metadata_test import inventory, tiny_config
    affine = tiny_config()
    affine["text_config"].update(GEOMETRY)
    _, where = inventory(affine)
    affine_headers = {name: {"dtype": value[3], "shape": value[4]} for name, value in where.items()}
    with pytest.raises(ValueError, match="compressed-tensors"):
        _admit(monkeypatch, affine, affine_headers, kv_dtype=Q8)


def _target(**options):
    from types import SimpleNamespace

    from providerone.families.gemma4.cuda.forward import Gemma4Target
    c = config()
    weights = SimpleNamespace(numerics="ct_nvfp4", config=c, norm=torch.ones(c.hidden),
                              embed=SimpleNamespace(weight=torch.zeros(4, c.hidden)))
    return Gemma4Target(weights, **options)


@pytest.mark.parametrize("name", [Q8, Q4])
def test_target_owns_tables_format_tagged_states_and_the_rotated_prompt_scratch(name):
    target = _target(kv_dtype=name, prepare_global_prompt=True, prompt_context=256)
    assert target.kv_dtype == name and target._rotor.bits == full_format(name).bits
    assert (target._rotor.centroids is None) is (name == Q4)
    assert target._global_prompt_scratch.shape == (256, 2, 640)
    assert target._global_prompt_scratch.dtype == torch.bfloat16
    state = target.make_state(256, rows=16)
    assert state.kv_format == name and state.raw.dtype == torch.uint8
    with pytest.raises(ValueError, match="admitted scratch context"):
        target.make_state(128)
    for other in (State(config(), "cpu", 256, rows=16), State(config(), "cpu", 256, rows=16,
                                                              kv_format=Q4 if name == Q8 else Q8)):
        with pytest.raises(ValueError, match="cache policy"):
            target.forward([1], other)
        with pytest.raises(ValueError, match="this target's state"):
            target.forward_staged(torch.ones(1, dtype=torch.int32), other, chunks=1)
    with pytest.raises(ValueError, match="cache policy"):
        _target().forward([1], state)
    bf16 = _target(prepare_global_prompt=True, prompt_context=256)
    assert bf16.kv_dtype == "bf16" and bf16._rotor is None and len(bf16._global_prompt_scratch) == 2
    assert bf16.make_state(256).kv_format == "bf16"


def test_target_refuses_rotorquant_with_derived_tables():
    with pytest.raises(ValueError, match="BF16 raw rows"):
        _target(kv_dtype=Q8, global_trig=True, prompt_context=256)
    with pytest.raises(ValueError, match="BF16 raw rows"):
        _target(kv_dtype=Q8, global_cache="k")
