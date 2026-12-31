"""Flash launch bounds and graph reuse follow live context, not allocated cache slots."""

import importlib
from types import SimpleNamespace

import pytest

from providerone.families.qwen4_exp.kv_formats import get_pair

from tests.test_cuda_geometry import Allocation, allocations  # noqa: F401 (pytest fixture)


def _kv(cache, bits):
    """A KV cache object over one allocation: bf16 (bits 16) or quantized codes with their scales."""

    return SimpleNamespace(k=cache, v=cache, ks=cache, vs=cache, quantized=bits != 16, bits=bits)


class Kernel:
    def __init__(self):
        self.calls = []
    def __getitem__(self, grid):
        def launch(*args, **kw):
            self.calls.append((grid, args, kw))
        return launch


@pytest.mark.torch
@pytest.mark.parametrize("slots", [8192, 262151])
@pytest.mark.parametrize("bucket", [True, False])
@pytest.mark.parametrize("bits", [16, 8, 4])
def test_actual_attention_callsite_bounds_short_request_launches(monkeypatch, allocations, slots, bucket, bits):  # noqa: F811
    mod = importlib.import_module("providerone.families.qwen4_exp.cuda.forward")
    attention = mod.attn_mod
    kernels = {name: Kernel() for name in ("_pool", "_scores", "_select", "_chunks", "_merge")}
    for name, kernel in kernels.items():
        monkeypatch.setattr(attention, name, kernel)
    tensor = Allocation((8, 8, 64), "bf16", "cpu")
    cfg = SimpleNamespace(heads=8, kv_heads=2, head_dim=64, index_heads=4, index_dim=128, eps=1e-6,
                          rope_attention_factor=1.0)
    weights = SimpleNamespace(cfg=cfg, inv_freq=SimpleNamespace(numel=lambda: 16))
    layer = SimpleNamespace(index=0, attn=SimpleNamespace(proj=None, q_scale=None, k_scale=None, iq_scale=None,
                                                         ik_scale=None, o=None))
    scratch = SimpleNamespace(qsa=True, nch=(slots+511)//512, nb=(slots+3)//4, budget=2048, ratio=4,
                              idw=2052, ids=None, nk=None, sparse=None, scores=None, po=None, pm=None, pl=None,
                              centroids=None, thresholds=None, out=tensor)
    buffers = SimpleNamespace(attn=scratch, h=tensor, attn_o=tensor,
                              mixed=tensor, xs_mixed=tensor, pa=tensor, q=tensor, iq=tensor,
                              gated=tensor, xs_gated=tensor, prefill=False, rotor_lookup=False)
    monkeypatch.setattr(mod, "_mm", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "_out_proj", lambda *a, **kw: None)
    monkeypatch.setattr(mod.glue, "attn_prep", lambda *a, **kw: None)
    monkeypatch.setattr(mod.glue, "attn_gate", lambda *a, **kw: None)
    ikc = Allocation((slots, 128), "bf16", "cpu")
    cache = Allocation((slots, 2, 64), "bf16", "cpu")
    # a graph passes its bucket; an eager call covers the stream's live context (8,184 committed + 8 rows)
    pooled = Allocation(((slots + 3) // 4, 128), "bf16", "cpu")
    st = SimpleNamespace(image_positions=None, rope_delta=0, att_index={0: 0}, kc=[_kv(cache, bits)],
                         ikc=[ikc], pooled=[pooled], pos_dev=None,
                         pos=8192 - 8 if not bucket else 100,
                         kv_key_bits=bits % 16, kv_value_bits=bits % 16,
                         kv_key_codec=0, kv_value_codec=0, kv_status=None)
    mod.attn_block(layer, weights, [(st, 0, 8)], buffers, 8, False, 8192 if bucket else None)
    assert kernels["_chunks"].calls[0][0] == (8, 2, 5)
    assert kernels["_scores"].calls[0][0] == (8, 32)
    assert kernels["_select"].calls[0][2]["BLOCK"] == 2048
    # Row strides stay tied to allocated storage even when launch grids shrink.
    assert kernels["_chunks"].calls[0][2]["NCH"] == scratch.nch
    assert kernels["_scores"].calls[0][1][4] == scratch.nb
    # the cache's width reaches the read and the merge (0: bf16, whose scales are never read)
    assert kernels["_chunks"].calls[0][2]["BITS"] == kernels["_merge"].calls[0][2]["BITS"] == bits % 16


@pytest.mark.torch
@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("rows", [1, 8])
def test_actual_graph_calls_recapture_when_live_context_crosses_bucket(monkeypatch, allocations, mtp, rows):  # noqa: F811
    mod = importlib.import_module("providerone.families.qwen4_exp.cuda.graphs")
    captures, computes = [], []
    monkeypatch.setattr(mod, "stage", lambda w, b, windows: [(windows[0][0], 0, len(windows[0][1]))])
    monkeypatch.setattr(mod, "mtp_stage", lambda b, windows: [(windows[0][0], 0, len(windows[0][1]))])
    def compute(*args, **kw):
        computes.append(kw.get("context"))
        return None
    monkeypatch.setattr(mod, "compute", compute)
    monkeypatch.setattr(mod, "mtp_compute", compute)
    events = []
    state = SimpleNamespace(pos=2000, mtp_len=2000, cur=[0], capacity=262151,
                            kv_identity=(get_pair("bf16").identity, "stored-basis-native64-v1"), version=0,
                            kv_status=None, kv_begin=lambda: events.append("begin"))
    engine = SimpleNamespace(w=SimpleNamespace(comm=None, meta={"indexer_history": "gpu"},
                                               cfg=SimpleNamespace(execution_dtype="bfloat16")), st=state,
                             buf=SimpleNamespace(logits=[0] * rows), mbuf=None, capacity=262151)
    monkeypatch.setattr(mod.torch.cuda, "graph_pool_handle", lambda: None)
    obj = mod.Graphs(engine)
    def capture(fn):
        captures.append(fn)
        fn()
        return SimpleNamespace(replay=lambda: events.append("replay"))
    obj._capture = capture
    for context in (2000, 8192 - rows, 8193 - rows, 9000, 10000, 0):
        state.pos = state.mtp_len = context
        if mtp:
            obj.mtp_forward([1] * rows, None)
        else:
            obj.forward([1] * rows)
    assert len(captures) == 2
    assert set(computes) == {8192, 16384}
    assert events == ["begin", "replay"] * 6
    assert obj.owners == (engine.w, state, engine.buf, engine.mbuf)


@pytest.mark.torch
@pytest.mark.parametrize("bits", [16, 8, 4])
def test_prompt_blocks_bound_their_launches_by_their_own_rows(monkeypatch, allocations, bits):  # noqa: F811
    mod = importlib.import_module("providerone.families.qwen4_exp.cuda.forward")
    attention = mod.attn_mod
    kernels = {name: Kernel() for name in ("_pool", "_scores", "_select", "_chunks", "_merge")}
    for name, kernel in kernels.items():
        monkeypatch.setattr(attention, name, kernel)
    slots, rows = 262151, 2 * mod.ATT_ROWS
    tensor = Allocation((rows, 8, 64), "bf16", "cpu")
    cfg = SimpleNamespace(heads=8, kv_heads=2, head_dim=64, index_heads=4, index_dim=128, eps=1e-6,
                          rope_attention_factor=1.0)
    weights = SimpleNamespace(cfg=cfg, inv_freq=SimpleNamespace(numel=lambda: 16))
    layer = SimpleNamespace(index=0, attn=SimpleNamespace(proj=None, q_scale=None, k_scale=None, iq_scale=None,
                                                         ik_scale=None, o=None))
    scratch = SimpleNamespace(qsa=True, nch=(slots + 511) // 512, nb=(slots + 3) // 4, budget=2048, ratio=4,
                              idw=2052, ids=None, nk=None, sparse=None, scores=None, po=None, pm=None, pl=None,
                              centroids=None, thresholds=None, out=tensor)
    buffers = SimpleNamespace(attn=scratch, mixed=tensor, xs_mixed=tensor, pa=tensor, q=tensor, iq=tensor,
                              gated=tensor, xs_gated=tensor, attn_o=tensor, prefill=True, rotor_lookup=False,
                              pos_blk=SimpleNamespace(fill_=lambda v: None))
    for name in ("_mm", "_out_proj"):
        monkeypatch.setattr(mod, name, lambda *a, **kw: None)
    for name in ("attn_prep", "attn_gate"):
        monkeypatch.setattr(mod.glue, name, lambda *a, **kw: None)
    cache = Allocation((slots, 2, 64), "bf16", "cpu")
    st = SimpleNamespace(image_positions=None, rope_delta=0, att_index={0: 0}, kc=[_kv(cache, bits)],
                         ikc=[Allocation((slots, 128), "bf16", "cpu")],
                         pooled=[Allocation(((slots + 3) // 4, 128), "bf16", "cpu")], pos_dev=None, pos=0, kv_key_bits=bits % 16, kv_value_bits=bits % 16,
                         kv_key_codec=0, kv_value_codec=0, kv_status=None)
    mod.attn_block(layer, weights, [(st, 0, rows)], buffers, rows, False)
    ends = [mod.ATT_ROWS, 2 * mod.ATT_ROWS]
    assert [call[0] for call in kernels["_scores"].calls] == [(mod.ATT_ROWS, -(-(e // 4) // 64)) for e in ends]
    assert [call[2]["BLOCK"] for call in kernels["_select"].calls] == [e // 4 for e in ends]
    assert all(call[0][2] <= 5 for call in kernels["_chunks"].calls)
    assert {call[2]["BITS"] for call in kernels["_chunks"].calls + kernels["_merge"].calls} == {bits % 16}
