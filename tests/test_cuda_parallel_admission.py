"""Concurrent CUDA engines pass the one startup admission before loading, and two ranks agree on their streams."""

import importlib
from types import SimpleNamespace

import pytest

from tests.test_cuda_capacity import HEAD, Loaded, checkpoint, construct, fake_runtime, small_config  # noqa: F401
from tests.test_cuda_geometry import Allocation, allocations, bytes_in  # noqa: F401

WEIGHTS = HEAD


def start(family, path, requested, explicit, world, streams, rank=0):
    obj, _ = construct(family, path, requested, explicit, world, rank)
    kw = dict(tp=world, rank=rank, master="example", context_explicit=explicit, streams=streams)
    if family == "linear":
        return obj, lambda: obj.__init__(path, None, context=requested, **kw)
    return obj, lambda: obj.__init__(path, max_len=requested, depth=3, **kw)


@pytest.mark.torch
@pytest.mark.parametrize("family,world", [("linear", 1), ("linear", 2), ("indexed", 1)])
def test_parallel_startup_is_admitted_before_any_load(tmp_path, fake_runtime, family, world):  # noqa: F811
    checkpoint(tmp_path, small_config(), WEIGHTS)
    calls, _ = fake_runtime
    obj, go = start(family, tmp_path, None, None, world, 4)
    with pytest.raises(Loaded):
        go()
    assert len(calls) == 1
    plan = obj.capacity_plan
    assert plan is not None and 0 < plan["context_window"] <= 65536
    assert plan["serving_peak_bytes_estimate"] <= plan["budget_bytes"]


@pytest.mark.torch
@pytest.mark.parametrize("family,world", [("linear", 1), ("linear", 2), ("indexed", 1)])
def test_parallel_window_that_cannot_fit_every_stream_is_refused_before_loading(tmp_path, monkeypatch, fake_runtime,  # noqa: F811
                                                                                family, world):
    from providerone.cuda.geometry import indexed_stream_geometry, multi_graph_request, stream_geometry
    from providerone.families.qwen4_exp.cuda.prompt_plan import POINTS
    checkpoint(tmp_path, small_config(), WEIGHTS)
    calls, capacity = fake_runtime
    # one GPU: the window is what one stream reaches beside the others' first rows; two ranks: every stream's;
    # Flash Next's concurrent rounds also plan their captured graphs' budget
    four = (stream_geometry(small_config(), world, 4, 8, first=256 if world == 1 else None) if family == "linear"
            else indexed_stream_geometry(small_config(), 4, 4, 8, mtp=True, points=POINTS,
                                         graph_bytes=(multi_graph_request() or 0)))
    budget = four.needed(12000) + 32768                   # the streams fit 12,000 tokens, not 60,000
    monkeypatch.setattr(capacity, "available_bytes", lambda t: budget)
    _, go = start(family, tmp_path, 60000, True, world, 4)
    with pytest.raises(ValueError, match="largest fitting"):
        go()
    assert not calls
    obj, go = start(family, tmp_path, None, None, world, 4)
    with pytest.raises(Loaded):
        go()
    assert 12000 <= obj.capacity_plan["context_window"] < 60000
    _, fits = start(family, tmp_path, 12000, True, world, 4)
    with pytest.raises(Loaded):
        fits()


@pytest.mark.torch
@pytest.mark.parametrize("vram_experts,graphs,planned", [(None, True, True), (None, False, False),
                                                         (1.0, True, False)])
def test_concurrent_admission_plans_graph_memory_only_where_rounds_are_captured(tmp_path, monkeypatch,
                                                                              fake_runtime,  # noqa: F811
                                                                              vram_experts, graphs, planned):
    """Flash Next's concurrent decoder plans PROVIDERONE_MULTI_GRAPH_MIB only when it can capture its rounds: experts
    read through a host cache (--vram-experts) decline capture, so admission keeps that memory for the caches."""

    from providerone.cuda import geometry
    from providerone.families.qwen4_exp import ram_experts

    class Planned(Exception):
        pass

    checkpoint(tmp_path, small_config(), WEIGHTS)
    seen = []

    def plan(*args, **kwargs):                           # the admitted geometry's graph budget, then stop
        seen.append(kwargs["graph_bytes"])
        raise Planned

    layout = SimpleNamespace(transform=lambda rule: rule, format="mlx", **dict.fromkeys(
        ("host_bytes", "metadata_host_bytes", "staging_bytes", "control_host_bytes", "loading_bytes", "gpu_bytes",
         "metadata_device_bytes", "control_device_bytes"), 0))
    monkeypatch.setattr(geometry, "indexed_stream_geometry", plan)
    monkeypatch.setattr(ram_experts, "check", lambda *args, **kwargs: None)
    monkeypatch.setattr(ram_experts, "layout", lambda *args, **kwargs: layout)
    monkeypatch.setattr(ram_experts, "plan_scratch", lambda *args, **kwargs: (0, 0))
    obj, _ = start("indexed", tmp_path, None, None, 1, 4)
    with pytest.raises(Planned):
        obj.__init__(tmp_path, max_len=None, depth=3, streams=4, graphs=graphs, vram_experts=vram_experts)
    assert seen == [(geometry.multi_graph_request() or 0) if planned else 0]


def test_stream_geometry_counts_every_stream_and_kept_prompt_end():
    from providerone.cuda.geometry import draft_geometry, indexed_stream_geometry, stream_geometry
    text = small_config()
    for make in (lambda n, keep: stream_geometry(text, 1, n, keep),
                 lambda n, keep: indexed_stream_geometry(text, n, 4, keep, mtp=True)):
        grow = [make(n, 8).bytes_at(65536) - make(n, 8).bytes_at(32768) for n in (2, 4, 8)]
        assert grow[0] < grow[1] < grow[2]
        assert make(4, 8).bytes_at(32768) > make(4, 0).bytes_at(32768)
    draft = dict(num_hidden_layers=2, num_key_value_heads=2, head_dim=64, hidden_size=512, intermediate_size=1024,
                 sliding_window=2048)
    single = draft_geometry(draft, 1, 12, bounded=True)
    assert draft_geometry(draft, 1, 12, bounded=True, streams=1, kept=0).bytes_at(9000) == single.bytes_at(9000)
    assert draft_geometry(draft, 1, 12, bounded=True, streams=4, kept=9).bytes_at(9000) > 4 * single.bytes_at(9000) // 2


@pytest.mark.torch
@pytest.mark.parametrize("streams", [2, 5])
@pytest.mark.parametrize("prefill_rows", [2048, 4096])
@pytest.mark.parametrize("kv_dtype,bits", [("bf16", 16), ("int8", 8), ("int4", 4)])
def test_flash_parallel_decoder_allocations_are_budgeted(monkeypatch, allocations, streams, kv_dtype,  # noqa: F811
                                                         bits, prefill_rows):
    arrays, fake = allocations
    state = importlib.import_module("providerone.families.qwen4_exp.cuda.state")
    for mod in (state, state.gdn_mod, state.attn_mod, state.moe_mod, state.kvcache):
        monkeypatch.setattr(mod, "torch", fake)
    multi = importlib.import_module("providerone.families.qwen4_exp.cuda.multi")
    # Record the round's replay scratch too, and let the production owner walk
    # recognize allocation-only tensors rather than silently counting zero.
    monkeypatch.setattr(multi.gdn_multi, "torch", fake)
    monkeypatch.setattr(multi, "torch", SimpleNamespace(**vars(fake), Tensor=Allocation))
    text = {"hidden_size": 512, "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64,
            "num_hidden_layers": 4, "layer_types": ["linear_attention", "full_attention"] * 2,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "vocab_size": 1024, "hc_count": 4}
    cfg = SimpleNamespace(hidden=512, streams=4, conv_kernel=4, conv_dim=1024, nk=2, nv=4, dk=128, dv=128,
                          kv_heads=2, head_dim=64, index_dim=128, index_ratio=4, ple_kernel=4, ngram_size=3,
                          ple_layers=[], heads=8, index_heads=4, index_budget=2048, low=320, experts=8, top_k=2,
                          moe_width=512, shared_width=512, heads_per_ngram=8, ple_dim=512, eos=(0,))
    weights = SimpleNamespace(cfg=cfg, device="cpu", layers=[SimpleNamespace(index=i, linear=i % 2 == 0,
                                                                          moe=SimpleNamespace(experts=SimpleNamespace(kernel="qmm")))
                                                             for i in range(4)],
                              mtp=SimpleNamespace(), meta={"world": 1}, head=SimpleNamespace(n=1024), comm=None,
                              draft_ids=None, x3=None, positions=None)  # Unbound positions; grouped Q4, no EXL3/HC owners.
    slots, depth, keep = 65536, 3, 8
    from providerone.cuda.geometry import indexed_prompt_bytes, indexed_stream_geometry, kv_bytes
    from providerone.families.qwen4_exp.cuda.prompt_plan import CUTS, POINTS
    assert POINTS == CUTS + 1                    # a piece ends at the point past CUTS, kept too
    workspace = indexed_prompt_bytes(text, prefill_rows)
    dec = multi.MultiDecoder(weights, slots=streams, capacity=slots, depth=depth, keep=keep,
                             kv_dtype=kv_dtype, prefill_rows=prefill_rows, workspace_bytes=workspace)
    assert dec.memory_gate.reserve >= workspace
    one = dec.free[0]
    rows, linear = streams * (depth + 1), 2
    assert dec.converged and dec.gdn.lin == linear
    assert dec.gdn.q.shape == (rows, cfg.nk, cfg.dk)
    assert dec.gdn.k.shape == (2, linear, rows, cfg.nk, cfg.dk)
    assert dec.gdn.v.shape == (2, linear, rows, cfg.nv, cfg.dv)
    assert all(any(owner is array for array in arrays)
               for owner in (dec.gdn.q, dec.gdn.k, dec.gdn.v, dec.gdn.g, dec.gdn.beta))
    assert dec.slot_bytes == bytes_in(list(multi._tensors(one))) > 0
    assert dec.buf.hc_plans is None and dec.mbuf.hc_plans is None
    snapshot = bytes_in([one.rec]) // 2 + bytes_in([one.conv, one.ple_tail])
    first = [t for t in arrays if t.shape[:2] == (multi.FIRST, cfg.kv_heads)]     # K and V: two layers and the MTP's
    assert len(dec.free) == streams and all(st.kv_dtype == kv_dtype for st in dec.free)
    assert bytes_in(first) == streams * 3 * 2 * multi.FIRST * cfg.kv_heads * kv_bytes(cfg.head_dim, bits)
    # one stream grown to the window beside the others' first rows
    used = (bytes_in(arrays) - one.cache_bytes(multi.FIRST) + one.cache_bytes(slots)
            + (keep + streams * POINTS) * snapshot)      # kept, and every filling stream's piece copies (CUTS + end)
    estimated = indexed_stream_geometry(text, streams, depth + 1, keep, mtp=True, kv_bits=bits,
                                        prefill_rows=prefill_rows, points=POINTS).bytes_at(slots)
    assert used <= estimated


def handshake(monkeypatch, path, rank, **kw):
    """The settings row a rank sends in the two-rank handshake (the constructor stops right after sending it)."""
    import torch.distributed as dist
    from providerone.families.qwen3_5.cuda.engine import Qwen27Engine

    class Sent(Exception):
        pass

    rows = []

    def gather(recv, send):
        rows.append(send.clone())
        raise Sent

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    obj = Qwen27Engine.__new__(Qwen27Engine)
    with pytest.raises(Sent):
        obj.__init__(path, None, tp=2, rank=rank, master="example", **kw)
    return rows[0]


@pytest.mark.torch
@pytest.mark.parametrize("peer", [dict(streams=4), dict(streams=2, context=8192, context_explicit=True),
                                  dict(streams=2, keep=6)])
def test_two_ranks_with_different_streams_or_context_refuse_to_start(tmp_path, monkeypatch, fake_runtime,  # noqa: F811
                                                                     peer):
    import torch
    import torch.distributed as dist
    from providerone.families.qwen3_5.cuda.engine import Qwen27Engine

    checkpoint(tmp_path, small_config(), WEIGHTS)
    calls, _ = fake_runtime
    theirs = handshake(monkeypatch, tmp_path, 1, **peer)
    mine = dict(streams=2, context=None, context_explicit=None)

    def gather(recv, send):
        other = theirs if send.numel() == theirs.numel() else send
        recv.view(-1).copy_(torch.cat([send.view(-1), other.view(-1)]))

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    obj = Qwen27Engine.__new__(Qwen27Engine)
    with pytest.raises(RuntimeError, match="different settings"):
        obj.__init__(tmp_path, None, tp=2, rank=0, master="example", **mine)
    assert not calls


@pytest.mark.torch
def test_two_ranks_with_different_prompt_precision_refuse_to_start(tmp_path, monkeypatch, fake_runtime):  # noqa: F811
    """Rank 1 with --prefill-fp8 and rank 0 without would mix FP8 and bf16 prompt partials: refused, by name."""

    import torch
    import torch.distributed as dist
    from providerone.cuda import prompt_precision
    from providerone.families.qwen3_5.cuda.engine import Qwen27Engine

    checkpoint(tmp_path, small_config(), WEIGHTS)
    calls, _ = fake_runtime
    with prompt_precision.using(True):
        theirs = handshake(monkeypatch, tmp_path, 1, streams=2)

    def gather(recv, send):
        other = theirs if send.numel() == theirs.numel() else send
        recv.view(-1).copy_(torch.cat([send.view(-1), other.view(-1)]))

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    obj = Qwen27Engine.__new__(Qwen27Engine)
    with prompt_precision.using(False), pytest.raises(RuntimeError, match="prompt precision.*--prefill-fp8"):
        obj.__init__(tmp_path, None, tp=2, rank=0, master="example", streams=2)
    assert not calls
