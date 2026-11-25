"""Regression for global routing across sequence shards and local expert banks."""

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")


def _route(logits, bias, top_k, scale):
    # CPU stand-in for the Triton router. Only the ordering and transport after
    # the router are under test. The native driver leaves the real router in place.
    score = torch.nn.functional.softplus(logits).sqrt()
    ids = (score + bias).topk(top_k, dim=-1).indices
    weights = score.gather(-1, ids)
    return weights / weights.sum(-1, keepdim=True) * scale, ids


def _local_bank(ids, weights, first, count):
    owns = (first <= ids) & (ids < first + count)
    return torch.where(owns, ids - first, 0).int(), torch.where(owns, weights, 0)


def _exercise_sp_routes(patch, rank, device, comm=None):
    from tensorfold.cuda.sm70 import ds41_lattice_moe, onecat_ds41
    from tensorfold.families.deepseek_v4.cuda import target, vision
    from tensorfold.families.deepseek_v4.cuda.kernels import band, mhc, router

    tokens, experts, width = 1025, 384, 4
    geometry = SimpleNamespace(top_k=6, routed_scale=1.5)
    x = torch.zeros(tokens, width, dtype=torch.float16, device=device)
    logits = torch.full((tokens, experts), -8.0, dtype=torch.float32, device=device)
    rows = torch.arange(tokens, device=device)
    chosen = rows[:, None] % 170 + torch.tensor([0, 192, 1, 193, 2, 194], device=device)
    logits[rows[:, None], chosen] = torch.arange(7, 1, -1, dtype=torch.float32, device=device)
    logits[:, [191, 383]] = torch.tensor([-1.0, -2.0], device=device)
    text_bias = torch.zeros(experts, dtype=torch.float32, device=device)
    image_bias = text_bias.clone()
    image_bias[[191, 383]] = torch.tensor([6.0, 5.0], device=device)
    shard = target.Shard.of(tokens, rank, 8)
    first, count = rank // 4 * (experts // 2), experts // 2
    layer = SimpleNamespace(index=0, gate=None, gate_bias=text_bias, exp_gate=None, exp_up=None,
                            exp_down=None, gate_up_type=16, down_type=16, down_left=0, sh_down=None,
                            sh_gu=lambda y: (y, y))

    def local_router(logits, bias, top_k, scale, start, n):
        weights, ids = _route(logits, bias, top_k, scale)
        return _local_bank(ids, weights, start, n)

    if comm is None:
        patch.setattr(router, "route_topk", _route)
        patch.setattr(band, "route_local", local_router)
    patch.setattr(mhc, "fp32_projection", lambda rows, gate: shard.take(logits))
    patch.setattr(onecat_ds41, "shared_swiglu", lambda gate, up: gate)

    def invoke(image):
        # Reference routes all rows, with no sequence sharding or EP filtering.
        # Reuse the shipping router to isolate the subsequent transport and mapping.
        p, ids = vision.route_with_vision(logits, text_bias, image_bias, image, 6, 1.5)
        expected_ids, expected_p = _local_bank(ids, p, first, count)
        _, lo = _local_bank(ids, p, 0, count)
        _, hi = _local_bank(ids, p, count, count)
        assert bool((lo.sum(-1) > 0).all() and (hi.sum(-1) > 0).all())
        # Every destination applies the same routing mask to four ETP partials.
        # Synthetic experts emit their route sum in FP16 to check redistribution.
        result = (4 * (lo.sum(-1).half().float() + hi.sum(-1).half().float())).half()
        calls = []

        def experts(values, local, weights, *_, padded_rows=None):
            assert padded_rows is None
            calls.append((local, weights))
            return weights.sum(-1, keepdim=True).half().expand_as(values).contiguous()

        patch.setattr(ds41_lattice_moe, "experts", experts)
        if comm is None:
            def gather_rows(part, sh):
                # Other senders deliver their global routes. Preserve the actual
                # sender under test so a premature EP filter changes its shard.
                received = (p if part.dtype.is_floating_point else ids).to(part.dtype).clone()
                sh.take(received).copy_(part)
                return received

            collectives = SimpleNamespace(gather_rows=gather_rows,
                                          scatter_sum=lambda _, sh: sh.take(result[:, None]).expand(sh.rows, width))
        else:
            collectives = comm
        owner = SimpleNamespace(c=collectives, g=geometry, local=range(first, first + count),
                                w=SimpleNamespace(expert_tensor_parallel_size=4), lattice=None,
                                bias_vl=image_bias[None], _linear=lambda y, w: torch.zeros_like(y))
        actual = target.Target.moe(owner, layer, x, image=image, shard=shard, x_rows=shard.take(x))
        (local, weights), = calls
        assert torch.equal(local, expected_ids), f"incorrect local expert IDs on rank {rank}"
        assert torch.equal(weights, expected_p), f"incorrect local route weights on rank {rank}"
        assert torch.equal(actual, shard.take(result[:, None]).expand(shard.rows, width))

    invoke(None)
    invoke(rows % 3 == 0)  # Exercise both bias vectors on every shard, including the ragged tail.


@pytest.mark.parametrize("rank", [0, 7])
def test_sequence_shard_gathers_before_expert_localization(monkeypatch, rank):
    _exercise_sp_routes(monkeypatch, rank, "cpu")


@pytest.mark.parametrize(
    "rows,start,mode,expected",
    [
        pytest.param(127, 0, "prompt", False, id="below-grouped"),
        pytest.param(128, 0, "prompt", True, id="first-grouped"),
        pytest.param(1023, 0, "prompt", True, id="last-unsharded"),
        pytest.param(1024, 0, "sharded", False, id="first-sharded"),
        pytest.param(128, 8192, "prompt", True, id="resumed"),
        pytest.param(1023, 130049, "prompt", True, id="resumed-last-position"),
        pytest.param(256, 8192, "mixed", False, id="mixed-requests"),
        pytest.param(8, 8192, "graph", False, id="decode-graph"),
        pytest.param(128, 0, "etp2", False, id="other-degree"),
        pytest.param(128, 0, "vision", False, id="vision-engine"),
    ],
)
def test_short_grouped_prefill_dispatch(monkeypatch, rows, start, mode, expected):
    from tensorfold.families.deepseek_v4.cuda import target
    from tensorfold.families.deepseek_v4.cuda.kernels import mhc_fused

    graph = mode == "graph"
    qsl = list(range(rows + 1)) if graph else [0, rows - 1, rows] if mode == "mixed" else [0, rows]
    request_count = len(qsl) - 1
    prefill_end = qsl[1]
    prefill = [] if graph else [(0, 0, prefill_end, start + prefill_end - 1)]
    positions = torch.arange(start, start + rows)
    step = target.Step(
        ids=torch.zeros(rows, dtype=torch.int64), positions=positions, valid=torch.ones(rows, dtype=torch.bool),
        token_req=torch.repeat_interleave(torch.arange(request_count, dtype=torch.int32),
                                          torch.tensor([b - a for a, b in zip(qsl, qsl[1:])])),
        qsl=torch.tensor(qsl, dtype=torch.int32), qsl_cpu=qsl, num_reqs=request_count,
        req_slot=torch.zeros(request_count + 8, dtype=torch.int32),
        block_table=torch.zeros((request_count, 1), dtype=torch.int32), prefill=prefill,
        decode_index=torch.tensor([rows - 1]) if mode == "mixed" else None,
        single_token_slots=graph, pack_window_ring=graph,
    )
    shard = target.Shard.of(rows, 0, 8) if mode == "sharded" else None
    inputs = torch.zeros(rows, 4, dtype=torch.float16)
    layer, calls = object(), []

    def moe(weight, values, image, received_shard, local, *, short_prefill=False):
        assert weight is layer and values is local is inputs
        assert image is None and received_shard is shard
        calls.append(short_prefill)
        return inputs

    monkeypatch.setattr(mhc_fused, "hc_transition", lambda hidden, output, *_: (output, None))
    owner = SimpleNamespace(
        moe=moe, w=SimpleNamespace(layers=[layer], norm=None, expert_tensor_parallel_size=2 if mode == "etp2" else 1),
        rotor_cache=object(), bias_vl=object() if mode == "vision" else None, context=131072,
    )
    state = {"step": step, "hashes": None, "shared": None, "shard": shard, "image": None,
             "hidden": inputs, "pre": None, "mix": None, "half": (inputs, (None, None, None), inputs), "next": 1}
    target.Target.layers(owner, state, stop=2)
    assert calls == [expected]
    assert state["next"] == 2 and state["result"] is inputs


@pytest.mark.parametrize("short_prefill", [False, True])
def test_short_grouped_prefill_transports_fp32_partials(monkeypatch, short_prefill):
    from tensorfold.cuda.sm70 import ds41_lattice_moe, onecat_ds41
    from tensorfold.families.deepseek_v4.cuda import target
    from tensorfold.families.deepseek_v4.cuda.kernels import band, mhc

    rows = 128
    inputs = torch.zeros(rows, 4, dtype=torch.float16)
    local = torch.zeros(rows, 6, dtype=torch.int32)
    weights = torch.ones(rows, 6, dtype=torch.float32)
    half_ulp = 2 ** -11
    routed = torch.full(inputs.shape, 1 + half_ulp, dtype=torch.float32)
    shared = torch.full_like(inputs, half_ulp)
    calls = []
    layer = SimpleNamespace(gate=None, gate_bias=None, exp_gate=None, exp_up=None, exp_down=None,
                            gate_up_type=16, down_type=16, down_left=0, sh_down=None, sh_gu=lambda x: (x, x))
    monkeypatch.setattr(mhc, "fp32_projection", lambda *_: None)
    monkeypatch.setattr(band, "route_local", lambda *_: (local, weights))
    monkeypatch.setattr(onecat_ds41, "shared_swiglu", lambda gate, up: gate)

    def experts(values, ids, probabilities, *_, padded_rows=None, shared_projection=None):
        assert values is inputs and ids is local and probabilities is weights
        calls.append("routed")
        if short_prefill:
            assert padded_rows == rows and callable(shared_projection)
            result = shared_projection()
            assert result is shared and result.dtype == torch.float16
            return routed + result.float()
        assert padded_rows is None and shared_projection is None
        return routed.half()

    def shared_linear(values, weight):
        assert values is inputs and weight is None
        calls.append("shared")
        return shared

    def add_halves(left, right):
        assert not short_prefill and left.dtype == right.dtype == torch.float16
        return left.float() + right.float()

    def sum_partials(send, dtype):
        assert send.shape == inputs.shape and send.is_contiguous()
        assert send.dtype == torch.float32 and dtype == torch.float16
        assert torch.equal(send, torch.full_like(send, 1 + (2 if short_prefill else 1) * half_ulp))
        calls.append("sum")
        return send.half()

    monkeypatch.setattr(ds41_lattice_moe, "experts", experts)
    monkeypatch.setattr(band, "add_halves", add_halves)
    owner = SimpleNamespace(
        c=SimpleNamespace(sum=sum_partials), g=SimpleNamespace(top_k=6, routed_scale=1.0), local=range(48),
        w=SimpleNamespace(expert_tensor_parallel_size=1), lattice=None, bias_vl=None, rotor_cache=object(),
        context=131072, _linear=shared_linear,
    )
    result = target.Target.moe(owner, layer, inputs, short_prefill=short_prefill)
    assert torch.equal(result, torch.full_like(inputs, 1 + (2 * half_ulp if short_prefill else 0)))
    assert calls == ["routed", "shared", "sum"]


def run_native(rank, world, master, port):
    import os

    from tensorfold.cuda import small_gather
    from tensorfold.cuda.cohort import notify_failure
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.collectives import Collectives

    assert world == 8 and torch.cuda.get_device_capability() == (7, 0)
    torch.cuda.set_device(0)
    os.environ.setdefault(small_gather.ENV, str(small_gather.MAX_CAPACITY))
    comm = open_comm(rank, world, master, port)
    try:
        with pytest.MonkeyPatch.context() as patch, torch.inference_mode():
            _exercise_sp_routes(patch, rank, "cuda", Collectives(comm))
        torch.cuda.synchronize()
    except BaseException as primary:
        try:
            notify_failure()
            comm.close(abort=True)
        except BaseException as cleanup:
            raise primary from cleanup
        raise
    else:
        comm.close()
    print(f"rank {rank}: text and mixed vision global routes passed", flush=True)
