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

        def experts(values, local, weights, *_, fragment_down=False):
            assert not fragment_down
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
                                w=SimpleNamespace(compact_expert_down=False), lattice=None,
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


@pytest.mark.parametrize("physical_rows,packed_graph,fused", [
    (16, True, True), (17, True, False), (32, True, False), (16, False, False),
])
def test_shared_down_fusion_uses_physical_row_width(monkeypatch, physical_rows, packed_graph, fused):
    from tensorfold.cuda.sm70 import ds41_dense, onecat_ds41
    from tensorfold.families.deepseek_v4.cuda.kernels import band, mhc
    from tensorfold.families.deepseek_v4.cuda.target import Target

    x = torch.zeros(physical_rows, 4, dtype=torch.float16)
    routed, shared = torch.full_like(x, -0.25), torch.full_like(x, 1.5)
    calls = []

    def local_sum(first, second):
        assert first is routed and second is shared
        calls.append("ordinary")
        return first.float() + second.float()

    def fused_sum(group, hidden, addend):
        assert hidden is x and addend is routed
        calls.append("fused")
        return addend.float() + shared.float()

    def collective(partial, dtype):
        assert partial.dtype == torch.float32 and dtype == torch.float16
        return partial.to(dtype)

    monkeypatch.setattr(band, "route_local", lambda *args: (None, None))
    monkeypatch.setattr(band, "add_halves", local_sum)
    monkeypatch.setattr(mhc, "fp32_projection", lambda *args: None)
    monkeypatch.setattr(onecat_ds41, "shared_swiglu", lambda gate, up: gate)
    monkeypatch.setattr(ds41_dense.Group, "add_rounded", fused_sum)
    layer = SimpleNamespace(gate=None, gate_bias=None, exp_gate=None, exp_up=None, exp_down=None,
                            gate_up_type=16, down_type=16, down_left=0,
                            sh_gu=lambda y: (y, y), sh_down=object.__new__(ds41_dense.Group))
    owner = SimpleNamespace(c=SimpleNamespace(sum=collective), g=SimpleNamespace(top_k=6, routed_scale=1.5),
                            local=range(192), w=SimpleNamespace(compact_expert_down=True),
                            decode_moe=SimpleNamespace(experts=lambda *args, **kwargs: routed),
                            _linear=lambda hidden, projection: shared)

    result = Target.moe(owner, layer, x, packed_graph=packed_graph)
    assert calls == ["fused" if fused else "ordinary"]
    assert torch.equal(result, torch.full_like(x, 1.25))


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
