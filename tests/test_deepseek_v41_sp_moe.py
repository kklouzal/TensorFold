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


def _exercise_sp_routes(patch, rank, device, comm=None, *, fp32_sp=False, etp=4, moved=False):
    from tensorfold.cuda.sm70 import ds41_lattice_moe, onecat_ds41
    from tensorfold.families.deepseek_v4.cuda import target, vision
    from tensorfold.families.deepseek_v4.cuda.kernels import band, mhc, router

    tokens, experts, width = 1025, 384, 4
    geometry = SimpleNamespace(top_k=6, routed_scale=1.5)
    x = torch.zeros(tokens, width, dtype=torch.float16, device=device)
    logits = torch.full((tokens, experts), -8.0, dtype=torch.float32, device=device)
    rows = torch.arange(tokens, device=device)
    groups = 8 // etp
    count = experts // groups
    route_ordinals = torch.arange(6, device=device)
    chosen = rows[:, None] % min(170, count - 6) + route_ordinals % groups * count + route_ordinals // groups
    logits[rows[:, None], chosen] = torch.arange(7, 1, -1, dtype=torch.float32, device=device)
    logits[:, [191, 383]] = torch.tensor([-1.0, -2.0], device=device)
    text_bias = torch.zeros(experts, dtype=torch.float32, device=device)
    image_bias = text_bias.clone()
    image_bias[[191, 383]] = torch.tensor([6.0, 5.0], device=device)
    shard = target.Shard.of(tokens, rank, 8)
    first = rank // etp * count
    layer = SimpleNamespace(index=0, gate=None, gate_bias=text_bias, exp_gate=None, exp_up=None,
                            exp_down=None, gate_up_type=16, down_type=16, down_left=0, sh_down=None,
                            sh_gu=lambda y: (y, y), expert_groups_changed=moved)

    def local_router(logits, bias, top_k, scale, start, n):
        weights, ids = _route(logits, bias, top_k, scale)
        return _local_bank(ids, weights, start, n)

    if comm is None:
        patch.setattr(router, "route_topk", _route)
        patch.setattr(band, "route_local", local_router)
    patch.setattr(mhc, "fp32_projection", lambda rows, gate: shard.take(logits))
    patch.setattr(onecat_ds41, "shared_swiglu", lambda gate, up: gate)

    def invoke(image):
        retained = fp32_sp and image is None and (etp != 2 or moved)
        # Reference routes all rows, with no sequence sharding or EP filtering.
        # Reuse the shipping router to isolate the subsequent transport and mapping.
        p, ids = vision.route_with_vision(logits, text_bias, image_bias, image, 6, 1.5)
        expected_ids, expected_p = _local_bank(ids, p, first, count)
        parts = [_local_bank(ids, p, group * count, count)[1].sum(-1) for group in range(groups)]
        if etp == 4 or image is None:
            assert all(bool((part > 0).all()) for part in parts)
        # Synthetic experts preserve the local FP16 boundary when retained SP is off.
        if not retained:
            parts = [part.half().float() for part in parts]
        result = (etp * sum(parts)).half()
        calls = []
        sends = []

        def experts(values, local, weights, *_, fragment_down=False, fp32_sp_rows=None):
            assert fragment_down is (fp32_sp and etp == 4)
            assert fp32_sp_rows == (shard.size * 8 if retained else None)
            calls.append((local, weights))
            routed = weights.sum(-1, keepdim=True).expand_as(values)
            if not retained:
                return routed.half().contiguous()
            send = torch.zeros(fp32_sp_rows, width, dtype=torch.float32, device=device)
            send[:tokens].copy_(routed)
            sends.append(send)
            return send

        patch.setattr(ds41_lattice_moe, "experts", experts)
        if comm is None:
            def gather_rows(part, sh):
                # Other senders deliver their global routes. Preserve the actual
                # sender under test so a premature EP filter changes its shard.
                received = (p if part.dtype.is_floating_point else ids).to(part.dtype).clone()
                sh.take(received).copy_(part)
                return received

            def scatter_sum(part, sh):
                assert part.shape == (sh.size * 8, width) and part.dtype == torch.float32 and part.is_contiguous()
                assert not torch.count_nonzero(part[tokens:])
                wanted = expected_p.sum(-1, keepdim=True).expand(tokens, width)
                if retained:
                    (send,) = sends
                    assert part is send
                else:
                    assert not sends
                    wanted = wanted.half().float()
                assert torch.equal(part[:tokens], wanted)
                return sh.take(result[:, None]).expand(sh.rows, width)

            collectives = SimpleNamespace(gather_rows=gather_rows, scatter_sum=scatter_sum)
        else:
            collectives = comm
        owner = SimpleNamespace(c=collectives, g=geometry, local=range(first, first + count),
                                w=SimpleNamespace(compact_expert_down=fp32_sp and etp == 4,
                                                  expert_tensor_parallel_size=etp),
                                lattice=None, fp32_sp=fp32_sp,
                                max_tokens=8192,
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


def test_retained_sp_reuses_padded_fp32_send_and_falls_back_for_vision(monkeypatch):
    _exercise_sp_routes(monkeypatch, 7, "cpu", fp32_sp=True)


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("moved", [False, True])
def test_etp2_sp_uses_global_moved_layer_even_without_local_map(monkeypatch, rank, moved):
    _exercise_sp_routes(monkeypatch, rank, "cpu", fp32_sp=True, etp=2, moved=moved)


def test_fp32_sp_lattice_accepts_only_the_raw_and_compact_etp2_cuts(monkeypatch):
    from tensorfold.cuda.sm70 import ds41_lattice_moe as lattice

    class EnteredExtension(Exception):
        pass

    def native():
        raise EnteredExtension

    monkeypatch.setattr(lattice, "extension", native)
    x = SimpleNamespace(shape=(1034, 5120))
    routes = SimpleNamespace(shape=(1034, 6))

    def call(kind, intermediate, carrier_bytes, left, padded=1040, *, fragments=False):
        gate = SimpleNamespace(shape=(96, intermediate))
        down = SimpleNamespace(shape=(96, 5120, carrier_bytes), ndim=3)
        ws = SimpleNamespace(intermediate=intermediate)
        lattice.experts(x, routes, routes, gate, gate, down, kind, kind, left, ws,
                        fragment_down=fragments, fp32_sp_rows=padded)

    for kind, block_bytes, compact in ((16, 66, 298), (17, 74, 336), (29, 56, 256)):
        for left in (0, 128):
            with pytest.raises(EnteredExtension):
                call(kind, 1152, 5 * block_bytes, left)
            with pytest.raises(EnteredExtension):
                call(kind, 1152, compact, left, fragments=True)
        for left in (-64, 32, 64, 192, True):
            with pytest.raises(ValueError, match="cut at 0 or 128"):
                call(kind, 1152, compact, left, fragments=True)
        for width, blocks, left in ((576, 5, 0), (2304, 9, 0), (1152, 4, 0),
                                    (1152, 6, 0), (1152, 5, 64), (1152, 5, True)):
            with pytest.raises(ValueError, match="1152-column ETP2 cut"):
                call(kind, width, blocks * block_bytes, left)
    with pytest.raises(ValueError, match="padded to the TP8 shard size"):
        call(16, 1152, 330, 0, padded=1034)
    with pytest.raises(EnteredExtension):
        call(16, 576, 66, 0, fragments=True)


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
