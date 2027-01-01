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


def _exercise_sp_routes(patch, rank, device, comm=None, *, fp32_sp=False, moved=False, tokens=1025, fused=False):
    from providerone.cuda.sm70 import ds41_lattice_moe, ds41_route, onecat_ds41
    from providerone.families.deepseek_v4.cuda import target, vision
    from providerone.families.deepseek_v4.cuda.collectives import EXPERT_SCALE, Collectives
    from providerone.families.deepseek_v4.cuda.kernels import band, mhc, router

    experts, width = 384, 4
    geometry = SimpleNamespace(top_k=6, routed_scale=1.5, experts=experts)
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
    layer = SimpleNamespace(index=0, gate=None, gate_shift=0 if fused else None, gate_bias=text_bias, exp_gate=None, exp_up=None,
                            exp_down=None, gate_up_type=16, down_type=16, down_left=0, sh_down=None,
                            sh_gu=lambda y: (y, y), expert_groups_changed=moved)

    def local_router(logits, bias, top_k, scale, start, n):
        weights, ids = _route(logits, bias, top_k, scale)
        return _local_bank(ids, weights, start, n)

    if comm is None:
        patch.setattr(router, "route_topk", _route)
        patch.setattr(band, "route_local", local_router)
    def projection(rows, gate, shift):
        assert not (fused and shard.size <= target.ROUTE_ROWS_MAX and image_rows[0] is None)
        return shard.take(logits)

    def one_launch(rows, gate, shift, bias, top_k, scale, start, n, *, meeting, expert_to_local):
        assert fused and shard.size <= target.ROUTE_ROWS_MAX and len(rows) == shard.rows
        assert (start, n, expert_to_local) == (0, experts, None)
        routes.append(rows)
        weights, ids = _route(shard.take(logits), bias, top_k, scale)
        return ids.int(), weights

    image_rows, routes = [None], []
    patch.setattr(mhc, "fp32_projection", projection)
    patch.setattr(ds41_route, "route", one_launch)
    patch.setattr(onecat_ds41, "shared_swiglu", lambda gate, up: gate)
    if device == "cpu":         # the Triton kernel's sums (Collectives.scatter_sum_pair), restated for CPU rows
        def add_halves(a, b, out, scale):
            out.zero_()[:len(a)] = (a.float() + b.float()) * scale

        patch.setattr(band, "add_halves", add_halves)

    def invoke(image):
        image_rows[0] = image
        retained = fp32_sp and moved and image is None
        # Reference routes all rows, with no sequence sharding or EP filtering.
        # Reuse the shipping router to isolate the subsequent transport and mapping.
        p, ids = vision.route_with_vision(logits, text_bias, image_bias, image, 6, 1.5)
        expected_ids, expected_p = _local_bank(ids, p, first, count)
        _, lo = _local_bank(ids, p, 0, count)
        _, hi = _local_bank(ids, p, count, count)
        assert bool((lo.sum(-1) > 0).all() and (hi.sum(-1) > 0).all())
        # Every destination applies the same routing mask to four ETP partials.
        # Synthetic experts emit their route sum in FP16 to check redistribution.
        parts = [weight.sum(-1) for weight in (lo, hi)]
        if not retained:
            parts = [part.half().float() for part in parts]
        result = (4 * (parts[0] + parts[1])).half()
        calls = []

        def experts(values, local, weights, *_, fp32=False):
            assert fp32 is retained
            calls.append((local, weights))
            routed = weights.sum(-1, keepdim=True).expand_as(values)
            return (routed if retained else routed.half()).contiguous()

        patch.setattr(ds41_lattice_moe, "experts", experts)
        if comm is None:
            def gather_rows(part, sh):
                # Other senders deliver their global routes. Preserve the actual
                # sender under test so a premature EP filter changes its shard.
                received = (p if part.dtype.is_floating_point else ids).to(part.dtype).clone()
                sh.take(received).copy_(part)
                return received

            def scatter_sum(part, sh):
                assert part.dtype == torch.float16 and part.shape == (8 * sh.size, width)
                assert not torch.count_nonzero(part[tokens:])
                wanted = expected_p.sum(-1, keepdim=True).expand(tokens, width)
                wanted = wanted if retained else wanted.half()
                assert torch.equal(part[:tokens], (wanted * EXPERT_SCALE).half())
                return sh.take(result[:, None] * EXPERT_SCALE).repeat(1, width)

            collectives = Collectives(SimpleNamespace())
            collectives.gather_rows, collectives.scatter_sum = gather_rows, scatter_sum
        else:
            collectives = comm
        owner = SimpleNamespace(c=collectives, g=geometry, local=range(first, first + count),
                                w=SimpleNamespace(compact_expert_down=fp32_sp), lattice=None, fp32_sp=fp32_sp,
                                max_tokens=8192, meeting=None,
                                bias_vl=image_bias[None], _linear=lambda y, w: torch.zeros_like(y))
        owner._route = lambda *a: target.Target._route(owner, *a)
        actual = target.Target.moe(owner, layer, x, image=image, shard=shard, x_rows=shard.take(x))
        (local, weights), = calls
        assert torch.equal(local, expected_ids), f"incorrect local expert IDs on rank {rank}"
        assert torch.equal(weights, expected_p), f"incorrect local route weights on rank {rank}"
        assert torch.equal(actual, shard.take(result[:, None]).expand(shard.rows, width))

    invoke(None)
    invoke(rows % 3 == 0)  # Exercise both bias vectors on every shard, including the ragged tail.
    assert len(routes) == (fused and shard.size <= target.ROUTE_ROWS_MAX)


@pytest.mark.parametrize("tokens", (577, 1025))
@pytest.mark.parametrize("rank", [0, 7])
def test_sequence_shard_gathers_before_expert_localization(monkeypatch, rank, tokens):
    _exercise_sp_routes(monkeypatch, rank, "cpu", tokens=tokens)


@pytest.mark.parametrize("tokens", (330, 576, 577, 1024, 1025))
@pytest.mark.parametrize("rank", [0, 7])
def test_shards_of_up_to_128_rows_route_them_with_ds41_route(monkeypatch, rank, tokens):
    """It takes the routes to every expert, so the gathered ids are global; image rows keep the separate kernels."""
    _exercise_sp_routes(monkeypatch, rank, "cpu", tokens=tokens, fused=True)


@pytest.mark.parametrize("tokens", (577, 1025))
@pytest.mark.parametrize("moved", (False, True))
def test_retained_sp_takes_fp32_rows_only_for_moved_text_layers(monkeypatch, moved, tokens):
    _exercise_sp_routes(monkeypatch, 7, "cpu", fp32_sp=True, moved=moved, tokens=tokens)


@pytest.mark.parametrize(("moved", "round_tag", "fused"), [
    (False, 0, False), (False, 1, False), (True, None, False), (True, 0, True), (True, 1, True),
])
def test_graph_moe_retains_original_round_flag_only_for_moved_layers(monkeypatch, moved, round_tag, fused):
    from providerone.cuda.sm70 import onecat_ds41
    from providerone.families.deepseek_v4.cuda import target
    from providerone.families.deepseek_v4.cuda.kernels import band, mhc

    row = torch.ones(1, 4, dtype=torch.float16)
    tag = None if round_tag is None else torch.tensor([round_tag])
    step = SimpleNamespace(round_w576_routed=tag, expert_sample=None, single_token_slots=True,
                           pack_window_ring=True)
    layer = SimpleNamespace(gate=None, gate_shift=None, gate_bias=None, exp_gate=None, exp_up=None, exp_down=None,
                            gate_up_type=16, down_type=16, down_left=0, sh_down=None, sh_gu=lambda x: (x, x),
                            expert_groups_changed=moved)
    monkeypatch.setattr(mhc, "fp32_projection", lambda *_, **__: None)
    monkeypatch.setattr(band, "route_local", lambda *_, **__: (None, None))
    monkeypatch.setattr(band, "add_halves", lambda a, b: a.float() + b.float())
    monkeypatch.setattr(onecat_ds41, "shared_swiglu", lambda _, up: up)
    sends = []

    def experts(x, *args, shared=None, round_routed=None):
        if fused:
            assert round_routed is tag and shared is row
            return x.float() + shared.float()
        assert round_routed is None and shared is None
        return x

    def collective(x):
        sends.append(x)
        return x.to(torch.float16)

    # Collectives.sum_half_pair off the hier paths: sum_half(add_halves(a, b))
    sums = SimpleNamespace(sums_terms=lambda *_: False, sum_half=collective,
                           sum_half_pair=lambda a, b: collective(band.add_halves(a, b)))
    owner = SimpleNamespace(c=sums, g=SimpleNamespace(top_k=6, routed_scale=1.5),
                            local=range(192), w=SimpleNamespace(compact_expert_down=True),
                            decode_moe=SimpleNamespace(experts=experts), _linear=lambda x, _: x)
    actual = target.Target.moe(owner, layer, row, step=step)
    (send,) = sends
    assert send.dtype == torch.float32 and torch.equal(actual, row + row)



@pytest.mark.parametrize("rows", (1, 2, 3, 96, 127))
def test_decode_moe_forks_shared_expert_beside_routing(monkeypatch, rows):
    """From SHARED_FORK_MIN rows below the lattice threshold the shared expert runs on the target's side stream: forked before
    the router, joined before the sum, which takes (routed, shared) in that order: sum_half_pair (here add_halves, then the
    sum), or for more rows than a decode round has sum_terms_pair of the routes' own rows."""
    from providerone.cuda.sm70 import onecat_ds41
    from providerone.families.deepseek_v4.cuda import target
    from providerone.families.deepseek_v4.cuda.kernels import band, mhc

    events, where = [], ["main"]

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(f"{self.name} waits {other.name}")

    main, side = Stream("main"), Stream("side")

    class On:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            where.append(self.stream.name)

        def __exit__(self, *exc):
            where.pop()

    def on(name, value):
        events.append(f"{name}@{where[-1]}")
        return value

    x = torch.arange(rows * 4, dtype=torch.float16).view(rows, 4)
    shared = torch.full_like(x, 0.5)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
    monkeypatch.setattr(torch.cuda, "stream", On)
    monkeypatch.setattr(mhc, "fp32_projection", lambda *_, **__: on("router", None))
    monkeypatch.setattr(band, "route_local", lambda *_, **__: (None, None))
    monkeypatch.setattr(band, "add_halves", lambda a, b: on("add", a.float() * 2 + b.float()))
    monkeypatch.setattr(onecat_ds41, "shared_swiglu", lambda gate, up: on("swiglu", gate))
    layer = SimpleNamespace(gate=None, gate_shift=None, gate_bias=None, exp_gate=None, exp_up=None, exp_down=None,
                            gate_up_type=16, down_type=16, down_left=0, sh_gu=lambda y: on("sh_gu", (y, y)),
                            sh_down=None,
                            expert_groups_changed=False)
    terms = lambda routed, weights, b: on("sum", band.add_halves(routed, b).half()) if weights == "weights" else None
    layer.exp_place, layer.exp_banks = None, (None, None, None)
    owner = SimpleNamespace(c=SimpleNamespace(sums_terms=lambda *_: False, **(
                                {"sum_half_pair": lambda a, b: on("sum", band.add_halves(a, b).half())} if rows <= 64 else
                                {"sum_terms_pair": terms})),
                            g=SimpleNamespace(top_k=6, routed_scale=1.5, experts=384), local=range(192),
                            w=SimpleNamespace(compact_expert_down=True, group=0), shared_stream=side,
                            **({"decode_moe": SimpleNamespace(experts=lambda y, *_, **__: on("experts", y))} if rows <= 64 else
                               {"route_experts": SimpleNamespace(partials=lambda y, *_: (on("experts", y), "weights"))}),
                            _linear=lambda y, _: on("sh_down", shared))
    actual = target.Target.moe(owner, layer, x)
    assert torch.equal(actual, (x.float() * 2 + 0.5).half())
    branch = ["sh_gu", "swiglu", "sh_down"]
    if rows < target.SHARED_FORK_MIN:
        assert events == ["router@main", "experts@main", *(f"{n}@main" for n in branch), "add@main", "sum@main"]
    else:
        assert events == ["side waits main", *(f"{n}@side" for n in branch), "router@main", "experts@main",
                          "main waits side", "add@main", "sum@main"]



@pytest.mark.parametrize("rank", (0, 7))
@pytest.mark.parametrize("image", (False, True))
@pytest.mark.parametrize("rows, etp4", ((72, False), (72, True), (80, True), (81, False), (81, True), (127, True), (128, True),
                                        (312, True), (575, False)))
def test_an_unsplit_chunks_ranks_share_its_routing(monkeypatch, rows, etp4, image, rank):
    """More than one launch's rows: each rank routes its eighth, to every expert, and the gathered routes are mapped to this
    rank's experts (ds41_experts, at ETP4 up to 127 rows, does that itself) and all counted once. Up to 80: one launch for all rows, which counts them itself. The router goes before
    the shared expert's fork. Image rows: the separate kernels, on every row."""
    from providerone.cuda.sm70 import ds41_lattice_moe, ds41_route, onecat_ds41
    from providerone.families.deepseek_v4.cuda import target, vision
    from providerone.families.deepseek_v4.cuda.kernels import band, mhc

    events, counted = [], []
    gate = torch.rand(rows, 384, generator=torch.Generator().manual_seed(3))
    weights, ids = _route(gate, torch.zeros(384), 6, 1.5)
    first, experts = (0, 192) if rank < 4 else (192, 192)
    x = torch.arange(rows, dtype=torch.float16)[:, None].repeat(1, 4)        # a row's number is its content

    def launch(rows_, gate_, shift, bias, top_k, scale, start, count, *, meeting, expert_to_local, expert_counts=None, **_):
        events.append("router")
        at = rows_[:, 0].long()
        if expert_counts is not None:
            counted.append(ids[at])
        assert expert_to_local is None and (start, count) == (0, 384) if rows > 80 or added else (first, experts)
        assert len(at) == (rows if rows <= 80 else target.Shard.of(rows, rank, 8).rows)
        return (ids[at].int(), weights[at]) if rows > 80 or added else _local_bank(ids[at], weights[at], start, count)

    def gather(part, shard):
        whole = (weights if part.dtype.is_floating_point else ids).to(part.dtype)
        assert rows > 80 and not image and torch.equal(part, shard.take(whole)) and shard == target.Shard.of(rows, rank, 8)
        return whole

    def routed(y, local, w, *_, **__):
        events.append("experts")
        assert torch.equal(local, want[0]) and torch.equal(w, want[1])
        return y

    def partials(y, got, w, place, group, *_):
        events.append("experts")
        assert torch.equal(got, ids.int()) and torch.equal(w, weights) and (place, group) == ("places", rank // 4)
        return "terms", "weights"

    def vision_route(logits, bias, image_bias, mask, top_k, scale):
        events.append("router")
        assert image and len(logits) == len(mask) == rows
        return weights, ids

    want, added = _local_bank(ids, weights, first, experts), etp4 and rows < 128
    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: pytest.MonkeyPatch.context())
    monkeypatch.setattr(ds41_route, "route", launch)
    monkeypatch.setattr(vision, "route_with_vision", vision_route)
    monkeypatch.setattr(mhc, "fp32_projection", lambda y, *_, **__: gate[y[:, 0].long()])
    monkeypatch.setattr(band, "add_halves", lambda a, b: a.float() + b.float())
    monkeypatch.setattr(ds41_lattice_moe, "experts", routed)
    monkeypatch.setattr(onecat_ds41, "shared_swiglu", lambda a, b: events.append("shared expert") or a)
    layer = SimpleNamespace(index=0, gate=None, gate_shift=0, gate_bias=None, exp_gate=None, exp_up=None, exp_down=None,
                            gate_up_type=16, down_type=16, down_left=0, sh_gu=lambda y: (y, y), sh_down=None,
                            exp_place="places", exp_banks=(None, None, None))
    usage = SimpleNamespace(counts=torch.zeros(2, 1, 384), count_routes=lambda got, *, layer, phase: counted.append(got))
    owner = SimpleNamespace(c=SimpleNamespace(gather_rows=gather, sums_terms=lambda *_: False,
                                              sum_parts_pair=lambda a, b: a,
                                              sum_terms_pair=lambda a, w, b: b if (a, w) == ("terms", "weights") else None),
                            bias_vl=torch.zeros(1, 384), slots=2, route_experts=SimpleNamespace(partials=partials),
                            g=SimpleNamespace(top_k=6, routed_scale=1.5, experts=384), local=range(first, first + experts),
                            w=SimpleNamespace(compact_expert_down=etp4, rank=rank, group=rank // 4), shared_stream=stream, lattice=None,
                            fp32_sp=False, meeting=None, expert_usage=usage, _linear=lambda y, _: y,
                            decode_moe=SimpleNamespace(experts=routed))
    owner._route = lambda *a: target.Target._route(owner, *a)
    step = SimpleNamespace(round_w576_routed=None, spec=None, expert_sample="sampled", expert_prefill_phase=0,
                           single_token_slots=False)
    mask = torch.arange(rows) % 2 == 0 if image else None
    out = target.Target.moe(owner, layer, x, mask, None, target.Shard.of(rows, rank, 8).take(x), step=step)
    assert torch.equal(out, x)
    (count,), routes = counted, ids
    assert torch.equal(count, routes)
    order = ["shared expert", "router", "experts"] if image else ["router", "shared expert", "experts"]
    assert events == (order if rows < 128 else ["router", "experts", "shared expert"])


def test_more_than_64_rows_take_the_experts_in_launches_of_64(monkeypatch):
    """Up to 64 rows lie in the workspace; more come in new tensors, as the next launch writes over the workspace's."""
    from providerone.cuda.sm70 import ds41_experts

    launches = []

    def native(x, ids, p, place, group, kept, out, *more):
        assert len(x) == len(ids) == len(p) == len(kept) <= 64 and len(out) == 6 * len(x)
        launches.append(len(x))
        kept.copy_(p), out.copy_(x.repeat_interleave(6, 0) + ids.view(-1, 1))

    monkeypatch.setattr(ds41_experts, "extension", lambda: SimpleNamespace(experts=native))
    monkeypatch.setattr(ds41_experts, "HIDDEN", 2)
    one = object.__new__(ds41_experts.Workspace)
    one.tables, one.signs, one.scratch = {16: None}, None, None
    one.rows, one.kept = torch.zeros(64 * 6, 2, dtype=torch.float16), torch.zeros(64, 6)
    for rows, want in ((1, [1]), (64, [64]), (65, [64, 1]), (127, [64, 63])):
        launches.clear()
        x = torch.arange(rows, dtype=torch.float16)[:, None].repeat(1, 2)
        ids, p = torch.arange(rows * 6, dtype=torch.int32).view(rows, 6), torch.rand(rows, 6)
        out, kept = one.partials(x, ids, p, None, 0, None, None, None, 16, 16, 0)
        assert launches == want and torch.equal(kept, p) and torch.equal(out, x.repeat_interleave(6, 0) + ids.view(-1, 1))
        assert (out.data_ptr() == one.rows.data_ptr()) == (kept.data_ptr() == one.kept.data_ptr()) == (rows <= 64)


def test_the_router_takes_a_shards_rows_in_several_launches(monkeypatch):
    from providerone.cuda.sm70 import ds41_route

    launches = []

    def native(x, gate, bias, parts, local, weights, meeting, scale, first, count, *more):
        assert parts.shape == (len(x), 8, 384) and local.shape == weights.shape == (len(x), 6)
        launches.append(len(x))
        local.copy_(x[:, :1].int()), weights.copy_(x[:, :1].float() * scale)

    monkeypatch.setattr(ds41_route, "extension", lambda: SimpleNamespace(route=native, PARTS=8))
    for rows, want in ((1, [1]), (80, [80]), (81, [80, 1]), (128, [80, 48])):
        launches.clear()
        x = torch.arange(rows, dtype=torch.float16)[:, None].repeat(1, 4)
        local, weights = ds41_route.route(x, None, 0, None, 6, 1.5, 0, 384, meeting=None)
        assert launches == want and torch.equal(local, x[:, :1].int().expand(-1, 6)) and torch.equal(weights[:, 0], x[:, 0] * 1.5)
    with pytest.raises(ValueError):
        ds41_route.route(x, None, 0, None, 6, 1.5, 0, 384, meeting=None, req_slot=x)


def run_native(rank, world, master, port):
    import os

    from providerone.cuda import small_gather
    from providerone.cuda.cohort import notify_failure
    from providerone.cuda.comm import open_comm
    from providerone.families.deepseek_v4.cuda.collectives import Collectives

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
