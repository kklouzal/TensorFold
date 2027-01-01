"""Sequence-parallel prompt rows. Attention (Target._prompt_rows): every rank projects only its own rows and gathers the
projections; in an unsplit chunk so the q_a / kv ones (Target._eighth). The tensors each attention consumer receives must
equal those of every projection on every row. Eight ranks run as threads over a barrier all-gather through the real
Collectives.gather_rows (short last shard included); operands are small integers, so every product and sum is exact
and the comparison is bitwise whatever the CPU kernels' summation order. Target._trim, on the same ranks: the rows a chunk
goes on with are its last ones, sharded anew."""

import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

WORLD = 8
HIDDEN, Q_LORA, KV, LATENT, HEADS = 64, 32, 16, 16, 4


class _World:
    """In-process all-gather of eight rank threads (each rank's send in rank order)."""

    def __init__(self):
        self.slots = [None] * WORLD
        self.barrier = threading.Barrier(WORLD)

    def rank(self, r):
        world = self

        class Rank:
            def all_gather(self, send, recv):
                world.slots[r] = send.clone()
                world.barrier.wait()
                recv.copy_(torch.cat(world.slots).view_as(recv))
                world.barrier.wait()

        return Rank()


def _on_ranks(run):
    """``run(rank, collectives)`` on eight threads whose all-gathers meet; their results in rank order."""
    from providerone.families.deepseek_v4.cuda.collectives import Collectives

    world = _World()
    results, errors = [None] * WORLD, []

    def one(rank):
        try:
            c = object.__new__(Collectives)
            c.world = world.rank(rank)
            results[rank] = run(rank, c)
        except BaseException as error:      # the other ranks then fail at the barrier
            errors.append(error)
            world.barrier.abort()

    threads = [threading.Thread(target=one, args=(r,)) for r in range(WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    return results


def _ints(generator, *shape, low=-2, high=3):
    return torch.randint(low, high, shape, generator=generator).half()


class _Gemm:
    """wo_b stand-in for the prompt rows' ds41_dense.Group.gemm: FP32 or FP16 outputs of the FP16 operands' product."""

    def __init__(self, weight):
        self.weight = weight

    def gemm(self, x, outs):
        outs[0].copy_(x.float() @ self.weight.float().t())
        return outs


def _layer(kind, g):
    ratio, owns_kv, has_indexer = {"window": (0, False, False), "compressed": (1, False, False),
                                   "indexer": (1, False, True), "source1": (1, True, True),
                                   "source2": (2, True, True)}[kind]
    wq, wkv = _ints(g, Q_LORA, HIDDEN), _ints(g, KV, HIDDEN)
    ly = SimpleNamespace(index=5, ratio=ratio, owns_kv=owns_kv, has_indexer=has_indexer, source=2,
                         qa_kv=lambda x, **_: [(x.float() @ wq.float().t()).half(), (x.float() @ wkv.float().t()).half()],
                         q_norm=torch.rand(Q_LORA, generator=g) + 0.5, kv_norm=torch.rand(KV, generator=g) + 0.5,
                         wq_b=_ints(g, 512, Q_LORA, low=-1, high=2), wo_a=_ints(g, 8, 512, low=-1, high=2),
                         wo_b=_Gemm(_ints(g, HIDDEN, 8, low=-1, high=2)), sink=None)
    if has_indexer:
        ly.idx_proj_all = _ints(g, WORLD * HEADS, HIDDEN)
        ly.idx_wq_b = _ints(g, 128, Q_LORA, low=-1, high=2)
    if owns_kv:
        ly.comp_wkv, ly.comp_wgate = _ints(g, LATENT, HIDDEN), _ints(g, LATENT, HIDDEN)
        ly.comp_shifts = (0, 0)
        ly.comp_norm = torch.rand(LATENT, generator=g) + 0.5
        ly.idx_wk = _ints(g, 128, LATENT, low=-1, high=2)
        ly.idx_k_norm = torch.ones(128)
    return ly


def _patch_kernels(monkeypatch, seen):
    """Pass-through stand-ins for the GPU kernels around the projections; each records what it receives."""
    from providerone.families.deepseek_v4.cuda.kernels import mu_packed, quant_rope, rope_qdq

    local = threading.local()
    seen.local = local

    def record(name, value):
        local.log.setdefault(name, []).append(value.clone())

    def rope(x, positions, table, *, group=None, decode_ring=None, inverse=False, fp4=False, out=None, **_):
        if not inverse and not fp4:
            record("window", x)
        return x

    def select(query, weights, *_, **__):
        record("head", weights)
        return torch.zeros(query.shape[0], 1, dtype=torch.int32)

    monkeypatch.setattr(rope_qdq, "rope_qdq", rope)
    monkeypatch.setattr(quant_rope, "apply_rope", lambda x, *_, **__: x)
    monkeypatch.setattr(mu_packed, "insert_rows", lambda *_, **__: None)
    monkeypatch.setattr(mu_packed, "insert_ring", lambda *_, **__: None)
    monkeypatch.setattr(mu_packed, "select_positions", select)
    return record


def _owner(ly, rank, record, collectives):
    from providerone.families.deepseek_v4.cuda import target

    class C2:
        def __call__(self, values, scores, *_, **__):
            record("c2", torch.cat([values, scores], dim=1))
            return values[:, :LATENT].half(), None

        def commit_all(self, *_):
            pass

    t = object.__new__(target.Target)
    t.g = SimpleNamespace(eps=1e-20, candidate_source=-1, candidate_block=0, candidate_blocks=0, hidden=HIDDEN)
    t.w = SimpleNamespace(rank=rank)
    t.c = collectives
    t.c2 = {ly.index: C2()}
    t.pool = SimpleNamespace(rings={ly.index: None}, cache=None, layout=None)
    t.rotor_cache = None
    t.index_context = 4096

    def linear(x, weight):
        if weight is ly.wq_b:
            record("qr", x)
        elif weight is getattr(ly, "idx_wk", None):
            record("latent", x)
        return target.Target._linear(x, weight)

    t._linear = linear
    t._attend = lambda query, *_, **__: query / 512      # keeps the output projections finite in FP16
    return t


def _step(tokens):
    from providerone.families.deepseek_v4.cuda import target

    return target.Step(ids=torch.zeros(tokens, dtype=torch.int64), positions=torch.arange(tokens),
                       valid=torch.ones(tokens, dtype=torch.bool), token_req=torch.zeros(tokens, dtype=torch.int32),
                       qsl=torch.tensor([0, tokens], dtype=torch.int32), qsl_cpu=[0, tokens], num_reqs=1,
                       req_slot=torch.zeros(1, dtype=torch.int32), block_table=torch.zeros(1, 1, dtype=torch.int32),
                       prefill=[(0, 0, tokens, tokens - 1)], decode_index=None)


def _cold(t, ly, tokens, record):
    """``t`` with RotorQuant rows, and the shared state ``begin`` makes for a cold prompt below ``COLD_MAX`` rows, whose
    attention reads an FP8 window and its own pages of FP16 latents."""
    t.rotor_cache = SimpleNamespace(status=None, pack_window=lambda x, *_, **__: record("packed", x) or x,
                                    pack=lambda x, *_: record("pages", x) or x)
    t.pool.layout = SimpleNamespace(block_size=64)
    shared = {"topk": "previous", "rotor_valid": torch.ones(tokens, dtype=torch.bool), "rotor_cold_legacy": {
        "table": torch.arange(-(-tokens // 64))[None], "ring": None, "source": (ly.source, None, None)}}
    if ly.owns_kv:
        ly.source = ly.index
    return shared


@pytest.mark.parametrize("tokens,cold", ((65, False), (123, True), (257, True), (330, False), (576, False), (577, True),
                                         (1023, True), (1024, False), (1025, False)))
@pytest.mark.parametrize("kind", ("window", "compressed", "indexer", "source1", "source2"))
def test_shard_projections_feed_every_consumer_the_gathered_input_paths_tensors(monkeypatch, kind, tokens, cold):
    from providerone.families.deepseek_v4.cuda import target

    g = torch.Generator().manual_seed(11)
    ly = _layer(kind, g)
    x = _ints(g, tokens, HIDDEN)
    step = _step(tokens)
    seen = SimpleNamespace()
    record = _patch_kernels(monkeypatch, seen)

    def reference(rank):
        """All projections of all rows on every rank, this rank's 4 indexer heads."""
        if ly.has_indexer:
            ly.idx_proj = ly.idx_proj_all[rank * HEADS:(rank + 1) * HEADS]
        seen.local.log = {}
        sums = SimpleNamespace(part_dtype=lambda *_: torch.float16, sum_parts=lambda partial, dtype: partial.clone(),
                               world=SimpleNamespace(all_gather=None))
        owner = _owner(ly, rank, record, sums)
        owner._eighth = lambda *_: None
        shared = _cold(owner, ly, tokens, record) if cold else {"topk": "previous"}
        out = target.Target.attention(owner, ly, x, step, "table", shared)
        return seen.local.log, out

    def unsplit(rank, c):
        seen.local.log, projected = {}, []
        c.part_dtype, c.sum_parts = lambda *_: torch.float16, lambda partial, dtype: partial.clone()
        owner = _owner(SimpleNamespace(**vars(ly)), rank, record, c)
        mine = SimpleNamespace(**vars(ly))
        mine.qa_kv = lambda rows, **_: projected.append(len(rows)) or ly.qa_kv(rows)
        if ly.has_indexer:
            mine.idx_proj = ly.idx_proj_all[rank * HEADS:(rank + 1) * HEADS]
        shared = _cold(owner, mine, tokens, record) if cold else {"topk": "previous"}
        out = target.Target.attention(owner, mine, x, step, "table", shared)
        assert projected == [target.Shard.of(tokens, rank, WORLD).rows]
        return None, seen.local.log, out

    def sequence_parallel(rank, c):
        seen.local.log = {}
        shard = target.Shard.of(tokens, rank, WORLD)
        c.scatter_sum = lambda padded, sh: padded[sh.first:sh.first + sh.rows].clone()
        owner = _owner(ly, rank, record, c)
        shared = _cold(owner, ly, tokens, record) if cold else {"topk": "previous"}
        out = target.Target.attention(owner, ly, shard.take(x), step, "table", shared, shard)
        return shard, seen.local.log, out

    if ly.has_indexer:
        ly.idx_proj = ly.idx_proj_all[:HEADS]      # the rank's view; _prompt_rows reads its row count only
    results, whole = _on_ranks(sequence_parallel), _on_ranks(unsplit)
    expected_consumers = {"qr", "window"} | ({"head"} if ly.has_indexer else set()) | (
        {"latent"} if ly.owns_kv else set()) | ({"c2"} if ly.owns_kv and ly.ratio == 2 else set()) | (
        {"packed"} if cold else set()) | ({"pages"} if cold and ly.owns_kv else set())
    for rank, (shard, log, out) in enumerate(results):
        want, want_out = reference(rank)
        assert set(log) == set(want) == expected_consumers
        for name in want:
            (got,), (wanted,) = log[name], want[name]
            assert got.dtype == wanted.dtype and torch.equal(got, wanted), f"{kind} rank {rank}: {name} differs"
        assert out.dtype == want_out.dtype == torch.float16
        assert torch.equal(out, shard.take(want_out)), f"{kind} rank {rank}: output rows differ"
        _, log, out = whole[rank]
        assert set(log) == set(want) and all(torch.equal(log[name][0], want[name][0]) for name in want)
        assert torch.equal(out, want_out)


def test_a_rank_projects_up_to_192_rows_in_the_decode_rows_passes():
    """The limit is the shard's, so that every rank runs the same kernel, the last one's fewer rows too."""
    from providerone.families.deepseek_v4.cuda import target

    for tokens, options in ((65, {"max_rows": 192}), (577, {"max_rows": 192}), (1536, {"max_rows": 192}), (1537, {})):
        for rank in (0, 7):
            calls, t, shard = [], object.__new__(target.Target), target.Shard.of(tokens, rank, WORLD)
            t._norm, t.c = lambda x, weight: x, SimpleNamespace(gather_rows=lambda rows, shard: rows)
            ly = SimpleNamespace(qa_kv=lambda x, calls=calls, **more: calls.append(more) or (x, x), q_norm=None, kv_norm=None)
            t._latents(ly, torch.zeros(shard.rows, 1), shard)
            assert calls == [options], (tokens, rank)


def test_verify_frames_and_decode_rows_project_every_row_on_every_rank():
    from providerone.families.deepseek_v4.cuda import target

    t = object.__new__(target.Target)
    t.w = SimpleNamespace(rank=7)
    prompt, frame = SimpleNamespace(spec=None), SimpleNamespace(spec="a verify frame's")
    assert t._eighth(prompt, 64) is None and t._eighth(frame, 96) is None
    assert t._eighth(prompt, 65) == target.Shard(65, 9, 63, 2)


class _NoHostCopies(torch.overrides.TorchFunctionMode):
    """Fails on a tensor made from host values and on a host read: on the GPU each waits for the whole stream."""

    WAITS = {torch.tensor, torch.as_tensor, torch.from_numpy, torch.Tensor.new_tensor, torch.Tensor.tolist,
             torch.Tensor.item, torch.Tensor.cpu, torch.Tensor.numpy, torch.Tensor.__int__, torch.Tensor.__bool__,
             torch.Tensor.nonzero}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        assert func not in self.WAITS, f"{func} waits for the stream"
        # a number assigned to one element is copied from the host as well
        assert func is not torch.Tensor.__setitem__ or isinstance(args[2], torch.Tensor), "an element set from the host"
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("kind,limit", (("window", "SPLIT_MAX_WINDOW"), ("compressed", "SPLIT_MAX_COMPRESSED")))
def test_short_prompt_steps_turn_their_output_in_the_attentions_launch(monkeypatch, kind, limit):
    """H64 prompt rows up to the layer kind's limit: the split attention turns the output, by the operand of the query's
    turn. More rows, window rows left out before them, and a cold prompt's operands: no split, the output turns after, by
    the same operand."""
    from dataclasses import replace

    from providerone.families.deepseek_v4.cuda import target
    from providerone.families.deepseek_v4.cuda.kernels import rotor_rope

    limit = getattr(target, limit)
    assert 64 < limit < target.SP_MIN                       # the split form never meets one rank's part of the rows
    assert rotor_rope.PROMPT_ROWS == 65                     # from the first row count behind the decode launches'
    ly = _layer(kind, torch.Generator().manual_seed(5))
    monkeypatch.setattr(rotor_rope, "rope_cs", lambda positions, table: (table, len(positions)))
    for tokens, first, cold, split in ((65, 0, False, True), (limit, 0, False, True), (limit + 1, 0, False, False),
                                       (65, 9, False, False), (65, 0, True, False)):
        seen, calls = SimpleNamespace(), []
        record = _patch_kernels(monkeypatch, seen)
        seen.local.log = {}
        owner = _owner(ly, 0, record, SimpleNamespace(sum=lambda partial, dtype=None: partial,
                                                      gather_rows=lambda rows, own: rows[:1].expand(own.tokens, -1),
                                                      part_dtype=lambda *_: torch.float16,
                                                      sum_parts=lambda partial, dtype: partial))
        shared = {"topk": "previous", "rotor_valid": torch.ones(tokens, dtype=torch.bool)}
        if cold:
            shared = _cold(owner, ly, tokens, record)
        owner.rotor_cache = SimpleNamespace(
            status="status", pack_window=lambda x, *_, **__: x,
            rope_rotate=lambda query, *more: calls.append(("query", more[-1])) or query,
            unrotate_rope_qdq=lambda output, *more: calls.append(("output", more[-1])) or output)
        owner._attend = lambda query, *_, turn=None, **__: calls.append(("attention", turn)) or query / 512
        step = replace(_step(tokens), window_from=first)
        assert target.Target.attention(owner, ly, torch.ones(tokens, HIDDEN).half(), step, "table", shared) is not None
        cs = ("table", tokens)
        assert calls == ([("attention", None)] if cold else [("query", cs), ("attention", (cs, "status", ly.index))]
                         if split else [("query", cs), ("attention", None), ("output", cs)]), (tokens, first, cold)


@pytest.mark.parametrize("tokens, left, limit", (
    (8192, 2541, 576), (2700, 1030, 576), (2541, 2033, 576), (1525, 1017, 576), (1025, 128, 576), (8192, 0, 576),
    (700, 509, 576), (576, 509, 576), (1152, 576, 576), (577, 300, 576), (1017, 509, 256), (509, 300, 256), (400, 130, 256),
    (513, 0, 256)))
def test_a_chunk_goes_on_with_its_last_rows(monkeypatch, tokens, left, limit):
    """Target._trim, from and to every kind of shard: this rank's part of the last ``left`` rows, bit for bit, and the
    step and shared state of those rows, after layer 20 stored the compressed KV of all of them, without a wait for the
    device. The unsolved mixes of a small shard go on solved."""
    from dataclasses import replace

    from providerone.cuda.sm70 import ds41_hc
    from providerone.families.deepseek_v4.cuda import target

    monkeypatch.setattr(target, "SP_MIN", limit)
    monkeypatch.setattr(ds41_hc, "mixes", lambda mix: tuple(mix[:, 4 * k:4 * k + 4].clone() for k in range(3)))

    def whole(*shape):
        return torch.arange(tokens * torch.Size(shape).numel(), dtype=torch.float32).view(tokens, *shape)

    hidden, inputs, mix = whole(4, 3), whole(5) + 0.5, tuple(whole(4) - k for k in range(3))
    first = 100                                    # a resumed chunk
    step = replace(_step(tokens), positions=torch.arange(first, first + tokens), image=torch.arange(tokens) % 3 == 0,
                   prefill=[(0, 0, tokens, first + tokens - 1)], image_rows="rows", features="features")
    of = lambda count, rank: target.Shard.of(count, rank, WORLD) if count >= target.SP_MIN else None

    def run(rank, c):
        t, stored, shard = object.__new__(target.Target), [], of(tokens, rank)
        t.w, t.c, t.compressed_rope = SimpleNamespace(rank=rank), c, "rope"
        t._compressor_rows = lambda ly, x, shard: c.gather_rows(x, shard)
        t._store_kv = lambda ly, x, step, table, shared, compressed: stored.append(
            (x if compressed is None else compressed, step.positions))
        shared = {"topk": "layer 14's", "rotor_valid": torch.arange(tokens), "index_candidates": torch.arange(tokens) + 7,
                  ("rope_cs", 0): "of every row"}
        st = {"step": step, "shard": shard, "shared": shared, "skipped": 0, "image": step.image, "hidden": None, "mix": None,
              "native_hc": shard is not None and shard.small}
        mine = (lambda x: x) if shard is None else shard.take
        parts = mine(hidden), mine(inputs), mine(torch.cat(mix, 1)) if st["native_hc"] else tuple(map(mine, mix))
        with _NoHostCopies():
            out = t._trim(st, SimpleNamespace(owns_kv=True), *parts, left)
        return st, stored, out

    for rank, (st, stored, (residual, rows, mixes)) in enumerate(_on_ranks(run)):
        (kv, positions), = stored
        assert torch.equal(kv, inputs) and torch.equal(positions, step.positions)
        if not left:
            assert residual is rows is mixes is None
            continue
        after = of(left, rank)
        assert st["shard"] == after and not st["native_hc"]
        mine = (lambda x: x[tokens - left:]) if after is None else (lambda x: after.take(x[tokens - left:]))
        for got, want in zip((residual, rows, *mixes), (hidden, inputs, *mix), strict=True):
            assert torch.equal(got, mine(want)), rank
        now, last = st["step"], first + tokens
        assert now.positions.tolist() == list(range(last - left, last)) and now.prefill == [(0, 0, left, last - 1)]
        assert len(now.ids) == len(now.valid) == len(now.token_req) == left and st["skipped"] == tokens - left
        assert torch.equal(now.qsl, step.qsl.new_tensor([0, left])) and now.qsl.dtype == step.qsl.dtype
        assert now.qsl_cpu == [0, left] and now.kv_stored and now.features is now.image_rows is None
        assert torch.equal(now.image, step.image[tokens - left:]) and st["image"] is now.image
        assert set(st["shared"]) == {"topk", "rotor_valid", "index_candidates"}
        assert st["shared"]["rotor_valid"].tolist() == list(range(tokens - left, tokens))
        assert st["shared"]["index_candidates"].tolist() == list(range(tokens - left + 7, tokens + 7))


def test_every_rank_takes_the_same_kernels_for_its_rows():
    """A chunk's shards are small on every rank or on none, whatever the last rank's row count; the small ones fit the
    meeting kernels, and the others' rows exceed what the kernels for whole requests take. The limit stays above the band
    whose output projection does not write the scattered sum."""
    from providerone.cuda.sm70 import ds41_hc, ds41_route
    from providerone.cuda.sm70.ds41_dense import ROWS_BAND
    from providerone.cuda.sm70.ds41_gate import MAX_ROWS
    from providerone.families.deepseek_v4.cuda import target
    from providerone.families.deepseek_v4.cuda.kernels import band, index_shard

    whole = max(64, ROWS_BAND, MAX_ROWS, band.HC_ROWS, index_shard.HEAD_WEIGHT_ROWS)
    assert target.SP_MIN > ROWS_BAND and target.SMALL_SHARD <= min(ds41_hc.MAX_TOKENS, ds41_route.MAX_TOKENS)
    for tokens in range(ROWS_BAND + 1, 8193):
        shards = [target.Shard.of(tokens, rank, WORLD) for rank in range(WORLD)]
        assert len({shard.small for shard in shards}) == 1
        assert shards[0].small == (tokens <= 576) and (shards[0].small or shards[-1].rows > whole)


@pytest.mark.parametrize("tokens, limit, native", ((64, 256, True), (65, 256, False), (255, 256, False), (256, 256, True),
                                                   (457, 256, True), (576, 576, True), (577, 576, False)))
def test_small_shards_begin_in_the_decode_rows_transition(monkeypatch, tokens, limit, native):
    """``begin``: of 457 rows the first rank holds 58 and the last 51, and every rank keeps its mixes unsolved."""
    from providerone.cuda.sm70 import ds41_hc
    from providerone.families.deepseek_v4.cuda import target

    monkeypatch.setattr(target, "SP_MIN", limit)
    monkeypatch.setattr(ds41_hc, "transition", lambda hidden, y, mix, *_: ("inputs", y.clone()))
    for rank in (0, 7):
        t = _beginning(rank, native_hc=True)
        st = t.begin(_step(tokens))
        rows = len(st["hidden"])
        assert st["native_hc"] is native and (st["mix"] is not None) is native and (st["pre"] is None) is native
        assert rows == (tokens if st["shard"] is None else st["shard"].rows)
        if native:
            first = 0 if st["shard"] is None else st["shard"].first
            assert torch.equal(st["mix"][1][:, 0], 2 * torch.arange(first, first + rows))


def _beginning(rank, native_hc):
    """A Target with what ``begin`` uses: a token's embedding is (2 t, 2 t + 1)."""
    from providerone.families.deepseek_v4.cuda import target

    t = object.__new__(target.Target)
    layer = SimpleNamespace(attn_norm=None, hc={"attn_fn": None, "attn_scale": None, "attn_base": None})
    t.g, t.w = SimpleNamespace(hc=4, hidden=2), SimpleNamespace(rank=rank, layers=[layer] * 40)
    t.slots, t.engram_trace, t.native_hc, t.meeting = 3, None, native_hc, None
    t.hash_state = type("Hashes", (), {"__call__": lambda *_: None, "commit_all": lambda *_: None})()
    t.embed = lambda ids, transition: torch.arange(2 * len(ids)).view(-1, 2)
    t.hc_pre0, t.rotor_cache = torch.eye(1, 4), None
    return t


@pytest.mark.parametrize("tokens,first,cold", ((575, 0, True), (576, 0, True), (1023, 0, True), (1024, 0, False),
                                               (576, 64, False)))
def test_cold_prompts_keep_their_operands_when_they_are_sharded(monkeypatch, tokens, first, cold):
    """``begin``: SP_MIN decides the shard, COLD_MAX the operand formats of a cold prompt's attention."""
    from dataclasses import replace

    from providerone.families.deepseek_v4.cuda import target

    t = _beginning(7, native_hc=False)
    t.rotor_cache = object()
    t.pool = SimpleNamespace(layout=SimpleNamespace(block_size=64))
    step = replace(_step(tokens), positions=torch.arange(first, first + tokens),
                   prefill=[(0, 0, tokens, first + tokens - 1)])
    st = t.begin(step)
    assert (st["shard"] is not None) == (tokens >= target.SP_MIN)
    rows = torch.arange(tokens)[-(tokens - 7 * -(-tokens // WORLD)):] if st["shard"] else torch.arange(tokens)
    assert torch.equal(st["hidden"], torch.stack((2 * rows, 2 * rows + 1), 1)[:, None].expand(-1, 4, -1).float())
    assert ("rotor_cold_legacy" in st["shared"]) == cold


def test_shard_fp32_compressor_takes_the_whole_forwards_band(monkeypatch):
    """The ratio-2 compressor's shard rows (66..1024 at >= SP_MIN tokens) would fall in ds41_gate.rows' band
    (<= ROWS_MAX) by their own count; with the forward's row count they take tensor_rows, the full rows' path whose
    rows are independent of M, so the gathered values and scores are the full path's bits."""
    from providerone.cuda.sm70 import ds41_gate
    from providerone.families.deepseek_v4.cuda import target

    calls = []
    monkeypatch.setattr(ds41_gate, "rows_admit", lambda x, w: 1 <= x.shape[0] <= ds41_gate.ROWS_MAX)
    monkeypatch.setattr(ds41_gate, "tensor_admit", lambda x, w, shifts: True)
    monkeypatch.setattr(ds41_gate, "rows", lambda x, w: calls.append("rows") or [None] * len(w))
    monkeypatch.setattr(ds41_gate, "tensor_rows", lambda x, w, shifts: calls.append("tensor") or [None] * len(w))
    weight = torch.zeros(64, 512, dtype=torch.bfloat16)
    rows = torch.zeros(122, 512, dtype=torch.float16)
    target.Target._fp32_linear(rows, weight, weight, shifts=(0, 0))
    target.Target._fp32_linear(rows, weight, weight, shifts=(0, 0), tokens=1025)
    target.Target._fp32_linear(rows[:100], weight, weight, shifts=(0, 0), tokens=200)
    assert calls == ["rows", "tensor", "rows"]


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
def test_prompt_wo_b_writes_the_partial_that_the_sum_takes(monkeypatch, dtype):
    """Above the dmv13 rows band and below the shards', wo_b's GEMM output is the cross-rank sum's operand itself, in the
    dtype that the sum's path takes: FP32 for a mailbox (values FP16 cannot hold arrive unrounded), FP16 for NCCL."""
    from providerone.families.deepseek_v4.cuda import target

    g = torch.Generator().manual_seed(3)
    ly = _layer("window", g)
    tokens, written = 65, []

    class Fine:
        def gemm(self, x, outs):
            assert x.dtype == torch.float16 and x.shape == (tokens, 8)
            written.append(outs[0].fill_(1 + 2.0 ** -20))           # not an FP16 value
            return outs

    ly.wo_b = Fine()
    seen = SimpleNamespace()
    _patch_kernels(monkeypatch, seen)
    seen.local.log = {}
    calls = []
    sums = SimpleNamespace(part_dtype=lambda *shape: dtype if shape == (tokens, HIDDEN) else None,
                           sum_parts=lambda partial, to: calls.append((partial, to)) or "summed",
                           gather_rows=lambda rows, own: rows.new_zeros(own.tokens, rows.shape[1]))
    owner = _owner(ly, 0, lambda *_: None, sums)
    out = target.Target.attention(owner, ly, _ints(g, tokens, HIDDEN), _step(tokens), "table", {"topk": "previous"})
    (partial, to), = calls
    assert out == "summed" and to == torch.float16 and partial is written[0]
    assert partial.dtype == dtype and partial.shape == (tokens, HIDDEN)
