"""The embedding model and the reranker beside a main model: their queue and time slices, the control frames, the requests,
the two endpoints, the options."""

import array
import base64
import inspect
import json
import threading
import time
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from tensorfold.companions import SHARE, CompanionConfig, prepare, worker
from tensorfold.companions.frontend import Cancelled, Frontend, json_vectors
from tensorfold.companions.packed import Batch, Packing
from tensorfold.companions.prepare import Media, Sequence
from tensorfold.companions.worker import AHEAD, AUDIO, BEGIN, EMBED, FINISH, IMAGE, RERANK, RUN, Companions, Cost, Work
from tensorfold.cuda.scheduler import Scheduler
from tensorfold.server.errors import CapacityError, ContextLengthError, ModelNotFound, RequestError, error_body

WAIT = 10


class Part:
    """A model whose answer is its input's token sum (and what its media held), after ``layers`` layers in order."""

    layers, pixels = 6, 4

    def __init__(self, kind):
        self.kind, self.causal = kind, kind == RERANK

    def begin(self, value, *rest):
        return {"value": value, "rest": rest, "next": 0}

    def run(self, state, stop):
        assert state["next"] < stop <= self.layers
        state["next"] = stop

    def finish(self, state):
        assert state["next"] == self.layers
        if self.kind in (IMAGE, AUDIO):
            return state["value"].sum()
        batch, media = state["value"], state["rest"][0] if state["rest"] else ()
        bins, length = batch.ids.shape
        out = []
        for last in batch.spans[1] - 1:                                 # what an input's last token may look at
            own, end, head, stop = batch.table[1:, last // length, last % length]
            out.append(float(batch.ids[last // length][[*range(head, stop), *range(own, end)]].sum()))
        for row, _first, feature in media:
            out[row] += float(feature)
        if self.kind == RERANK:
            return torch.tensor(out)
        return torch.tensor([[value, 1.0, *[0.0] * 766] for value in out])


def companions(layer_ms=1.0):
    own = Companions.__new__(Companions)
    own.config = CompanionConfig.__new__(CompanionConfig)
    own.rank, own.world, own.device, own.bytes = 0, 1, torch.device("cpu"), 0
    own.parts = {kind: Part(kind) for kind in (EMBED, RERANK, IMAGE, AUDIO)}
    own.states, own.features = {}, {}
    own.costs, own.recorded = {kind: Cost([(1, layer_ms)]) for kind in own.parts}, {}
    return own


def logged(own):
    log = []

    def announce(op, part, handle, x=0, ids=(), data=None):
        log.append((op, part, handle, x))
        return own.run(op, part, handle, x, ids, data)

    return announce, log


def text(*tokens):
    return Sequence(np.asarray(tokens, np.int32))


def finish(work):
    for _ in range(500):
        if not work.step(False):
            return
    raise AssertionError("the work did not end")


def recorded(own, part, passes):
    """Give ``part`` passes {kind: (tokens of a bin, bins, parts, ms a part)}."""
    for kind, (length, bins, parts, ms) in passes.items():
        own.parts[kind] = one = Part(part)
        one.model, one.layers, one.length, one.bins, one.rows, one.inputs = one, parts, length, bins, bins * length, bins * length // 2
        own.costs[kind] = Cost([(one.rows, ms)])
        own.recorded.setdefault(part, []).append(kind)


def test_a_long_pass_takes_the_bins_that_get_most_done():
    """Of texts of 280 tokens a bin of 512 holds one, of 2,048 seven: worth the wider bins' longer attention."""
    own = companions()
    own.costs[EMBED] = cost = Cost([(32, 1.0), (4096, 1.0), (8192, 1.4)], [(8192, 1024, 1.45), (8192, 2048, 1.5), (8192, 8192, 1.8)])
    assert cost.layer(8192, 512) == cost.layer(8192) == pytest.approx(1.4)
    assert cost.layer(8192, 2048) == pytest.approx(1.5) and cost.layer(4096, 2048) == pytest.approx(1.05)
    assert cost.layer(8192, 1536) == pytest.approx(1.475) and cost.layer(8192, 5120) == pytest.approx(1.65)

    def shape(*lengths):
        texts = [text(*[7] * length) for length in lengths]
        kind, packing, places = own.pack(EMBED, texts, texts)
        return kind, packing.opened, packing.width, len(places)

    assert shape(*[280] * 60) == (EMBED, 8, 2048, 56)
    assert shape(*[250] * 60) == (EMBED, 30, 512, 60)                   # two a bin: the narrow ones are as full
    assert shape(5000, 3000, 100) == (EMBED, 1, 8100, 3)                # two bins of 5,000 would hold them too, in 10,000 rows
    assert shape(9000, 100) == (EMBED, 1, 9000, 1)                      # one beyond every bin runs alone
    twice = Cost([(8192, 1.0), (16384, 2.0)], [(8192, 8192, 1.2), (16384, 8192, 2.2), (8192, 4096, 1.0)])
    assert twice.layer(8192, 8192) == pytest.approx(1.2) and twice.layer(8192, 8191) == pytest.approx(1.2, abs=1e-3)
    cost.more[1:] = [(length, 9.0) for length, _ in cost.more[1:]]
    assert shape(*[280] * 60) == (EMBED, 32, 512, 32)                   # where they cost too much, one a bin


def test_a_batch_is_shorter_while_the_other_kind_waits():
    work = Work(companions())
    texts = [text(*[7] * 500) for _ in range(80)]
    work.submit(EMBED, texts)
    work._next()
    assert len(work.batch) == 32                                        # 16,384 rows
    work.submit(RERANK, [text(1)])
    work.last = RERANK
    work._next()
    assert len(work.batch) == 16                                        # 8,192: the rerank is next


def test_a_packed_batch_tells_every_token_its_position_and_keys():
    owner, other = object(), object()
    packing = Packing(8, 2)
    rows = [np.arange(10 * i, 10 * i + n, dtype=np.int32) for i, n in enumerate((4, 3, 6, 2))]
    for row in rows[1:3]:
        row[:2] = rows[0][:2]
    assert [packing.add(row, 2 * (i < 3), owner if i < 3 else other) for i, row in enumerate(rows)] == [True] * 4
    assert not packing.add(rows[0]) and (packing.inputs, packing.asked, packing.rows) == (4, 15, 16)
    batch = Batch.of(packing.words(), causal=True)
    # Two shared tokens, two and one of the first two inputs, three unused; the shared ones again, then the other two inputs.
    assert batch.ids.tolist() == [[0, 1, 2, 3, 12, 0, 0, 0], [0, 1, 22, 23, 24, 25, 30, 31]]
    position, own, end, head, stop = batch.table.tolist()
    assert position == [[0, 1, 2, 3, 2, 0, 0, 0], [0, 1, 2, 3, 4, 5, 0, 1]]
    assert own == [[0, 0, 2, 2, 4, 0, 0, 0], [0, 0, 2, 2, 2, 2, 6, 6]] and end == [[1, 2, 3, 4, 5, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8]]
    assert head == [[0] * 8] * 2 and stop == [[0, 0, 2, 2, 2, 0, 0, 0], [0, 0, 2, 2, 2, 2, 0, 0]]
    assert batch.spans.tolist() == [[2, 4, 10, 14], [4, 5, 14, 16]]
    both = Batch.of(packing.words(), causal=False).table[1:3, 1]
    assert both.tolist() == [[0, 0, 2, 2, 2, 2, 6, 6], [2, 2, 6, 6, 6, 6, 8, 8]]

    one = Packing(100)
    assert one.add(rows[0]) and not one.add(np.zeros(97, np.int32)) and one.rows == 4
    assert Batch.of(one.words([(0, 1, 7)]), causal=False).media == ((0, 1, 7),)
    for wrong in ([1, 4, 1, 0, 3, 0, 0, 0, 1, 2, 3, 4], [1, 4, 1, 0, 4, 1, 1, 0, 1, 2, 3, 4], [2, 2, 1, 0, 4, 0, 0, 0, 1, 2, 3, 4]):
        with pytest.raises(ValueError, match="do not cover"):       # a token too few, a shared token not in front, a piece in two bins
            Batch.of(wrong, causal=True)


def test_waiting_inputs_take_the_pass_that_answers_most_a_millisecond():
    own = companions()                                                  # 1 ms a layer and token, six layers
    recorded(own, EMBED, {16: (8, 1, 1, 3.0), 17: (16, 2, 1, 5.0), 18: (40, 1, 1, 17.0)})
    pick = lambda *sizes: (lambda kind, packing, _: (kind, packing.inputs))(*own.pack(EMBED, [text(*[1] * n) for n in sizes], sizes))
    assert [pick(8), pick(2, 3), pick(8, 8), pick(8, 7, 2, 16), pick(8, 8, 9, 8), pick(17)] \
        == [(16, 1), (16, 2), (17, 2), (17, 3), (17, 3), (EMBED, 1)]
    assert own.pack(RERANK, [text(1)], [0])[0] == RERANK
    own.costs[17].factor = 4.0                                          # live slices took longer than a slice may
    assert pick(16) == (EMBED, 1)
    assert 17 in [pick(16)[0] for _ in range(20)]                       # and is tried again: one slow moment is not forever
    own.costs[EMBED].factor = 4.0                                       # nor for the layers launched one by one
    own.costs[17].factor = 1.5
    assert pick(3, 2)[0] == 16 and own.costs[EMBED].factor < 4.0
    own.costs[EMBED].factor = 0.9                                       # faster than at startup: that is no slow moment
    assert pick(3, 2)[0] == 16 and own.costs[EMBED].factor == 0.9
    own.costs[EMBED].factor = 1.0
    own.costs[17] = Cost([(32, 5.0)])
    own.parts[17].layers = 2                                            # two parts of 5 ms each

    announce, log = logged(own)
    work = Work(own, announce)
    first, long, free = (work.submit(EMBED, inputs) for inputs in ([text(1, 2, 3, 4, 5, 6), text(3)], [text(*[1] * 40)], [text(9)]))
    finish(work)
    assert [row[0] for row in first.results] == [21, 3] and long.results[0][0] == 40 and free.results[0][0] == 9
    assert log[:3] == [(BEGIN, 16, 0, 0), (RUN, 16, 0, 1), (FINISH, 16, 0, 0)] and log[3] == (BEGIN, EMBED, 0, 0)
    log.clear()
    pair = work.submit(EMBED, [text(*[1] * 16), text(*[2] * 16)])
    assert work.step(False) and log == [(BEGIN, 17, 0, 0), (RUN, 17, 0, 2), (FINISH, 17, 0, 0)]
    finish(work)
    assert [row[0] for row in pair.results] == [16, 32]
    count = work.snapshot()["embedding"]
    assert (count["batches"], count["replayed"]) == (3, 2) and count["gpu_ms"] == 3.0 + 240.0 + 10.0
    own.config, own.recorded_bytes = SimpleNamespace(embedding_name="e", rerank_name="r"), 3 << 20
    assert "passes recorded in 3 MiB (8 embedding tokens 3.0 ms, 32 embedding tokens 10.0 ms, 40 embedding" in own.summary(0)


def test_one_pass_takes_everything_where_it_ends_before_several_would():
    def passes(costs, *sizes):
        own = companions()
        recorded(own, EMBED, {16: (8, 1, 1, 3.0), 17: (8, 2, 1, costs), 18: (32, 1, 1, 9.0)})
        announce, log = logged(own)
        request = (work := Work(own, announce)).submit(EMBED, [text(*[1] * n) for n in sizes])
        finish(work)
        assert [row[0] for row in request.results] == list(sizes)
        return [part for op, part, *_ in log if op == BEGIN]

    assert passes(5.0, 8, 2) == [17]                    # 8 of 3 ms do more a millisecond, but the 2 left would take 3 ms more
    assert passes(5.9, 8, 8) == [17] and passes(6.5, 8, 8) == [16, 16]
    assert passes(6.5, 8, 8, 7) == [18]                 # three of 3 ms take as long as one of 9
    assert passes(6.5, 8, 8, 8, 8) == [18]
    assert passes(20.0, *[8] * 5) == [18, 16]           # more than any recorded pass holds: the most a millisecond first


def test_a_requests_inputs_go_longest_first_and_a_pass_takes_each_that_still_fits():
    own = companions()
    recorded(own, EMBED, {16: (16, 1, 1, 4.0)})
    work = Work(own)
    mixed = work.submit(EMBED, [text(*[1] * n) for n in (3, 12, 9, 4, 6)])
    other = work.submit(EMBED, [text(7), text(*[1] * 40)])
    batches, run = [], work._run
    work._run = lambda part, kind, packing, batch: batches.append([len(item.sequence) for item in batch]) or run(part, kind, packing, batch)
    finish(work)
    assert batches == [[12, 4], [9, 6, 1], [3], [40]]
    assert [row[0] for row in mixed.results] == [3, 12, 9, 4, 6] and [row[0] for row in other.results] == [7, 40]


def test_a_search_behind_a_list_of_documents_is_in_the_next_pass():
    own = companions()
    recorded(own, EMBED, {16: (16, 1, 1, 4.0)})
    work = Work(own)
    documents = work.submit(EMBED, [text(*[1] * 7) for _ in range(6)])
    listed, search, longer = (work.submit(EMBED, inputs) for inputs in ([text(1), text(2)], [text(9)], [text(*[1] * 8)]))
    work._next()
    assert [item.request for item in work.batch] == [documents, search, documents, listed]     # 7 + 1 + 7 rows, and 1 that is left
    finish(work)
    assert [row[0] for row in documents.results] == [7] * 6 and [row[0] for row in listed.results] == [1, 2]
    assert search.results[0][0] == 9 and longer.results[0][0] == 8


def test_small_requests_overtake_a_long_pass_in_every_other_slice(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr("tensorfold.companions.worker.time.perf_counter", lambda: clock.now)
    own = companions()
    own.costs[EMBED] = own.costs[RERANK] = Cost([(1, 1.0), (600, 3.0)])           # six layers
    recorded(own, EMBED, {16: (16, 1, 1, 4.0)})
    recorded(own, RERANK, {17: (16, 1, 1, 5.0)})
    announce, log = logged(own)
    work = Work(own, announce)
    documents = work.submit(EMBED, [text(*[1] * 600)])
    work.step(True)
    assert log == [(BEGIN, EMBED, 0, 0), (RUN, EMBED, 0, 5)]            # 16 ms hold five layers
    head = [5] * 6
    search, pairs = work.submit(EMBED, [text(7)]), work.submit(RERANK, [Sequence(np.asarray(head + [n], np.int32), shared=6) for n in (1, 2)])
    log.clear(), work.step(True)
    assert not log                                                      # the replies' share comes first
    clock.now += 1.0
    work.step(True)
    assert log[:3] == [(BEGIN, 16, AHEAD, 0), (RUN, 16, AHEAD, 1), (FINISH, 16, AHEAD, 0)]
    assert log[3:] == [(RUN, EMBED, 0, 6), (FINISH, EMBED, 0, 0)]
    clock.now += 1.0
    finish(work)
    assert documents.results[0][0] == 600 and search.results[0][0] == 7 and pairs.results == [31, 32]
    assert not own.states and work.snapshot()["waiting_tokens"] == 0

    documents = work.submit(EMBED, [text(*[1] * 3000), text(*[1] * 2000)])      # a layer of 25 ms does not fit behind them: it has its own slice
    order = []
    for i in range(20):
        clock.now += 1.0
        log.clear()
        if i < 12:
            work.submit(EMBED, [text(i)])
        work.step(True)
        order.append([part for op, part, *_ in log if op == RUN])
    assert [row[0] for row in documents.results] == [3000, 2000] and order[:12] == [[16], [EMBED]] * 6


def test_free_rows_of_a_recorded_pass_take_inputs_that_wait_behind():
    own = companions()
    recorded(own, RERANK, {16: (64, 1, 1, 3.0)})
    announce, log = logged(own)
    work = Work(own, announce)
    head = [5] * 10
    first = work.submit(RERANK, [Sequence(np.asarray(head + [n], np.int32), shared=10) for n in (1, 2, 3)])
    longer = work.submit(RERANK, [text(*[1] * 45), text(*[1] * 60)])
    last = work.submit(RERANK, [text(7)])
    finish(work)
    assert first.results == [51, 52, 53] and longer.results == [45, 60] and last.results == [7]
    # 13 tokens of the first request, 45 and 1 behind them; then the 60 that did not fit.
    assert [entry for entry in log if entry[0] == BEGIN] == [(BEGIN, 16, 0, 0)] * 2


def test_answers_come_back_to_their_callers_and_the_two_kinds_take_turns():
    announce, log = logged(own := companions())
    work = Work(own, announce)
    a = work.submit(EMBED, [text(1, 2), text(3), text(4, 5, 6)])
    b = work.submit(RERANK, [text(7), text(8, 1)])
    c = work.submit(EMBED, [text(9)])
    finish(work)
    assert [row[0] for row in a.results] == [3, 3, 15] and b.results == [7, 9] and c.results[0][0] == 9
    assert [part for op, part, *_ in log if op == BEGIN] == [EMBED, RERANK]          # c shares a's batch
    assert work.snapshot()["embedding"]["batches"] == 1 and work.snapshot()["waiting_tokens"] == 0
    assert not own.states and not own.features


def test_beside_replies_a_slice_is_short_and_the_main_model_gets_its_share(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(worker.time, "perf_counter", lambda: clock.now)
    announce, log = logged(own := companions(layer_ms=5.0))
    work = Work(own, announce)
    request = work.submit(EMBED, [text(1)])
    assert work.step(True) and [entry[3] for entry in log if entry[0] == RUN] == [3]          # 16 ms: three layers of 5 ms
    clock.now += 0.045
    assert work.step(True) and len(log) == 2                                                  # 15 ms are a third of 45.5
    clock.now += 0.001
    assert work.step(True) and [entry[3] for entry in log if entry[0] == RUN] == [3, 6]
    finish(work)                                                                              # no replies: no waiting
    assert request.done.is_set()


def test_deepseeks_startup_gets_the_companions(monkeypatch, tmp_path):
    from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

    got, wanted = {}, object()
    signature = inspect.signature(DS41Engine._initialize)
    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, *args, **options: got.update(
        signature.bind(self, *args, **options).arguments))
    DS41Engine(tmp_path, rank=0, tp=8, master="localhost", master_port=1, context=4096, slots=1, companions=wanted)
    assert got["companions"] is wanted


def test_a_filling_prompt_leaves_room_for_the_next_slice():
    from tensorfold.families.gemma4.sm70.engine import Decoder as Gemma4Decoder
    from tests.test_deepseek_v41_sched import _decoder, _prompt

    work = Work(companions())
    deepseek, gemma = _decoder(), Gemma4Decoder.__new__(Gemma4Decoder)           # DeepSeek: a gap of 175 ms, rounds of 75
    gemma.e = SimpleNamespace(layer_count=16)
    gemma.streams, gemma.round_ms, gemma._absorb = {0: object()}, 60.0, lambda: None
    gemma.prompt_costs = SimpleNamespace(predict=lambda rows: [12.5] * 16)       # 200 ms: two groups of 100
    deepseek.companion_ms = gemma.companion_ms = work.slice_ms
    assert deepseek._group_ms(_prompt()) == 100 and len(gemma._plan(1024)) == 2
    work.submit(EMBED, [text(1)])
    assert deepseek._group_ms(_prompt()) == 100 - worker.SLICE_MS and len(gemma._plan(1024)) == 3
    finish(work)
    assert deepseek._group_ms(_prompt()) == 100


def test_media_are_encoded_first_and_placed_in_their_own_input():
    announce, log = logged(own := companions())
    work = Work(own, announce)
    picture = Media("image", 1, 1, torch.ones(9, 4), (3, 3))
    sound = Media("audio", 2, 1, torch.full((5, 2), 2.0))
    mixed = work.submit(EMBED, [Sequence(np.asarray([1, 0, 0], np.int32), (picture, sound)), text(4)])
    finish(work)
    assert [row[0] for row in mixed.results] == [1 + 36 + 20, 4]
    order = [(op, part) for op, part, *_ in log if op in (BEGIN, FINISH)]
    assert order[:5] == [(BEGIN, IMAGE), (FINISH, IMAGE), (BEGIN, AUDIO), (FINISH, AUDIO), (BEGIN, EMBED)]


def test_far_longer_inputs_run_apart_and_cancelled_ones_not_at_all():
    announce, log = logged(own := companions())
    work = Work(own, announce)
    short, long = work.submit(EMBED, [text(1)]), work.submit(EMBED, [text(*[1] * 400)])
    gone = work.submit(EMBED, [text(5)])
    gone.cancelled = True
    finish(work)
    assert short.results[0][0] == 1 and long.results[0][0] == 400 and not gone.done.is_set()
    assert work.snapshot()["embedding"]["batches"] == 2 and work.snapshot()["waiting_tokens"] == 0


def test_too_much_waiting_work_is_refused_for_a_retry_and_a_stop_tells_every_caller(monkeypatch):
    monkeypatch.setattr(worker, "WAITING_TOKENS", 4)
    work = Work(companions())
    first = work.submit(EMBED, [text(1, 2, 3)])
    with pytest.raises(CapacityError):
        work.submit(RERANK, [text(1, 2)])
    work.step(True)                                      # its batch is running
    waiting = work.submit(RERANK, [text(1)])
    work.close(RuntimeError("stopped"))
    assert first.done.is_set() and waiting.done.is_set() and "stopped" in str(first.error)
    assert not work.pending()
    with pytest.raises(CapacityError):
        work.submit(EMBED, [text(1)])


def test_a_result_that_is_not_finite_fails_its_request():
    own = companions()
    own.parts[RERANK].finish = lambda state: torch.tensor([float("nan")])
    work = Work(own)
    request = work.submit(RERANK, [text(1)])
    finish(work)
    assert "not finite" in str(request.error)


def test_the_warm_up_images_fit_the_encoder():
    own = companions()
    for rows in (1260, 9 * 1120):
        (count, pixels, width, height), data, planned = own._sample(IMAGE, rows)
        assert count == planned == width * height <= rows and width % 3 == height % 3 == 0 and data.shape == (count, pixels)


# ---- the control frames


def engine_run(name):
    """An engine's control header and its dispatch of one frame, on a rank that has only companions."""
    if name == "deepseek":
        from tensorfold.families.deepseek_v4.cuda import engine
        cls, code = engine.DS41Engine, engine.OP_COMPANION
    else:
        from tensorfold.families.gemma4.sm70 import engine
        cls, code = engine.Gemma4SM70Engine, engine.OP_COMPANION
    head = engine._HEAD

    def receive(own, frame):
        ids = array.array("i")
        ids.frombytes(frame[head.size:])
        # DeepSeek: with a drafted vector whose tokens are not decided yet
        rank = SimpleNamespace(companions=own, _draft_verify=SimpleNamespace(pending=object()))
        return cls._run(rank, *head.unpack_from(frame), list(ids))

    return head, code, receive


@pytest.mark.parametrize("name", ("deepseek", "gemma"))
def test_the_other_ranks_run_what_rank_0_announces(name):
    head, code, receive = engine_run(name)
    frames, wire = [], []
    leader, follower = companions(), companions()
    leader.world, leader.broadcast = 2, lambda value: wire.append(value.clone())
    follower.world, follower.rank, follower.broadcast = 2, 1, lambda value: value.copy_(wire.pop(0))
    pipes = SimpleNamespace(broken=False, send=frames.append)
    work = Work(leader, worker.over_pipes(leader, pipes, head, code))
    picture = Media("image", 1, 1, torch.ones(9, 4), (3, 3))
    request = work.submit(EMBED, [Sequence(np.asarray([1, 0], np.int32), (picture,))])
    scores = work.submit(RERANK, [text(1, 2), text(3)])
    finish(work)
    out = [value for value in (receive(follower, frame) for frame in frames) if value is not None]
    assert out[0][0].tolist() == request.results[0].tolist() and out[1].tolist() == scores.results == [3, 3]
    assert not follower.states and not follower.features and not wire

    leader.parts[RERANK].run = lambda state, stop: (_ for _ in ()).throw(RuntimeError("out of memory"))
    work.submit(RERANK, [text(1)])
    with pytest.raises(RuntimeError, match="out of memory"):
        finish(work)
    assert pipes.broken


# ---- the scheduler


class Decoder:
    """A main model whose streams reply until ``release``."""

    def __init__(self):
        self.streams, self.filling, self.rounds, self.release = {}, [], 0, threading.Event()

    def live(self):
        return len(self.streams)

    def admit(self, stream):
        stream.sid, stream.st = stream.prompt[0], SimpleNamespace()
        self.streams[stream.sid] = stream

    def owns_admission(self, stream):
        return stream.sid in self.streams

    def round(self):
        self.rounds += 1
        time.sleep(0.001)
        for stream in self.streams.values():
            if self.release.is_set():
                stream.done = True
            elif not stream.done:
                stream.take([5])
        return [stream for stream in self.streams.values() if stream.done]

    def finish(self, streams):
        for stream in streams:
            self.streams.pop(stream.sid, None)

    def drop(self):
        streams, self.streams = list(self.streams.values()), {}
        return streams

    def close(self):
        pass


def scheduled(policy, own=None):
    decoder = Decoder()
    options = {"max_waiting_input_bytes": 1 << 30, "max_pending_requests": 8} if policy == "fifo" else {}
    owner = Scheduler(decoder, max_streams=2, admission_policy=policy, **options)
    owner.companions = Work(own or companions(), wake=owner.waiting.wake)
    return owner.start(), decoder


@pytest.mark.parametrize("policy", ("legacy", "fifo"))
def test_companion_work_runs_with_no_reply_and_beside_one(policy):
    owner, decoder = scheduled(policy)
    try:
        for beside in (False, True):
            if beside:
                reply = threading.Thread(target=lambda: owner.submit([1], 10**6, None, False, lambda tokens: None), daemon=True)
                reply.start()
                while not decoder.rounds or not decoder.live():
                    time.sleep(0.001)
            requests = [owner.companions.submit(kind, [text(2, 3)]) for kind in (EMBED, RERANK)]
            assert all(request.done.wait(WAIT) for request in requests)
            assert requests[0].results[0][0] == 5 and requests[1].results == [5]
            assert bool(decoder.live()) == beside
        decoder.release.set()
        reply.join(WAIT)
        assert not reply.is_alive()
    finally:
        decoder.release.set()
        owner.close()
    with pytest.raises(CapacityError):
        owner.companions.submit(EMBED, [text(1)])


def test_a_companion_failure_ends_its_requests_and_the_replies_beside_it():
    own = companions()
    owner, decoder = scheduled("legacy", own)
    failure = []

    def reply():
        try:
            owner.submit([1], 10**6, None, False, lambda tokens: None)
        except Exception as error:
            failure.append(error)

    thread = threading.Thread(target=reply, daemon=True)
    thread.start()
    try:
        while not decoder.live():
            time.sleep(0.001)
        own.parts[EMBED].run = lambda state, stop: (_ for _ in ()).throw(RuntimeError("a GPU failed"))
        request = owner.companions.submit(EMBED, [text(1)])
        assert request.done.wait(WAIT) and "a GPU failed" in str(request.error)
        thread.join(WAIT)
        assert not thread.is_alive() and "a GPU failed" in str(failure[0])
    finally:
        decoder.release.set()
        owner.close()


def test_a_failed_round_ends_the_companion_work_too():
    """The ranks may be out of step then: a later sum of the companions' could pair with one that the round left over."""
    owner, decoder = scheduled("legacy")
    try:
        decoder.round = lambda: (_ for _ in ()).throw(RuntimeError("a round failed"))
        with pytest.raises(RuntimeError, match="a round failed"):
            owner.submit([1], 4, None, False, lambda tokens: None)
        with pytest.raises(CapacityError, match="a round failed"):
            owner.companions.submit(EMBED, [text(1)])
    finally:
        owner.close()


# ---- the requests as tokens


WORDS = ("[UNK]", "a", "b", "<eos>", "<bos>", "<boi>", "<image>", "<eoi>", "<video>", "<boa>", "<audio>", "<eoa>",
         "<|im_start|>", "<|im_end|>", "<think>", "</think>")
UNK, A, B, EOS, BOS, BOI, PICTURE, EOI, VIDEO, BOA, SOUND, EOA, START, END, THINK, UNTHINK = range(len(WORDS))


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A checkpoint directory of both kinds: words are tokens, the image processor returns one 3 x 3 grid."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({word: i for i, word in enumerate(WORDS[:3])}, "[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(list(WORDS[3:]))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps(dict(
        text_config=dict(vocab_size=len(WORDS), bos_token_id=BOS, eos_token_id=EOS), boi_token_id=BOI, image_token_id=PICTURE,
        eoi_token_id=EOI, video_token_id=VIDEO, boa_token_id=BOA, audio_token_id=SOUND, eoa_token_index=EOA,
        max_position_embeddings=60)))
    grid = torch.stack(torch.meshgrid(torch.arange(3), torch.arange(3), indexing="xy"), -1).view(1, 9, 2)
    asked = []

    def image_processor(images, max_soft_tokens, **_options):
        asked.append(max_soft_tokens)
        return {"pixel_values": torch.zeros(1, 9, 4), "image_position_ids": grid}

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained",
                        lambda *_, **__: SimpleNamespace(image_processor=image_processor, asked=asked))
    return tmp_path


def picture(detail="auto"):
    from io import BytesIO

    image, file = pytest.importorskip("PIL.Image").new("RGB", (4, 4)), BytesIO()
    image.save(file, "PNG")
    url = "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url, "detail": detail}}


def test_an_embedding_request_becomes_token_rows(root):
    inputs = prepare.EmbeddingInputs(root)
    plain, marked, ids = inputs.many(["a b", "a <image> b", [A, B, B]])
    assert plain.ids.tolist() == [BOS, A, B, EOS] and ids.ids.tolist() == [A, B, B]
    assert marked.ids.tolist() == [BOS, A, UNK, B, EOS] and not marked.media             # a marker in a text is text
    mixed, = inputs.many({"content": [{"type": "text", "text": "a"}, picture(), {"type": "text", "text": "b"}, picture()]})
    assert mixed.ids.tolist() == [BOS, A, BOI, PICTURE, EOI, B, BOI, PICTURE, EOI, EOS]
    assert [(piece.first, piece.rows, piece.grid) for piece in mixed.media] == [(3, 1, (3, 3)), (7, 1, (3, 3))]
    for bad in ("", [], [A, 99], [PICTURE], [True], {"content": []}, {"content": [{"type": "text"}]}, {"content": [{"type": "x"}]}, 5, None):
        with pytest.raises(RequestError) as refused:
            inputs.many(bad)
        assert refused.value.param == "input"


def test_an_image_never_takes_more_than_the_servers_limit(root):
    for limit, low in ((1120, 280), (70, 70)):
        inputs = prepare.EmbeddingInputs(root, image_tokens=limit)
        inputs._processor.asked.clear()
        inputs.many([{"content": [picture()]}, {"content": [picture("low")]}])
        assert inputs._processor.asked == [limit, low]


def test_an_input_that_the_context_does_not_hold_is_refused_by_the_code_clients_split_on(root):
    inputs = prepare.EmbeddingInputs(root)
    inputs.context = 8
    with pytest.raises(ContextLengthError) as refused:
        inputs.many([[1], [1] * 9])
    body = error_body(refused.value)
    assert (body["code"], body["param"]) == ("context_length_exceeded", "input")
    assert body["message"] == "This server's maximum context length is 8 tokens for this model; input[1] has 9"


def test_media_are_decoded_only_where_there_is_room(root, monkeypatch):
    inputs = prepare.EmbeddingInputs(root)
    inputs.context = 8
    with pytest.raises(ContextLengthError, match="maximum context length is 8 tokens for this model; input takes more"):
        inputs.many({"content": [picture()] * 100})
    assert len(inputs._processor.asked) == 2 and inputs.media_bytes == 0
    each = 9 * 4 * 4
    monkeypatch.setattr(prepare, "MEDIA_BYTES", 2 * each)
    held = inputs.many([{"content": [picture()]}] * 2)
    assert inputs.media_bytes == 2 * each
    with pytest.raises(CapacityError):
        inputs.many({"content": [picture()]})
    del held
    assert inputs.media_bytes == 0 and len(inputs.many({"content": [picture()]})[0].media) == 1


def avi(frames, rate):
    """RGB frames [n, height, width, 3] as an uncompressed AVI file (not every PyAV build has an encoder)."""
    from struct import pack

    def chunk(name, data):
        return name + pack("<I", len(data)) + data + b"\0" * (len(data) % 2)

    count, height, width, _ = frames.shape
    size = height * width * 3
    main = pack("<14I", 1_000_000 // rate, size * rate, 0, 0, count, 0, 1, size, width, height, 0, 0, 0, 0)
    stream = pack("<4s4sIHHIIIIIIII4H", b"vids", b"DIB ", 0, 0, 0, 0, 1, rate, 0, count, size, 0, 0, 0, 0, width, height)
    bitmap = pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0, size, 0, 0, 0, 0)
    streams = chunk(b"LIST", b"strl" + chunk(b"strh", stream) + chunk(b"strf", bitmap))
    rows = b"".join(chunk(b"00db", frame[::-1, :, ::-1].tobytes()) for frame in frames)
    return chunk(b"RIFF", b"AVI " + chunk(b"LIST", b"hdrl" + chunk(b"avih", main) + streams) + chunk(b"LIST", b"movi" + rows))


def test_a_videos_frames_are_the_official_processors(root):
    pytest.importorskip("av")
    pytest.importorskip("torchvision")
    from transformers import EmbeddingGemma2VideoProcessor
    from transformers.video_utils import VideoMetadata

    every = np.random.default_rng(3).integers(0, 255, (40, 6, 9, 3), np.uint8).repeat(16, 1).repeat(16, 2)
    official, inputs = EmbeddingGemma2VideoProcessor(), prepare.EmbeddingInputs(root)
    inputs._processor, inputs.context = SimpleNamespace(video_processor=official), 4000
    value = {"content": [{"type": "input_video", "input_video": {"data": base64.b64encode(avi(every, 4)).decode(), "format": "avi"}}]}
    meta = VideoMetadata(total_num_frames=40, fps=4.0, duration=10.0, height=96, width=144, frames_indices=list(range(40)))
    want = official(videos=[every], video_metadata=[meta], do_sample_frames=True, return_tensors="pt")
    pixels, places = (want[name].flatten(0, -3) for name in ("pixel_values_videos", "video_position_ids"))
    media = inputs.many(value)[0].media
    assert len(media) == 10 and not (places[10:] >= 0).any()                    # the rest is padding to 32 frames
    for piece, frame, place in zip(media, pixels, places):
        assert torch.equal(piece.data, frame[place[:, 0] >= 0].float())
    inputs.context = 4 * (media[0].rows + 2) + 2                                # four frames fit: spread over the whole clip
    few = inputs.many(value)[0].media
    assert len(few) == 4 and torch.equal(few[0].data, media[0].data) and not torch.equal(few[1].data, media[1].data)


def test_many_texts_are_tokenized_some_at_a_time(root, monkeypatch):
    monkeypatch.setattr(prepare, "TEXT_AT_ONCE", 6)
    inputs = prepare.EmbeddingInputs(root)
    assert [row.ids.tolist()[1:-1] for row in inputs.many(["a", "b b", [A, A, B], "a b a b", "b", "a"])] == [[A], [B, B], [A], [A, B, A, B], [B], [A]]
    taken = []
    ids = inputs.texts(taken.append(text) or text for text in ["a b a", "a", "b", "b"])
    assert next(ids) == [A, B, A] and taken == ["a b a", "a"]           # a refusal of the first leaves the others alone


def test_a_query_and_its_documents_become_prompts(root):
    inputs = prepare.RerankInputs(root)
    one, two = inputs.pairs("a", ["b", {"text": "b <think> a"}], "b b")
    head = [*inputs.before, UNK, B, B, UNK, A, UNK]         # <Instruct>: b b <Query>: a <Document>:
    assert one.ids.tolist() == [*head, B, *inputs.after] and two.ids.tolist() == [*head, B, UNK, A, *inputs.after]
    assert one.shared == two.shared == len(head) + 1 and inputs.pairs("a", ["b"])[0].shared == 0
    assert [len(pair) - pair.shared for pair in inputs.pairs("a", ["b", "b"])] == [1, 1]        # the same document twice
    assert inputs.before[0] == START and inputs.after[:2] == [END, START] and inputs.after[-2:] == [THINK, UNTHINK]
    for query, documents, instruction, param in (("", ["a"], None, "query"), ("a", [], None, "documents"), ("a", [5], None, "documents"),
                                                 ("a", ["b " * 60], None, "documents"), ("a", ["b"], "", "instruction")):
        with pytest.raises(RequestError) as refused:
            inputs.pairs(query, documents, instruction)
        assert refused.value.param == param


# ---- the endpoints


class Inputs:
    context = 64

    def many(self, value):
        if value is None:
            raise RequestError("input is required")
        return [text(*map(ord, item)) for item in ([value] if isinstance(value, str) else value)]

    def pairs(self, query, documents, instruction):
        return [text(len(document["text"] if isinstance(document, dict) else document)) for document in documents]


@pytest.fixture
def frontend():
    """The endpoints' code over a queue that a thread runs."""
    own, stop = companions(), threading.Event()
    front = Frontend.__new__(Frontend)
    front.config = SimpleNamespace(embedding_name="embedder", rerank_name="reranker")
    front.work, front.embedding, front.rerank_inputs = Work(own), Inputs(), Inputs()

    def run():
        while not stop.is_set():
            if not front.work.step(False):
                time.sleep(0.001)

    thread = threading.Thread(target=run)
    thread.start()
    yield front
    stop.set()
    thread.join()


def test_embeddings_reply_as_openais_do(frontend):
    reply = frontend.embeddings({"model": "embedder", "input": ["a", "bc"]})
    assert reply["object"] == "list" and reply["model"] == "embedder"
    assert [(row["object"], row["index"], len(row["embedding"])) for row in reply["data"]] == [("embedding", 0, 768), ("embedding", 1, 768)]
    assert reply["data"][1]["embedding"][0] == ord("b") + ord("c")
    assert reply["usage"] == {"prompt_tokens": 3, "total_tokens": 3}
    cut = frontend.embeddings({"input": "a", "dimensions": 128, "encoding_format": "base64"})["data"][0]["embedding"]
    vector = np.frombuffer(base64.b64decode(cut), "<f4")
    assert vector.shape == (128,) and abs(float(np.linalg.norm(vector)) - 1) < 1e-6


def test_vectors_are_written_as_json_numbers():
    vectors = np.random.default_rng(1).standard_normal((300, 768)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors[0, :4] = 1, -1, 0, -1e-12
    read = np.array([json.loads(row) for row in json_vectors(vectors)])
    assert read.shape == vectors.shape and np.abs(read - vectors).max() <= 5.1e-11
    for wrong in (10.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="between"):
            json_vectors([np.full(4, wrong)])


@pytest.mark.parametrize("round_ms", [12, 20, 45, 90])
@pytest.mark.parametrize("launch", [0.0, 1.0])
def test_companions_keep_to_their_share_beside_rounds_of_any_length(monkeypatch, round_ms, launch):
    """The GPUs run a slice and then the round launched behind it; launching takes ``launch`` of a layer's time."""
    clock, own, used = SimpleNamespace(now=100.0), companions(layer_ms=5.0), [0]
    monkeypatch.setattr(worker.time, "perf_counter", lambda: clock.now)
    free, at = [clock.now], [0]

    def announce(op, part, handle, x=0, ids=(), data=None):
        if op == RUN:
            layers, at[0] = x - at[0], x % Part.layers
            used[0] += 5 * layers
            free[0] = max(free[0], clock.now) + 0.005 * layers
            clock.now += launch * 0.005 * layers
        return own.run(op, part, handle, x, ids, data)

    work = Work(own, announce)
    for _ in range(300):
        if not work.queues[EMBED]:
            work.submit(EMBED, [text(1)])
        work.step(True)
        clock.now = free[0] = max(free[0], clock.now) + round_ms / 1000
    assert 0.1 < used[0] / 1000 / (clock.now - 100) <= SHARE + 0.01


def test_rerank_orders_documents_by_score(frontend):
    body = {"model": "reranker", "query": "q", "documents": ["aa", {"text": "aaaa"}, "a"], "top_n": 2, "return_documents": True}
    reply = frontend.rerank(body)
    assert [(r["index"], r["relevance_score"], r["document"]) for r in reply["results"]] == [
        (1, 4.0, {"text": "aaaa"}), (0, 2.0, {"text": "aa"})]
    assert "document" not in frontend.rerank({"query": "q", "documents": ["a"]})["results"][0]


@pytest.mark.parametrize("route, body, error, param", (
    ("embeddings", {"model": "other", "input": "a"}, ModelNotFound, "model"),
    ("embeddings", {"input": "a", "dimensions": 300}, RequestError, "dimensions"),
    ("embeddings", {"input": "a", "encoding_format": "int8"}, RequestError, "encoding_format"),
    ("rerank", {"query": "q", "documents": ["a"], "top_n": 0}, RequestError, "top_n"),
    ("rerank", {"query": "q", "documents": ["a"], "return_documents": "yes"}, RequestError, "return_documents"),
    ("rerank", ["q"], RequestError, None)))
def test_a_refusal_names_its_field(frontend, route, body, error, param):
    with pytest.raises(error) as refused:
        getattr(frontend, route)(body)
    assert getattr(refused.value, "param", None) == param


def test_a_client_that_left_is_not_waited_for(frontend, monkeypatch):
    monkeypatch.setattr(frontend.work, "submit", lambda part, sequences: worker.Request(part, sequences))
    with pytest.raises(Cancelled):
        frontend.embeddings({"input": "a"}, lambda: True)


def test_the_http_routes_and_the_model_list(frontend):
    pytest.importorskip("jinja2")
    from tensorfold.server.http import models_reply
    from tests.http_fakes import post

    app = SimpleNamespace(companions=frontend, model_ids=("main",), served="main", api_key=None, auth=None)
    for path in ("/v1/embeddings", "/embeddings"):
        status, reply = post(app, {"input": ["\x01", "\x02"]}, path)
        reply = json.loads(reply)
        assert status == 200 and [(row["index"], row["embedding"][0]) for row in reply["data"]] == [(0, 1), (1, 2)]
        assert reply["object"] == "list" and reply["usage"]["total_tokens"] == 2
    for path in ("/v1/rerank", "/rerank", "/v1/reranking", "/reranking"):
        status, reply = post(app, {"query": "q", "documents": ["a", "aa"]}, path)
        assert status == 200 and [row["index"] for row in json.loads(reply)["results"]] == [1, 0]
    status, reply = post(app, {"model": "main", "input": "a"}, "/v1/embeddings")
    assert status == 404 and json.loads(reply)["error"]["code"] == "model_not_found"
    app.companions = None
    assert post(app, {"input": "a"}, "/v1/embeddings")[0] == 404

    app.companions = frontend
    status, reply = models_reply(app, "", 4096)
    assert status == 200 and [entry["id"] for entry in reply["data"]] == ["main", "embedder", "reranker"]
    assert models_reply(app, "embedder", 4096)[1]["max_model_len"] == 64


# ---- the options


def checkpoint(root, kind):
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": kind}))
    return root


def options(tmp_path, *flags, tp="8", companions=(8,)):
    from tensorfold import cli
    from tensorfold.serve_options import companion_config

    args = cli.build_parser().parse_args(["serve", str(tmp_path), "--name", "main", "--tp", tp, *map(str, flags)])
    family = SimpleNamespace(package=SimpleNamespace(CUDA_COMPANIONS=companions), title="Some model")
    return companion_config(args, family)


def test_the_options_make_one_checked_configuration(tmp_path):
    embed, rank = checkpoint(tmp_path / "embedder", "embedding_gemma2"), checkpoint(tmp_path / "ranker", "qwen3")
    assert options(tmp_path) is None
    config = options(tmp_path, "--embedding-model", embed, "--rerank-model", rank, "--rerank-name", "r", "--companion-share", "0.4")
    assert (config.embedding_name, config.rerank_name, config.share, config.image_tokens) == ("embedder", "r", 0.4, 1120)
    small = options(tmp_path, "--embedding-model", embed, "--embedding-image-tokens", "70")
    assert (config.encoder_rows, small.encoder_rows) == (1120, 140)                 # a video frame takes 140 either way
    for flags, message in (((("--embedding-model", rank)), "needs a embedding_gemma2"), (("--rerank-model", embed), "needs a qwen3"),
                           (("--rerank-model", rank, "--rerank-name", "main"), "already the main model's"),
                           (("--rerank-model", rank, "--companion-share", "1"), "between 0 and 1")):
        with pytest.raises(ValueError, match=message):
            options(tmp_path, *flags)
    with pytest.raises(ValueError, match="not served beside Some model at --tp 1"):
        options(tmp_path, "--embedding-model", embed, tp="1")


def test_a_flag_without_a_directory_downloads_the_measured_model_once(tmp_path, monkeypatch):
    from tensorfold import hub
    from tensorfold.companions import MODELS

    asked = []

    def pull(repo, *, cache_dir=None, revision=None):
        asked.append((repo, revision))
        root = tmp_path / "cache" / revision
        for name in next(files for r, _, _, files in MODELS.values() if r == repo):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(json.dumps({"model_type": "embedding_gemma2" if "gemma" in repo else "qwen3"}))
        return root

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hub, "pull", pull)
    monkeypatch.setattr(hub, "cached", lambda repo, *, cache_dir=None, revision=None:
                        root if (root := tmp_path / "cache" / revision).is_dir() else None)
    for _ in range(2):                                                              # the second start finds the first one's files
        config = options(tmp_path, "--embedding-model", "--rerank-model")
        assert (config.embedding_name, config.rerank_name) == ("embeddinggemma-2", "qwen3-reranker-0.6b")
        assert config.embedding.name == MODELS["embedding"][1] and config.rerank.name == MODELS["rerank"][1]
    assert asked == [MODELS["embedding"][:2], MODELS["rerank"][:2]]
    (tmp_path / "cache" / MODELS["embedding"][1] / "processor_config.json").unlink()  # a download that was cut off is finished
    assert options(tmp_path, "--embedding-model", "--embedding-name", "mine").embedding_name == "mine" and len(asked) == 3

    monkeypatch.setattr(hub, "cached", lambda *_, **__: None)
    for failure in (FileNotFoundError("offline"), RuntimeError("No space left on device")):     # hf_xet raises the second
        def refuse(*_, failure=failure, **__):
            raise failure

        monkeypatch.setattr(hub, "pull", refuse)
        with pytest.raises(ValueError, match=f"--embedding-model names no directory.*HF_HUB_OFFLINE.*{failure}"):
            options(tmp_path, "--embedding-model")
    with pytest.raises(ValueError, match="not served beside Some model at --tp 1"):  # refused before anything is downloaded
        options(tmp_path, "--embedding-model", tp="1")
