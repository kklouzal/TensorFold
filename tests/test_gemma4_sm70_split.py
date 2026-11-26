"""Gemma 4 SM70 Decoder: a prompt chunk runs in layer groups while streams decode (engine.Decoder._plan/_fill),
against a recording fake engine. No GPU."""

from types import SimpleNamespace

from tensorfold.families.gemma4.sm70 import engine as E
from tensorfold.families.gemma4.sm70.ops import OP_FORWARD, OP_LAYERS

L = 30


class FakeEngine:
    prompt_rows, layer_count, head = 1024, L, None

    def __init__(self):
        self.ops, self.layer_marks = [], None

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        self.ops.append((op, a, b, c, d))
        if op == OP_FORWARD:
            stop = d >> E.STOP_SHIFT
            return None if 0 < stop < L else "logits"
        if op == OP_LAYERS:
            return "logits" if a == L else None


def decoder(layer_ms, round_ms=20.0):
    d = object.__new__(E.Decoder)
    d.e, d.streams, d.filling, d.split, d.measuring = FakeEngine(), {}, [], None, None
    d.layer_ms, d.round_ms, d.eos = layer_ms, round_ms, ()
    d.keep_before = lambda s, start: None
    return d


def request(n):
    return SimpleNamespace(prompt=list(range(n)), pos=0, head=None, background=False, probabilities=None,
                           slot=3, prefill_s=0.0, keep_end=False, on_fill=None, forced=None)


def test_plan_without_decoding_streams_is_one_forward():
    d = decoder([0.01] * L)                          # 1,024 rows: 307 ms a chunk
    assert d._plan(1024) == [L]


def test_plan_groups_keep_each_group_under_the_gap_target():
    cost = [0.008] * L
    for i in (5, 11, 17, 23, 29):                    # full-attention layers cost more at long positions
        cost[i] = 0.03
    d = decoder(cost)
    d.streams = {0: object()}
    stops = d._plan(1024)
    assert stops[-1] == L and stops == sorted(set(stops))
    edges = [0] + stops
    groups = [sum(cost[a:b]) * 1024 for a, b in zip(edges, edges[1:])]
    assert len(groups) == 3 and max(groups) <= (E.Decoder.GAP_MS - d.round_ms) * 1.25


def test_split_chunk_continues_before_any_other_prompt_and_ends_with_the_whole_chunk():
    d = decoder([0.01] * L)
    d.streams = {0: object()}
    a, b = request(2048), request(500)
    d.filling = [a, b]
    assert d._fill() == []                            # the first group of a's first chunk
    op, slot, start, rows, flags = d.e.ops[-1]
    assert (op, slot, start, rows) == (OP_FORWARD, 3, 0, 1024) and 0 < flags >> E.STOP_SHIFT < L
    while d.split is not None:
        d._fill()
        assert d.e.ops[-1][0] == OP_LAYERS
    assert d.e.ops[-1][1] == L and a.pos == 1024 and d.filling == [b, a]


def test_chunk_finishes_at_once_when_no_stream_decodes_any_more():
    d = decoder([0.01] * L)
    d.streams = {0: object()}
    s = request(2048)
    d.filling = [s]
    d._fill()
    d.streams = {}
    d._fill()
    assert d.e.ops[-1][:2] == (OP_LAYERS, L) and d.split is None and s.pos == 1024


def test_cancel_drops_the_paused_chunk_on_every_rank():
    d = decoder([0.01] * L)
    d.streams = {0: object()}
    s = request(2048)
    d.filling = [s]
    d._fill()
    assert d.cancel([s]) == [s]
    assert d.e.ops[-1][:2] == (OP_LAYERS, -1) and d.split is None and s.pos == 0


def test_plan_adds_groups_rather_than_overshoot_the_target():
    cost = [0.002] * L
    for i in (5, 11, 17, 23, 29):                    # long context: full-attention layers dominate
        cost[i] = 0.05
    d = decoder(cost)
    d.streams = {0: object()}
    stops = d._plan(1024)
    edges = [0] + stops
    groups = [sum(cost[a:b]) * 1024 for a, b in zip(edges, edges[1:])]
    target = E.Decoder.GAP_MS - d.round_ms
    assert stops[-1] == L and stops == sorted(set(stops))
    assert max(groups) <= target or len(groups) == L


def test_draft_packet_and_proposals_land_before_the_round_done_event(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND, Shape

    work = []
    packet = torch.zeros((8, 2, 3))
    packet[0] = torch.tensor([[2., 9., 0.], [3., 12., 0.]])
    packet[1, 0] = torch.tensor([2., 13., 0.])  # equal score chooses rank zero
    proposals = torch.tensor([9])
    words = torch.empty(2, dtype=torch.int32)

    def landing(source):
        data = torch.empty_like(source)

        def enqueue(value, *, non_blocking):
            assert non_blocking
            work.append(("copy", data, value))

        return SimpleNamespace(copy_=enqueue, tolist=data.tolist, view=data.view)

    shape = object.__new__(Shape)
    shape.gather_all = False
    shape.host_decisions, shape.host_proposals = landing(words), landing(proposals)
    shape.decisions = words

    def finish(source, target):
        assert source is packet and target is words
        work.append(("finish", target, torch.tensor([9, 12], dtype=torch.int32)))

    shape.finish = finish
    shape.stage = lambda *args: None
    shape.run = lambda: (packet, proposals)
    e = object.__new__(E.Gemma4SM70Engine)
    e.streams, e.block, e.pad = 1, 2, 1
    e.shapes = {(MODE_ROUND, 1): shape}
    e.announce = e._run

    def record():
        assert [name for name, _, _ in work] == ["finish", "copy", "copy"]
        assert work[1][2] is words and work[2][2] is proposals

    def synchronize():
        for _, target, source in work:
            target.copy_(source)

    s = SimpleNamespace(sid=0, slot=0, prompt=[3, 4], out=[6], count=8, done=False, full=False,
                        drafts=True, forced=None, probabilities=None, constraint=None, history=None,
                        stop_eos=False, counted=lambda n: None)
    d = object.__new__(E.Decoder)
    d.e, d.eos, d.streams = e, (), {s.sid: s}
    d.costs = dict.fromkeys(e.shapes, 1.0)
    d.round_ms = d.tokens_per_round = 1.0
    d.started = SimpleNamespace(record=lambda: None, elapsed_time=lambda event: 1.0)
    d.done = SimpleNamespace(record=record, synchronize=synchronize)
    monkeypatch.setattr(E, "TRACE", False)
    d._launch([s], {})
    assert d._collect() == [(s, [9, 12])]


def test_only_mixed_draft_batch_lands_the_greedy_packet(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    from tensorfold.cuda import sampling
    from tensorfold.families.gemma4.sm70.graphs import MODE_ROUND, Shape

    shape = Shape.__new__(Shape)
    shape.gather_all = False
    shape.n = 3
    shape.local = torch.arange(24).view(12, 2)
    compact = torch.full((8, 12, 3), 3.0)
    proposals = torch.arange(8)
    words = torch.arange(12, dtype=torch.int32)
    words[5] = -1                         # invalid final verify row would fail the compact request
    words[7] = -1                         # padding is never consumed by any request
    finished = []

    def finish(packet, decisions):
        assert packet is compact
        finished.append(packet)
        decisions.copy_(words)

    shape.finish = finish
    shape.decisions = torch.empty_like(words)
    shape.host_decisions = torch.full_like(words, -1024)
    shape.host_proposals = torch.empty_like(proposals)
    shape.stage = lambda *args: None
    shape.run = lambda: (compact, proposals)

    e = E.Gemma4SM70Engine.__new__(E.Gemma4SM70Engine)
    e.pad, e.block = 4, shape.n
    e.shapes = {(MODE_ROUND, 4): shape}
    e._gathered = lambda local: local.clone()
    entries = [(0, 19, 123), (1, 29, 456)]
    monkeypatch.setattr(E, "TRACE", False)

    result, landed, full_rows, aligned = e._batch(MODE_ROUND, 4, entries, [0, 1])
    assert result is None and not aligned
    assert not finished and (shape.host_decisions == -1024).all()
    assert torch.equal(landed, proposals)
    assert torch.equal(full_rows, shape.local[:6])

    callers = [
        SimpleNamespace(sid=g, out=[90], count=8, done=False, drafts=True, forced=None, sampling=object(),
                        probabilities=None, constraint=None, history=None, stop_eos=False, counted=lambda n: None)
        for g in range(2)
    ]
    choices = {callers[0].sampling: [0, 1, 30], callers[1].sampling: [2, 3, 31]}
    sampled = []

    def sample(logits, positions, policy):
        sampled.append((logits.tolist(), positions))
        return choices[policy]

    monkeypatch.setattr(sampling, "sample_rows", sample)
    d = E.Decoder.__new__(E.Decoder)
    d.e, d.eos, d.streams = e, (), {s.sid: s for s in callers}
    d.costs = dict.fromkeys(e.shapes, 1.0)
    d.round_ms = d.tokens_per_round = 1.0
    d.started = SimpleNamespace(elapsed_time=lambda event: 1.0)
    d.done = SimpleNamespace(synchronize=lambda: None)
    d.inflight = [(MODE_ROUND, 4, callers, entries, [0, 1], (result, landed, full_rows, aligned), 0.0)]
    assert d._collect() == [(s, choices[s.sampling]) for s in callers]
    assert sampled == [(shape.local[:3].tolist(), [20, 21, 22]), (shape.local[3:6].tolist(), [30, 31, 32])]

    result, landed, full_rows, aligned = e._batch(MODE_ROUND, 4, entries, [0])
    assert not aligned and len(finished) == 1 and torch.equal(result, words)
    assert torch.equal(landed, proposals)
    assert torch.equal(full_rows, shape.local[:3])
    d.inflight = [(MODE_ROUND, 4, callers, entries, [0], (result, landed, full_rows, aligned), 0.0)]
    assert d._collect() == [(callers[0], choices[callers[0].sampling]), (callers[1], None)]
    assert not callers[0].done and callers[1].done and isinstance(callers[1].error, ValueError)
    assert str(callers[1].error) == "sampling scores contain NaN or positive infinity, or no finite score"

    shape.host_decisions = shape.host_proposals = None    # followers issue the same full-row collectives
    for full in ([0, 1], [0]):
        result, landed, full_rows, aligned = e._batch(MODE_ROUND, 4, entries, full)
        assert result is None and landed is None and not aligned
        assert torch.equal(full_rows, shape.local[:len(full) * shape.n])
    assert len(finished) == 1


def test_device_greedy_packet_matches_rank_order_and_invalid_rows():
    import os

    import pytest

    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0)):
        pytest.skip("requires the Triton interpreter or an actual SM70 device")
    from tensorfold.cuda.sm70.greedy_finish import finish_tp8_packet

    device = "cpu" if interpret else "cuda"
    random = torch.Generator().manual_seed(3709)
    for rows in (1, 3, 8, 17, 48, 509):
        packet = torch.zeros((8, rows, 3), dtype=torch.float32)
        packet[:, :, 0] = torch.rand((8, rows), generator=random)
        packet[:, :, 1] = torch.arange(8)[:, None] * 32768 + torch.arange(rows)[None, :]
        packet[:, 0, 0] = float("-inf")
        packet[0, 0, 0], packet[7, 0, 0] = -0.0, 0.0
        if rows >= 3:
            packet[3, 1, 0] = float("nan")
            packet[6, 2, 0] = float("inf")
        if rows >= 8:
            packet[:, 3, 0] = float("-inf")
            packet[1, 4, 0] = -1.0
            packet[1, 4, 2] = 1.0              # error flag from a rank that loses the argmax
            packet[3, 5, 2] = 1.0              # flags need not accompany a nonfinite maximum
            packet[:, 6, 0] = float("-inf")
            packet[7, 6, 0] = -10.0             # only the last rank has a valid maximum

        original = packet.numpy()
        choice = original[:, :, 0].argmax(axis=0)
        best = original[choice, np.arange(rows)]
        expected = np.where(original[:, :, 2].any(axis=0) | ~np.isfinite(best[:, 0]), -1, best[:, 1]).astype(np.int32)
        source = packet.to(device)
        output = torch.full((rows + 2,), -2, dtype=torch.int32, device=device)
        if interpret:
            finish_tp8_packet(source, output[1:-1])
        else:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                finish_tp8_packet(source, output[1:-1])
            stream.synchronize()
        assert output.tolist() == [-2, *expected.tolist(), -2]
