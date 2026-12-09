"""Gemma 4 SM70 Decoder: a prompt chunk runs in layer groups while streams decode (engine.Decoder._plan/_fill),
against a recording fake engine. No GPU."""

from tensorfold.cuda.streams import Stream
from tensorfold.families.gemma4.sm70 import engine as E
from tensorfold.families.gemma4.sm70.ops import OP_FORWARD, OP_LAYERS

L = 30


class FakeEngine:
    prompt_rows, layer_count, head = 1024, L, None

    def __init__(self):
        self.ops, self.layer_marks = [], None

    def free_device_bytes(self):
        return 1 << 30

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        self.ops.append((op, a, b, c, d))
        if op == OP_FORWARD:
            stop = d >> E.STOP_SHIFT
            return None if 0 < stop < L else "logits"
        if op == OP_LAYERS:
            return "logits" if a == L else None


def decoder(layer_ms, round_ms=20.0):
    """``layer_ms``: each layer's ms per row, as one 1,024-row chunk measured it."""
    d = object.__new__(E.Decoder)
    d.e, d.streams, d.filling, d.split, d.finishing, d.timing, d.timed = FakeEngine(), {}, [], None, None, None, []
    d.device_free_min = None
    d.layer_samples, d.round_ms, d.eos = [[[1024, ms * 1024]] for ms in layer_ms], round_ms, ()
    d.keep_before = lambda s, start: None
    return d


def request(n):
    s = Stream(list(range(n)), 4)
    s.pos, s.head, s.slot, s.keep_end, s.forced = 0, None, 3, False, None
    return s


def test_plan_without_decoding_streams_is_one_forward():
    d = decoder([0.01] * L)                          # 1,024 rows: 307 ms a chunk
    assert d._plan(1024) == [L]


def test_plan_groups_keep_each_group_under_the_gap_target():
    cost = [0.008] * L
    for i in (5, 11, 17, 23, 29):                    # full-attention layers cost more at long positions
        cost[i] = 0.03
    d = decoder(cost)
    d.GAP_MS = 175.0                                 # the group count below is this gap's
    d.streams = {0: object()}
    stops = d._plan(1024)
    assert stops[-1] == L and stops == sorted(set(stops))
    edges = [0] + stops
    groups = [sum(cost[a:b]) * 1024 for a, b in zip(edges, edges[1:])]
    assert len(groups) == 3 and max(groups) <= (d.GAP_MS - d.round_ms) * 1.25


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



class Event:
    def __init__(self, at):
        self.at = at

    def query(self):
        return True

    def elapsed_time(self, other):
        return other.at - self.at


def test_plan_cuts_a_chunk_by_the_cost_at_its_own_rows():
    """Short chunks' near-fixed cost (a layer streams its weights once a chunk) does not multiply into the next full
    chunk's groups: V100 TP8 order of magnitude, per layer 1.65 ms plus 0.0057 ms a row."""
    from types import SimpleNamespace

    from tensorfold.cuda.geometry import group_target, layer_groups

    def ms(rows):
        return 1.65 + 0.0057 * rows

    d = decoder([ms(1024) / 1024] * L)               # the startup sample: one 1,024-row chunk
    d.GAP_MS, d.streams = 160.0, {0: object()}
    full = d._plan(1024)
    assert len(full) == 2                            # 225 ms against a 140 ms target
    s = SimpleNamespace(prefill_chunk=lambda marks: None)
    for rows in (25, 121):                           # short chunks measured since
        d.timed.append((rows, [(0, [Event(ms(rows) * j) for j in range(L + 1)])], s))
    assert d._plan(1024) == full
    assert len(d._plan(121)) == 1                    # 70 ms: one forward
    # the cost per row of the latest chunk (the model before 2026-12-09) cut the full chunk five ways
    assert len(layer_groups([ms(121) / 121 * 1024] * L, group_target(d.GAP_MS, d.round_ms))) == 5
    d.layer_samples = [[[17, 1000.0]] for _ in range(L)]
    assert d._plan(16) == [L]                        # a tail takes the decode arithmetic, which never pauses
