from types import SimpleNamespace

import pytest

from tensorfold.families.gemma4.sm70.engine import Decoder, Gemma4SM70Engine
from tensorfold.families.gemma4.sm70.ops import OP_FORWARD, OP_PROMPT_PAIR
from tensorfold.families.gemma4.sm70.target import Layout, PROMPT_ROWS, Target


def _stream(slot, events):
    return SimpleNamespace(
        slot=slot, prompt=list(range(slot, slot + 3 * PROMPT_ROWS)), pos=PROMPT_ROWS,
        cached=0, head=None, vision=None, probabilities=None, background=False, prefill_s=0.0,
        on_fill=lambda pos: events.append(("publish", slot, pos)),
    )


def _decoder():
    events = []
    decoder = Decoder.__new__(Decoder)
    decoder.e = SimpleNamespace(
        paired_prompt=True, prompt_rows=PROMPT_ROWS, head=None, layer_count=30,
        announce=lambda *args: events.append(("frame", *args)),
    )
    decoder.split, decoder.streams, decoder.inflight = None, {}, []
    decoder.keep_before = lambda stream, start: events.append(("retain", stream.slot, start))
    decoder._plan = lambda _: [decoder.e.layer_count]
    return decoder, events


def test_paired_fill_snapshots_before_writing_and_publishes_in_order():
    decoder, events = _decoder()
    background, first, second, third = [_stream(slot, events) for slot in range(4)]
    background.background = True
    decoder.filling = [background, first, second, third]
    start, stop = PROMPT_ROWS, 2 * PROMPT_ROWS
    assert decoder._fill() == []
    assert events == [
        ("retain", first.slot, start), ("retain", second.slot, start),
        ("frame", OP_PROMPT_PAIR, first.slot, second.slot, start, PROMPT_ROWS,
         first.prompt[start:stop] + second.prompt[start:stop]),
        ("publish", first.slot, stop), ("publish", second.slot, stop),
    ]
    assert decoder.filling == [background, third, first, second]
    assert first.pos == second.pos == stop
    assert first.prefill_s == second.prefill_s > 0


@pytest.mark.parametrize("excluded", ["disabled", "decode", "pending", "position", "cached", "exact", "media",
                                      "score", "last", "background"])
def test_ineligible_pair_uses_the_single_stream_forward(excluded):
    decoder, events = _decoder()
    first, second = _stream(0, events), _stream(1, events)
    decoder.filling = [first, second]
    if excluded == "disabled":
        decoder.e.paired_prompt = False
    elif excluded == "decode":
        decoder.streams[0] = object()
    elif excluded == "pending":
        decoder.inflight.append(object())
    elif excluded == "position":
        second.pos = 0
    elif excluded == "cached":
        second.cached = PROMPT_ROWS
    elif excluded == "exact":
        second.head = object()
    elif excluded == "media":
        second.vision = object()
    elif excluded == "score":
        second.probabilities = SimpleNamespace(add_prompt=None)
    elif excluded == "last":
        second.prompt = second.prompt[:2 * PROMPT_ROWS]
    elif excluded == "background":
        second.background = True

    assert decoder._fill() == []
    frame, = [row for row in events if row[0] == "frame"]
    assert frame == ("frame", OP_FORWARD, first.slot, PROMPT_ROWS, PROMPT_ROWS, 0,
                     first.prompt[PROMPT_ROWS:2 * PROMPT_ROWS])
    assert decoder.filling == [second, first]


def test_pair_wire_keeps_independent_slots_and_full_draft_taps():
    rows = PROMPT_ROWS
    tokens = [3] * rows + [7] * rows
    start, count = 2 * rows, 2 * rows
    engine = Gemma4SM70Engine.__new__(Gemma4SM70Engine)
    engine.prompt_rows, engine.paired_prompt, engine.part, engine.layer_count = rows, True, None, 30
    seen = []
    taps, state = object(), object()

    def begin(ids, layout, **kwargs):
        assert kwargs == {"prompt": True, "logits": "none", "taps": True}
        assert (layout.n, layout.rows, layout.count) == (rows, count, 2)
        assert ids.tolist() == tokens
        assert layout.row_slot.tolist() == [1] * rows + [0] * rows
        assert layout.row_pos.tolist() == list(range(start, start + rows)) * 2
        for heads in (2, 4):
            table = layout.seg(heads)
            assert table[:4, :2].tolist() == [[1, 0], [start, start], [rows, rows], [0, rows]]
            assert table[4].tolist() == [0] * (rows * heads // 16) + [1] * (rows * heads // 16)
        seen.append(("begin", layout))
        return state

    engine.target = SimpleNamespace(
        device="cpu", pool=SimpleNamespace(slots=2, capacity=[3 * rows, 3 * rows]),
        begin=begin, layers=lambda *args: seen.append(("layers", *args)),
        end=lambda value: (seen.append(("end", value)), taps),
    )
    engine.head = SimpleNamespace(heads=4, append=lambda *args, **kw: seen.append(("draft", args, kw)))
    engine._run(OP_PROMPT_PAIR, 1, 0, start, rows, tokens)
    assert seen[1:] == [("layers", state, 30), ("end", state),
                        ("draft", (taps, seen[0][1]), {"prompt": True})]
    with pytest.raises(ValueError, match="paired prompt frame"):
        engine._run(OP_PROMPT_PAIR, 1, 1, start, rows, tokens)
    engine.target.pool.capacity[0] -= 1
    with pytest.raises(ValueError, match="paired prompt frame"):
        engine._run(OP_PROMPT_PAIR, 1, 0, start, rows, tokens)
    assert len(seen) == 4


@pytest.mark.parametrize("slots,positions,kwargs", [
    ([0, 0], [0, 0], {}),
    ([0, 1], [0, PROMPT_ROWS], {}),
    ([0, 1], [0, 0], {"logits": "last"}),
    ([0, 1], [0, 0], {"embeddings": object()}),
])
def test_target_rejects_out_of_scope_pair_before_tensor_operations(slots, positions, kwargs):
    target = Target.__new__(Target)
    target.prompt_rows = PROMPT_ROWS
    layout = Layout("cpu", PROMPT_ROWS, 2)
    layout.stage(slots, positions)
    options = {"logits": "none"} | kwargs
    with pytest.raises(ValueError, match="paired Gemma 4 prompts"):
        target.begin(None, layout, prompt=True, **options)
