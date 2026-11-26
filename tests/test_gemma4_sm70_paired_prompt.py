from types import SimpleNamespace

import pytest
import torch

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
    start = 2 * rows
    engine = Gemma4SM70Engine.__new__(Gemma4SM70Engine)
    engine.prompt_rows, engine.paired_prompt, engine.part, engine.layer_count = rows, True, None, 30
    seen = []

    def begin(first, second, *, taps):
        assert taps
        for layout, slot, token in ((first, 1, 3), (second, 0, 7)):
            assert (layout.n, layout.rows, layout.count) == (rows, rows, 1)
            assert layout.ids32.tolist() == [token] * rows
            assert layout.row_slot.tolist() == [slot] * rows
            assert layout.row_pos.tolist() == list(range(start, start + rows))
            for heads in (2, 4):
                table = layout.seg(heads)
                assert table[:4, 0].tolist() == [slot, start, rows, 0]
                assert table[4].tolist() == [0] * (rows * heads // 16)
        states = ({"lay": first, "taps": object()}, {"lay": second, "taps": object()})
        seen.append(("begin", states))
        return states

    engine.target = SimpleNamespace(
        device="cpu", pool=SimpleNamespace(slots=2, capacity=[3 * rows, 3 * rows]),
        begin_pair=begin, layers_pair=lambda states: seen.append(("layers", states)),
        end=lambda state: (seen.append(("end", state)), state["taps"]),
    )
    engine.head = SimpleNamespace(heads=4, append=lambda *args, **kw: seen.append(("draft", args, kw)))
    engine._run(OP_PROMPT_PAIR, 1, 0, start, rows, tokens)
    _, states = seen[0]
    first, second = states
    assert seen[1:] == [
        ("layers", states), ("end", first), ("draft", (first["taps"], first["lay"]), {"prompt": True}),
        ("end", second), ("draft", (second["taps"], second["lay"]), {"prompt": True}),
    ]
    with pytest.raises(ValueError, match="paired prompt frame"):
        engine._run(OP_PROMPT_PAIR, 1, 1, start, rows, tokens)
    engine.target.pool.capacity[0] -= 1
    with pytest.raises(ValueError, match="paired prompt frame"):
        engine._run(OP_PROMPT_PAIR, 1, 0, start, rows, tokens)
    assert len(seen) == 6


@pytest.mark.parametrize("slot,position,rows", [(0, 0, PROMPT_ROWS), (1, PROMPT_ROWS, PROMPT_ROWS), (1, 0, 256)])
def test_target_rejects_out_of_scope_pair_before_tensor_operations(slot, position, rows):
    target = Target.__new__(Target)
    target.prompt_rows = PROMPT_ROWS
    first, second = Layout("cpu", PROMPT_ROWS, 1), Layout("cpu", rows, 1)
    first.stage([0], [0])
    second.stage([slot], [position])
    with pytest.raises(ValueError, match="paired Gemma 4 prompts"):
        target.begin_pair(first, second, taps=False)


def test_prompt_layers_refuse_a_combined_layout():
    target = Target.__new__(Target)
    rows = PROMPT_ROWS
    state = {"lay": Layout("cpu", rows, 2), "rows": 2 * rows, "prompt": True, "xdt": torch.float16, "next": 0}
    with pytest.raises(ValueError, match="require one segment"):
        target.layers(state, 1)


@torch.inference_mode()
def test_pair_owns_disjoint_state_and_reuses_native_weights_per_layer():
    rows, hidden = PROMPT_ROWS, 16
    target = Target.__new__(Target)
    target.prompt_rows, target.device, target._scratch, target.frozen = rows, "cpu", {}, False
    target.c, target.tap_layers, target.embed_scale = SimpleNamespace(hidden=hidden, eps=1e-5, experts=16, top_k=4), (0,), 1.0
    layers = [SimpleNamespace(index=i, norms={"input": object()}) for i in range(2)]
    target.w = SimpleNamespace(layers=layers, embed=object())
    observed = []

    def embed(ids, count, _table, width, _scale, out):
        assert (count, width, out.shape) == (rows, hidden, (rows, hidden))
        out.copy_(ids[:, None].expand(-1, width))
        observed.append(("embed", ids[0].item()))

    def rms(h, count, _w, width, _eps, _mul, x):
        assert (count, width, h.shape, x.shape) == (2 * rows, hidden, (2 * rows, hidden), (2 * rows, hidden))
        x.copy_(h)
        observed.append(("rms", count))

    target.ext = SimpleNamespace(embed=embed, rms=rms)
    first, second = Layout("cpu", rows, 1), Layout("cpu", rows, 1)
    for lay, slot, token in ((first, 0, 3), (second, 1, 7)):
        lay.stage([slot], [rows], [token] * rows)
        lay.upload()
    states = target.begin_pair(first, second, taps=True)
    assert observed == [("embed", 3), ("embed", 7), ("rms", 2 * rows)]
    for key in ("h", "x", "taps"):
        a, b = (state[key] for state in states)
        assert a.is_contiguous() and b.is_contiguous()
        assert a.data_ptr() + a.numel() * a.element_size() == b.data_ptr()
    for name in ("h", "x"):
        assert [state[name][0, 0].item() for state in states] == [3, 7]
    markers = []
    gu, dn = object(), object()

    def prelude(state, i, layer, scratch, expert_in, local, weights, dense_out):
        slot = state["lay"].slots[0]
        assert i == layer.index == state["next"]
        value = 10 * i + slot + 1
        assert dense_out.data_ptr() == (scratch[0][:, 0] if slot == 0 else scratch[2]).data_ptr()
        expert_in.fill_(value)
        local.fill_(slot)
        weights.fill_(value)
        dense_out.fill_(value)
        markers.append(("prelude", i, slot))

    def gate(layer):
        markers.append(("gu", layer.index))
        return gu

    def activate(layer, expert_in, local, bank_rows, bank):
        assert bank_rows == rows and bank is gu
        slot = local[0, 0].item()
        value = 10 * layer.index + slot + 1
        assert torch.all(expert_in == value)
        markers.append(("activate", layer.index, slot))
        return slot, value

    def expand_down(layer):
        markers.append(("dn", layer.index))
        return dn

    def down(layer, prepared, local, weights, output, bank):
        slot, value = prepared
        assert bank is dn and torch.all(local == slot) and torch.all(weights == value)
        assert output.shape == (rows, hidden) and output.stride() == (2 * hidden, 1)
        output.fill_(-value)
        markers.append(("down", layer.index, slot))

    def finish(state, i, layer, red):
        slot = state["lay"].slots[0]
        value = 10 * i + slot + 1
        assert i == layer.index == state["next"]
        assert red.is_contiguous() and torch.all(red[:, 0] == value) and torch.all(red[:, 1] == -value)
        markers.append(("finish", i, slot))
        red.fill_(-100)   # model in-place collective overwrite, including the dense column

    target._layer_prelude, target._layer_finish = prelude, finish
    target._expert_prompt_gu, target._expert_prompt_up = gate, activate
    target._expert_prompt_dn, target._expert_prompt_down = expand_down, down
    target.layers_pair(states)
    assert [state["next"] for state in states] == [2, 2]
    for i in range(2):
        assert markers[i * 10:(i + 1) * 10] == [
            ("prelude", i, 0), ("prelude", i, 1), ("gu", i), ("activate", i, 0), ("activate", i, 1),
            ("dn", i), ("down", i, 0), ("finish", i, 0), ("down", i, 1), ("finish", i, 1),
        ]
