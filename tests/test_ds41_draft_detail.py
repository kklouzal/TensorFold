"""The optional draft diagnostics (``draft_detail``): what they count, and that they change nothing."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tensorfold.cuda.sm70 import ds41_reject
from tensorfold.cuda.streams import Stream
from tensorfold.families.deepseek_v4.cuda import draft_detail
from tensorfold.families.deepseek_v4.cuda.draft_detail import DraftDetail, age_label
from tensorfold.families.deepseek_v4.cuda.dspark_graph import VerifyOutput
from tensorfold.families.deepseek_v4.cuda.engine import FixedDraftDecoder, _Vector

SAMPLED = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=0, min_p=0.0)


def test_age_labels_cover_every_age_once():
    labels = [age_label(a) for a in range(200)]
    assert labels[0] == "0" and labels[1] == labels[3] == "1-3" and labels[127] == "64-127"
    assert set(labels[128:]) == {"refilled"} and age_label(None) == "warm"
    assert [k for i, k in enumerate(labels) if i == 0 or labels[i - 1] != k] == [
        "0", "1-3", "4-7", "8-15", "16-31", "32-63", "64-127", "refilled"]


def test_only_a_restart_that_loses_rows_is_cold():
    s = Stream([1] * 300, 50)
    DraftDetail.admitted(s)
    DraftDetail.restarted(s, 300, 172)                    # a full window
    assert s.window_cold_from is None
    DraftDetail.restarted(s, 40, 0)                       # everything there is
    assert s.window_cold_from is None and s.draft_detail["cold_restarts"] == 0
    DraftDetail.restarted(s, 310, 310)
    assert s.window_cold_from == 310 and s.draft_detail["cold_restarts"] == 1


def test_counts_by_window_age_and_depth():
    d, s = DraftDetail(), Stream([1] * 300, 500, SAMPLED)
    d.admitted(s)
    d.collected(s, 2, 300, 3, 5, 2, False)                # two kept, the third judged and refused
    d.restarted(s, 310, 310)
    d.collected(s, 2, 310, 1, 4, 0, False)
    d.collected(s, 2, 320, 2, 5, 2, False)                # the reply ended at its second draft: no third judged
    d.collected(s, 1, 438, 10, 15, 9, False)              # copies past the block
    table = d.record()["by_window"]
    assert table["2"]["warm"] == {"rounds": 1, "tokens": 3, "drafts": 5, "judged": [1, 1, 1, 0, 0],
                                  "kept": [1, 1, 0, 0, 0], "copies_judged": 0, "copies_kept": 0}
    assert table["2"]["0"]["judged"] == [1, 0, 0, 0, 0] and table["2"]["0"]["kept"] == [0] * 5
    assert table["2"]["8-15"]["judged"] == table["2"]["8-15"]["kept"] == [1, 1, 0, 0, 0]
    assert table["1"]["refilled"]["copies_judged"] == 5 and table["1"]["refilled"]["copies_kept"] == 4
    assert {k: s.draft_detail[k] for k in ("drafted_rounds", "cold_rounds", "cold_restarts")} == {
        "drafted_rounds": 4, "cold_rounds": 2, "cold_restarts": 1}
    assert s.draft_detail["policy"] == "t1.0,p0.95,k0,m0.0"
    table["2"]["warm"]["kept"][0] = 99                    # a snapshot is its own copy
    assert d.record()["by_window"]["2"]["warm"]["kept"][0] == 1


def _collect(detail, draws=None):
    seen = []

    class Constraint:
        triggers, waits = (), False

        def window(self, tokens, parents):
            return SimpleNamespace(tokens=tokens, rows=())

        def advance(self, tokens):
            seen.append(list(tokens))

    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder.eos, decoder._broken, decoder.vector = (99,), None, None
    decoder.verify_rounds_by_active, decoder.accepted_by_active = [0] * 4, [[]] + [[0] * 4 for _ in range(3)]
    lanes = [Stream([1, 2], 20, out=[5]) for _ in range(3)]
    for slot, lane in enumerate(lanes):
        lane.slot = slot
    lanes[2].constraint = Constraint()
    if detail is not None:
        decoder.draft_detail = detail
        for lane in lanes:
            detail.admitted(lane)
    owner = SimpleNamespace(head=SimpleNamespace(note_rows=lambda *_: None), depth_for=lambda _n: 3, decided=None,
                            device_settled=None)
    owner.decide = lambda sequence, decisions: setattr(owner, "decided", decisions)
    decoder.e = SimpleNamespace(_draft_verify=owner, full_sampler=None, settle_draft=lambda: None)
    rows = torch.zeros(12, 3)
    rows[:, 0], rows[:, 1] = 1.0, torch.tensor([10., 11., 12., 12., 20., 20., 20., 20., 30., 31., 31., 31.])
    rows = rows[None].expand(8, -1, -1)      # a packet (``ds41_round.packet_words``): maxima, a clean status row, draws
    drawn = torch.zeros_like(rows)
    if draws is not None:                    # each output row's token, of equal scores on every rank
        drawn[:, :, 2] = torch.tensor(draws, dtype=torch.float32)
    compact = torch.cat((rows, torch.zeros(8, 1, 3), drawn), 1).flatten(1)
    drafts = torch.tensor([[10, 11, -1], [-1, -1, -1], [30, -1, -1]])
    vector = _Vector(tuple(lanes), ((0, 2, 5), (1, 2, 5), (2, 2, 5)), 0, 3, (draws is not None, False, False), 0, (False,) * 3,
                     VerifyOutput(compact, drafts, None, full_logits=None),
                     lambda *_: ((compact, drafts), None))
    vector.masked = 0b100                       # its rows were masked on the device (``_mask``)
    assert decoder._collect_vector(vector) == [lane for lane in lanes if lane.error is not None]
    return [lane.out for lane in lanes], owner.decided, decoder.accepted_by_active, seen, lanes


def test_choices_name_the_rule():
    d, s = DraftDetail(), Stream([1] * 300, 500, SAMPLED)
    d.admitted(s)
    for tested in (0, ds41_reject.TOKEN, ds41_reject.BLOCK):
        d.collected(s, 1, 300, 1, 5, 0, False, tested=tested)
    assert set(d.record()["by_choice"]["1"]) == {"sampled", "rejection", "block"} and s.draft_detail["rejection"] == 2


def test_a_collected_vector_is_the_same_with_and_without_it():
    detail = DraftDetail()
    off, on = _collect(None), _collect(detail)
    assert off[:4] == on[:4] and off[0] == [[5, 10, 11, 12], [5, 20], [5, 30, 31]]
    choices = detail.record()["by_choice"]["3"]
    assert choices["greedy"]["rounds"] == 2 and choices["grammar"]["rounds"] == 1
    assert choices["greedy"]["tokens"] == 4 and choices["grammar"]["kept"][0] == 1
    assert "draft_detail" not in off[4][0].stats() and on[4][2].stats()["draft_detail"]["grammar_rounds"] == 1


def test_a_block_verified_lane_takes_the_drafts_before_its_last_pick():
    b = ds41_reject.BLOCK_TOKEN
    # drafts 10, 11: the third row picked; the second did; none did (an error of the lane, never a token)
    for draws, out in (([b + 3, -1, b + 7, 7], [5, 10, 11, 7]), ([b + 3, b + 6, -1, -1], [5, 10, 6]), ([-1, -1, -1, -1], [5])):
        got = _collect(DraftDetail(), [*draws, *[0] * 8])
        assert got[0] == [out, [5, 20], [5, 30, 31]]
        assert (got[4][0].error is None) == (len(out) > 1)


def test_masks_mark_the_lanes_whose_rows_they_change():
    bits = np.full(1, -1, np.int32)
    lanes = [Stream([1, 2], 20, out=[5]) for _ in range(3)]
    for lane, rows in zip(lanes[1:], ((), (0,))):       # an idle grammar, then one that constrains its first row
        lane.constraint = SimpleNamespace(window=lambda tokens, _parents, rows=rows: SimpleNamespace(
            tokens=tokens, rows=rows, bits=[bits] * len(rows)))
    drafts = [[7, 8], [7, 8], [7, 8]]
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    decoder._record = lambda vector: vector
    decoder.e = SimpleNamespace(vocab=64, readback=None, announce=lambda *_a, **_k: None, _draft_verify=SimpleNamespace(
        pending=(0,), drafts=lambda _event: [list(row) for row in drafts]))
    vector = SimpleNamespace(live=lanes, width=3, full=0, sequence=0, event=None, kept={}, masked=0,
                             entries=[(slot, 2, 5) for slot in range(3)], land=lambda *_: None)
    decoder._mask(vector)
    assert vector.masked == 0b100 and vector.kept == {1: 3, 2: 3}


def test_it_is_off_unless_asked_for():
    assert FixedDraftDecoder.draft_detail is None and not draft_detail.ENABLED


def test_a_continuation_adds_its_counts():
    s = Stream([1] * 10, 20, out=[3])
    DraftDetail.admitted(s)
    s.draft_detail.update(drafted_rounds=4, cold_restarts=1)
    rest = s.continued()
    DraftDetail.admitted(rest)
    rest.draft_detail["drafted_rounds"] = 3
    got = rest.stats()["draft_detail"]
    assert got["drafted_rounds"] == 7 and got["cold_restarts"] == 1 and got["policy"] == "greedy"


def test_the_done_line_and_stats_carry_it(capsys):
    from tensorfold.cuda.server import print_done

    print_done("r", 5, 0, False, [1, 2], "stop", {"rounds": 2, "draft_detail": {"cold_rounds": 1, "policy": "greedy"}},
               SimpleNamespace(first=None, started=None))
    assert capsys.readouterr().out.rstrip().endswith("accepted=0/0 cold_rounds=1 policy=greedy")


@pytest.mark.parametrize(("thinking", "shown"), [(True, " tokens=3 reasoning=2 sha="), (False, " tokens=3 sha=")])
def test_the_done_line_tells_a_thinking_replys_reasoning_tokens(capsys, thinking, shown):
    from tensorfold.cuda.server import print_done

    print_done("r", 5, 0, thinking, [1, 2, 3], "stop", {}, SimpleNamespace(first=None, started=None), 2 if thinking else 0)
    assert shown in capsys.readouterr().out
