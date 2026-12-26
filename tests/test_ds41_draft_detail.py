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


def _collect(detail, draws=None, staged=None):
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
    vector.staged = staged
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


def test_a_collected_lane_is_counted_with_the_copy_its_frame_read(monkeypatch):
    seen = []
    monkeypatch.setattr(DraftDetail, "copied", lambda _self, s, *a, **k: seen.append((list(s.out), *a, k["tested"])))
    _collect(DraftDetail(), staged=("a", None, "c"))
    # behind the round's tokens: width, anchor, tokens, the verified drafts, how many were kept, depth, copy, grammar, rule
    assert seen == [([5, 10, 11, 12], 3, 2, 3, [10, 11], 2, 3, "a", False, 0), ([5, 20], 3, 2, 1, [], 0, 3, None, False, 0),
                    ([5, 30, 31], 3, 2, 2, [30], 1, 3, "c", True, 0)]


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


class _Text:
    """A stream whose reply is known beforehand, drafted round by round beside one staged copy."""

    def __init__(self, reply, staged, matched=16, base=11, detail=None):
        self.d, self.reply, self.staged = detail or DraftDetail(), reply, (base, staged, matched)
        self.s = Stream([1] * 10, len(reply), SAMPLED, out=[reply[0]])

    def round(self, drafts, staged=True):
        """One round of ``drafts``: it keeps those the reply has too, then takes the reply's next token."""
        s, out = self.s, len(self.s.out)
        kept = next((k for k, (a, b) in enumerate(zip(drafts, self.reply[out:])) if a != b), min(len(drafts), len(self.reply) - out))
        chosen = self.reply[out:out + kept + 1]
        s.take(chosen, ())
        self.d.copied(s, 1, 10 + out - 1, len(chosen), drafts, kept, 15, self.staged if staged else None, False, tested=1)

    def cell(self):
        return self.d.record()["copies"]["1"]["rejection"]

    def totals(self):
        cell = self.cell()
        return dict(zip(cell["group_fields"], np.sum(cell["groups"], 0).tolist(), strict=True))


def test_a_round_that_leaves_a_right_copy_is_told_from_one_that_leaves_a_wrong_one():
    text = list(range(100, 140))
    t = _Text([7, *text[:30], 9, 9, 9, 9, 9, 9], text)
    t.round([100, 101, 55, 103, 104])                       # left at the third draft, where the copy was right
    t.round(text[3:8])                                      # keeps all five
    steps = t.cell()["steps"]
    assert steps["long"] == {"steps": [2, 2, 2, 1, 1], "held": [2, 2, 1, 1, 1], "left": [0, 0, 1, 0, 0],
                             "left_right": [0, 0, 1, 0, 0]}
    assert not any(map(sum, steps["short"].values()))
    t = _Text([7, 100, 101, 60, 61, 62, 63, 64], text, matched=8)
    t.round([100, 101, 60, 61, 1])                          # the third draft leaves a copy that ends there
    assert t.cell()["steps"]["short"] == {"steps": [1, 1, 1, 0, 0], "held": [1, 1, 0, 0, 0], "left": [0, 0, 1, 0, 0],
                                          "left_right": [0] * 5}
    t = _Text([7, 100, 101, 60, 61, 62, 63, 64], text, matched=8)
    t.round(text[:5])                                       # the draft stays with the copy, which is wrong
    assert t.cell()["steps"]["short"]["steps"] == [1, 1, 1, 0, 0] and not any(t.cell()["steps"]["short"]["left"])
    assert t.totals()["trials"] == 0                        # behind 8 tokens the text is never drafted alone


def test_what_the_copied_text_would_have_given_waits_for_the_reply():
    text = list(range(100, 140))
    t = _Text([7, *text[:12], *range(9)], text)             # the reply repeats 12 of the copied tokens
    t.round([100, 101, 1, 1, 1])                            # 3 tokens
    assert t.cell()["head_by_text"] == [[0]] * 6 and t.totals()["trials"] == 0
    t.round(text[3:8])                                      # 6: all five kept
    t.round([1, 1, 1, 1, 1])                                # 1
    t.round([110, 111, 0, 1, 9])                            # 5, past the copy's end: a 0 stands in 112's place
    table = np.array(t.cell()["head_by_text"])
    assert {(int(a), int(b)): int(table[a, b]) for a, b in zip(*table.nonzero())} == {(2, 12): 1, (5, 9): 1, (0, 3): 1, (4, 2): 1}
    got = t.totals()
    assert (got["rounds"], got["tokens"], got["extended"], got["long"], got["long_five"]) == (4, 15, 0, 4, 1)
    # one frame of 13 tokens for three whole rounds (10 tokens) and 3 of the last one's 5
    assert got["trials"] == 1 and got["replaced"] == pytest.approx(3.6) and got["replaced_extended"] == 0


def test_a_full_copy_is_one_frame_for_one_and_the_next_token_belongs_to_it():
    text = list(range(100, 180))
    t = _Text([7, *text[:40]], text)
    t.round(text[:15])                                      # 16 tokens: what the text alone would have made
    t.round(text[16:21])                                    # 6, then 10
    t.round(text[22:31])
    got = t.totals()
    assert got["trials"] == 2 and got["replaced_extended"] == pytest.approx(2) and got["replaced"] == pytest.approx(1)
    assert got["extended"] == 2 and got["long_five"] == 3


def test_a_copy_the_reply_left_or_rounds_without_drafts_start_no_trial():
    text = list(range(100, 140))
    t = _Text([7, 8, 100, 101, 102, 103, 104, 105, 106], text)
    t.round([1, 1, 1, 1, 1])                                # leaves the copy at once
    t.round([100, 101, 102, 103, 104])                      # and is behind it from then on
    assert t.totals()["trials"] == 1 and sum(t.cell()["steps"]["long"]["steps"]) == 1
    t = _Text([7, *text[:30]], text)
    t.round([1, 1, 1, 1, 1])
    t.s.take(text[1:4], ())                                 # an ordinary round
    for _ in range(12):
        t.round([1, 1, 1, 1, 1])
    assert t.totals()["trials"] == 0
    t.round(text[16:21])                                    # the trial that began behind it ends
    assert t.totals()["trials"] == 1 and t.totals()["replaced"] == pytest.approx(12 + 4 / 6, abs=1e-3)
    t = _Text([7, *text[:30]], text)
    t.round(text[:5], staged=False)
    assert t.totals()["rounds"] == 1 and t.totals()["long"] == 0


def test_a_reply_that_ends_inside_the_copy_settles_it():
    text = list(range(100, 140))
    t = _Text([7, *text[:9]], text)
    t.round([1, 1, 1, 1, 1])
    t.round(text[1:15])
    assert t.s.done and t.totals()["trials"] == 1 and t.totals()["replaced"] == 1 and t.totals()["replaced_extended"] == 1


def test_each_reply_has_a_group():
    d = DraftDetail()
    for _ in range(draft_detail.GROUPS + 1):
        _Text([7, 1, 2, 3], [], detail=d).round([1])
    groups = d.record()["copies"]["1"]["rejection"]["groups"]
    assert [row[0] for row in groups] == [2] + [1] * (draft_detail.GROUPS - 1)


@pytest.mark.parametrize("on", [True, False])
def test_a_vector_remembers_the_copy_its_frame_reads(on):
    """The stream's next copy is staged before the vector is collected."""
    from tensorfold.cuda.copy_ahead import CopySource

    prompt = [*range(20, 50), 3, *range(28, 40)]            # its last 12 tokens stand further up, behind another one
    s = Stream(prompt, 200, SAMPLED, out=[40])
    s.slot, s.copied, s.copies = 4, None, CopySource(np.array(prompt, np.int32), 200, 8)
    s.copies.index()
    decoder = FixedDraftDecoder.__new__(FixedDraftDecoder)
    slots, sent = set(), []
    owner = SimpleNamespace(depth=15, readback=None)
    decoder.e = SimpleNamespace(_draft_verify=owner, announce=lambda op, slot, at, ids: (slots.add(slot), sent.append((at, ids))))
    decoder.copied_slots = slots
    if on:
        decoder.draft_detail = DraftDetail()
    decoder._stage_copies([s])
    vector = SimpleNamespace(live=(s,), event=None, staged=None)
    decoder._record(vector)
    assert sent[0][0] == len(prompt) + 1 and sent[0][1][:5] == [41, 42, 43, 44, 45]
    if not on:
        assert vector.staged is None and not hasattr(s, "copy_matched")
        return
    assert vector.staged == ((len(prompt) + 1, sent[0][1], 13),)
    s.copied, first = (99, [1]), vector.staged
    assert decoder._record(vector).staged is first          # masked again: the frame is the same


@pytest.mark.parametrize(("thinking", "shown"), [(True, " tokens=3 reasoning=2 sha="), (False, " tokens=3 sha=")])
def test_the_done_line_tells_a_thinking_replys_reasoning_tokens(capsys, thinking, shown):
    from tensorfold.cuda.server import print_done

    print_done("r", 5, 0, thinking, [1, 2, 3], "stop", {}, SimpleNamespace(first=None, started=None), 2 if thinking else 0)
    assert shown in capsys.readouterr().out
