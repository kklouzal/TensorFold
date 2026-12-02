"""A round asks for its copied continuation more than once; the stateful proposer advances once a round."""

from types import SimpleNamespace

from tensorfold.engine.lane_engine import SuffixLookupProposer
from tensorfold.engine.lane_family import FamilyRounds


def _rounds():
    rounds = object.__new__(FamilyRounds)
    rounds.max_copy, rounds.first_copy, rounds._alone = 15, 7, True
    rounds._copy_width, rounds._copied = {}, {}
    return rounds


def _stream(context):
    return SimpleNamespace(stream_id="s", proposer=SuffixLookupProposer(ngram=3, min_match=6), force=[],
                           draft_room=64, context=context)


def test_repeated_asks_in_one_round_count_one_proposal():
    rounds = _rounds()
    stream = _stream(list(range(30)) + list(range(12)))       # the tail repeats the first 12 tokens
    first = rounds._copy_proposal(stream)
    assert first == list(range(12, 19))
    for _ in range(3):                                       # depth planning and the window ask again
        assert rounds._copy_proposal(stream) == first
    assert stream.proposer.proposals == 1 and stream.proposer.proposed_tokens == 7


def test_a_silenced_proposer_spends_one_round_of_silence_a_round():
    rounds = _rounds()
    stream = _stream(list(range(30)) + list(range(12)))
    stream.proposer._silent_for = 3
    for _ in range(4):
        assert rounds._copy_proposal(stream) == []
    assert stream.proposer._silent_for == 2 and stream.proposer.silenced_rounds == 1
    stream.context = stream.context + [12]                   # the next round: one token committed
    assert rounds._copy_proposal(stream) == [] and stream.proposer._silent_for == 1
