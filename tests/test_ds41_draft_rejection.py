"""Which streams' drafts are verified by rejection (``dspark_serving.rejects``), from the words every rank gets."""

from types import SimpleNamespace

import pytest

from providerone.cuda.sm70.ds41_reject import BLOCK, BLOCK_TOKEN, TOKEN, resolve_block
from providerone.cuda.device_sampling import lane_noise, policy_values, row_words, whole_row
from providerone.engine.exact_sampling import Sampling
from providerone.families.deepseek_v4.cuda.dspark_serving import (
    REJECTION_ENV, SHARPEN, SHARPEN_ENV, STEER, STEER_ENV, block_rejection, proposal_law, rejects, verify_words)


def stream(constraint=None, **policy):
    policy = {"seed": 7, "temperature": 1.0, "top_k": 0, "top_p": 1.0, **policy}
    return SimpleNamespace(sampling=Sampling(**policy), constraint=constraint)


def test_a_reply_with_a_grammar_keeps_the_keyed_rule_from_its_first_round():
    free, bound = verify_words(stream()), verify_words(stream(constraint=object()))
    assert rejects(free) and not rejects(bound)
    # nothing else that reads the words sees a difference
    assert free == row_words(stream().sampling)
    assert whole_row(free) and whole_row(bound) and lane_noise(free) == lane_noise(bound)
    value = lambda words: [v for i, v in enumerate(policy_values(words, 1)) if i != 3]     # 3: the unread denominator
    assert value(free) == value(bound)


def test_a_nucleus_keeps_its_denominator_under_a_grammar():
    assert verify_words(stream(constraint=object(), top_p=0.9)) == row_words(stream(top_p=0.9).sampling)


def test_the_rule_by_cut_and_temperature():
    assert not rejects(verify_words(stream(top_p=0.9))) and not rejects(verify_words(stream(min_p=0.1)))
    assert [rejects(verify_words(stream(temperature=t))) for t in (0.05, 0.1, 0.19, 0.2, 1.0)] == [0, TOKEN, TOKEN, BLOCK, BLOCK]


def test_the_switch(monkeypatch):
    monkeypatch.delenv(REJECTION_ENV, raising=False)
    assert block_rejection() is True
    monkeypatch.setenv(REJECTION_ENV, "block")
    assert block_rejection() is True
    monkeypatch.setenv(REJECTION_ENV, "0")
    assert block_rejection() is False
    monkeypatch.setenv(REJECTION_ENV, "1")
    with pytest.raises(ValueError, match="must be 0 or block"):
        block_rejection()


def test_the_drafters_law(monkeypatch):
    for name in (SHARPEN_ENV, STEER_ENV):
        monkeypatch.delenv(name, raising=False)
    assert proposal_law() == (SHARPEN, STEER)
    monkeypatch.setenv(SHARPEN_ENV, "1")
    monkeypatch.setenv(STEER_ENV, "0")
    assert proposal_law() == (1.0, 0.0)
    for name, wrong in ((SHARPEN_ENV, "0"), (SHARPEN_ENV, "nan"), (SHARPEN_ENV, "2"), (STEER_ENV, "-1"), (STEER_ENV, "inf"), (STEER_ENV, "")):
        with monkeypatch.context() as one:
            one.setenv(name, wrong)
            with pytest.raises(ValueError, match=name):
                proposal_law()


def frame(rejection, flagged, recorder=None):
    """A verify shape's frame without a GPU: what it launches, in order."""
    import torch

    from providerone.families.deepseek_v4.cuda.dspark_graph import SpecShape

    calls, logits = [], torch.empty(2, 3)
    step = SimpleNamespace(token_req=None, qsl=None, positions=None, ids=torch.empty(2))
    comm = SimpleNamespace(all_gather=lambda own, every: calls.append("gather"))
    shape = SimpleNamespace(engine=SimpleNamespace(rank=1, comm=comm), _staged=list(range(9)), packets=torch.empty(8, 4), rows=2,
                            kept=None, _status=None, rejection=rejection, flagged=flagged, recorder=recorder, copies=None, bucket=1, steps=(step,), posted=None, _own="own",
                            _scores=lambda: "scores", _graph_out=SimpleNamespace(local_logits=logits),
                            graph=SimpleNamespace(replay=lambda: calls.append("graph")),
                            _finish=lambda *a, masks, **k: calls.append("finish" if masks is None else "masked"),
                            _reject=lambda *a, **k: calls.append(("reject", k["first_id"])))
    shape._note = lambda *a: SpecShape._note(shape, *a)
    shape._packet = lambda *a: SpecShape._packet(shape, *a)
    shape._exchange = lambda *a: SpecShape._exchange(shape, *a)
    return SpecShape, shape, calls


@pytest.mark.parametrize("rejection,flagged,behind", [(False, False, []), (True, False, ["gather"]),
                                                      (True, True, [("reject", 3), "gather"])])
def test_only_a_frame_with_a_tested_lane_launches_the_tests(rejection, flagged, behind):
    kind, shape, calls = frame(rejection, flagged)
    kind.replay(shape)
    assert calls == ["graph", *behind]


@pytest.mark.parametrize("flagged", [False, True])
def test_a_recorder_reads_a_flagged_frame_once_behind_everything_a_reply_needs(flagged):
    reads = lambda reject, logits, *a, first_id, warm: calls.append(("record", first_id, warm))
    reads.confidence = [None]
    kind, shape, calls = frame(True, flagged, reads)
    kind.replay(shape)
    kind.mask(shape, shape._graph_out, "masks")         # the same rows again: not recorded twice
    tested = [("reject", 3)] if flagged else []
    assert calls == ["graph", *tested, "gather", *[("record", 3, False)] * flagged, "masked", *tested, "gather"]


@pytest.mark.parametrize("rejection,flagged,behind", [(False, False, ["gather"]), (True, False, ["gather"]),
                                                      (True, True, [("reject", 3), "gather"])])
def test_a_grammar_beside_them_leaves_the_other_streams_their_rule(rejection, flagged, behind):
    """The packet that a grammar's masks rewrite has the tested draws of the frame's flagged lanes again."""
    kind, shape, calls = frame(rejection, flagged)
    kind.mask(shape, shape._graph_out, "masks")
    assert calls == ["masked", *behind]


def staging(rejection=True, bucket=3):
    """A shape's host staging without a GPU: the real ``_stage`` on the rows a frame reads."""
    import numpy as np
    import torch

    from providerone.families.deepseek_v4.cuda.dspark_graph import REJECT_ROW, SpecShape

    rows = REJECT_ROW + 1 if rejection else REJECT_ROW
    pages = {slot: range(64) for slot in range(8)}
    shape = SimpleNamespace(
        engine=SimpleNamespace(geometry=SimpleNamespace(vocab=100), context=8192),
        target=SimpleNamespace(pool=SimpleNamespace(owned=pages)),
        spec=SimpleNamespace(max_rows=6), bucket=bucket, rows=6, scratch=8, index_context=8192, rejection=rejection, flagged=False,
        expert_sampled=False, _host=np.empty((rows, bucket), dtype=np.int64), _padding=np.zeros((rows, 1), dtype=np.int64),
        _staged=torch.full((rows, bucket), -7, dtype=torch.int64))
    shape.stage = lambda entries: SpecShape._stage(shape, entries, 0)
    return shape, REJECT_ROW


def entry(slot, reject=0, noise=(5, 6)):
    from providerone.families.deepseek_v4.cuda.dspark_graph import VerifyEntry

    return VerifyEntry(slot=slot, position=10, anchor=1, noise=noise, reject=reject)


def test_a_frame_is_flagged_exactly_when_a_staged_lane_is():
    shape, row = staging()
    for flags in ([0, 0], [0, 2], [1, 0, 0], [0], [2, 1], [0, 0, 0]):       # one after the other: no flag stays behind
        shape.stage([entry(slot, flag) for slot, flag in enumerate(flags)])
        assert shape._staged[row].tolist() == flags + [0] * (3 - len(flags))
        assert shape.flagged is any(flags)
    shape.stage([entry(0, 0, None), entry(1, 0, None)])                     # greedy lanes
    assert not shape.flagged and not shape._staged[row].any()


@pytest.mark.parametrize("before,after", [(True, False), (False, True)])
def test_a_run_ahead_frame_on_another_shape_takes_the_flag_with_the_staged_frame(before, after):
    from providerone.families.deepseek_v4.cuda.dspark_graph import FixedVerifyOwner, VerifyOutput

    (shape, row), (successor, _) = staging(), staging()
    shape.stage([entry(0, int(before)), entry(1)])
    successor.stage([entry(0, int(after)), entry(1)])                       # what it ran last
    seen = []

    def replay():
        seen.append((successor.flagged, bool(successor._staged[row].any())))
        return VerifyOutput(*[None] * len(VerifyOutput._fields))

    successor.replay = replay
    owner = SimpleNamespace(pending=(4, (0, 1)), decided=None, next_sequence=5, ahead_shape=lambda end: successor,
                            _accept=lambda *a: (shape, None), _take_expert_flag=lambda: 0, _landed=lambda: None)
    FixedVerifyOwner.verify_ahead(owner, 5, [], [], [], 100)
    assert seen == [(before, before)] and owner.pending_shape is successor


def test_the_tests_read_the_step_of_the_rows_the_frame_kept():
    """A menu keeps the logits of its largest row count, whatever its first step is."""
    import torch

    kind, shape, _ = frame(True, True)
    small, large = (SimpleNamespace(token_req=name, qsl=name, positions=name, ids=torch.empty(rows))
                    for name, rows in (("small", 2), ("large", 4)))
    shape.steps, read = (small, large), []
    shape._reject = lambda logits, scores, token_req, qsl, positions, *a, **k: read.append((token_req, qsl, positions))
    kind._exchange(shape, torch.empty(4, 3))
    assert read == [("large",) * 3]


def test_a_blocks_last_picked_token_ends_it_behind_the_drafts_before_it():
    b = BLOCK_TOKEN
    keyed = [4, 5, 6]
    assert resolve_block(keyed, [4, 9]) == (keyed, [False] * 3)
    assert resolve_block([b + 7, -1, -1], [4, 5]) == ([7, -1, -1], [False, True, True])
    assert resolve_block([-1, b, -1, 8], [4, 5, 6]) == ([4, 0, -1, 8], [False, False, True, False])
    assert resolve_block([b + 7, -1, b + 2, 8], [4, 5, 6]) == ([4, 5, 2, 8], [False] * 4)      # 8: a copied draft's row
    assert resolve_block([-1, -1, 8], [4, 5]) == ([-1, -1, 8], [True, True, False])           # no row picked: broken
