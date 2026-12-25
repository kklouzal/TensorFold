"""Which streams' drafts are verified by rejection (``dspark_serving.rejects``), from the words every rank gets."""

from types import SimpleNamespace

import pytest

from tensorfold.cuda.device_sampling import lane_noise, policy_values, row_words, whole_row
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.deepseek_v4.cuda.dspark_serving import REJECTION_ENV, rejection_mode, rejects, verify_words



def stream(constraint=None, **policy):
    policy = {"seed": 7, "temperature": 1.0, "top_k": 0, "top_p": 1.0, **policy}
    return SimpleNamespace(sampling=Sampling(**policy), constraint=constraint)


def test_a_reply_with_a_grammar_keeps_the_keyed_rule_from_its_first_round():
    free, bound = verify_words(stream()), verify_words(stream(constraint=object()))
    assert rejects("all", free) and not rejects("all", bound)
    # nothing else that reads the words sees a difference
    assert free == row_words(stream().sampling)
    assert whole_row(free) and whole_row(bound) and lane_noise(free) == lane_noise(bound)
    value = lambda words: [v for i, v in enumerate(policy_values(words, 1)) if i != 3]     # 3: the unread denominator
    assert value(free) == value(bound)


def test_a_nucleus_keeps_its_denominator_under_a_grammar():
    assert verify_words(stream(constraint=object(), top_p=0.9)) == row_words(stream(top_p=0.9).sampling)


def test_cut_cold_and_even_seeded_streams():
    assert not rejects("all", verify_words(stream(top_p=0.9))) and not rejects("all", verify_words(stream(temperature=0.05)))
    assert not rejects("", verify_words(stream()))
    assert rejects("half", verify_words(stream(seed=7))) and not rejects("half", verify_words(stream(seed=8)))


def test_the_switch(monkeypatch):
    monkeypatch.delenv(REJECTION_ENV, raising=False)
    assert rejection_mode() == ""
    monkeypatch.setenv(REJECTION_ENV, "yes")
    with pytest.raises(ValueError, match="0, 1 or half"):
        rejection_mode()


@pytest.mark.parametrize("masks", [None, "masks"])
def test_a_grammar_beside_them_leaves_the_other_streams_their_rule(masks):
    """The packet that a grammar's masks rewrite has the tested draws of the frame's flagged lanes again."""
    import torch

    from tensorfold.families.deepseek_v4.cuda.dspark_graph import SpecShape

    calls = []
    step = SimpleNamespace(token_req=None, qsl=None, positions=None)
    shape = SimpleNamespace(engine=SimpleNamespace(rank=1), _staged=list(range(9)), packets=torch.empty(8, 4), rows=2, kept=None,
                            _status=None, rejection=True, _scores=lambda: "scores",
                            _finish=lambda *a, masks, **k: calls.append(("finish", masks)),
                            _reject=lambda *a, **k: calls.append(("reject", k["first_id"])))
    SpecShape._packet(shape, step, torch.empty(2, 3), masks)
    assert calls == [("finish", masks), ("reject", 3)]
