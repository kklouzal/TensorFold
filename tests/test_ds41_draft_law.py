"""Drafts from another law than the drafter's (sharper, and leaning to the staged copy) leave the reply's law alone: every
outcome of a block of three drafts over a few tokens, enumerated in exact order for block verification.
The rule itself, written out here: no code of the engine runs. That ``ds41_draft_tokens.cu`` keeps the scores it drew from is
tested on a GPU (``tests/cuda/deepseek_v41/test_ds41_draft_tokens.py``)."""

import itertools

import pytest

np = pytest.importorskip("numpy")

TOKENS, DRAFTS = 3, 3


def reply_law(rng, sharpen, bonus, copy, honest=True):
    """The law of the first DRAFTS + 1 tokens: one round, then the target's own draws; and the target's law of them."""
    logits = lambda: {past: rng.normal(size=TOKENS) * 1.5 for n in range(DRAFTS + 1) for past in itertools.product(range(TOKENS), repeat=n)}
    softmax = lambda x: np.exp(x) / np.exp(x).sum()
    target, drafter = ({k: v for k, v in logits().items()} for _ in range(2))
    p = {k: softmax(v) for k, v in target.items()}

    def lean(past):
        scores = drafter[past] * sharpen
        if past == copy[:len(past)] and len(past) < len(copy):
            scores = scores + bonus * (np.arange(TOKENS) == copy[len(past)])
        return softmax(scores)

    q = {past: lean(past) for past in p if len(past) < DRAFTS}
    told = q if honest else {past: softmax(drafter[past]) for past in q}       # what the test believes the drafts came from
    out = dict.fromkeys(itertools.product(range(TOKENS), repeat=DRAFTS + 1), 0.0)

    def follow(past, chance):
        if len(past) == DRAFTS + 1:
            out[past] += chance
            return
        for token in range(TOKENS):
            follow((*past, token), chance * p[past][token])

    for drafts in itertools.product(range(TOKENS), repeat=DRAFTS):
        drawn, w = 1.0, [1.0]
        for j, d in enumerate(drafts):
            drawn *= q[drafts[:j]][d]
            w.append(min(1.0, w[j] * p[drafts[:j]][d] / told[drafts[:j]][d]))
        behind = 1.0                                # no later row picked a token
        for j in range(DRAFTS, -1, -1):
            past = drafts[:j]
            weight = w[j] * p[past] - (told[past] if j < DRAFTS else 0.0)
            pick = np.maximum(weight, 0.0)
            total = pick.sum() + 1.0 - w[j]
            for token in range(TOKENS):
                if pick[token] > 0:
                    follow((*past, token), drawn * behind * pick[token] / total)
            behind *= (1.0 - w[j]) / total if total > 0 else 1.0
    want = {t: np.prod([p[t[:i]][t[i]] for i in range(DRAFTS + 1)]) for t in out}
    return max(abs(out[t] - want[t]) for t in out), sum(out.values())


@pytest.mark.parametrize("sharpen, bonus", [(1.0, 0.0), (1.07, 0.0), (1.07, 4.0), (1.5, 16.0)])
def test_the_reply_follows_the_target_whatever_law_drew_the_drafts(sharpen, bonus):
    rng = np.random.default_rng(3)
    for _ in range(25):
        copy = tuple(rng.integers(0, TOKENS, size=rng.integers(1, DRAFTS + 1)).tolist())
        off, total = reply_law(rng, sharpen, bonus, copy)
        assert off < 1e-12 and abs(total - 1) < 1e-12


def test_scores_kept_without_the_bonus_would_be_noticed():
    assert reply_law(np.random.default_rng(3), 1.07, 4.0, (1, 1, 1), honest=False)[0] > 1e-2
