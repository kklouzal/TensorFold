"""Block verification of drafts (Sun and others, arXiv 2403.10444, Algorithm 2) as ``ds41_reject.cu`` runs it, on small tables.

A lane verifies gamma drafts jointly. w_0 = 1 and w_{j+1} = min(1, w_j * p(d_j) / q(d_j)). Row j < gamma offers the tokens with
weights max(w_j * p - q, 0), row gamma those of w_gamma * p, and each row also "not here" with weight 1 - w_j. The last row that
picks a token ends the block there, behind the drafts before it.

``law`` adds every path up: whatever p and q, and also where a draft decides whether the next one is verified, the reply must
follow p. The second test samples two rounds, because the picks' noise couples them: a row past the end has been read, so its
noise may not be read again."""

import itertools

import numpy as np
import pytest

V, N = 3, 4                 # tokens; the reply's first tokens that are compared


def tables(seed, sharp):
    """p and q after every history shorter than N: rows of a distribution."""
    rng = np.random.default_rng(seed)

    def row():
        x = np.exp(sharp * rng.normal(size=V))
        return x / x.sum()
    return tuple({h: row() for n in range(N) for h in itertools.product(range(V), repeat=n)} for _ in range(2))


def weights(p, q, history, drafts):
    """[(a row's token weights, its weight for "not here")] of a block after ``history``."""
    w, rows = 1.0, []
    for j in range(len(drafts) + 1):
        at = history + drafts[:j]
        rows.append((np.maximum(w * p[at] - q[at], 0) if j < len(drafts) else w * p[at], 1 - w))
        if j < len(drafts):
            w = min(1.0, w * p[at][drafts[j]] / q[at][drafts[j]])
    return rows


def law(p, q, goes_on):
    """Exact chance of every first N tokens: one block after an empty history, the rest drawn from p."""
    total = dict.fromkeys(itertools.product(range(V), repeat=N), 0.0)

    def emit(prefix, chance):
        for tail in itertools.product(range(V), repeat=N - len(prefix)):
            c, at = chance, prefix
            for t in tail:
                c, at = c * p[at][t], at + (t,)
            total[at] += c

    def grow(drafts, chance):
        if len(drafts) < N - 1 and goes_on(drafts):
            for t in range(V):
                grow(drafts + (t,), chance * q[drafts][t])
            return
        later = 1.0                                         # no later row picked a token
        for j, (own, none) in reversed(list(enumerate(weights(p, q, (), drafts)))):
            mass = own.sum() + none
            for t in range(V):
                emit(drafts[:j] + (t,), chance * later * own[t] / mass)
            later *= none / mass
        assert later < 1e-12                                # some row always picks a token
    grow((), 1.0)
    return total


def target(p):
    out = {}
    for h in itertools.product(range(V), repeat=N):
        out[h] = float(np.prod([p[h[:i]][h[i]] for i in range(N)]))
    return out


@pytest.mark.parametrize("sharp", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("goes_on", [lambda d: True, lambda d: len(d) < 2, lambda d: not d or d[-1] != 0,
                                     lambda d: not d or q_free_choice(d)], ids=["all", "two", "until-0", "mixed"])
def test_the_reply_follows_the_target_for_any_block_length_the_earlier_drafts_choose(goes_on, sharp):
    for seed in range(12):
        p, q = tables(seed, sharp)
        got, want = law(p, q, goes_on), target(p)
        assert abs(sum(got.values()) - 1) < 1e-9
        assert max(abs(got[h] - want[h]) for h in want) < 1e-9


def q_free_choice(drafts):
    return (sum(drafts) + len(drafts)) % 2 == 1


def test_a_length_that_reads_the_draft_it_leaves_out_is_not_allowed():
    """What the confidences and the menu's steady choice must avoid (``dspark_graph.SpecShape``): dropping a draft for what it
    is. The first draft is verified only if it is token 0."""
    p, q = tables(3, 1.0)
    total = np.zeros(V)
    for d in range(V):
        rows = weights(p, q, (), (d,) if d == 0 else ())
        first = rows[0][0] / (rows[0][0].sum() + rows[0][1])
        if d == 0:                                          # row 1 keeps the draft, else row 0's pick stands
            own, none = rows[1]
            kept = own.sum() / (own.sum() + none)
            first = kept * np.eye(V)[0] + (1 - kept) * first
        total += q[()][d] * first
    assert np.abs(total - p[()]).max() > 1e-2


def rounds(p, q, n, fresh, seed=0):
    """The first N tokens of ``n`` replies, two or more rounds of up to two drafts, every pick by Gumbel noise. ``fresh``: a
    round's noise is its own; else a row's noise belongs to its position, and the next round reads it again."""
    rng = np.random.default_rng(seed)
    counts = dict.fromkeys(itertools.product(range(V), repeat=N), 0)
    for _ in range(n):
        reply, noise = (), rng.gumbel(size=(N + 3, V + 1))
        while len(reply) < N:
            drafts = ()
            while len(drafts) < 2 and len(reply) + len(drafts) < N - 1:
                drafts += (int(rng.choice(V, p=q[reply + drafts])),)
            own = rng.gumbel(size=(len(drafts) + 1, V + 1)) if fresh else noise[len(reply):]
            for j, (mass, none) in reversed(list(enumerate(weights(p, q, reply, drafts)))):
                with np.errstate(divide="ignore"):
                    pick = int((np.log([*mass, none]) + own[j]).argmax())
                if pick < V:
                    reply += drafts[:j] + (pick,)
                    break
        counts[reply[:N]] += 1
    return counts


def chi_square(counts, want, n):
    return sum((counts[h] - n * want[h]) ** 2 / (n * want[h]) for h in want)


def test_noise_that_a_later_round_reads_again_biases_the_reply():
    p, q = tables(5, 1.0)
    want, n = target(p), 12_000
    small = min(want.values()) * n
    assert small > 1
    limit = 80 + 6 * (2 * 80) ** 0.5                        # 80 degrees of freedom, six deviations
    assert chi_square(rounds(p, q, n, fresh=True), want, n) < limit
    assert chi_square(rounds(p, q, n, fresh=False), want, n) > limit


def test_a_block_keeps_at_least_as_many_drafts_as_token_by_token_rejection():
    for seed in range(12):
        p, q = tables(seed, 1.0)
        block = tokens = 0.0
        for drafts in itertools.product(range(V), repeat=N - 1):
            chance = np.prod([q[drafts[:i]][drafts[i]] for i in range(N - 1)])
            alive = 1.0
            for i in range(N - 1):
                alive *= min(1.0, p[drafts[:i]][drafts[i]] / q[drafts[:i]][drafts[i]])
                tokens += chance * alive
            later = 1.0
            for j, (own, none) in reversed(list(enumerate(weights(p, q, (), drafts)))):
                pick = own.sum() / (own.sum() + none)
                block, later = block + chance * later * pick * j, later * (1 - pick)
        assert block >= tokens - 1e-12
