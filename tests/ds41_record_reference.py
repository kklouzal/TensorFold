"""What ``ds41_reject``'s passive record (``record_kernel``) adds for one frame, in plain FP64 numpy over whole vocabularies."""

from types import SimpleNamespace

import numpy as np

from providerone.cuda.sm70.ds41_reject import BINS, BLOCK, BONUSES, DRAFTS, FACTORS, RECORD_SHAPE

U64 = (1 << 64) - 1
BINS_AT = 2 * DRAFTS * (1 + len(FACTORS))
COPY_AT = BINS_AT + DRAFTS * BINS * 3
COPY_SUMS = 1 + 2 * (1 + len(BONUSES)) + 3


def softmax(x):
    x = np.exp(np.asarray(x, float) - np.max(x))
    return x / x.sum()


def group_of(seed: int) -> int:
    x = seed & U64
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & U64
    x = (x ^ x >> 27) * 0x94D049BB133111EB & U64
    return (x ^ x >> 31) % RECORD_SHAPE[0]


def kept_here(ps, qs, rs, drafts, block):
    """By row j: (how often r in place of q draws the drafts before it, with the chance that they are kept; the chance that the
    rule keeps the row's own draft x and it is x, as a vector over x). ``ps``, ``qs``, ``rs``: each row's laws."""
    out, weight, w = [], 1.0, 1.0
    for p, q, r, d in zip(ps, qs, rs, drafts):
        out.append((weight, np.minimum(w * p, r)))
        if block:
            weight, w = weight * r[d] / q[d], min(1.0, w * p[d] / r[d])
        else:
            weight *= min(p[d], r[d]) / q[d]
    return out


def steered(q, token, bonus):
    """q with ``bonus`` on the score of ``token`` (None: none)."""
    r = q.copy()
    if token is not None:
        r[token] *= np.exp(bonus)
    return r / r.sum()


def told_tokens(copies, slot, position, anchor, drafts):
    """The staged copy's token at every row of ``drafts`` (None from where they left it), or None for a lane that follows none."""
    base, line = int(copies[slot][0]), [int(t) for t in copies[slot][1:]]
    known = position + 1 - base
    if known < 0 or known >= len(line) or line[known] < 0 or known and line[known - 1] != anchor:
        return None
    out, on = [], True
    for j, d in enumerate(drafts):
        token = line[known + j] if on and known + j < len(line) and line[known + j] >= 0 else None
        out.append(token)
        on = token is not None and token == d
    return out


def record(f) -> np.ndarray:
    """``f``: p [rows, vocabulary] and q [lanes * DRAFTS, vocabulary] logits, inverse, flags, seeds, anchors, slots,
    confidence [lanes, DRAFTS], copies [slots, ...] or None by lane; first, positions by row; drafts [lanes, block - 1]."""
    sums = np.zeros(RECORD_SHAPE)
    lanes = len(f.first) - 1
    for i in range(lanes):
        n = f.first[i + 1] - f.first[i] - 1
        drafts = [int(d) for d in f.drafts[i][:min(n, DRAFTS)]]
        if not f.flags[i] or not drafts:
            continue
        block = f.flags[i] == BLOCK
        own = sums[group_of(int(f.seeds[i])), int(lanes > 1)]
        ps = [softmax(f.p[f.first[i] + j].astype(float) * f.inverse[i]) for j in range(len(drafts))]
        scores = [f.q[i * DRAFTS + j].astype(float) for j in range(len(drafts))]
        qs = [softmax(s) for s in scores]
        plain = kept_here(ps, qs, qs, drafts, block)
        for k, factor in enumerate(FACTORS):
            for j, (weight, keep) in enumerate(kept_here(ps, qs, [softmax(s * factor) for s in scores], drafts, block)):
                at = (block * DRAFTS + j) * (1 + len(FACTORS))
                own[at] += k == 0
                own[at + 1 + k] += weight * keep.sum()
        for j, (weight, keep) in enumerate(kept_here(ps, qs, qs, drafts, False)):
            logit = float(f.confidence[i][j])
            at = BINS_AT + (j * BINS + min(BINS - 1, max(0, int(np.floor(2 * logit + 6))))) * 3
            own[at:at + 3] += weight, weight / (1 + np.exp(-logit)), weight * keep.sum()
        told = None if f.copies is None else told_tokens(f.copies, f.slots[i], int(f.positions[f.first[i]]), f.anchors[i], drafts)
        if told is None:
            continue
        for b, bonus in enumerate((None, *BONUSES)):
            rows = plain if bonus is None else kept_here(ps, qs, [steered(q, t, bonus) for q, t in zip(qs, told)], drafts, block)
            for j, (weight, keep) in enumerate(rows):
                at = COPY_AT + j * COPY_SUMS
                own[at] += b == 0
                own[at + 1 + b] += weight * keep.sum()
                if (token := told[j]) is not None:
                    steps = at + 2 + len(BONUSES)
                    if b == 0:
                        own[steps:steps + 3] += 1, ps[j][token], qs[j][token]
                    own[steps + 3 + b] += weight * keep[token]
    return sums


def frame(seed: int, lanes: int, vocabulary: int, block: int = 16, whole: bool = False):
    """A random frame: lanes of every rule, with and without a copy that their drafts follow for a while."""
    rng = np.random.default_rng(seed)
    drafted = [DRAFTS if whole else int(rng.integers(0, 8)) for _ in range(lanes)]
    first = np.r_[0, np.cumsum([n + 1 for n in drafted])].astype(int)
    rows = int(first[-1])
    f = SimpleNamespace(
        first=first, rows=rows, lanes=lanes, block=block, vocabulary=vocabulary, inverse=rng.choice([1.0, 1 / 0.6, 0.5], lanes),
        p=rng.normal(0, 2.0, (rows, vocabulary)).astype(np.float32), q=np.zeros((lanes * DRAFTS, vocabulary), np.float32),
        flags=np.array([1, 2, 1, 2, 0])[(np.arange(lanes) + seed) % 5], seeds=rng.integers(-(1 << 62), 1 << 62, lanes),
        anchors=rng.integers(0, vocabulary, lanes), slots=rng.permutation(lanes + 1)[:lanes],
        confidence=rng.normal(1, 3, (lanes, DRAFTS)).astype(np.float32), drafts=np.full((lanes, block - 1), -1),
        copies=np.full((lanes + 1, 41), -1), positions=np.zeros(rows, int), token_req=np.repeat(np.arange(lanes), np.diff(first)))
    for i, n in enumerate(drafted):
        at = int(rng.integers(30, 1000))
        f.positions[first[i]:first[i + 1]] = at + np.arange(n + 1)
        line, back = rng.integers(0, vocabulary, 40), int(rng.integers(0, 12))       # staged ``back`` tokens ago
        for j in range(n):
            if j < DRAFTS:
                f.q[i * DRAFTS + j] = f.p[first[i] + j] * f.inverse[i] + rng.normal(0, 1.0, vocabulary)
            f.drafts[i, j] = (line[back + j] if rng.random() < 0.7 else
                              rng.choice(vocabulary, p=softmax(f.q[i * DRAFTS + min(j, DRAFTS - 1)])))
        if back and rng.random() < 0.8:
            line[back - 1] = f.anchors[i]
        if rng.random() < 0.8:
            f.copies[f.slots[i]] = [at + 1 - back, *line]
    return f
