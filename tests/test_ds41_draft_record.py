"""The passive record of tested drafts (``ds41_reject.Recorder``) without a GPU: that its sums estimate what another drafter's
law would keep, the reference that the kernel is tested against, and that it is off, and does nothing, unless asked for."""

import base64
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from ds41_record_reference import COPY_AT, COPY_SUMS, frame, kept_here, record, softmax, steered, told_tokens

torch = pytest.importorskip("torch")

from providerone.cuda.sm70 import ds41_reject
from providerone.families.deepseek_v4.cuda.dspark_serving import RECORD_ENV, REJECTION_ENV, record_every

VOCABULARY, DEPTH = 3, 3
COPY = (0, 1, 1)


def tree(seed):
    """p and q logits behind every sequence of up to DEPTH - 1 tokens."""
    rng = np.random.default_rng(seed)
    return {ids: (rng.normal(0, 1.2, VOCABULARY), rng.normal(0, 1.2, VOCABULARY))
            for n in range(DEPTH + 1) for ids in product(range(VOCABULARY), repeat=n)}


def law(laws, change, ids):
    kind, value = change
    q = laws[ids][1]
    if kind == "factor":
        return softmax(q * value)
    return steered(softmax(q), COPY[len(ids)] if ids == COPY[:len(ids)] else None, value)


def kept_by_the_rule(laws, change, block):
    """(expected kept drafts, chance that all drafts are the copy and kept) when the drafts are drawn from the changed law and
    the rule runs as ``draw_kernel`` states it: every sequence, every row's pick."""
    total = copied = 0.0
    for ids in product(range(VOCABULARY), repeat=DEPTH):
        ps = [softmax(laws[ids[:j]][0]) for j in range(DEPTH + 1)]
        rs = [law(laws, change, ids[:j]) for j in range(DEPTH)]
        chance = np.prod([r[d] for r, d in zip(rs, ids)])
        if block:
            w, here = 1.0, []
            for j in range(DEPTH):
                mass = np.maximum(w * ps[j] - rs[j], 0).sum()
                here.append(mass / (mass + 1 - w) if mass else 0.0)
                w = min(1.0, w * ps[j][ids[j]] / rs[j][ids[j]])
            here.append(w)
            ends = [here[j] * np.prod([1 - h for h in here[j + 1:]]) for j in range(DEPTH + 1)]
            assert sum(ends) == pytest.approx(1)
            total += chance * sum(j * e for j, e in enumerate(ends))
            copied += chance * ends[-1] * (ids == COPY)
        else:
            keep = np.cumprod([min(1.0, p[d] / r[d]) for p, r, d in zip(ps, rs, ids)])
            total += chance * keep.sum()
            copied += chance * keep[-1] * (ids == COPY)
    return total, copied


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("change", [("factor", 1.0), ("factor", 0.7), ("factor", 1.4), ("bonus", 1.0), ("bonus", 4.0)])
def test_drafts_of_todays_law_say_what_another_would_keep(change, block):
    for seed in range(3):
        laws, total, copied = tree(seed), 0.0, 0.0
        for ids in product(range(VOCABULARY), repeat=DEPTH):
            ps = [softmax(laws[ids[:j]][0]) for j in range(DEPTH)]
            qs = [softmax(laws[ids[:j]][1]) for j in range(DEPTH)]
            rows = kept_here(ps, qs, [law(laws, change, ids[:j]) for j in range(DEPTH)], ids, block)
            chance = np.prod([q[d] for q, d in zip(qs, ids)])
            total += chance * sum(weight * keep.sum() for weight, keep in rows)
            copied += chance * rows[-1][0] * rows[-1][1][COPY[-1]] * (ids[:-1] == COPY[:-1])
        want = kept_by_the_rule(laws, change, block)
        assert (total, copied) == pytest.approx(want, rel=1e-9)


def test_a_copy_is_followed_from_its_first_token_or_its_anchor():
    copies = [[50, 7, 8, 9, -1]]
    assert told_tokens(copies, 0, 49, 3, [7, 8, 1]) == [7, 8, 9]          # staged from the next token on: any anchor
    assert told_tokens(copies, 0, 50, 7, [8, 1, 9]) == [8, 9, None]
    assert told_tokens(copies, 0, 50, 6, [8]) is None and told_tokens(copies, 0, 48, 3, [7]) is None
    assert told_tokens(copies, 0, 52, 9, [1]) is None                     # nothing is told behind it


def test_the_reference_fills_every_part_of_the_record():
    total = sum(record(frame(seed, 1 + seed % 6, 40)) for seed in range(60)).sum(0)
    laws = total[:, :60].reshape(2, 2, 5, 6)
    assert (laws[..., 0] > 0).all() and (laws[..., 1:] > 0).all()
    copies = total[:, COPY_AT:].reshape(2, 5, COPY_SUMS)
    assert (copies[:, :, 0] >= copies[:, :, 5]).all() and (copies[:, 0, 0] == copies[:, 0, 5]).all() and (copies[1] > 0).all()
    assert total.shape == (2, 360)


def test_the_switch(monkeypatch):
    monkeypatch.delenv(RECORD_ENV, raising=False)
    monkeypatch.delenv(REJECTION_ENV, raising=False)
    assert record_every() == 0
    monkeypatch.setenv(RECORD_ENV, "8")
    assert record_every() == 8              # block verification is the default
    monkeypatch.setenv(REJECTION_ENV, "0")
    with pytest.raises(ValueError, match=REJECTION_ENV):
        record_every()
    monkeypatch.setenv(REJECTION_ENV, "block")
    monkeypatch.setenv(RECORD_ENV, "often")
    with pytest.raises(ValueError, match="number of frames"):
        record_every()


def recorder(monkeypatch, every, rank=0):
    """A recorder whose launches and gathers are only noted."""
    calls = []
    note = lambda name: lambda *a: calls.append(name)
    monkeypatch.setattr(ds41_reject, "extension", lambda: SimpleNamespace(
        PARTS=8, RECORD_SHAPE=ds41_reject.RECORD_SHAPE, tempered=note("tempered"), record=note("record")))
    comm = SimpleNamespace(world=2, all_gather=lambda own, every: calls.append(("gather", own.numel())))
    r = ds41_reject.Recorder(16, comm, rank, "cpu", every)
    reject = SimpleNamespace(found=None, arrived=torch.zeros(6), gathered=torch.zeros(2 * 6 * 4))
    return r, (lambda **k: r(reject, torch.zeros(6, 4), None, None, None, first_id=0, **k)), calls


def test_every_nth_frame_is_recorded_and_the_sums_are_gathered_now_and_then(monkeypatch):
    r, take, calls = recorder(monkeypatch, 3, rank=1)
    for _ in range(3 * r.PUBLISH):
        take()
    one = ["tempered", ("gather", 36), "record"]
    assert calls == one * r.PUBLISH + [("gather", np.prod(ds41_reject.RECORD_SHAPE))]
    take(warm=True)                                             # the launches once more, no frame of the count
    assert calls[-4:] == [*one, calls[-1]] and (r.seen, r.taken) == (3 * r.PUBLISH, r.PUBLISH)


def test_stats_take_the_newest_sums_that_have_landed(monkeypatch):
    r, _, _ = recorder(monkeypatch, 8)
    assert r.record() == {"every": 8, "frames": 0, "law": [1.0, 0.0]}
    landed = lambda on: SimpleNamespace(query=lambda: on)
    old, new = (torch.full(ds41_reject.RECORD_SHAPE, v, dtype=torch.float32) for v in (1.0, 2.0))
    r.published = (128, new, landed(False)), (64, old, landed(True))
    got = r.record()
    assert got["frames"] == 64 and got["factors"][0] == 1.0
    sums = np.frombuffer(base64.b64decode(got["sums"]), "<f4").reshape(got["shape"])
    assert sums.shape == ds41_reject.RECORD_SHAPE and (sums == 1).all()
    r.published = (128, new, landed(True)), (64, old, landed(True))
    assert r.record()["frames"] == 128
