"""Production crash (ow-ai-01, 2026-12-13 06:34:59 UTC, image e649695a + hold1): ``DeepSeek-V4.1 SM70 cohort failed:
RuntimeError: a slot's history changed within one admission generation: its host rows are stale; retiring every
rank``, raised by ``HostTier._base`` from ``keep_end -> prefixes.remember -> _spill -> spill``.

Two requests finished in the same decode round. ``Decoder.retain_finished`` (e649695a; fee961ee fixed it upstream)
kept the first reply end with both slots out of ``streams``, so its snapshot room evicted the second stream's
not-yet-retired slot: its chain was spilled and dropped, the slot released and put on the free list. The second reply
end was then kept on that released slot. The next cold request took the slot from the free list and wrote its own
prompt there while the old reply end stayed kept on it; the kept-point cap spilled one of the new prompt's points (the
slot's host-row stamp now names the new history), then the old reply end, whose tokens disagree with the stamp: the
check failed closed for the whole cohort. Spilled first (no stamp yet), the old reply end would have been stored over
the new prompt's rows, and served from host RAM later.

Upstream main fixed the cause (fee961ee: the streams being retained count as busy). Beside it, a released slot keeps
no point (``PrefixOwner._snapshot``), and the host tier fails closed per slot instead of per cohort: a spill whose
points disagree with its slot's host-row stamp is dropped and counted (``stale_spills``), and the slot spills nothing
more until its next admission."""

from types import SimpleNamespace

import pytest

from tests.test_deepseek_v41_prefix import A, T, U, _Head, _msg

torch = pytest.importorskip("torch")


def _owner(monkeypatch):
    from tensorfold.families.gemma4.sm70 import prefix_host
    from tests.test_deepseek_v41_prefix import _host_owner
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)   # the ranks' copies
    o = _host_owner()
    o._broken = None
    o.keep = 64
    return o


def _fill(o, s, last=None):
    """``Decoder``: admission, the prompt's chunks (``keep_before``) and its exact end (``keep_end``); ``last`` runs
    just before the exact end is kept."""
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end
    o.place(s, o._cap(len(s.prompt) + s.count), True)
    o.filling.append(s)
    start = s.pos
    while start < len(s.prompt):
        o.keep_before(s, start)
        start = chunk_end(s.bounds, start, len(s.prompt))
    if last is not None:
        last()
    o.keep_end(s, _Head())
    o.filling.remove(s)


def _retain_finished_e649695a(o, done):
    """``Decoder.retain_finished`` as e649695a ships it: no ``retaining`` while the round's reply ends are kept."""
    for s in done:
        if getattr(s, "st", None) is not None:
            o.keep_reply(s)
            o.retire_slot(s)
        o.prefix_index.release(s.prompt)


def _cap(o, n):
    def bind():
        o.keep = n
    return bind


def _production_sequence(o, retain_finished):
    """Two streams finish in one round with the pool full; a cold prompt then lands on a free slot and its exact end
    meets the kept-point cap (production: 16 lanes' points). Returns the two finished streams (``slot_index``: the
    slot each was served on) and the cold request (``s.st`` still set)."""
    streams = []
    for seed in (1, 2):
        prompt = [seed] + _msg(seed, 300) + [U] + _msg(seed + 10, 100) + [A, T]
        s = SimpleNamespace(prompt=list(prompt), count=64, draft=True, sid=seed)
        _fill(o, s)
        s.slot_index = s.slot
        s.out, s.error = _msg(seed + 20, 30), None
        s.fed = len(prompt) + len(s.out) - 1
        o.streams[s.sid] = s
        streams.append(s)
    o.e.budget = o.held                                  # the pool is full: a reply end's snapshot needs room
    for s in streams:                                    # ``Decoder.finish``: out of the rounds, slots still held
        o.streams.pop(s.sid)
        s.slot = None
    retain_finished(o, streams)
    # A new conversation, cold: a message point at 601 splits it; its exact end meets the cap, which spills that
    # split (a mid-chain point: worth least) before anything else on its slot.
    s3 = SimpleNamespace(prompt=[7] + _msg(7, 600) + [U] + _msg(17, 100) + [A, T], count=64, draft=True, sid=3)
    _fill(o, s3, last=_cap(o, 1))
    return streams, s3


def _true_to_slots(o, histories):
    """Every kept point's ids are its slot's history and its slot holds pages; no kept point sits on a free slot;
    every host entry's points prefix its longest (one history per entry)."""
    assert not any(k[1] is st for k in o.kept for st in o.free)
    for ids, st, _snap, _tail in o.kept:
        assert st.capacity and list(ids) == histories[st.index][:len(ids)], (st.index, len(ids))
    for entry in o.host_tier.entries:
        top = max((p[0] for p in entry["points"]), key=len)
        assert all(top[:len(p[0])] == p[0] for p in entry["points"])


def test_streams_finishing_together_with_a_host_tier_keep_every_point_on_its_own_history(monkeypatch):
    """The production sequence through ``Decoder.retain_finished``: the cold prompt's exact end meets the cap without
    a stale spill and the cohort keeps serving (e649695a: the production RuntimeError)."""
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder
    o = _owner(monkeypatch)
    streams, s3 = _production_sequence(o, Decoder.retain_finished)
    assert not o.retaining
    assert o.host_tier.counters.get("stale_spills", 0) == 0
    histories = {s.slot_index: s.prompt + s.out for s in streams}
    histories[s3.slot] = s3.prompt
    _true_to_slots(o, histories)


def test_a_reply_end_is_never_kept_on_a_released_slot(monkeypatch):
    """e649695a's ``retain_finished`` (the cause): the first reply end's room releases and frees the second
    stream's slot. Its reply end is not kept there (a released slot keeps no point), so the cold prompt that takes
    the slot next writes under no stale point: nothing to spill wrongly, nothing stale (upstream main before this
    change: the production RuntimeError)."""
    o = _owner(monkeypatch)
    streams, s3 = _production_sequence(o, _retain_finished_e649695a)
    assert s3.slot == streams[1].slot_index              # the released slot served the cold prompt
    assert o.host_tier.counters.get("stale_spills", 0) == 0
    histories = {s.slot_index: s.prompt + s.out for s in streams}
    histories[s3.slot] = s3.prompt
    _true_to_slots(o, histories)
    stale = streams[1].prompt + streams[1].out[:-1]      # the second reply end
    assert not any(list(k[0]) == stale for k in o.kept)


def test_a_spill_disagreeing_with_its_slots_host_rows_is_dropped_not_fatal(monkeypatch):
    """The production state built directly: a slot serving a cold prompt still keeps another conversation's point
    (as e649695a left it), and the kept-point cap spills the new prompt's split (the slot's host-row stamp) and then
    that point. The spill is dropped and counted instead of failing the cohort, none of its tokens reach the host
    tier, and the slot spills nothing more until its next admission (nothing tells whether the point or the stamp
    is stale)."""
    from tensorfold.families.qwen4_exp.cuda import prefixes
    o = _owner(monkeypatch)
    tier = o.host_tier
    old = SimpleNamespace(prompt=[2] + _msg(2, 300) + [U] + _msg(12, 100) + [A, T], count=64, draft=True, sid=2)
    _fill(o, old)
    o.retire_slot(old)
    stale = [k for k in o.kept if k[2].get("exact")][0]  # its exact end (403 tokens)
    s3 = SimpleNamespace(prompt=[7] + _msg(7, 600) + [U] + _msg(17, 100) + [A, T], count=64, draft=True, sid=3)

    def leave_it_on_the_new_slot():
        o.kept = [k for k in o.kept if k is not stale]
        o.kept.insert(0, (stale[0], s3.st, stale[2], stale[3]))
        o.keep = 1

    _fill(o, s3, last=leave_it_on_the_new_slot)
    assert tier.counters["stale_spills"] == 1
    for entry in tier.entries:
        assert not any(list(p[0]) == list(stale[0]) for p in entry["points"])
        top = max((p[0] for p in entry["points"]), key=len)
        assert all(top[:len(p[0])] == p[0] for p in entry["points"])
    assert not any(k[1] is s3.st and list(k[0]) != s3.prompt[:len(k[0])] for k in o.kept)
    spills = tier.counters["spills"]
    prefixes._spill(o, [k for k in o.kept if k[1] is s3.st])           # untrusted for this admission
    assert tier.counters["spills"] == spills and tier.counters["stale_spills"] == 2
    assert tier.held(s3.st) is None
    s3.st.begin_sequence_generation()                    # its next admission trusts it again
    assert not tier._stale(s3.st, s3.prompt_ids)


def test_the_host_record_counts_stale_spills(monkeypatch):
    o = _owner(monkeypatch)
    assert o.host_tier.record()["stale_spills"] == 0
