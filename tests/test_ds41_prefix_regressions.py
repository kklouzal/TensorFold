"""Regressions from the DeepSeek-V4.1 TP8 production prefix cache (2026-11-29), on the CPU recording engine of
test_deepseek_v41_prefix: placement must never lose the point it resumes, and lookups must stay O(points)."""

from types import SimpleNamespace

import pytest

from tests.test_deepseek_v41_prefix import OP_RESTORE, U, A, T, E, _Head, _msg, _owner, _toy_points

torch = pytest.importorskip("torch")


def _begin(o, prompt, count):
    """Admission and prefill of a ``count``-token reply request (its slot capacity covers prompt + reply, as the
    Decoder's ``admit``); the request stays live (``o.streams``) until ``_finish``."""
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end
    s = SimpleNamespace(prompt=list(prompt), count=count, draft=True)
    o.place(s, o._cap(len(prompt) + count), True)
    cached = s.cached
    if s.head is None:
        o.filling.append(s)
        start = s.pos
        while start < len(prompt):
            o.keep_before(s, start)
            start = chunk_end(s.bounds, start, len(prompt))
        o.filling.remove(s)
        o.keep_end(s, _Head())
    o.streams[id(s)] = s
    return cached, s


def _finish(o, s, reply=None):
    del o.streams[id(s)]
    if reply is not None:
        s.out, s.error, s.owed = list(reply), None, []
        s.fed = len(s.prompt) + len(reply) - 1
        o.keep_reply(s)
    o.retire_slot(s)


def _clock(o, now):
    o.prefix_index.clock = o.prefix_pins.clock = lambda: now


def _restores_live_snapshots(o):
    """Every OP_RESTORE named a live snapshot, and every kept point (and kept end) references one."""
    for _ids, _st, snap, _tail in o.kept:
        assert snap["sid"] in o.snap_ids and snap["sid"] in o.e.snaps
        end = snap.get("prompt_end")
        assert end is None or end["state"]["sid"] in o.snap_ids
    assert not getattr(o.e, "dead_restores", ())


def _checked(o):
    """Record OP_RESTOREs of snapshots the engine no longer holds (the ranks' ``KeyError: ('snap', sid)``)."""
    announce, o.e.dead_restores = o.e.announce, []

    def checked(op, a=0, b=0, c=0, d=0, ids=()):
        if op == OP_RESTORE and b not in o.e.snaps:
            o.e.dead_restores.append(b)
        return announce(op, a, b, c, d, ids)
    o.e.announce = checked
    return o


def test_a_host_restored_point_is_never_evicted_by_its_own_keep(monkeypatch):
    """Production ``KeyError: ('snap', 340)`` / ``('snap', 104)`` in OP_RESTORE: ``_restore_host`` keeps the
    restored point with ``remember`` before ``place`` restores its snapshot; at the points cap that keep evicted
    the least valuable point, which can be the restored point itself (a fresh node: weight 1, while warm points
    carry reuse counts), and ``_sweep`` then dropped the snapshot the admission restores."""
    from tests.test_deepseek_v41_prefix import _host_owner, _serve
    from tensorfold.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _checked(_host_owner())
    p1 = [1] + _msg(1, 300) + [U] + _msg(2, 300) + [A, T]
    _serve(o, p1)
    point = next(k for k in o.kept if len(k[0]) == 301)
    o.host_tier.spill([point], None)                     # its 301-token message point in host RAM only
    o.kept = []
    o._sweep()
    for slot in o.slots:
        if slot.capacity:
            o._release(slot)
    o.free[:] = reversed(o.slots)
    warm = [7] + _msg(3, 3000) + [U] + _msg(4, 3000) + [A, T]
    for _ in range(3):                                   # a warm chain: reuse counts, longer points
        _serve(o, warm)
    o.keep = len(o.kept)                                 # the cap is full
    q = p1[:301] + _msg(5, 200) + [A, T]
    hits = o.prefix_counters["host_hits"]
    cached, s = _serve(o, q)
    _restores_live_snapshots(o)
    assert o.prefix_counters["host_hits"] == hits + 1 and cached == 301
    assert o.held == sum(o._bytes(st) for st in o.slots) + len(o.snap_ids) * o.snap_bytes
    assert set(o.e.snaps) == o.snap_ids
