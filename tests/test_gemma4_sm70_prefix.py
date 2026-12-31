"""Gemma 4 SM70 prefix reuse (families/gemma4/sm70/prefix.py) against a recording fake engine: placement, kept
points, snapshot lifetime and the KV ledger. No GPU."""

from types import SimpleNamespace

import pytest

from providerone.cuda.memory_gate import NoRoom
from providerone.families.gemma4.sm70 import ops
from providerone.families.gemma4.sm70.prefix import PrefixOwner

TOKEN = 10            # ledger bytes per full-cache row
SNAP = 1000           # ledger bytes per snapshot


class FakeEngine:
    def __init__(self, budget, streams=1, keep_slots=2):
        self.streams, self.keep_slots, self.block, self.budget = streams, keep_slots, 3, budget
        self.prefix_value_halflife = 120.0
        self.prefix_pin = (30.0, None, 0.25)          # the serving defaults (prefix_pins)
        self.prompt_rows = 1024
        self.target = SimpleNamespace(alloc=1 << 20, pool=SimpleNamespace(snapshot_bytes=lambda: SNAP))
        self.head = None
        self.token_bytes = TOKEN
        self.ops = []
        self.snaps = set()
        self.host_slab = None                        # the tests stub the pinned slab copies

    def slot_bytes(self, capacity):
        return capacity * TOKEN

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        self.ops.append((op, a, b, c))
        if op == ops.OP_SNAP:
            self.snaps.add(c)
        elif op == ops.OP_DROP:
            self.snaps.remove(a)
        elif op == ops.OP_RESTORE:
            assert b in self.snaps
        elif op == ops.OP_HSPILL:
            assert all(sid in self.snaps for sid in ids[1:1 + ids[0]])
        elif op == ops.OP_HRESTORE:                  # d (entry snapshot index, new id) pairs, c row copies
            assert len(ids) == 2 * d + 3 * c
            self.snaps.update(ids[1:2 * d:2])


class Owner(PrefixOwner):
    def __init__(self, engine, points=None, host=0):
        self.e, self.streams, self.filling, self._broken = engine, {}, [], None
        self._init_prefix(engine, points)
        if host:
            from providerone.families.gemma4.sm70.prefix_host import HostTier
            self.host_tier = HostTier(self, host)


def stream(prompt, count=8, draft=True):
    return SimpleNamespace(prompt=list(prompt), count=count, draft=draft, st=None, slot=None, cached=0, pos=0,
                           head=None, stops=[])


class Logits:
    """Stand-in for a device logits row: clone/host/device copies are itself."""

    def clone(self):
        return self

    def cpu(self):
        return self

    def numel(self):                                 # a 262,144-entry FP32 row: 1 MiB in the host tier
        return 1 << 18

    def element_size(self):
        return 4

    def to(self, *args, **kwargs):
        return self


LOGITS = Logits()


def fill(owner, s, logits=LOGITS):
    """Prefill the prompt in 1,024-row chunks aligned to multiples of 1,024, keeping its points, as the Decoder's
    _fill does."""
    owner.filling.append(s)
    start = s.pos
    while start < len(s.prompt):
        stop = min(len(s.prompt), (start // 1024 + 1) * 1024)
        owner.keep_before(s, start)
        if stop == len(s.prompt) and s.keep_end:
            owner.keep_end(s, logits)
        start = stop
    owner.filling.remove(s)


def finish(owner, s):
    owner.retire_slot(s)


def ledger(owner):
    return sum(owner._bytes(st) for st in owner.slots) + SNAP * len(owner.snap_ids)


def test_extension_resumes_at_the_exact_end_and_exact_repeat_uses_prompt_end():
    e = FakeEngine(budget=10**9)
    o = Owner(e)
    a = stream(range(2600))
    o.place(a, 4096, True)
    assert a.cached == 0 and a.stops == [2048]
    fill(o, a)
    assert o.held == ledger(o)
    finish(o, a)
    b = stream(list(range(2600)) + [7, 8, 9])       # extends a's exact end: resumes at its end's state
    o.place(b, 4096, True)
    assert b.cached == 2600 and b.head is None and o.prefix_counters["resume_tokens"] == 2600
    assert any(op[0] == ops.OP_RESTORE for op in e.ops)
    fill(o, b)
    finish(o, b)
    c = stream(list(range(2600)) + [7, 8, 9])       # an exact repeat: no prompt row, the kept logits
    o.place(c, 4096, True)
    assert c.cached == 2603 and c.head is LOGITS
    assert o.held == ledger(o)


def test_a_divergence_inside_the_end_without_boundary_starts_cold_in_place():
    e = FakeEngine(budget=10**9)
    o = Owner(e)
    a = stream(range(600))
    o.place(a, 1024, True)
    fill(o, a)
    finish(o, a)
    b = stream(list(range(599)) + [7, 1])           # shares the exact end's point (599), not its token: no state
    o.place(b, 1024, True)
    assert b.cached == 0 and e.ops[-1][0] == ops.OP_ATTACH      # rings emptied, rows rewritten
    assert not o.kept                               # the rewritten end is gone from the slot it resumed in


def test_message_points_and_no_reuse():
    e = FakeEngine(budget=10**9)
    o = Owner(e, points=lambda ids: [1300, 2500])
    a = stream(range(3000))
    o.place(a, 4096, True)
    assert a.stops == [1024, 2048]
    fill(o, a)
    finish(o, a)
    b = stream(list(range(2500)) + [5] * 400)       # diverges after the second message start
    o.place(b, 4096, True)
    assert b.cached == 2048
    finish(o, b)
    c = stream(range(3000))
    o.place(c, 4096, False)                          # reuse declined: cold, nothing kept
    assert c.cached == 0 and c.stops == [] and not c.keep_end


def test_eviction_frees_memory_and_snapshots():
    # Room for one 2048-row slot plus a few snapshots: a second conversation evicts the first idle chain.
    e = FakeEngine(budget=2048 * TOKEN + 3 * SNAP)
    o = Owner(e)
    a = stream(range(1600))
    o.place(a, 2048, True)
    fill(o, a)
    finish(o, a)
    b = stream([9] * 1600)
    o.place(b, 2048, True)
    assert b.cached == 0 and o.held <= e.budget and o.held == ledger(o)
    fill(o, b)
    finish(o, b)
    assert o.held == ledger(o) and len(e.snaps) == len(o.snap_ids)


def test_live_streams_holding_memory_wait():
    e = FakeEngine(budget=1024 * TOKEN + SNAP, streams=2)
    o = Owner(e)
    a = stream(range(600))
    o.place(a, 1024, True)
    o.filling.append(a)                              # live: its memory cannot be taken
    with pytest.raises(NoRoom):
        o.place(stream([3] * 600), 1024, True)
    assert o.held == ledger(o)


def test_host_tier_spills_evicted_chain_and_restores_it(monkeypatch):
    from providerone.families.gemma4.sm70 import prefix_host
    stored = []
    monkeypatch.setattr(prefix_host, "_to_slab",                            # pinned copies need a GPU
                        lambda slab, offset, tensor: stored.append(offset) or tensor)
    e = FakeEngine(budget=2048 * TOKEN + 3 * SNAP)
    o = Owner(e, host=64 << 20)
    a = stream(range(1600))
    o.place(a, 2048, True)
    fill(o, a)
    finish(o, a)
    b = stream([9] * 1600)                           # evicts a's chain: spilled to the host tier
    o.place(b, 2048, True)
    fill(o, b)
    finish(o, b)
    assert o.host_tier.counters["spills"] == 1 and len(o.host_tier.entries) == 1
    (entry,) = o.host_tier.entries
    # The exact end's logits sit after the snapshots, inside the entry's own blocks (its rows: the extent's, before).
    assert entry["extent"]["start"] + entry["extent"]["blocks"] == entry["start"]
    assert stored and min(stored) >= entry["start"] * prefix_host.BLOCK_BYTES + SNAP
    assert max(stored) + (1 << 20) <= (entry["start"] + entry["blocks"]) * prefix_host.BLOCK_BYTES
    c = stream(list(range(1600)) + [1, 2])           # extends a: its exact end restored from host
    o.place(c, 2048, True)
    assert c.cached == 1600 and o.prefix_counters["host_hits"] == 1
    assert any(op[0] == ops.OP_HRESTORE for op in e.ops)
    assert o.held == ledger(o) and o.held <= e.budget
    fill(o, c)
    finish(o, c)
    d = stream(range(1600))                          # exact repeat of a: its exact end, from host
    o.place(d, 2048, True)
    assert d.cached == 1600 and d.head is LOGITS


def test_an_extension_resumed_in_place_demotes_the_exact_end_it_rewrites(monkeypatch):
    # b extends a's exact end in place, rewriting its last row: the point keeps no end and is no longer exact, so it
    # is not spilled as an end-less exact point (whose lookup failed on the missing end).
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    e = FakeEngine(budget=2048 * TOKEN + 4 * SNAP)
    o = Owner(e, host=64 << 20)
    a = stream(range(1600))
    o.place(a, 2048, True)
    fill(o, a)
    finish(o, a)
    b = stream(list(range(1600)) + [1, 2])
    o.place(b, 2048, True)
    assert b.cached == 1600 and o.prefix_counters["resume_hits"] == 1
    (demoted,) = [k[2] for k in o.kept if len(k[0]) == 1599]
    assert "prompt_end" not in demoted and "exact" not in demoted and demoted["at"] == 1600
    fill(o, b)
    finish(o, b)
    other = stream([9] * 1600)                       # evicts the chain: spilled to the host tier
    o.place(other, 2048, True)
    fill(o, other)
    finish(o, other)
    spilled = [(len(ids), m["exact"], m["prompt_end"] is not None) for x in o.host_tier.entries
               for ids, m in x["points"]]
    assert all(exact == end for _n, exact, end in spilled) and (1024, False, False) in spilled
    assert (1599, False, False) not in spilled                     # its state is one row past it: never served
    d = stream(range(1600))                          # a's repeat: its end is gone, the aligned point serves it
    o.place(d, 2048, True)
    assert d.cached == 1024 and d.head is None and o.prefix_counters["host_hits"] == 1
    finish(o, d)
    assert o.held == ledger(o)


@pytest.mark.parametrize("restart", [False, True])
def test_an_exact_repeat_after_a_host_restored_next_turn_resumes_the_vram_boundary(monkeypatch, restart):
    """Live L8/L17: turn 1 keeps its reply-start boundary (4 tokens before its end) and its exact end; turn 2
    re-renders the reply, sharing turn 1 up to that boundary. Without a restart turn 2 forks the boundary into another
    slot and the exact repeat of turn 1 resumes at its end. After a restart (the chain only in the host tier) turn 2
    restores the boundary from host RAM and resumes it in place, which leaves turn 1's exact end in host RAM only.
    Gemma's tier makes no exact-end exception to MIN_GAIN (restoring the entry copies the conversation's rows, slower
    than recomputing them: ``HostTier.exact_repeat_below_min_gain``), so the repeat resumes at the VRAM boundary and
    recomputes its last 4 rows; Flash Next and DeepSeek V4.1 restore the end (their tests)."""
    from providerone.families.gemma4.sm70 import prefix_host
    from providerone.families.qwen4_exp.cuda import prefixes
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    e = FakeEngine(budget=10**9, keep_slots=3)
    o = Owner(e, host=64 << 20)
    o.rerendered = lambda ids: len(ids) - 4              # the reply-start boundary before the 4-token opener
    turn1 = list(range(1218))
    a = stream(turn1)
    o.place(a, 2048, True)
    fill(o, a)
    finish(o, a)
    assert sorted(len(k[0]) for k in o.kept) == [1024, 1214, 1217]
    if restart:                                      # a restored image: every chain in the host tier, VRAM empty
        (slot,) = {id(k[1]): k[1] for k in o.kept}.values()
        prefixes._spill(o, list(o.kept))
        o._drop_kept(slot)
        o.free.append(slot)
        assert not o.kept and o.host_tier.entries
    turn2 = turn1[:1214] + [5000 + i for i in range(41)]
    b = stream(turn2)
    o.place(b, 2048, True)
    assert b.cached == 1214 and o.prefix_counters["host_hits"] == int(restart)
    fill(o, b)
    finish(o, b)
    hits = o.prefix_counters["host_hits"]
    c = stream(turn1)                                # the exact repeat of turn 1
    o.place(c, 2048, True)
    assert o.prefix_counters["host_hits"] == hits
    if restart:                                      # its end only in host RAM, 3 tokens past the VRAM boundary
        assert c.cached == 1214 and c.head is None
        fill(o, c)
    else:
        assert c.cached == 1218 and c.head is LOGITS
    finish(o, c)
    assert o.held == ledger(o)


def test_host_record_feeds_the_metrics_families():
    from providerone.server import metrics
    o = Owner(FakeEngine(budget=10**9), host=64 << 20)
    record = o.prefix_usage()["host"]
    for key in ("capacity_bytes_per_rank", "used_bytes_per_rank", "entries", "spills", "restores", "evictions"):
        assert key in record
    assert metrics is not None


def test_host_tier_keeps_one_copy_per_conversation(monkeypatch):
    # Two conversations alternate through one VRAM chain: each turn restores the other's host entry with its
    # shorter points (the system block stays resumable and is spilled again with the chain); the entry left behind
    # holds only an older request's exact end and is stale (evicted first).
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    e = FakeEngine(budget=6144 * TOKEN + 8 * SNAP)            # one conversation at a time in VRAM
    o = Owner(e, points=lambda ids: [1100], host=256 << 20)
    tier = o.host_tier
    hist = {"a": list(range(1100)), "b": [9] * 1100}            # a 1,100-token system block each
    for turn in range(4):
        for c in ("a", "b"):
            hist[c] = hist[c] + [turn + 1] * 1000           # the next user message (and the reply before it)
            s = stream(hist[c])
            o.place(s, len(s.prompt) + 16, True)
            if turn:
                assert s.cached >= 1024 * (turn + 1) - 1024, (turn, c, s.cached)
            fill(o, s)
            finish(o, s)
    live = [x for x in tier.entries if not x["stale"]]
    assert len(live) <= 2                                    # one valued copy per conversation, not one per turn
    held = [ids for y in live for ids, _ in y["points"]] + [k[0] for k in o.kept]
    for x in tier.entries:                                   # the rest hold only older requests' exact ends
        if x["stale"]:
            assert all(ids in held for ids, m in x["points"] if not m["exact"])
    edit = stream(hist["a"][:1100] + [5] * 700)              # an edit after a's system block: resumes at it
    o.place(edit, 2048, True)
    assert edit.cached == 1024
    assert o.held == ledger(o)


def test_host_restore_cycles_keep_the_ledger(monkeypatch):
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    e = FakeEngine(budget=2048 * TOKEN + 3 * SNAP)
    o = Owner(e, host=64 << 20)
    a = stream(range(1600))
    o.place(a, 2048, True)
    fill(o, a)
    finish(o, a)
    for _ in range(2):                                       # b evicts a; then a's restore is evicted unchanged
        b = stream([9] * 1600)
        o.place(b, 2048, True)
        fill(o, b)
        finish(o, b)
        c = stream(list(range(1600)) + [1, 2])
        o.place(c, 2048, True)
        assert c.cached == 1600
        finish(o, c)
    assert o.held == ledger(o)


class SlabEngine(FakeEngine):
    """FakeEngine whose host ops run the real engine's slab copies on CPU tensors (rows: layer, k/v, row, width)."""

    def __init__(self, budget, slots=4, capacity=4096, keep_slots=3):
        import torch

        from providerone.families.gemma4.sm70.engine import Gemma4SM70Engine
        super().__init__(budget, keep_slots=keep_slots)
        self.token_bytes = 2 * 2 * 3 * 2              # 2 layers x k/v x width 3 x FP16
        g = torch.Generator().manual_seed(0)
        self.target.pool.full = {i: torch.randn((2, 2, capacity, 3), generator=g).half() for i in range(slots)}
        self.host_slab = torch.zeros(64 << 20, dtype=torch.uint8)
        self.host_layout, self.host_extents, self.device_snaps = {}, {}, {}
        self._run_host = Gemma4SM70Engine._host_op

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        import torch
        if op == ops.OP_SNAP:
            self.device_snaps[c] = ((0, 0, torch.full((2,), float(c)), torch.full((3,), float(c))), None)
        if op in (ops.OP_HSPILL, ops.OP_HRESTORE):
            self.ops.append((op, a, b, c))
            saved, self.snaps = self.snaps, self.device_snaps
            try:
                self._run_host(self, op, a, b, c, d, list(ids))
            finally:
                self.snaps = saved
            if op == ops.OP_HRESTORE:
                self.snaps.update(ids[1:2 * d:2])
            return None
        return super().announce(op, a, b, c, d, ids)


def test_gemma_conversation_turns_share_host_rows_and_restore_them_byte_exact(monkeypatch):
    import torch

    from providerone.families.gemma4.sm70 import engine, prefix_host
    assert engine._to_slab is prefix_host._to_slab        # bound before the stub: the engine's slab copies stay real
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    from providerone.families.qwen4_exp.cuda import prefixes
    e = SlabEngine(budget=3 * 4096 * 12 + 16 * SNAP, keep_slots=1)
    e.head = None
    o = Owner(e, points=lambda ids: [1100], host=64 << 20)
    e.target.pool.snapshot_bytes = lambda: SNAP
    tier = o.host_tier
    hist = list(range(1100))
    expect = {}
    for turn in range(3):
        hist = hist + [turn + 1] * 900                 # every row within the fake caches' 4,096
        s = stream(hist)
        o.place(s, len(s.prompt) + 16, True)
        fill(o, s)
        expect[turn] = e.target.pool.full[s.slot][:, :, :len(hist)].clone()
        conversation = s.st
        finish(o, s)
        # the conversation's chain is evicted (spilled to host), as _room does once it is worth least
        victim = prefixes.evict(o, None, where=lambda st: st is conversation)
        assert victim is conversation
        o._sweep()
        o.free.append(victim)
        o._release(victim)
        other = stream([7 + turn] * 1500)              # other rows into the slots
        o.place(other, 2048, True)
        fill(o, other)
        finish(o, other)
    # each later spill of the conversation copies only rows past those already in host: every turn resumes at the
    # previous one's exact end (2,000, then 2,900 rows restored), and builds on turn 0's 1,999 rows (turn 2 takes
    # turn 1's 900-row extent into its own copy: a restore reads logarithmic chains, prefix_host._base)
    assert tier.counters["shared_bytes"] == 2 * 1999 * e.token_bytes
    copied = {id(x["extent"]): x["extent"] for x in tier.entries}
    assert all(x["first"] < x["end"] for x in copied.values())
    while (victim := prefixes.evict(o, None)) is not None:     # every idle chain to host, as _room does
        o._sweep()
        o.free.append(victim)
        o._release(victim)
    # the latest turn restores rows byte-exact from its chain into a slot that held other rows
    s = stream(hist + [99] * 5)
    o.place(s, len(s.prompt) + 16, True)
    assert o.prefix_counters["host_hits"] >= 1 and s.cached >= 2048
    assert [op for op in e.ops if op[0] == ops.OP_HRESTORE][-1][3] >= 2    # rows from a chain of extents
    got = e.target.pool.full[s.slot][:, :, :s.cached]
    assert torch.equal(got, expect[2][:, :, :s.cached])


def test_a_held_placement_counts_its_lookup_and_hit_once_at_admission(monkeypatch):
    e = FakeEngine(budget=10**9)
    o = Owner(e)
    a = stream(range(2600))
    o.place(a, 4096, True)
    fill(o, a)
    finish(o, a)
    before = dict(o.prefix_counters)
    grow = o._grow
    monkeypatch.setattr(o, "_grow", lambda st, capacity: False)        # live streams hold the memory
    b = stream(list(range(2600)) + [7, 8, 9])
    with pytest.raises(NoRoom):
        o.place(b, 4096, True)
    assert o.prefix_counters == before                                 # a held request has not been admitted
    monkeypatch.setattr(o, "_grow", grow)
    o.place(b, 4096, True)                                             # the retry admits it: counted once
    assert b.cached == 2600
    assert o.prefix_counters["lookups"] == before["lookups"] + 1
    assert o.prefix_counters["resume_hits"] == before["resume_hits"] + 1
    assert o.prefix_counters["resume_tokens"] == before["resume_tokens"] + 2600


def test_a_point_resumed_at_no_state_below_it_is_no_hit():
    e = FakeEngine(budget=10**9)
    o = Owner(e)
    a = stream(range(600))                           # no chunk boundary: only its exact end is kept
    o.place(a, 1024, True)
    fill(o, a)
    finish(o, a)
    b = stream(list(range(599)) + [7, 8])            # the end's point, but not its token: no state below: cold
    o.place(b, 1024, True)
    assert b.cached == 0
    assert all(o.prefix_counters[t + "_hits"] == 0 and o.prefix_counters[t + "_tokens"] == 0
               for t in ("resume", "fork", "host"))
    assert o.prefix_counters["lookups"] == 2


def test_finish_releases_the_prompt_list_and_the_next_turns_resume_as_before():
    """``Decoder.finish`` retires the slot as before, then the prefix index lets go of the request's prompt list (its
    recent-prompt entry keeps the compact ids): the same resumes, and nothing in the index holds the list."""
    import gc

    from providerone.families.gemma4.sm70.engine import Decoder

    runs = []
    for release in (False, True):
        o = Owner(FakeEngine(budget=10**9))
        prompt, got = list(range(2600)), []
        for n in range(3):
            s = stream(prompt)
            o.place(s, 8192, True)
            o.prefix_index.admitted()                    # the admission's lookup is over (its verified pairs go)
            fill(o, s)
            got.append((s.cached, sorted(len(k[0]) for k in o.kept)))
            if release:
                Decoder.finish(o, [s])
                Decoder.retain_finished(o, [s])
                assert not any(h.tokens is s.prompt for h in o.prefix_index._prompts.values())
                assert all(r is s or r is vars(s) for r in gc.get_referrers(s.prompt))
            else:
                finish(o, s)
                assert any(h.tokens is s.prompt for h in o.prefix_index._prompts.values())
            prompt = prompt + [7 + n] * 900
        runs.append(got)
    assert runs[0] == runs[1] and runs[1][-1][0] >= 2048


def test_a_continuation_resumes_but_keeps_no_point_of_its_own():
    """``Stream.publish`` False (a thinking-budget or required-call continuation: prompt + reply so far) resumes the
    request's kept prefix but keeps no split point or prompt end (``cache_prompt=False``, as DeepSeek-V4.1)."""
    e = FakeEngine(budget=10**9)
    o = Owner(e)
    a = stream(range(2600))
    o.place(a, 4096, True)
    fill(o, a)
    finish(o, a)
    kept = list(o.kept)
    b = stream(list(range(2600)) + [7] * 1500)
    o.place(b, 8192, True, publish=False)
    assert b.cached == 2600 and b.stops == [] and not b.keep_end
    fill(o, b)
    finish(o, b)
    assert [k[0] for k in o.kept] == [k[0] for k in kept]          # nothing kept past the original prompt
    c = stream(list(range(2600)) + [7] * 1500)
    o.place(c, 8192, True)                                          # an ordinary request keeps its points
    assert c.stops == [4096] and c.keep_end


def test_prepared_prompt_keys_and_points_equal_the_admission_s_and_kept_ids_are_compact():
    """``prepare_prompt`` (the submitting thread) hashes the prompt and finds its message points from the engine's
    int64 validation copy; placement then keys, resumes and keeps exactly what it does from the list, and every kept
    point's ids are a compact slice of the prompt (``array('i')``), never a list."""
    from array import array

    import numpy as np

    from providerone.families.qwen4_exp.cuda.prefix_index import key_of

    def points(ids):
        return [int(p) for p in np.flatnonzero(np.asarray(ids, dtype=np.int64) == 5)]

    def run(prepare):
        e = FakeEngine(budget=10**9)
        o = Owner(e, points=points)
        out = []
        first = [1] * 1100 + [5] + [2] * 1500
        for prompt in (first, first + [5] + [3] * 1200, first[:2000] + [4] * 900):
            s = stream(prompt)
            s.prompt, s.vision = tuple(prompt), None
            if prepare:
                values = o.prepare_prompt(s, np.asarray(prompt, dtype=np.int64))
                assert values is not None and s.message_points == points(prompt)
            o.place(s, 8192, True)
            assert getattr(s, "prompt_hash", None) is None
            out.append((s.cached, list(s.stops), s.keep_end))
            fill(o, s)
            finish(o, s)
        for ids, *_ in o.kept:
            assert type(ids) is array and ids.typecode == "i"
        return out, sorted((len(k[0]), key_of(k[0])) for k in o.kept), [op for op in e.ops]

    assert run(True) == run(False)
    image = SimpleNamespace(prompt=(1, 2, 3), vision=object())       # re-keyed at admission: nothing prepared
    assert Owner(FakeEngine(budget=10**9)).prepare_prompt(image) is None and not hasattr(image, "prompt_hash")


def test_generate_validates_into_prompt_values_and_publishes_only_cached_prompts():
    """``generate``: the prompt is validated in C-level passes into the int64 copy ``prepare_prompt`` hashes (from
    the server's compact ``prompt_ids`` when given), submitted as one tuple, and ``cache_prompt=False`` (the server's
    continuation of one request) submits ``publish=False``."""
    from array import array

    from providerone.families.gemma4.sm70.engine import Gemma4SM70Engine

    calls = []
    engine = object.__new__(Gemma4SM70Engine)
    engine.rank, engine.vocab, engine.context_window, engine._closed = 0, 100, 1000, False
    engine.scheduler = SimpleNamespace(submit=lambda prompt, *args, **kwargs: calls.append((prompt, kwargs)))
    engine.generate([3, 4, 5], 8, None, print)
    engine.generate((3, 4, 5), 8, None, print, cache_prompt=False, prompt_ids=array("i", [3, 4, 5]))
    (first, a), (second, b) = calls
    assert first == second == (3, 4, 5) and type(first) is tuple and type(second) is tuple
    assert a["publish"] is True and b["publish"] is False
    assert a["prompt_values"].tolist() == b["prompt_values"].tolist() == [3, 4, 5]
    assert str(a["prompt_values"].dtype) == str(b["prompt_values"].dtype) == "int64"
    for bad in ([], [3, 100], [3, -1], [3, True], [3, 4.0], [1 << 70]):
        with pytest.raises(ValueError, match="in-vocabulary prompt token IDs"):
            engine.generate(bad, 8, None, print)
    with pytest.raises(ValueError, match="prompt_ids"):
        engine.generate([3, 4], 8, None, print, prompt_ids=array("i", [3]))
