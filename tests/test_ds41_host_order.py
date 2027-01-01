"""What leaves DeepSeek-V4.1's host memory first (``cuda.prefix.HostTier``: ``_victims``, ``_evict``).

Before, beside busy agents, long chats that paused for some minutes were computed again from their first token. Each of
their turns had left another copy of them in host memory; those, and sub-agents that had long finished, outlived the
newest copy, and a spill dropped copies that gave it none of the room it then used. Now older copies go first, then
those of chats that are back in VRAM, then the copy with the fewest tokens per second since its last use, and only
copies inside the run of blocks that the spill writes."""

from types import SimpleNamespace

import pytest
from providerone.families.deepseek_v4.cuda import prefix
from providerone.families.qwen4_exp.cuda.prefix_index import compact

from tests.test_ds41_prefix_regressions import _bare_tier

torch = pytest.importorskip("torch")

MIB = 1 << 20
CHAT = 900_000_000             # token ids no row of ``_table`` starts with


def _table(monkeypatch, blocks=12):
    """A tier whose entries are table rows of two blocks with index nodes: (rig, tier, entry, clock)."""
    rig, tier, bare = _bare_tier(monkeypatch, blocks=blocks)
    del tier._worth                                        # the real one
    clock = [10_000.0]
    index = rig.owner.prefix_index
    index.clock = lambda: clock[0]

    def entry(start, tokens=1000, idle=10.0, *, ids=None, principal=None, extent=None, stale=False, **kw):
        e = bare(start, 0.0, **kw)
        ids = compact([start * 1_000_000 + i for i in range(tokens)]) if ids is None else ids
        e.update(principal=principal, points=[(ids, {})], extent=extent, stale=stale)
        index.node(ids).last = clock[0] - idle
        if extent is not None:
            extent["refs"] += 1
        tier._enter(e)                                     # as a spill does
        return e
    return rig, tier, entry, clock


def _pin(rig, *entries):
    index = rig.owner.prefix_index
    keys = {index.key(e["points"][0][0]) for e in entries}
    rig.owner.prefix_pins = SimpleNamespace(keys=lambda owner: keys, overrides=0)


def _hids(tier):
    return [x["hid"] for x, _pinned in tier._victims()]


def test_a_chat_lasts_as_many_times_longer_as_it_has_tokens(monkeypatch):
    _rig, tier, entry, clock = _table(monkeypatch)
    long, short = entry(0, 6000, idle=100.0), entry(2, 600, idle=11.0)
    assert _hids(tier) == [short["hid"], long["hid"]]         # 54 and 60 tokens a second
    clock[0] += 10                                            # 28.6 and 54.5
    entry(4, 600, idle=10.0)                                  # 60: a new short chat outbids the long one ...
    assert _hids(tier) == [short["hid"], long["hid"], 4]
    clock[0] += 2
    assert _hids(tier) == [short["hid"], 4, long["hid"]]      # ... and no longer
    entry(6, 600, idle=0.0)
    entry(8, 300, idle=0.5)
    assert _hids(tier) == [short["hid"], 4, long["hid"], 8, 6]    # under a second counts as one


def test_reuse_counts_do_not_keep_a_finished_chat(monkeypatch):
    """A sub-agent's fifty turns an hour ago kept a count that outweighed a long chat just back from a pause."""
    rig, tier, entry, clock = _table(monkeypatch)
    finished, paused = entry(0, 5000, idle=0.0), entry(2, 4000, idle=0.0)
    for _ in range(50):
        clock[0] += 1
        rig.owner.prefix_index.hit(finished["top"])
    clock[0] += 3000
    rig.owner.prefix_index.hit(paused["top"])
    clock[0] += 180
    assert _hids(tier) == [finished["hid"], paused["hid"]]


def test_the_classes_go_in_order_whatever_their_worth(monkeypatch):
    rig, tier, entry, _clock = _table(monkeypatch, blocks=24)
    chain = compact(range(CHAT, CHAT + 9000))
    above = [7] * 3                                           # a longer point of some slot, still in VRAM
    rig.owner.kept.append((above, rig, {}, None))
    partial = dict(whole=False, above=(rig, (above,)))
    pinned, pinned_partial = entry(0, 100, idle=5000.0), entry(2, 100, idle=5000.0, **partial)
    only, cheap = entry(4, 2000), entry(6, 500)
    stale, in_vram = entry(8, 8000, idle=1.0, stale=True), entry(10, 8000, idle=2.0, **partial)
    newest = entry(18, ids=chain, idle=1.0)
    older = entry(12, ids=chain[:5000], idle=1.0)
    oldest = entry(14, ids=chain[:3000], idle=1.0, stale=True)
    older_partial = entry(16, ids=chain[:4000], idle=1.0, **partial)
    _pin(rig, pinned, pinned_partial)
    order = [oldest, older_partial, older, in_vram, stale, pinned_partial, cheap, only, newest, pinned]
    assert _hids(tier) == [x["hid"] for x in order]
    assert [x["hid"] for x, held in tier._victims() if held] == [pinned_partial["hid"], pinned["hid"]]
    # a partial spill (its chat stays in VRAM) takes of the chats' only copies those worth less than it, none pinned
    tier._whole, tier._incoming = False, 100.0                # cheap: 50 tokens a second, only: 200
    assert _hids(tier) == [x["hid"] for x in order[:7]]


def test_an_older_copy_goes_before_another_chats_only_copy(monkeypatch):
    _rig, tier, entry, _clock = _table(monkeypatch, blocks=6)
    chain = compact(range(CHAT, CHAT + 9000))
    idle = entry(0, 100, idle=3000.0)
    older, newest = entry(2, ids=chain[:8000], idle=0.0), entry(4, ids=chain, idle=0.0)
    assert older["superseded"] is newest
    assert tier._place(2) == 2 and tier.entries == [idle, newest]


def test_only_copies_inside_the_run_are_dropped(monkeypatch):
    """The cheapest copies lie apart: of three that come free, the run needs two."""
    _rig, tier, entry, _clock = _table(monkeypatch, blocks=12)
    a, b, c, d, e, f = (entry(2 * i, tokens) for i, tokens in enumerate((100, 300, 900, 900, 200, 900)))
    assert tier._place(4) == 0
    assert tier.entries == [c, d, e, f] and tier.counters["evictions"] == 2
    assert not any(tier.taken[:4]) and all(tier.taken[4:]) and a not in tier.entries and b not in tier.entries


def test_a_spill_that_finds_no_run_drops_nothing(monkeypatch):
    """Every copy but the one being restored may go, and its blocks split what would come free: such a
    spill used to drop all the others and was skipped all the same."""
    _rig, tier, entry, _clock = _table(monkeypatch, blocks=6)
    left, held, right = entry(0), entry(2), entry(4)
    tier.restoring = held
    assert tier._place(4) is None and tier.entries == [left, held, right] and not tier.counters["evictions"]
    assert all(tier.taken) and not tier._gone
    assert tier._place(2) == 0 and tier.entries == [held, right]


def test_a_run_stays_inside_one_chunk(monkeypatch):
    _rig, tier, entry, _clock = _table(monkeypatch, blocks=8)
    monkeypatch.setattr(tier.arena, "spans", lambda: [(0, 4), (4, 4)])
    entries = [entry(2 * i, tokens) for i, tokens in enumerate((900, 100, 200, 300))]
    assert tier._place(4) == 4                                # blocks 2 to 5 came free first, across the boundary
    assert tier.entries == entries[:2] and tier.counters["evictions"] == 2


def test_shared_rows_come_free_with_their_last_holder(monkeypatch):
    _rig, tier, entry, _clock = _table(monkeypatch, blocks=10)
    rows = {"xid": 100, "parent": None, "start": 0, "blocks": 2, "refs": 0, "alive": True}
    more = {"xid": 101, "parent": rows, "start": 2, "blocks": 2, "refs": 0, "alive": True}
    rows["refs"], tier.extents = 1, 2                         # (``more`` continues it)
    tier.taken[:4] = b"\1" * 4
    first, second, other = entry(4, 100, extent=rows), entry(6, 200, extent=more), entry(8, 900)
    assert tier._place(2) == 4                                # the cheapest copy's own blocks; its rows stay
    assert tier.entries == [second, other] and rows["refs"] == 1 and rows["alive"] and all(tier.taken[:4])
    tier.taken[4:6] = b"\1\1"                                 # the spill's
    assert tier._place(4) == 0                                # both extents came free with their last holder
    assert tier.entries == [other] and not rows["alive"] and not more["alive"] and tier.extents == 0
    assert first not in tier.entries and bytes(tier.taken) == bytes([0, 0, 0, 0, 1, 1, 0, 0, 1, 1])


def test_a_pinned_chat_goes_last_and_only_a_dropped_one_counts(monkeypatch):
    rig, tier, entry, _clock = _table(monkeypatch, blocks=8)
    pinned, apart = entry(0, 50, idle=4000.0), entry(6, 60, idle=4000.0)
    entry(2, 5000), entry(4, 6000)
    _pin(rig, pinned, apart)
    pins = rig.owner.prefix_pins
    assert tier._place(2) == 2 and pins.overrides == 0        # a chat worth 400 times as much goes before it
    tier.taken[2:4] = b"\1\1"
    tier.restoring = tier.entries[-1]                         # blocks 4 and 5 stay
    assert tier._place(2) == 0 and pins.overrides == 1 and tier.entries == [apart, tier.restoring]


def test_a_newer_copy_supersedes_only_its_own_chats_older_copies(monkeypatch):
    """``_holds``: a shorter or equal earlier copy of the same principal's chain, never a fork, a longer chain or
    another principal's; of two equal copies exactly the later one stays (never both ways)."""
    _rig, _tier, entry, _clock = _table(monkeypatch)
    chain = compact(list(range(5000)))
    old = entry(0, ids=chain[:3000])
    other_principal = entry(2, ids=chain[:2000], principal="b")
    fork = entry(4, ids=compact(list(chain[:2500]) + [-1] * 500))
    longer = entry(6, ids=compact(list(chain) + [1]))         # longer than the new copy: holds it
    equal = entry(8, ids=chain[:3000])
    new = entry(10, ids=chain)
    assert old["superseded"] is not None and equal["superseded"] is not None and new["superseded"] is longer
    assert other_principal["superseded"] is None and fork["superseded"] is None and longer["superseded"] is None


def test_a_dropped_newest_copy_makes_the_next_one_the_newest(monkeypatch):
    _rig, tier, entry, _clock = _table(monkeypatch)
    chain = compact(list(range(4000)))
    old, other, new = entry(0, ids=chain[:3000]), entry(2, ids=chain[:3500]), entry(4, ids=chain)
    assert old["superseded"] is other and other["superseded"] is new
    tier._drop(new)
    assert old["superseded"] is other and other["superseded"] is None
    tier._drop(other)
    assert old["superseded"] is None


# ------------------------------------------------------------------------------------------- the real spill path
def test_a_skipped_spill_leaves_the_table_as_it_was(monkeypatch):
    """A partial spill that finds no room is skipped: the older copies stay, and the last one keeps its own marks."""
    from tests.test_ds41_host_persist import _remembered
    rig, tier, entry, _clock = _table(monkeypatch, blocks=4)
    slot = _remembered(rig, rig.chain(640, 1, base=50_000_000))
    worth_more, last = entry(0, 90_000, idle=1.0), entry(2, 80_000, idle=1.0, above=("its slot", ()))
    monkeypatch.setattr(tier, "_rows_bytes", lambda first, rows: 3 * prefix.BLOCK_BYTES)
    tier.spill([k for k in rig.owner.kept if k[1] is slot][:1], None)     # its chain's end stays in VRAM
    assert tier.entries == [worth_more, last] and tier.counters["spill_skipped"] == 1 and not tier.counters["spills"]
    assert last["whole"] and last["above"] == ("its slot", ()) and not tier.counters["evictions"]


def test_a_spill_is_worth_what_its_entry_will_be(monkeypatch):
    from tests.test_ds41_host_persist import _clocked, _remembered, _Rig
    rig = _Rig(monkeypatch)
    clock = _clocked(rig)
    slot = _remembered(rig, rig.chain(640, 1))
    clock[0] += 64                                            # spilled a minute after its last use: idle from that use
    rig.spill(slot)
    assert rig.tier._incoming == rig.tier._worth(rig.tier.entries[-1]) == 10.0
    rig.owner.prefix_index.hit(rig.tier.entries[-1]["top"])   # a resume in VRAM through the same point
    assert rig.tier._worth(rig.tier.entries[-1]) == 640.0


def _chats(monkeypatch, mib):
    from providerone.families.gemma4.sm70 import prefix_host

    from tests.test_deepseek_v41_prefix import _host_owner
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    return _host_owner(mib)


def test_a_paused_chat_outlives_busier_longer_ones(monkeypatch):
    """An idle chat's chain leaves VRAM while four longer sessions keep taking turns (their chains spill, partially and
    whole, every turn) and ten one-shot sessions pass through. The tier has room for every chat: its next turn resumes
    from host memory."""
    from tests.test_deepseek_v41_prefix import A, E, T, U, _age, _msg, _serve
    o = _chats(monkeypatch, 128)
    idle = [1] + _msg(1, 300) + [U] + _msg(2, 1500) + [A, T]
    _serve(o, idle)
    busy = [[2 + i] + _msg(50 + i, 2500) + [U] + _msg(60 + i, 300) + [A, T] for i in range(4)]
    for turn in range(6):
        for i in range(4):
            _age(o, 30.0)
            busy[i] = busy[i] + _msg(100 + 10 * turn + i, 400) + [E, U] + _msg(200 + 10 * turn + i, 200) + [A, T]
            _serve(o, busy[i])
    for i in range(10):
        _age(o, 30.0)
        _serve(o, [90 + i] + _msg(300 + i, 2500) + [U] + _msg(400 + i, 300) + [A, T])
    assert _serve(o, idle + _msg(9, 100) + [A, T])[0] == len(idle)


def test_a_steady_stream_of_short_chats_does_not_starve_a_long_one(monkeypatch):
    """A long chat pauses while a short one starts every five seconds, asks a second question and ends. What the
    stream writes is twice the whole tier; the long chat's next turn still resumes at its end."""
    from tests.test_deepseek_v41_prefix import A, E, T, U, _age, _msg, _serve
    o = _chats(monkeypatch, 96)
    long = [1] + _msg(1, 300) + [U] + _msg(2, 30_000) + [A, T]
    _serve(o, long)
    for i in range(120):
        _age(o, 5.0)
        short = [1000 + i] + _msg(300 + i, 1000) + [U] + _msg(700 + i, 300) + [A, T]
        _serve(o, short)
        _age(o, 1.0)
        _serve(o, short + _msg(900 + i, 100) + [E, U] + _msg(1100 + i, 50) + [A, T])
    tier = o.host_tier
    assert tier.counters["spill_bytes"] > 2 * tier.capacity_bytes and tier.counters["evictions"] > 90
    assert not any(k[0][:301] == compact(long[:301]) for k in o.kept)             # its chain left VRAM
    assert _serve(o, long + _msg(9, 100) + [A, T])[0] == len(long)


# ------------------------------------------------------------------------------------------- restarts
def _image(monkeypatch, root, chains):
    """Spill ``chains`` [(rows, seed, base, idle seconds before shutdown)], publish the image and read it back:
    (the old rig, the image's table, table -> a new rig that restores it)."""
    from tests.test_ds41_host_persist import _clocked, _persist, _remembered, _restore, _Rig
    rig = _Rig(monkeypatch, persist=_persist(root))
    clock = _clocked(rig)
    start = clock[0]
    for rows, seed, base, idle in chains:
        clock[0] = start - idle
        rig.spill(_remembered(rig, rig.chain(rows, seed, base=base)))
    clock[0] = start
    assert rig.owner.persist_prefixes(rig.rank.persist)
    meta, state = _restore(monkeypatch, root)
    return rig, meta, lambda table: _Rig(monkeypatch, restored=table, arena=state.slab, target=state.target,
                                         tables=(state.host_layout, state.host_extents))


@pytest.mark.parametrize("reverse", [False, True])
def test_a_restart_finds_the_older_copies_again(monkeypatch, tmp_path, reverse):
    """Three copies of one chat, two of them equal (one principal), reach the image: after the restart the older ones
    go first, whatever order the image lists them in, and another chat's only copy after them."""
    rig, meta, restart = _image(monkeypatch, tmp_path / "kv", [(320, 1, 50_000, 900.0), (400, 2, 1000, 30.0),
                                                               (640, 3, 1000, 30.0), (640, 4, 1000, 20.0)])
    alone, short, equal, newest = (x["hid"] for x in rig.tier.entries)
    assert _hids(rig.tier) == [short, equal, alone, newest]
    if reverse:
        meta["entries"].reverse()
    again = restart(meta).tier
    by_hid = {x["hid"]: x for x in again.entries}
    assert {h: x["superseded"] is not None for h, x in by_hid.items()} == {alone: False, short: True, equal: True,
                                                                           newest: False}
    assert _hids(again) == [short, equal, alone, newest]


def test_a_restart_keeps_each_chats_idle_time(monkeypatch, tmp_path):
    rig, meta, restart = _image(monkeypatch, tmp_path / "kv", [(640, 1, 1000, 5000.0), (320, 2, 50_000, 100.0)])
    idle, recent = (x["hid"] for x in rig.tier.entries)
    tier = restart(meta).tier
    worth = {x["hid"]: tier._worth(x) for x in tier.entries}
    assert worth[idle] == pytest.approx(640 / 5000, rel=0.01) and worth[recent] == pytest.approx(320 / 100, rel=0.06)
    assert _hids(tier) == [idle, recent]


def test_images_of_the_reuse_weighted_order_still_restore(monkeypatch, tmp_path):
    """The image keeps its form: ``value`` (then tokens x reuse x recency, now tokens per idle second) marks a stale
    copy with 0 and is read as nothing else."""
    _rig, meta, restart = _image(monkeypatch, tmp_path / "kv", [(640, 1, 1000, 50.0), (640, 2, 50_000, 10.0)])
    assert set(meta["entries"][0]) == {"hid", "rows", "start", "blocks", "extent", "value", "principal", "whole",
                                       "last_use_ms", "points"}
    assert all(e["value"] > 0 for e in meta["entries"])
    live, stale = (e["hid"] for e in meta["entries"])
    meta["entries"][0]["value"], meta["entries"][1]["value"] = 640 * 17.5, 0.0       # an earlier build's
    tier = restart(meta).tier
    assert {x["hid"]: x["stale"] for x in tier.entries} == {live: False, stale: True}
    assert {e["hid"]: e["value"] > 0 for e in tier.export(1 << 40)[0]["entries"]} == {live: True, stale: False}
