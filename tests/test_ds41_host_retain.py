"""Host-tier idle retention (``--prefix-host-retain``/``--prefix-host-retain-tokens``; DeepSeek-V4.1's
``cuda.prefix.HostTier``), after kered59's PR #86.

kered59's production 2026-12-02/03 (V100_HOST): with several concurrent 100K-900K-token agent sessions, an idle
540K-token conversation lost its only host copy after 12-15 idle minutes, twice (``prompt=539678 cached=0``,
``prompt=548744 cached=0``): busier chains' spills outvalued it. A conversation's newest whole copy used within the
window is now evicted only after every unretained entry, the least recently used first. Recency is the prefix index's
last use of the entry's longest point (the one the tier's values and the persisted image read), not the time the copy
was spilled; it survives a restart through the image's ``last_use_ms``."""

from types import SimpleNamespace

import pytest
from providerone.families.deepseek_v4.cuda import prefix
from providerone.families.qwen4_exp.cuda.prefix_index import compact

from tests.test_ds41_prefix_regressions import _bare_tier

torch = pytest.importorskip("torch")

MIB = 1 << 20


def _retaining(monkeypatch, blocks=8, retain=3600.0):
    """A bare tier (``_place`` decisions over table rows) whose entries' longest points have index nodes."""
    rig, tier, bare = _bare_tier(monkeypatch, blocks=blocks)
    clock = [10_000.0]
    index = rig.owner.prefix_index
    index.clock = lambda: clock[0]
    tier.retain, tier.retain_tokens = retain, 10000

    def entry(start, value, *, tokens=20000, used=None, principal=None, ids=None, **kw):
        e = bare(start, value, **kw)
        ids = compact([start * 1_000_000 + i for i in range(tokens)]) if ids is None else ids
        e.update(principal=principal, points=[(ids, {})])
        if used is not False:                              # False: no node (never used: unknown)
            index.node(ids).last = clock[0] if used is None else used
        tier._enter(e)                                     # as a spill does
        return e
    return rig, tier, entry, clock


def test_a_retained_conversation_outlives_cheaper_unretained_entries(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=6)
    idle = entry(0, 1.0)                                  # the idle conversation: lowest value, retained
    cheap = entry(2, 2.0, tokens=100)                     # too short to retain
    entry(4, 3.0)
    clock[0] += 1800.0
    assert tier._place(2) == 2 and idle in tier.entries and cheap not in tier.entries
    assert tier.retain_evictions == 0


def test_a_full_tier_of_retained_conversations_drops_the_least_recently_used(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=4)
    older = entry(0, 9.0, used=clock[0] - 600.0)
    newer = entry(2, 1.0)
    tier._whole, tier._incoming_retained = True, True     # a retainable conversation spilling
    assert tier._place(2) == 0 and older not in tier.entries and newer in tier.entries
    assert tier.retain_evictions == 1


def test_a_spill_that_would_not_be_retained_never_displaces_a_retained_conversation(monkeypatch):
    _rig, tier, entry, _clock = _retaining(monkeypatch, blocks=4)
    a, b = entry(0, 1.0), entry(2, 2.0)
    tier._whole, tier._incoming_retained = True, False    # short, idle or held by another copy: skipped
    assert tier._place(2) is None and tier.entries == [a, b] and tier._held_back
    assert tier.retain_evictions == 0


def test_retention_expires_and_value_order_returns(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=4)
    a = entry(0, 5.0)                                     # more valuable, but its window ends first
    b = entry(2, 1.0, used=clock[0] + 3000.0)
    clock[0] += 3601.0                                    # a's window ended; b is still retained
    assert tier._place(2) == 0 and a not in tier.entries and b in tier.entries
    assert tier.retain_evictions == 0


def test_a_partial_spill_never_displaces_a_retained_entry(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=4)
    keep = entry(0, 1.0)
    entry(2, 2.0, used=clock[0] - 5000.0)                 # long idle: not retained, worth less than the spill
    tier._whole, tier._incoming = False, 10.0
    assert tier._place(2) == 2 and keep in tier.entries
    tier.taken[2:4] = bytes([1, 1])
    assert tier._place(2) is None and keep in tier.entries     # only the retained entry is left: the spill skips


def test_a_spill_skipped_after_it_evicted_the_last_entry_leaves_the_older_ones_marks(monkeypatch):
    """A partial spill evicts the cheap last entry, still finds no room beside the retained conversation and is skipped:
    the conversation, now the table's last entry, was marked partial with the skipped spill's points, no longer
    retained and the first to be evicted."""
    from tests.test_ds41_host_persist import _remembered
    rig, tier, entry, clock = _retaining(monkeypatch, blocks=4)
    slot = _remembered(rig, rig.chain(640, 1, base=50_000_000))
    keep = entry(0, 1.0, above=("its slot", ()))
    entry(2, 0.0, used=clock[0] - 5000.0)                 # long idle: worth less than the spill
    monkeypatch.setattr(tier, "_rows_bytes", lambda first, rows: 3 * prefix.BLOCK_BYTES)
    tier.spill([k for k in rig.owner.kept if k[1] is slot][:1], None)     # its chain's end stays in VRAM
    assert tier.entries == [keep] and tier.counters["spill_skipped"] == 1 and not tier.counters["spills"]
    assert keep["whole"] and keep["above"] == ("its slot", ()) and tier._retained(keep, clock[0])


def test_off_by_default_keeps_value_order_and_stats(monkeypatch):
    _rig, tier, entry, _clock = _retaining(monkeypatch, blocks=4, retain=0.0)
    a = entry(0, 1.0)
    entry(2, 5.0)
    assert tier._place(2) == 0 and a not in tier.entries
    assert not any(key.startswith("retain") for key in tier.record())


def test_stale_partial_superseded_short_and_unknown_entries_are_not_retained(monkeypatch):
    rig, tier, entry, clock = _retaining(monkeypatch, blocks=12)
    now = clock[0]
    assert tier._retained(entry(0, 1.0), now)
    assert not tier._retained(entry(2, 1.0, tokens=9999), now)
    stale = entry(4, 1.0)
    stale["stale"] = True
    assert not tier._retained(stale, now)
    longer = [7] * 3
    rig.owner.kept.append((longer, rig, {}, None))
    assert not tier._retained(entry(6, 1.0, whole=False, above=(rig, (longer,))), now)   # its end is in VRAM
    superseded = entry(8, 1.0)
    superseded["superseded"] = stale
    assert not tier._retained(superseded, now)
    assert not tier._retained(entry(10, 1.0, used=False), now)       # no index node: last use unknown (-inf)


def test_a_newer_copy_supersedes_only_its_own_conversations_older_copies(monkeypatch):
    """``_holds``: a shorter or equal earlier copy of the same principal's chain, never a fork, a longer chain or
    another principal's; of two equal copies exactly the later one stays (never both ways)."""
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=12)
    chain = compact(list(range(50000)))
    old = entry(0, 1.0, ids=chain[:30000])
    other_principal = entry(2, 1.0, ids=chain[:20000], principal="b")
    fork = entry(4, 1.0, ids=compact(list(chain[:25000]) + [-1] * 5000))
    longer = entry(6, 1.0, ids=compact(list(chain) + [1]))   # longer than the new copy: holds it
    equal = entry(8, 1.0, ids=chain[:30000])
    new = entry(10, 1.0, ids=chain)
    assert old["superseded"] is not None and equal["superseded"] is not None and new["superseded"] is longer
    assert other_principal["superseded"] is None and fork["superseded"] is None and longer["superseded"] is None
    assert [x["hid"] for x in tier.entries if tier._retained(x, clock[0])] == [2, 4, 6]


def test_an_evicted_newest_copy_unsupersedes_the_copy_it_held(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=8)
    chain = compact(list(range(40000)))
    old = entry(0, 1.0, ids=chain[:30000])
    other = entry(2, 1.0, ids=chain[:35000])
    new = entry(4, 1.0, ids=chain)
    assert old["superseded"] is other and other["superseded"] is new
    tier._drop(new)
    assert old["superseded"] is other and other["superseded"] is None and tier._retained(other, clock[0])
    tier._drop(other)
    assert old["superseded"] is None and tier._retained(old, clock[0])


# ------------------------------------------------------------------------------------------- the real spill path
def _rig(monkeypatch, retain=600.0, tokens=1, **kw):
    from tests.test_deepseek_v41_prefix import _Engine
    from tests.test_ds41_host_persist import _clocked, _Rig
    monkeypatch.setattr(_Engine, "prefix_host_retain", (retain, tokens), raising=False)   # the engine's flags
    rig = _Rig(monkeypatch, **kw)
    return rig, _clocked(rig)


def _longest(entry):
    return max((ids for ids, _meta in entry["points"]), key=len)


def test_spills_supersede_their_older_copies_and_report(monkeypatch):
    """Each spill supersedes its chain's older copies; /stats reports the retained set (shared extents once) only
    while retention is on."""
    from tests.test_ds41_host_persist import _remembered
    rig, clock = _rig(monkeypatch, cap=32 * MIB, chunk=8 * MIB)
    slot = _remembered(rig, rig.chain(640, 1))
    rig.spill(slot, [rig.owner.kept[-2]])                 # the half point, while the end stays in VRAM: partial
    first = rig.tier.entries[-1]
    assert first["superseded"] is None and not rig.tier._retained(first, clock[0])
    clock[0] += 10
    rig.spill(slot)                                       # the whole chain
    last = rig.tier.entries[-1]
    assert first["superseded"] is last and last["superseded"] is None
    record = rig.tier.record()
    assert record["retain_seconds"] == 600.0 and record["retain_tokens"] == 1 and record["retained"] == 1
    assert record["retained_bytes_per_rank"] > 0 and record["retained_tokens"] == len(_longest(last))
    assert record["retained_oldest_idle_s"] == 10.0
    clock[0] += 600
    assert rig.tier.record()["retained"] == 0


def test_retention_reads_the_index_last_use_not_the_spill_time(monkeypatch):
    """A copy spilled long after its conversation's last use is idle; a copy spilled long ago whose conversation is
    still used (a VRAM resume through its point: ``PrefixIndex.hit``) is not."""
    from tests.test_ds41_host_persist import _remembered
    rig, clock = _rig(monkeypatch, retain=3600.0)
    slot = _remembered(rig, rig.chain(640, 1))            # used now
    clock[0] += 5000
    rig.spill(slot)                                       # spilled 5000 s after its last use
    entry = rig.tier.entries[-1]
    assert not rig.tier._retained(entry, clock[0])
    rig.owner.prefix_index.hit(_longest(entry))           # used again
    clock[0] += 3000
    assert rig.tier._retained(entry, clock[0]) and rig.tier.record()["retained"] == 1
    clock[0] += 601
    assert not rig.tier._retained(entry, clock[0])


def test_only_a_spill_that_would_be_retained_may_displace_one(monkeypatch):
    """``_incoming_retained`` reads what ``_retained`` will: whole, long enough, recently used, held by no entry."""
    from providerone.families.gemma4.sm70 import prefix_host

    from tests.test_ds41_host_persist import _remembered
    rig, clock = _rig(monkeypatch, retain=3600.0, tokens=600)
    rig.spill(_remembered(rig, rig.chain(700, 5, base=20000)))                         # a longer copy is held
    seen = []
    monkeypatch.setattr(prefix_host.HostTier, "spill", lambda tier, points, principal: seen.append(
        tier._incoming_retained))
    tier = rig.tier

    def spill(slot, points=None):
        o = rig.owner
        tier.spill([k for k in o.kept if k[1] is slot] if points is None else points, None)
        o.kept = [k for k in o.kept if k[1] is not slot]                                # (the slot is free again)
        o._sweep()
        o._release(slot)
        o.free.append(slot)
        return seen.pop()

    assert spill(_remembered(rig, rig.chain(640, 1, base=1000)))                       # whole, long, used now
    assert not spill(_remembered(rig, rig.chain(320, 2, base=5000)))                   # shorter than 600 tokens
    held = _remembered(rig, rig.chain(640, 3, base=9000))
    assert not spill(held, [k for k in rig.owner.kept if k[1] is held][:1])            # partial: the end stays
    idle = _remembered(rig, rig.chain(640, 4, base=13000))
    clock[0] += 3600
    assert not spill(idle)                                                              # last used 3600 s ago
    assert not tier._incoming_retained                                                  # reset after each spill
    clock[0] -= 3600
    assert not spill(_remembered(rig, rig.chain(640, 6, base=20000)))                  # a prefix of the held copy


def test_a_skipped_spill_counts_once_when_retained_entries_were_spared(monkeypatch):
    from tests.test_ds41_host_persist import _remembered
    rig, clock = _rig(monkeypatch, retain=3600.0, tokens=600, cap=16 * MIB, chunk=16 * MIB)
    base = 0
    while not rig.tier.counters["evictions"]:              # fill the tier with retained conversations
        base += 10_000
        rig.spill(_remembered(rig, rig.chain(640, base // 1000, base=base)))
    retained = [x for x in rig.tier.entries if rig.tier._retained(x, clock[0])]
    assert retained and rig.tier.retain_evictions == rig.tier.counters["evictions"]
    skipped, evictions = rig.tier.counters["spill_skipped"], rig.tier.counters["evictions"]
    held = list(rig.tier.entries)
    rig.spill(_remembered(rig, rig.chain(320, 999, base=900_000)))                      # too short to be retained
    assert rig.tier.entries == held and rig.tier.counters["evictions"] == evictions
    assert rig.tier.counters["spill_skipped"] == skipped + 1 and rig.tier.retain_skipped == 1


# ------------------------------------------------------------------------------------------- restarts
def _image(monkeypatch, root, chains, retain):
    """Spill ``chains`` [(rows, seed, base, idle seconds before shutdown)] into a retaining tier, publish its image
    and restore it into a new rig whose tier retains ``retain`` seconds: (old rig, new rig)."""
    from tests.test_deepseek_v41_prefix import _Engine
    from tests.test_ds41_host_persist import _persist, _remembered, _restore, _Rig
    rig, clock = _rig(monkeypatch, retain=retain, persist=_persist(root))
    start = clock[0]
    for rows, seed, base, idle in chains:
        clock[0] = start - idle
        rig.spill(_remembered(rig, rig.chain(rows, seed, base=base)))
    clock[0] = start
    assert rig.owner.persist_prefixes(rig.rank.persist)
    meta, state = _restore(monkeypatch, root)
    monkeypatch.setattr(_Engine, "prefix_host_retain", (retain, 1), raising=False)
    return rig, meta, lambda table: _Rig(monkeypatch, restored=table, arena=state.slab, target=state.target,
                                         tables=(state.host_layout, state.host_extents))


@pytest.mark.parametrize("reverse", [False, True])
def test_a_restart_keeps_exactly_the_newest_of_equal_copies(monkeypatch, tmp_path, reverse):
    """Two copies of one conversation (equal longest points, one principal) both reach the image: after the restart
    exactly the later spilled one (higher id) is retained, whatever order the image lists them in."""
    rig, meta, restart = _image(monkeypatch, tmp_path / "kv", [(640, 1, 1000, 30.0), (640, 2, 1000, 20.0)], 3600.0)
    first, second = rig.tier.entries
    assert first["superseded"] is second and second["superseded"] is None             # (at runtime)
    if reverse:
        meta["entries"].reverse()
    again = restart(meta).tier
    by_hid = {x["hid"]: x for x in again.entries}
    assert by_hid[first["hid"]]["superseded"] is by_hid[second["hid"]]
    assert by_hid[second["hid"]]["superseded"] is None
    assert again.record()["retained"] == 1


def test_a_restart_keeps_each_conversations_idle_time(monkeypatch, tmp_path):
    """Retention after a restart reads the last use the image recorded: a conversation idle past the window before
    the shutdown is not retained again for a whole window."""
    rig, meta, restart = _image(monkeypatch, tmp_path / "kv", [(640, 1, 1000, 5000.0), (640, 2, 50_000, 100.0)],
                                3600.0)
    idle, recent = (x["hid"] for x in rig.tier.entries)
    tier = restart(meta).tier
    now = tier._now()
    assert [x["hid"] for x in tier.entries if tier._retained(x, now)] == [recent]
    assert tier.record()["retained_oldest_idle_s"] == pytest.approx(100.0, abs=5.0)
    assert idle in {x["hid"] for x in tier.entries}


@pytest.mark.parametrize("retain", [0.0, 3600.0])
def test_an_idle_conversation_survives_busier_longer_chains(monkeypatch, retain):
    """The production pattern end to end: an idle conversation's chain leaves VRAM while four longer sessions keep
    taking turns (their chains spill, partially and whole, every turn) and ten one-shot sessions pass through. The
    tier has room for every conversation, yet by value alone (tokens x decayed recency) the idle chain is displaced
    and its next turn goes cold; retained, it resumes from host RAM."""
    from providerone.families.gemma4.sm70 import prefix_host

    from tests.test_deepseek_v41_prefix import (
        A,
        E,
        T,
        U,
        _age,
        _host_owner,
        _msg,
        _serve,
    )
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o = _host_owner(128)
    o.host_tier.retain, o.host_tier.retain_tokens = retain, 1         # toy-sized conversations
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
    cached, _s = _serve(o, idle + _msg(9, 100) + [A, T])
    if retain:
        assert cached == len(idle) and o.host_tier.retain_evictions == 0
    else:
        assert cached < len(idle)                          # the production miss (``cached=0``)


# ------------------------------------------------------------------------------------------- options
@pytest.mark.parametrize("model_type, tp, fields, error", [
    ("deepseek_v41", 8, {"prefix_host_retain": 10800.0}, None),
    ("deepseek_v41", 8, {"prefix_host_retain": 0.0}, None),
    ("deepseek_v41", 8, {"prefix_host_retain": 0.0, "prefix_host_bytes": 0}, None),
    ("deepseek_v41", 8, {"prefix_host_retain": 7200.0, "prefix_host_retain_tokens": 25000}, None),
    ("deepseek_v41", 8, {"prefix_host_retain": 7200.0, "prefix_host_retain_tokens": 0}, "retain-tokens"),
    ("deepseek_v41", 8, {"prefix_host_retain": -1.0}, "prefix-host-retain"),
    ("deepseek_v41", 8, {"prefix_host_retain": float("nan")}, "prefix-host-retain"),
    ("deepseek_v41", 8, {"prefix_host_retain": 60.0, "prefix_host_bytes": 0}, "host prefix tier"),
    ("gemma4", 8, {"prefix_host_retain": 60.0}, "DeepSeek-V4.1"),
    ("gemma4", 8, {"prefix_host_retain_tokens": 1000}, "DeepSeek-V4.1"),
    ("deepseek_v41", 1, {"prefix_host_retain": 60.0}, "DeepSeek-V4.1"),
])
def test_serve_options_validate_the_retain_flags(tmp_path, model_type, tp, fields, error):
    from providerone.serve_options import check

    family = SimpleNamespace(title="Test family", model_type=model_type,
                             package=SimpleNamespace(cuda_engine=lambda *a, **k: None, CUDA_TP8=True))
    args = SimpleNamespace(model=str(tmp_path), tp=tp, master="127.0.0.1", **fields)
    if error is None:
        check(args, family, "cuda")
    else:
        with pytest.raises(ValueError, match=error):
            check(args, family, "cuda")


def test_checked_retain():
    from providerone.families.deepseek_v4 import checked_retain
    assert checked_retain(None) == (0.0, 25000) and checked_retain(10800, 30000) == (10800.0, 30000)
    for bad in (True, -1, float("inf"), float("nan"), "3h"):
        with pytest.raises(ValueError):
            checked_retain(bad)
    for bad in (0, -5, 1.5, True):
        with pytest.raises(ValueError):
            checked_retain(60, bad)


def test_the_flags_reach_the_engine(monkeypatch, tmp_path):
    from providerone import cli
    from providerone.cuda import precision, prompt_precision
    from providerone.families.deepseek_v4.cuda.engine import DS41Engine

    class Reached(Exception):
        pass

    seen = {}

    def factory(_directory, **kwargs):
        seen.update(kwargs)
        raise Reached

    args = cli.build_parser().parse_args([
        "serve", str(tmp_path), "--backend", "cuda", "--tp", "8", "--master", "127.0.0.1", "--no-drafts",
        "--prefix-host-retain", "10800", "--prefix-host-retain-tokens", "30000"])
    family = SimpleNamespace(title="Fixture", model_type="deepseek_v41", package=SimpleNamespace(cuda_engine=factory))
    monkeypatch.setattr(cli, "_sampling_defaults", lambda *a: None)
    monkeypatch.setattr(cli, "_reply_tokens", lambda *a: 1)
    monkeypatch.setattr(precision, "set_mode", lambda *a, **k: None)
    monkeypatch.setattr(prompt_precision, "set_fp8", lambda *a: None)
    with pytest.raises(Reached):
        cli._serve_cuda(args, family, tmp_path)
    assert seen["prefix_host_retain"] == 10800.0 and seen["prefix_host_retain_tokens"] == 30000

    monkeypatch.setattr(DS41Engine, "_initialize", lambda self, path, **options: None)
    engine = DS41Engine(tmp_path, rank=0, tp=8, prefix_host_retain=600, prefix_host_retain_tokens=1000)
    assert engine.prefix_host_retain == (600.0, 1000)
    assert DS41Engine(tmp_path, rank=0, tp=8).prefix_host_retain == (0.0, 25000)
    with pytest.raises(ValueError, match="retain-tokens"):
        DS41Engine(tmp_path, rank=0, tp=8, prefix_host_retain_tokens=0)
