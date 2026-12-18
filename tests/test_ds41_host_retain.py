"""Host-tier idle retention (``--prefix-host-retain``/``--prefix-host-retain-tokens``; gemma4 sm70 prefix_host, DeepSeek-V4.1's tier).

Production 2026-12-02/03 (ow-ai-01): with several concurrent 100K-900K-token agent sessions, an idle 540K-token
conversation lost its only host copy after 12-15 idle minutes, twice (``prompt=539678 cached=0``,
``prompt=548744 cached=0``): busier chains' partial spills outvalued it. A conversation's newest whole copy is now
retained for the window: evicted only after every unretained entry, the longest-idle first."""

import pytest

from tests.test_ds41_prefix_regressions import _bare_tier

torch = pytest.importorskip("torch")


def _retaining(monkeypatch, blocks=8, retain=3600.0):
    rig, tier, bare = _bare_tier(monkeypatch, blocks=blocks)
    clock = [1000.0]
    rig.owner.prefix_index.clock = lambda: clock[0]
    tier.retain, tier.retain_tokens = retain, 10000

    def entry(start, value, *, rows=20000, touched=None, principal=None, ids=None, **kw):
        e = bare(start, value, **kw)
        e.update(rows=rows, principal=principal, touched=clock[0] if touched is None else touched,
                 superseded=False, points=[] if ids is None else [(ids, {})])
        return e
    return rig, tier, entry, clock


def test_a_retained_conversation_outlives_cheaper_unretained_entries(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=6)
    idle = entry(0, 1.0)                                  # the idle conversation: lowest value, retained
    cheap = entry(2, 2.0, rows=100)                       # too short to retain
    entry(4, 3.0)
    clock[0] += 1800.0
    assert tier._place(2) == 2 and idle in tier.entries and cheap not in tier.entries
    assert tier.retain_evictions == 0


def test_a_full_tier_of_retained_conversations_drops_the_longest_idle(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=4)
    older = entry(0, 9.0, touched=clock[0] - 600.0)
    newer = entry(2, 1.0)
    tier._whole, tier._incoming_tokens = True, 50000      # a retainable conversation spilling
    assert tier._place(2) == 0 and older not in tier.entries and newer in tier.entries
    assert tier.retain_evictions == 1


def test_a_short_spill_never_displaces_a_retained_conversation(monkeypatch):
    _rig, tier, entry, _clock = _retaining(monkeypatch, blocks=4)
    a, b = entry(0, 1.0), entry(2, 2.0)
    tier._whole, tier._incoming_tokens = True, 9999       # below retain_tokens: skipped, nothing evicted
    assert tier._place(2) is None and tier.entries == [a, b]
    assert tier.retain_evictions == 0 and tier.retain_skipped == 1


def test_retention_expires_and_value_order_returns(monkeypatch):
    _rig, tier, entry, clock = _retaining(monkeypatch, blocks=4)
    a = entry(0, 1.0)
    b = entry(2, 5.0, touched=clock[0] + 3000.0)
    clock[0] += 3601.0                                     # a's window ended; b is still retained
    assert tier._place(2) == 0 and a not in tier.entries and b in tier.entries
    assert tier.retain_evictions == 0


def test_a_partial_spill_never_displaces_a_retained_entry(monkeypatch):
    _rig, tier, entry, _clock = _retaining(monkeypatch, blocks=4)
    keep = entry(0, 1.0)
    entry(2, 2.0, touched=-5000.0)                         # long idle: not retained, worth less than the spill
    tier._whole, tier._incoming = False, 10.0
    assert tier._place(2) == 2 and keep in tier.entries
    tier.taken[2:4] = bytes([1, 1])
    assert tier._place(2) is None and keep in tier.entries     # only the retained entry is left: the spill skips


def test_off_by_default_keeps_value_order(monkeypatch):
    _rig, tier, entry, _clock = _retaining(monkeypatch, blocks=4, retain=0.0)
    a = entry(0, 1.0)
    entry(2, 5.0)
    assert tier._place(2) == 0 and a not in tier.entries
    assert "retained" not in tier.record()


def test_stale_partial_superseded_and_short_entries_are_not_retained(monkeypatch):
    rig, tier, entry, clock = _retaining(monkeypatch, blocks=8)
    now = clock[0]
    assert tier._retained(entry(0, 1.0), now)
    assert not tier._retained(entry(2, 1.0, rows=9999), now)
    stale = entry(4, 1.0)
    stale["stale"] = True
    assert not tier._retained(stale, now)
    longer = [7] * 3
    rig.owner.kept.append((longer, rig, {}, None))
    assert not tier._retained(entry(6, 1.0, whole=False, above=(rig, (longer,))), now)   # its end is in VRAM


def test_a_newer_copy_supersedes_only_its_own_conversations_older_copies(monkeypatch):
    _rig, tier, entry, _clock = _retaining(monkeypatch, blocks=10)
    chain = list(range(50000))
    old = entry(0, 1.0, ids=chain[:30000])
    other_principal = entry(2, 1.0, ids=chain[:20000], principal="b")
    fork = entry(4, 1.0, ids=chain[:25000] + [-1] * 5000)
    longer = entry(6, 1.0, ids=chain + [1])               # longer than the new copy: not a prefix
    new = entry(8, 1.0, ids=chain)
    tier._supersede(new)
    assert old["superseded"] and not other_principal["superseded"]
    assert not fork["superseded"] and not longer["superseded"] and not new["superseded"]
    assert [x["hid"] for x in tier.entries if tier._retained(x, _clock[0])] == [2, 4, 6, 8]


def test_spills_touch_supersede_and_report(monkeypatch):
    """Through the real spill path: each spill is touched and supersedes its chain's older copy; /stats reports
    the retained set (shared extents once)."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    from tests.test_ds41_host_persist import _Rig
    rig = _Rig(monkeypatch, cap=32 << 20, chunk=8 << 20)
    clock = [50.0]
    rig.owner.prefix_index.clock = lambda: clock[0]
    rig.tier.retain, rig.tier.retain_tokens = 600.0, 1
    slot = rig.chain(640, 1)
    rig.spill(slot, [rig.owner.kept[-2]])                 # the half point, while the end stays in VRAM: partial
    first = rig.tier.entries[-1]
    assert first["touched"] == 50.0 and not first["superseded"]
    clock[0] = 60.0
    rig.spill(slot)                                        # the whole chain
    last = rig.tier.entries[-1]
    assert first["superseded"] and last["touched"] == 60.0
    record = rig.tier.record()
    assert record["retain_seconds"] == 600.0 and record["retained"] == 1 and record["retained_bytes_per_rank"] > 0
    clock[0] = 700.0
    assert rig.tier.record()["retained"] == 0


@pytest.mark.parametrize("model_type, tp, fields, error", [
    ("deepseek_v41", 8, {"prefix_host_retain": 10800.0}, None),
    ("deepseek_v41", 8, {"prefix_host_retain": 0.0}, None),
    ("deepseek_v41", 8, {"prefix_host_retain": 7200.0, "prefix_host_retain_tokens": 25000}, None),
    ("deepseek_v41", 8, {"prefix_host_retain": 7200.0, "prefix_host_retain_tokens": 0}, "retain-tokens"),
    ("deepseek_v41", 8, {"prefix_host_retain": -1.0}, "prefix-host-retain"),
    ("deepseek_v41", 8, {"prefix_host_retain": 60.0, "prefix_host_bytes": 0}, "host prefix tier"),
    ("gemma4", 8, {"prefix_host_retain": 60.0}, "DeepSeek-V4.1"),
    ("deepseek_v41", 1, {"prefix_host_retain": 60.0}, "DeepSeek-V4.1"),
])
def test_serve_options_validate_the_retain_flag(tmp_path, model_type, tp, fields, error):
    from types import SimpleNamespace

    from tensorfold.serve_options import check

    family = SimpleNamespace(title="Test family", model_type=model_type,
                             package=SimpleNamespace(cuda_engine=lambda *a, **k: None, CUDA_TP8=True))
    args = SimpleNamespace(model=str(tmp_path), tp=tp, master="127.0.0.1", **fields)
    if error is None:
        check(args, family, "cuda")
    else:
        with pytest.raises(ValueError, match=error):
            check(args, family, "cuda")


def test_checked_retain():
    from tensorfold.families.gemma4.sm70.prefix_host import checked_retain
    assert checked_retain(None) == (0.0, 25000) and checked_retain(10800, 30000) == (10800.0, 30000)
    for bad in (True, -1, float("inf"), "3h"):
        with pytest.raises(ValueError):
            checked_retain(bad)
    for bad in (0, -5, 1.5, True):
        with pytest.raises(ValueError):
            checked_retain(60, bad)


@pytest.mark.parametrize("retain", [0.0, 3600.0])
def test_an_idle_conversation_survives_busier_longer_chains(monkeypatch, retain):
    """The production pattern end to end: an idle conversation's chain leaves VRAM while four longer sessions keep
    taking turns (their chains spill, partially and whole, every turn) and ten one-shot sessions pass through. The
    tier has room for every conversation, yet by value alone (tokens x decayed recency) the idle chain is displaced
    and its next turn goes cold; retained, it resumes from host RAM."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    from tests.test_deepseek_v41_prefix import A, E, T, U, _age, _host_owner, _msg, _serve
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
