"""Session pins of the kept-point prefix cache (qwen4_exp/cuda/prefix_pins.py) on the Gemma 4 SM70 owner (shared
with DeepSeek-V4.1) against the recording fake engine: pins reorder eviction only, expire, are capped and never
refuse room. No GPU."""

import pytest

from providerone.families.qwen4_exp.cuda.prefix_pins import checked_pins
from test_gemma4_sm70_prefix import SNAP, TOKEN, FakeEngine, Owner, fill, stream


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def owner(budget=10**9, streams=1, keep_slots=2, pin=(30.0, None, 1.0), host=0):
    e = FakeEngine(budget=budget, streams=streams, keep_slots=keep_slots)
    e.prefix_pin = pin
    o = Owner(e, host=host)
    clock = Clock()
    o.prefix_pins.clock = o.prefix_index.clock = clock
    return o, clock


def turn(o, prompt, capacity=2048, session=None, error=None):
    """One request: admit, prefill (keeping its points), finish (pinning its chain)."""
    s = stream(prompt)
    s.session, s.error = session, error
    o.place(s, capacity, True)
    fill(o, s)
    o.retire_slot(s)
    return s


def chain_slots(o):
    return {id(k[1]) for k in o.kept}


def slot_of(o, prompt):
    return next(k[1] for k in o.kept if list(k[0]) == list(prompt[:len(k[0])]) and len(k[0]) > 1000)   # compact ids


CHAIN = 2048 * TOKEN + 2 * SNAP          # a 1,600-token chain: its slot and two snapshots


def test_flags_are_validated():
    assert checked_pins(None, None, None) == (30.0, None, 0.25)
    assert checked_pins(0, 0, 0) == (0.0, 0, 0.0)
    for bad in ((-1, None, None), (float("inf"), None, None), (True, None, None), (None, -1, None),
                (None, 1.5, None), (None, None, 1.5), (None, None, -0.1), (None, None, "x")):
        with pytest.raises(ValueError):
            checked_pins(*bad)


def test_pinned_chain_survives_16_lane_churn_within_ttl_and_unpinned_chains_go_first():
    lanes = 16
    o, clock = owner(budget=lanes * 2048 * TOKEN + 3 * CHAIN, streams=lanes, keep_slots=6, pin=(30.0, 3, 1.0))
    def prompt(i):                                       # the pinned three are shorter: by value they go first
        return [100 + i] * (1600 if i < 3 else 1100)

    for i in range(6):                                   # six idle conversations; the last three keep their pins
        turn(o, prompt(i))
        clock.now += 1 if i != 2 else 31                 # the first three's pins expire (still worth more by value)
    pinned = {id(slot_of(o, prompt(i))) for i in (3, 4, 5)}
    assert o.prefix_pins.slots_of(o) == pinned
    live = []
    for i in range(lanes):                               # sixteen live lanes need the memory three chains hold
        s = stream([900 + i] * 1600)
        o.place(s, 2048, True)
        o.filling.append(s)
        live.append(s)
    assert pinned <= chain_slots(o) and len(chain_slots(o)) == 3
    assert o.prefix_pins.overrides == 0 and o.held <= o.e.budget
    usage = o.prefix_usage()
    assert usage["pinned_slots"] == 3 and usage["pinned_bytes"] == 3 * CHAIN and usage["pin_overrides"] == 0


def test_pin_expires_after_ttl():
    o, clock = owner(budget=2 * CHAIN + 2048 * TOKEN, keep_slots=2, streams=1)
    turn(o, [7] * 2000)                                  # older and longer: worth more than the pinned chain
    clock.now += 31                                      # its own pin expires (expiry 1)
    turn(o, [5] * 1600, session="u1")                    # pinned
    small = id(slot_of(o, [5] * 1600))
    clock.now += 10
    turn(o, [9] * 1600, error=RuntimeError())            # needs a chain's room: the unpinned one goes
    assert small in chain_slots(o) and o.prefix_pins.overrides == 0
    clock.now += 31                                      # past the TTL: dropped lazily, by value again
    assert o.prefix_pins.slots_of(o) == set()
    assert o.prefix_usage()["pin_expired"] == 2


def test_admission_overrides_pins_without_noroom_and_counts():
    o, clock = owner(budget=CHAIN + 2048 * TOKEN, keep_slots=2, streams=1, pin=(30.0, 2, 1.0))
    turn(o, [5] * 1600)
    assert len(o.prefix_pins.slots_of(o)) == 1
    s = stream([9] * 1600)
    o.place(s, 2048, True)                              # only the pinned chain can give room: taken, no NoRoom
    fill(o, s)
    assert o.prefix_pins.overrides == 1 and o.prefix_usage()["pin_overrides"] == 1
    assert o.held <= o.e.budget


def test_slot_cap_drops_the_oldest_pin():
    o, clock = owner(keep_slots=6, pin=(30.0, 2, 1.0))
    for i in range(3):
        turn(o, [10 + i] * 1600)
        clock.now += 1
    assert o.prefix_pins.slots_of(o) == {id(slot_of(o, [11] * 1600)), id(slot_of(o, [12] * 1600))}
    assert o.prefix_usage()["session_pins"] == 3


def test_page_cap_drops_the_oldest_pin():
    budget = 10 * CHAIN
    o, clock = owner(budget=budget, keep_slots=6, pin=(30.0, 4, 1.5 * CHAIN / budget))
    turn(o, [10] * 1600)
    clock.now += 1
    turn(o, [11] * 1600)
    assert o.prefix_pins.slots_of(o) == {id(slot_of(o, [11] * 1600))}
    assert o.prefix_usage()["pinned_bytes"] == CHAIN


def test_slot_cap_drops_the_least_valuable_pin_not_the_oldest():
    o, clock = owner(keep_slots=6, pin=(30.0, 2, 1.0))
    turn(o, [10] * 2600)                                 # oldest, but the longest chain: worth the most
    for i in (11, 12):
        clock.now += 1
        turn(o, [i] * 1100)
    assert o.prefix_pins.slots_of(o) == {id(slot_of(o, [10] * 2600)), id(slot_of(o, [12] * 1100))}


def test_page_cap_keeps_a_large_older_pin_over_a_small_newer_one():
    budget = 10 * CHAIN
    o, clock = owner(budget=budget, keep_slots=6, pin=(30.0, 4, 1.5 * CHAIN / budget))
    turn(o, [10] * 1900)
    clock.now += 1
    turn(o, [11] * 1100)                                 # same pages, fewer tokens: the one that goes
    assert o.prefix_pins.slots_of(o) == {id(slot_of(o, [10] * 1900))}
    assert o.prefix_usage()["pinned_bytes"] == CHAIN


def test_host_only_pins_are_capped_by_the_host_tier_least_valuable_first(monkeypatch):
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o, clock = owner(budget=CHAIN + 2048 * TOKEN, keep_slots=2, streams=1, host=64 << 20, pin=(30.0, 4, 1.0))
    turn(o, [5] * 1600, session="a")                     # pinned, then spilled by the next admission
    clock.now += 1
    turn(o, [7] * 1800, session="b")                     # pinned, longer and newer: worth more
    clock.now += 1
    turn(o, [9] * 1600, error=RuntimeError())            # spills [7]: both pins are host-only now
    tier, pins = o.host_tier, o.prefix_pins
    assert len(tier.entries) == 2 and not pins.slots_of(o)
    small, large = sorted(tier.entries, key=lambda x: x["points"][0][0][0])
    keys = [{o.prefix_index.key(p[0]) for p in entry["points"]} for entry in (small, large)]
    assert 0 < tier.bytes_holding(keys[0]) <= tier.bytes_holding(keys[1])
    assert tier.bytes_holding(keys[0] | keys[1]) == tier.bytes_holding(keys[0]) + tier.bytes_holding(keys[1])
    assert keys[0] | keys[1] <= pins.keys(o)             # within the host tier's fraction: both kept
    pins.fraction = (tier.bytes_holding(keys[1]) + 1) / tier.capacity_bytes
    assert pins.keys(o) == keys[1]                       # over the host cap: the less valuable host-only pin goes
    first, pinned, _value = tier._order(tier.entries)[0]
    assert first is small and not pinned and pins.overrides == 2         # no override for it now


def test_explicit_session_refreshes_and_moves_its_pin():
    o, clock = owner(keep_slots=6, pin=(30.0, 4, 1.0))
    turn(o, [5] * 1600, session="u1")
    first = id(slot_of(o, [5] * 1600))
    clock.now += 20
    turn(o, [5] * 1600 + [6] * 1200, session="u1")     # the next turn resumes its chain in place: refreshed
    assert o.prefix_pins.slots_of(o) == {first}
    clock.now += 20                                      # 40 s after the first pin, 20 after the refresh
    assert o.prefix_pins.slots_of(o) == {first}
    turn(o, [8] * 1600, session="u1")                    # the session moved to another chain: one pin, that one
    assert o.prefix_pins.slots_of(o) == {id(slot_of(o, [8] * 1600))}
    clock.now += 31
    assert o.prefix_pins.slots_of(o) == set() and o.prefix_usage()["pin_expired"] == 1


def test_points_cap_drops_unpinned_points_first():
    o, clock = owner(keep_slots=1, pin=(30.0, 1, 1.0))   # keep: four points
    turn(o, [5] * 1600)                                  # two points, pinned
    clock.now += 1
    o.prefix_pins.pin(o, None)                           # nothing kept in a None slot: no pin, no error
    s = turn(o, [9] * 3100, error=RuntimeError())        # three more points: one goes past keep, not a pinned one
    assert s.error is not None and len(o.kept) == 4
    assert sum(1 for k in o.kept if k[0][0] == 5) == 2 and o.prefix_pins.overrides == 0


def test_host_tier_evicts_a_pinned_entry_last(monkeypatch):
    from providerone.families.gemma4.sm70 import prefix_host
    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)
    o, clock = owner(budget=CHAIN + 2048 * TOKEN, keep_slots=2, streams=1, host=64 << 20)
    turn(o, [5] * 1600)                                  # pinned, then spilled by the next admission (override)
    turn(o, [7] * 1800, error=RuntimeError())            # unpinned, longer: more valuable by the host's value
    turn(o, [9] * 1600, error=RuntimeError())            # spills [7]
    tier = o.host_tier
    assert len(tier.entries) == 2
    pinned, other = sorted(tier.entries, key=lambda x: x["points"][0][0][0] != 5)
    assert tier._value(pinned) < tier._value(other)      # by value alone the pinned entry would go first
    order = tier._order(tier.entries)
    assert [(x is other, held) for x, held, _value in order] == [(True, False), (False, True)]
    assert o.prefix_pins.overrides == 1
    clock.now += 31
    assert tier._order(tier.entries)[0][0] is pinned     # expired: value order again
    assert tier._evict(tier.blocks, order) == 0 and tier.entries == []    # evicting the pinned entry: an override
    assert o.prefix_pins.overrides == 2


def test_pins_never_change_which_point_a_prompt_resumes():
    def run(pin):
        o, clock = owner(keep_slots=4, pin=pin)
        picks = []
        for prompt, session in (([1] * 2600, "a"), ([2] * 1800, None), ([1] * 2600 + [3] * 900, "a"),
                                ([2] * 1800 + [4] * 1500, None), ([1] * 2600, "b"), ([2] * 1800, None)):
            s = turn(o, prompt, session=session)
            clock.now += 1
            picks.append((s.cached, s.slot))
        return picks, o.e.ops

    on, off = run((30.0, None, 1.0)), run((0.0, None, 1.0))
    assert on == off


@pytest.mark.parametrize("fields, headers, expected", [
    ({}, {}, None),
    ({"user": "alice"}, {}, "alice"),                    # OpenAI's end-user id
    ({"user": "alice"}, {"X-Session-Id": "s-1"}, "s-1"),  # the header wins
    ({}, {"X-Session-Id": "s-2"}, "s-2"),
    ({"user": ""}, {}, None),
])
def test_the_session_id_reaches_the_engine(tmp_path, fields, headers, expected):
    import http.client
    import json

    pytest.importorskip("jinja2")
    from tests.test_cuda_admission import http_server
    from tests.test_cuda_server_errors import HI, app_for

    class Engine:
        eos = (0,)
        concurrent = True

        def __init__(self):
            self.calls = []

        def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, session=None):
            self.calls.append(session)
            on_tokens([self.eos[0]])
            return {}

    app = app_for(tmp_path)
    app.engine = Engine()
    with http_server(app) as port:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            connection.request("POST", "/v1/chat/completions",
                               json.dumps({"model": "fake-cuda", "messages": HI, "max_tokens": 4, **fields}),
                               {"Content-Type": "application/json", **headers})
            assert connection.getresponse().status == 200
        finally:
            connection.close()
    assert app.engine.calls == [expected]


@pytest.mark.parametrize("model_type, tp, pin, error", [
    ("deepseek_v41", 8, {"prefix_pin_ttl": 10.0, "prefix_pin_slots": 3, "prefix_pin_fraction": 0.5}, None),
    ("gemma4", 8, {"prefix_pin_ttl": 0.0}, None),
    ("gemma4", 8, {"prefix_pin_fraction": 2.0}, "prefix-pin-fraction"),
    ("deepseek_v41", 8, {"prefix_pin_slots": -1}, "prefix-pin-slots"),
    ("qwen4_exp", 8, {"prefix_pin_ttl": 10.0}, "eight V100s"),
    ("gemma4", 1, {"prefix_pin_ttl": 10.0}, "eight V100s"),
])
def test_serve_options_validate_the_pin_flags(tmp_path, model_type, tp, pin, error):
    from types import SimpleNamespace

    from providerone.serve_options import check

    family = SimpleNamespace(title="Test family", model_type=model_type,
                             package=SimpleNamespace(cuda_engine=lambda *a, **k: None, CUDA_TP8=True))
    args = SimpleNamespace(model=str(tmp_path), tp=tp, master="127.0.0.1", **pin)
    if error is None:
        check(args, family)
    else:
        with pytest.raises(ValueError, match=error):
            check(args, family)


def test_a_pinned_point_is_its_slots_own_not_an_equal_point_elsewhere():
    from types import SimpleNamespace
    from providerone.families.qwen4_exp.cuda.prefix_pins import Pins
    a, b = object(), object()
    root_a, root_b = [1] * 8, [1] * 8                     # equal keys, different slots
    o = SimpleNamespace(kept=[(root_a, a, {}, None), (root_b, b, {}, None)], e=SimpleNamespace(budget=1),
                        prefix_index=SimpleNamespace(key=tuple), _chain_bytes=lambda st: 0)
    pins = Pins(ttl=30.0, slots=2, fraction=1.0, clock=lambda: 0.0)
    pins.pin(o, a)
    assert pins.points() == {(id(a), id(root_a))}
    assert tuple(root_b) in pins.keys(o)                  # host entries still match by key (a spilled chain)
