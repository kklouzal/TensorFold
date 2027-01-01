"""Pages for replies that grow (``reply_pages``): the rule alone, then the real Decoder and prefix owner over a modelled GPU
with a small pool, with and without a host tier, in adverse orders and random traffic, and behind the real Scheduler. What must
hold: no reply fails for pages, none writes past its pages, no request waits for ever, and where pages are plenty nothing
changes."""

import random
import threading
from collections import deque
from types import SimpleNamespace

import pytest

from providerone.cuda.memory_gate import NoRoom
from providerone.cuda.streams import Stream
from providerone.families.deepseek_v4.cuda.reply_pages import REPLY_STEP, spare

torch = pytest.importorskip("torch")

PAGE, SNAP = 64, 3          # tokens of a page; pages of a snapshot


# ------------------------------------------------------------------------------------------------ the rule alone
def _safe(budget, live):
    """(1): each request can finish once the older ones have. ``live``: [claim, slot, snapshots], oldest first."""
    free = budget - sum(slot + snaps for _, slot, snaps in live)
    assert free >= 0
    for claim, slot, snaps in live:
        if claim - slot > free:
            return False
        free += slot + snaps
    return True


@pytest.mark.parametrize("seed", range(20))
def test_the_rule_keeps_every_request_able_to_finish_in_any_order(seed):
    """A bank that grants whatever the rule allows, asked in random order by requests that want all they can get."""
    rng = random.Random(seed)
    budget, step = rng.randrange(20, 400), rng.choice((1, 4, 16, 64))
    live, refused = [], 0
    bank = lambda who: [(claim - slot, slot + snaps) for claim, slot, snaps in who]                 # noqa: E731
    for _ in range(4000):
        free, move = budget - sum(slot + snaps for _, slot, snaps in live), rng.random()
        room = spare(free, bank(live), step)
        if move < 0.3:                                      # a new request
            claim = rng.randrange(1, budget + 1)
            first = min(claim, rng.randrange(1, budget + 1))
            taken = first <= spare(free, [*bank(live), (claim - first, 0)], step)
            assert taken == (not live or first + min(step, claim - first) <= room)      # with its own next step
            assert taken or claim + sum(c for c, _, _ in live) + sum(x for _, _, x in live) > budget     # never stricter
            if taken:
                live.append([claim, first, 0])
        elif move < 0.4 and live:                           # a kept point of one of them
            if SNAP <= room:
                rng.choice(live)[2] += SNAP
        elif move < 0.5 and live:                           # one ends
            live.pop(rng.randrange(len(live)))
        elif live:                                          # one wants its next step
            i = rng.randrange(len(live))
            claim, slot, _ = live[i]
            grant = min(step, claim - slot)
            if grant <= spare(free, bank(live[:i]), 0):
                live[i][1] += grant
            else:
                refused += 1
                assert i > 0                                # the oldest is never refused
                assert room < 0                             # and while one is, nobody is admitted and no point is kept
        assert _safe(budget, live)
    assert refused or step == 64


def test_short_claims_are_admitted_exactly_as_whole_reservations():
    """Requests whose claim is their first grant: the rule is the sum of the claims, as it was."""
    for free in range(0, 40):
        live = [(0, 5), (0, 11), (0, 3)]
        assert spare(free, live, REPLY_STEP) == free


# ------------------------------------------------------------------------------- the real Decoder over a small pool
class _Row:
    """A last-row logits stand-in, whose copies and slices are itself."""
    t = 0.0
    clone = to = lambda self, *_, **__: self
    __getitem__ = lambda self, _: self
    numel, element_size = lambda self: 1 << 10, lambda self: 4


class _Pool:
    """What the ranks hold, from the announcements alone: every slot's pages, the snapshots, and their sum."""

    def __init__(self, pages):
        self.pages, self.rows, self.snaps, self.ops, self.peak = pages, {}, set(), [], 0

    def run(self, op, a, b, c, d, ids):
        from providerone.families.gemma4.sm70 import ops as P
        self.ops.append((op, a, b, c))
        if op == P.OP_ATTACH:
            self.rows[a] = b
        elif op == P.OP_GROW:
            assert self.rows[a] == c < b                     # the capacity it replaces
            self.rows[a] = b
        elif op == P.OP_DETACH:
            self.rows[a] = 0
        elif op == P.OP_COPY:
            assert min(self.rows[a], self.rows[b]) >= c
        elif op == P.OP_SNAP:
            self.snaps.add(c)
        elif op == P.OP_RESTORE:
            assert b in self.snaps
        elif op == P.OP_DROP:
            self.snaps.remove(a)
        elif op == P.OP_HSPILL:
            assert self.rows[b] >= c and self.snaps.issuperset(ids[1:1 + ids[0]])
        elif op == P.OP_HRESTORE:
            self.snaps.update(ids[1:2 * d:2])
            assert all(end <= self.rows[b] for end in ids[2 * d + 2::3])
        else:
            return False
        used = sum(-(-rows // PAGE) for rows in self.rows.values()) + SNAP * len(self.snaps)
        assert used <= self.pages
        self.peak = max(self.peak, used)
        return True


def _decoder(monkeypatch, pages=400, context=4096, step=256, kind="Decoder", lanes=16, row_ms=1 / 256, host=0):
    """The real Decoder and its prefix owner; its fake ranks refuse a row past a slot's pages. ``host``: MiB of the host tier."""
    from providerone.families.deepseek_v4.cuda import prefix as P
    from tests import test_deepseek_v41_sched as sched
    monkeypatch.setattr(P, "REPLY_STEP", step)
    make = sched._drafting_decoder if kind == "LoadAdaptiveDraftDecoder" else sched._timeline_decoder
    d, clock = make(monkeypatch, lambda rows: rows * row_ms)
    e, pool = d.e, _Pool(pages)
    e.context = e.context_window = context
    e.prompt_rows, e.streams, e.keep_slots, e.pool = 512, lanes, 4, pool
    e.prefix_value_halflife, e.prefix_pin, e.token_bytes = 120.0, (30.0, None, 0.25), 1
    e.snap_bytes, e.budget, e.slot_bytes = SNAP * PAGE, pages * PAGE, lambda rows: -(-rows // PAGE) * PAGE
    e.host_per_rank, e.host_slab, e.reply_step = host << 20, None, step
    if host:
        from providerone.cuda.host_arena import HostArena
        from providerone.families.gemma4.sm70 import prefix_host
        from tests.test_deepseek_v41_prefix import _target
        monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)       # the ranks' copies
        e.layout, e.host_slab = _target().pool.layout, HostArena.of(torch.empty(host << 20, dtype=torch.uint8))
    e.graph_measured_bytes = e.draft_graph_measured_bytes = e.startup_spare_bytes = None
    e.graphs = SimpleNamespace(sizes=(1, 2, 4, 8, 12, 16), tapped=lambda _: False)
    layers, forward, e.launched = e.announce, e.step, []

    def announce(op, a=0, b=0, c=0, d=0, ids=()):
        return None if pool.run(op, a, b, c, d, ids) else layers(op, a, b)

    def step(entries, *args, **options):
        for slot, at, rows in entries:
            assert at + rows <= pool.rows[slot], "a row past its slot's pages"
        e.launched.append([tuple(entry) for entry in entries])
        return forward(entries, *args, **options)

    e.announce, e.step = announce, step
    d.next_id, d.memory_waits = 0, 0
    d._init_prefix(e, None)
    del d.keep_before
    d._choose = lambda *_, **__: 7
    keep_end = d.keep_end
    d.keep_end = lambda s, _: keep_end(s, _Row())
    return d, clock


def _request(prompt, count, length=None, **options):
    """A request for ``count`` tokens whose reply stops after ``length``."""
    s = Stream(list(prompt), count, draft=options.pop("draft", True), cancel=threading.Event(), **options)
    s.emit = lambda new: len(s.out) >= (length or count)
    return s


def _prompt(seed, rows):
    return [1_000_000 * (seed + 1) + i for i in range(rows)]


class _Loop:
    """The Scheduler's legacy loop on one thread: a refused head waits first in line, and a round follows each admission pass."""

    def __init__(self, d, lanes=16):
        self.d, self.lanes, self.queue, self.ended, self.passed = d, lanes, deque(), [], 0
        self.admitted = []

    def turn(self):
        d = self.d
        while self.queue and d.live() < self.lanes:
            try:
                d.admit(self.queue[0])
            except NoRoom:
                assert d.live(), "a request was refused with nothing running: its client would get an error"
                break
            self.admitted.append(self.queue.popleft())
            assert spare(*d._bank(), d.e.slot_bytes(d.e.reply_step)) >= 0    # everyone's next step is still there
        gone = [s for s in d.filling if s.cancel.is_set()]
        done = d.cancel(gone) + d.round()
        oldest = min((s.sid for s in (*d.streams.values(), *d.filling)), default=0)
        # the oldest never waits, but for the slot of a prompt whose client left in this very turn
        assert gone or all(s.sid > oldest for s in d.streams.values() if s.waiting)
        assert len({id(s) for s in done}) == len(done)
        for s in done:
            assert s.error is None and s.done
        d.finish(done)
        d.retain_finished(done)
        self.ended += done
        self.check()

    def check(self):
        d, pool = self.d, self.d.e.pool
        assert {st.index: st.capacity for st in d.slots if st.capacity} == {i: n for i, n in pool.rows.items() if n}
        assert d.held == PAGE * (sum(-(-n // PAGE) for n in pool.rows.values()) + SNAP * len(pool.snaps))
        free, live = d._bank()
        assert free >= 0
        for left, held in live:
            assert left <= free
            free += held

    def run(self, turns=20_000):
        for _ in range(turns):
            if not self.queue and not self.d.live():
                return
            self.turn()
        raise AssertionError("requests still wait")


def test_large_allowances_no_longer_hold_up_short_replies(monkeypatch):
    """Twelve clients that ask for the rest of the window and get 40 tokens, over a pool of three windows: all run at once
    (whole reservations: three)."""
    for step, together in ((256, 12), (1 << 20, 3)):
        d, _ = _decoder(monkeypatch, pages=3 * 64 + 40, step=step)
        loop = _Loop(d)
        loop.queue.extend(_request(_prompt(i, 300), 4096 - 300, 40) for i in range(12))
        most = 0
        while loop.queue or d.live():
            loop.turn()
            most = max(most, d.live())
        assert most == together and (d.memory_waits == 0) == (step == 256) and d.pauses == 0
        assert [len(s.out) for s in loop.ended] == [40] * 12


def test_with_plenty_of_pages_the_rounds_are_the_same(monkeypatch):
    """Mixed prompts and long replies in a pool that holds every claim: the same rows in the same order as with whole
    reservations; only the pages' own announcements differ."""
    from providerone.families.gemma4.sm70 import ops as P

    def serve(step):
        d, clock = _decoder(monkeypatch, pages=4000, step=step)
        loop, rng = _Loop(d), random.Random(5)
        asked = [_request(_prompt(i, rng.randrange(20, 2000)), 2000, rng.randrange(1, 1500)) for i in range(20)]
        for i, s in enumerate(asked):
            loop.queue.append(s)
            for _ in range(rng.randrange(0, 90)):
                loop.turn()
        loop.run()
        order = {id(s): i for i, s in enumerate(asked)}
        ops = [op for op in d.e.pool.ops if op[0] not in (P.OP_GROW, P.OP_ATTACH, P.OP_DETACH)]
        grown = sum(op[0] == P.OP_GROW for op in d.e.pool.ops)
        return (d.e.launched, d.e.device, ops, [(order[id(s)], s.out) for s in loop.ended], clock.now, d.memory_waits,
                d.pauses), grown

    now, grown = serve(256)
    before, none = serve(1 << 20)
    assert now == before and grown > 20 and none == 0


def test_replies_that_use_their_whole_allowance_all_finish_in_a_small_pool(monkeypatch):
    """The pool holds one window and a bit; eight replies fill the window. Younger ones pause in place, the oldest never does,
    and they end in the order of their admission."""
    d, _ = _decoder(monkeypatch, pages=32 + 20, context=2048, step=128, lanes=8)
    loop = _Loop(d, 8)
    asked = [_request(_prompt(i, 100 + i), 2048 - 100 - i) for i in range(8)]
    loop.queue.extend(asked)
    loop.run()
    assert d.pauses > 0 and loop.ended == asked
    assert all(len(s.out) == s.count for s in asked)


def test_short_messages_without_end_hold_up_neither_a_waiting_request_nor_a_paused_reply(monkeypatch):
    """Short chats arrive in every round. A prompt that needs most of the pool waits only for the requests before it, and a
    reply that paused goes on although new chats keep asking."""
    d, _ = _decoder(monkeypatch, pages=64 + 40, lanes=8)
    loop = _Loop(d, 8)
    chat = iter(range(100, 1 << 20))
    loop.queue.extend(_request(_prompt(next(chat), 200), 1500, 30) for _ in range(6))
    for _ in range(3):
        loop.turn()
    long = _request(_prompt(0, 3500), 596, 400)
    loop.queue.append(long)
    for turns in range(1000):
        loop.queue.append(_request(_prompt(next(chat), 200), 1500, 30))
        loop.turn()
        if long.done:
            break
    assert long.done and loop.admitted.index(long) == 6
    # two replies that fill the window, chats all around them
    first, second = (_request(_prompt(i, 1000), 3000) for i in (1, 2))
    loop.queue.clear()
    loop.queue.extend((first, second))
    paused = admitted = 0
    for turns in range(12_000):
        if len(loop.queue) < 3:
            loop.queue.append(_request(_prompt(next(chat), 200), 1500, 30))
        before = len(loop.admitted)
        waited = second.waiting
        loop.turn()
        paused += second.waiting
        admitted += waited and second.waiting and len(loop.admitted) > before
        if second.done:
            break
    assert first.done and second.done and len(second.out) == 3000
    assert paused and not admitted                          # nobody is admitted past a paused reply


def test_a_paused_reply_whose_client_left_ends_and_its_pages_go_to_the_others(monkeypatch):
    d, _ = _decoder(monkeypatch, pages=64 + 40, lanes=4)
    loop = _Loop(d, 4)
    a, b, c = (_request(_prompt(i, 600), 3400) for i in range(3))
    loop.queue.extend((a, b, c))
    for _ in range(4000):
        if b.waiting:
            break
        loop.turn()
    assert b.waiting
    b.cancel.set()
    at = len(b.out)
    for _ in range(3):
        loop.turn()
    assert b.done
    assert len(b.out) <= at + 2                             # only what was in flight when it paused
    loop.run()
    assert len(a.out) == len(c.out) == 3400


def test_a_paused_foreground_reply_does_not_hold_back_the_background_prompt_it_waits_for(monkeypatch):
    """The oldest request is a background prompt; the paused foreground reply waits for its pages."""
    d, _ = _decoder(monkeypatch, pages=64 + 12, lanes=4, row_ms=1 / 2)
    loop = _Loop(d, 4)
    old = _request(_prompt(0, 3000), 1000, 50, background=True)
    young = _request(_prompt(1, 20), 3000, 2500)
    loop.queue.extend((old, young))
    for _ in range(5000):
        loop.turn()
        if reading := d.filling == [old] and young.waiting:
            break
    assert reading
    row = old.pos
    for _ in range(60):                                     # its next chunk's groups, at most one round each
        loop.turn()
    assert old.pos > row
    loop.run()
    assert loop.ended == [old, young]


def test_a_request_that_waits_leaves_the_kept_prompts_alone(monkeypatch):
    """It is tried again every round; with every slot taken, a placement would evict a kept chain each time."""
    d, _ = _decoder(monkeypatch, pages=104, step=64, lanes=2)
    loop = _Loop(d, 2)
    loop.queue.extend(_request(_prompt(i, 60), 1000, 5) for i in range(len(d.slots) - 1))
    loop.run()
    chains = {id(k[1]) for k in d.kept}
    assert len(chains) == len(d.slots) - 1
    long = _request(_prompt(50, 1500), 2500)
    loop.queue.append(long)
    for _ in range(200):
        loop.turn()
    assert long.out
    loop.queue.append(_request(_prompt(51, 2500), 1000, 5))
    kept = list(d.kept)
    for _ in range(20):
        loop.turn()
    assert d.memory_waits >= 20 and d.kept == kept and chains < {id(k[1]) for k in kept}
    loop.run()


def _chats(rng, count):
    """Random agent chats: turns that extend, edit or repeat an earlier prompt, and new ones."""
    texts = []
    for i in range(count):
        kind = rng.random()
        if texts and kind < 0.5:
            prompt = rng.choice(texts) + _prompt(1000 + i, rng.randrange(1, 300))
        elif texts and kind < 0.65:
            base = rng.choice(texts)
            prompt = base[:rng.randrange(1, len(base) + 1)] + _prompt(1000 + i, rng.randrange(1, 300))
        elif texts and kind < 0.75:
            prompt = list(rng.choice(texts))
        else:
            prompt = _prompt(1000 + i, int(2 ** rng.uniform(0, 10)))
        prompt = prompt[:1500]
        texts.append(prompt)
        room = 2048 - len(prompt)
        yield prompt, rng.choice((room, room, rng.randrange(1, room + 1)))


def _random_traffic(monkeypatch, seed):
    rng = random.Random(seed)
    lanes = rng.choice((2, 5, 12, 16))
    d, _ = _decoder(monkeypatch, pages=32 + SNAP * rng.choice((6, 12, 40)) + rng.randrange(40), context=2048, step=128,
                    lanes=lanes, kind=rng.choice(("Decoder", "LoadAdaptiveDraftDecoder")), host=rng.choice((0, 6, 64)))
    if hasattr(d, "draft_bypass_width"):
        _checked_drafts(d)
    loop, texts = _Loop(d, lanes), []
    for prompt, count in _chats(rng, 50):
        length = count if rng.random() < 0.3 else rng.randrange(1, count + 1) if rng.random() < 0.3 else rng.randrange(1, 60)
        length = min(length, count)
        s = _request(prompt, count, length, background=rng.random() < 0.3, draft=rng.random() < 0.9)
        texts.append((s, length))
        loop.queue.append(s)
        for _ in range(rng.choice((0, 0, 1, 5, 40, 300))):
            loop.turn()
            if rng.random() < 0.01 and d.live():
                rng.choice((*d.streams.values(), *d.filling)).cancel.set()
    loop.run(60_000)
    assert len(loop.ended) == 50 and loop.admitted == [s for s, _ in texts]      # first come, first admitted
    assert all(s.cancel.is_set() or len(s.out) >= length for s, length in texts)
    return d


def test_random_chats_over_a_small_pool_all_finish(monkeypatch):
    waits, pauses, restores = zip(*((d.memory_waits, d.pauses, d.host_tier.counters["restores"] if d.host_tier else 0)
                                    for d in (_random_traffic(monkeypatch, seed) for seed in range(4, 18))))
    assert sum(n > 0 for n in waits) >= 3 and sum(n > 0 for n in pauses) >= 3       # the pool was short
    assert sum(n > 0 and m > 0 for n, m in zip(pauses, restores)) >= 2              # also where chats came back from the host


def _checked_drafts(d):
    """Verify vectors of five drafts that keep three tokens a lane; each checks the rows it writes against the pages."""
    from tests.test_ds41_verify_graph import _RING_HEAD
    depth, d.draft_room, d.e._draft_verify.head = 5, 5, _RING_HEAD
    launch, ready = d._launch_vector, d._draft_entry

    def vector(live, entries=None, ahead=0):
        for s in live:
            at = len(s.prompt) + len(s.out) - 1 + ahead
            assert at + depth + 1 <= min(d.e.pool.rows[s.slot], d.e.context), "a draft past its slot's pages"
        return launch(live)

    def entry(s):
        at = len(s.prompt) + len(s.out) - 1
        if at + depth + 1 > d.e.context:
            return None
        assert at + depth + 1 <= d.e.pool.rows[s.slot], "a short slot would end its drafting for good"
        return ready(s)

    def can(v):
        lanes = {id(s) for s in v.live}
        return (d.finishing is None and d.inflight is None and (not d.filling or d._held())
                and all(id(s) in lanes for s in d.decoding())
                and not any(s.done or s.waiting or s.cancel.is_set() or s.count - len(s.out) <= depth + 1 for s in v.live)
                and all(len(s.prompt) + len(s.out) + 2 * depth + 1 <= d.e.context for s in v.live))

    d._launch_vector, d._draft_entry, d._can_run_ahead_vector = vector, entry, can
    d._launch_vector_ahead = lambda v: vector(v.live, ahead=depth + 1)


def test_behind_the_real_scheduler_no_reply_fails_and_none_waits_for_ever(monkeypatch):
    """Client threads against the Scheduler's own worker, its queue and its retirements; the pool holds little more than one
    window."""
    from providerone.cuda.scheduler import Scheduler

    d, _ = _decoder(monkeypatch, pages=32 + 20, context=2048, step=128, lanes=6, host=32)
    d.e.maintenance = None
    scheduler = Scheduler(d, max_streams=6).start()
    done, failed = [], []

    def client(seed):
        rng = random.Random(seed)
        for prompt, count in _chats(rng, 6):
            got, length = [], count if rng.random() < 0.3 else rng.randrange(1, min(count, 50) + 1)

            def emit(new):
                got.extend(new)
                return len(got) >= length
            try:
                scheduler.submit(prompt, count, None, True, emit, background=rng.random() < 0.3)
                done.append(len(got) >= length)
            except BaseException as error:              # noqa: BLE001
                failed.append(error)
    threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(240)
    assert not any(t.is_alive() for t in threads) and not failed and done == [True] * 60
    scheduler.close()
    assert d.memory_waits and d._broken is None


def test_usage_says_what_an_admission_can_take_now(monkeypatch):
    d, _ = _decoder(monkeypatch, pages=200, step=256)
    d.prefix_usage = lambda: {}
    assert d.kv_usage()["available_tokens"] == 200 * 64
    d.admit(_request(_prompt(0, 640), 3000))                # 10 + 4 of 57 pages now; the rest stays within its reach
    kv = d.kv_usage()
    assert kv["reserved_tokens"] == 14 * 64 and kv["available_tokens"] == (200 - 57) * 64 and kv["pauses"] == 0
    assert kv["max_request_tokens"] == 4096
    d.admit(_request(_prompt(1, 640), 3000))                # behind it, this one's own rest may come from the first's pages
    assert d.kv_usage()["available_tokens"] == (200 - 57 - 14 - 4) * 64
