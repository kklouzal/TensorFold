"""Gemma 4 SM70 prompt-prefix reuse: Flash Next's retention policy (qwen4_exp ``prefixes``) over this engine's slots.

A kept point is (prompt ids, slot, snapshot record, None): the slot's full-attention caches hold every row below the
point (rows past it are rewritten before any read) and a snapshot holds the sliding-window ring rows the point needs
(target and drafter rings are overwritten as the slot moves on). A point's state is at its length, except an exact
end's (``state_at``). Points:

  * chunk boundaries (multiples of ``prompt_rows``) at or before the template's message starts
    (``cuda.markers.resume_points``: the second message, the last assistant and the last other message) and before
    the prompt's end (``_stops``), kept before the chunk that starts there;
  * the prompt's exact end (``keep_end``), kept as the point one token early (``prefixes``' prompt-end convention)
    with its last-row logits: an exact repeat resumes with no prompt row at all and replies exactly as the original
    request did, and a prompt continuing it (a next turn that re-renders the whole prompt) resumes at its end;
  * the reply-start boundary (``rerendered``, ``turn_marks``): a prompt ending in the generation prompt's thought
    channel opener (``<|channel>thought\\n``, or the empty channel ``<|channel>thought\\n<channel|>`` without thinking)
    also keeps the point before it. The deployed templates render an earlier model message without that opener
    (reasoning dropped, and the harness templates' empty channel only after the last user message), so a next turn
    or agent step shares this prompt up to there, not to its end (-providerone-20261218 keeps the empty channel in
    every turn with thinking off: a next turn then shares the whole prompt and resumes at its exact end). The rings
    still hold the rows below it when the prompt's last chunk ends (ring = window + ``prompt_rows``), so it costs a snapshot, no extra forward;
  * a finished reply's end (``keep_reply``): the state of prompt + reply less its last token, when the next request
    can render the reply back token for token (``reply_rerendered``): never one that closed its turn (``<turn|>``: the
    next turn renders it before its user message, without its reasoning or the harness templates' empty channel;
    -providerone-20261218 renders a thinking-off one back as generated, but such a point is not kept: the next turn
    resumes at the prompt's exact end and recomputes only that reply),
    and one holding a thought channel only with a template that renders returned reasoning as generated
    (``renders_reasoning_verbatim``: the -20261208 harness templates, T5; Google's and the -20261119 ones render
    ``reasoning + '\\n<channel|>'``, while the server returns the text between the channel's opener and its close
    verbatim, so those never match). A tool-call step (it stops at ``<|tool_response>``) stays in its turn: the
    harness templates render it back after the results (with its reasoning when the client returns it), so the
    agent's next step resumes past it; ``_best`` compares tokens, so a step rendered otherwise (reasoning dropped)
    resumes at the points above.

A request resumes at a kept point's state wherever it is (``_resume_at``). Prompt chunks are aligned to multiples of
``prompt_rows`` (``Decoder._fill``: a resume between boundaries first computes up to the next one), so a request
resuming at an aligned point of a chain prefilled from the start computes exactly the chunks a cold prefill of its
prompt would (bitwise equal replies); a resume at an exact end, a reply-start boundary or a reply end computes its
rows in other chunks than its cold prefill: equal up to the reductions' rounding (user decision 2026-12-09, as
DeepSeek-V4.1), and so are the points it keeps after it. A kept point's ids are a compact slice (``array('i')``) of
its request's compact prompt (``PromptHash.ids``, hashed on the submitting thread: ``prepare_prompt``), never a list
the garbage collector walks.
Placement (resume in place, fork into a free slot, cold), the lookup index, retention values, session pins
(``prefix_pins``: a finished request's chain is evicted last for ``--prefix-pin-ttl`` seconds) and the chain ladder
are ``prefixes``' own; this mixin supplies the owner surface it reads (``kept``, ``free``, ``prefix_index``, ``keep``,
``depth``, ``_busy``, ``_grow``, ``_drop_kept`` ...) and the memory ledger: full caches and snapshots are charged to
the engine's KV budget; a request that needs room first releases free slots' caches, then evicts the least valuable
idle chains. DeepSeek-V4.1's owner (``deepseek_v4.cuda.prefix``) subclasses this one.

Every operation is announced to all ranks (rank 0 decides); snapshot ids are rank-replicated.
"""
from __future__ import annotations

from array import array

import numpy as np

from providerone.cuda.memory_gate import NoRoom
from providerone.families.qwen4_exp.cuda import prefixes
from providerone.families.qwen4_exp.cuda.prefix_index import PrefixIndex, PromptHash, compact
from providerone.families.qwen4_exp.cuda.prefix_pins import Pins

from .ops import OP_ATTACH, OP_COPY, OP_DETACH, OP_DROP, OP_GROW, OP_HPERSIST, OP_RESTORE, OP_SNAP


def pins_for(engine) -> Pins:
    """The engine's session pins (``prefix_pins``): ``engine.prefix_pin`` = (ttl, slots or None, fraction)."""
    ttl, slots, fraction = engine.prefix_pin
    return Pins(ttl=ttl, slots=engine.keep_slots // 2 if slots is None else slots, fraction=fraction)


def state_at(snap) -> int:
    """The position a kept point's snapshot holds the state of (an exact end's ``at``, else its ``pos``)."""
    return snap.get("at", snap["pos"])


THOUGHT_OPENER = ("<|channel>", "thought\n")    # the generation prompt's thought channel (``turn_marks``)


def renders_reasoning_verbatim(template) -> bool:
    """Whether a chat template (``cuda.chat_template.ChatTemplate``) renders a current-turn tool step's returned
    reasoning as the model generated it: ``<|channel>thought\\n`` + reasoning + ``<channel|>`` (T5), probed by one
    render with thinking on."""
    if template is None:
        return False
    tool = {"type": "function", "function": {"name": "probe", "parameters": {"type": "object", "properties": {}}}}
    messages = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "reasoning_content": "R1\nR2",
                 "tool_calls": [{"id": "c", "type": "function", "function": {"name": "probe", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c", "content": "r"}]
    text = template.render(messages, tools=[tool], enable_thinking=True)
    return THOUGHT_OPENER[0] + THOUGHT_OPENER[1] + "R1\nR2<channel|>" in text


def turn_marks(tokenizer, *, reasoning_verbatim: bool = False):
    """(``rerendered``, ``reply_rerendered``) for Gemma 4's chat format from its tokenizer (the module docstring):
    ``rerendered(ids)`` is where a prompt ending in the generation prompt's thought-channel opener
    (``<|channel>thought\\n``, or the empty channel ``<|channel>thought\\n<channel|>``) starts it, else None;
    ``reply_rerendered(out)`` is whether a finished reply does not end its turn (``<turn|>``, ``<eos>``) and holds no
    thought-channel marker, unless the template renders returned reasoning as generated (``reasoning_verbatim``:
    ``renders_reasoning_verbatim``). (None, None) for a tokenizer without these control tokens."""
    channel, close = tokenizer.token_to_id(THOUGHT_OPENER[0]), tokenizer.token_to_id("<channel|>")
    turn, eos = tokenizer.token_to_id("<turn|>"), tokenizer.token_to_id("<eos>")
    if None in (channel, close, turn, eos):
        return None, None
    opener = (channel, *tokenizer.encode(THOUGHT_OPENER[1], add_special_tokens=False).ids)
    tails = ((*opener, close), opener)
    closers, markers = frozenset((turn, eos)), frozenset((channel, close))

    def rerendered(ids) -> int | None:
        n = len(ids)
        for tail in tails:
            k = len(tail)
            if n > k and tuple(int(x) for x in ids[n - k:]) == tail:
                return n - k
        return None

    def reply_rerendered(out) -> bool:
        return out[-1] not in closers and (reasoning_verbatim or markers.isdisjoint(out))

    return rerendered, reply_rerendered


class Slot:
    """One KV slot as ``prefixes`` sees it: identity, resident window (``limit``) and the fork copy."""

    compact_indexer = None

    def __init__(self, owner, index: int) -> None:
        self.owner, self.index = owner, index
        self.capacity = 0                  # attached full-cache rows (0: detached)
        self.slot_generation = 0           # admissions so far (prefix_host.held: rows known only within one)

    @property
    def limit(self) -> int:
        """Resident window: every slot can grow to the whole context (uniform slots)."""
        return self.owner.e.target.alloc

    def begin_sequence_generation(self) -> None:
        """A new admission (every write is ordered on the one device stream: nothing to retire)."""
        self.slot_generation += 1

    def copy_prefix(self, src: Slot, n: int, mtp_len: int, **_ignored):
        self.owner.e.announce(OP_COPY, src.index, self.index, n)

    def __repr__(self) -> str:
        return f"Slot({self.index}, {self.capacity})"


class PrefixOwner:
    """Mixin for the engine's Decoder (rank 0): slots, the prefix-cache owner surface, the KV ledger and the
    fail-closed cohort state (``broken``)."""

    # Finished streams whose slots ``retain_finished`` has not retired yet: busy, so the room or the kept-point cap
    # one's reply end needs never evicts (releases and frees) another's slot it still owns.
    retaining: tuple = ()

    def _init_prefix(self, engine, points, rerendered=None, reply_rerendered=None) -> None:
        self.slots = [Slot(self, i) for i in range(engine.streams + engine.keep_slots)]
        self.free = list(reversed(self.slots))          # prefixes pops from the end
        self.kept: list = []
        self.prefix_index = PrefixIndex(halflife=engine.prefix_value_halflife)
        self.prefix_pins = pins_for(engine)
        # kept points: a turn keeps its boundaries, its end, its reply-start boundary and its reply end
        self.keep = 6 * max(1, engine.keep_slots)
        self.depth = engine.block - 1
        self.host_tier = None
        self.prefix_counters = dict.fromkeys(prefixes.COUNTERS, 0)
        self.points = points                             # message starts of a prompt (markers), or None
        self.rerendered = rerendered                     # a prompt's reply-start boundary (``turn_marks``), or None
        self.reply_rerendered = reply_rerendered         # which finished replies keep their end, or None: all
        self.held = 0                                    # ledger bytes: attached full caches + snapshots
        self.snap_bytes = engine.target.pool.snapshot_bytes() + (
            engine.head.snapshot_bytes() if engine.head is not None else 0)
        self.snap_ids: set[int] = set()
        self.next_snap = 0
        self._extent = 0
        self._counted = None                             # the prefix tier the latest placement counted

    # ------------------------------------------------------------------------------------------ owner surface
    def _busy(self) -> set[int]:
        return {id(s.st) for s in (*self.streams.values(), *self.filling, *self.retaining) if s.st is not None}

    def _cap(self, rows: int) -> int:
        from .target import CHUNK
        return min(self.e.target.alloc, -(-rows // CHUNK) * CHUNK)

    def _bytes(self, st: Slot) -> int:
        return self.e.slot_bytes(st.capacity) if st.capacity else 0

    def _room(self, need: int, *spared, rows: int = 0) -> bool:
        """Make ``need`` more ledger bytes available: free slots' caches first, then the least valuable idle chain
        (never ``spared``). False when the live streams hold the rest. ``rows``: the capacity the first ``spared`` slot
        has with them (0: they are for snapshots), which an owner with a rule of its own reads (DeepSeek-V4.1)."""
        budget = self.e.budget
        while self.held + need > budget:
            idle = next((st for st in self.free if st.capacity and all(st is not x for x in spared)), None)
            if idle is None:
                victim = prefixes.evict(self, *(spared + (None, None))[:2])
                if victim is None:
                    return False
                self._sweep()
                self.free.append(victim)
                idle = victim
            self._release(idle)
        return True

    def _chain_bytes(self, st: Slot) -> int:
        """Ledger bytes a kept chain holds: its slot's caches and its points' snapshots (``prefix_pins`` caps)."""
        sids = set()
        for _ids, slot, snap, _tail in self.kept:
            if slot is st:
                sids.add(snap["sid"])
                end = snap.get("prompt_end")
                if end is not None:
                    sids.add(end["state"]["sid"])
        return self._bytes(st) + len(sids) * self.snap_bytes

    def _release(self, st: Slot) -> None:
        self.held -= self._bytes(st)
        st.capacity = 0
        st.host_rows = None                              # its rows are gone
        self.e.announce(OP_DETACH, st.index)

    def _grow(self, st: Slot, rows: int, protect=None) -> bool:
        """The slot holds ``max(rows, the admitted request's extent)`` rows, its rows kept; False without room."""
        cap = self._cap(max(rows, self._extent))
        if st.capacity >= cap:
            return True
        need = self.e.slot_bytes(cap) - self._bytes(st)
        if not self._room(need, st, protect, rows=cap):
            return False
        if st.capacity:
            self.e.announce(OP_GROW, st.index, cap, st.capacity)
        else:
            self.e.announce(OP_ATTACH, st.index, cap)
        self.held += need
        st.capacity = cap
        return True

    def _drop_kept(self, st: Slot) -> None:
        self.kept = [k for k in self.kept if k[1] is not st]
        st.host_rows = None                              # prefix_host.held: no host rows are known to equal it
        self._sweep()

    def _quarantine(self, st: Slot) -> None:
        """A failed placement: the ranks' slot state is unknown; the decoder stops serving (``broken``)."""
        self.broken = self.broken or RuntimeError(f"a Gemma 4 prefix placement failed in slot {st.index}")

    def _retire_failed_slot(self, st: Slot) -> None:
        self._drop_kept(st)

    # ------------------------------------------------------------------------------------------ snapshots
    def _snapshot(self, st: Slot, pos: int) -> int | None:
        """Snapshot ``st``'s rings at ``pos`` (charged to the ledger), or None without room."""
        if not self._room(self.snap_bytes, st):
            return None
        sid, self.next_snap = self.next_snap, self.next_snap + 1
        self.e.announce(OP_SNAP, st.index, pos, sid)
        self.snap_ids.add(sid)
        self.held += self.snap_bytes
        return sid

    def _sweep(self) -> None:
        """Drop snapshots no kept point (or kept prompt end) refers to."""
        live = set()
        for _ids, _st, snap, _tail in self.kept:
            live.add(snap["sid"])
            end = snap.get("prompt_end")
            if end is not None:
                live.add(end["state"]["sid"])
        for sid in sorted(self.snap_ids - live):
            self.snap_ids.discard(sid)
            self.held -= self.snap_bytes
            self.e.announce(OP_DROP, sid)

    # ------------------------------------------------------------------------------------------ admission
    def prepare_prompt(self, s, values=None):
        """On the submitting thread, before the request is queued: its prompt's prefix hash (``PromptHash``),
        message points and reply-start boundary (``header_point``), from ``values`` (the prompt as int64, the
        engine's validation copy) when given, so its admission lookups and kept points on the scheduler thread compute
        none of them (each ~10 ms per 285K tokens from the list there, ~1 ms from the array here). Returns ``values``
        (None for an image prompt: re-keyed at admission, as before). Reads only immutable owner state."""
        if s.vision is not None:
            return None
        if values is None:
            values = np.frombuffer(array("q", s.prompt), dtype=np.int64)
        s.prompt_hash = PromptHash(s.prompt, values)
        s.message_points = self.points(values) if self.points is not None else []
        s.header_point = self.rerendered(values) if self.rerendered is not None else None
        return values

    def place(self, s, capacity: int, reuse: bool, publish: bool = True) -> None:
        """Choose ``s``'s slot (reuse a kept point, or cold) with ``capacity`` full-cache rows; NoRoom when the
        live streams hold the memory. Sets ``s.st``, ``s.slot``, ``s.cached``, ``s.pos`` and ``s.head`` (an exact
        repeat's stored last-row logits). ``publish`` False (a gated continuation of one request, ``Stream.publish``)
        still resumes a kept point when ``reuse``, but keeps none of its own (no split points, no prompt end)."""
        hashed = getattr(s, "prompt_hash", None)
        if reuse and hashed is not None:
            self.prefix_index.offer(hashed, s.prompt)
        if reuse and publish:            # the compact ids its kept points are cut from (``_point_ids``)
            s.prompt_ids = (hashed.ids if hashed is not None and hashed.tokens is s.prompt and hashed.ids is not None
                            else compact(s.prompt))
        self._extent = capacity
        before = dict(self.prefix_counters)
        try:
            try:
                st, resume, cached = prefixes.slot_for(self, s.prompt, reuse)
            except RuntimeError as error:
                raise NoRoom(f"a {len(s.prompt)}-token prompt waits for a free slot") from error
            finally:
                self._sweep()
            self._counted = next((t for t in ("resume", "fork", "host")
                                  if self.prefix_counters[t + "_hits"] != before[t + "_hits"]), None)
            if resume is None:
                cached = 0
                if st.capacity != capacity:
                    need = self.e.slot_bytes(capacity) - self._bytes(st)
                    if need > 0 and not self._room(need, st, rows=capacity):
                        self.free.append(st)
                        raise NoRoom(f"a {len(s.prompt)}-token prompt waits for KV memory until a live stream finishes")
                    self.held += need
                    st.capacity = capacity
                self.e.announce(OP_ATTACH, st.index, capacity)
                s.head = None
            else:
                if not self._grow(st, capacity):
                    if all(k[1] is not st for k in self.kept):
                        self.free.append(st)
                    raise NoRoom(f"a {len(s.prompt)}-token prompt waits for KV memory until a live stream finishes")
                sid, s.head = resume["state"]["sid"], resume.get("head")
                cached, sid = self._resume_at(s, st, resume, cached, sid)
                if self.host_tier is not None:               # this request writes its rows from ``cached``
                    self.host_tier.hold(st, self.host_tier.held(st), cached)
                if sid is None:
                    self.e.announce(OP_ATTACH, st.index, st.capacity)          # same capacity: empty rings only
                else:
                    # c: the snapshot is one of ``st``'s own kept points (a resume in place of the same chain), so state
                    # tied to the slot's positions below it (DeepSeek's draft ring) stays valid
                    same = any(k[1] is st and (k[2].get("sid") == sid
                                               or ((k[2].get("prompt_end") or {}).get("state") or {}).get("sid") == sid)
                               for k in self.kept)
                    self.e.announce(OP_RESTORE, st.index, sid, int(same))
            s.st, s.slot, s.cached, s.pos = st, st.index, cached, cached
            s.stops = self._stops(s) if reuse else []
            s.keep_end = reuse
            if not publish:
                s.stops, s.keep_end = [], False
        except NoRoom:
            # A held request is placed again later: only the placement that admits it counts (lookup, hit, tokens).
            self.prefix_counters.update(before)
            raise
        s.prompt_hash = None             # placed: the index holds it while it serves; a held retry kept it

    # ---- lookup hook (``prefixes``)
    def _at_length(self, prompt, limit: int):
        """The longest kept point of at most ``limit`` tokens the prompt extends whose state is at its length."""
        found = self.prefix_index.longest(prompt, [(k[0], k) for k in self.kept],
                                          lambda k: state_at(k[2]) == len(k[0]), limit=limit, minimum=1)
        return None if found is None else found[1]

    def prefix_reach(self, entry, prompt) -> int:
        """Where a resume from VRAM point ``entry`` lands for ``prompt`` (``_resumed`` then ``_resume_at``)."""
        snap, n = entry[2], len(entry[0])
        end = snap.get("prompt_end")
        if end is not None and len(prompt) == n + 1 and prompt[-1] == end["token"]:
            return n + 1
        if state_at(snap) == n:
            return n
        if state_at(snap) == n + 1 < len(prompt) and snap.get("next") == prompt[n]:
            return n + 1
        below = self._at_length(prompt, n)
        return 0 if below is None else len(below[0])

    def _resume_at(self, s, st, resume, cached: int, sid):
        """Where a placed request resumes (its cached count and the snapshot to restore). A kept point's state is
        exact at its length, except an exact end's: kept one token early (``prefixes``' prompt-end convention), its
        snapshot holds the state at the prompt end (``at``), one token (``next``) further. A prompt continuing with
        that token resumes there (a next turn: the exact end extended; a fork copies that row too); any other lands
        on the longest kept point below whose state is at its length, or cold, and the points of ``st`` past the
        landing go (this request rewrites their rows), so no point whose state is not at its length is resumed
        there. (``prefixes`` demotes an end it resumes without its end: ``at`` and ``next`` stay; such a point never
        spills, ``HostTier._servable``.)"""
        state = resume["state"]
        if s.head is not None or state_at(state) == cached:
            return cached, sid
        if state_at(state) == cached + 1 < len(s.prompt) and state.get("next") == s.prompt[cached]:
            src = next((k[1] for k in self.kept if k[2] is state), st)
            if src is not st:                            # a fork copied the point's rows: also the end's last
                self.e.announce(OP_COPY, src.index, st.index, cached + 1)
            self._recount(-1)
            return cached + 1, sid
        below = self._at_length(s.prompt, cached)
        aligned, sid = (0, None) if below is None else (len(below[0]), below[2]["sid"])
        self._recount(cached - aligned, cold=aligned == 0)
        if any(k[1] is st and len(k[0]) > aligned for k in self.kept):
            self.kept = [k for k in self.kept if not (k[1] is st and len(k[0]) > aligned)]
            self._sweep()
        return aligned, sid

    def _recount(self, tokens: int, cold: bool = False) -> None:
        """Take back reused tokens a placement counted but the request recomputes (its latest counted tier); ``cold``:
        it recomputes them all (no aligned point below), so the placement was no hit either."""
        tier = self._counted
        if tier is not None:
            self.prefix_counters[tier + "_tokens"] -= tokens
            if cold:
                self.prefix_counters[tier + "_hits"] -= 1
                self._counted = None

    def _stops(self, s) -> list[int]:
        """Chunk boundaries (multiples of the engine's prompt_rows) this prompt keeps states at: the boundary at or before each
        message start and before its end. Prefill chunks are aligned to these boundaries (``Decoder._fill``), so a
        request resuming at one computes exactly the chunks a cold prefill of its prompt would from there."""
        rows = self.e.prompt_rows
        found = getattr(s, "message_points", None)       # prepare_prompt's
        if found is None:
            found = self.points(s.prompt) if self.points is not None else []
        bounds = {p // rows * rows for p in (*found, prefixes.entry_end(s.prompt))}
        return sorted(b for b in bounds if s.cached < b < len(s.prompt))

    def keep_before(self, s, start: int) -> None:
        """Before the prompt chunk at ``start``: keep the state there when it is one of the stream's stops."""
        while s.stops and s.stops[0] < start:
            s.stops.pop(0)
        if not s.stops or s.stops[0] != start:
            return
        s.stops.pop(0)
        sid = self._snapshot(s.st, start)
        if sid is not None:
            ids = self._point_ids(s, start)
            self.prefix_index.share(ids, s.prompt)
            prefixes.remember(self, ids, s.st, {"sid": sid, "pos": start, "mtp_len": start}, None)
            self._sweep()

    def _point_ids(self, s, n: int):
        """The token ids of a point kept at ``n`` of ``s``'s prompt: a slice of its compact ids (``place``; never
        mutated: kept, spilled and keyed by identity, and no list for the garbage collector to walk)."""
        return s.prompt_ids[:n]

    def keep_end(self, s, logits) -> None:
        """After the prompt's last chunk: its reply-start boundary (``_keep_header``), then its exact end (state at n)
        as the point one token early with the last-row logits (an exact repeat computes nothing) and the token past
        it (``next``: a prompt continuing it resumes at n). When n - 1 is a kept point at its length, that point
        serves both (one row computed)."""
        self._keep_header(s)
        n = len(s.prompt)
        ids = self._point_ids(s, n - 1)
        if n < 2 or any(k[1] is s.st and k[0] == ids and state_at(k[2]) == n - 1 for k in self.kept):
            return
        sid = self._snapshot(s.st, n)
        if sid is None:
            return
        end = {"token": s.prompt[-1], "state": {"sid": sid, "pos": n, "mtp_len": n}, "tail": None,
               "head": logits.clone(), "last": None}
        self.prefix_index.share(ids, s.prompt)
        prefixes.remember(self, ids, s.st, {"sid": sid, "pos": n - 1, "mtp_len": n - 1, "exact": True, "at": n,
                                            "next": s.prompt[-1], "prompt_end": end}, None)
        self._sweep()

    def _keep_header(self, s) -> None:
        """The prompt's reply-start boundary h (``rerendered``) as a point at its length, snapshotted after the prompt's
        last chunk: the slot's full caches hold every row below h, and its rings still hold the window below h when
        h is within ``prompt_rows`` of the prompt end (ring = window + ``prompt_rows``; written up to n - 1) and this
        request wrote or restored them (h at or past its resume). Kept before the exact end (a slot's points are kept
        shortest first)."""
        if hasattr(s, "header_point"):                   # prepare_prompt's
            h = s.header_point
        else:
            h = self.rerendered(s.prompt) if self.rerendered is not None else None
        n = len(s.prompt)
        if h is None or not (s.cached <= h and 0 < h < n - 1 and n - h < self.e.prompt_rows):
            return
        ids = self._point_ids(s, h)
        if any(k[1] is s.st and k[0] == ids and state_at(k[2]) == h for k in self.kept):
            return
        sid = self._snapshot(s.st, h)
        if sid is not None:
            self.prefix_index.share(ids, s.prompt)
            prefixes.remember(self, ids, s.st, {"sid": sid, "pos": h, "mtp_len": h}, None)
            self._sweep()

    def _reply_fed(self, s, n: int) -> int | None:
        """How many tokens of prompt + reply (``n``) the slot's state holds, target and drafter, once the stream has
        finished: every token but the last (each one a verify row, or the anchor row of the next round), or None
        when the drafter context is incomplete (a stream that does not draft takes rows without the drafter's taps
        when it shares no round with a drafting stream: ``Decoder._launch``). Rows past it (a rejected proposal, or
        the blocks launched before the stream ended: a run-ahead round and its predecessor, at most 2 x block - 2
        rows) do not reach the window a point at n - 1 keeps: rings hold ``prompt_rows`` (>= 256) > 2 x ``block``
        (<= 16) rows beyond it."""
        return n - 1 if getattr(s, "drafts", False) or self.e.head is None else None

    def keep_reply(self, s) -> None:
        """A finished (or yielded: ``Scheduler._yield``) request's reply end: its slot holds the state of its first
        ``fed`` tokens of prompt + reply (``_reply_fed``). Kept as an ordinary point at len - 1 (the last token unfed)
        or, when it was fed, as the point one token early whose state is at the end (``at``, ``next``: the exact
        prompt end's convention), so a next turn that re-renders the reply's tokens identically resumes past it; one
        that does not matches the prompt's own points (``_best`` compares tokens). Nothing is kept for a failed or
        one-token reply, a finished reply no next request renders back (``reply_rerendered``; a yielded stream's
        continuation resumes its own tokens), a request that keeps no prompt end (``keep_end``: no reuse, or a
        continuation), or when the fed count is not one of those two (rows past the reply: tokens the host never
        chose)."""
        st, out = s.st, getattr(s, "out", ())
        n = len(s.prompt) + len(out)
        if (not s.keep_end or st is None or getattr(s, "error", None) is not None or n - 1 <= len(s.prompt)
                or (self.reply_rerendered is not None and s.done and not self.reply_rerendered(out))):
            return
        fed = self._reply_fed(s, n)
        if fed not in (n - 1, n):
            return
        full = s.prompt_ids + compact(out)
        ids = full[:n - 1]
        if any(k[1] is st and k[0] == ids for k in self.kept):
            return
        sid = self._snapshot(st, fed)
        if sid is None:
            return
        snap = {"sid": sid, "pos": n - 1, "mtp_len": n - 1}
        if fed == n:
            snap.update(at=n, next=full[-1])
        self.prefix_index.share(ids, s.prompt)          # prompt + reply: only the reply's blocks are hashed
        prefixes.remember(self, ids, st, snap, None)
        self._sweep()

    def retire_slot(self, s) -> None:
        """A finished stream's slot: idle kept when it holds points, else free (its caches released)."""
        st, s.st = s.st, None
        if st is None:
            return
        if any(k[1] is st for k in self.kept):
            if getattr(s, "error", None) is None:     # its next turn resumes here: evicted last for a while
                self.prefix_pins.pin(self, st, getattr(s, "session", None))
            return
        if all(x is not st for x in self.free):
            self.free.append(st)
        self._release(st)

    def retain_finished(self, done) -> None:
        """After ``finish`` and the requests' replies (the scheduler sends them first: no reply waits for this):
        keep each reply's end (``keep_reply``) and retire its slot. The scheduler's worker runs it before it admits
        anything else, so a session's next turn finds the reply's prefix. The prefix index then lets go of each
        request's prompt list (``PrefixIndex.release``: it keeps the compact copy). Slots not retired yet stay busy
        (``retaining``): the room or the kept-point cap one reply end needs never evicts (releases and frees) another
        finished stream's slot, which would then keep a reply end over detached pages."""
        self.retaining = tuple(done)
        try:
            for s in done:
                if getattr(s, "st", None) is not None and self._broken is None:
                    try:
                        self.keep_reply(s)
                        self.retire_slot(s)
                    except BaseException as error:
                        self.broken = error
                        raise
                self.prefix_index.release(s.prompt)
        finally:
            self.retaining = ()

    # ------------------------------------------------------------------------------------------ fail closed
    # The Decoder's ``__init__`` sets ``_broken = None``; ``COHORT`` names the lane in the failure log line.
    COHORT = ""

    @property
    def broken(self) -> BaseException | None:
        return self._broken

    @broken.setter
    def broken(self, error: BaseException | None) -> None:
        """Fail closed: once an operation fails on the leader the ranks' states may differ, so the first failure
        retires the whole cohort through the TP supervisor (``cuda.cohort.notify_failure``: every rank ends and the
        service restarts) instead of leaving a server that refuses every request. None and later failures change
        nothing."""
        if error is None or self._broken is not None:
            return
        self._broken = error
        print(f"[providerone] {self.COHORT} cohort failed: {type(error).__name__}: {error}; retiring every rank",
              flush=True)
        from providerone.cuda.cohort import notify_failure
        try:
            notify_failure()
        except Exception as failure:          # noqa: BLE001 - the original failure stays the served error
            print(f"[providerone] TP supervisor notification failed: {failure}", flush=True)

    # ------------------------------------------------------------------------------------------ capacity readings
    # The owning Decoder sets ``memory_waits`` (admissions refused for KV room) and ``device_free_min`` (None until a
    # prompt chunk ran) in its constructor; Gemma 4 SM70 and DeepSeek-V4.1 share these readings.
    def usage(self) -> dict:
        """/stats' KV-memory, prefix-cache and memory-wait readings.

        The ledger (``held``) is every attached slot cache plus every snapshot. Live requests (decoding or filling)
        reserve their slot's cache at admission (prompt + max_tokens; DeepSeek-V4.1: the reply's as it grows,
        ``reply_pages``); the rest of ``held`` is the prefix cache (idle
        kept chains, released slots' caches, snapshots), which admission evicts on demand. So a new request can
        reserve up to ``available_tokens`` = pool - reserved. Snapshots kept on a live stream's slot are not
        evictable (``prefixes.evict`` skips busy slots) until it finishes, so they count as reserved, not cache.
        Token counts are ledger bytes over the per-token bytes, so they include the cache's allocation rounding.

        Called from HTTP threads while the scheduler thread mutates the decoder: each shared field is read once
        (C-level copies of ``streams``/``filling``/``kept``, one read of each ``st``/``capacity``), and the
        derived figures are clamped, so a reading taken mid-update is momentarily inexact but never fails."""
        return {"kv": self.kv_usage(), "prefix_cache": self.prefix_usage(),
                # Admission attempts refused for KV room; a live stream never stops for memory (it owns its
                # reservation; DeepSeek-V4.1's pauses at most), so stops stay 0.
                "memory_waits": self.memory_waits, "memory_stops": 0}

    def kv_usage(self) -> dict:
        """usage()'s ``kv`` record alone (every finished reply's usage.kv reads it: no prefix-cache walk)."""
        e = self.e
        budget, per_token = e.budget, e.token_bytes
        # A live request's context: its prompt rows computed (``pos`` stops at the prompt end) plus the reply tokens
        # taken, as its reply's usage.kv.context_tokens (prompt + output) counts it.
        live = [(st, s.pos + len(s.out)) for s in (*self.streams.values(), *self.filling) if (st := s.st) is not None]
        busy = {id(st) for st, _pos in live}
        pinned = set()
        for _ids, st, snap, _tail in list(getattr(self, "kept", ())):
            if id(st) in busy:
                pinned.add(snap["sid"])
                if (end := snap.get("prompt_end")) is not None:
                    pinned.add(end["state"]["sid"])
        active = sum(e.slot_bytes(cap) for st, _pos in live if (cap := st.capacity))
        active = min(budget, active + len(pinned) * getattr(self, "snap_bytes", 0))
        held = self.held
        cached = max(0, held - active)
        free = max(0, budget - held)
        available = max(0, budget - active)
        return {"budget_bytes": budget, "held_bytes": held, "active_bytes": active,
                "bytes_per_token": per_token, "pool_tokens": budget // per_token,
                "reserved_tokens": active // per_token, "context_tokens": sum(pos for _st, pos in live),
                "prefix_cache_tokens": cached // per_token, "free_tokens": free // per_token,
                "available_tokens": available // per_token,
                "max_request_tokens": min(e.context_window, available // per_token),
                "usage_ratio": round(active / budget, 6) if budget else None,
                "free_tokens_estimate": available // per_token,
                "memory": self.memory_reading()}

    def memory_reading(self) -> dict:
        """``kv.memory``: measured device memory (docs/api.md). Rank 0's lowest free memory after any prompt chunk
        since startup (``note_device_free``); a lane adds its own startup measurements."""
        return {"device_free_min_bytes": self.device_free_min}

    def note_device_free(self) -> None:
        """Rank 0's low watermark of free device memory, sampled after each prompt chunk: torch keeps its peak
        reservation, so this is the prompt reserve the transients never touched (one host query per chunk, no
        device synchronization; usage()). Rank 0 only: no collective returns follower data per chunk (a 1M-token
        DeepSeek-V4.1 worst case, 2026-12-05, left rank 0 the lowest: 356.5 MiB vs 364.5 on ranks 1-7; rank 0
        alone holds the full-row sampler and kept-point logits)."""
        free = self.e.free_device_bytes()
        if self.device_free_min is None or free < self.device_free_min:
            self.device_free_min = free

    def prefix_usage(self) -> dict:
        return prefixes.usage(self, self.kept, snapshots=len(self.snap_ids))

    # ------------------------------------------------------------------------------------------ persistence
    def _load_restored(self, engine) -> None:
        """Startup: adopt ``cuda.kv_persist.restore``'s table (``engine.kv_restored``) into the new host tier."""
        restored = getattr(engine, "kv_restored", None)
        if restored is not None:
            engine.kv_restored = None
            self.host_tier.load(restored)

    def persist_prefixes(self, persist) -> bool:
        """Graceful shutdown, rank 0, the owner idle: every kept chain is spilled whole into the host tier, then the
        tier's entries (``HostTier.export``'s order up to ``persist.max_bytes`` per rank: whole chains first, then by
        value, or most recently used first on DeepSeek-V4.1) are written by
        every rank (``OP_HPERSIST``) and published (``cuda.kv_persist``). Returns whether an image was published."""
        tier = self.host_tier
        if tier is None or self.streams or self.filling:
            return False
        prefixes._spill(self, list(self.kept))
        meta, runs, keep = tier.export(persist.max_bytes)
        if not meta["entries"]:
            return False
        gen = persist.begin(meta)                   # rank 0's table is written beside the ranks' payloads
        try:
            if not self.e.announce(OP_HPERSIST, gen, ids=[len(runs), *(v for run in runs for v in run), *keep]):
                persist.abandon(gen)
                return False
            persist.publish(gen)
        except BaseException:
            persist.abandon(gen)
            raise
        return True
