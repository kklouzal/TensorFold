"""Concurrent CUDA requests: a ``Stream`` each, the rows a verified window keeps, and prompt ends to resume."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

# Seconds the decoding thread leaves the interpreter to the others behind a stream's first token. The thread that writes the
# token wakes only then, and would otherwise wait twice for the interpreter's switch interval beside the next round's work.
FIRST_TOKEN_PAUSE_S = 1e-4


def mark_error_state_retired(error):
    """The decoder completed request rollback/reset; device readers still need a fence."""
    BaseException.__dict__["__dict__"].__get__(error)["_providerone_request_state_retired"] = True
    return error


def mark_cohort_agreed(error):
    """Every tensor-parallel rank raises this outcome at the same ordered point (an all-gathered or leader-published
    decision), so ending only its requests keeps the rank cohort identical."""
    BaseException.__dict__["__dict__"].__get__(error)["_providerone_cohort_agreed"] = True
    return error


def cohort_agreed(error) -> bool:
    return BaseException.__dict__["__dict__"].__get__(error).get("_providerone_cohort_agreed") is True


def prefix_limit(callback: Callable | None, new: Sequence[int], prefix: Sequence[int]) -> tuple[int, bool]:
    """Validate a pure precommit decision before cache/recurrent publication.

    ``prefix`` includes the already emitted pending anchor. The callback owns
    logical stop decisions, not delivery or IO. A stop at the exact block end
    still returns ``stop=True`` so asynchronous serving cannot run another row.
    """

    if callback is None:
        return len(new), False
    result = callback(new, prefix)
    if (not isinstance(result, tuple) or len(result) != 2 or type(result[0]) is not int
            or not 0 <= result[0] <= len(new) or type(result[1]) is not bool):
        raise ValueError("token_limit must return a bounded (integer prefix length, boolean stop) pair")
    if result[0] < len(new) and not result[1]:
        raise ValueError("a shortened token prefix must stop before uncommitted output")
    return result


@dataclass
class Stream:
    """One request. ``emit`` receives each round's new tokens and returns True to stop the stream."""

    prompt: list[int] | tuple[int, ...]           # a tuple is held as given (``Scheduler.submit``; DeepSeek-V4.1's)
    count: int                                    # tokens to produce, the first sampled one included
    sampling: Any = None
    draft: bool = True                            # False: one row a round, the serial reference
    publish: bool = True                          # False: resumes kept prompt points but keeps none (a continuation)
    stop_eos: bool = True                         # False: an end token does not end it (ignore_eos)
    vision: Any = None
    emit: Callable[[list[int]], bool | None] | None = None
    sid: int = 0
    st: Any = None                                # the committed model state
    snap: Any = None                              # the drafter's context
    copies: Any = None
    out: list[int] = field(default_factory=list)
    context: list[int] = field(default_factory=list)
    committed: list[int] = field(default_factory=list)     # tokens committed after the prompt, on every rank
    drafts: list[int] = field(default_factory=list)       # an MTP family's drafts for the next round
    stops: list[int] = field(default_factory=list)        # prompt positions whose states the prefill keeps
    constraint: Any = None                                # the reply's grammar (providerone.engine.grammar), or None
    penalties: Any = None                                 # active penalties (providerone.engine.penalties.Penalties)
    history: Any = None                                   # their state, made when a lane admits it (rank 0)
    background: bool = False                              # priority "background": after, and yielding to, the rest
    probabilities: Any = None
    carry: dict | None = None                             # the stats of the stream this one continues
    error: Exception | None = None                        # why a stream ended without finishing
    cancel: Any = None                                    # the request's threading.Event, set once its client leaves
    waiting: bool = False                                 # held out of rounds until its caches can grow
    done: bool = False
    rounds: int = 0
    min_rows: int = 0
    drafted: int = 0                                      # drafted rows its rounds verified, and the ones kept
    accepted: int = 0
    cached: int = 0
    # Host perf_counter timeline of one stream (0.0: not reached). TTFT decomposes contiguously into
    # queue_s | admit_s | fill_wait (admitted -> fill_started) | prefill wall (-> ready) | first token (-> first_taken).
    prefill_s: float = 0.0                                # host seconds enqueueing its prompt chunks
    prefill_device_s: float | None = None                 # GPU seconds of its prompt chunks (CUDA events), if timed
    prefill_marks: list | None = None                     # a timing decoder's unread chunk marks [(unit, events)]
    prefill_gpu: tuple | None = None                      # (ms, first event, last event) of its chunks read so far
    fill_started: float = 0.0                             # when a decoder first turned to its prompt
    started: float = 0.0                                  # when its last prompt chunk's result was read
    ready: float = 0.0                                    # when its prompt's logits were ready, where a decoder knows
    first_taken: float = 0.0                              # when its first token was taken (decode starts after it)
    finished: float = 0.0
    queued: float = field(default_factory=time.perf_counter)   # when it joined the waiting queue (continuing: again);
    #                                                       moved on by the admission work done meanwhile (admit_s)
    queue_s: float = 0.0                                  # seconds it waited there for a lane, held for memory included
    admit_s: float = 0.0                                  # seconds the scheduler spent admitting it (prefix lookup,
    #                                                       restores), failed (held) attempts included
    admitted: float = 0.0                                 # when a lane took it
    on_fill: Callable[[int], None] | None = None         # prompt rows its state holds, after each prefill pass
    token_limit: Callable[[Sequence[int], Sequence[int]], tuple[int, bool]] | None = None
    profile_epoch: int | None = None  # identity only; ProfileGate/queue own the request lifetime
    session: str | None = None        # the client's session id (OpenAI user / X-Session-Id): prefix pins only
    committed_output_tokens: int = 0                 # unique accepted output, a continuation's carried; not delivery

    def take(self, new: list[int], eos: Sequence[int] = ()) -> None:
        """Append a round's tokens and emit them; the stream ends at its count, an end token or a stop."""

        if first := not self.first_taken:
            self.first_taken = time.perf_counter()
        self.out.extend(new)
        self.context.extend(new)
        self.committed_output_tokens += len(new)
        self.accepted += max(0, len(new) - 1)             # a round's kept drafts come before its own token
        stop = bool(self.emit(new)) if self.emit is not None and new else False
        if self.error is not None or stop or len(self.out) >= self.count or self.out[-1] in eos:
            self.done = True
            self.finished = time.perf_counter()
        if first and self.emit is not None and new:
            time.sleep(FIRST_TOKEN_PAUSE_S)

    def counted(self, rows: int) -> None:
        self.rounds += 1
        self.drafted += rows - 1
        self.min_rows = rows if self.min_rows == 0 else min(self.min_rows, rows)

    def prefill_chunk(self, marks: list) -> None:
        """Fold one prompt chunk's completed unit events (``[(first unit, events)]``, in launch order) into the
        stream's GPU prompt time. The decoder calls it when its own cost-model read takes the chunk; ``stats`` folds
        the chunks still unread. Chunks fold oldest first, so the first and last events bound the prompt's span."""
        if self.prefill_marks is None or not any(m is marks for m in self.prefill_marks):
            return                                         # settled already (``stats``), or not this stream's
        self.prefill_marks = [m for m in self.prefill_marks if m is not marks]
        spent, first, last = self.prefill_gpu or (0.0, None, None)
        for _unit, events in marks:
            if len(events) > 1:
                spent += events[0].elapsed_time(events[-1])
                first, last = first or events[0], events[-1]
        self.prefill_gpu = (spent, first, last)

    def _settle_prefill(self) -> None:
        """Once its first token is taken (its last chunk's result was read, so every chunk's events completed):
        ``prefill_device_s`` and ``ready`` (its first chunk's start plus the GPU span from its first unit to its
        last, decode rounds between them included) from its chunk events. Reads completed events only (a query and
        elapsed times: no device wait); a chunk still running leaves both unknown."""
        if self.prefill_marks is None or not self.first_taken:
            return
        if any(len(events) > 1 and not events[-1].query() for chunk in self.prefill_marks for _u, events in chunk):
            return
        for chunk in list(self.prefill_marks):
            self.prefill_chunk(chunk)
        spent, first, last = self.prefill_gpu or (0.0, None, None)
        self.prefill_marks = self.prefill_gpu = None
        self.prefill_device_s = spent / 1000.0
        self.ready = self.started if first is None else self.fill_started + first.elapsed_time(last) / 1000.0

    def stats(self) -> dict:
        """The engine side of the reply's ``providerone`` block. ``decode_s`` runs from the first token taken to the
        end (0 for a stream that took none: cancelled or failed while filling); intervals of the timeline a decoder
        does not mark are left out. ``_first_token_at`` (a perf_counter time) is for the server's ``deliver_s``."""
        decode_s = max(self.finished - self.first_taken, 0.0) if self.first_taken else 0.0
        self._settle_prefill()
        own = {"prefill_s": round(self.prefill_s, 4), "decode_s": round(decode_s, 4),
               "rounds": self.rounds, "drafts": self.draft, "cached": self.cached, "min_rows": self.min_rows,
               "drafted": self.drafted, "accepted": self.accepted, "queue_s": round(self.queue_s, 4),
               "admit_s": round(self.admit_s, 4)}
        if self.fill_started and self.admitted:
            own["fill_wait_s"] = round(max(self.fill_started - self.admitted, 0.0), 4)
        if self.fill_started and self.ready and self.first_taken:
            own["prefill_wall_s"] = round(max(self.ready - self.fill_started, 0.0), 4)
            own["first_token_s"] = round(max(self.first_taken - self.ready, 0.0), 4)
        if self.prefill_device_s is not None:
            own["prefill_device_s"] = round(self.prefill_device_s, 4)
        if self.first_taken:
            own["_first_token_at"] = self.first_taken
        own["committed_output_tokens"] = self.committed_output_tokens
        if (admission := getattr(self, "dspark_admission", None)) is not None:
            own["dspark_admission"] = admission
            own["dspark_fallback"] = getattr(self, "dspark_fallback", None)
            if getattr(self, "dspark_shadow", False):
                own["dspark_shadow"] = True
        if (detail := getattr(self, "draft_detail", None)) is not None:       # DeepSeek-V4.1 draft diagnostics
            own["draft_detail"] = dict(detail)
        if (admission := getattr(self, "admission", None)) is not None:       # DeepSeek-V4.1's prefix placement
            own.update(admission)
        if self.carry is None:
            return own
        both = {k: round(self.carry.get(k, 0.0) + own.get(k, 0.0), 4) for k in CARRIED_TIMES
                if k in own or k in self.carry}
        both.update({k: self.carry[k] + own[k] for k in ("rounds", "drafted", "accepted")})
        rows = [r for r in (self.carry["min_rows"], own["min_rows"]) if r]
        if "draft_detail" in own:
            from providerone.families.deepseek_v4.cuda.draft_detail import carried
            both["draft_detail"] = carried(self.carry.get("draft_detail"), own["draft_detail"])
        first = {"_first_token_at": self.carry["_first_token_at"]} if "_first_token_at" in self.carry else {}
        first.update((k, self.carry[k]) for k in ADMISSION if k in self.carry)      # the reply's own prompt's
        return {**own, **both, **first, "cached": self.carry["cached"], "min_rows": min(rows, default=0)}

    def continued(self) -> "Stream":
        """The rest of this reply after it gave up its lane: the tokens already sent become prompt (context), and
        decoding goes on at the next position with the rest of the allowance. Sampling keys on absolute positions,
        so the continuation draws with the keys an uninterrupted run would; nothing sent is produced or sent again.
        Its prompt holds reply tokens, so it keeps no prompt point of its own (``publish``), as a gate's
        continuation; penalties count the sent tokens as reply; a stop-boundary callback sees them as its prefix.
        Only a text stream without a grammar or a forced reply continues (``Scheduler._yield`` picks no other)."""

        sent, limit, penalties = list(self.out), self.token_limit, self.penalties
        if penalties is not None and penalties.prompt_length is None:
            penalties = replace(penalties, prompt_length=len(self.prompt))
        return Stream([*self.prompt, *sent], self.count - len(sent), self.sampling, draft=self.draft, publish=False,
                      stop_eos=self.stop_eos, emit=self.emit,
                      token_limit=None if limit is None else lambda new, prefix: limit(new, [*sent, *prefix]),
                      background=self.background, probabilities=self.probabilities, penalties=penalties,
                      carry=self.stats(), cancel=self.cancel, profile_epoch=self.profile_epoch, session=self.session,
                      committed_output_tokens=self.committed_output_tokens)


# A continuation's times add to the stream it continues (the reply's first token stays the original's).
CARRIED_TIMES = ("prefill_s", "decode_s", "queue_s", "admit_s", "fill_wait_s", "prefill_wall_s", "prefill_device_s",
                 "first_token_s")
# What a decoder may record of a prompt's admission (``PrefixOwner.place``): whether it holds images, the host prefix
# tier's entries and the seconds the walks over them took.
ADMISSION = ("image", "host_entries", "host_scan_s")


def next_fill(filling: list[Stream]) -> Stream:
    """The queued prompt to prefill next: the oldest foreground one, else the oldest."""

    return next((s for s in filling if not s.background), filling[0])


def accept(tokens: Sequence[int], parents: Sequence[int], sampled: Sequence[int], room: int,
           eos: Sequence[int] = ()) -> tuple[list[int], int]:
    """The kept rows (root, then children equal to their parent's sample, <= ``room``, none past an end token)."""

    children: dict[tuple[int, int], int] = {}
    for row in range(1, len(tokens)):
        children.setdefault((parents[row], tokens[row]), row)
    path, terminal = [0], sampled[0]
    while len(path) < room and terminal not in eos:
        child = children.get((path[-1], terminal))
        if child is None:
            break
        path.append(child)
        terminal = sampled[child]
    return path, terminal


class PrefixCache:
    """Private prompt-end states by ids (never decoded rows: prefill and decode bits differ), newest last."""

    def __init__(self, keep: int = 8) -> None:
        self.keep = keep
        self.entries: list[tuple[list[int], Any, Any]] = []
        self.hit: set[tuple[int, ...]] = set()             # entries a later prompt resumed from

    def longest(self, prompt: Sequence[int]):
        """The longest entry the prompt strictly extends (one prompt token is always left to prefill), now newest."""

        best = None
        for entry in self.entries:
            ids = entry[0]
            if len(ids) < len(prompt) and list(prompt[:len(ids)]) == ids and (best is None or len(ids) > len(best[0])):
                best = entry
        return self._touch(best)

    def named(self, prompt: Sequence[int], length: int):
        """The entry holding the prompt's first ``length`` ids (a follower rank finds the leader's pick), now newest."""

        return self._touch(next((e for e in self.entries if len(e[0]) == length and list(prompt[:length]) == e[0]),
                                None))

    def _touch(self, entry):
        """A hit becomes the newest entry, so a shared system block outlives the prompts that reuse it."""

        if entry is not None:
            self.entries = [e for e in self.entries if e is not entry] + [entry]
            self.hit.add(tuple(entry[0]))
        return entry

    def add(self, ids: list[int], state: Any, snap: Any) -> None:
        """Newest last; past ``keep``, the oldest entry never resumed from goes first, else the oldest."""

        self.entries = [e for e in self.entries if e[0] != ids] + [(ids, state, snap)]
        while len(self.entries) > self.keep:
            self._drop(self.entries[:-1])

    def evict(self, among: list | None = None) -> bool:
        """Memory is short: drop the entry ``add`` would drop next (of ``among``); False when none is left."""

        among = self.entries if among is None else among
        if not among:
            return False
        self._drop(among)
        return True

    def _drop(self, among: list) -> None:
        cold = [e for e in among if tuple(e[0]) not in self.hit]
        gone = cold[0] if cold else among[0]
        self.entries = [e for e in self.entries if e is not gone]
        self.hit &= {tuple(e[0]) for e in self.entries}


class KVRoom:
    """One GPU's attention-cache bytes: a grow first evicts kept entries on other buffers, least recently used."""

    def __init__(self, cache: PrefixCache, budget: int) -> None:
        self.cache, self.budget = cache, int(budget)

    def __call__(self, st: Any, extra: int) -> None:
        while self.held(st) + extra > self.budget:
            if not self.cache.evict([e for e in self.cache.entries if e[1].kv is not st.kv]):
                return                      # only this conversation is left: the window was admitted for it

    def held(self, st: Any) -> int:
        """Bytes of every distinct attention buffer the state and the kept entries hold."""

        from .kv_arena import cache_allocation

        seen, total = set(), 0
        for kv in [st.kv, *(e[1].kv for e in self.cache.entries)]:
            for pair in kv:
                for t in pair or ():
                    base, amount = cache_allocation(t)
                    if base not in seen:
                        seen.add(base)
                        total += amount
        return total
