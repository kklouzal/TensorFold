"""A forced tool call opens a call; a thinking budget closes the think block, alike in every round kind."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

from providerone.markup_lex import CALL_MARKS, structural_marker

_ANSWER, _LEAD, _NAME, _DONE = range(4)


def call_format(rendered: str, name: str, openers: Sequence[str]) -> tuple[str, str, str] | None:
    """Derive the rendered probe call's opener, lead and name-ending mark.

    Schemas can repeat the probe name before or after the historical call.
    Only its first occurrence within an open call belongs to that call's
    header; closing markup ends that scope. A trailing generation opener
    without a name must not hide the preceding probe. Discovery is linear
    in the rendered text and runs only when preparing a template's gate.
    """
    markers = tuple(opener for opener in openers if opener)
    if not name or not markers:
        return None
    closers = tuple(closer for opener, closer in CALL_MARKS if opener in markers)
    pattern = "|".join(re.escape(token) for token in (*markers, *closers, name))
    opened = result = None
    for match in re.finditer(pattern, rendered):
        token = match.group()
        if token in markers:
            opened = token, match.end()
        elif token in closers:
            opened = None
        elif opened is not None:
            opener, start = opened
            result = opener, rendered[start:match.start()], rendered[match.end():match.end() + 1]
            opened = None  # later copies in arguments are not function names
    return result


class CallGate:
    """Outside a think block the answer opens a call to an offered tool; each fix reads only earlier tokens."""

    # a breaking token becomes the opener (then the lead), or the rest of the offered name its prefix starts

    def __init__(self, opener: int, blank: Callable[[int], bool], *, think_open: int = -1, think_end: int = -1,
                 armed: bool = True, text: Callable[[int], str] | None = None,
                 encode: Callable[[str], list[int]] | None = None, lead: str = "", names: Sequence[str] = (),
                 tail: str = "", decode=None) -> None:
        self.opener, self.blank = int(opener), blank
        self.decode, self._written, self.intent = decode, [], None
        self.think_open, self.think_end = int(think_open), int(think_end)
        self.think_closer = (decode([self.think_end], skip_special_tokens=False)
                             if decode is not None and self.think_end >= 0 else None)
        self.text, self.encode = text, encode
        self.lead, self.names, self.tail = lead, [n for n in names if n], tail
        native_opener = decode([self.opener], skip_special_tokens=False) if decode is not None and self.opener >= 0 else ""
        self.thinking_headers = tuple(native_opener + lead + name + tail for name in self.names) if lead and tail else ()
        # (armed, phase, text of the lead or name so far); unarmed: the prompt left a think block open
        self.state: tuple[bool, int, str] = (bool(armed), _ANSWER, "")

    @classmethod
    def after_prompt(cls, prompt: Sequence[int], opener: int, blank: Callable[[int], bool], *, think_open: int = -1,
                     think_end: int = -1, thinking: bool = False, **named: Any) -> CallGate:
        """A gate held while ``prompt`` leaves a think block open (its last opener after its last end)."""

        last = {int(t): i for i, t in enumerate(prompt) if int(t) in (think_open, think_end)}
        held = (think_end >= 0 and thinking) or (min(think_open, think_end) >= 0
                   and last.get(think_open, -1) > last.get(think_end, -1))
        return cls(opener, blank, think_open=think_open, think_end=think_end, armed=not held, **named)

    @property
    def done(self) -> bool:
        return self.state[1] == _DONE

    @property
    def watching(self) -> bool:
        """Whether the next token can be cut (the one-token paths read it only then)."""

        armed, phase, _ = self.state
        return phase in (_LEAD, _NAME) or (phase == _ANSWER and armed)

    def _ends(self, char: str) -> bool:
        return char.isspace() or (char == self.tail if self.tail else char in "<>{}\"'(),")

    def _step(self, state: tuple[bool, int, str], token: int, prefix=()) -> tuple[tuple[bool, int, str], list[int] | None]:
        """(the state after ``token``, or the tokens that replace it when it breaks the call)."""

        armed, phase, seen = state
        if phase == _ANSWER:
            if not armed:
                closed = token == self.think_end and (
                    self.intent.confirmation_index([*prefix, token]) == len(prefix) if self.intent is not None else
                    self.decode is None or structural_marker(
                        self.decode([*self._written, *prefix, token], skip_special_tokens=False), self.think_closer,
                        call_headers=self.thinking_headers))
                return (closed, _ANSWER, ""), None
            if token == self.think_open:
                return (False, _ANSWER, ""), None
            if token == self.opener:
                return (True, _LEAD, ""), None
            if self.blank(token):
                return state, None
            fix = self.encode(self.lead) if self.encode is not None and self.names and self.lead else []
            return state, [self.opener, *fix]
        if phase == _DONE or self.text is None or not self.names:
            return (armed, _DONE, ""), None
        written, owed = seen + self.text(token), ""       # owed: the lead this token was due to finish
        if phase == _LEAD:
            if self.lead.startswith(written):
                full = len(written) == len(self.lead)
                return (armed, _NAME if full else _LEAD, "" if full else written), None
            if not written.startswith(self.lead):
                return state, self.encode(self.lead[len(seen):])
            owed, seen, written = self.lead[len(seen):], "", written[len(self.lead):]
        end = next((i for i, c in enumerate(written) if self._ends(c)), len(written))
        if end == len(written) and any(n.startswith(written) for n in self.names):
            return (armed, _NAME, written), None
        if end < len(written) and written[:end] in self.names:
            return (armed, _DONE, ""), None
        name = next((n for n in self.names if n.startswith(seen)), None)
        fix = [] if name is None or self.encode is None else self.encode(owed + name[len(seen):] + self.tail)
        return ((armed, _DONE, ""), None) if not fix else (state, fix)

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        """(index in the next committed ``tokens`` a fix replaces, the fix: its first token there, the rest forced)."""

        state = self.state
        prefix = []
        for i, token in enumerate(int(t) for t in tokens):
            if state[1] == _DONE:
                return None
            state, fix = self._step(state, token, prefix)
            prefix.append(token)
            if fix:
                return i, fix
        return None

    def observe(self, token: int) -> None:
        """Follow a committed token (a fix's tokens included): the call's name ends the gate's work."""

        if not self.done:
            state, fix = self._step(self.state, int(token))
            self.state = state if fix is None else (state[0], _DONE, "")     # off script: stop constraining
            if self.done or self.state[0]:
                self._written.clear()
            elif self.decode is not None:
                self._written.append(int(token))

    def force_think_close(self):
        if not self.done and self.state[1] == _ANSWER:
            self.state = (True, _ANSWER, "")
            self._written.clear()


class ThinkBudget:
    """The lane engine's thinking budget and thinking loop guard: the ``budget``-th token of a reply still thinking
    becomes ``close`` (``budget`` <= 0: no count limit), and so does the first token after ``loop`` (a
    ``thought_loop.ThoughtLoop``, or None) finds the thought repeating itself.

    ``loop`` reads committed tokens only (``observe``), and only while the thought is open: from the start when there
    is no ``intent`` or the intent knows no thought openers (the reply starts inside its think block, as the budget
    assumes), else once the intent has seen the reply (or prompt) open its thought. ``cut`` stays free of side
    effects on it: a cut can lose to another gate's earlier cut or to the reply's cap."""

    def __init__(self, budget: int, close: Sequence[int], think_end: int, *, stop_ids=(), decode=None,
                 loop=None) -> None:
        self.budget, self.close, self.think_end = int(budget), [int(t) for t in close], int(think_end)
        self.count, self.open = 0, True
        self.stop_ids = frozenset(stop_ids)
        self.decode, self.intent, self._confirmed_stop = decode, None, None
        self.think_closer = decode([self.think_end], skip_special_tokens=False) if decode is not None else None
        self._written = []
        self.loop = loop
        self.loop_rule: str | None = None    # the rule ``loop`` fired by: the next cut closes the thought

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        """(index in the next committed ``tokens`` the close replaces, the close), as ``CallGate.cut``."""

        if not self.open:
            return None
        if self.intent is not None and not self.intent.budget_relevant(tokens):
            return None
        confirmed = self.intent.confirmation_index(tokens) if self.intent is not None else None
        self._confirmed_stop = None
        for i, token in enumerate(tokens):
            if (int(token) in self.stop_ids or i == confirmed
                    or self.intent is None and self._closed(int(token), tokens[:i])):
                self._confirmed_stop = self.count + i
                return None
            if self.loop_rule is not None or 0 < self.budget <= self.count + i + 1:
                return i, list(self.close)
        return None

    def _closed(self, token, prefix=()):
        return token == self.think_end and (self.decode is None or structural_marker(
            self.decode([*self._written, *prefix, token], skip_special_tokens=False), self.think_closer))

    def force_think_close(self):
        self.open = False
        self._written.clear()

    def observe(self, token: int) -> None:
        index = self.count
        self.count += 1
        if self.open and (index == self._confirmed_stop or int(token) in self.stop_ids
                          or self.intent is None and self._closed(int(token))):
            self.open = False
            self._written.clear()
        elif self.open:
            if self.decode is not None:
                self._written.append(int(token))
            if self.loop is not None and self.loop_rule is None and (
                    self.intent is None or not self.intent.think_starts or self.intent.opened_thought):
                self.loop_rule = self.loop.feed(int(token))


def generate_gated(generate: Callable[[list[int], int, Callable[[list[int]], bool]], Any], prompt: Sequence[int],
                   max_tokens: int, gates: Sequence[Any], on_tokens: Callable[[list[int]], bool], *,
                   on_think_close: Callable[[int], None] | None = None) -> Any:
    """Decode with ``gates``: at a cut go on from the prompt, reply and fix, or (a ``replay`` gate) run the prompt again.
    The first run gets its own list of the prompt, or the prompt itself when it is a tuple (immutable: nothing to
    protect, and a long prompt is not copied)."""

    reply: list[int] = []
    owed: list[int] = []                         # a replay's tokens already sent (a ``replay`` gate's cut)
    state = {"cut": False, "stopped": False, "replay": False}

    def take(new: list[int]) -> bool:
        if state["cut"] or state["stopped"]:
            return True                          # an engine that decodes on after a stop: the rest is not the reply
        if owed:                                 # a replay writes the tokens it sent before again first: not resent
            k = min(len(owed), len(new))
            if list(new[:k]) != owed[:k]:
                raise RuntimeError("a replay after a yield differs from the reply it sent")
            del owed[:k]
            new = list(new[k:])
            if not new:
                return False
        hits = [(hit, getattr(gate, "replay", False), gate) for gate in gates if (hit := gate.cut(new)) is not None]
        forced_at = None
        if hits:
            (at, fix), replay, selected = min(hits, key=lambda h: (h[0][0], h[1]))   # the earliest; a fix before a replay
            new, state["cut"], state["replay"] = [*new[:at], *fix][:max_tokens - len(reply)], True, replay
            if isinstance(selected, ThinkBudget) and selected.think_end in fix:
                close_at = at + fix.index(selected.think_end)
                if close_at < len(new):
                    forced_at = close_at
                    if on_think_close is not None:
                        on_think_close(len(reply) + close_at)
        for index, token in enumerate(new):
            for gate in gates:
                gate.observe(token)
            if index == forced_at:
                for gate in gates:
                    if isinstance(gate, (ThinkBudget, CallGate)):
                        gate.force_think_close()
        reply.extend(new)
        state["stopped"] = bool(on_tokens(new))
        return state["stopped"] or state["cut"]

    anchor = 0                                   # reply tokens in the current run's prompt
    runs = [generate(prompt if type(prompt) is tuple else list(prompt), max_tokens, take)]
    while state["cut"] and not state["stopped"] and len(reply) < max_tokens:
        state["cut"] = False
        if state["replay"]:                      # from the same prompt again: its reply comes back token for token
            owed[:] = reply[anchor:]
        else:                                    # on from the reply and the fix
            anchor = len(reply)
        runs.append(generate([*prompt, *reply[:anchor]], max_tokens - anchor, take))
    return merge_run_stats(runs)


# Engine stats a reply's runs add up: times and counts of every run.
ADDITIVE_STATS = frozenset({"prefill_s", "decode_s", "queue_s", "rounds", "drafted", "accepted",
                            "committed_output_tokens", "admit_s", "fill_wait_s", "prefill_wall_s", "prefill_device_s",
                            "first_token_s"})
# Per-run rates: a sum of rates is no rate. The server derives the reply's ``decode_tps`` from the summed ``decode_s``.
RATE_STATS = frozenset({"decode_tps", "tokens_per_round"})


def merge_run_stats(runs: Sequence[Any]) -> Any:
    """One reply's engine stats from its runs' (a gate's continuations or replays): additive times and counts sum;
    ``min_rows`` is the smallest nonzero width; ``cached`` is the first run's (the reply counts its prompt once: a
    continuation re-reading its own prompt from the cache is not a further cached prompt token); ``output_ownership``
    (one engine sequence's mailbox record) becomes the list of every run's record; rates are dropped; any other key
    keeps its first run's value."""

    stats = dict(runs[0] or {})
    if len(runs) == 1:
        return stats
    for key in RATE_STATS:
        stats.pop(key, None)
    owners = [run["output_ownership"] for run in runs if isinstance(run, dict) and "output_ownership" in run]
    if owners:
        stats["output_ownership"] = owners
    for run in runs[1:]:
        for key, value in (run or {}).items():
            number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if key == "min_rows" and number:
                rows = [r for r in (stats.get(key), value) if isinstance(r, (int, float)) and r]
                stats[key] = min(rows, default=0)
            elif key in ADDITIVE_STATS and number and isinstance(stats.get(key), (int, float)):
                stats[key] = stats[key] + value
            elif key not in RATE_STATS and key not in ("output_ownership", "cached"):
                stats.setdefault(key, value)
    return stats


__all__ = ["CallGate", "ThinkBudget", "call_format", "generate_gated", "merge_run_stats"]
