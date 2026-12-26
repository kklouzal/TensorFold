"""Optional DSpark draft diagnostics on rank 0's host (TENSORFOLD_DS41_DRAFT_DETAIL=1; off by default).

How drafts fare by the age of the stream's draft window (tokens since it last restarted), by vector width and by how
the lane was decided. It reads what a collected vector already holds on the host: no device work, no change to any
decision, frame or announcement. Counts only, never token ids or text.

``copies`` asks what a stream's staged copy (``copy_ahead``) was worth while the reply followed it (``CopyWatch``).
"""

from __future__ import annotations

import os

from .dspark_head import WINDOW
from .dspark_weights import BLOCK

ENABLED = os.environ.get("TENSORFOLD_DS41_DRAFT_DETAIL") == "1"
AGES = (1, 4, 8, 16, 32, 64, WINDOW)                     # upper bounds of the cold ages, in tokens
FIELDS = ("rounds", "tokens", "drafts", "judged", "kept", "copies_judged", "copies_kept")
LONG_MATCH = 16             # a copy of this many tokens could be drafted without asking the head (proposed, not built)
GROUPS = 32                 # replies are dealt into this many groups, whose spread gives a reader the error of any ratio
# By group. rounds .. extended: every round of a width that can copy, its tokens, and those that verified copied drafts
# (more than the head's). long, long_five: rounds that verified five drafts of the head behind a long match, and those that
# kept all five. trials .. replaced_extended: ``CopyWatch``.
GROUP_FIELDS = ("rounds", "tokens", "extended", "long", "long_five", "trials", "replaced", "replaced_extended")
STEP_FIELDS = ("steps", "held", "left", "left_right")


def _cell():
    return [0, 0, 0, [0] * BLOCK, [0] * BLOCK, 0, 0]


def _copy_cell():
    return {"steps": {length: {name: [0] * BLOCK for name in STEP_FIELDS} for length in ("short", "long")},
            "head_by_text": {}, "groups": [[0] * len(GROUP_FIELDS) for _ in range(GROUPS)]}


class CopyWatch:
    """One stream's rounds whose text's future is still open.

    ``waiting``: (anchor position, the tokens that the copy tells behind it, the head's drafts kept there, cell) of rounds
    behind a long match: how many of those tokens the reply goes on to repeat is known once it has left them. The target
    draws the reply the same way whatever was drafted, so that count is what drafting the text itself would have kept there.

    ``trial``: one such round after another, none inside the text of the one before: a frame that drafts the text would
    stand for the rounds that made the same tokens, a round that made only some of them for that part of it."""

    def __init__(self, group: int):
        self.group, self.end, self.waiting, self.trial, self.rounds = group, None, [], None, []


def age_label(age: int | None) -> str:
    """``warm``: the window never restarted cold; ``refilled``: it did and is full again; else its tokens so far."""
    if age is None:
        return "warm"
    low = 0
    for high in AGES:
        if age < high:
            return str(low) if high == low + 1 else f"{low}-{high - 1}"
        low = high
    return "refilled"


class DraftDetail:
    def __init__(self):
        self.by_window: dict[tuple[int, str], list] = {}  # (vector width, ``age_label``)
        self.by_choice: dict[tuple[int, str], list] = {}  # (vector width, greedy / sampled / rejection / block / grammar)
        self.copies: dict[tuple[int, str], dict] = {}     # the same keys, for widths that can copy
        self.watched = 0                                  # streams so far

    @staticmethod
    def admitted(s) -> None:
        s.window_cold_from = None
        p = s.sampling
        greedy = p is None or not p.temperature > 0
        s.draft_detail = {
            "drafted_rounds": 0, "cold_rounds": 0, "cold_restarts": 0, "grammar_rounds": 0, "rejection": 0,
            "grammar": int(s.constraint is not None),
            "policy": "greedy" if greedy else ",".join(
                f"{name}{getattr(p, key, None)}" for name, key in (
                    ("t", "temperature"), ("p", "top_p"), ("k", "top_k"), ("m", "min_p")))}

    @staticmethod
    def restarted(s, at: int, start: int) -> None:
        """The stream's window now reads rows from ``start`` on; its next anchor is ``at``."""
        if start > max(0, at - WINDOW):                   # it lacks rows a full window would have
            s.window_cold_from = start
            if (own := getattr(s, "draft_detail", None)) is not None:
                own["cold_restarts"] += 1

    @staticmethod
    def _choice(s, masked: bool, tested: int) -> str:
        return ("grammar" if masked else ("rejection", "block")[tested - 1] if tested else
                "sampled" if s.sampling is not None and s.sampling.temperature > 0 else "greedy")

    @staticmethod
    def matched(source) -> int:
        return source.matched(LONG_MATCH)

    @staticmethod
    def staged(live, slots) -> tuple:
        """At a vector's launch, by lane: (position of its first token, tokens, tokens matched before them) of the copy the
        frame reads, or None."""
        return tuple((*s.copied, s.copy_matched) if s.slot in slots and getattr(s, "copied", None) and s.copied[1] else None
                     for s in live)

    def copied(self, s, width: int, at: int, chosen: int, drafts, kept: int, depth: int, staged, masked: bool,
               tested: int = 0) -> None:
        """One lane of a collected vector that could copy, once its ``chosen`` tokens are in the reply: the vector had its
        anchor at position ``at`` and verified ``drafts``, of which it kept ``kept``; ``staged``: ``DraftDetail.staged``."""
        if depth <= BLOCK:
            return
        key = width, self._choice(s, masked, tested)
        cell = self.copies.get(key)
        if cell is None:
            cell = self.copies[key] = _copy_cell()
        watch = getattr(s, "copy_watch", None)
        if watch is None:
            watch = s.copy_watch = CopyWatch(self.watched % GROUPS)
            self.watched += 1
        if watch.end != at:                               # rounds without drafts lie between: a trial would miss them
            watch.trial, watch.rounds = None, []
        watch.end = at + chosen
        extended = len(drafts) > BLOCK
        group = cell["groups"][watch.group]
        group[0] += 1
        group[1] += chosen
        group[2] += extended
        out, prompt = s.out, len(s.prompt)                # out[k - prompt]: the token at position k
        told = ()
        if staged is not None:
            base, tokens, matched = staged
            known = at + 1 - base                         # of the staged tokens, those up to the anchor
            if 0 <= known < len(tokens) and out[base - prompt:at + 1 - prompt] == list(tokens[:known]):
                told = tokens[known:known + depth]
        if told:
            long = matched + known >= LONG_MATCH
            steps = cell["steps"]["long" if long else "short"]
            for j in range(min(BLOCK, len(drafts), chosen, len(told))):
                steps["steps"][j] += 1
                right = out[at + 1 + j - prompt] == told[j]
                if drafts[j] == told[j]:
                    if not right:
                        break
                    steps["held"][j] += 1
                else:
                    steps["left"][j] += 1
                    steps["left_right"][j] += right
                    break
            if long:
                if len(drafts) >= BLOCK:
                    group[3] += 1
                    group[4] += kept >= BLOCK
                    watch.waiting.append((at, told, min(kept, BLOCK), cell))
                if watch.trial is None:
                    watch.trial = at, told, group
        if watch.trial is not None:
            watch.rounds.append((at, chosen, extended))

        def repeated(anchor, text):
            """How many of ``text`` the reply repeats behind ``anchor``; None: not known yet."""
            after = out[anchor + 1 - prompt:anchor + 2 + len(text) - prompt]
            same = next((k for k, (a, b) in enumerate(zip(after, text)) if a != b), min(len(after), len(text)))
            return same if same < len(after) or s.done else None

        waiting, watch.waiting = watch.waiting, []
        for entry in waiting:
            anchor, text, head, own = entry
            if (same := repeated(anchor, text)) is None:
                watch.waiting.append(entry)
            else:
                table = own["head_by_text"]
                table[head, same] = table.get((head, same), 0) + 1
        if watch.trial is not None and (same := repeated(*watch.trial[:2])) is not None:
            end, group = watch.trial[0] + 1 + same, watch.trial[2]
            group[5] += 1
            for start, tokens, wide in watch.rounds:
                group[7 if wide else 6] += max(0, min(start + tokens, end) - start) / tokens
            watch.trial, watch.rounds = None, []

    def collected(self, s, width: int, at: int, chosen: int, drafts: int, kept: int, masked: bool,
                  tested: int = 0) -> None:
        """One lane of a collected vector: ``chosen`` tokens emitted, ``kept`` of its ``drafts`` verified ones."""
        start = getattr(s, "window_cold_from", None)
        age = None if start is None else at - start
        choice = self._choice(s, masked, tested)
        # A draft is judged when every draft before it was kept and the reply had not ended there.
        judged = min(drafts, chosen)
        for table, key in ((self.by_window, (width, age_label(age))), (self.by_choice, (width, choice))):
            cell = table.get(key)
            if cell is None:
                cell = table[key] = _cell()
            cell[0] += 1
            cell[1] += chosen
            cell[2] += drafts
            for j in range(min(judged, BLOCK)):
                cell[3][j] += 1
            for j in range(min(kept, BLOCK)):
                cell[4][j] += 1
            cell[5] += max(0, judged - BLOCK)
            cell[6] += max(0, kept - BLOCK)
        own = getattr(s, "draft_detail", None)
        if own is not None:
            own["drafted_rounds"] += 1
            own["cold_rounds"] += age is not None and age < WINDOW
            own["grammar_rounds"] += masked
            own["rejection"] = tested

    def record(self) -> dict:
        """The ``/stats`` form, its own copy: table -> width -> label -> counts."""
        out = {}
        for name in ("by_window", "by_choice"):
            table = out[name] = {}
            for (width, label), cell in sorted(getattr(self, name).copy().items()):
                table.setdefault(str(width), {})[label] = dict(zip(
                    FIELDS, (list(v) if isinstance(v, list) else v for v in cell), strict=True))
        table = out["copies"] = {}
        for (width, choice), cell in sorted(self.copies.copy().items()):
            joint = cell["head_by_text"].copy()
            most = max((same for _, same in joint), default=0)
            table.setdefault(str(width), {})[choice] = {
                "steps": {length: {name: list(row) for name, row in rows.items()} for length, rows in cell["steps"].items()},
                # [the head's drafts kept][the copied tokens that the reply repeated]: rounds behind a long match
                "head_by_text": [[joint.get((head, same), 0) for same in range(most + 1)] for head in range(BLOCK + 1)],
                "group_fields": list(GROUP_FIELDS), "groups": [[round(v, 4) for v in row] for row in cell["groups"]]}
        return out


def carried(before: dict | None, own: dict) -> dict:
    """A continuation's per-reply counts added to those of the stream it continues."""
    if before is None:
        return own
    return {k: before[k] + v if k.endswith(("_rounds", "_restarts")) else v for k, v in own.items()}
