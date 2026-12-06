"""Find template message boundaries used as prefix resume points."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class PrefillPlan:
    """The token patterns for system-block and assistant prefix resume points."""

    def __init__(self, step: int = 2048, openers: Sequence[int] = (), min_chunk: int = 256,
                 assistant: Sequence[int] = ()) -> None:
        self.step = int(step)
        self.openers = tuple(sorted({int(t) for t in openers}))          # any message's first token
        self.assistant = tuple(int(t) for t in assistant)                # the tokens that open an assistant message
        self.min_chunk = int(min_chunk)
        if self.step < 1 or self.min_chunk < max(1, len(self.assistant)) or (
                (self.openers or self.assistant) and self.min_chunk > self.step):
            raise ValueError("step >= 1 and len(assistant) <= min_chunk <= step required")

    def points(self, ids: Any) -> list[int]:
        """Resume points: assistant message starts, and the second message's (where sessions share a system block)."""

        found: set[int] = set()
        if self.openers:
            at = np.flatnonzero(np.isin(ids, self.openers))
            if len(at) > 1:
                found.add(int(at[1]))
        k, n = len(self.assistant), len(ids)
        if k and n >= k:
            hit = np.ones(n - k + 1, dtype=bool)
            for j, token in enumerate(self.assistant):
                hit &= ids[j:n - k + 1 + j] == token
            found.update(np.flatnonzero(hit).tolist())
        return sorted(q for q in found if q > 0)


def message_markers(tokenizer: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(the special tokens that open a message, the tokens that open an assistant message) in this chat template."""

    if getattr(type(tokenizer), "message_markers", None) is not None:     # markers the probe cannot see (not special)
        return tokenizer.message_markers
    from tensorfold.server.text import render_prompt_ids, template_late_system

    decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}
    special = {int(i) for i, t in decoder.items() if getattr(t, "special", False)}
    special |= {int(i) for i in (getattr(tokenizer, "all_special_ids", None) or ())}
    late = template_late_system(tokenizer)
    pieces: dict[str, list[list[int]]] = {"user": [], "assistant": []}
    parted: list[tuple[list[int], list[int], str]] = []      # renders that change the end of the one before
    for words in (("Alpha", "Beta", "Gamma", "Delta"), ("one two", "three four", "five six", "seven eight")):
        talk = [{"role": role, "content": text} for role, text in zip(("user", "assistant") * 2, words)]
        for thinking in (False, True):
            def render(k: int, generate: bool = False) -> list[int]:
                return render_prompt_ids(tokenizer, talk[:k], enable_thinking=thinking, late_system=late,
                                         add_generation_prompt=generate)

            try:
                renders = [render(k) for k in (1, 2, 3, 4)]
                generation = [(render(1), render(1, True)), (render(3), render(3, True))]
            except Exception:  # noqa: BLE001 - a template that cannot render the probe gets the grid alone
                return (), ()
            pairs = [(renders[0], renders[1], "assistant"), (renders[1], renders[2], "user"),
                     (renders[2], renders[3], "assistant"), *((a, b, "assistant") for a, b in generation)]
            for before, after, role in pairs:
                if len(after) > len(before) and after[:len(before)] == before:
                    pieces[role].append([int(t) for t in after[len(before):]])
                else:
                    parted.append((before, after, role))
    # templates can render the last reply differently; new messages start at the next opener past the diff
    openers = _openers(pieces, special)
    for before, after, role in parted:
        split = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
        starts = [i for i in range(split, len(after)) if after[i] in openers]
        if len(starts) == 1:
            pieces[role].append([int(t) for t in after[starts[0]:]])
    if not pieces["user"] or not pieces["assistant"]:
        return (), ()
    openers = _openers(pieces, special)
    header, user = _common(pieces["assistant"]), _common(pieces["user"])
    cut = next((i for i, t in enumerate(header) if i >= len(user) or user[i] != t), None)
    assistant = tuple(header[:cut + 1]) if cut is not None and header and header[0] in special else ()
    return openers, assistant


def _openers(pieces: dict[str, list[list[int]]], special: set[int]) -> tuple[int, ...]:
    """The special tokens every piece of a role starts with."""

    return tuple(sorted({group[0][0] for group in pieces.values()
                         if group and group[0][0] in special and all(p[0] == group[0][0] for p in group)}))


def _common(pieces: list[list[int]]) -> list[int]:
    """The longest prefix every piece shares."""

    first = pieces[0]
    n = min(len(p) for p in pieces)
    return next((first[:i] for i in range(n) if any(p[i] != first[i] for p in pieces)), first[:n])


__all__ = ["PrefillPlan", "message_markers"]
