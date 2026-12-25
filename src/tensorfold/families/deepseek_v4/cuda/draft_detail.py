"""Optional DSpark draft diagnostics on rank 0's host (TENSORFOLD_DS41_DRAFT_DETAIL=1; off by default).

How drafts fare by the age of the stream's draft window (tokens since it last restarted), by vector width and by how
the lane was decided. It reads what a collected vector already holds on the host: no device work, no change to any
decision, frame or announcement. Counts only, never token ids or text.
"""

from __future__ import annotations

import os

from .dspark_head import WINDOW
from .dspark_weights import BLOCK

ENABLED = os.environ.get("TENSORFOLD_DS41_DRAFT_DETAIL") == "1"
AGES = (1, 4, 8, 16, 32, 64, WINDOW)                     # upper bounds of the cold ages, in tokens
FIELDS = ("rounds", "tokens", "drafts", "judged", "kept", "copies_judged", "copies_kept")


def _cell():
    return [0, 0, 0, [0] * BLOCK, [0] * BLOCK, 0, 0]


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

    def collected(self, s, width: int, at: int, chosen: int, drafts: int, kept: int, masked: bool,
                  tested: int = 0) -> None:
        """One lane of a collected vector: ``chosen`` tokens emitted, ``kept`` of its ``drafts`` verified ones."""
        start = getattr(s, "window_cold_from", None)
        age = None if start is None else at - start
        choice = ("grammar" if masked else ("rejection", "block")[tested - 1] if tested else
                  "sampled" if s.sampling is not None and s.sampling.temperature > 0 else "greedy")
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
        return out


def carried(before: dict | None, own: dict) -> dict:
    """A continuation's per-reply counts added to those of the stream it continues."""
    if before is None:
        return own
    return {k: before[k] + v if k.endswith(("_rounds", "_restarts")) else v for k, v in own.items()}
