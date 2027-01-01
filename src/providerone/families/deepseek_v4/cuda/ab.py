"""EXPERIMENT ONLY, never merge: verify frames of several variants in one server, taking turns by frame number.

PROVIDERONE_DS41_AB="base~g~d~old~gd_2~g_2~d_2~old_2~gd_3~g_3~d_3~old_3" lists the variants. "base" is the server as it
is: both of the draft experts' new kernels. A variant is a form, with _2, _3 ... for a further copy:

  old   both kernels as they were before
  g     the gate / up kernel new, the down kernel old
  d     the down kernel new, the gate / up kernel old
  gd    both new: base's code, at another place in memory
  d1    d with one down tile a warp instead of two
  gd1   gd with one down tile a warp instead of two

A kernel's place in memory alone moves a round by some tenths of a percent, hence the copies. prepare.sh put each variant's
native modules into PROVIDERONE_DS41_AB_EXT, compiled from the trees of the kernel bench, every variant's under a name of
its own. Old and new kernels read the same planes of codes; the old ones' scale planes (``planes``) take 53 MiB a GPU more.

Each variant past the first has captured shapes of its own at the vector widths of PROVIDERONE_DS41_AB_WIDTHS, for one
index class: the one that serves rows up to position PROVIDERONE_DS41_AB_END (default: the narrowest class). All other
frames are the server's own. A turn lasts PROVIDERONE_DS41_AB_BLOCK frames. Every rank numbers the frames alike, so all
ranks replay the same variant.

Rank 0 appends to PROVIDERONE_DS41_AB_OUT, for each frame: number, variant, width, rows, whether it ran ahead,
milliseconds from the end of the frame before to its own end (device time stamps; -1: not the next frame), and the tokens
accepted from it (-1: unknown). It writes 512 frames at a time and keeps the last 512 to 1,023 to itself."""

from collections import Counter
import importlib.util
import os
from pathlib import Path
import re

VARIANTS = [name.strip() for name in os.environ.get("PROVIDERONE_DS41_AB", "base").split("~")]
BLOCK = int(os.environ.get("PROVIDERONE_DS41_AB_BLOCK", "8"))
OUT = os.environ.get("PROVIDERONE_DS41_AB_OUT")
WIDTHS = tuple(int(width) for width in os.environ.get("PROVIDERONE_DS41_AB_WIDTHS", "1,2,4,8").split(","))
END = int(os.environ.get("PROVIDERONE_DS41_AB_END", "1"))
VARIANT_BYTES = 160 << 20       # KV memory given up for each variant's captures and buffers
WRITE = 512
# The bench's trees (arms.py) of a form's two kernels
FORMS = {"old": {"gate_up": "base", "down": "base"}, "g": {"gate_up": "new", "down": "base"},
         "d": {"gate_up": "base", "down": "new"}, "gd": {"gate_up": "new", "down": "new"},
         "d1": {"gate_up": "base", "down": "one"}, "gd1": {"gate_up": "new", "down": "one"}}
current = VARIANTS[0]
calls = Counter()       # (variant, kind): how often the variant's capture called for a native module of its own
modules = {}            # (variant, kind): that module


def choose(variant: str) -> None:
    """The shapes built and captured from now on belong to ``variant``."""
    global current
    current = variant


def form(variant: str) -> str:
    """Whose code ``variant`` runs."""
    if variant == "base":
        return "gd"
    return next((name for name in sorted(FORMS, key=len, reverse=True) if re.fullmatch(name + "(_[2-9])?", variant)), variant)


def install() -> None:
    """Load the modules of the variants that VARIANTS names, behind the server's own. Call it on one thread, before the first
    variant is built and outside a capture."""
    for variant in VARIANTS[1:]:
        if form(variant) not in FORMS:
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown variant {variant!r}")
        loaded = {}
        for kind, tree in FORMS[form(variant)].items():
            if tree not in loaded:
                file, = Path(os.environ["PROVIDERONE_DS41_AB_EXT"]).glob(f"{variant}__ol_parts_{tree}_*.so")
                # pybind11 hands out a module that it has under the name, so the copy's name differs in its package part
                spec = importlib.util.spec_from_file_location(f"{variant}.{file.stem.split('__', 1)[1]}", file)
                loaded[tree] = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(loaded[tree])
            modules[variant, kind] = loaded[tree]


def old_scales(words, group, steps):
    """The scale plane that the old kernels read, [tile][4 steps][lane][4] bytes with 1 past the last step, from the new
    one's [tile][``group`` steps][lane] words."""
    import torch

    from providerone.cuda.sm70.ds41_draft_experts import SCALE_BITS

    words = words.view(torch.int32).view(-1, steps // group, 32)
    fields = torch.stack([words >> SCALE_BITS * step & 31 for step in range(group)], 2).reshape(-1, steps, 32)
    fields = torch.nn.functional.pad(fields, (0, 0, 0, -steps % 4), value=1)
    return fields.view(-1, fields.shape[1] // 4, 4, 32).transpose(2, 3).contiguous().to(torch.uint8).reshape(-1)


def planes(bank):
    """The old kernels' scale planes of a ``ds41_draft_experts.Bank``, for gate / up and for down; the codes are the same."""
    from providerone.cuda.sm70 import ds41_draft_experts as de

    return (old_scales(bank.gate_up_scale, de.GATE_UP_GROUP, de.HIDDEN // 32),
            old_scales(bank.down_scale, de.DOWN_GROUP, de.INNER // 32))


def experts(bank, x, ids, probs, inner, rows, out) -> bool:
    """The three launches of ``Bank.__call__`` from the modules of the variant that is built; False: the server's own are
    to run."""
    first, second = modules.get((current, "gate_up")), modules.get((current, "down"))
    if first is None:
        return False
    trees = FORMS[form(current)]
    first.gate_up(x, ids, probs, bank.gate_up, bank.old[0] if trees["gate_up"] == "base" else bank.gate_up_scale, inner)
    second.down(inner, ids, probs, bank.down, bank.old[1] if trees["down"] == "base" else bank.down_scale, rows)
    first.combine(rows, probs, out)
    calls[current, "gate_up"] += 1
    calls[current, "down"] += 1
    return True


def turn(sequence: int) -> int:
    """The number of the variant that frame ``sequence`` runs."""
    return sequence // BLOCK % len(VARIANTS)


class Log:
    def __init__(self):
        self.rows, self.last = [], None

    def frame(self, sequence, shape, ahead):
        """Rank 0, right after frame ``sequence`` was launched as ``shape``."""
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        flags = torch.empty(shape._flags.shape, dtype=torch.bool, pin_memory=True)      # which row count the device chose
        flags.copy_(shape._flags, non_blocking=True)
        self.rows.append([sequence, shape.variant, shape, ahead, event, flags, None])
        if len(self.rows) >= 2 * WRITE and self.rows[WRITE][4].query():
            self.flush()

    def accepted(self, sequence, counts):
        """``counts``: the pinned host tensor in which the tokens accepted from frame ``sequence`` land."""
        for row in reversed(self.rows[-3:]):
            if row[0] == sequence:
                row[6] = counts

    def flush(self):
        done, self.rows = self.rows[:WRITE], self.rows[WRITE:]
        with open(OUT, "a") as out:
            for sequence, variant, shape, ahead, event, flags, counts in done:
                follows = self.last is not None and self.last[0] == sequence - 1
                ms = self.last[1].elapsed_time(event) if follows else -1.0
                size = shape.sizes[int(flags.int().argmax())]
                tokens = -1 if counts is None else int(counts.sum())
                out.write(f"{sequence},{variant},{shape.bucket},{size},{int(ahead)},{ms:.4f},{tokens}\n")
                self.last = sequence, event


log = Log() if OUT else None
