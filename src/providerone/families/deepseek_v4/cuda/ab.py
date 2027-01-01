"""EXPERIMENT ONLY, never merge: rounds of several variants in one server, taking turns by their number: verify frames, and
the ordinary rounds of 16, 24 and 32 streams.

PROVIDERONE_DS41_AB="base~turns~old~base2~turns2~old2" lists the variants. All are the product's code with another build of
the transition of a shared residual (``ds41_hc_quarter``), whose kernel for 13 rows or more has three forms:

  base   the head of branch many-rows: the sum's first two hops in FP16 with a scale a line, and turns
  turns  its first change alone: idle warps share the partial sums, one pass of dot products. The bits of old
  old    the kernel before both

Up to 12 rows all three run the same code. A digit makes a further copy of a form: a kernel's place in memory alone moves a
round by some tenths of a percent. prepare.sh put a file for each variant into PROVIDERONE_DS41_AB_EXT.

Each variant past the first has captured shapes of its own: verify frames at the vector widths of PROVIDERONE_DS41_AB_WIDTHS,
for the index class that serves rows up to position PROVIDERONE_DS41_AB_END (default: the narrowest), and ordinary rounds of
the sizes in PROVIDERONE_DS41_AB_ROUNDS, for the class of position PROVIDERONE_DS41_AB_ROUND_END. All other rounds are the
server's own. A turn lasts PROVIDERONE_DS41_AB_BLOCK rounds. Every rank numbers them alike, so all ranks replay the same variant.

Rank 0 appends to PROVIDERONE_DS41_AB_OUT, for each round: number (an ordinary one's from ROUND_BASE on), variant, width,
rows, whether it ran ahead, milliseconds from the end of the round before to its own end (device time stamps; -1: not the
next round), and the tokens accepted from it (-1: unknown, and ordinary rounds). It writes 512 rounds at a time and keeps the
last 512 to 1,023 to itself."""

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
ROUNDS = tuple(int(size) for size in os.environ.get("PROVIDERONE_DS41_AB_ROUNDS", "16,24,32").split(","))
ROUND_END = int(os.environ.get("PROVIDERONE_DS41_AB_ROUND_END", "32768"))
ROUND_BASE = 10 ** 9
VARIANT_BYTES = 160 << 20       # KV memory given up for each variant's captures and buffers
WRITE = 512
FORMS = ("base", "turns", "old")
current = VARIANTS[0]
eager = False           # the loss check's: steps of up to 64 rows that no graph replays share their residual as captured ones do
calls = Counter()       # variant: how often its capture called for a native module of its own
modules = {}            # variant: that module


def choose(variant: str) -> None:
    """The shapes built and captured from now on belong to ``variant``."""
    global current
    current = variant


def form(variant: str) -> str:
    """Whose kernel ``variant`` runs."""
    return variant.rstrip("0123456789")


def install() -> None:
    """Load the modules of the variants that VARIANTS names, behind the server's own, and let the wrapper's ``extension``
    follow ``current``; once. Call it on one thread, before the first variant is built and outside a capture."""
    if modules or len(VARIANTS) == 1:
        return
    for variant in VARIANTS[1:]:
        if not re.fullmatch("[a-z]+[2-9]?", variant) or form(variant) not in FORMS or variant == "base":
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown variant {variant!r}")
        file, = Path(os.environ["PROVIDERONE_DS41_AB_EXT"]).glob(f"{variant}__*.so")
        # pybind11 hands out a module that it has under the name, so the copy's name differs in its package part
        spec = importlib.util.spec_from_file_location(f"{variant}.{file.stem.split('__', 1)[1]}", file)
        modules[variant] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modules[variant])
    from providerone.cuda.sm70 import ds41_hc_quarter

    server = ds41_hc_quarter.extension()

    def extension():
        own = modules.get(current)
        if own is None:
            return server
        calls[current] += 1
        return own
    ds41_hc_quarter.extension = extension


def turn(sequence: int) -> int:
    """The number of the variant that round ``sequence`` runs."""
    return sequence // BLOCK % len(VARIANTS)


class Log:
    def __init__(self):
        self.rows, self.last = [], None

    def frame(self, sequence, shape, ahead):
        """Rank 0, right after verify frame ``sequence`` was launched as ``shape``."""
        import torch

        flags = torch.empty(shape._flags.shape, dtype=torch.bool, pin_memory=True)      # which row count the device chose
        self._add(sequence, shape, shape.bucket, ahead, flags)
        flags.copy_(shape._flags, non_blocking=True)

    def round(self, number, shape, ahead):
        """Rank 0, right after the ordinary round ``number`` was launched as ``shape``."""
        self._add(ROUND_BASE + number, shape, shape.count, ahead, None)

    def _add(self, sequence, shape, width, ahead, flags):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.rows.append([sequence, shape, width, ahead, event, flags, None])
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
            for sequence, shape, width, ahead, event, flags, counts in done:
                follows = self.last is not None and self.last[0] == sequence - 1
                ms = self.last[1].elapsed_time(event) if follows else -1.0
                size = width if flags is None else shape.sizes[int(flags.int().argmax())]
                tokens = -1 if counts is None else int(counts.sum())
                out.write(f"{sequence},{shape.variant},{width},{size},{int(ahead)},{ms:.4f},{tokens}\n")
                self.last = sequence, event


log = Log() if OUT else None
