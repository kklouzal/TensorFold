"""EXPERIMENT ONLY, never merge: rounds of several variants in one server, taking turns by round number.

PROVIDERONE_DS41_AB="base~quarter~old~old_2~quarter_2..." lists the variants. "base" is the server as it is: the GPUs of a
half share the router's projection. A variant is a form, with _2, _3 ... for a further copy:

  quarter   base's code, its router (``ds41_route``) at another place in memory
  old       the router before, of speed-20261231 (b2c7b97c): every GPU multiplies the whole gate; a native module of its own

A kernel's place in memory alone moves a round by some tenths of a percent, hence the copies. prepare.sh put each variant's
router into PROVIDERONE_DS41_AB_EXT, the server's own file or the one before under a name of its own.

Two kinds of rounds take turns, each numbered for itself, alike on every rank, so all ranks replay the same variant:

  drafted    verify frames, at the vector widths of PROVIDERONE_DS41_AB_WIDTHS, for the index class that serves rows up to
             position PROVIDERONE_DS41_AB_END (default: the narrowest class)
  ordinary   rounds without drafts, at the batches of PROVIDERONE_DS41_AB_ORDINARY, for the class that serves position
             ORDINARY_END: the load's prompts have 8,192 tokens and some

All others are the server's own. A turn lasts PROVIDERONE_DS41_AB_BLOCK rounds.

Rank 0 appends to PROVIDERONE_DS41_AB_OUT, for each round: number (ordinary rounds: from ORDINARY on), variant, width, rows,
whether it ran ahead, milliseconds from the end of the round before to its own end (device time stamps; -1: not the next
round), and the tokens accepted from it (-1: unknown). It writes 512 rounds at a time and keeps the last 512 to 1,023 to
itself."""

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
BATCHES = tuple(int(batch) for batch in os.environ.get("PROVIDERONE_DS41_AB_ORDINARY", "16,24,32").split(",") if batch)
ORDINARY_END = 8193
VARIANT_BYTES = 160 << 20       # KV memory given up for the verify captures and buffers of each variant,
BATCH_BYTES = 10 << 20          # and for each of its ordinary captures: the bound of the server's own (GRAPH_EACH_BYTES)
ORDINARY = 10 ** 9              # the log's number of the first ordinary round
WRITE = 512
FORMS = "quarter", "old"
current = VARIANTS[0]
calls = Counter()       # (variant, form of the router): how often the variant's capture called for its native module
modules = {}            # variant: its router's native module


def choose(variant: str) -> None:
    """The shapes built and captured from now on belong to ``variant``."""
    global current
    current = variant


def form(variant: str) -> str:
    """Whose code ``variant`` runs."""
    return "quarter" if variant == "base" else re.sub(r"_\d+$", "", variant)


def copy_of(variant: str, file: str) -> Path:
    """Where the copy of the native module ``file`` for ``variant`` lies."""
    return Path(os.environ["PROVIDERONE_DS41_AB_EXT"]) / f"{variant}__{Path(file).name}"


class Old:
    """The binding of the router before, which knows no mailbox."""

    def __init__(self, native):
        self.native, self.PARTS = native, native.PARTS

    def route(self, *operands):
        if operands[-1] is not None:
            raise RuntimeError("the router before was given the mailbox")
        self.native.route(*operands[:-1])


def install() -> None:
    """Load the variants' modules, behind the server's own, and let the wrapper's ``extension`` follow ``current``. Once, on one
    thread, before the first variant is built and outside a capture."""
    if len(VARIANTS) == 1 or modules:
        return
    from providerone.cuda.sm70 import ds41_route

    for variant in VARIANTS[1:]:
        if form(variant) not in FORMS:
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown variant {variant!r}")
        file, = Path(os.environ["PROVIDERONE_DS41_AB_EXT"]).glob(f"{variant}__p1_ds41_route_*.so")
        # pybind11 hands out a module that it has under the name, so the copy's name differs in its package part
        spec = importlib.util.spec_from_file_location(f"{variant}.{file.stem.split('__', 1)[1]}", file)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        modules[variant] = Old(native) if form(variant) == "old" else native
    own, shared = ds41_route.extension(), ds41_route.shared

    def extension():
        calls[current, form(current)] += 1
        return modules.get(current, own)

    ds41_route.extension = extension
    ds41_route.shared = lambda *operands, **more: form(current) != "old" and shared(*operands, **more)


def turn(sequence: int) -> int:
    """The number of the variant that round ``sequence`` runs."""
    return sequence // BLOCK % len(VARIANTS)


def batch_bytes() -> int:
    """KV memory given up for the ordinary captures of all variants."""
    return BATCH_BYTES * len(BATCHES) * (len(VARIANTS) - 1)


class Log:
    def __init__(self):
        self.rows, self.last = [], None

    def frame(self, sequence, shape, ahead):
        """Rank 0, right after verify frame ``sequence`` was launched as ``shape``."""
        import torch

        flags = torch.empty(shape._flags.shape, dtype=torch.bool, pin_memory=True)      # which row count the device chose
        flags.copy_(shape._flags, non_blocking=True)
        self._add([sequence, shape.variant, shape.bucket, lambda: shape.sizes[int(flags.int().argmax())], ahead, None, None])

    def ordinary(self, sequence, variant, batch, ahead, streams):
        """Rank 0, right after ordinary round ``sequence`` of ``streams`` streams was launched as a batch of ``batch``."""
        self._add([ORDINARY + sequence, variant, batch, lambda: batch, ahead, None, streams])

    def _add(self, row):
        import torch

        row[5] = torch.cuda.Event(enable_timing=True)
        row[5].record()
        self.rows.append(row)
        if len(self.rows) >= 2 * WRITE and self.rows[WRITE][5].query():
            self.flush()

    def accepted(self, sequence, counts):
        """``counts``: the pinned host tensor in which the tokens accepted from frame ``sequence`` land."""
        for row in reversed(self.rows[-3:]):
            if row[0] == sequence:
                row[6] = counts

    def flush(self):
        done, self.rows = self.rows[:WRITE], self.rows[WRITE:]
        with open(OUT, "a") as out:
            for sequence, variant, width, size, ahead, event, counts in done:
                follows = self.last is not None and self.last[0] == sequence - 1
                ms = self.last[1].elapsed_time(event) if follows else -1.0
                tokens = -1 if counts is None else counts if isinstance(counts, int) else int(counts.sum())
                out.write(f"{sequence},{variant},{width},{size()},{int(ahead)},{ms:.4f},{tokens}\n")
                self.last = sequence, event


log = Log() if OUT else None
