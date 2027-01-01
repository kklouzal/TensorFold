"""EXPERIMENT ONLY, never merge: rounds of several variants in one server, taking turns by round number.

PROVIDERONE_DS41_AB="base~fast~first~first_2~fast_2~whole..." lists the variants. "base" is the server as it is: the GPUs of
a half share a captured step's residual, by the faster kernel. A variant is a form, with _2, _3 ... for a further copy:

  fast    base's code, its transition (``ds41_hc_quarter``) at another place in memory
  first   the same with the transition's first kernel, of speed-20261231 (b83cb532): a native module of its own
  whole   every GPU keeps the whole residual (``ds41_hc``, ``kernels.engram``, ``band.draft_tap``), in the target and the
          drafter, and the embedding of up to 6 rows is the first transition's sum

A kernel's place in memory alone moves a round by some tenths of a percent, hence the copies. prepare.sh put each variant's
transition into PROVIDERONE_DS41_AB_EXT, the server's own file or the first kernel's under a name of its own.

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
from importlib import import_module
import importlib.util
import os
from pathlib import Path
import re

VARIANTS = [name.strip() for name in os.environ.get("PROVIDERONE_DS41_AB", "base").split("~")]
BLOCK = int(os.environ.get("PROVIDERONE_DS41_AB_BLOCK", "8"))
OUT = os.environ.get("PROVIDERONE_DS41_AB_OUT")
WIDTHS = tuple(int(width) for width in os.environ.get("PROVIDERONE_DS41_AB_WIDTHS", "1,2,4,8").split(","))
END = int(os.environ.get("PROVIDERONE_DS41_AB_END", "1"))
BATCHES = tuple(int(batch) for batch in os.environ.get("PROVIDERONE_DS41_AB_ORDINARY", "1,2,3,4,5,16,24,32").split(",") if batch)
ORDINARY_END = 8193
VARIANT_BYTES = 160 << 20       # KV memory given up for the verify captures and buffers of each variant,
BATCH_BYTES = 10 << 20          # and for each of its ordinary captures: the bound of the server's own (GRAPH_EACH_BYTES)
ORDINARY = 10 ** 9              # the log's number of the first ordinary round
WRITE = 512
MODULES = {"fast": "ds41_hc_quarter", "first": "ds41_hc_quarter", "whole": "ds41_hc"}       # a form's transition
current = VARIANTS[0]
eager = False           # the bits' and the loss check's: steps of up to 64 rows that no graph replays share their residual as captured ones do
calls = Counter()       # (variant, native module): how often the variant's capture called for it
modules = {}            # variant: its transition's native module


def choose(variant: str) -> None:
    """The shapes built and captured from now on belong to ``variant``."""
    global current
    current = variant


def form(variant: str) -> str:
    """Whose code ``variant`` runs."""
    return "fast" if variant == "base" else re.sub(r"_\d+$", "", variant)


def whole() -> bool:
    """Whether the variant being captured keeps whole residuals."""
    return form(current) == "whole"


def copy_of(variant: str, file: str) -> Path:
    """Where the copy of the native module ``file`` for ``variant`` lies."""
    return Path(os.environ["PROVIDERONE_DS41_AB_EXT"]) / f"{variant}__{Path(file).name}"


class First:
    """The first kernel's native module behind the calls of ``ds41_hc_quarter.Residual``: it takes its scratch, [rows, 22, 32]
    FP32 and as much again for an Engram layer's gates, from each call instead of from the state, as its own module did. Both
    kernels count their launches in the same counters by the same steps."""

    def __init__(self, native):
        from providerone.cuda.sm70 import ds41_hc_quarter as own

        sizes = "MAX_TOKENS", "PART", "GROUPS", "QUADS", "PAIRS"
        if any(getattr(native, name) != getattr(own, name) for name in sizes) or native.LINE != own.WORDS:
            raise RuntimeError("the first kernel's sizes differ from the faster one's")
        self.native, self.joined = native, native.joined

    def transition(self, residual, sums, norm, fn, scale, base, out, parts, dots, arrived, gate, engram, *rest):
        import torch

        own = None
        if fn is not None:
            own = torch.empty((len(residual) * (1 if engram is None else 2), self.native.PAIRS, self.native.LINE),
                              dtype=torch.float32, device=residual.device)
        self.native.transition(residual, sums, norm, fn, scale, base, out, own, arrived, gate, engram, *rest)


def install() -> None:
    """Load the variants' modules, behind the server's own, and let the wrappers' ``extension`` follow ``current``. Once, on one
    thread, before the first variant is built and outside a capture."""
    if len(VARIANTS) == 1 or modules:
        return
    for variant in VARIANTS[1:]:
        if form(variant) not in MODULES:
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown variant {variant!r}")
        file, = Path(os.environ["PROVIDERONE_DS41_AB_EXT"]).glob(f"{variant}__p1_{MODULES[form(variant)]}_*.so")
        # pybind11 hands out a module that it has under the name, so the copy's name differs in its package part
        spec = importlib.util.spec_from_file_location(f"{variant}.{file.stem.split('__', 1)[1]}", file)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        modules[variant] = First(native) if form(variant) == "first" else native
    for name in sorted(set(MODULES.values())):
        wrapper = import_module(f"providerone.cuda.sm70.{name}")
        wrapper.extension = follow(name, wrapper.extension())


def follow(name, own):
    """The module ``name`` for the variant that is built: its own, if its form runs this transition."""
    def extension():
        calls[current, name] += 1
        return modules.get(current, own) if current != "base" and MODULES[form(current)] == name else own
    return extension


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
