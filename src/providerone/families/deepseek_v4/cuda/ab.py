"""EXPERIMENT ONLY, never merge: verify frames of several variants in one server, taking turns by frame number.

PROVIDERONE_DS41_AB="base~whole~quarter2~whole2" lists the variants. "base" is the server as it is: a captured step's residual
is shared by the four GPUs of a half (``ds41_hc_quarter``). The others:

  whole     the form before it: every GPU keeps the whole residual (``ds41_hc``, ``kernels.engram``, ``band.draft_tap``), in
            the target and the drafter, and the embedding of up to 6 rows is the first transition's sum
  quarterN  base's code with a copy of its transition's native module, at another place in memory
  wholeN    whole's code with a copy of its transition's

A kernel's place in memory alone moves a round by some tenths of a percent, hence the copies. Each is the server's own file under
another name, which prepare.sh put into PROVIDERONE_DS41_AB_EXT.

Each variant past the first has captured shapes of its own at the vector widths of PROVIDERONE_DS41_AB_WIDTHS, for one
index class: the one that serves rows up to position PROVIDERONE_DS41_AB_END (default: the narrowest class). All other
frames are the server's own. A turn lasts PROVIDERONE_DS41_AB_BLOCK frames. Every rank numbers the frames alike, so all
ranks replay the same variant.

Rank 0 appends to PROVIDERONE_DS41_AB_OUT, for each frame: number, variant, width, rows, whether it ran ahead,
milliseconds from the end of the frame before to its own end (device time stamps; -1: not the next frame), and the tokens
accepted from it (-1: unknown). It writes 512 frames at a time and keeps the last 512 to 1,023 to itself."""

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
VARIANT_BYTES = 160 << 20       # KV memory given up for each variant's captures and buffers
WRITE = 512
MODULES = {"whole": "ds41_hc", "quarter": "ds41_hc_quarter"}        # a form's transition
current = VARIANTS[0]
eager = False           # the loss check's: steps of up to 64 rows that no graph replays share their residual as captured ones do
calls = Counter()       # (variant, native module): how often the variant's capture called for it


def choose(variant: str) -> None:
    """The shapes built and captured from now on belong to ``variant``."""
    global current
    current = variant


def form(variant: str) -> str:
    """"whole" or "quarter": whose code ``variant`` runs."""
    return "quarter" if variant == "base" else variant.rstrip("0123456789")


def whole() -> bool:
    """Whether the variant being captured keeps whole residuals."""
    return form(current) == "whole"


def copied(variant: str) -> str | None:
    """The module of which ``variant`` has a copy of its own."""
    return MODULES[form(variant)] if variant[-1].isdigit() else None


def copy_of(variant: str, file: str) -> Path:
    """Where the copy of the native module ``file`` for ``variant`` lies."""
    return Path(os.environ["PROVIDERONE_DS41_AB_EXT"]) / f"{variant}_{Path(file).name}"


def install() -> None:
    """Load the copies that VARIANTS names, behind the server's own modules, and let the wrappers' ``extension`` follow
    ``current``. Call it on one thread, before the first variant is built."""
    for variant in VARIANTS[1:]:
        if not re.fullmatch("whole|(whole|quarter)[2-9]", variant):
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown variant {variant!r}")
    if len(VARIANTS) == 1:
        return
    for name in MODULES.values():
        wrapper = import_module(f"providerone.cuda.sm70.{name}")
        own, modules = wrapper.extension(), {}
        for variant in VARIANTS[1:]:
            if copied(variant) == name:
                # pybind11 hands out a module that it has under the name, so the copy's name differs in its package part
                spec = importlib.util.spec_from_file_location(f"{variant}.{own.__name__}", copy_of(variant, own.__file__))
                modules[variant] = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(modules[variant])
        wrapper.extension = follow(name, own, modules)


def follow(name, own, modules):
    def extension():
        calls[current, name] += 1
        return modules.get(current, own)
    return extension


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
