"""EXPERIMENT ONLY, never merge: verify frames of several variants in one server, taking turns by frame number.

PROVIDERONE_DS41_AB="base~old~new2~old2~new3~old3" lists the variants. "base" is the server as it is: the compressor of
layers 2, 8, 14 and 20 whose projections the four linked GPUs share. A variant is a form, and a digit or a letter for
a further copy (new2 .. new9, newa .. newg):

  old   every GPU computes both projections in full, as before
  new   base's code, at another place in memory
  mix   new at ratio 2; the compressor of layer 20 computes its projection by itself, in the new launch

A kernel's place in memory alone moves a round by some tenths of a percent, hence the copies. prepare.sh put each variant's
native module into PROVIDERONE_DS41_AB_EXT, every variant's under a name of its own.

Each variant past the first has captured shapes of its own at the vector widths of PROVIDERONE_DS41_AB_WIDTHS, for one
index class: the one that serves rows up to position PROVIDERONE_DS41_AB_END (default: the narrowest class). All other
frames are the server's own. A turn lasts PROVIDERONE_DS41_AB_BLOCK frames. Every rank numbers the frames alike, so all
ranks replay the same variant, and the mailbox's generation stays the same on all of them.

Rank 0 appends to PROVIDERONE_DS41_AB_OUT, for each frame: number, variant, width, rows, whether it ran ahead,
milliseconds from the end of the frame before to its own end (device time stamps; -1: not the next frame), and the tokens
accepted from it (-1: unknown). It writes 512 frames at a time and keeps the last 512 to 1,023 to itself."""

from collections import Counter
import contextlib
import copy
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
FORMS = {"old": "present", "new": "shared", "mix": "shared"}     # a form's native module (modules.py)
current = VARIANTS[0]
calls = Counter()       # (variant, ratio): how often the variant's capture launched a compressor of its own module
modules = {}            # variant: that module
made = {}               # (form, layer): the product's CompressRows with the form's operands


def choose(variant: str) -> None:
    """The shapes built and captured from now on belong to ``variant``."""
    global current
    current = variant


def form(variant: str) -> str:
    """Whose code ``variant`` runs."""
    return "new" if variant == "base" else variant[:3]


class Present:
    """The binding of the launch as it was, which has no mailbox, behind the one of today."""

    def __init__(self, native):
        self.native = native

    def run(self, *operands):
        self.native.run(*operands[:-1])


class NoMailbox:
    def call(self):
        return contextlib.nullcontext(b"")


def install() -> None:
    """Load the modules of the variants that VARIANTS names, behind the server's own. Call it on one thread, before the
    first variant is built and outside a capture."""
    for variant in VARIANTS[1:]:
        if not re.fullmatch("[a-z]{3}[2-9a-g]?", variant) or form(variant) not in FORMS:
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown variant {variant!r}")
        file, = Path(os.environ["PROVIDERONE_DS41_AB_EXT"]).glob(f"{variant}__cs_*.so")
        # pybind11 hands out a module that it has under the name, so the copy's name differs in its package part
        spec = importlib.util.spec_from_file_location(f"{variant}.{file.stem.split('__', 1)[1]}", file)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        modules[variant] = Present(native) if FORMS[form(variant)] == "present" else native
    if len(VARIANTS) > 1:
        from providerone.cuda.sm70 import ds41_compress

        server = ds41_compress.extension()
        ds41_compress.extension = lambda: modules.get(current, server)


def compressor(rows, layer):
    """``rows``, layer ``layer``'s ``CompressRows``, or what the variant runs in its place."""
    if current not in modules:
        return rows
    calls[current, f"ratio{layer.ratio}"] += 1
    of = form(current)
    if of == "new" or of == "mix" and layer.ratio == 2:
        return rows
    key = of, layer.index
    if key not in made:
        import torch

        from providerone.cuda.sm70 import ds41_compress

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("a variant's operands must be made in the run before its capture")

        one = made[key] = copy.copy(rows)
        if of == "old":
            one.shares = NoMailbox()
            one.projections = layer.comp_wkv, layer.comp_wgate if layer.ratio == 2 else None, *rows.projections[1:]
        else:
            from providerone.cuda.sm70 import ds41_query

            one.shares = ds41_query.Shares(layer.comp_wkv.device)
            one.projections = ds41_compress.share_of(layer.comp_wkv, 0, 0, 1), *rows.projections[1:]
    return made[key]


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
