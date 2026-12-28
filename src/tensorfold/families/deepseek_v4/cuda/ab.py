"""EXPERIMENT ONLY, never merged: drafting rules taking turns in one server, by frame number.

TFX_AB="base~old~plain~old+plain": "base" is the server's own, "old" chooses rows as python-0.6 does, "plain" draws from the
drafter's own law, each captured at each width's smallest index class; frames past it are the server's own. Every rank numbers frames alike, so all replay the
same variant. Rank 0 writes TFX_AB_OUT: sequence, variant, width, rows, run-ahead, milliseconds from the end of the frame
before to this one's (device timestamps), tokens accepted from it (-1 unknown), unix time of the launch.
TFX_BYPASS=FILE: rank 0 reads the steady and the filling drafting limit ("13 6") from it twice a second."""

import os
import time

VARIANTS = [v.strip() for v in os.environ.get("TFX_AB", "base").split("~")]
BLOCK = int(os.environ.get("TFX_AB_BLOCK", "8"))
OUT, BYPASS = os.environ.get("TFX_AB_OUT"), os.environ.get("TFX_BYPASS")
if VARIANTS[0] != "base" or any(set(v.split("+")) - {"old", "plain"} for v in VARIANTS[1:]):
    raise ValueError("TFX_AB must be base~old~plain~old+plain")
_read = [0.0, None]


def turn(sequence: int) -> int:
    return sequence // BLOCK % len(VARIANTS)


def tables():
    from .engine import DRAFT_ROWS, copy_depth, verify_shapes

    own = os.environ.get("TENSORFOLD_DS41_EXPERIMENT_DRAFT_ROWS", DRAFT_ROWS)
    return [verify_shapes(own, copy_depth()) for _ in VARIANTS[1:]]


def apply(shape, number):
    """Before its capture."""
    what = VARIANTS[number].split("+")
    shape.old_rule = "old" in what
    if "plain" in what:
        shape.sharpen, shape.steer = 1.0, 0.0


def limits():
    """The (steady, filling) limits in the control file, or None without one."""
    now = time.monotonic()
    if BYPASS and now - _read[0] > .5:
        _read[0] = now
        try:
            steady, filling = map(int, open(BYPASS).read().split())
            _read[1] = steady, filling
        except (FileNotFoundError, ValueError):     # not there yet, or half written: the last limits stay
            pass
    return _read[1]


class Log:
    def __init__(self):
        self.rows, self.last = [], None

    def frame(self, sequence, shape, ahead):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        flags = torch.empty(shape._flags.shape, dtype=torch.bool, pin_memory=True)
        flags.copy_(shape._flags, non_blocking=True)
        self.rows.append([sequence, shape.variant, shape, ahead, event, flags, None, time.time()])
        if len(self.rows) >= 1024 and self.rows[512][4].query():
            self.flush(512)

    def accepted(self, sequence, host):
        for row in reversed(self.rows[-3:]):
            if row[0] == sequence:
                row[6] = host

    def flush(self, count):
        done, self.rows = self.rows[:count], self.rows[count:]
        with open(OUT, "a") as out:
            for sequence, variant, shape, ahead, event, flags, host, at in done:
                ms = self.last[1].elapsed_time(event) if self.last and self.last[0] == sequence - 1 else -1.0
                size = shape.sizes[int(flags.int().argmax())]
                out.write(f"{sequence},{variant},{shape.bucket},{size},{int(ahead)},{ms:.4f},"
                          f"{-1 if host is None else int(host.sum())},{at:.3f}\n")
                self.last = sequence, event


log = Log() if OUT else None
