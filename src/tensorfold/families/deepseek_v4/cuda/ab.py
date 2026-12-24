"""EXPERIMENT ONLY: verify frames of several variants in one server, taking turns by frame number.

TFX_AB="base~fork~embed~fork+embed": each variant's features (``on``, read while its frames are captured) or
"rows:TABLE" (another row table, ``engine.verify_shapes``). A variant past the first has its own captured shapes at
WIDTHS and the narrower index class; other frames, and the first variant's, are the server's own. Every rank numbers
frames alike, so all replay the same variant. Rank 0 writes TFX_AB_OUT: sequence, variant, width, rows, run-ahead,
milliseconds from the end of the frame before to this one's (device timestamps), tokens accepted from it (-1 unknown)."""

import os

VARIANTS = [v.strip() for v in os.environ.get("TFX_AB", "base").split("~")]
BLOCK = int(os.environ.get("TFX_AB_BLOCK", "8"))
OUT = os.environ.get("TFX_AB_OUT")
ALLOC = os.environ.get("TFX_ALLOC")            # a path: the allocations of one-stream captures
WIDTHS = tuple(int(w) for w in os.environ.get("TFX_AB_WIDTHS", "1,2,4,8").split(","))
current = VARIANTS[0]


def choose(variant: str):
    global current
    current = variant
    os.environ["TFX_ON"] = "" if variant.startswith("rows:") else variant      # the bindings read it (experiment())


def on(name: str) -> bool:
    return not current.startswith("rows:") and name in current.split("+")


def turn(sequence: int) -> int:
    return sequence // BLOCK % len(VARIANTS)


class Log:
    def __init__(self):
        self.rows, self.last = [], None

    def frame(self, sequence, shape, ahead):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        flags = torch.empty(shape._flags.shape, dtype=torch.bool, pin_memory=True)
        flags.copy_(shape._flags, non_blocking=True)
        self.rows.append([sequence, shape.variant, shape, ahead, event, flags, None])
        if len(self.rows) >= 1024 and self.rows[512][4].query():
            self.flush(512)

    def accepted(self, sequence, host):
        for row in reversed(self.rows[-3:]):
            if row[0] == sequence:
                row[6] = host

    def flush(self, count):
        done, self.rows = self.rows[:count], self.rows[count:]
        with open(OUT, "a") as out:
            for sequence, variant, shape, ahead, event, flags, host in done:
                ms = self.last[1].elapsed_time(event) if self.last and self.last[0] == sequence - 1 else -1.0
                size = shape.sizes[int(flags.int().argmax())]
                out.write(f"{sequence},{variant},{shape.bucket},{size},{int(ahead)},{ms:.4f},"
                          f"{-1 if host is None else int(host.sum())}\n")
                self.last = sequence, event


log = Log() if OUT else None
