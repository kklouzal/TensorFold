"""EXPERIMENT ONLY, never merge: row tables taking turns in one server, with a log of every frame.

PROVIDERONE_DS41_AB="base~rows:TABLE~rows:TABLE..." lists the variants. "base" is the server as it is. A TABLE is written like
DRAFT_ROWS, but may have "-" for a number of streams at which the variant has no form of its own; one that it does not reach has
none either. Each form is captured for one index class: the one that serves rows up to position PROVIDERONE_DS41_AB_END (default:
the narrowest class). Where a frame's number of streams has forms at its class, base and those variants that have one take turns of
PROVIDERONE_DS41_AB_BLOCK frames; all other frames are the server's own. Every rank numbers the frames alike, so all
ranks replay the same variant.

Rank 0 appends to PROVIDERONE_DS41_AB_OUT one line a round, WRITE at a time (it keeps the last WRITE to 2 WRITE to itself):

    frame,variant,streams,rows,ahead,ms,-1     a verify round: the rows that the device chose, and whether the round ran ahead
                                               (the columns of tools/ds41_checks/ab_judge.py; the tokens are not known here)
    o,round,streams,bucket,ahead,ms            an ordinary round

ms: from the end of the round before to its own end, by device time stamps; -1 where that was not the round before of its sort.

With PROVIDERONE_DS41_AB_LANES it also appends one pickled dict to that file for each WRITE rounds, so that the count any other
table would have chosen can be computed later. No text: positions, chances and counts."""

import os
import pickle

VARIANTS = [name.strip() for name in os.environ.get("PROVIDERONE_DS41_AB", "base").split("~")]
BLOCK = int(os.environ.get("PROVIDERONE_DS41_AB_BLOCK", "8"))
OUT = os.environ.get("PROVIDERONE_DS41_AB_OUT")
LANES = os.environ.get("PROVIDERONE_DS41_AB_LANES")
END = int(os.environ.get("PROVIDERONE_DS41_AB_END", "1"))
FORWARD_BYTES = 12 << 20        # KV memory given up for each captured forward of a variant, its buffers included
WRITE = 509         # a prime: writing takes the host some ms, which must not fall on one variant's turns each time
building = 0        # the variant whose shapes are built


def tables(shapes, copies):
    """The verify shapes of each variant behind the first, by variant: ``shapes`` (the server's own) with the row counts of the
    variant's table, at the widths it has. Their depth, the layout of what a frame returns, stays the server's: the
    decoder reads it by width."""
    from .engine import verify_shapes

    made = []
    for variant in VARIANTS[1:]:
        kind, _, table = variant.partition(":")
        if kind != "rows":
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown variant {variant!r}")
        made.append(tuple((width, depth, *verify_shapes(",".join([*map(str, range(2, width + 1)), part]), copies)[-1][2:])
                          for part, (width, depth, _, _) in zip(table.split(","), shapes) if part != "-"))
    return made


def forwards(shapes) -> int:
    """How many target forwards the shapes of a variant capture."""
    from .dspark_serving import own_rows

    counts = lambda menu: 1 + len(menu[0] if menu else ())
    return sum(counts(menu) + (counts(own[1]) if (own := own_rows(width, depth, rows, menu)) else 0)
               for width, depth, rows, menu in shapes)


def turn(sequence: int, variants: list[int]) -> int:
    """Which of ``variants`` frame ``sequence`` runs."""
    return variants[sequence // BLOCK % len(variants)]


class Log:
    def __init__(self):
        self.rows, self.last, self.ordinary, self.staged = [], None, 0, {}

    def event(self):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def copy(self, slot, since, position, tokens):
        """``stage_copy``: what may follow ``slot``'s text from now on."""
        self.staged[slot] = since, position, tuple(tokens)

    def frame(self, sequence, shape, ahead, count, copying):
        """Rank 0, right after frame ``sequence`` was launched as ``shape`` over ``count`` lanes; ``copying``: whether one of them
        has a staged copy."""
        import torch

        def host(tensor):
            return torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=tensor.is_cuda).copy_(tensor, non_blocking=True)

        event = self.event()
        lanes = None
        if LANES:
            lanes = (host(shape._staged), host(shape.told), host(shape._steady), host(shape.drafted),
                     dict(self.staged) if copying else None)
        self.rows.append(("v", sequence, shape, int(ahead), count, event, host(shape._flags), lanes))
        self.write()

    def round(self, count, bucket, ahead):
        """Rank 0, behind an ordinary round of ``count`` lanes."""
        self.ordinary += 1
        self.rows.append(("o", self.ordinary, bucket, int(ahead), count, self.event(), None, None))
        self.write()

    def write(self):
        if len(self.rows) < 2 * WRITE or not self.rows[WRITE][5].query():
            return
        from .dspark_graph import REJECT_ROW

        done, self.rows = self.rows[:WRITE], self.rows[WRITE:]
        lines, kept = [], []
        for sort, number, form, ahead, count, event, flags, lanes in done:
            follows = self.last is not None and self.last[:2] == (sort, number - 1)
            ms = self.last[2].elapsed_time(event) if follows else -1.0
            self.last = sort, number, event
            size = form if sort == "o" else form.sizes[int(flags.int().argmax())]
            lines.append(f"o,{number},{count},{size},{ahead},{ms:.4f}\n" if sort == "o" else
                         f"{number},{form.variant},{count},{size},{ahead},{ms:.4f},-1\n")
            if lanes is not None:
                staged, told, steady, drafted, copies = lanes
                kept.append({"frame": number, "variant": form.variant, "rows": size, "ahead": ahead, "ms": ms,
                             "slot": staged[2, :count].numpy().copy(), "position": staged[1, :count].numpy().copy(),
                             "tested": staged[REJECT_ROW, :count].numpy() != 0, "told": told[:count].numpy().copy(),
                             "steady": steady[:count].numpy().copy(), "sizes": form.sizes, "price": form.price,
                             "copied": None if copies is None else copied(staged, drafted, copies, count, form.depth)})
        with open(OUT, "a") as out:
            out.writelines(lines)
        if kept:
            with open(LANES, "ab") as out:
                pickle.dump(kept, out)


def copied(staged, drafted, copies, count, depth):
    """The logits of the copied drafts of each lane [count, depth - 5], by the product's own rule."""
    import torch

    from .dspark_graph import COPY_TOKENS, StagedCopies, extended_drafts

    rows, since = torch.full((count, 1 + COPY_TOKENS), -1), torch.zeros(count, dtype=torch.int64)
    for lane, slot in enumerate(staged[2, :count].tolist()):
        if slot in copies:
            since[lane], rows[lane, 0], tokens = copies[slot]
            rows[lane, 1:1 + len(tokens)] = torch.tensor(tokens, dtype=torch.int64)
    drafts = drafted[:count]
    _, told = extended_drafts(StagedCopies(rows, since), torch.arange(count), staged[1, :count], drafts,
                              torch.zeros(drafts.shape), depth)
    return told[:, drafts.shape[1]:].numpy()


log = Log() if OUT else None
