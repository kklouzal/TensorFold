"""Which of several variants that took turns inside one server has the faster verify rounds?

  ab_judge.py AB.csv VARIANTS [--block 8]

AB.csv is the log of the experiment in in_server_ab.md: one line for each verify frame, with its number, variant, number
of streams, rows, whether it ran ahead, milliseconds since the frame before it, and the tokens accepted from it.
VARIANTS is the experiment's own list, such as "base~a~b~a+b".

Two servers never run equally fast, and their difference is often larger than the effect of one kernel. Variants that
take turns every few frames share the process, the prompts and the temperature. What is left between them is the change
itself, so effects of a tenth of a percent can be seen.

  which frames count   a frame that ran ahead, behind a frame of the same variant (the first frame of a turn pays for
                       the switch), and that took less than 1.6 times the median of its width and rows (a prompt or a
                       pause makes a frame longer)
  the level            the mean log time of all variants' frames of the same width and rows within five full turns of
                       all variants; it is subtracted, so that texts and lengths fall out
  the sample           one turn of one variant
  the result           names joined by "+" are factors: their main effects come from a weighted least-squares fit over
                       the turns, with two standard errors. A negative effect is a faster frame.

Variants that start with "rows:" run another table of row counts, so their frames do different work. They are printed as
they are, with tokens a second and two standard errors (bootstrap over turns).

An effect smaller than its two standard errors is not shown. The judge says nothing about quality or about the KV memory
that a variant takes. ``--block`` is the experiment's block length, the frames of one turn.

Needs numpy. Exit code: 0 judged, 2 the file or the list of variants cannot be used.
"""

import collections
import math
import sys

import numpy as np

if __package__:
    from . import client
else:
    import client

STRETCH = 5                     # turns of every variant that share one level
LONG = 1.6                      # times the median: a frame with a prompt or a pause in it
COLUMNS = ("sequence", "variant", "width", "rows", "ahead", "ms", "accepted")
ROW_TABLE = "rows:"
SAMPLES = 400                   # bootstrap samples


class Frames:
    """The frames of a log, one array for each column, and which of them count."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as lines:
            rows = [[float(value) for value in line.split(",")] for line in lines
                    if line.count(",") == len(COLUMNS) - 1]        # the server may still be writing the last line
        if not rows:
            raise client.CannotCheck(f"{path} has no frames; the server writes them 512 at a time")
        for name, column in zip(COLUMNS, np.array(rows).T, strict=True):
            setattr(self, name, column)
        self.follows = self.sequence[1:] == self.sequence[:-1] + 1
        self.counted = self._counted()

    def __len__(self):
        return len(self.sequence)

    def _counted(self):
        same = (self.variant[1:] == self.variant[:-1]) & self.follows & (self.width[1:] == self.width[:-1])
        counted = (self.ahead == 1) & np.r_[False, same] & (self.ms > 0)
        for width in np.unique(self.width):
            for rows in np.unique(self.rows[self.width == width]):
                these = counted & (self.width == width) & (self.rows == rows)
                if these.any():
                    counted &= ~these | (self.ms < LONG * np.median(self.ms[these]))
        return counted

    def turns(self):
        """The number of each frame's turn: a run of frames of one variant."""
        return np.cumsum(np.r_[True, (self.variant[1:] != self.variant[:-1]) | ~self.follows])

    def stretches(self, variants: int, block: int):
        """The number of each frame's stretch: STRETCH turns of every variant, within one unbroken run of frames."""
        return (np.cumsum(np.r_[True, ~self.follows]) * 10 ** 6 + self.sequence // (block * variants * STRETCH))


def grouped(indices, *keys) -> list:
    """``indices`` grouped by the values of ``keys`` there."""
    groups = collections.defaultdict(list)
    for i in indices:
        groups[tuple(key[i] for key in keys)].append(i)
    return list(groups.values())


def effects(values, cells: list, turns: list) -> list[tuple[float, float]]:
    """(main effect, its standard error) of each factor. ``values``: one row a frame, its log time and then 1 or 0 for each
    factor. Both lose the mean of the frame's cell, so a cell where the variants ran unequally often does not shrink an
    effect. The samples are the means over ``turns``. ``cells`` and ``turns``: lists of frames."""
    values = values.copy()
    for cell in cells:
        values[cell] -= values[cell].mean(0)
    means = np.array([values[turn].mean(0) for turn in turns])
    weight = np.array([len(turn) for turn in turns], float)
    sample, design = means[:, 0], np.c_[np.ones(len(turns)), means[:, 1:]]
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise client.CannotCheck("the variants cannot tell their factors apart; add a variant")
    covariance = np.linalg.inv((design * weight[:, None]).T @ design)
    fit = covariance @ (design.T @ (weight * sample))
    rest = sample - design @ fit
    error = np.sqrt(np.diag(covariance) * np.sum(weight * rest * rest) / (len(sample) - design.shape[1]))
    return list(zip(fit[1:], error[1:]))


def token_rates(frames: Frames, these, turns: list, width: int, names: list[str]) -> None:
    """Print each variant's frames as they are."""
    for number, name in enumerate(names):
        known = these & (frames.variant == number) & (frames.accepted >= 0)
        rate = frames.accepted[known].sum() / frames.ms[known].sum()
        own = [np.array(turn) for turn in turns if frames.variant[turn[0]] == number]
        sums = np.array([[frames.accepted[turn][frames.accepted[turn] >= 0].sum(),
                          frames.ms[turn][frames.accepted[turn] >= 0].sum()] for turn in own])
        rng = np.random.default_rng(1)
        sampled = [np.divide(*sums[rng.integers(len(sums), size=len(sums))].sum(0)) for _ in range(SAMPLES)]
        print(f"C{width:<2} {name:24} {known.sum():6} frames {frames.ms[known].mean():.2f} ms, "
              f"{frames.accepted[known].mean():.3f} tokens a frame, {1e3 * rate:.1f} "
              f"+-{2e3 * np.std(sampled):.1f} tok/s")


def judge(frames: Frames, names: list[str], block: int) -> dict[str, list[tuple[float, float]]]:
    """Print each width's result; {factor: its (effect, standard error) at each width}."""
    if frames.variant.max() >= len(names):
        raise client.CannotCheck(f"the log has variant {int(frames.variant.max())}, but only {len(names)} are named")
    tables = any(name.startswith(ROW_TABLE) for name in names)
    factors = sorted({factor for name in names if not name.startswith(ROW_TABLE) for factor in name.split("+")}
                     - {"base", ""})
    counted = frames.counted
    ran = collections.Counter(frames.variant[counted].astype(int))
    print(f"{len(frames)} frames, {counted.sum()} counted: "
          + ", ".join(f"{name} {ran[number]}" for number, name in enumerate(names)))
    turn, stretch, found = frames.turns(), frames.stretches(len(names), block), collections.defaultdict(list)
    on = np.array([[factor in name.split("+") for factor in factors] for name in names], float).reshape(len(names), -1)
    values = np.c_[np.log(np.where(frames.ms > 0, frames.ms, 1.0)), on[frames.variant.astype(int)]]
    for width in np.unique(frames.width[counted]).astype(int):
        these = counted & (frames.width == width)
        if len(np.unique(frames.variant[these])) < len(names):
            print(f"C{width:<2} left out: not every variant ran")
            continue
        turns = grouped(np.flatnonzero(these), turn)
        if tables:
            token_rates(frames, these, turns, width, names)
            continue
        if len(turns) <= len(factors) + 1:
            print(f"C{width:<2} left out: only {len(turns)} turns")
            continue
        median = np.median(frames.ms[these])
        own = effects(values, grouped(np.flatnonzero(these), frames.rows, stretch), turns)
        print(f"C{width:<2} {len(turns):5} turns, median {median:.2f} ms | " + " | ".join(
            f"{factor} {100 * effect:+.3f} +-{200 * error:.3f} % ({1e3 * median * effect:+.0f} us)"
            for factor, (effect, error) in zip(factors, own)))
        for factor, result in zip(factors, own):
            found[factor].append(result)
    for factor, results in found.items():
        effect = np.mean([effect for effect, _ in results])
        error = math.sqrt(sum(error ** 2 for _, error in results)) / len(results)
        print(f"all widths alike: {factor} {100 * effect:+.3f} +-{200 * error:.3f} % ({effect / error:+.1f} standard "
              "errors)")
    return found


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    parser.add_argument("log", metavar="AB.csv")
    parser.add_argument("variants", metavar="VARIANTS", help='the experiment\'s list, such as "base~a~b~a+b"')
    parser.add_argument("--block", type=int, default=8, help="frames of one turn (default %(default)s)")

    def command(args):
        judge(Frames(args.log), [name.strip() for name in args.variants.split("~")], args.block)
        return client.PASSED

    return client.run(command, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
