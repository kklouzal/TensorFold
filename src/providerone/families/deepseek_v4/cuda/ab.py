"""EXPERIMENT ONLY, never merge: verify frames of several variants in one server, taking turns by frame number.

PROVIDERONE_DS41_AB="base~a~b~a+b" lists the variants. "base" is the server as it is. A variant's name is its features,
joined by "+": the code under test asks ``on("a")`` while the variant's frames are captured. A variant "rows:TABLE" has
no features but another table of row counts (``engine.verify_shapes``).

Each variant past the first has captured shapes of its own at the vector widths of PROVIDERONE_DS41_AB_WIDTHS, for one
index class: the one that serves rows up to position PROVIDERONE_DS41_AB_END (default: the narrowest class). All other
frames are the server's own. A turn lasts PROVIDERONE_DS41_AB_BLOCK frames. Every rank numbers the frames alike, so all
ranks replay the same variant.

Rank 0 appends to PROVIDERONE_DS41_AB_OUT, for each frame: number, variant, width, rows, whether it ran ahead,
milliseconds from the end of the frame before to its own end (device time stamps; -1: not the next frame), and the tokens
accepted from it (-1: unknown). It writes 512 frames at a time and keeps the last 512 to 1,023 to itself.

This branch's features:

  tap     the drafter's taps projected beside layer 39 and gathered before the head (``dspark_graph.SpecShape._verify``);
          every variant without it has the order before
  sum     the transition and the indexer whose polls load all their lines together (the communicator keeps its kernels)
  values  the attention's values launch whose reads leave together
  qwin    the query launch with its window rows before the second meeting; qwinup: only launches of up to 8 rows
  none    the old code of all four of those modules, loaded once more: what a kernel's place in memory alone does

All but tap are ARMS: native modules built from cuda/arms/FEATURE (none: from the server's own sources) under names of
their own and loaded beside the server's (``install``). Digits behind such a name, as in "sum2", are one more copy of it, at
another place. The modules are built beforehand, into PROVIDERONE_DS41_AB_EXT."""

from collections import Counter
from importlib import import_module
import os
from pathlib import Path

VARIANTS = [name.strip() for name in os.environ.get("PROVIDERONE_DS41_AB", "base").split("~")]
BLOCK = int(os.environ.get("PROVIDERONE_DS41_AB_BLOCK", "8"))
OUT = os.environ.get("PROVIDERONE_DS41_AB_OUT")
WIDTHS = tuple(int(width) for width in os.environ.get("PROVIDERONE_DS41_AB_WIDTHS", "1,2,4,8").split(","))
END = int(os.environ.get("PROVIDERONE_DS41_AB_END", "1"))
VARIANT_BYTES = 160 << 20       # KV memory given up for each variant's captures and buffers
WRITE = 512
ARMS = {"sum": ("ds41_hc", "ds41_indexer"), "values": ("ds41_sparse_attention",), "qwin": ("ds41_query",),
        "qwinup": ("ds41_query",)}
ARMS["none"] = ("ds41_hc", "ds41_indexer", "ds41_sparse_attention", "ds41_query")
PACKAGE = Path(__file__).resolve().parents[3] / "cuda"
current = VARIANTS[0]
calls = Counter()       # (variant, module of an arm): how often a launch was made from it while the variant was captured


def choose(variant: str) -> None:
    """The shapes built and captured from now on belong to ``variant``."""
    global current
    current = variant
    os.environ["PROVIDERONE_DS41_AB_ON"] = "" if variant.startswith("rows:") else variant    # for native code: getenv


def on(feature: str) -> bool:
    """Whether the variant being captured has ``feature``."""
    return not current.startswith("rows:") and feature in current.split("+")


def arm(feature: str) -> str | None:
    """The arm that ``feature`` is a copy of."""
    return name if (name := feature.rstrip("0123456789")) in ARMS else None


def load(feature: str, name: str):
    """The native module ``name`` of an arm: its wrapper's own list of files and flags, from the arm's directory."""
    from providerone.cuda.sm70 import source_cache

    root = PACKAGE if arm(feature) == "none" else PACKAGE / "arms" / arm(feature)
    plain, shared = source_cache.load_extension, os.environ.get("TORCH_EXTENSIONS_DIR")

    def moved(prefix, sources, headers, **options):
        there = lambda paths: [root / Path(path).resolve().relative_to(PACKAGE) for path in paths]
        return plain(f"ab_{feature}_{prefix}", there(sources), there(headers), source_root=root, **options)

    source_cache.load_extension, os.environ["TORCH_EXTENSIONS_DIR"] = moved, os.environ["PROVIDERONE_DS41_AB_EXT"]
    try:
        return import_module(f"providerone.cuda.sm70.{name}").extension.__wrapped__()
    finally:
        source_cache.load_extension = plain
        if shared is None:
            del os.environ["TORCH_EXTENSIONS_DIR"]
        else:
            os.environ["TORCH_EXTENSIONS_DIR"] = shared


def install(device) -> None:
    """Load the modules of every arm in VARIANTS, behind the server's own, and let the wrappers' ``extension`` follow
    ``current``. Call it on one thread, before the first variant is built."""
    from providerone.cuda.sm70 import ds41_indexer
    import torch

    features = list(dict.fromkeys(feature for variant in VARIANTS[1:] if not variant.startswith("rows:")
                                  for feature in variant.split("+")))
    for feature in features:
        if feature != "tap" and arm(feature) is None:
            raise ValueError(f"PROVIDERONE_DS41_AB names the unknown feature {feature!r}")
    for name in ARMS["none"]:
        wrapper = import_module(f"providerone.cuda.sm70.{name}")
        modules = {feature: load(feature, name) for feature in features if arm(feature) and name in ARMS[arm(feature)]}
        if not modules:
            continue
        wrapper.extension = follow(name, wrapper.extension, modules)
        if wrapper is ds41_indexer:     # its ``_ready`` keeps the first module it saw
            ds41_indexer._ready(device)
            with torch.cuda.device(device):
                for module in modules.values():
                    module.prepare()
            ds41_indexer._ready = lambda _: ds41_indexer.extension()


def follow(name, own, modules):
    def extension():
        for feature in current.split("+"):
            if feature in modules:
                calls[current, name] += 1
                return modules[feature]
        return own()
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
