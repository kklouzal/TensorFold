"""CPU reproduction of rank 0's Python garbage-collection pauses under a production-scale DeepSeek-V4.1 prefix cache.

Builds what rank 0 holds after a restart and some serving, through the real code: a restored host tier (a synthetic
image of ``--entries`` entries (2-3 points each) / ``--extents`` row extents of agent conversations up to
``--max-tokens`` tokens laid out in a ``--host-gib`` arena, written and read back by ``kv_persist``'s ``_pack``/``_unpack`` and adopted by
``HostTier.load``), then ``--requests`` turns of interleaved growing conversations through the DS41 ``PrefixOwner``
(``prepare_prompt`` as the submitting thread calls it, ``place``, ``keep_before`` at every split, ``keep_end``,
``keep_reply``, ``retire_slot``: kept VRAM points, spills to the host tier and host restores). Device work is stubbed
(announcements are dropped, slab copies and last-row logits are stand-ins), so only rank 0's Python objects remain.

Reports the retained token-sequence census (lists vs compact arrays, by holder), ``gc.get_objects`` counts, every
collection's pause during serving by generation (``gc.callbacks``), explicit young/full collection times after
serving, and the per-request scheduler/submit-thread CPU of the prefix work. ``--freeze`` calls ``gc.freeze()`` after
the restore (the end of startup), as serving ranks do. Run in the serving image (CPU only), e.g.::

    python tools/bench_prefix_gc.py --entries 495 --extents 330 --requests 120
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from collections import Counter
from types import SimpleNamespace

U, A, T = 1, 2, 3                      # message-start, assistant and generation-header markers (toy points)
VOCAB = 129_280


class _Head:
    """Last-row logits stand-in: its device and host copies are itself."""

    def clone(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def view(self, *args):
        return self

    def numel(self):
        return VOCAB

    def element_size(self):
        return 4


class _Arena:
    """The pinned arena's surface the host tier reads (one chunk; no bytes)."""

    def __init__(self, cap):
        self.cap = self.pinned = cap

    def spans(self):
        return [(0, self.cap >> 21)]

    def __getitem__(self, key):
        return _Head()

    def offset_of(self, tensor):
        return 0


class _Engine:
    def __init__(self, layout, host_bytes):
        self.context, self.prompt_rows, self.streams, self.keep_slots = 1 << 20, 8192, 16, 16
        self.prefix_value_halflife = 120.0
        self.prefix_pin = (300.0, 16, 0.25)
        self.page_bytes = 54_400
        self.snap_bytes = 26 * self.page_bytes
        self.budget = 119_339 * self.page_bytes
        self.layout = layout
        self.host_per_rank = host_bytes
        self.host_slab = _Arena(host_bytes)
        self.kv_restored = None

    def slot_bytes(self, capacity):
        return -(-capacity // 64) * self.page_bytes

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        return True


def _points(values):
    import numpy as np
    return np.flatnonzero(np.asarray(values) == U).tolist()


def _message(rng, n):
    return [U] + [int(x) for x in rng.integers(1000, VOCAB, n - 1)]


def _image(rng, args, layout):
    """A host table in ``HostTier.export``'s format, laid out in the 16 GiB/rank arena as a full production tier:
    sessions sharing a preamble, each a chain of row extents (their ids: full prefixes of the session's tokens) and
    entries (a turn's points, prefixes of the session, with one snapshot block each), until the arena is full."""
    from tensorfold.families.deepseek_v4.cuda.prefix import extent_bytes
    from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES
    preamble = _message(rng, 20_000)
    sessions = args.extents // 3
    per = args.entries / sessions
    entries, extents, xid, hid, block = [], [], 0, 0, 0
    capacity = args.host_gib << 30 >> 21
    for s in range(sessions):
        n = int(rng.integers(args.min_tokens, args.max_tokens))
        count = int(per * (s + 1)) - int(per * s)
        need = count + sum(-(-extent_bytes(layout, n * (k - 1) // 3, n * k // 3) // BLOCK_BYTES) for k in (1, 2, 3))
        if block + need > capacity:
            break
        tokens = preamble + _message(rng, n - len(preamble))
        parent = None
        for k in (1, 2, 3):
            first, end = n * (k - 1) // 3, n * k // 3
            blocks = -(-extent_bytes(layout, first, end) // BLOCK_BYTES)
            extents.append({"xid": xid, "parent": parent, "first": first, "end": end, "start": block,
                            "blocks": blocks, "depth": k, "ids": tokens[:end]})
            parent, xid, block = xid, xid + 1, block + blocks
        for j in range(count):
            end = max(len(preamble) + 64, n * (j + 1) // count)
            ids = [tokens[:end - 1], tokens[:end - 200]] + ([preamble] if rng.random() < args.preamble_share else [])
            entries.append({"hid": hid, "rows": end, "start": block, "blocks": 1, "extent": parent, "value": 1.0,
                            "principal": None, "whole": True,
                            "points": [[p, {"pos": len(p), "snap": 0, "exact": False, "prompt_end": None}]
                                       for p in ids]})
            hid, block = hid + 1, block + 1
    return {"next_id": xid + hid + 1, "extents": extents, "entries": entries}


def _census(owner):
    """Token sequences by holder: (count, tokens, how many are lists)."""
    seen, out = set(), {}

    def add(name, seq):
        if id(seq) in seen:
            return
        seen.add(id(seq))
        c = out.setdefault(name, [0, 0, 0])
        c[0] += 1
        c[1] += len(seq)
        c[2] += type(seq) is list

    tier = owner.host_tier
    for e in tier.entries:
        for ids, _m in e["points"]:
            add("host points", ids)
    for e in tier.entries:
        x = e["extent"]
        while x is not None:
            add("host extents", x["ids"])
            x = x["parent"]
    for k in owner.kept:
        add("VRAM kept points", k[0])
    index = owner.prefix_index
    for held in index._keys.values():
        add("index key cache", held[0])
    for hashed in index._prompts.values():
        add("index recent prompts", hashed.tokens)
    return out


def _serve(owner, rng, args, timings):
    """Interleaved agent sessions: each turn re-sends the conversation plus a reply and a new message."""
    import numpy as np
    from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end
    preamble = _message(rng, 20_000)
    sessions = [preamble + _message(rng, int(rng.integers(args.min_tokens, args.serve_max_tokens * 3 // 4)))
                for _ in range(args.sessions)]
    for _ in range(args.requests):
        i = int(rng.integers(0, len(sessions)))
        prompt = sessions[i] + _message(rng, int(rng.integers(2_000, 30_000))) + [A, T]
        if len(prompt) > args.serve_max_tokens:
            prompt = preamble + _message(rng, int(rng.integers(2_000, 30_000))) + [A, T]
        reply = [int(x) for x in rng.integers(1000, VOCAB, int(rng.integers(300, 3000)))]
        s = SimpleNamespace(prompt=list(prompt), count=len(reply) + 1, draft=True, vision=None, publish=True)
        t0 = time.perf_counter()
        values = np.frombuffer(__import__("array").array("q", s.prompt), dtype=np.int64)   # the engine's copy
        owner.prepare_prompt(s, values)
        t1 = time.perf_counter()
        owner.place(s, owner._cap(len(s.prompt) + s.count), True)
        t2 = time.perf_counter()
        keep = 0.0
        if s.head is None:
            owner.filling.append(s)
            start = s.pos
            while start < len(s.prompt):
                k0 = time.perf_counter()
                owner.keep_before(s, start)
                keep += time.perf_counter() - k0
                start = chunk_end(s.bounds, start, len(s.prompt))
            owner.filling.remove(s)
            k0 = time.perf_counter()
            if s.keep_end:
                owner.keep_end(s, _Head())
            keep += time.perf_counter() - k0
        s.out, s.error, s.owed = reply, None, []
        s.fed = len(s.prompt) + len(reply) - 1
        t3 = time.perf_counter()
        owner.keep_reply(s)
        owner.retire_slot(s)
        t4 = time.perf_counter()
        timings.append((len(prompt), t1 - t0, t2 - t1, keep, t4 - t3))
        sessions[i] = prompt + reply


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--entries", type=int, default=495)
    parser.add_argument("--extents", type=int, default=330)
    parser.add_argument("--min-tokens", type=int, default=30_000)
    parser.add_argument("--max-tokens", type=int, default=280_000)
    parser.add_argument("--host-gib", type=int, default=16, help="host tier GiB per rank (production: 16)")
    parser.add_argument("--preamble-share", type=float, default=0.25)
    parser.add_argument("--sessions", type=int, default=24)
    parser.add_argument("--serve-max-tokens", type=int, default=600_000)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--freeze", action="store_true", help="gc.freeze() after the restore (end of startup)")
    args = parser.parse_args()

    import numpy as np
    import torch  # noqa: F401  (rank 0's import graph)
    import tensorfold.cli  # noqa: F401
    import tensorfold.cuda.server  # noqa: F401
    import tensorfold.families.deepseek_v4.cuda.engine  # noqa: F401
    import tensorfold.families.deepseek_v4.serving_v41  # noqa: F401
    from tensorfold.families.deepseek_v4.cuda import kv_persist
    from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import PackedLayout
    from tensorfold.families.deepseek_v4.cuda.prefix import PrefixOwner
    from tensorfold.families.deepseek_v4.cuda.target import BLOCK
    from tensorfold.families.gemma4.sm70 import prefix_host

    prefix_host._to_slab = lambda slab, offset, tensor: tensor
    rng = np.random.default_rng(args.seed)
    pauses = []
    clock = [None]

    def callback(phase, info):
        if phase == "start":
            clock[0] = time.perf_counter()
        elif clock[0] is not None:
            pauses.append((info["generation"], time.perf_counter() - clock[0]))

    t = time.perf_counter()
    layout = PackedLayout({2: 2, 8: 2, 14: 2, 20: 1}, BLOCK, rotorquant=True)
    meta = _image(rng, args, layout)
    packed, data = kv_persist._pack(meta)
    del meta
    gc.collect()
    restored = kv_persist._unpack(packed, data)
    del packed, data

    class Owner(PrefixOwner):
        broken = None

    owner = Owner()
    owner.e, owner.streams, owner.filling = _Engine(layout, args.host_gib << 30), {}, []
    owner.e.kv_restored = restored
    del restored
    t_load = time.perf_counter()
    owner._init_prefix(owner.e, _points)
    load_s = time.perf_counter() - t_load
    record = owner.host_tier.record()
    print(f"image built and restored in {time.perf_counter() - t:.1f} s (HostTier.load + prime {load_s:.2f} s): "
          f"{record['entries']} entries, {record['extents']} extents, {record['points']} points, "
          f"{record['used_bytes_per_rank'] / 2**30:.1f} GiB/rank")
    gc.collect()
    if args.freeze:
        gc.freeze()
    gc.callbacks.append(callback)
    timings = []
    t = time.perf_counter()
    _serve(owner, rng, args, timings)
    serve_s = time.perf_counter() - t
    gc.callbacks.remove(callback)

    census = _census(owner)
    print(f"python {sys.version.split()[0]}; served {args.requests} requests in {serve_s:.1f} s; host "
          f"{owner.host_tier.record()['entries']} entries, {owner.host_tier.extents} extents, "
          f"{owner.host_tier.record()['points']} points; VRAM kept {len(owner.kept)}")
    total = 0
    for name, (count, tokens, lists) in census.items():
        total += tokens * bool(lists)
        print(f"  {name:22s} {count:6d} sequences {tokens / 1e6:9.1f}M tokens ({lists} lists)")
    print(f"  list pointers held by these holders: {total / 1e6:.1f}M")
    objects = gc.get_objects()
    kinds = Counter(type(o).__name__ for o in objects)
    big = sorted(((len(o), type(o).__name__) for o in objects if type(o) in (list, tuple, dict) and len(o) > 10_000),
                 reverse=True)
    print(f"  gc-tracked objects {len(objects):,} (frozen {gc.get_freeze_count():,}); top types "
          + ", ".join(f"{k} {v:,}" for k, v in kinds.most_common(6)))
    print(f"  tracked containers > 10K items: {len(big)}, {sum(n for n, _ in big) / 1e6:.1f}M items")
    del objects, big

    def summary(values):
        values = sorted(values)
        if not values:
            return "none"
        p = lambda q: values[min(len(values) - 1, int(q * len(values)))] * 1e3
        return f"n={len(values)} p50={p(0.5):.2f} p99={p(0.99):.2f} max={values[-1] * 1e3:.2f} ms"

    for g in range(3):
        print(f"  serving pauses gen {g}: {summary([s for gen, s in pauses if gen == g])}")
    print(f"  serving pauses > 100 ms: {sum(s > 0.1 for _, s in pauses)}; total {sum(s for _, s in pauses):.2f} s")
    for g in (0, 1, 2):
        runs = []
        for _ in range(3):
            t = time.perf_counter()
            gc.collect(g)
            runs.append(time.perf_counter() - t)
        print(f"  explicit gc.collect({g}): " + ", ".join(f"{r * 1e3:.1f}" for r in runs) + " ms")
    cols = list(zip(*timings))
    long = [row for row in timings if row[0] >= 200_000]
    for name, k in (("prepare (submit thread)", 1), ("place", 2), ("keep_before+keep_end", 3),
                    ("keep_reply+retire", 4)):
        print(f"  {name:24s} median {statistics.median(cols[k]) * 1e3:7.2f} ms, max {max(cols[k]) * 1e3:7.2f} ms"
              + (f"; >=200K-token prompts median {statistics.median(r[k] for r in long) * 1e3:7.2f} ms"
                 if long else ""))
    print(f"  prompts: median {statistics.median(cols[0]):,.0f} tokens, max {max(cols[0]):,} ({len(long)} >= 200K)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
