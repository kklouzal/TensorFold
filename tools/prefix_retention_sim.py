"""Trace-replay simulation of the kept-point prefix cache's retention, on CPU (evidence for the value recency factor).

It drives the real DeepSeek-V4.1 rank-0 owner (``families/deepseek_v4/cuda/prefix.PrefixOwner``: qwen4_exp
``prefixes`` placement/eviction, ``prefix_index`` values, ``prefix_pins`` and the DS41 ``HostTier`` over a lazily
grown ``HostArena``) through the Decoder's call sequence (``place``, ``keep_before`` per chunk, ``keep_end``,
``keep_reply``, ``retire_slot``) with a recording engine stand-in: announcements are recorded only (no GPU or slab
copies), the KV ledger, snapshot sizes and host extent bytes use production's per-rank sizes. Time is simulated
(one injected wall clock for the owner's value clock, the index's instrumentation and the pins); a request holds its
slot for its prefill (computed tokens / ``PREFILL_TPS``) and decode (reply tokens / ``DECODE_TPS``) time.
Everything is a function of the seed.

Policies (the value recency factor in VRAM values (``prefixes``) and in host-entry values (``PrefixIndex.weight``
with ``host=True``: ``HostTier._value`` and a spill's own value); the reuse count's decay is the VRAM factor's
exponential in all):
  exp120     0.5^(age/120 s) in both, pins 30 s   (the serving defaults before 2026-12-03)
  hyp120     1/(1 + age/120 s) in both, pins 30 s (it also halves at one half-life, with a long tail)
  exp1800    0.5^(age/1800 s) in both, pins 3600 s (a deployment workaround: --prefix-value-halflife 1800
             --prefix-pin-ttl 3600)
  hypvram    hyp120 in VRAM, exp120 for host entries
  hyphost    exp120 in VRAM, hyp120 for host entries
  host600    exp120 in VRAM, 0.5^(age/600 s) for host entries
  host1800   exp120 in VRAM, 0.5^(age/1800 s) for host entries (``HOST_HALFLIFE``, the serving defaults)
A ``-nofork`` suffix runs a policy without ``prefixes._fork_into_victim`` (a point to fork with no free slot goes
cold, as before 2026-12-03). An ``@mode`` suffix picks the value clock ``now`` (none: ``wall``):
  wall       wall time (the serving clock before 2026-12-03)
  busy       ``prefix_index.ActivityClock``: wall time while a request is admitted, filling or decoding, frozen
             otherwise (the serving clock since 2026-12-03)

Workloads (fixed before any comparison):
  a  agent churn (AGENTS loops: 12K shared preamble + 13K task, +0.5-2K per turn, 5-30 s between turns, 15-60 turns
     per session, sub-agents) for WARMUP s; then one 644K-token conversation is served, idles ``idle`` minutes while
     the churn continues and returns with one more message. Reports its re-prefilled tokens on return and how long
     its servable prefix stayed at least 90 % of the conversation (probed every 10 s while idle).
  b  the same agent churn for 60 min after the warmup, no long conversation (regression check).
  c  MIX_AGENTS agent loops and HUMANS human-paced conversations (initial length log-uniform 5K-700K, idle times
     log-normal with a 3 min median, sigma 1) for 120 min after the warmup.
  d  one person's server for OWNER_HOURS h, no warmup (``Sim.single_owner``): a long conversation (300K-700K) and
     bursts of 4-12 agent loops for 5-20 min alternate, each after an idle gap (log-normal, 15 min median, sigma 1,
     at most 2 h); the conversation resumes for 1-4 turns (2 min median between them) after each gap. The first
     sessions' shared preambles count as re-prefilled (the same in every policy).

Re-prefilled tokens: per request, the tokens of its prompt an earlier request already computed (``known``: the
previous turn's prompt and reply, or a shared preamble already served) minus what it resumed (``cached``).

    python tools/prefix_retention_sim.py --workload a --policy hyp120 --host-gib 2 --seed 1 --idle 15
    python tools/prefix_retention_sim.py --matrix out.jsonl --jobs 8 [--policies exp120 exp120-nofork ...]
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Production DS41 TP8 (per rank): --parallel 16, keep_slots 16 (96 kept points), 7.32M-token pool, 850 B/token.
STREAMS, KEEP_SLOTS, CONTEXT, PROMPT_ROWS = 16, 16, 1 << 20, 8192
TOKEN_BYTES = 850
PAGE_BYTES = 64 * TOKEN_BYTES
POOL_PAGES = 7_320_000 // 64
SNAP_BYTES = -(-(5_452_000) // PAGE_BYTES) * PAGE_BYTES        # a kept point's rings + C2 + Engram (~5.2 MiB)
VOCAB = 129_280                                                 # exact ends' last-row logits (FP32) on rank 0
MAX_TOKENS = 32_768                                             # requests' max_tokens (the ledger reservation)
PREFILL_TPS, DECODE_TPS = 3000.0, 40.0
WARMUP = 900.0
AGENTS, MIX_AGENTS, HUMANS = 12, 8, 10
PROBE = 10.0
LONG = 644_000
OWNER_HOURS = 8

# name: ((VRAM factor, half-life s), (host-entry factor, half-life s), pin TTL s)
POLICIES = {"exp120": (("exp", 120.0), ("exp", 120.0), 30.0), "hyp120": (("hyp", 120.0), ("hyp", 120.0), 30.0),
            "exp1800": (("exp", 1800.0), ("exp", 1800.0), 3600.0),
            "hypvram": (("hyp", 120.0), ("exp", 120.0), 30.0), "hyphost": (("exp", 120.0), ("hyp", 120.0), 30.0),
            "host600": (("exp", 120.0), ("exp", 600.0), 30.0), "host1800": (("exp", 120.0), ("exp", 1800.0), 30.0)}
# value clock modes (a policy's ``@mode`` suffix; none: wall): wall time or activity time (``ActivityClock``, the
# serving clock)
MODES = ("wall", "busy")
U, A, T, E = 3, 4, 5, 6                                         # message start, assistant, think, end of turn


class _Buf:
    """A pinned chunk stand-in (only its size is read: slab copies are not simulated)."""

    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n


class _Head:
    def clone(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def numel(self):
        return VOCAB

    def element_size(self):
        return 4


HEAD = _Head()


class Engine:
    """The surface PrefixOwner reads; announcements are counted, OP_HGROW grows the arena (every rank agrees)."""

    def __init__(self, halflife, pin_ttl, host_bytes):
        from tensorfold.families.deepseek_v4.cuda.kernels.kv_pack import I_ROW
        from tensorfold.families.deepseek_v4.cuda.prefix import HostArena
        self.context, self.prompt_rows, self.streams, self.keep_slots = CONTEXT, PROMPT_ROWS, STREAMS, KEEP_SLOTS
        self.prefix_value_halflife = halflife
        self.prefix_pin = (pin_ttl, None, 0.25)
        self.page_bytes, self.snap_bytes, self.budget = PAGE_BYTES, SNAP_BYTES, POOL_PAGES * PAGE_BYTES
        self.layout = SimpleNamespace(regions={0: (1, None, None, None)}, compressed_row_bytes=TOKEN_BYTES - I_ROW)
        self.host_per_rank = host_bytes
        self.host_slab = HostArena(host_bytes, allocate=_Buf) if host_bytes else None
        self.kv_restored = None
        self.ops = 0

    def slot_bytes(self, capacity):
        return -(-capacity // 64) * self.page_bytes

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        from tensorfold.families.deepseek_v4.cuda.prefix import OP_HGROW
        from tensorfold.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES
        self.ops += 1
        if op == OP_HGROW:
            self.host_slab.grow(a * BLOCK_BYTES)
            return True
        return None


def owner(policy, host_bytes, clock):
    from tensorfold.families.deepseek_v4.cuda import prefix
    from tensorfold.families.qwen4_exp.cuda.prefix_index import HOST_HALFLIFE

    base, mode = _split(policy)
    in_vram, in_host, pin_ttl = POLICIES[base]

    class Owner(prefix.PrefixOwner):
        broken = None

    o = Owner()
    o.e, o.streams, o.filling = Engine(in_vram[1], pin_ttl, host_bytes), {}, []
    o._init_prefix(o.e, None)
    index = o.prefix_index
    if any(kind != "exp" for kind, _h in (in_vram, in_host)) or in_host[1] != HOST_HALFLIFE:
        index.weight = _weight(index, in_vram, in_host)
    o.prefix_activity.wall = index.wall = o.prefix_pins.clock = clock
    if mode == "wall":
        index.clock = clock
    return o


def _weight(index, in_vram, in_host):
    """A policy's value per token (``PrefixIndex.weight``'s formula with the policy's recency factors)."""
    def weight(ids, *, host=False):
        kind, h = in_host if host else in_vram
        node = index.nodes.get(index.key(ids))
        if node is None:
            return 0.0
        age = max(0.0, index.clock() - node.last)
        recency = 0.5 ** (age / h) if kind == "exp" else 1.0 / (1.0 + age / h)
        return (1.0 + node.hits if node.hits else 0.5) * recency
    return weight


def _split(policy):
    """(recency policy, clock mode) of a policy name ``base[-nofork][@clock]``."""
    name, _, mode = policy.partition("@")
    return name.removesuffix("-nofork"), mode or "wall"


@contextmanager
def _patched(policy):
    """No slab copies (the ranks' work); a ``-nofork`` policy without fork-into-victim."""
    from tensorfold.families.gemma4.sm70 import prefix_host
    from tensorfold.families.qwen4_exp.cuda import prefixes
    saved = prefix_host._to_slab, prefixes._fork_into_victim
    prefix_host._to_slab = lambda slab, offset, tensor: tensor
    if policy.partition("@")[0].endswith("-nofork"):
        prefixes._fork_into_victim = lambda owner, fork, prompt, extent: None
    try:
        yield
    finally:
        prefix_host._to_slab, prefixes._fork_into_victim = saved


class Conversation:
    """A growing token history with its message starts (the points the encoder would report)."""

    def __init__(self, sim, tokens=(), marks=()):
        self.sim, self.tokens, self.marks = sim, list(tokens), list(marks)

    def add(self, n, start=U):
        """Append a message: its start marker (a point) and ``n`` fresh tokens."""
        self.marks.append(len(self.tokens))
        self.tokens.append(start)
        self.tokens.extend(self.sim.fresh(n))

    def prompt(self):
        """The prompt: the history and a generation header (the reply starts after it: also a point)."""
        p = self.tokens + [A, T]
        self.sim.marks[id(p)] = (p, sorted(self.marks))
        return p


class Sim:
    def __init__(self, policy, host_gib, seed):
        self.now = 0.0
        self.rng = random.Random(seed)
        self.tok = random.Random(seed ^ 0x5EED)
        self.events, self.seq = [], 0
        self.o = owner(policy, int(host_gib * (1 << 30)), lambda: self.now)
        self.o.points = self.points
        self.marks: dict[int, tuple] = {}
        self.queue, self.sid = [], 0
        self.stats: dict[str, list[int]] = {}           # class -> [requests, known, cached]
        self.computed = 0                               # prompt tokens computed (not resumed) since the stats began

    def reset(self):
        """Start counting (after a warmup)."""
        self.stats.clear()
        self.computed = 0

    def fresh(self, n):
        return [self.tok.randrange(16, 120_000) for _ in range(n)]

    def points(self, prompt):
        held = self.marks.get(id(prompt))
        return [] if held is None or held[0] is not prompt else [p for p in held[1] if 0 < p < len(prompt)]

    def at(self, t, fn):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, fn))

    def run(self, until):
        while self.events and self.events[0][0] <= until:
            t, _, fn = heapq.heappop(self.events)
            self.now = t
            fn()
        self.now = max(self.now, until)

    # ------------------------------------------------------------------------------------------ requests
    def submit(self, prompt, reply, known, kind, done):
        self.queue.append(SimpleNamespace(prompt=prompt, count=MAX_TOKENS, draft=True, reply=reply, known=known,
                                          kind=kind, done=done))
        self.admit()

    def admit(self):
        from tensorfold.cuda.memory_gate import NoRoom
        from tensorfold.families.deepseek_v4.cuda.prefix import chunk_end
        o = self.o
        while self.queue and len(o.streams) < STREAMS:
            s = self.queue[0]
            try:
                o.place(s, o._cap(len(s.prompt) + s.count), True)
            except NoRoom:
                return
            self.queue.pop(0)
            n = len(s.prompt)
            if s.head is None:
                o.filling.append(s)
                start = s.pos
                while start < n:
                    o.keep_before(s, start)
                    start = chunk_end(s.bounds, start, n)
                o.filling.remove(s)
                if s.keep_end:
                    o.keep_end(s, HEAD)
            self.sid += 1
            s.sid = self.sid
            o.streams[s.sid] = s
            row = self.stats.setdefault(s.kind, [0, 0, 0, 0])
            row[0] += 1
            row[1] += s.known
            row[2] += min(s.cached, s.known)
            row[3] += max(0, s.known - s.cached)
            self.marks.pop(id(s.prompt), None)
            s.computed = n - s.cached
            self.computed += s.computed
            self.at(self.now + s.computed / PREFILL_TPS + len(s.reply) / DECODE_TPS, lambda s=s: self.finish(s))

    def finish(self, s):
        o = self.o
        o.streams.pop(s.sid)
        s.out, s.error, s.owed = s.reply, None, []
        s.fed = len(s.prompt) + len(s.reply) - 1                 # the last reply token unfed (the usual finish)
        o.keep_reply(s)
        o.retire_slot(s)
        s.done(s)
        self.admit()

    # ------------------------------------------------------------------------------------------ sessions
    def agent(self, preamble, kind="agent", turns=None, task=13_000, then=None, stop=None):
        """One agent session: ``preamble`` (shared Conversation tokens) + a task, then tool-call turns; sub-agents
        (shared sub preamble) now and then, the parent waiting for each. ``then`` runs when it ends. From ``stop``
        (a time) on it submits nothing more (a burst's end)."""
        if stop is not None and self.now >= stop:
            return
        rng = self.rng
        conv = Conversation(self, preamble.tokens, preamble.marks)
        conv.add(task)
        turns = rng.randint(15, 60) if turns is None else turns
        state = {"left": turns, "known": len(preamble.tokens)}

        def turn():
            if stop is not None and self.now >= stop:
                return
            prompt = conv.prompt()
            reply = self.fresh(rng.randint(100, 700)) + [E]
            self.submit(prompt, reply, state["known"], kind, done)

        def done(s):
            conv.tokens = s.prompt + s.reply
            conv.marks.append(len(s.prompt))                      # the reply start
            state["known"] = len(conv.tokens) - 1
            state["left"] -= 1
            if state["left"] <= 0:
                if then is not None:
                    self.at(self.now + rng.uniform(5, 30), then)
                return
            if kind == "agent" and rng.random() < 0.08:
                def back():
                    conv.add(rng.randint(500, 2000))
                    turn()
                self.at(self.now + rng.uniform(1, 5),
                        lambda: self.agent(self.sub, "sub", rng.randint(3, 15), rng.randint(2000, 6000), back, stop))
                return
            conv.add(rng.randint(300, 1500))
            self.at(self.now + rng.uniform(5, 30), turn)

        turn()

    def agent_loop(self, stop=None):
        self.agent(self.preamble, then=lambda: self.agent_loop(stop), stop=stop)

    def human(self, length, stop):
        rng = self.rng
        conv = Conversation(self)
        conv.add(1000)                                            # system prompt
        conv.add(max(1, length - 1000))                           # the first message (a document, a pasted log)
        state = {"known": 0}

        def turn():
            if self.now >= stop:
                return
            if len(conv.tokens) + 5000 + MAX_TOKENS > CONTEXT:     # full: a new conversation
                self.human(int(math.exp(rng.uniform(math.log(5000), math.log(700_000)))), stop)
                return
            prompt = conv.prompt()
            reply = self.fresh(rng.randint(200, 3000)) + [E]
            self.submit(prompt, reply, state["known"], "human", done)

        def done(s):
            conv.tokens = s.prompt + s.reply
            conv.marks.append(len(s.prompt))
            state["known"] = len(conv.tokens) - 1
            conv.add(rng.randint(50, 2000))
            self.at(self.now + rng.lognormvariate(math.log(180.0), 1.0), turn)

        turn()

    def start_agents(self, n):
        self.preamble = Conversation(self)
        self.preamble.add(12_000)                                 # system prompt + tool definitions (shared)
        self.sub = Conversation(self)
        self.sub.add(8_000)                                       # sub-agent system prompt (shared)
        for _ in range(n):
            self.at(self.rng.uniform(0, 30), self.agent_loop)

    def single_owner(self, stop):
        """Workload (d): one person's server. A long conversation (300K-700K tokens) and bursts of agent loops
        alternate, each after an idle gap: human session (1-4 turns), gap, burst (4-12 agent loops for 5-20 min), gap,
        human session (the conversation resumed), ... until ``stop``."""
        rng = self.rng
        self.start_agents(0)
        state = {}

        def gap():
            return min(7200.0, rng.lognormvariate(math.log(900.0), 1.0))

        def new_conversation():
            conv = Conversation(self)
            conv.add(1000)                                         # system prompt
            conv.add(rng.randint(300_000, 700_000) - 1000)         # the first message (a codebase, a document)
            state.update(conv=conv, known=0)

        def session(turns):
            if self.now >= stop:
                return
            if len(state["conv"].tokens) + 5000 + MAX_TOKENS > CONTEXT:     # full: a new conversation
                new_conversation()
            prompt = state["conv"].prompt()
            reply = self.fresh(rng.randint(200, 3000)) + [E]
            self.submit(prompt, reply, state["known"], "human", lambda s: done(s, turns))

        def done(s, turns):
            conv = state["conv"]
            conv.tokens = s.prompt + s.reply
            conv.marks.append(len(s.prompt))
            state["known"] = len(conv.tokens) - 1
            conv.add(rng.randint(50, 2000))
            if turns > 1:
                self.at(self.now + rng.lognormvariate(math.log(120.0), 1.0), lambda: session(turns - 1))
            else:
                self.at(self.now + gap(), burst)

        def burst():
            if self.now >= stop:
                return
            end = self.now + rng.uniform(300.0, 1200.0)
            for _ in range(rng.randint(4, 12)):
                self.at(self.now + rng.uniform(0, 30), lambda: self.agent_loop(end))
            self.at(end + gap(), lambda: session(rng.randint(1, 4)))

        new_conversation()
        session(rng.randint(1, 4))

    # ------------------------------------------------------------------------------------------ probes
    def servable(self, prompt) -> int:
        """The longest kept or host point that prefixes ``prompt`` (tokens are random: a head, a last-token and a
        length check identify the conversation's own points)."""
        best = 0
        seqs = [k[0] for k in self.o.kept]
        if self.o.host_tier is not None:
            seqs += [p[0] for entry in self.o.host_tier.entries for p in entry["points"]]
        for ids in seqs:
            n = len(ids)
            if best < n <= len(prompt) and ids[n - 1] == prompt[n - 1] and ids[:256] == prompt[:min(n, 256)]:
                best = n
        return best

    def summary(self):
        out = {}
        for kind, (requests, known, cached, lost) in sorted(self.stats.items()):
            out[kind] = {"requests": requests, "known": known, "cached": cached, "reprefilled": lost,
                         "hit_rate": round(cached / known, 4) if known else None}
        host = self.o.host_tier
        out["total_reprefilled"] = sum(row[3] for row in self.stats.values())
        out["host"] = None if host is None else {k: host.counters[k] for k in ("spills", "evictions", "spill_bytes",
                                                                               "restores", "spill_skipped")}
        out["counters"] = dict(self.o.prefix_counters)
        out["computed"] = self.computed
        clock = self.o.prefix_index.clock
        out["value_clock_s"] = round(clock(), 1)
        return out


def run(workload, policy, host_gib, seed, idle=None):
    started = time.perf_counter()
    sim = Sim(policy, host_gib, seed)
    result = {"workload": workload, "policy": policy, "host_gib": host_gib, "seed": seed}
    with _patched(policy):
        if workload == "a":
            sim.start_agents(AGENTS)
            sim.run(WARMUP)
            sim.reset()
            conv = Conversation(sim)
            conv.add(2000)
            while len(conv.tokens) < LONG:
                conv.add(1200)
                conv.add(800, A)
            conv.tokens = conv.tokens[:LONG]
            long = {}

            def back(s):
                long["finished"] = sim.now
                conv.tokens = s.prompt + s.reply
                conv.marks.append(len(s.prompt))
                long["known"] = len(conv.tokens) - 1
                conv.add(500)
                long["prompt"] = conv.prompt()

            sim.submit(conv.prompt(), sim.fresh(800) + [E], 0, "long", back)
            while "finished" not in long:
                sim.run(sim.now + PROBE)
            end = long["finished"] + idle * 60.0
            survival = None
            while sim.now < end:
                sim.run(min(end, sim.now + PROBE))
                if survival is None and sim.servable(long["prompt"]) < 0.9 * long["known"]:
                    survival = sim.now - long["finished"]
            result.update(idle_min=idle, survival_s=survival)
            sim.stats.pop("long")
            returned = {}
            sim.submit(long["prompt"], [7, E], long["known"], "return", lambda s: returned.update(s=s))
            while "s" not in returned:
                sim.run(sim.now + PROBE)
            s = returned["s"]
            result.update(return_known=long["known"], return_cached=s.cached,
                          return_reprefilled=max(0, long["known"] - s.cached))
        elif workload == "b":
            sim.start_agents(AGENTS)
            sim.run(WARMUP)
            sim.reset()
            sim.run(WARMUP + 3600.0)
        elif workload == "c":
            sim.start_agents(MIX_AGENTS)
            stop = WARMUP + 7200.0
            for _ in range(HUMANS):
                length = int(math.exp(sim.rng.uniform(math.log(5000), math.log(700_000))))
                sim.at(sim.rng.uniform(0, WARMUP), lambda length=length: sim.human(length, stop))
            sim.run(WARMUP)
            sim.reset()
            sim.run(stop)
        elif workload == "d":
            sim.single_owner(OWNER_HOURS * 3600.0)
            sim.run(OWNER_HOURS * 3600.0)
            while sim.o.streams or sim.queue:                    # the last requests finish
                sim.run(sim.now + PROBE)
        else:
            raise ValueError(workload)
    result.update(sim.summary(), sim_s=round(sim.now, 1), wall_s=round(time.perf_counter() - started, 1))
    return result


IDLES = (0, 5, 10, 15, 20, 30, 45, 60)
SEEDS = (1, 2, 3)
HOSTS = (2, 12)


MATRIX = ("exp120", "hyp120", "exp120-nofork", "hyp120-nofork")
ALL = tuple(p + s + m for p in POLICIES for s in ("", "-nofork") for m in ("", *("@" + m for m in MODES[1:])))


def matrix(policies=MATRIX):
    """Every workload for ``policies`` at both host sizes (the attribution variants: 2 GiB/rank, idle 15/30 min)."""
    jobs = []
    for host in HOSTS:
        for seed in SEEDS:
            for policy in policies:
                attribution = policy.removesuffix("-nofork") == "hypvram"
                if attribution and host != 2:
                    continue
                idles = (15, 30) if attribution else IDLES
                jobs += [("a", policy, host, seed, idle) for idle in idles]
                jobs += [(w, policy, host, seed, None) for w in "bcd"]
    return jobs


def _job(args):
    return run(*args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workload", choices=("a", "b", "c", "d"))
    parser.add_argument("--policy", choices=ALL, default="exp120")
    parser.add_argument("--host-gib", type=float, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--idle", type=float, default=15, help="minutes the long conversation idles (workload a)")
    parser.add_argument("--matrix", type=Path, help="run every workload/policy/host/seed and append JSON lines")
    parser.add_argument("--policies", nargs="+", choices=ALL, default=MATRIX, help="the matrix's policies")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.matrix is None:
        print(json.dumps(run(args.workload, args.policy, args.host_gib, args.seed,
                             args.idle if args.workload == "a" else None)))
        return
    jobs = matrix(args.policies)
    done = set()
    if args.matrix.exists():
        for line in args.matrix.read_text().splitlines():
            r = json.loads(line)
            done.add((r["workload"], r["policy"], r["host_gib"], r["seed"], r.get("idle_min")))
    jobs = [j for j in jobs if j not in done]
    from multiprocessing import Pool
    with Pool(args.jobs) as pool, args.matrix.open("a") as out:
        for result in pool.imap_unordered(_job, jobs):
            out.write(json.dumps(result) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
