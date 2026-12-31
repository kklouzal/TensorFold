"""Hash index and retention values for the automatic prefix cache's kept prompt points (``prefixes``).

Lookup. A token sequence is keyed by its chained block hashes: blocks of ``BLOCK`` tokens, block j hashed to b_j and
h_i = sum_{j<=i} b_j * M^(i-j) (mod 2^64, M odd), so h_i identifies the whole prefix through block i. A point of n
tokens is keyed (n, h_{n//B}, its tail tokens past the last whole block). A prompt is hashed once (vectorized, cached
by identity across a held request's retries: callers pass the same list; or built before admission and
``offer``ed: DeepSeek-V4.1 hashes on the submitting thread), and a point is a candidate prefix of it when
its block hash equals the prompt's at the same block and its tail tokens equal the prompt's there: one integer and at
most B - 1 token comparisons per point, not a slice comparison of up to the point's whole length. The candidates are
ordered longest first (ties: the caller's order, as the scans this replaced) and only the one a caller selects is
compared token by token (``longest``): a hash collision is skipped and counted, never served.

The index is derived from the owner's ``kept`` list and its host tier's entries on every lookup (identity-keyed key
cache, no token work for points already seen), so every path that drops or rewrites kept points (eviction, a resume
in place, a failed slot, host restore/drop/load) is reflected without hooks. Nothing here is persisted.

Values. Each distinct point key is a node with a reuse count and last use (and ``refs``: forks copied from it). A
kept point's retention value is saved_tokens x (0.5 if hits == 0 else 1 + hits) x 0.5^((now - last_use) / halflife):
``hits`` decays with the same half-life and gains one per use (a resume, fork or host restore of the node or of a point
extending it; a keep is a use with no hit; a newly kept point inherits its chain's previous point's count). A point
never reused counts its tokens at half weight (a value prior), so one-shot checkpoints (a chunk split, a lone prompt's
end) rank below proven shared prefixes of similar size. A reused node forgotten because no kept point or host entry holds
its key any more (an eviction, a host drop) leaves its (hits, last use) in a bounded LRU (``HISTORY_CAP`` keys); a later
node for the same key (the point kept again, or re-keyed by a host restore) starts from it, decayed by its age, instead of fresh: a shared preamble evicted by churn
keeps its reuse history. A host-tier entry's value (``weight(ids, host=True)``: Gemma 4 SM70 and DeepSeek-V4.1
``HostTier``) uses the same count with its own recency half-life, ``HOST_HALFLIFE``: a host entry costs host RAM, not
a VRAM slot, so an idle conversation's spilled chain outlasts a burst of agent churn (the reuse count still decays
with ``halflife``). ``clock`` is injectable for tests.

Instrumentation (/stats ``prefix_cache``): admission lookup time (the index work of one placement: hashing, candidate
matching, verification) over the last ``SAMPLES`` admissions, and points the VRAM cache evicted by value that a
later prompt extends (whole-block granularity: the point's block hash; the ``EVICTED_CAP`` most recent evictions
remembered), counted once at the admission whose placement succeeds: within ``REUSE_WINDOW`` seconds
(``evicted_reused``) and at any age (``evicted_extended``, by age band, with the tokens the placement did not resume).
A restored host tier's points are keyed at startup (``prime``), not by the first admission's lookup.

Token sequences. Every method takes lists, tuples or ``compact`` arrays (``array('i')``, int32) as token sequences,
compared by value whatever their type. A long-lived holder keeps its sequences compact (DeepSeek-V4.1's kept points and
host tier): an ``array`` is one buffer the cyclic garbage collector never walks, where a list of 600K tokens is 600K
pointers that every collection reaching it visits (rank 0's 1.5-2.2 s full collections, 2026-12-07), and slicing or
comparing it is a ``memcpy``/``memcmp`` (the index compares compact sequences through their int32 views). The recent
prompts a request's lookups hashed hold its token list only until the request is over (``release``: DeepSeek-V4.1
retires each request through it); then their compact ids.
"""

from __future__ import annotations

import time
from array import array
from collections import OrderedDict

import numpy as np

BLOCK = 64                  # tokens per hashed block
HALFLIFE = 120.0            # seconds: default value half-life (--prefix-value-halflife)
HOST_HALFLIFE = 1800.0      # seconds: host-tier entries' recency half-life (fixed)
REUSE_WINDOW = 60.0         # seconds: an evicted point a prompt extends within this counts as evicted-then-reused
EVICTED_CAP = 4096          # evicted point hashes remembered (the most recent evictions, at any age)
AGE_BANDS = ((60.0, "le_1m"), (600.0, "le_10m"), (3600.0, "le_1h"), (float("inf"), "gt_1h"))   # evicted_extended
HISTORY_CAP = 4096          # evicted nodes' reuse histories remembered (LRU)
SAMPLES = 1024              # admission lookup times kept for the percentiles

_M = 0x9E3779B97F4A7C15                       # odd: invertible mod 2^64
_M_INV = pow(_M, -1, 1 << 64)
_MIX = np.uint64(0xBF58476D1CE4E5B9)
# Fixed per-position block coefficients (odd), deterministic across processes and ranks.
_R = (np.random.default_rng(0x7F4A7C15).integers(0, 1 << 63, size=BLOCK, dtype=np.uint64) << np.uint64(1)) | \
    np.uint64(1)


if array("i").itemsize != 4:
    raise ImportError("compact token sequences are C int arrays, which must be 32 bits here")


def compact(tokens) -> array:
    """``tokens`` as a compact sequence (``array('i')``; itself when it is one). OverflowError when a token does not
    fit int32 (token ids are below 2^31: the engines validate them, image span ids included)."""
    return tokens if type(tokens) is array and tokens.typecode == "i" else array("i", tokens)


def _view(tokens):
    """The int32 view of a compact sequence (no copy), else None."""
    return np.frombuffer(tokens, dtype=np.int32) if type(tokens) is array and tokens.typecode == "i" else None


def _int64(tokens) -> np.ndarray:
    values = _view(tokens)
    return values.astype(np.int64) if values is not None else np.frombuffer(array("q", tokens), dtype=np.int64)


def chain(tokens, blocks: int) -> list[int]:
    """h_1..h_blocks of ``tokens`` (whole blocks only)."""
    if blocks <= 0:
        return []
    return _chain(_int64(tokens[:blocks * BLOCK]), blocks)


def _chain(values, blocks: int) -> list[int]:
    """``chain`` of the int64 token array ``values`` (at least ``blocks`` whole blocks)."""
    if blocks <= 0:
        return []
    flat = values[:blocks * BLOCK].view(np.uint64)
    with np.errstate(over="ignore"):
        b = (flat.reshape(blocks, BLOCK) * _R).sum(axis=1, dtype=np.uint64)
        b ^= b >> np.uint64(31)
        b *= _MIX
        b ^= b >> np.uint64(29)
        down = _powers(_M_INV, blocks)
        up = _powers(_M, blocks)
        h = up * np.cumsum(b * down, dtype=np.uint64)
    return h.tolist()


def _powers(base: int, n: int) -> np.ndarray:
    """base^0 .. base^(n-1) mod 2^64: a wrapping cumulative product."""
    out = np.full(n, base, dtype=np.uint64)
    out[0] = 1
    with np.errstate(over="ignore"):
        return np.cumprod(out, dtype=np.uint64)


def key_of(tokens) -> tuple:
    """(n, h_{n//B} or 0, tail tokens) of a whole sequence."""
    n = len(tokens)
    k = n // BLOCK
    return n, chain(tokens, k)[-1] if k else 0, tuple(tokens[k * BLOCK:])


def checked_halflife(value) -> float:
    """``--prefix-value-halflife`` seconds (None: ``HALFLIFE``), a positive finite number."""
    if value is None:
        return HALFLIFE
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise ValueError("--prefix-value-halflife must be a positive finite number of seconds")
    return float(value)


class Node:
    __slots__ = ("hits", "last", "refs")

    def __init__(self, now: float) -> None:
        self.hits, self.last, self.refs = 0.0, now, 0


def _int32(values):
    """``values`` (int64) as int32 when every token fits (always, for token ids below 2^31), else None."""
    if not len(values) or 0 <= int(values.min()) and int(values.max()) < 1 << 31:
        return values.astype(np.int32)
    return None


def _same(a, b) -> bool:
    """Token equality of two sequences of any representation (a list never equals an ``array`` by ``==``)."""
    return a == b if type(a) is type(b) else list(a) == list(b)


class PromptHash:
    """A prompt's block chain and its tokens compact (``ids``, None when a token does not fit int32; ``tokens``
    itself when compact) with their int32 view (``array``), computed once (held by reference so its identity stays
    valid). The array verifies candidates (``longest``): comparing two arrays of 680K tokens takes well under a
    millisecond, slicing and comparing the lists ~20 ms; a holder of long-lived sequences cuts them from ``ids``
    (DeepSeek-V4.1's kept points). ``values``: the tokens as an int64 array when the caller has one (a request's
    validation copy), else converted here (~9 ms per 285K tokens from a list). Pure: any thread may build one (a
    request's own, before its admission: ``PrefixIndex.offer``)."""

    __slots__ = ("tokens", "length", "chain", "ids", "array", "_blocks")

    def __init__(self, tokens, values=None) -> None:
        self.tokens, self.length = tokens, len(tokens)
        if values is None:
            values = _int64(tokens)
        elif values.dtype != np.int64 or values.shape != (self.length,):
            raise ValueError("a prompt hash takes the prompt's own int64 token array")
        self.chain = _chain(values, self.length // BLOCK)
        if _view(tokens) is not None:
            self.ids = tokens
        else:
            narrow = _int32(values)
            self.ids = None if narrow is None else array("i", narrow.tobytes())
        self.array = None if self.ids is None else _view(self.ids)
        self._blocks = None

    def blocks(self) -> set:
        """``chain`` as a set, for an index keyed by block hash; made at the first call (0.25 ms per 326K tokens)."""
        if self._blocks is None:
            self._blocks = set(self.chain)
        return self._blocks

    def extends(self, key) -> bool:
        """Whether a point keyed ``key`` may be a prefix of this prompt (hash equality; ``longest`` verifies)."""
        n, h, tail = key
        if n > self.length:
            return False
        k = n // BLOCK
        if k and self.chain[k - 1] != h:
            return False
        return not tail or tuple(self.tokens[k * BLOCK:n]) == tail


class PrefixIndex:
    def __init__(self, *, halflife: float = HALFLIFE, clock=time.monotonic) -> None:
        self.halflife = checked_halflife(halflife)
        self.clock = clock
        self._keys: dict[int, tuple] = {}             # id(sequence) -> (sequence, key, int32 tokens or None)
        self._verified: dict[tuple, tuple] = {}       # (id(prompt), id(ids)) -> (prompt, ids): verified since the admission began
        self._prompts: OrderedDict = OrderedDict()   # id(prompt) -> PromptHash (a few recent prompts)
        self.nodes: dict[tuple, Node] = {}
        self._evicted: OrderedDict = OrderedDict()   # block hash -> (blocks, eviction time, point length)
        self._matched: list = []                     # this admission's remembered evictions its prompt extends
        self._history: OrderedDict = OrderedDict()   # key -> (hits, last use) of evicted reused nodes
        self._ring = [0.0] * SAMPLES                 # admission lookup times (seconds), a ring
        self._count = 0
        self._pending = 0.0
        self.evicted_reused = 0
        self.evicted_extended = 0
        self.evicted_extended_tokens = 0
        self.evicted_extended_max_age = 0.0
        self.evicted_extended_ages = {name: 0 for _, name in AGE_BANDS}
        self.collisions = 0

    # ------------------------------------------------------------------------------------------ keys
    def key(self, tokens) -> tuple:
        held = self._keys.get(id(tokens))
        if held is not None and held[0] is tokens:
            return held[1]
        start = time.perf_counter()
        cover = self._covering(tokens)
        if cover is None:
            key = key_of(tokens)
        else:                                          # a prefix of a hashed prompt: its chain, no rehash
            n = len(tokens)
            k = n // BLOCK
            key = n, cover.chain[k - 1] if k else 0, tuple(tokens[k * BLOCK:])
        self._pending += time.perf_counter() - start
        self._keys[id(tokens)] = (tokens, key, _view(tokens))
        return key

    def cached_key(self, tokens) -> tuple | None:
        """``key``'s cached result for ``tokens`` (by identity), or None: no hashing and no cache write, so a reading
        on another thread (/stats) never mutates the index the scheduler thread owns."""
        held = self._keys.get(id(tokens))
        return held[1] if held is not None and held[0] is tokens else None

    def share(self, ids, source) -> None:
        """Key ``ids`` from ``source``'s hashed chain, no token comparison: the caller guarantees ``ids`` equals
        ``source[:len(ids)]`` or extends ``source`` (a kept point cut from a request's prompt, a reply end: prompt +
        reply), ``source`` being a prompt this index hashed (an admission's lookup); otherwise ``key`` hashes it.
        Only the blocks past ``source``'s are hashed (a reply end: its reply's blocks)."""
        held = self._keys.get(id(ids))
        if held is not None and held[0] is ids:
            return
        hashed = self._prompts.get(id(source))
        if hashed is None or hashed.tokens is not source or hashed.length != len(source):
            self.key(ids)
            return
        start = time.perf_counter()
        n = len(ids)
        k = n // BLOCK
        have = min(k, len(hashed.chain))
        if k == 0:
            h = 0
        elif have == k:
            h = hashed.chain[k - 1]
        else:                                          # h_k = h_have * M^(k - have) + the chain of the blocks past it
            rest = chain(ids[have * BLOCK:], k - have)[-1]
            h = ((hashed.chain[have - 1] if have else 0) * pow(_M, k - have, 1 << 64) + rest) % (1 << 64)
        values = _view(ids)                            # compact ids: their own view
        if values is None:
            values = hashed.array                      # a view of the source's tokens (a prefix), no copy
            if values is not None and n > hashed.length:   # an extension: the source's tokens and the rest
                rest = _int32(_int64(ids[hashed.length:]))
                values = None if rest is None else np.concatenate((values, rest))
            values = None if values is None else values[:n]
        self._keys[id(ids)] = (ids, (n, h, tuple(ids[k * BLOCK:])), values)
        self._pending += time.perf_counter() - start

    def _covering(self, tokens):
        """A recently hashed prompt ``tokens`` is a prefix of (verified token by token), or None: the kept points a
        request keeps are prefixes of its prompt, so their keys and hit paths reuse its chain (a 650K-token chain
        costs tens of milliseconds of scheduler-thread time; the comparison a few)."""
        n = len(tokens)
        values = _view(tokens)
        for hashed in reversed(self._prompts.values()):
            if len(hashed.tokens) == hashed.length >= n and (not n or hashed.tokens[n - 1] == tokens[-1]) and (
                    _same(hashed.tokens[:n], tokens) if values is None or hashed.array is None
                    else np.array_equal(hashed.array[:n], values)):
                return hashed
        return None

    def offer(self, hashed: PromptHash, prompt) -> None:
        """``prompt``'s hash built before its admission (``PromptHash``, off the scheduler thread): its lookups then
        hash nothing. Ignored unless it was built from this very list at its current length."""
        if hashed.tokens is prompt and hashed.length == len(prompt):
            held = self._prompts.get(id(prompt))
            if held is None or held.tokens is not prompt or held.length != len(prompt):
                self._remember(prompt, hashed)

    def release(self, prompt) -> None:
        """``prompt``'s request is over: its recent-prompt entry (``offer``/``_prompt``) keeps serving ``_covering``
        from its compact ``ids``, keyed by their identity, instead of keeping the token list alive (a recent prompt
        list of 600K tokens costs ~4 ms in every garbage collection that reaches it, and the full collections reach
        all eight; 2026-12-07). Dropped when it has no compact ids. Lookups by the list's identity never come again."""
        key = id(prompt)
        hashed = self._prompts.get(key)
        if hashed is None or hashed.tokens is not prompt or hashed.ids is prompt:
            return
        if hashed.ids is None:
            del self._prompts[key]
            return
        hashed.tokens = hashed.ids
        self._prompts = OrderedDict((id(hashed.ids) if k == key else k, v) for k, v in self._prompts.items())

    def _remember(self, prompt, hashed: PromptHash) -> PromptHash:
        self._prompts[id(prompt)] = hashed
        while len(self._prompts) > 8:
            self._prompts.popitem(last=False)
        return hashed

    def _prompt(self, prompt) -> PromptHash:
        hashed = self._prompts.get(id(prompt))
        if hashed is not None and hashed.tokens is prompt and hashed.length == len(prompt):
            self._prompts.move_to_end(id(prompt))
            return hashed
        return self._remember(prompt, PromptHash(prompt))

    def prune(self, live) -> None:
        """Forget keys and nodes of sequences not in ``live`` (every live sequence; after each placement, so the key
        cache never holds a dropped point's token list); a forgotten reused node's history goes to ``_history``."""
        live = list(live)
        keys = {self.key(seq) for seq in live}         # every live sequence's key is now cached
        ids = {id(seq) for seq in live}
        if len(self._keys) > len(ids):
            self._keys = {i: held for i, held in self._keys.items() if i in ids}
        if any(k not in keys for k in self.nodes):
            for k, node in self.nodes.items():
                if k not in keys and node.hits:        # a reused point no copy holds any more: remember its history
                    self._history.pop(k, None)
                    self._history[k] = (node.hits, node.last)
            while len(self._history) > HISTORY_CAP:
                self._history.popitem(last=False)
            self.nodes = {k: node for k, node in self.nodes.items() if k in keys}

    # ------------------------------------------------------------------------------------------ lookup
    def longest(self, prompt, items, accept=None, *, limit=None, minimum=0, prefer=None):
        """The (ids, payload) of ``items`` (in tie order) whose ids is the longest prefix of ``prompt`` with
        ``minimum <= len(ids) <= limit`` (default: shorter than the prompt) that ``accept(payload)`` takes, verified
        token by token, or None. ``prefer(payload)`` true orders a payload first among equal lengths."""
        start = time.perf_counter()
        hashed = self._prompt(prompt)
        top = len(prompt) - 1 if limit is None else limit
        found = []
        for order, (ids, payload) in enumerate(items):
            n = len(ids)
            if minimum <= n <= top and hashed.extends(self.key(ids)):
                found.append((-n, 0 if prefer is None or prefer(payload) else 1, order, ids, payload))
        found.sort(key=lambda c: c[:3])
        chosen = None
        for neg, _p, _o, ids, payload in found:
            if accept is not None and not accept(payload):
                continue
            pair = (id(prompt), id(ids))
            held = self._verified.get(pair)
            if held is None or held[0] is not prompt or held[1] is not ids:
                if not self._equal(hashed, ids):
                    self.collisions += 1
                    continue
                self._verified[pair] = (prompt, ids)
            chosen = (ids, payload)
            break
        self._pending += time.perf_counter() - start
        return chosen

    def admitting(self) -> None:
        """An admission's lookup starts: index work since the last one (keys of points kept while prefilling) is
        not its time."""
        self._pending = 0.0
        self._verified.clear()

    def _equal(self, hashed, ids) -> bool:
        """Whether ``ids`` equals the hashed prompt's first ``len(ids)`` tokens, token by token: by their int32
        arrays when both are known (``share``, compact ids), else by value (``_same``)."""
        held = self._keys.get(id(ids))
        values = held[2] if held is not None and held[0] is ids and held[2] is not None else _view(ids)
        if values is not None and hashed.array is not None:
            return bool(np.array_equal(hashed.array[:len(ids)], values))
        return _same(hashed.tokens[:len(ids)], ids)

    def admitted(self) -> None:
        """One admission's lookup is done: record its index time. Evictions its prompt extends that ``resumed`` did
        not count (a placement that failed: the request is held and retried) stay remembered."""
        self._ring[self._count % SAMPLES] = self._pending
        self._count += 1
        self._pending = 0.0
        self._verified.clear()          # a pair serves one admission's prompt only: no prompt list outlives it
        self._matched = []

    def prime(self, points) -> None:
        """Key one chain's points now (a restored host entry, at startup), not at the first admission's lookup: the
        longest is hashed once and each shorter point a prefix of it (``_covering``: verified token by token) takes
        its chain's hash, no hashing of its own. Not admission time."""
        if not points:
            return
        self._prompt(max(points, key=len))
        for ids in points:
            self.key(ids)
        self._pending = 0.0

    # ------------------------------------------------------------------------------------------ values
    def _decay(self, age: float, halflife: float | None = None) -> float:
        return 0.5 ** (max(0.0, age) / (self.halflife if halflife is None else halflife))

    def node(self, ids) -> Node:
        key = self.key(ids)
        node = self.nodes.get(key)
        if node is None:
            node = self.nodes[key] = Node(self.clock())
            held = self._history.pop(key, None)
            if held is not None:                       # an evicted node's reuse history (decayed by ``weight``/``kept``)
                node.hits, node.last = held
        return node

    def kept(self, ids, previous=None) -> None:
        """A point was kept: a use without a hit. A point extending ``previous`` (its chain's next shorter point)
        inherits that point's decayed reuse count when larger: a continuation of a reused conversation is as likely
        reused as the point it continued (its newest message start then outlives the older turns' points)."""
        node, now = self.node(ids), self.clock()
        node.hits *= self._decay(now - node.last)
        node.last = now
        if previous is not None:
            before = self.nodes.get(self.key(previous))
            if before is not None:
                node.hits = max(node.hits, before.hits * self._decay(now - before.last))

    def hit(self, ids, *, fork: bool = False, prompt=None) -> None:
        """A prompt reused the point (``fork``: copied it into another slot): a hit on its node and on every node it
        extends (the reuse went through them: a conversation's system block gains with each of its turns). Prefix
        nodes are matched by hash alone (a collision misattributes a hit, never a served state). ``prompt``: the
        admission's prompt ``ids`` prefixes (its chain, hashed by the lookup, serves; no token comparison)."""
        start = time.perf_counter()
        node, now = self.node(ids), self.clock()
        if fork:
            node.refs += 1
        path = None if prompt is None else self._prompts.get(id(prompt))   # ``ids`` is a prefix of the prompt
        if path is None or path.tokens is not prompt or path.length != len(prompt):
            path = self._covering(ids) or self._prompt(ids)
        for key, other in self.nodes.items():
            if other is node or key[0] < len(ids) and path.extends(key):
                other.hits = other.hits * self._decay(now - other.last) + 1.0
                other.last = now
        self._pending += time.perf_counter() - start

    def refs(self, ids) -> int:
        node = self.nodes.get(self.key(ids))
        return 0 if node is None else node.refs

    def weight(self, ids, *, host: bool = False) -> float:
        """(0.5 if never reused else 1 + hits) x decay(now - last use): a point's value per token it saves. ``host``:
        a host-tier entry's, its recency decaying with ``HOST_HALFLIFE`` (the module docstring)."""
        return self.key_weight(self.key(ids), host=host)

    def key_weight(self, key, *, host: bool = False) -> float:
        """``weight`` of the node keyed ``key`` (0 without one): for holders of a key whose token list may be gone
        from the key cache (a session pin), so it is never rehashed."""
        node = self.nodes.get(key)
        if node is None:
            return 0.0
        d = self._decay(self.clock() - node.last, HOST_HALFLIFE if host else None)
        return (1.0 + node.hits if node.hits else 0.5) * d

    # ------------------------------------------------------------------------------------------ instrumentation
    def evicted(self, ids) -> None:
        """The VRAM cache dropped this point by value (whole-block key; shorter points are not tracked)."""
        n, h, _tail = self.key(ids)
        k = n // BLOCK
        if not k:
            return
        held = self._evicted.pop(h, None)
        self._evicted[h] = (k, self.clock(), n if held is None or held[0] != k else max(n, held[2]))
        while len(self._evicted) > EVICTED_CAP:
            self._evicted.popitem(last=False)

    def note_reuse(self, prompt) -> None:
        """Find the remembered evictions this prompt extends (``resumed`` counts them once its placement succeeds):
        a walk over the shorter of the remembered evictions and the prompt's block chain."""
        if not self._evicted:
            return
        start = time.perf_counter()
        chain_ = self._prompt(prompt).chain
        if len(self._evicted) < len(chain_):
            self._matched = [(h, *held) for h, held in self._evicted.items()
                             if held[0] <= len(chain_) and chain_[held[0] - 1] == h]
        else:
            evicted = self._evicted
            self._matched = [(h, *evicted[h]) for k, h in enumerate(chain_, 1)
                             if h in evicted and evicted[h][0] == k]
        self._pending += time.perf_counter() - start

    def resumed(self, cached: int) -> None:
        """The admission's placement succeeded resuming ``cached`` tokens: count each remembered eviction its prompt
        extends once (``evicted_reused`` within ``REUSE_WINDOW``; ``evicted_extended`` at any age, by age band) and
        the tokens lost: the longest such point's length past what the placement resumed."""
        if not self._matched:
            return
        start = time.perf_counter()
        now = self.clock()
        longest = 0
        for h, _k, when, n in self._matched:
            if self._evicted.pop(h, None) is None:
                continue
            age = max(0.0, now - when)
            self.evicted_reused += int(age <= REUSE_WINDOW)
            self.evicted_extended += 1
            self.evicted_extended_ages[next(name for bound, name in AGE_BANDS if age <= bound)] += 1
            self.evicted_extended_max_age = max(self.evicted_extended_max_age, age)
            longest = max(longest, n)
        self.evicted_extended_tokens += max(0, longest - cached)
        self._matched = []
        self._pending += time.perf_counter() - start

    def record(self) -> dict:
        """/stats fields (read on another thread: one list slice of the ring)."""
        count = self._count
        samples = sorted(self._ring[:min(count, SAMPLES)])

        def pct(q):
            return None if not samples else round(samples[min(len(samples) - 1, int(q * len(samples)))] * 1e6, 1)

        return {"lookup_us_p50": pct(0.5), "lookup_us_p99": pct(0.99), "lookup_samples": count,
                "evicted_reused": self.evicted_reused, "evicted_extended": self.evicted_extended,
                "evicted_extended_tokens": self.evicted_extended_tokens,
                "evicted_extended_by_age": dict(self.evicted_extended_ages),
                "evicted_extended_max_age_s": round(self.evicted_extended_max_age, 1),
                "index_collisions": self.collisions}
