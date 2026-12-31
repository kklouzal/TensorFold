"""The prefix index of an owner whose host tier holds thousands of points (``prefix.HostTier``).

``PrefixIndex`` is told every live point at each admission, and reads all of them: the kept ones and the host tier's.
That is a few hundred points on most owners and up to ten thousand here (3,000 entries in 48 GiB), about 10 ms a turn
on the scheduler thread, which every decoding stream waits for. This index is told when the tier takes a point
(``hold``) and when it gives it up (``drop``), and finds by block hash the points and nodes a prompt can extend: one
probe per block hash filed here or per 64 tokens of the prompt, whichever are fewer. Every lookup, value and forgotten node is
the one ``PrefixIndex`` gives for the same points (tests/test_ds41_tier_index.py).

What is true between calls: a key or node is loose when the tier holds no point of it, and only a loose one can be
forgotten, so ``prune`` reads the kept points and the loose ones alone. Scheduler thread only, like its base, but for
the base's own reads from the /stats thread."""

from __future__ import annotations

import time

from providerone.families.qwen4_exp.cuda.prefix_index import HISTORY_CAP, Node, PrefixIndex


class TierIndex(PrefixIndex):
    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.held: dict[tuple, dict] = {}             # key -> {number: (ids, payload)}: the tier's points
        self._held_ids: dict[int, int] = {}           # id(sequence) -> the tier's points that are it
        self._number = 0                              # points held so far: their order
        self._loose: set[int] = set()                 # id(sequence) of each cached key the tier does not hold
        self._made: dict[tuple, int] = {}             # key -> its node's place in ``nodes``
        self._made_so_far = 0
        self._loose_nodes: set[tuple] = set()         # keys of the nodes the tier holds no point of
        self._by_hash: dict[int, set] = {}            # block hash -> the keys with it that have a point here or a node

    # ------------------------------------------------------------------------------------------ keys
    def key(self, tokens) -> tuple:
        cached = self._keys.get(id(tokens))
        if cached is not None and cached[0] is tokens:
            return cached[1]
        key = super().key(tokens)
        self._loose.add(id(tokens))
        return key

    def share(self, ids, source) -> None:
        super().share(ids, source)
        if id(ids) not in self._held_ids:
            self._loose.add(id(ids))

    def _file(self, key) -> None:
        self._by_hash.setdefault(key[1], set()).add(key)

    def _unfile(self, key) -> None:
        keys = self._by_hash[key[1]]
        keys.remove(key)
        if not keys:
            del self._by_hash[key[1]]

    def _along(self, path) -> list:
        """The filed keys that ``path`` (a ``PromptHash``) may extend, in no order. (0: points of less than a block.)"""
        found = self._by_hash.keys() & path.blocks()        # walks the smaller of the two
        found.add(0)
        return [key for h in found for key in self._by_hash.get(h, ()) if path.extends(key)]

    # ------------------------------------------------------------------------------------------ the tier's points
    def hold(self, ids, payload) -> tuple:
        """The tier took the point ``ids``; returns what ``drop`` takes."""
        key = self.key(ids)
        number, self._number = self._number, self._number + 1
        self.held.setdefault(key, {})[number] = (ids, payload)
        self._held_ids[id(ids)] = self._held_ids.get(id(ids), 0) + 1
        self._loose.discard(id(ids))
        self._loose_nodes.discard(key)
        self._file(key)
        return key, number

    def drop(self, point) -> None:
        """The tier gave up ``point``: its key and node stay until the next ``prune`` finds no kept point with them."""
        key, number = point
        points = self.held[key]
        ids, _payload = points.pop(number)
        if not points:
            del self.held[key]
            if key in self.nodes:
                self._loose_nodes.add(key)
            else:
                self._unfile(key)
        self._held_ids[id(ids)] -= 1
        if not self._held_ids[id(ids)]:
            del self._held_ids[id(ids)]
            self._loose.add(id(ids))

    def held_along(self, prompt) -> list:
        """The (ids, payload) of every held point ``prompt`` may extend, in the order they were taken."""
        found = [item for key in self._along(self._prompt(prompt)) for item in self.held.get(key, {}).items()]
        return [point for _number, point in sorted(found, key=lambda item: item[0])]

    def prune(self, live) -> None:
        """``PrefixIndex.prune``; ``live``: every live sequence but the tier's."""
        live = list(live)
        keys = {self.key(seq) for seq in live}
        ids = {id(seq) for seq in live}
        for i in self._loose - ids:
            del self._keys[i]
        self._loose &= ids
        for key in sorted((k for k in self._loose_nodes if k not in keys), key=self._made.__getitem__):
            node = self.nodes.pop(key)
            del self._made[key]
            self._loose_nodes.discard(key)
            self._unfile(key)
            if node.hits:
                self._history.pop(key, None)
                self._history[key] = (node.hits, node.last)
        while len(self._history) > HISTORY_CAP:
            self._history.popitem(last=False)

    # ------------------------------------------------------------------------------------------ values
    def node(self, ids) -> Node:
        key = self.key(ids)
        node = self.nodes.get(key)
        if node is None:
            node = super().node(ids)
            self._made[key], self._made_so_far = self._made_so_far, self._made_so_far + 1
            if key not in self.held:
                self._loose_nodes.add(key)
            self._file(key)
        return node

    def hit(self, ids, *, fork: bool = False, prompt=None) -> None:
        start = time.perf_counter()
        node, now = self.node(ids), self.clock()
        if fork:
            node.refs += 1
        path = None if prompt is None else self._prompts.get(id(prompt))   # ``ids`` is a prefix of the prompt
        if path is None or path.tokens is not prompt or path.length != len(prompt):
            path = self._covering(ids) or self._prompt(ids)
        shorter = (self.nodes.get(key) for key in self._along(path) if key[0] < len(ids))
        for other in (node, *(n for n in shorter if n is not None)):
            other.hits = other.hits * self._decay(now - other.last) + 1.0
            other.last = now
        self._pending += time.perf_counter() - start
