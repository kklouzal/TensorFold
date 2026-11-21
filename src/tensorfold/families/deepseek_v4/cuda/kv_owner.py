"""Owner-sharded DeepSeek-V4.1 history KV (ledger D8): page placement, per-rank page bookkeeping, compact owner tables.

The replicated M1 pool (``target.Pool``, patch 87's ``PackedLayout``) keeps every slot's packed latent and index rows
on all 8 ranks (890 B per token per rank). Here each 64-token page (all four KV sources: 2, 8, 14 at ratio 2 and 20
at ratio 1, the unchanged ``PackedLayout`` page) lives on exactly one rank:

    owner(logical page j) = j % world                        (slot-independent)

Slot independence is deliberate: a prefix fork (copy rows [0, n) of slot a into slot b), a resume in place and the
host-RAM prefix tier then move only pages a rank already owns (no cross-rank page traffic), and rank 0 owns the
most pages of every slot (ceil(P / world)), so rank 0's own free-page count decides admission for every rank (with
equal per-rank capacities no other rank can run out first: ``Ledger``). The cost is that requests shorter than
world x 64 tokens load rank 0 more; at 4K a slot already spans 64 pages (8 per rank).

Only the owner allocates a physical page and inserts into it; every other rank's block-table entry is -1, which
patch 87's ``_pk_insert`` already skips (``page >= 0``). Window rings, C2 partials and the Engram history stay
replicated (every rank attends every window key: one KV head).

Owner scoring reads only owned rows through the **compact owner table**: the slot's owned physical pages in
ascending logical order (logical pages r, r + world, r + 2 world, ...). Compact column c of a source with R = 64 /
ratio rows per page is global row ``(r + (c // R) * world) * R + c % R``; columns ascend with global rows, which the
exact top-k merge needs (``indexer_dist``). Patch 87's ``_pk_index_scores`` scores compact columns unchanged when
given the compact table and positions ``local_rows * ratio - 1`` (its row count is ``(position + 1) // ratio``).

Every rank runs the same bookkeeping in the same order (rank 0 announces attach/detach), so the logical page
lists agree; physical page ids are rank-local.
"""

from __future__ import annotations

import torch

WORLD = 8
BLOCK = 64                     # tokens per page (target.BLOCK, the friend's --block-size 64)


def _int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, not {value!r}")
    return value


def owner(page: int, world: int = WORLD) -> int:
    """The rank holding logical page ``page`` of any slot."""
    return _int(page, "logical page") % world


def pages_for(tokens: int) -> int:
    return -(-_int(tokens, "tokens") // BLOCK)


def owned_pages(pages: int, rank: int, world: int = WORLD) -> int:
    """Logical pages [0, pages) that ``rank`` owns: ceil((pages - rank) / world)."""
    _int(pages, "pages")
    if not 0 <= rank < world:
        raise ValueError(f"rank {rank} outside the {world}-rank world")
    return max(0, -(-(pages - rank) // world))


def local_rows(rows: torch.Tensor, rank: int, rows_per_page: int, world: int = WORLD) -> torch.Tensor:
    """Visible compressed rows [0, rows) per token that ``rank`` owns (device tensor arithmetic, graph-safe).

    rows: int64 [T] visible rows ((position + 1) // ratio, 0 for padding); rows_per_page = 64 // ratio."""
    rows = rows.to(torch.int64)
    full = torch.div(rows, rows_per_page, rounding_mode="floor")        # complete pages
    tail = rows - full * rows_per_page                                  # rows of page `full` (partial)
    first = rank                                                        # first owned logical page
    count = torch.where(full > first, torch.div(full - 1 - first, world, rounding_mode="floor") + 1,
                        torch.zeros_like(full))
    mine = (full % world) == rank
    return count * rows_per_page + torch.where(mine, tail, torch.zeros_like(tail))


def compact_to_global(columns: torch.Tensor, rank: int, rows_per_page: int, world: int = WORLD) -> torch.Tensor:
    """Compact owner columns -> global rows (negative columns stay -1). Monotone increasing in the column."""
    c = columns.to(torch.int64)
    safe = c.clamp_min(0)
    page = rank + torch.div(safe, rows_per_page, rounding_mode="floor") * world
    row = page * rows_per_page + safe % rows_per_page
    return torch.where(c >= 0, row, torch.full_like(row, -1))


def row_owner(rows: torch.Tensor, rows_per_page: int, world: int = WORLD) -> torch.Tensor:
    """Owner rank of each global compressed row (-1 for negative rows)."""
    r = rows.to(torch.int64)
    rank = torch.div(r.clamp_min(0), rows_per_page, rounding_mode="floor") % world
    return torch.where(r >= 0, rank, torch.full_like(rank, -1))


class Ledger:
    """Rank 0's admission view: page counts of every slot on rank 0, which owns the most pages of every slot (see
    the module docstring), so ``fits`` on rank 0 implies room on every rank of equal capacity."""

    def __init__(self, pages_per_rank: int, world: int = WORLD):
        self.capacity = _int(pages_per_rank, "pages per rank", 1)
        self.world = world
        self.pages: dict[int, int] = {}          # slot -> logical pages attached
        self.used = 0                            # rank 0's physical pages

    def need(self, slot: int, tokens: int) -> int:
        """More rank-0 pages ``slot`` needs to hold ``tokens`` positions (0 when it already does)."""
        have = self.pages.get(slot, 0)
        want = max(have, pages_for(tokens))
        return owned_pages(want, 0, self.world) - owned_pages(have, 0, self.world)

    def fits(self, slot: int, tokens: int) -> bool:
        return self.used + self.need(slot, tokens) <= self.capacity

    def attach(self, slot: int, tokens: int) -> None:
        need = self.need(slot, tokens)
        if self.used + need > self.capacity:
            raise MemoryError(f"owner KV: slot {slot} needs {need} more pages per rank, "
                              f"{self.capacity - self.used} free")
        self.used += need
        self.pages[slot] = max(self.pages.get(slot, 0), pages_for(tokens))

    def detach(self, slot: int) -> None:
        self.used -= owned_pages(self.pages.pop(slot, 0), 0, self.world)

    def bytes_per_rank(self, page_bytes: int) -> int:
        return self.used * page_bytes


class OwnerPages:
    """One rank's physical pages and per-slot tables. ``attach``/``detach`` run on every rank in the same order.

    tables(): ``block`` [rows, max_pages] int32, logical page -> local physical page or -1 (the insert and the
    owner row gather address it like patch 87's block table); ``compact`` [rows, max_pages // world + 1] int32,
    the owned pages in ascending logical order, -1 padded (the owner scorer's table). Row = slot."""

    def __init__(self, rank: int, pages: int, slots: int, max_pages: int, device, world: int = WORLD):
        if not 0 <= rank < world:
            raise ValueError(f"rank {rank} outside the {world}-rank world")
        self.rank, self.world = rank, world
        self.pages = _int(pages, "physical pages", 1)
        self.max_pages = _int(max_pages, "pages per slot", 1)
        self.free = list(range(pages - 1, -1, -1))       # lowest page first (pop from the end)
        self.logical: dict[int, int] = {}                # slot -> logical pages attached
        self.physical: dict[int, list[int]] = {}         # slot -> owned physical pages, ascending logical order
        self.block = torch.full((slots, max_pages), -1, dtype=torch.int32, device=device)
        self.compact = torch.full((slots, max_pages // world + 1), -1, dtype=torch.int32, device=device)

    def attach(self, slot: int, tokens: int) -> list[int]:
        """Grow ``slot`` to hold ``tokens`` positions (rows already held are kept). All-or-nothing: raises
        MemoryError with nothing allocated when this rank lacks the pages (rank 0's ``Ledger`` prevents it)."""
        have = self.logical.get(slot, 0)
        want = max(have, pages_for(tokens))
        if want > self.max_pages:
            raise ValueError(f"owner KV: {tokens} tokens exceed the slot's {self.max_pages} pages")
        owned = self.physical.setdefault(slot, [])
        new = [j for j in range(have, want) if j % self.world == self.rank]
        if len(new) > len(self.free):
            raise MemoryError(f"owner KV rank {self.rank}: {len(new)} pages needed, {len(self.free)} free")
        for j in new:
            page = self.free.pop()
            self.block[slot, j] = page
            self.compact[slot, len(owned)] = page
            owned.append(page)
        self.logical[slot] = want
        return owned

    def detach(self, slot: int) -> None:
        for page in reversed(self.physical.pop(slot, [])):
            self.free.append(page)
        self.free.sort(reverse=True)
        self.logical.pop(slot, None)
        self.block[slot].fill_(-1)
        self.compact[slot].fill_(-1)

    def copy_plan(self, src: int, dst: int, tokens: int) -> list[tuple[int, int]]:
        """(src page, dst page) pairs this rank copies for a prefix fork of positions [0, tokens): only its own
        pages (the owner rule is slot-independent). The caller attaches ``dst`` first; the last page may be partial
        (rows past ``tokens`` are rewritten before any read, as in the replicated pool)."""
        pages = pages_for(tokens)
        if pages > min(self.logical.get(src, 0), self.logical.get(dst, 0)):
            raise ValueError("owner KV: a prefix copy exceeds a slot's pages")
        count = owned_pages(pages, self.rank, self.world)
        return list(zip(self.physical[src][:count], self.physical[dst][:count]))


def gather_owned_rows(out: torch.Tensor, cache: torch.Tensor, topk: torch.Tensor, token_slot: torch.Tensor,
                      block: torch.Tensor, *, rank: int, rows_per_page: int, offset: int, row_bytes: int,
                      world: int = WORLD) -> torch.Tensor:
    """Write the selected packed rows this rank owns into ``out`` [T, K, row_bytes] uint8 (other entries zero).

    After a uint8 SUM all-reduce of ``out`` over the ranks every entry holds its owner's bytes exactly (one
    contributor per entry; the rest add zeros). topk [T, K] int32 global compressed rows (-1 padded, identical on
    every rank after the merge); token_slot [T] the slot (block-table row) of each token, -1 for padding; offset /
    row_bytes: the source's region in the page (``PackedLayout.regions[source]``: c_offset with 288 B rows for
    attention keys). Torch reference of the GPU gather (graph-safe: fixed shapes, no host reads)."""
    tokens, k = topk.shape
    rows = topk.to(torch.int64)
    slot = token_slot.to(torch.int64)[:, None].expand(tokens, k)
    mine = (rows >= 0) & (slot >= 0) & (row_owner(rows, rows_per_page, world) == rank)
    logical = torch.div(rows.clamp_min(0), rows_per_page, rounding_mode="floor")
    page = block[slot.clamp_min(0), logical.clamp(max=block.shape[1] - 1)].to(torch.int64)
    mine &= page >= 0
    start = page.clamp_min(0) * cache.shape[1] + offset + (rows.clamp_min(0) % rows_per_page) * row_bytes
    byte = start[..., None] + torch.arange(row_bytes, device=cache.device)
    flat = cache.reshape(-1)
    data = flat[byte.where(mine[..., None], torch.zeros_like(byte))]
    out.copy_(torch.where(mine[..., None], data, torch.zeros_like(data)))
    return out
