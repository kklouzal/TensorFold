# Kept-point prefix cache

When a prompt starts like an earlier one, the server continues from a saved state (a *point*) instead of computing the start again.
This page describes how it finds the point, which points it throws away first, and what holds a conversation longer. It is for people
who change this code; the flags with their defaults are in the [command reference](../fork-reference.md).

It applies to the caches built on `families/qwen4_exp/cuda/prefixes.py`: DeepSeek-V4.1 `--tp 8`
(`families/deepseek_v4/cuda/prefix.py`), Gemma 4 `--tp 8` (`families/gemma4/sm70/prefix.py`) and Flash Next's concurrent decoder
(`families/qwen4_exp/cuda/multi.py`). Gemma's serial byte-budget archive is a separate store
([gemma-shared-prefix-cache.md](gemma-shared-prefix-cache.md)).

**On this page:** [lookup](#lookup-index-prefix_indexprefixindex), [values and eviction](#value-scoring), [tried](#tried),
[session pins](#session-pins-prefix_pinspins), [idle retention](#idle-retention-of-host-tier-conversations---prefix-host-retain),
[one copy in host memory](#one-copy-host-tier---prefix-host-shared), [statistics](#instrumentation-stats-prefix_cache),
[invariants](#exactness-invariants), [expert rebalances](#expert-rebalances)

Status: in daily use with DeepSeek-V4.1. Unit and differential tests on the CPU cover the rules. There is no controlled GPU measurement
of the lookup time on 650K-token prompts or of the hit rate; [`/stats`](#instrumentation-stats-prefix_cache) shows the lookup times and
what was evicted too early on a running server.

Words: a *slot* holds one conversation's KV on the GPU; the points of one slot are its *chain*; the *host tier* is the copy in host
memory.

## Lookup index (`prefix_index.PrefixIndex`)

The index avoids comparing every point with every prompt, token by token, on the scheduler thread. A token sequence is keyed by chained
64-token block hashes, h_i = sum over j <= i of b_j * M^(i-j) mod 2^64 (b_j a mixed polynomial hash of block j, M odd), computed
vectorized with numpy. A point of n tokens is keyed (n, h at block n // 64, the tail tokens past its last whole block). A prompt is
hashed once and cached by identity (a held request retries with the same list), so a lookup costs one integer comparison and at most 63
tail token comparisons per point. Candidates are ordered longest first, ties in the caller's existing order (`kept` order; host entries
then points), and only the point a selection rule chooses is compared token by token: a hash collision is skipped and counted
(`index_collisions`), never served.

The index is derived from the owner's `kept` list and its host tier's entries at each lookup (identity-keyed caches;
no token work for points already seen). Every path that drops or rewrites points (eviction, resume in place,
`_resume_at` truncation, failed-slot quarantine, host restore/drop/load) is therefore reflected without
invalidation hooks. There is no radix tree: with at most a few hundred points, one integer test for each is enough.

DeepSeek-V4.1's host tier can hold thousands of entries (about 3,000 in 48 GiB), and reading them all took several
milliseconds of each turn on the scheduler thread. Its index (`tier_index.TierIndex`) is told when the tier takes or drops a
point and finds the tier's points and all nodes by block hash: one probe per block hash it holds or per 64 prompt tokens, whichever are
fewer. The submitting thread prepares the prompt's side. The decisions are the same: `tests/test_ds41_tier_index.py` runs random conversations against the walks it replaced.

The selection rules are those of the plain scans, which `tests/test_prefix_index.py` keeps as its oracle: `_best` (busy, principal,
resident-window filters), DeepSeek `prefix_reach` and `_resume_at` landing (state at length, exact and demoted ends, `next` extension),
Gemma's aligned boundary, and the three host tiers' `best` (exact ends for exact repeats on Gemma; for continuations on DeepSeek;
`MIN_GAIN` against the VRAM reach).

### Compact token ids and garbage-collection pauses

DeepSeek-V4.1 holds every retained token sequence compact: kept points, host-tier points and host row extents are `array('i')`
(`prefix_index.compact`), cut from the request's compact prompt (`PromptHash.ids`, built from the engine's validation copy on the
submitting thread; an image prompt is converted at admission, after its re-keying). An extent shares its longest point's array instead
of copying it, and the KV image's `ids.bin` is read back into arrays. The index compares compact points with list prompts by value
through their int32 views. As Python lists they made CPython's garbage collector walk about 200M pointers: collections of up to 2.2 s
stalled every stream. Every serving rank also collects once and freezes its startup heap (`gc.freeze`) before serving.
[Measurements](../records/deepseek-v41-v100-diary.md#compact-token-ids-and-garbage-collection-pauses-2026-12-07)
(`tools/bench_prefix_gc.py`).

## Value scoring

Each distinct point key is a node with a reuse count, last use and `refs` (forks copied from it). A kept point's
value is

```text
value = saved_tokens x (0.5 if hits == 0 else 1 + hits) x 0.5^((now - last_use) / halflife)
```

- `saved_tokens`: the tokens past the next shorter point of its chain; all of its tokens for a chain's end, a lone
  point or a canonical home.
- `hits`: decays with the same half-life; +1 per resume, fork or host restore of the node or of a point extending
  it (the reuse went through it, so a conversation's system block gains with each turn). A newly kept point starts
  with its chain's previous point's decayed count (a continuation of a reused conversation is as likely reused).
- Value prior: a point never reused (`hits == 0`) counts its tokens at half weight, so one-shot checkpoints (a point
  inside a long message, a lone prompt's end) rank below proven shared prefixes such as a sub-agent preamble.
- Evicted-key history: when no kept point or host entry holds a reused node's key any more (an eviction or host
  drop), its `(hits, last_use)` goes to a bounded LRU of 4,096 keys. A later node for the same key (the point kept
  again, or re-keyed by a host restore) starts from that history, decayed by its age, rather than fresh, so a shared
  preamble evicted by churn regains its rank on its next keep.
- `halflife`: `--prefix-value-halflife` seconds (Gemma 4 and DeepSeek-V4.1 `--tp 8`; default 120; positive and
  finite; Flash Next uses the default).
- Canonical home: a point with `refs >= 2`. It is never a ladder's spare point, worth all its tokens, forks of it
  copy from an idle home when one holds it, and a prompt that would resume it in place forks it into a free slot
  instead when one can hold the copy.
- Fork into the cold victim: a prompt whose point must be copied (its slot busy, its chain longer, a
  canonical home) finds no free slot, cannot resume in place, and would go cold: the cold path's victim (the idle
  chain that costs least, `evict`'s order: pins last, busy and the source excluded) is evicted as before and the
  point is forked into its slot instead of a cold prefill (`prefixes._fork_into_victim`; counted as a fork). The
  fork's source is never the victim; when the source's chain is itself the cheapest, the prompt resumes it in place
  or goes cold as before. Without room for the copy the evicted slot serves the cold placement.

Eviction:

- Past `keep` points: the chain ladder stays (one point a doubling of distance from each chain's end, from 4,096
  tokens); within a band the point with the highest node weight survives (ties: the farthest), so a conversation's
  newest message start outlives its older turns' points. A hit also counts on every point the reused one extends,
  so an ancestor weighs at least as much as deeper points reused through it and ties keep the shallower one; the
  value prior and evicted-key history are enough for shared preambles to survive one-shot churn
  (`test_a_shared_sub_agent_preamble_survives_one_shot_churn`). Spare ladder points go first, least valuable first; then
  the least valuable point.
- An idle slot chain (`evict`, `_idle`, Gemma/DeepSeek `_room`): the chain that costs least, the sum over its points
  no other slot holds of the tokens each saves past the chain's previous point x its node weight, halved where the
  host tier also holds that point.
- Host tier (Gemma 4 and DeepSeek-V4.1): the entry whose longest point's tokens x host weight is lowest; an entry a
  restore left holding only older exact ends is stale and goes first. The host weight is the node weight with its
  recency factor at a fixed 1,800 s half-life (`prefix_index.HOST_HALFLIFE`, `PrefixIndex.weight(ids, host=True)`;
  the reuse count still decays with `halflife`): a host entry costs host RAM, not a VRAM slot, so an idle
  conversation's spilled chain outlasts a burst of agent churn. A spill's own value (DeepSeek's partial-spill rule)
  uses the same weight. DeepSeek keeps its whole/partial classes
  (a partial spill evicts only partial entries; a whole spill evicts partial entries first). Flash Next's host tier
  keeps its own GreedyDual-Size-Frequency values.

The clock is injectable (`PrefixIndex(clock=...)`) for tests.

### Tried

Simulated with `tools/prefix_retention_sim.py`: made-up traces (agent loops, long idle conversations) through the real cache code,
without a GPU. Tables and limits: [diary](../records/deepseek-v41-v100-diary.md#prefix-cache-simulations-2026-12-03).

| Idea | Result | Used |
| --- | --- | --- |
| Value falls hyperbolically with age instead of by half-lives | keeps a long idle chat longer, but agent loops compute many more tokens again | no |
| Fork into the cold victim (above) | within the noise of the simulation; only replaces cold starts | yes |
| Host copies age with 1,800 s instead of 120 s | a 644K-token chat stays 1,875-2,395 s instead of 895-1,045 s; agent loops compute about 35K more tokens per hour | yes |
| Values do not age while the server is idle | no gain, and more cold starts for agents in some runs | no |

## Session pins (`prefix_pins.Pins`)

Gemma 4 and DeepSeek-V4.1 `--tp 8` (Flash Next creates no pins; its `/stats` reports zeros). When a request
finishes (after DeepSeek's `keep_reply`, in `retire_slot`) and its slot still keeps points, that slot chain is pinned
for `--prefix-pin-ttl` seconds (default 300, Gemma 4 30; 0 disables). The pin is keyed by the request's session: the OpenAI `user`
field or the `X-Session-Id` header (which wins), carried on the stream (`Stream.session`); without one, by the slot
chain itself. Only chat and text completions carry a session id; Responses and Anthropic Messages requests get
the implicit chain pin. A later finish of the same session (or, implicitly, on the same chain) refreshes it; a session that
finishes on another chain moves its pin there. A failed request pins nothing.

A pin records its chain's points at pin time (their token lists by identity and their index keys). A slot is pinned
while a live pin names it and it still keeps one of those points; a host-tier entry is pinned while it holds one of
the pinned keys (the chain was spilled).

Pins only reorder the single eviction order, value within each group:

- Idle slot chains (`_idle`, so `evict`, `_room`, `_restore_host`'s room and the cold-cost estimate): unpinned chains
  by cost first, then pinned chains by cost.
- Points past `keep` (`remember`): unpinned spare ladder points, then unpinned points, then pinned spares, then any
  (a pinned point is a pinned slot's own point, by identity: an equal point in another slot is not pinned).
- Host entries (`HostTier._victim`, Gemma and DeepSeek; DeepSeek within its whole/partial classes): entries without a
  pinned point first; a stale entry is never pinned.

An eviction that must take a pinned victim does so and counts `pin_overrides`: pins never cause `NoRoom`, never hold a request and
never change which point a prompt resumes (lookup does not read pins). Bounds: at most `--prefix-pin-slots` pins (default
16, Gemma 4 keep_slots // 2); the VRAM chains of pins whose slot still keeps them (ledger bytes: slot pages plus snapshots) at most `--prefix-pin-fraction`
(default 0.25) of the KV budget; and the host-tier entries of host-only pins (the chain left VRAM, its spilled copy remains: snapshot
blocks plus referenced row extents, each shared extent once) at most the same fraction of the host tier's capacity per rank
(`--prefix-host-bytes` 137438953472 on eight ranks: 4 GiB of each rank's 16 GiB at the default fraction). Past a cap the least valuable
pin that counts toward it is dropped, by the prefix tier's value: its chain's longest point's tokens x that point's node weight (reuse
count and recency, `PrefixIndex.key_weight`), the oldest first among equal values, so a large live session is not unpinned to keep a
small idle one. The count and VRAM caps apply when a pin is made; the host cap also each time the host tier chooses a victim (a pin
becomes host-only after it was made). Expired pins drop lazily at the next pin, eviction or lookup of the pin set. Rank 0 decides; pins
are never announced or persisted. The clock is injectable (`Pins.clock`). CPU tests: `tests/test_prefix_pins.py`. The effect on a
running server is not measured.

## Idle retention of host-tier conversations (`--prefix-host-retain`)

DeepSeek-V4.1 `--tp 8` with the host tier only; off by default (`--prefix-host-retain 0`), and off it changes no decision, order or
`/stats` key. The reason (a production server with several agent sessions of 100K-1M tokens, 2026-12-02/03, PR #86): an idle 540K-token
conversation lost its only host copy after 12-15 idle minutes, twice (`prompt=539678 cached=0`, `prompt=548744 cached=0`), because a
host entry's value (tokens x decayed recency) is outbid by busier chains' spills. That server runs with retention. Its effect is not
measured, there or here: CPU-tested only.

An entry is retained (`HostTier._retained`) while all of these hold:

- it is whole (its chain end is not still in VRAM) and not stale;
- it is not superseded: no other entry of the same principal holds its longest point as a prefix of a longer point,
  or of an equal one spilled later (a higher entry id; ids are allocated in spill order and the image keeps them), so
  of a conversation's copies exactly the newest whole one is retained, also after a restart (the restored table's
  copies are compared anew; no load order decides); when the copy that superseded an entry is evicted, the entry is
  compared again;
- its longest point has at least `--prefix-host-retain-tokens` tokens (default 25000: shorter conversations
  re-prefill in seconds);
- its conversation was used within the last `--prefix-host-retain` seconds: the prefix index's last use of the
  entry's longest point, the same recency the host values and the bounded image's order read. A conversation that
  keeps resuming from VRAM through the point refreshes it (`PrefixIndex.hit`); a copy spilled long after its last use
  is idle from that use, not from the spill. The image records it (`last_use_ms`), so a restart keeps each
  conversation's idle time; images without it count as used at the restore.

A spill's victims are, in order: partial entries; unretained unpinned entries by value; retained entries, least
recently used first (`retain_evictions`); pinned entries. Only a spill that would itself be retained (whole, long
enough, recently used, held by no other entry) reaches past the unretained entries; any other spill stops before the
retained ones (and so before the pinned ones after them) and is skipped when that leaves no room (`retain_skipped`).
Rank 0 decides with its index clock; nothing is announced, and nothing new is persisted. The bounded image's order
(`--kv-persist-max-bytes`) is unchanged: retained conversations are used within the window, so they already rank
among the most recently used; only shorter recent conversations and superseded copies (whose rows the newest copy
mostly shares) can rank with them. CPU tests: `tests/test_ds41_host_retain.py`.

## One-copy host tier (`--prefix-host-shared`)

DeepSeek-V4.1 `--tp 8` serving with the host tier only; off by default, and off it changes no decision, collective, image or `/stats`
key. The server of PR #86 runs it with a 48 GiB tier. It gave right answers under
pressure on eight V100s (2026-12-26). **Its speed is not measured.**

What changes:

- **Memory.** The per-rank tier keeps eight identical copies (every rank pins its own arena; a spill's rows and
  snapshots are the same bytes on every rank). With the flag the arena is ONE copy every rank maps
  (`cuda.host_arena.HostArena(shared=...)`): rank 0 creates each startup chunk as an anonymous shared memory object
  (memfd, its pages allocated at once), every rank maps it (the others through rank 0's `/proc/<pid>/fd` entry: one
  process tree, one user) and page-locks its mapping (`cudaHostRegister`). Each chunk is two collectives (rank 0's
  descriptor, then every rank's outcome); a failure on any rank releases the chunk on every rank, and no descriptor
  outlives the step (the mappings keep the pages). `--prefix-host-bytes` is then that one copy's size (the default is
  the same total: 128 GiB, at most three fifths of what the Engram table leaves), so the same host RAM holds eight times the rows.
- **Spill and restore.** Rank 0 alone copies a spill into the shared pages; every rank restores from them
  (`SlotState._writes`). An extra collective (`SlotState._settle`) runs before a restore that follows a spill, and after
  each restore: rank 0's device-to-host copies are in host memory before any rank reads them, and every rank's
  host-to-device reads finish before a later spill can reuse their blocks. A spill itself waits for nothing. The cost of
  a settle (one small all-gather and a host wait on each rank) is unmeasured. NUMA: the one copy is placed by rank 0's memory policy (one node), so the other
  ranks' reads cross the interconnect where the per-rank tier read node-local copies.
- **Persistence (`--kv-persist-dir`).** Rank 0 writes one payload (`rank-0.bin`), every rank its tables;
  `--kv-persist-max-bytes` bounds that one payload. The image identity carries `host_shared`, so a one-copy image is
  never read as a per-rank one nor the reverse: a startup in the other mode discards it (logged with the reason, and
  deleted as any image that does not match). Convert a per-rank image before the first startup with the flag:

  ```bash
  python tools/ds41_kv_image_to_shared.py DIR
  ```

  The converter takes `DIR/.lock` as a server does (it refuses while a server holds it), checks the newest image
  (manifest, every rank table's checksum, identity, the same chunks/runs/regions on every rank) and compares every
  rank's payload with rank 0's over the bytes every rank reads (snapshot regions and extent row segments; rank 0's
  exact-end logits are its own), refusing on any difference; rank 0's pieces are checksum-verified on the way. It
  publishes the result as the next generation the way a shutdown does (hard-linked payload, new tables, `MANIFEST`,
  fsync, rename, then the per-rank generation is removed), so an interruption leaves the old image or the new one.
  There is no reverse converter.
- **Releases.** A chunk the startup pin vote refuses (`drop_last`) and every chunk of a discarded persisted image
  (`clear`) are unlocked and unmapped on every rank; a refused unregistration is reported, never ignored.

`/stats` `prefix_cache.host` then reports `shared: true` and its bytes without `_per_rank` (`capacity_bytes`,
`used_bytes`, `pinned_bytes`, `retained_bytes`: one copy, held once on the host); Prometheus keeps the series names,
says "(one copy every rank maps)" in their help and adds `prefix_host_shared 1`. Idle retention
(`--prefix-host-retain`) and session pins work unchanged (their bytes are of the one copy). The launcher
(`tools/launch_cuda_tp.py`) allows the shutdown write of the whole bound on rank 0 at the measured per-rank rate (a
lone writer's rate is unmeasured). CPU tests: `tests/test_ds41_host_shared.py`.

## Instrumentation (`/stats` `prefix_cache`)

| Field | Meaning |
|---|---|
| `lookup_us_p50`, `lookup_us_p99` | Index time of one admission lookup (hashing, candidate matching, verification, value bookkeeping), over the last 1,024 admissions; a held retry is an admission |
| `lookup_samples` | Admissions looked up so far |
| `evicted_reused` | Points the GPU cache evicted by value that a later prompt extended within 60 s (64-token block granularity; each eviction counts once, at the admission whose placement succeeds: a held request's retry counts it; the 4,096 most recent evictions remembered) |
| `evicted_extended` | The same, at any age (while the eviction is among the 4,096 most recent) |
| `evicted_extended_tokens` | Tokens those extensions lost: per admission, the longest extended evicted point's length less the tokens its placement resumed (a host restore or a shorter point may resume part of it; counted before DeepSeek's `_resume_at` alignment, which lowers a resume by at most the distance to the point below) |
| `evicted_extended_by_age`, `evicted_extended_max_age_s` | Those extensions by the eviction's age at the admission: `le_1m`, `le_10m`, `le_1h`, `gt_1h` (counts), and the largest age in seconds |
| `index_collisions` | Hash-matched candidates whose tokens differed (skipped) |
| `session_pins`, `pin_expired`, `pin_overrides`, `pinned_slots`, `pinned_bytes` | Session pins made or refreshed, expired, evictions forced onto a pinned victim, slots pinned now and their chains' ledger bytes |
| `host.retain_seconds`, `host.retain_tokens` | With `--prefix-host-retain` above 0 only: the window and the shortest retained conversation |
| `host.retained`, `host.retained_tokens`, `host.retained_bytes_per_rank` | Entries retained now, their longest points' tokens and their bytes per rank (snapshot blocks plus referenced row extents, each shared extent once; every rank holds the same) |
| `host.retained_oldest_idle_s` | Seconds since the least recently used retained conversation was used |
| `host.retain_evictions`, `host.retain_skipped` | Retained entries evicted by a spill that would itself be retained; spills skipped because retained entries were spared |
| `host.shared` | With `--prefix-host-shared` only: `true`; the host byte keys then drop `_per_rank` (`capacity_bytes`, `used_bytes`, `pinned_bytes`, `retained_bytes`: the one copy every rank maps) |

## Exactness invariants

- The index stores only existing snapshot points: no new point kinds, snapshot formats or resume positions. A point
  served after the index is the point the token comparison it replaced would have served.
- DSpark ring reset, chunk splits and persistence identity are unchanged. The persisted entry adds one optional field, `last_use_ms`
  (its longest point's last use, wall-clock milliseconds; images without it still restore, and earlier builds ignore it). The index is
  never persisted; a restored host entry's longest point starts with a fresh node, and until it is used again `export` reads the
  recorded last use instead (clamped to the restore time; entries of images without the field tie at the restore and order by value).
  The restore keys every restored point at startup (`PrefixIndex.prime`: each entry's longest point hashed once, its shorter points
  keyed from that chain after a token comparison), so the first admission's lookup hashes only its own prompt (production had measured
  ~1 s of lookup and a 2.7 s TTFT for a 37-token prompt after restoring 59 points of up to ~700K tokens). The persisted `value` field
  records the entry's node value at export (0 marks a stale entry), read back only as that stale mark.
- Rank 0 decides; values use its monotonic clock and are never announced, so ranks stay replicated. The shutdown
  image's selection is rank 0's too (`HostTier.export`; `OP_HPERSIST` carries the kept ids to every rank). When
  `--kv-persist-max-bytes` is below the tier, DeepSeek-V4.1 keeps whole chains first, then live before stale, each most
  recently used first (ties by value; from PR #86); Gemma 4 keeps whole chains by value.

## Expert rebalances

Retained prefixes (VRAM kept points and snapshots, host-tier entries, `--kv-persist-dir` images) survive a live expert
rebalance and a restart on a different placement. The KV, C2, Engram and DSpark ring rows do not depend on the expert
layout; the new placement computes the same experts with a different reduction order, so KV computed under the old
placement is numerically equivalent (equally accurate, not bit-identical) to a fresh prefill under the new one. For
the same reason the running requests survive it: the rebalance fences them at a round boundary, moves expert banks,
rewrites the route maps the captured graphs read, and resumes them. The persisted image identity
carries no placement (older images that still name one restore, the field is ignored).
