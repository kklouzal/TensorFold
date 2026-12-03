# Kept-point prefix cache: lookup index and value scoring

Applies to the kept-point prefix caches built on `families/qwen4_exp/cuda/prefixes.py`: DeepSeek-V4.1 `--tp 8`
(`families/deepseek_v4/cuda/prefix.py`), Gemma 4 `--tp 8` (`families/gemma4/sm70/prefix.py`) and Flash Next's
concurrent decoder (`families/qwen4_exp/cuda/multi.py`). The Gemma serial byte-budget archive is a separate store
([gemma-shared-prefix-cache.md](gemma-shared-prefix-cache.md)).

Status: implemented (merged into `python-0.6` through PR #18) with CPU unit and differential tests. Not yet measured on GPU:
admission lookup times on 650K-token prompts, hit rates and throughput under the production objective matrix are
pending.

## Lookup index (`prefix_index.PrefixIndex`)

Before this change every admission (and every retry of a held admission) compared each kept point, each host-tier
point and, on DeepSeek-V4.1, each point again for `prefix_reach`, against the prompt with a slice comparison:
O(points x prompt length) CPU on the scheduler thread, with prompts up to 650K tokens.

Now a token sequence is keyed by chained 64-token block hashes, h_i = sum over j <= i of b_j * M^(i-j) mod 2^64
(b_j a mixed polynomial hash of block j, M odd), computed vectorized with numpy. A point of n tokens is keyed
(n, h at block n // 64, the tail tokens past its last whole block). A prompt is hashed once and cached by identity
(a held request retries with the same list), so a lookup costs one integer comparison and at most 63 tail token
comparisons per point. Candidates are ordered longest first, ties in the caller's existing order (`kept` order;
host entries then points), and only the point a selection rule chooses is compared token by token: a hash collision
is skipped and counted (`index_collisions`), never served.

The index is derived from the owner's `kept` list and its host tier's entries at each lookup (identity-keyed caches;
no token work for points already seen). Every path that drops or rewrites points (eviction, resume in place,
`_resume_at` truncation, failed-slot quarantine, host restore/drop/load) is therefore reflected without
invalidation hooks. A flat key match
replaces the planned radix tree: with at most a few hundred points the per-point integer test is the walk, and there
is no tree to keep consistent.

Selection rules are unchanged (a randomized differential test, `tests/test_prefix_index.py`, keeps the replaced scans
as its oracle): `_best` (busy, principal, resident-window filters), DeepSeek `prefix_reach` and `_resume_at` landing
(state at length, exact and demoted ends, `next` extension), Gemma's aligned boundary, and the three host tiers'
`best` (exact ends for exact repeats on Gemma; for continuations on DeepSeek; `MIN_GAIN` against the VRAM reach).

## Value scoring

Each distinct point key is a node with a reuse count, last use and `refs` (forks copied from it). A kept point's
value is

    value = saved_tokens x (0.5 if hits == 0 else 1 + hits) x 0.5^((now - last_use) / halflife)

- `saved_tokens`: the tokens past the next shorter point of its chain; all of its tokens for a chain's end, a lone
  point or a canonical home.
- `hits`: decays with the same half-life; +1 per resume, fork or host restore of the node or of a point extending
  it (the reuse went through it, so a conversation's system block gains with each turn). A newly kept point starts
  with its chain's previous point's decayed count (a continuation of a reused conversation is as likely reused).
- Value prior: a point never reused (`hits == 0`) counts its tokens at half weight, so one-shot checkpoints (8,192-row
  chunk-split points, a lone prompt's end) rank below proven shared prefixes such as a sub-agent preamble.
- Evicted-key history: when no kept point or host entry holds a reused node's key any more (an eviction or host
  drop), its `(hits, last_use)` goes to a bounded LRU of 4,096 keys. A later node for the same key (the point kept
  again, or re-keyed by a host restore) starts from that history, decayed by its age, rather than fresh, so a shared
  preamble evicted by churn regains its rank on its next keep.
- `halflife`: `--prefix-value-halflife` seconds (Gemma 4 and DeepSeek-V4.1 `--tp 8`; default 120; positive and
  finite; Flash Next uses the default).
- Canonical home: a point with `refs >= 2`. It is never a ladder's spare point, worth all its tokens, forks of it
  copy from an idle home when one holds it, and a prompt that would resume it in place forks it into a free slot
  instead when one can hold the copy.

Eviction:

- Past `keep` points: the chain ladder stays (one point a doubling of distance from each chain's end, from 4,096
  tokens); within a band the point with the highest node weight survives (ties: the farthest), so a conversation's
  newest message start outlives its older turns' points. A hit also counts on every point the reused one extends,
  so an ancestor weighs at least as much as deeper points reused through it and ties keep the shallower one; the
  value prior and evicted-key history are enough for shared preambles to survive one-shot churn
  (`test_a_shared_sub_agent_preamble_survives_one_shot_churn`), so the band rule is unchanged. Spare ladder points go first, least valuable first; then
  the least valuable point.
- An idle slot chain (`evict`, `_idle`, Gemma/DeepSeek `_room`): the chain that costs least, the sum over its points
  no other slot holds of the tokens each saves past the chain's previous point x its node weight, halved where the
  host tier also holds that point.
- Host tier (Gemma 4 and DeepSeek-V4.1): the entry whose longest point's tokens x node weight is lowest; an entry a
  restore left holding only older exact ends is stale and goes first. DeepSeek keeps its whole/partial classes
  (a partial spill evicts only partial entries; a whole spill evicts partial entries first). Flash Next's host tier
  keeps its own GreedyDual-Size-Frequency values.

The values replace GreedyDual-Size clock values (`used`, `clock`, `_worth`), DeepSeek's `prefix_protected` (forked
snapshot ids and each chain's latest turn) and `shared`. The clock is injectable (`PrefixIndex(clock=...)`) for tests.

## Session pins (`prefix_pins.Pins`)

Gemma 4 and DeepSeek-V4.1 `--tp 8` (Flash Next creates no pins; its `/stats` reports zeros). When a request
finishes (after DeepSeek's `keep_reply`, in `retire_slot`) and its slot still keeps points, that slot chain is pinned
for `--prefix-pin-ttl` seconds (default 30; 0 disables). The pin is keyed by the request's session: the OpenAI `user`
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

An eviction that must take a pinned victim does so and counts `pin_overrides`: pins never cause `NoRoom`, never hold
a request and never change which point a prompt resumes (lookup does not read pins). Bounds: at most
`--prefix-pin-slots` pins (default keep_slots // 2) and pinned chains' ledger bytes (slot pages plus snapshots) at
most `--prefix-pin-fraction` (default 0.25) of the KV budget; past either cap the oldest pin is dropped. Expired pins
drop lazily at the next pin, eviction or lookup of the pin set. Rank 0 decides; pins are never announced or persisted. The clock is injectable (`Pins.clock`). CPU tests:
`tests/test_prefix_pins.py`. GPU effect (hit rate of returning sessions under churn, override counts) is unmeasured.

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

## Exactness invariants

- The index stores only existing snapshot points: no new point kinds, snapshot formats or resume positions. A point
  served after the index is the point the token comparison it replaced would have served.
- DSpark ring reset, chunk splits, persistence identity and the persisted entry format are unchanged. The index is
  never persisted; a restored host entry's longest point starts with a fresh node. The restore keys every restored
  point at startup (`PrefixIndex.prime`: each entry's longest point hashed once, its shorter points keyed from that
  chain after a token comparison), so the first admission's lookup hashes only its own prompt (production had
  measured ~1 s of lookup and a 2.7 s TTFT for a 37-token prompt after restoring 59 points of up to ~700K tokens). The persisted `value` field now
  records the entry's node value at export (0 marks a stale entry), read back only as that stale mark.
- Rank 0 decides; values use its monotonic clock and are never announced, so ranks stay replicated.

## Not in scope

Prefetch (restoring host points ahead of admission) can attach to `PrefixIndex.hit` and the node table; it is not
implemented.

## Expert rebalances

Retained prefixes (VRAM kept points and snapshots, host-tier entries, `--kv-persist-dir` images) survive a live expert
rebalance and a restart on a different placement. The KV, C2, Engram and DSpark ring rows do not depend on the expert
layout; the new placement computes the same experts with a different reduction order, so KV computed under the old
placement is numerically equivalent (equally accurate, not bit-identical) to a fresh prefill under the new one. The
rebalance only moves expert banks and recaptures graphs; the persisted image identity carries no placement (older
images that still name one restore, the field is ignored).
