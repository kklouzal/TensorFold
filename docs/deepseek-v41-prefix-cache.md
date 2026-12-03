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

`now` and `last_use` are readings of the owner's value clock (`prefix_index.ActivityClock`): seconds while the engine
has work, not wall time (below).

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
- `halflife`: `--prefix-value-halflife` seconds of activity (Gemma 4 and DeepSeek-V4.1 `--tp 8`; default 120;
  positive and finite; Flash Next uses the default, on wall time).
- Value clock (2026-12-03): Gemma 4 SM70 and DeepSeek-V4.1 age values (recency and the reuse count's decay, VRAM
  points and host entries alike) by an activity clock: it runs from an admission (`place`) until a retirement
  (`retire_slot`) leaves no request admitted, prefilling or decoding, and is frozen otherwise. Under continuous load
  it is the wall clock. Rank 0's owner holds it (`prefix_activity`; explicit state, one tuple, monotonic, a wall
  read per transition or reading; never announced, so rank op order is unchanged). Values matter only when work
  must evict, so an idle period ages nothing: a conversation left overnight keeps its rank against the next morning's
  first burst. Exponential decay is memoryless, so freezing never reorders entries that already exist (all age by
  the same factor); it only removes the advantage the first new entries after an idle period had over every older
  one, the returning conversation's and the previous burst's alike. Session pins stay on wall time (a pin bridges a
  client's turnaround, a wall-clock interval), and the eviction ages in `/stats` (`evicted_extended_by_age`, ...)
  stay wall seconds; `value_clock_s` and `value_clock_running` report the clock. Flash Next's index keeps wall time
  (its admission and retirement paths, retained requests and FIFO subruns, are not wired to the clock).
- Canonical home: a point with `refs >= 2`. It is never a ladder's spare point, worth all its tokens, forks of it
  copy from an idle home when one holds it, and a prompt that would resume it in place forks it into a free slot
  instead when one can hold the copy.
- Fork into the cold victim (2026-12-03): a prompt whose point must be copied (its slot busy, its chain longer, a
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
  (`test_a_shared_sub_agent_preamble_survives_one_shot_churn`), so the band rule is unchanged. Spare ladder points go first, least valuable first; then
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

The values replace GreedyDual-Size clock values (`used`, `clock`, `_worth`), DeepSeek's `prefix_protected` (forked
snapshot ids and each chain's latest turn) and `shared`. The clocks are injectable (`PrefixIndex(clock=..., wall=...)`,
`ActivityClock(wall)`) for tests.

### Recency factor: hyperbolic candidate, not adopted (2026-12-03)

Production (DeepSeek-V4.1 TP8, agent load) loses an idle long conversation's chain after ~10-15 min: an exponential
recency factor lets a chain L times longer outlast a short one by only log2(L) half-lives. The candidate replaced
0.5^(age / halflife) in the value with 1 / (1 + age / halflife) (same half-life, long tail; the reuse count's decay
unchanged). `tools/prefix_retention_sim.py` replays deterministic traces through the real DeepSeek owner
(`PrefixOwner`, `prefixes`, `prefix_index`, `prefix_pins`, the DS41 `HostTier` over a lazily grown `HostArena`) with a
recording engine stand-in at production sizes (16 streams, 16 keep slots, 96 points, 7.32M-token pool, 850 B/token,
~5.2 MiB snapshots, 32K max_tokens) and a simulated clock; its docstring defines the workloads: (a) 12 agent loops
(25K-token prompts +0.5-2K/turn, sub-agents, new sessions) around one 644K-token conversation idle 0-60 min,
(b) the agent churn alone, (c) 8 agent loops and 10 human-paced conversations (5K-700K tokens, log-normal idle,
3 min median). Metric: re-prefilled tokens (tokens an earlier request computed that a request did not resume).
Seeds 1-3, host tier 2 and 12 GiB/rank. Results (means of the three seeds; per-seed values in the evidence files):

| Host/rank | Policy | (a) 644K chain kept for | (a) chain lost on return, seeds of 3, idle 15 / 20 / 30 min | (b) re-prefilled per hour | (c) re-prefilled per 2 h |
|---|---|---|---|---|---|
| 2 GiB | exponential 120 s (serving default) | 705-715 s | 3 / 3 / 3 | 87K | 4.39M |
| 2 GiB | hyperbolic 120 s | 985-1305 s | 0 / 2 / 3 | 471K | 2.29M |
| 2 GiB | exponential 1800 s, pins 3600 s | 545-1175 s | 1 / 3 / 3 | 1.04M | 8.02M |
| 12 GiB | exponential 120 s | 895-1045 s | 1 / 3 / 3 | 13K | 2.52M |
| 12 GiB | hyperbolic 120 s | 1255-2225 s | 0 / 0 / 1 | 235K | 1.12M |
| 12 GiB | exponential 1800 s, pins 3600 s | 1165-2265 s | 0 / 1 / 1 | 780K | 3.45M |

Hyperbolic recency keeps the long chain about 1.5-2x longer and halves (c)'s re-prefill, but it regresses pure agent
churn (b) 5-18x (agent hit rate 0.992-0.999 against 0.998-1.0), and past its longer survival (a) costs the agents
more while the chain is lost anyway. By the adoption rule (no regression of (b)) it was not adopted; the serving
formula is unchanged. Attribution: hyperbolic in VRAM values only regresses (b) to 365K, in host entries only to
178K. Diagnostic (workload b, seed 1): 25 of 101 new agent sessions went cold under hyperbolic recency (1 under
exponential) although a kept point held their shared 12K-token preamble: all 32 slots held kept chains, so the fork
had no free slot, resuming in place would discard more than going cold, and the cold placement then evicted an idle
chain anyway. Long-tailed values keep idle chains holding slots; a fork that takes the cold path's victim slot
removes that loss (implemented and re-evaluated below). The deployment workaround (1800 s half-life, 3600 s pins)
is worse than the default on every workload here. Simulation limits: synthetic traces, fixed service-time model
(3,000 prefill tok/s, 40 decode tok/s per stream), no prefill serialization; small numeric differences change
individual runs (an earlier run differing only in the floating-point rounding of the hyperbolic factor had (c)
seed 2 at 2 GiB as a loss, 2.86M against 2.42M, where this run has a gain), so per-seed values matter more than any one mean.

### Fork into the cold victim, and hyperbolic recency with it (2026-12-03)

The same simulator and matrix (workloads a/b/c, seeds 1-3, 2 and 12 GiB/rank) for exponential 120 s and hyperbolic
120 s, each with and without the fork into the cold victim (`-nofork` policies); (b) and (c) also over seeds 4-9.
The `-nofork` runs reproduce the earlier matrix exactly (120 of 120 runs). Noise: the traces are chaotic, so any
placement difference reshuffles later evictions. Changing the prefill rate from 3,000 to 2,999.9 tok/s (no fork)
moves a seed's total by up to 89K (b, 2 GiB), 84K (b, 12 GiB), 2.0M (c, 2 GiB) and 1.75M (c, 12 GiB); a
rounding-only change of the recency factor moves nothing. Re-prefilled tokens (thousands) per seed 1-9:

| Host/rank | Workload | exponential 120 s, no fork | exponential 120 s with the fork (adopted) | hyperbolic 120 s with the fork |
|---|---|---|---|---|
| 2 GiB | (b) per hour | 111 55 94 170 130 125 106 50 100 | 99 55 129 170 130 40 47 72 100 | 181 147 198 211 155 160 109 114 167 |
| 2 GiB | (c) per 2 h | 5501 2420 5248 2514 3426 3963 1563 2712 3510 | 5501 2749 5248 2514 3426 4013 1563 2712 3476 | 2509 2391 1715 2018 1875 1668 1562 3866 2346 |
| 12 GiB | (b) per hour | 0 26 13 36 20 24 0 0 20 | 0 26 13 0 0 0 0 0 13 | 151 38 13 85 62 13 122 16 83 |
| 12 GiB | (c) per 2 h | 2908 1374 3268 1751 2500 2796 1976 614 977 | 2908 1367 3260 1751 2500 2877 1421 614 977 | 756 1084 986 785 684 2002 1205 1248 1537 |

Workload (a), seeds 1-3: with the fork, exponential recency returns exactly as without it (chain lost on return at
idle 15 / 20 / 30 min in 3/3/3 seeds at 2 GiB, 1/3/3 at 12 GiB; kept for 705-715 s and 895-1045 s); the agents'
own re-prefill during (a) is unchanged at 2 GiB and lower at 12 GiB (idle 60 min: 52/44/45K to 0/44/13K).
Hyperbolic with the fork: lost in 1/2/3 seeds at 2 GiB and 0/1/3 at 12 GiB, kept for 745-1425 s and 1145-1395 s.

Fork into the cold victim: every per-seed change is within the timing noise, 20 of 36 (b)/(c) runs are identical,
and the sums over seeds 1-9 are -99K (b) and +345K (c) at 2 GiB, -87K (b) and -489K (c) at 12 GiB. The largest
increase, (c) seed 2 at 2 GiB (+329K), has one fork into a victim (6,100.7 s), which saved its 8,001 tokens; the
rest is 14 later requests whose placements diverged (six human returns lost, one 240K-token return kept), the
same divergence the timing perturbation shows. Adopted (it only replaces cold placements by forks).

Hyperbolic recency with the fork: the fork recovers about two thirds of its (b) loss (seeds 1-3 mean 471K to 175K
at 2 GiB, 235K to 67K at 12 GiB), but (b) still regresses against exponential on 9 of 9 seeds at 2 GiB (+25K to
+120K, above +60K on 6 and beyond the 89K noise on 2) and 8 of 9 at 12 GiB, while (c) gains on 8 of 9 and 7 of 9.
By the adoption rule (no (b) regression per seed) it stays not adopted; the serving formula is unchanged.
Evidence: `build-cache/prefix-retention-20261203/` (`m3*.jsonl`, `m3-summary.txt`, the noise and trace scripts).

### Host-entry recency half-life 1800 s (adopted 2026-12-03)

The simulator's policies separate the VRAM recency factor from the host-entry one (`host600`, `host1800`, `hyphost`:
exponential 120 s in VRAM, then 600 s, 1,800 s or hyperbolic 120 s for host entries), with the fork, (a) seeds 1-3,
(b)/(c) seeds 1-9, against exponential 120 s in both. At the deployment's host tier (12 GiB/rank), re-prefilled tokens
(thousands) per seed 1-9:

| Workload | exponential 120 s in both | timing noise (2,999.9 tok/s) | host entries 1,800 s |
|---|---|---|---|
| (b) per hour | 0 26 13 0 0 0 0 0 13 | 0 -26 0 0 40 13 13 0 -13 | 39 5 47 43 58 27 55 87 3 (sum +312K, 7 seeds worse) |
| (c) per 2 h | 2908 1367 3260 1751 2500 2877 1421 614 977 | -996 666 -1667 794 -1055 -1156 1219 -83 285 | 910 1527 1411 931 1560 1158 1151 867 1132 (sum -7.03M, 6 seeds better) |

(a): the 644K chain stays servable 1,875-2,395 s instead of 895-1,045 s, returns whole after a 30 min idle in 3 of 3
seeds (0 of 3 before) and is lost at 45 and 60 min as before. At 2 GiB/rank: (b) sum +54K (4 worse, 4 better), (c)
-4.07M, (a) kept 825-1,005 s against 705-715 s. 600 s and hyperbolic host recency keep the chain for less and gain
less in (c). The (b) cost (agent churn's one-shot chains outlive their usefulness in host RAM a little longer, so a
few new sessions' spills displace each other: about +35K tokens per hour, about 12 s of prefill at 3,000 tok/s)
was accepted for (a)/(c) by the user. Implemented as `HOST_HALFLIFE` (no flag: `--prefix-value-halflife` stays the
VRAM half-life); the simulator's `host1800` now runs the serving code and reproduces these runs exactly (workload b,
seed 1, 12 GiB: 39,560 tokens, identical host and placement counters). Gemma 4 SM70 shares the host tier and its
values, so the change applies there too (no Gemma-specific measurement). Evidence: `m4.jsonl`, `m4-summary.txt`.

### Activity value clock (adopted 2026-12-03)

Candidates: (A) the activity clock above; (B) an activity clock whose rate is the recent prefill rate over a
reference rate, capped at 1 (slower aging at low load). Added workload (d), one person's server for 8 h: a long
conversation (300K-700K tokens) and bursts of 4-12 agent loops for 5-20 min alternate after idle gaps (log-normal,
15 min median, at most 2 h), the conversation resuming for 1-4 turns after each gap (simulator docstring). Host
1,800 s, fork on, wall clock against (A) (`host1800` against `host1800@busy`); noise: the wall clock at 2,999.9
prefill tok/s. Re-prefilled tokens (thousands) per seed:

| Host/rank | Workload | wall clock | timing noise | activity clock (A) |
|---|---|---|---|---|
| 12 GiB | (b) per hour, seeds 1-9 | 40 6 47 43 59 28 56 87 3 | -26 -6 30 19 -44 -15 -22 -56 39 | 57 0 104 29 60 14 27 39 3 (sum -36K) |
| 12 GiB | (c) per 2 h, seeds 1-9 | 910 1528 1411 931 1560 1159 1151 867 1133 | 614 -565 836 64 -161 -281 0 -350 -1 | 1117 1573 1370 1171 1680 1103 857 1403 862 (sum +486K) |
| 12 GiB | (d) per 8 h, seeds 1-9 | 20 on every seed | 0 on every seed | 20 20 20 20 33 60 47 20 20 |
| 2 GiB | (d) per 8 h, seeds 1-9 | 24 20 20 49 39 647 20 33 20 | -4 0 0 -4 -19 -18 13 25 13 | 20 90 54 47 52 34 47 47 47 (sum -434K) |

(d)'s 20K is the first sessions' shared preambles (no miss). The long conversation's own re-prefill in (d): 0 on
every seed under both clocks at 12 GiB; at 2 GiB the wall clock lost it once (seed 6, 603K), the activity clock never.
(A) costs agent sessions a few cold starts in (d) (12 GiB: +13K, +40K, +27K on 3 of 9 seeds where the timing noise
moves nothing; 2 GiB: 6 of 9 seeds +14K to +70K): the previous burst's finished sessions keep the value the wall
clock's idle period used to take from them, so a new burst competes with them. (a), seeds 1-3: the 644K chain stays
servable 2,365 / 1,565 / 1,805 s against 2,395 / 1,875 / 1,995 s (noise: 2,445 / 1,815 / 1,705 s) and is lost on
return after a 30 min idle in 2 of 3 seeds (wall 0, noise 1); (b)/(c) are within the noise (the clock runs
99-100 % of the time there; brief idle gaps between agent turns still perturb the chaotic traces). Under the
adoption rule set before the runs (no per-seed regression beyond noise) the evidence was mixed; the user adopted
(A) for its idle behaviour (a server idle overnight keeps every value). (B) was not run and is not implemented.
Evidence: `m5.jsonl`, `m5-summary.txt`.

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
- Rank 0 decides; values use its activity clock (monotonic) and are never announced, so ranks stay replicated.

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
