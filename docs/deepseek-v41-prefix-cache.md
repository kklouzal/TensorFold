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

### Compact token ids and garbage-collection pauses (2026-12-07)

DeepSeek-V4.1 holds every retained token sequence compact: kept points, host-tier points and host row extents are
`array('i')` (`prefix_index.compact`), cut from the request's compact prompt (`PromptHash.ids`, built from the
engine's validation copy on the submitting thread; an image prompt is converted at admission, after its re-keying).
An extent shares its longest point's array instead of copying it, and the KV image's `ids.bin` is read back into
arrays. The index compares compact points with list prompts by value through their int32 views. Before, these were
Python lists: production rank 0 (~1,100 host points, ~330 extents, up to 96 kept points) held ~200M list pointers,
and CPython walks every element of a tracked list in each collection that reaches it: rank 0 logged full collections
of 1.5-2.2 s and young ones of 0.2-1.2 s, each stalling every stream (the decode stall budget is p99 <= 200 ms).
Every serving rank also collects once and freezes its startup heap (`gc.freeze`) before serving.

CPU reproduction (`tools/bench_prefix_gc.py`: a restored 16 GiB/rank tier of 495 entries / 330 extents / 1,102 points
through `kv_persist` and `HostTier.load`, then 120 turns of 24 conversations of up to 600K tokens through the
`PrefixOwner`; CPython 3.15.2 in the serving image): full collection 1.19 s -> 89 ms (18 ms with the startup freeze),
young collections during serving max 376 -> 48 ms, list pointers held by the prefix cache 134.6M -> 2.3M (the index's
eight recent prompts); per request, `keep_before`+`keep_end` median 64 -> 20 ms and `keep_reply` 8.6 -> 1.8 ms for
prompts >= 200K tokens (slices and comparisons are `memcpy`/`memcmp`), `place` 4.8 -> 3.1 ms, and the
submitting thread's prompt preparation +0.3-0.4 ms (one int32 copy); the restore's `HostTier.load` + keying 3.9 ->
0.24 s.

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
snapshot ids and each chain's latest turn) and `shared`. The clock is injectable (`PrefixIndex(clock=...)`) for tests.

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

### Pausing decay while idle: evaluated, not adopted (2026-12-03)

Candidate: values age only while the engine has work, and are frozen while it is idle. Under exponential decay this
cannot reorder existing entries: an idle period multiplies every value by the same factor. Nothing is evicted while
idle (there is no pressure), so idle time alone never costs a kept point. Freezing only removes the head start that
entries created after the idle period have over older ones. That keeps the previous burst's finished sessions as
strong as a returning conversation, and they compete with it.

Simulation used `tools/prefix_retention_sim.py` with fork-into-victim, host 1800 s and 12 GiB/rank, comparing the
frozen clock with wall time:
- (b) and (c) moved within timing noise.
- On a single-owner trace (one long conversation, agent bursts, log-normal idle gaps), agent cold starts rose on 3 of
  9 seeds where the noise was 0.
- In (a), the 644K chain was lost after a 30-minute idle on 2 of 3 seeds, against 0 with wall time.

The implementation was reverted. Raw data: `m5.jsonl` in the evidence directory.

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
`--prefix-pin-slots` pins (default keep_slots // 2); the VRAM chains of pins whose slot still keeps them (ledger
bytes: slot pages plus snapshots) at most `--prefix-pin-fraction` (default 0.25) of the KV budget; and the host-tier
entries of host-only pins (the chain left VRAM, its spilled copy remains: snapshot blocks plus referenced row extents,
each shared extent once) at most the same fraction of the host tier's capacity per rank (`--prefix-host-bytes`
137438953472 on eight ranks: 4 GiB of each rank's 16 GiB at the default fraction). Past a cap the least valuable pin that counts toward it is
dropped, by the prefix tier's value: its chain's longest point's tokens x that point's node weight (reuse count and
recency, `PrefixIndex.key_weight`), the oldest first among equal values, so a large live session is not unpinned to
keep a small idle one. The count and VRAM caps apply when a pin is made; the host cap also each time the host tier
chooses a victim (a pin becomes host-only after it was made). Expired pins drop lazily at the next pin, eviction or
lookup of the pin set. Rank 0 decides; pins are never announced or persisted. The clock is injectable (`Pins.clock`). CPU tests:
`tests/test_prefix_pins.py`. GPU effect (hit rate of returning sessions under churn, override counts) is unmeasured.

## Idle retention of host-tier conversations (`--prefix-host-retain`)

DeepSeek-V4.1 `--tp 8` with the host tier only; off by default (`--prefix-host-retain 0`), and off it changes no
decision, order or `/stats` key. kered59's production (ow-ai-01, several concurrent 100K-1M-token agent sessions,
2026-12-02/03; PR #86): an idle 540K-token conversation lost its only host copy after 12-15 idle minutes, twice
(`prompt=539678 cached=0`, `prompt=548744 cached=0`), because a host entry's value (tokens x decayed recency) is
outbid by busier chains' spills. kered59's production stack on ow-ai-01 (PR #86) runs retention; no measurement of
its effect came with it, and none was made in this repository (the V100s here serve Gemma 4): CPU-tested only.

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

DeepSeek-V4.1 `--tp 8` serving with the host tier only; off by default, and off it changes no decision, collective,
image or `/stats` key. kered59's production (PR #86) runs it with a 48 GiB tier; **its speed is unmeasured on this
project's V100s** (they serve Gemma 4), so no throughput, latency or stall figure is claimed here: CPU-tested only.

What changes:

- **Memory.** The per-rank tier keeps eight identical copies (every rank pins its own arena; a spill's rows and
  snapshots are the same bytes on every rank). With the flag the arena is ONE copy every rank maps
  (`cuda.host_arena.HostArena(shared=...)`): rank 0 creates each startup chunk as an anonymous shared memory object
  (memfd, its pages allocated at once), every rank maps it (the others through rank 0's `/proc/<pid>/fd` entry: one
  process tree, one user) and page-locks its mapping (`cudaHostRegister`). Each chunk is two collectives (rank 0's
  descriptor, then every rank's outcome); a failure on any rank releases the chunk on every rank, and no descriptor
  outlives the step (the mappings keep the pages). `--prefix-host-bytes` is then that one copy's size (the default is
  the same total: 64 GiB, at most a quarter of MemAvailable), so the same host RAM holds eight times the rows.
- **Spill and restore.** Rank 0 alone copies a spill into the shared pages; every rank restores from them
  (`SlotState._writes`). Each spill and each restore ends with one extra collective (`SlotState._settle`): rank 0's
  device-to-host copies are in host memory before any rank reads them, and every rank's host-to-device reads finish
  before a later spill can reuse their blocks. Its cost per spill/restore (one small all-gather and a host wait on
  each rank) is the unmeasured part. NUMA: the one copy is placed by rank 0's memory policy (one node), so the other
  ranks' reads cross the interconnect where the per-rank tier read node-local copies.
- **Persistence (`--kv-persist-dir`).** Rank 0 writes one payload (`rank-0.bin`), every rank its tables;
  `--kv-persist-max-bytes` bounds that one payload. The image identity carries `host_shared`, so a one-copy image is
  never read as a per-rank one nor the reverse: a startup in the other mode discards it (logged with the reason, and
  deleted as any image that does not match). Convert a per-rank image before the first startup with the flag:

  ```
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
- DSpark ring reset, chunk splits and persistence identity are unchanged. The persisted entry adds one optional
  field, `last_use_ms` (its longest point's last use, wall-clock milliseconds; images without it still restore, and
  earlier builds ignore it). The index is never persisted; a restored host entry's longest point starts with a fresh
  node, and until it is used again `export` reads the recorded last use instead (clamped to the restore time; entries
  of images without the field tie at the restore and order by value). The restore keys every restored
  point at startup (`PrefixIndex.prime`: each entry's longest point hashed once, its shorter points keyed from that
  chain after a token comparison), so the first admission's lookup hashes only its own prompt (production had
  measured ~1 s of lookup and a 2.7 s TTFT for a 37-token prompt after restoring 59 points of up to ~700K tokens). The persisted `value` field now
  records the entry's node value at export (0 marks a stale entry), read back only as that stale mark.
- Rank 0 decides; values use its monotonic clock and are never announced, so ranks stay replicated. The shutdown
  image's selection is rank 0's too (`HostTier.export`; `OP_HPERSIST` carries the kept ids to every rank). When
  `--kv-persist-max-bytes` is below the tier, DeepSeek-V4.1 keeps whole chains first, then live before stale, each most
  recently used first (ties by value; kered59's production choice, PR #86); Gemma 4 keeps whole chains by value.

## Not in scope

Prefetch (restoring host points ahead of admission) can attach to `PrefixIndex.hit` and the node table; it is not
implemented.

## Expert rebalances

Retained prefixes (VRAM kept points and snapshots, host-tier entries, `--kv-persist-dir` images) survive a live expert
rebalance and a restart on a different placement. The KV, C2, Engram and DSpark ring rows do not depend on the expert
layout; the new placement computes the same experts with a different reduction order, so KV computed under the old
placement is numerically equivalent (equally accurate, not bit-identical) to a fresh prefill under the new one. For
the same reason the running requests survive it: the rebalance fences them at a round boundary, moves expert banks,
recaptures graphs when the placement changes what they select, and resumes them. The persisted image identity
carries no placement (older images that still name one restore, the field is ignored).
