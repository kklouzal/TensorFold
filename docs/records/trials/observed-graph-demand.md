# Which CUDA graphs to capture at startup (V100)

Work of November 2026 for Qwen3.8 Flash Next SC117 on eight V100 32 GB: capture graphs for the row counts that real traffic uses,
and pad the rounds that have no graph of their own. Outcome: adopted, both [SC117
profiles](../../../deploy/v100/execution-profiles/) use it (`observed-demand-v1`). The lane has been paused since November 2026.
Guide: [V100 deployment](../../../deploy/v100/README.md).

Source27 recorded 190 not-captured misses among 252 multi-participant C8
attempts. Common keys included MTP (3,3), (5,5), (6,6), (7,7), and verifier
(28,8), (25,8). These are host attempt/replay API observations, not GPU occupancy
or performance/quality acceptance.

The explicit `observed-demand-v1` policy uses the same `keys` and
`evidence_sha256` fields as the historical subset policy. Its digest identifies
the immutable observed-demand/source evidence. It does not forecast memory.
Only this policy permits compact ragged totals and previously unlisted State
counts. Every key must fit the current State count, role buffers and depth+1
per-State row bound, before any reset, staging or capture.

The cold registry is the original catalogue plus the explicitly admitted keys,
not all possible integer shapes. A balanced real-State segment pattern seeds
each distinct (total rows, participants) program; live attention/PLE/State
handoffs and MTP last-row maps continue to stage the actual runtime layout.
No padded State envelopes, live capture or new kernel math are introduced.
Default preparation and `paid-subset-v1` retain their original order and shape
restrictions.

All requested keys must actually capture on all eight ranks for a requested-fit
claim. Exclusions of unrequested legacy keys are policy declines; actual
pre-capture no-room or post-capture budget failures remain failures of the
experiment. Keep the actual AUTO graph grant, service workspace, device floor
and full-context session commitments unchanged. Source support alone does not
qualify arbitrary ragged replay: native controlled unequal-length and reordered
State cases, serial/MTP outputs, conditional quality and repeated matched
end-to-end regional measurements remain required.

The controlled native component oracle is
`tools/v100_ragged_replay_oracle.py:qualify(decoder, snapshot_payload_bytes=...)`. Invoke it on every TP8
rank of the same loaded idle decoder after cold capture and before request
admission. It requires actual `ExactStateGraphs` with both `(28,8)` role keys
captured under `observed-demand-v1`, plus the four explicitly requested hot MTP
groups below in v2; it never captures or substitutes an eager fallback. It reuses ten existing empty slots, ordinary generation/reset and
staging, and compares two reordered eight-slot subsets with different unequal
row distributions against eager execution of the same fixed tokens. Real
commits establish unequal contexts and both GDN banks. It checks exact target
and MTP outputs, rank candidate publications, HC rows, MTP last-row maps,
partial commits, valid local KV spans, compact indexer tails and pools. Only
short valid prefixes and committed recurrence are copied to CPU; there are no
full-window State clones or additional weights. A failure propagates to the
existing caller's cohort/process containment; successful slots reset before
admission. The Source30 native execution below passed v1's two `(28,8)` cases
on all eight ranks. The added v2 MTP groups passed the separate Source32 result below.
It is a short-context component check, not qualification of all 24 windows,
conditional model quality or P3 performance. The caller must retain its actual
image/source/native identities and all eight returned rank receipts.

Use the existing supervised `tools/v100_owned_qualification.py` parent with
`--ragged-replay-input /absolute/input.json` and the ordinary model arguments.
The input is a closed object (maximum 4096 bytes):

```json
{"schema":"providerone.native-ragged-replay-input-v2","key":[28,8],"layouts":[[5,5,5,5,5,1,1,1],[1,5,2,4,5,3,4,4]],"slots":10,"maximum_context_rows":10,"comparison":"bit-exact","mtp_single_row_groups":[3,5,6,7]}
```

This operation requires explicit TP8/ETP4, MTP depth4, 24 resident full
262,144-token Q8 States and graphs; it excludes benchmark, teacher and other
observer captures. The authoritative model header computes the bounded CPU
reference obligation before Engine/State construction. Existing immutable host
admission pays both reference trees and transfer peak; actual tensor dimensions
are checked before probe mutation. The pre-listener callback writes
`ragged-replay-rank-N.json` on every rank and uses the existing fatal observer
path on any failure. All 24 States must remain clean and idle afterward. No
new serving option or model/context reduction is introduced.

Each rank's existing oracle receipt also exports bounded before/after accounting:
all 36 original-plus-requested captures and their admission observations, original
settled graph/pool records, unchanged AUTO budget and full-window/service
commitments, and all 24 actual empty State frontiers/generations. A separately
labelled fresh quiescent CUDA sample records free/allocated/reserved bytes and
checks the unchanged default device floor. Capture-settlement allocator values
retain their original startup timing. Both metadata trees and encoding bounds
are admitted before Engine construction. Missing/declined keys, inconsistent
charges, changed commitments or an insufficient fresh floor fail before the
listener. The Source30 result below includes actual all-eight-rank execution.

`tools/v100_ragged_replay_gate.py` is the standalone host owner. Its closed
`providerone.native-ragged-gate-operation-v2` DATA binds immutable source/image,
actual installed-check file identities, read-only profile/oracle/demand assets,
ordinary NUMA authority, host resources, GPU/link/Xid baseline and its separately
frozen host-helper closure. A separate `providerone.native-ragged-gate-root-go-v1`
record binds that operation digest, controller digest, image, source and current
boot before container effects. Invoke only with reviewed final DATA:

```text
python3 -B tools/v100_ragged_replay_gate.py --operation /absolute/operation.json \
  --operation-sha256 EXACT_SHA --root-go /absolute/root-go.json \
  --root-go-sha256 EXACT_GO_SHA --out /absolute/fresh-attempt
```

The runtime uses the original frozen owned qualifier and installed application;
the host controller may be frozen separately when those runtime bytes are
unchanged. It captures all eight oracle/accounting/startup receipts, validates
settled full-window READY and actual ordinary rank UID/GID/CapEff0, then retires
the owned CID through normal SIGINT and bounded wait. Source/input/NUMA/health
changes, missing rank evidence, acquisition/publication errors and removal
failures remain nonzero outcomes. No benchmark, teacher, profiler, smoke or
HTTP inference request is issued. Kernel-Xid collection uses the existing
noninteractive host journal permission; an unavailable query fails visibly.

## Source30 actual eight-rank component result

The loaded SC117 component gate completed on all eight V100s with TP8/ETP4,
Q8 KV, MTP4, 24 resident logical 262,144-token windows (262,149 physical rows
including method guards), P256/E120, the default 4 GiB device floor and 2 GiB
workspace. It used source `13e1ab6f`, immutable image
`sha256:0ad2d11d26cc921f72c675d0e787b590c9da9de2ae3504bdd21c98ed290d6426`,
frozen source UID `adcb9120776f501629560257c6b39b2d33fd3a880bcf2e5387af8711fc2edd1a`,
and the separately frozen, reviewed standalone host controller. The image's
887 CPU tests plus 38 subtests, all 848 installed members, FD owner, protected
SDK and actual Triton 3.2 checks passed before this native run.

Each rank passed both exact eager-versus-captured `(28,8)` layouts, reversing
slots 7..0 and then using the overlapping reversed subset 9..2. This is 16
case comparisons and 32 target/MTP role comparisons across the eight ranks.
The source oracle checks logits, candidate packets, HC, committed recurrent
state and valid cache/indexer prefixes, partial commits, MTP last-row maps and
ordinary reset/generation reuse. All 24 State frontiers were clean afterward.
The histories exercised here were short; allocating all full windows does
not qualify near-limit history execution or full-context throughput.

All ranks captured the original 30 keys plus verify/MTP `(28,8)`: 16 verify
and 16 MTP keys, 272 pieces per rank, with no declines. The recorded graph
charge was 1,182,793,728 bytes (1128 MiB), settled charge 1,180,696,576 bytes
(1126 MiB), within the unchanged 1,503,076,308-byte AUTO grant. These are
capture-settlement observations, not additive predictions for other catalogues.
The oracle's global host obligation was 4,479,619,888 bytes, admitted before
construction; it requested no additional device payload.

Fresh post-probe CUDA samples on every rank reported 8,466,726,912 free bytes
(8074.5 MiB), above the 4 GiB floor. Relative to the before-probe sample,
allocated bytes were unchanged while reserved bytes increased by 20 MiB;
the historical graph-settlement records remained unchanged. A separate host
NVML observation, bounded by live-container checks after READY, reported
8075 MiB free on each GPU. NVML's displayed MiB precision is separate from
the CUDA byte samples; neither is an allocator or peak-memory timeline.

The service reached idle READY with zero inference requests. All 24 NUMA
receipts and eight distinct UID/GID1000, CapEff0 rank processes reconciled.
The controller exited 0 in 308.4 seconds, with no OOM or cleanup error, removed
its owned container and retained source/input identities. All eight GPUs'
ECC/retired-page baseline and 48 links were unchanged, with no new Xids,
link errors or remaining compute contexts. IPv6 localhost fallback warnings
were retained; the host has IPv6 disabled and startup proceeded.

Raw evidence is retained in the private
`onecat-integration-20261113-v30/ragged-native-gate-model-v1` packet, with its
separate post-READY NVML record and raw-output seal. Independent review
reconciled the per-rank cases, capture records, samples and retirement.
This functional run overlapped a CPU dependency build and supplies no P3
or model-accuracy result. The separate legacy six-lane exact-output failure
remains unresolved. The v1 result did not cover non-bucket MTP participant
counts 3/5/6/7; their Source32 result follows below. Other requested shapes,
full-history behavior, conditional quality and matched regional performance
still require their own evidence.


## Version2 hot MTP component extension

The current v2 tools preserve both original `(28,8)` verifier/MTP cases and
add MTP `(3,3)`, `(5,5)`, `(6,6)` and `(7,7)`. These four non-bucket participant
counts accounted for 72 recorded Source27 misses. The closed profile requires
all 32 previous keys plus these four, with 16 verifier and 20 MTP captures on
every rank; no additional-key fit or quality result is inferred from v1.

Each added probe uses a reordered original State subset, real target/MTP seed
history and one eager target conditioning row, followed by eager-versus-captured
MTP over the same fixed next IDs. The actual GPU input-position words must match
the live nonzero State frontiers and are compared alongside complete candidate
packets, logits, HC, committed cache/indexer prefixes and GPU frontier words.
A one-row MTP frame commits its complete row; truncated target acceptance remains
covered by the unchanged `(28,8)` cases. Ordinary reset/generation checks and
all-24 empty-State retirement remain mandatory.

The probes execute sequentially, keeping at most two result trees. At most seven
States/logit/candidate rows and fourteen HC rows, with at most five valid history rows,
fit the original eight-State, 28+8-row, ten-history-row reference envelope. Three
int32 position words per State add 96 bytes to its one-tree tensor bound; the
36-key metadata and eager encoding bounds are separately admitted before Engine
construction. No new State/weight bank, device workspace, kernel or numerical
tolerance is introduced. V2 source controls remain distinct from the separately
sealed all-eight-rank native result below.

### Source32 actual hot36 result

The Source32 component run passed on all eight V100s using immutable image
`sha256:a7ee3f508c0663e77c46a8286c3ff0ff8be7f6219bb0a5655d1a1383587178d3`,
source `44ce0266`, and frozen UID
`d145228640b673ce047bb433434889c74d10fbd6595a929eed8a2d2fc2adc897`.
All 848 installed application members were byte-identical to Source30; the
focused installed boundary gate passed 160 tests plus 44 subtests, with
328 unchanged qualifier cases explicitly deselected. Protected SDK, FD owner,
Triton 3.2, source identities and ordinary image-bound NUMA authority reconciled.

Every rank passed the two original ragged cases and four hot MTP cases:
48 case comparisons and 64 target/MTP role comparisons in total. Actual live
GPU input positions matched the unequal nonempty histories for all four new
participant counts. Reordered slots, ordinary resets, packets, outputs and
valid State data passed the source oracle's exact checks; the expected reset
generation total was 111 increments per rank. All 24 State frontiers were
clean afterward, with logical 262,144 and physical 262,149-row allocations.

Each rank captured 16 verify and 20 MTP keys, 280 pieces, without declines.
The charge was 1,189,085,184 bytes (1134 MiB), settled charge 1,186,988,032 bytes
(1132 MiB), within the unchanged 1,503,076,308-byte AUTO grant. The recorded
charge and settlement were 6 MiB above the prior C32 run; this is an observed
whole-catalogue difference, not an additive price or speed prediction.
The pre-admitted global oracle host credit was 4,482,961,568 bytes, with a
123,359,744-byte one-tree tensor envelope and no added device payload.

Fresh post-probe CUDA free memory was 8,460,435,456 bytes (8068.5 MiB) on every
rank, above the unchanged 4 GiB floor. Allocation was unchanged during the
probe while reservation increased by 20 MiB. A separately timed, live-container
host NVML sample after idle READY reported 8069 MiB free per GPU. As in C32,
the CUDA byte samples, displayed NVML MiB and historical graph-settlement
records retain their distinct timing and meanings.

The run completed in 317.15 seconds with zero inference requests, all 24 NUMA
receipts and eight ordinary CapEff0 rank processes. Exit was 0 with no OOM,
primary failure or cleanup error; the owned container was removed and the
all-eight lease released. Source and input bytes held, and ECC/retired-page,
48-link, link-error, Xid and empty-context health baselines were unchanged.
Independent review verified the per-rank records and immutable 65-file raw seal.
Raw evidence is retained in the private
`onecat-integration-20261113-v32/ragged-native-gate-model-v1` packet.

This establishes the requested 36-key fit and controlled short-history replay
checks only. It is not full-history, conditional accuracy, token-throughput or
candidate-adoption evidence. The legacy six-lane failure and other catalogue,
operator, model-quality and matched performance gates remain open.

## Full-width multi-request frames

Multi-request decode rounds have variable verify and MTP-refresh row totals
(one row plus each request's drafts, which vary with the confidence stop), so an
exact `(rows, participants)` catalogue cannot cover them. When a round's exact
key was not captured, `MultiDecoder` pads the frame to the smallest captured
key `(R, participants)` with rows < R <= participants * (depth + 1): the
full-width key or an intermediate one (`ExactStateGraphs.pad_rows`). Windows
take the padding in order, each up to depth + 1 rows (`multi._padded_counts`,
the same split on every rank), for verify windows and batched MTP refresh
windows alike. Padded rows repeat the window's last real input; they are
ordinary tentative rows past the real window, as rejected drafts are.
`accept()` sees only the real window, commits keep only accepted rows, and each
MTP refresh reports draft logits from its real last row
(`mtp_stage(last_rows=...)`). Grammar-constrained, mixed prefill, rotor-lookup,
image and media rounds keep their exact frames. Single-window MTP frames never
pad (their head reads the physical last row).

The catalogue for this mode is: verify and MTP `(r,1)` for r = 1..5, verify and
MTP `(5p,p)` for p = 2..24, and MTP proposal keys `(k,k)` for k = 1..24
(79 keys). Evidence (Source40 image `cf8c0ff6` plus source overlays, TP8/ETP4,
MTP4 conf 0.7, 64-token prompts, 400 greedy tokens, single descriptive runs):
see the README throughput table. A control build that captured only the
full-width C1 verify key `(5,1)` (so every C1 round with fewer than four drafts
was padded) reproduced the six-prompt 160-token greedy oracle bit-identically,
showing padded rows leave real-row target logits unchanged. Concurrent greedy
outputs already differed from C1 outputs before this change (batch-size
dependent numerics); padding does not make them C1-identical.

### Intermediate row keys

With MTP4 and the 0.7 confidence stop, a stream averages about 3.0 real verify
rows (one row plus 0-4 drafts; at C24 4K the windows held 1/2/3/4 drafts in
55/14/7.5/23% of rounds), so full-width padding computed about 40% padded rows,
and the batched verify GPU time grows by about 1.1-1.6 ms per row on 8x V100.
Adding verify `(ceil(3.5p), p)` and MTP-refresh `(3p, p)` keys for p = 2..24 to
the 79-key catalogue (125 keys, 4,458 of 5,513 MiB graph budget at 24 x 262,144
windows) lets most rounds pad to the intermediate key instead (modelled mean
padded verify rows at C8/C16/C24: 40/80/120 -> 29/57/85). Replaying a
balanced-seeded key with unequal windows is the ragged replay the native oracle
above checks bit-exact for `(28,8)`, which is also the p = 8 intermediate verify key.

The keys come only from the operator's execution-profile manifest
(`preparation.exact_graph_policy`), so a server started from a manifest without
them keeps full-width padding and none of the gain below. The selected SC117
catalogue ships as the preparation packet
`deploy/v100/execution-profiles/sc117-tp8etp4-mtp4-p24.preparation.json`,
regenerated by `tools/v100_execution_manifest.py catalogue` and turned into a
complete manifest for an actual checkpoint by its `manifest` command
([measured SC117 configuration](../../../deploy/v100/history/sc117-qualification-2026-10.md#measured-sc117-configuration)). At 32 x 262,144 windows the per-rank graph budget
(862,011,392 bytes) holds only a subset of keys even with
[round-only capture](#round-only-capture), so intermediate keys do not make a
32-lane server competitive (see there).

Evidence (8x V100 TP8/ETP4, MTP4 conf 0.7, INT8 KV, 24 x 262,144 windows, image
`cf8c0ff6` plus source overlays of `4605f899` with and without this change;
greedy serving matrix C1/C8/C16/C24 x 4K/16K, 512 output tokens, A B B A, two
sessions per arm, two repeats per cell, `tools/matrix_benchmark.py compare`): decode_median
aggregate 1.089x (95% 1.047-1.132), gains at C8 4K and C24 16K, no regressed
cell; prefill aggregate 1.008x (1.000-1.017); C1 unchanged; the six-prompt C1
greedy oracle is identical and concurrent greedy replies agree across arms as
often as across repeated runs of one arm.

### Round-only capture

A verify or MTP role whose owner attention captures inside the round graph
(`ExactStateGraphs._round_ready`) captures each key once, as that round graph,
and publishes it as the role's key: padding, lookup and the catalogue census see
it once, and its per-key accounting row reports the role as `verify-round` or
`mtp-round`. Since the round selector covers every context a State holds
(a8d0a03b), every decode frame with at most `4 * ROUND_GROUPS - 3` rows per
window replays it; a frame outside `round_context_fits` runs eagerly, because
the key has no piecewise program. Roles without round capture keep piecewise
keys. Each capture is admitted only within the byte budget and while the
required native windows and service workspace still fit (`_has_room`); an
over-budget round capture is released and its key declined (that shape runs
eagerly), instead of failing startup at settlement.

Graph memory per rank (8x V100 TP8/ETP4, MTP4, 24 x 262,144 windows): the
125-key intermediate catalogue above took 4,458 MiB with piecewise plus round
captures; with round-only capture 129 keys take 2,416 MiB, and the catalogue
with verify `(3p, p)` and `(4p, p)` added for every p = 2..24 (171 keys) takes
3,794 of 5,513 MiB.

Evidence for round-only capture with that 171-key catalogue against `ace76993`
with the 125-key catalogue (8x V100 TP8/ETP4, MTP4 conf 0.7, INT8 KV,
24 x 262,144 windows, CPython 3.15 image `4b2661d8`; greedy serving matrix
C1/C8/C16/C24/C32 x 4K/16K, C32 not servable on 24 lanes; A B B A, two
sessions per arm, `tools/matrix_benchmark.py compare`): decode_median aggregate
1.032x (95% 1.011-1.052), C8-C24 cells +3-6% (each within its familywise
interval), C1 1.000, prefill 1.001, no regressed cell. golden-vg2 and the
fresh-process `golden_long.py` round 0 were identical in all four sessions. The
ragged-replay oracle's catalogue census counts a round-only key once (its
measured row role without the `-round` suffix).

32 lanes: with 32 x 262,144 windows the grant is 822 MiB. Round-only full-width
verify keys cost about 14-52 MiB each for p <= 16 and more above, so every
participant count cannot be covered. A subset (C1 keys, MTP proposal keys for
p <= 32, and for p = 8, 16, 24, 32 full-width and intermediate verify and
refresh keys, 57 keys) captures in 736 MiB, and its steady rounds at C8-C24 are
within 5% of the 24-lane server, but the serving matrix's decode rates at
C8/C16/C24 4K fell to 19.2/11.3/7.1 tok/s from 23.6/13.8/9.9 on 24 lanes
(single descriptive sessions): while prompts prefill one after another, decode
rounds run at every count between 1 and C, and counts without a key run
eagerly. Production therefore stays at 24 lanes.
