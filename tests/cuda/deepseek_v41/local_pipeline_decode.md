# Private DeepSeek PP2 decode result witness

`PipelineDecode` wraps the existing agreed-frame transport for a sequential,
target-only step. The coordinator supplies one canonical logical frame and an
ordered tuple of `DecodeRow(source, position, sampling)` values. `source`
is the flattened input row whose output head is scored. `position` is the
absolute position of the token to be selected. The token count, full vocabulary
width, score-row order, positions, and sampling policy take part in all-rank
agreement before either stage runs its callback.

The input stage's callback receives no boundary or score rows and returns its
outgoing deferred boundary. The output stage consumes its received boundary
and returns contiguous rank-ordered vocabulary shards for the requested
rows. Greedy rows reuse the compact maximum/ID/invalid-score packet and its
lowest-global-ID tie rule. Sampled rows use ordered full-vocabulary gathering
and the existing position-keyed CUDA sampler on the first output-stage rank.
The returned score is the selected token's raw FP32 logit.

Global rank 4 attaches token and logit receipts to its completion offer.
Global rank 0 publishes only after its own eager stage and all seven peers
finish the agreed frame. Other ranks wait for that publication verdict.
Successful completion removes the offers and the previous verdict. A failed
frame poisons the eager owner and the coordinator must retire the cohort
before attempting reuse. Model slot lifetime and the next token's broadcast
into a new agreed frame remain coordinator responsibilities.

Run the host-only witness with the pinned project Python environment and
`PYTHONPATH=src`:

```sh
python -B -m pytest -q tests/test_deepseek_v41_pipeline_decode.py
```

The witness uses an independent in-memory Store and fixed score shards. It
exercises exact greedy ties, the keyed sampler's position and policy
arguments, delayed input-stage completion, consecutive results and a
mismatched rank-4 feedback frame. The real sampler and native collectives
still require the eight-GPU gate. This is the eager correctness reference for
testing faster sampling or feedback paths.

## Native closed-loop tape

Use the [same eager actor, pinned tape, mounts and native image](local_pipeline_actual.md).
Add the two options below with fresh output and rendezvous ports:

```sh
--compare-transports --continuation-rounds 4
```

The bounded continuation accepts 2–4 rounds. It uses the original 33-token
prompt in two fresh slots. Slot 0 chooses greedily. Slot 1 samples at
temperature 1 with `top_p=0.95`, all vocabulary candidates admitted before
the nucleus cut, and seed `20261129`. After each nonterminal result, rank 0
publishes the two selected IDs and all ranks build the next causal frame
from them. Its absolute position and logical identity are checked during
the independent reduction. The fixture generates a fixed number of tokens
through any model stop tokens.

The added feedback and replay arms each build fresh stage-local targets.
Replay follows the generated transcript using the donor peer handoff and
does no token selection in the worker ranks. `continuation.json` is emitted
only after matching both arms' raw logit shards and wire digests, checking
the typed feedback for each round against replay's complete score rows,
and observing both slots retired on all ranks. The reducer checks greedy
with an independent full-vocabulary argmax and sampled choices with the
canonical CUDA sampler over complete replay rows after worker retirement.
The original two or three tape arms run without the additional work when
the continuation selector is absent. This fixed-loop diagnostic supplies
correctness evidence on its tape and leaves serving integration and
performance qualification to separate runs.

The two host-only transcript checks run from the same project environment:

```sh
python -B -m pytest -q tests/cuda/deepseek_v41/test_local_pipeline_continuation.py
```

## Private FIFO teacher scoring

The native actor `local_pipeline_http.py` can run the shared FIFO scheduler
and one-token mailboxes with the frozen DeepSeek v1 quality corpus. Use the
same model, image, GPU allocation, and funded window settings as the timed
comparison. In independent visits add these arguments and omit `--http-port`.

```sh
--teacher-corpus /fixture/corpus-v1.ds41.tokens.json \
  --teacher-width 8 --teacher-mode sampled --ordered-unfiltered-sampling
```

Repeat with `--unsorted-unfiltered-sampling` in place of the ordered selector.
Both visits require all-gather. The same options support `--teacher-mode greedy`
and offered widths 1, 2, 4, 8, 12, and 16. `--describe` checks the inputs and
reports the requested width without loading the model.

Each forced next token is bound to its slot generation, causal position, and
agreed score row. The output stage executes the selected sampler and retains
its actual choice alongside the forced row's normalized score. Rank zero
receives the forced ID and raw FP32 score through the ordinary native feedback
path. The scheduler publishes that ID through its output credit and uses it as
the next causal input. Prompt rows keep the corpus evaluator's full prompt-head
shape, with a separate serving projection for the prompt-end score.

After all eight workers retire, the actor verifies the voted frames, command
acknowledgments, exact mailbox delivery, and all 4,522 prefill and 2,645 decode
targets before writing `quality.json`. Compare the files with the standard
quality evaluator. The verdict records observed decode widths. A concurrent
offer alone supplies no evidence of concurrent execution. The instrumented
witness uses local callback delivery. The HTTP stream, timing, and release
qualification retain their separate benchmark evidence.

For the identical-row selector diagnostic, add `--teacher-selector-parity` in
sampled teacher mode. Rank four runs both existing selectors on a single FP32
host copy of the same gathered rows and the same seed and position keys. The
actor verifies the replay of the selected primary path, records token and raw
score agreement, and retains the normal forced token and acknowledgment path.
Its instrumented quality export has a separate decoding mode. The extra
selection work can change live batch timing, so use the ordinary FIFO trials
for the live quality decision.

To compare output credit while holding the sampler fixed, use independent
ordered sampled C8 visits with `--teacher-output-credit 1` and
`--teacher-output-credit 2`. Both use the actual scheduler's per-sequence
mailboxes and the same forced continuation. The verdict reconciles native
credit plans and acknowledgments with the scored decode frame widths and
terminal mailbox ownership. The shared `fifo-teacher-output-credit` decoding
mode permits a paired quality comparison between these two visits. Keep
HTTP delivery and performance measurements in their own trials. This option
requires the ordinary ordered selector and excludes `--teacher-selector-parity`.

For the frozen short64 follow-up, mount the exact
`corpus-v2.ds41.fifo-short64.tokens.json` fixture and add `--teacher-short64`
to both output-credit visits. The actor verifies the file digest, 64 distinct
documents, 9,984 prefill rows, and 22,764 decode rows. It offers eight C8 waves
in fixture order, retains the 688-token total and 512-token continuation
limits, and seals the corpus digest into every forced native frame. Compare
short64 only against the same token file. The default corpus remains v1.

For a sealed source-held-out exact-8K fixture, add
`--teacher-8k-sha256 <fixture-sha256>` instead of `--teacher-short64`. Use
both credit capacities in separate visits at the same offered concurrency
and mode. Each request has exactly 8,192 prompt tokens and the fixture must
contain complete cohorts. The comparison scope includes the mode and offered
concurrency. Check the reported native widths separately.

At sampled C2 with one credit, the scorer accepts a complete history of
singleton forwards when the authenticated credit receipt records both
decoders live and the peer blocked on output during an acknowledged step.
The verdict keeps the offered concurrency and reports the observed widths.

The output stage reuses one rank-ordered hidden-state gather for the ordinary
one-row serving head and the auxiliary full 8,192-row vocabulary projection.
Verify bitwise head parity and scorer memory on the native target before
using this witness for a quality gate. The local scoring callbacks can
affect ready-lane order and batch membership. Use the separate HTTP visits
for serving performance.

For native head parity, seal one code document and one prose document and
use greedy C1 with credit one in both fresh visits. Add
`--teacher-8k-head-witness reference` for the original two-gather path and
`--teacher-8k-head-witness candidate` for the shared gather. Keep the
checkpoint, fixture, runtime, hardware, and fitted windows identical.
Check matching FP16 hidden-shard and FP32 head digests for each document
on each of the four output ranks. The digests cover the separate one-row
serving output and all 8,192 rows of the local vocabulary shard. Rank
allocator high-water marks cover the full instrumented visit. Use the
ordinary teacher mode for loaded perplexity.

## Private HTTP stage profile

Use fresh actor processes with the same fitted window, model, image, and physical
GPU roster as the sampler benchmark. Add `--decode-stage-profile 8` or
`--decode-stage-profile 16` and select exactly one of the ordered or sort-free
unfiltered samplers. Serve a single cold 8,192-token, 512-output sampled cohort
at that offered width with temperature 1, top-p 1, no top-k cutoff, and no
minimum probability cutoff. Keep all-gather and the standard one-token output
mailbox in both visits. The profile and FIFO teacher modes use separate visits.

The profile records bounded rank-local intervals and checks actual decode widths.
Compare stages on common observed widths. Receiver stream time includes waiting
for the upstream stage. Interpret CUDA events on each rank in its local clock
domain and report nested spans separately. The rank-zero record ties each
sampled native step to its output credit and successful command acknowledgment.
The exchange interval includes dispatch. Its tail after dispatch shows the
remaining host time through acknowledgment.
Use the separate uninstrumented benchmark for throughput and latency claims.

To investigate the sampled C2 prefill transition, use
`--decode-stage-profile 2` with `--ordered-unfiltered-sampling` and
explicit output credits of one or two in separate visits. Mount the same
frozen request plan for the server and HTTP client. Keep the normal warmup
and send the one measured C2 cell. The profiler recognizes the two measured
prompts by native rendered-token digest and seed, then follows the native
forward steps from the first measured prefill through the second prefill ACK.
This captures the scheduler order even when only one measured lane is
active. Compare the trace with the separate client arrival records.

## Private ETP2 prefill workspace comparison

The local HTTP witness accepts `--lattice-bank-mode separate` and
`--lattice-bank-mode shared` with `--etp 2`. Both use the same 192-expert
tile, raw expert weights, and original grouped MoE execution. The shared
mode aliases the two transcode banks while retaining separate pointer
tables. Per-rank startup receipts record allocated bytes after the weight
load and workspace construction, the unique bank payload, and the usual
allocation after building the target. Native parity and timing are pending.
