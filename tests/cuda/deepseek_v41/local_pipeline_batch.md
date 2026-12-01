# Frozen 8K DeepSeek PP2 D0 batch witness

This diagnostic feeds actual matrix-plan prompts to eight V100 ranks in
TP4+PP2. It reconstructs each scheduler-independent sync cell’s exact
message and maps it through the native V4.1 chat template with thinking
disabled. Plan, corpus, tokenizer and template identities, the pinned
tokenizers version and every prompt’s 8,192 vocabulary IDs are checked
before either stage opens CUDA work. The native checkpoint's read-only
tokenizer must also match the frozen plan by SHA-256. Sampled cells retain
the matrix tool’s per-request seeds. The default sampled policy uses temperature 1,
top-k disabled and top-p 1. Supply `--top-p` to mirror another deployment
setting.

The private HTTP and native dispatch parity fixtures accept
`--ordered-unfiltered-sampling` to bypass cutoff work for temperature 1,
top-k 0, top-p 1 and min-p 0. The output-stage leader copies all sampled
rows once and retains the legacy order of centered FP64 scores and token
IDs before applying the keyed draw. Other sampled policies follow the
existing path. The HTTP control uses the same source without the flag.
The dispatch parity fixture tests this option with sampled mode and top-p 1.

The private HTTP witness also accepts `--unsorted-unfiltered-sampling` on
the reviewed 129,280-token NumPy and CPU profile. The selector computes the
same keyed score for each token and resolves equal maxima using the centered
logit and token ID. It reports a distinct mode in startup receipts and uses
the same gather choice. The ordered and unsorted flags are mutually exclusive.

Use the same image, native extensions and immutable model bindings as the
[eager pipeline actor](local_pipeline_actual.md). Set
`PYTHONPATH=/source/src:/source` for the benchmark’s plan helpers. Bind the
frozen plan, its corpus and exact tokenizer directory read-only. Start with
C1 and C8 using 16 generated tokens. For example:

```sh
/opt/venv/bin/python -B -u /source/tests/cuda/deepseek_v41/local_pipeline_batch.py \
  --plan /fixture/plan.json --plan-sha256 "$PLAN_SHA256" \
  --corpus /fixture/corpus.txt --tokenizer /fixture/tokenizer \
  --mode sampled --concurrency 8 --repeat 0 --output-tokens 16 --top-p 1 \
  --model /home/kklouzal/models/ds41-tf --out /out/pp2-d0-c8-sampled --port 30420 --etp 4
```

`--describe` renders the selected real prompts and reports their token
hashes and per-lane seeds with no device execution. The schema admits
C1, C8, C16 and C32 as planned concurrency levels, and 5–512 generated
tokens. Stage-local capacity and operator behavior at each of those
native configurations still require measurement.

## Native context geometry

The default context is 131,072. Add `--context 1048576` to configure the
same frozen 8K batch at the model's 1M limit. The model's native YaRN must
support the requested context. Supplying the read-only `--model` to
`--describe` checks the effective RoPE limit and binds that checkpoint's
tokenizer before any GPU work.

Both stages agree on the configured context during startup. Rank receipts
record the actual target and index contexts, tensor sizes, and a checksum
that binds the context to the causal frame trace. The forward bound stays
at 8,192 rows, and the physical KV grants cover each short prompt plus its
output budget. At C8 and 512 output tokens those grants use 1,088 pages
per stage rank, or 35,512,320 bytes on stage 0 and 23,674,880 on stage 1.
Both rotary tables remain 16,385×64 FP32, including their analytic tail.
Stage 0 keeps a 1M Engram position bound with the same slot-indexed history
and C2 sizes. The larger context can widen a temporary TP4 full FP32
index score plane. At C8 its logical sizes can reach 16 MiB on stage 0
and 32 MiB on stage 1 before later selection and buffer reuse. Actual
allocator peaks remain a native gate.

This option exercises 1M-configured target state at short positions. A
near-1M prefill, full-context KV reservation, analytic RoPE beyond the
table, and service behavior at that context require additional runs.

Each stage allocates exact local pages for every prompt plus its requested
output budget. A whole 8K prompt is handled at a time to stay within the
target's 8,192-token forward bound, while all slots retain independent
KV ownership. After the first-token choices, one eager decode frame
reads one current input token per active slot, with normal single-token
slot state on each stage. `PipelineDecode` gates every decision on both
stages and rank 0 shares only complete token vectors with the next frame.
The final token is returned as an output choice without a further target
input step. Reports record that exact committed input frontier.

The parent publishes one `verdict.json` by atomic rename after every rank
retires all its slots and passes the same input and generated-token trace
check. Rank 0 contributes selected raw logits and the transcript. The
decoder follows the matrix plan’s fixed-output `ignore_eos` behavior. The
native stage frame and page ownership make this a correctness witness, with
no reported rates. Prompt scheduling, HTTP admission and SSE, prompt and
decode overlap, precise queue metrics, and native 512-token capacity and
correctness for each cell still need integrated service tests. Multi-round
speculative history and verification use separate gates.

## Rank-zero dispatch companion

The private `PipelineDispatch` owner takes an already initialized, empty local
`Target` on each of the eight ranks and borrows the global communicator. Its
rank-zero caller reserves each slot with `attach(slot, capacity)` and sends a
whole prompt in one `PipelineInput`. The returned token is the input for that
slot's next round. A command can decode one token for each of several slots,
including a mix of greedy and sampled lanes. The physical page IDs are derived
independently on each rank. The reservation includes the final emitted token,
and a new attachment receives a new generation even when it reuses the slot.

Every follower calls `follow()` once on its owning thread. Rank zero detaches
finished or cancelled slots between rounds, issues `stop()` when the last
slot is retired, then closes the dispatcher. On a partial command or a lost
peer, the cohort owner must abort and fence the borrowed communicators before
closing the dispatcher or reusing target storage. The same-host control pipes
allow one private dispatcher per communicator Store. A follower that receives
no operation within its configured timeout terminates with an error.

The existing frozen batch executable is the separate native target oracle.
The CPU dispatcher fixture exercises an 8,192-input, 512-output C32 command
stream with actual control pipes, the target's page allocator, and modeled
scores. CUDA stage execution through the new dispatcher, scheduler/HTTP
admission, and multi-round DSpark remain separate integration and verification
steps.

### Prefill in ordered chunks

For a longer prompt, reserve capacity for the entire prompt and reply. Call
`append_prompt(handle, ids)` for each nonterminal chunk with at most 8,192
tokens per call. Leave at least one prompt token and room for its first output.
Send the last prompt chunk, with its sampling policy, via `step()`. It scores
the final prompt token and returns the first choice. Subsequent `step()` calls
consume the committed continuation as usual. A nonterminal chunk cannot follow
the first scored step on that slot.

Nonterminal chunks use the existing ordered transport and require all eight
ranks to agree on the chunk's absolute frontier. Stage 1 consumes the transferred
boundary and completes its layer state without running the vocabulary head.
The command returns after all eight ranks acknowledge completion, with no token
sampling or feedback. The fixed parity actor below keeps its original whole-8K
prompt shape. Native long-prompt and full-context correctness across chunk
shapes remain to be measured.

### Compare the dispatcher with the direct actor

The opt-in companion `local_pipeline_dispatch_parity.py` takes the same frozen
plan, corpus, native model and tokenizer inputs. It runs the unchanged direct
actor first, then restarts all eight ranks for the dispatcher arm using the
same physical GPUs, model, ETP, context, prompts and policy. Each arm has a
900-second native worker deadline. Use the exclusive eight-GPU maintenance
window, the same immutable source/image/model bindings and three otherwise
unused loopback rendezvous ports. Joining the first arm retires its ranks
before the second opens those ports. Do not run the two arms concurrently.

```sh
/opt/venv/bin/python -B -u /source/tests/cuda/deepseek_v41/local_pipeline_dispatch_parity.py \
  --plan /fixture/plan.json --plan-sha256 "$PLAN_SHA256" \
  --corpus /fixture/corpus.txt --tokenizer /fixture/tokenizer \
  --mode sampled --concurrency 8 --repeat 0 --output-tokens 512 --top-p 1 \
  --model /home/kklouzal/models/ds41-tf --out /out/pp2-dispatch-parity --port 30420 \
  --context 1048576 --etp 4
```

Use `--describe` to verify the actual frozen batch and weight/tokenizer
binding on CPU. The native witness preserves both arms' eight rank receipts.
Each dispatcher rank records the frames it executed, agreed STEP wire hash,
committed frontiers, and the exact local page grants and retirement. Only the
last output has no following STEP. Rank zero shares that terminal token
vector after STOP for a complete per-rank receipt. The controller keeps
failed and partial evidence and publishes `verdict.json` only if both arms
complete, generated IDs and FP32 selected score bits match for every row,
and checkpoint, target geometry, physical ownership, binaries and causal
checksums agree. This is a same-layout eager correctness comparison.

### FIFO worker integration

The private `PipelineD0Decoder` adapts the empty rank-zero dispatcher to the
shared CUDA `Scheduler(admission_policy="fifo")`. Configure the scheduler
with finite pending-request and waiting-input limits and no more active
streams than `dispatch.capacity.slots`. Use the worker startup hook to bind
its owning CUDA device before opening submission. Every other rank runs
`dispatch.follow(wait_idle=True)` so an idle request queue does not time out
the cohort. Partial pipe frames and in-flight native waits retain their
existing deadlines.

A request reserves enough whole KV pages for its prompt and maximum reply
before any rank attaches its slot. The scheduler worker runs eligible decode
groups and one prompt chunk per round. Nonterminal chunks yield progress
without token output. Token callbacks consume the shared FIFO output credit
on the submitting thread. Cancellation marks an admitted request at an
operation boundary, and its pages are reusable only after all ranks detach.
The worker sends STOP only after the scheduler's final drained boundary.

The cohort launcher retains the dispatchers independently of
`Scheduler.close()`. A partial attach, forward, detach or STOP fails the
whole worker and leaves its page and request ownership intact. The launcher
must abort and fence the local and global communicators before retiring that
state. The adapter accepts plain text D0 prompts with greedy or keyed
sampling. HTTP admission, native launcher binding, larger production
profiles, vision, scoring, constrained decoding, and DSpark have separate
integration gates.

### Exercise the native FIFO worker

Use `local_pipeline_scheduler_witness.py` with the same flags, model, frozen
plan, and exclusive device window as the parity witness. Change the output
directory. Each arm runs eight ranks with its own fresh namespace and
900-second deadline. The first arm is the unchanged fixed direct batch.
The second sends the same prompts, sampling policies and output allowances
through the shared rank-zero FIFO worker. Submitting threads start together
and receive tokens with a one-token output mailbox per request. Rank zero
binds the CUDA device on scheduler startup. Followers wait for the
scheduler's STOP, and affected communicators are aborted on failure before
the target owners retire.

The CPU `--describe` output binds the immutable plan, model and tokenizer.
Native outputs include eight raw receipts each in `direct/` and
`scheduler/`, a rank-zero scheduler footprint of lane order and scored
frame widths, raw selected scores and callback IDs for each request, and
a comparison `verdict.json`. The comparison requires complete and causal
output, the same checkpoint and stage geometry, and successful retirement
on all eight ranks in both arms. Schedules may differ in admission order,
batch widths and prefill/decode order. An ID or selected score mismatch is
preserved in the comparison and both raw transcripts. This witness makes
no throughput or perplexity claim.

### Private loopback HTTP witness

`local_pipeline_http.py` binds stock CUDA App and Server on `127.0.0.1`.
It uses the same immutable checkpoint and frozen matrix inputs as the
batch actors with flags `--plan`, `--plan-sha256`, `--corpus`, `--tokenizer`
and `--model`. Use `--describe` for a model-bound no-device preflight.
A native visit also requires three free consecutive rendezvous ports
starting at `--port`, a separate `--http-port`, a fresh absolute `--out`
directory, the same source and image isolation, and exclusive eight-GPU
ownership. The endpoint model ID is `deepseek-v4.1-flash`.

The pool funds 32 independent 8,704-token maximum requests. Each reserves
136 pages for 8,192 prompt tokens and 512 reply tokens, with 4,352 pages on
each rank. The public context and reply default are 8,704 and 512. The
configured target context, which defaults to 1,048,576, appears separately
in the capacity plan. The App owns the single 32-request limit shared by
FIFO. The Server has 33 connection slots, leaving one for status alongside
32 generation clients. The route accepts the existing plain-text
completion and chat inputs with target-only sampling.

The witness writes `ready.json` after all ranks have their dispatchers and
the loopback listener is bound. Verify the listener with the normal HTTP
readiness probe before sending requests. The cohort owner sends SIGTERM
to the rank-zero listener PID from that record, in its process namespace,
when the workload has finished. The stock HTTP drain retires handlers,
then the scheduler drains and sends STOP to the seven followers. The
parent watchdog defaults to 900 seconds and contains a cohort that fails to
stop. Set `--lifetime-s` up to 3,600 seconds for an extended visit. The plan
and readiness receipt bind that value to startup, service and retirement.
A clean visit writes eight rank receipts and an atomic retirement verdict.
The verdict does not attest that external requests were issued or completed.
Capture request and quality receipts through a separate HTTP client.

### Sample on the stage leader

`--leader-only-sampling` is an opt-in transport candidate for the loopback
witness. It uses the active library's `ncclGather` to assemble full FP32
sampled rows on stage-one local rank zero only. Enable it with the pinned
V100 runtime. The profile is bound in the agreed logical frame before any
rank computes. Greedy handling and batches containing sampled policies
outside temperature 1, top-p 1, top-k 0, min-p 0 keep the existing path.
The stage leader runs the same host keyed sampler and reads the selected
raw score from the same rank-ordered FP32 row. Buffers remain owned until
the common transport fence or retirement of both communicators.

The optional device-side keyed sampler's nested logarithms can differ at
the last bits from the host sampler. The root-gather candidate preserves
those host computations. Native bit parity, allocator impact and rates
remain to be measured.

### Fund one native-context request

Add `--fund-one-native-window` with `--context 1048576` to fund one
1,048,576-token prompt-plus-reply request together with 31 8,704-token
requests. The common pool grows to 20,600 pages on each rank. Its packed
allocation is 672,384,000 bytes per stage-0 rank and 448,256,000 bytes per
stage-1 rank. All 32 requests can still use 8,704 tokens concurrently.
The endpoint advertises a maximum request size of 1,048,576 and reports
the mixed pool separately. Request grants remain dynamic and cover the
entire prompt and requested reply before prefill starts.

Native startup writes `startup-rank-0.json` through
`startup-rank-7.json` before listener readiness. Each records the fitted
pool and raw CUDA free, total, allocated, reserved and peak allocator
bytes before and after target construction. Readiness and retirement
receipts include the minimum free bytes and fitted pool per stage.
`--describe` reports the planned allocation without allocating CUDA
memory. Actual startup fit and long-prefill scratch headroom are gates
for the native workload. The witness does not reuse prompt prefixes.

### Configure the number of live slots and full windows

`--slots 16 --full-windows 2` plans two native 1M windows and 14 short
8,704-token windows in a 34,672-page common pool per rank. The targets
allocate 17 physical slots, including scratch. Use a pinned input plan
with a sampled C16 cohort so the actor can authenticate each configured
lane. The HTTP client separately chooses which cells to measure.

`--full-windows` may range from zero to the configured slot count. A
positive count requires `--context 1048576`. With no options the actor
retains the 32-slot short profile. The existing `--fund-one-native-window`
flag is equivalent to `--full-windows 1`. All requests draw from the common
pool, and an actual grant covers the entire prompt and requested reply.
The ready and terminal receipts bind the configured count, allocation
geometry, and uniform session context from the funding mix.

Run the larger profile in a private native process and verify all eight
startup allocations. Separate full-window overlap, pressure, cancellation,
and reclamation evidence is required to qualify concurrent native use.
The page arithmetic alone establishes the planned allocation.

### Verify access to physical pages above 4 GiB

Run `local_pipeline_dispatch_parity.py --high-page-parity --context 1048576
--concurrency 1` on the pinned model and a frozen C1 cohort. Each arm
uses the same 16-slot target and 262,144-page allocation. Only slot zero
prefills and decodes. The two arms place the 13 inactive full-window
grants before or after slot zero, moving its first page from 0 to
212,992. Both stages cross 4 GiB at that high grant.

The verdict requires the actual page grants and exact packed-data
SHA-256 after prefill and after decode on all eight ranks. It also
requires the same scored wire, output IDs and FP32 selected score bits,
and successful release of the entire pool. This is an address and
causal parity witness. Concurrent full-window generation and throughput
require separate workloads.

### Compare the private unfiltered PP2 selectors

Run `local_pipeline_dispatch_parity.py --sampler-parity --mode sampled
--top-p 1` with the frozen fixture and read-only source and model mounts.
Fresh ordered and unsorted dispatchers use the same normal page grants,
requests, and inner STEP wire. The outer selector bytes are respectively
`02` and `04`; unsorted output rank four must bind its compatibility owner.
The verdict requires identical token IDs and FP32 selected-score bits,
matched causal traces, and clean DETACH/STOP and rank retirement in both
arms. This fixture records parity and does not measure throughput.

### Inspect HTTP output credit

Run matched private HTTP visits with `--output-credit-diagnostic 1` and
`--output-credit-diagnostic 2`. Both arms instrument the same scheduler
and retain a one-token D0 emission per eligible request per command. The
mailbox capacity limits pending tokens, including callback-inflight
tokens. It does not change how many tokens a request may receive.

On healthy shutdown, rank zero writes `output-credit.json` with counts
of live, credit-granted and output-blocked decode lanes and widths of
acknowledged continuation commands. One-token prompt completion counts
as prefill. The verdict binds the receipt after all eight ranks retire.
Compare the weighted continuation count with request `rounds`, including
warmups. A credit refusal measures a planner observation and does not
assign the wait to the HTTP client or establish its duration. Collect
serving performance separately from this instrumented diagnosis.
