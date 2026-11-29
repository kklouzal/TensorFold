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
admission, prefill larger than one step, and multi-round DSpark remain
separate integration and verification steps.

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

### Private two-cohort D0 overlap diagnostic

On the isolated pair branch, `PipelineDispatch.step_pair(first, second)`
takes two nonempty batches of already-ready decode lanes with disjoint
slot generations. Use the same one-row-per-lane layout and sampling policy
for a serial control that calls `step(first)` then `step(second)`. Feed a
cohort's next token only after the pair returns. Prefill, attach, detach and
stop keep their original commands. A caller with only one ready batch can
call the ordinary step immediately.

A single ordered command binds both frames before GPU work. Per rank one
CUDA stream runs its two stage operations. Input ranks send the first
boundary before computing the second. Output ranks consume the first
boundary while input ranks can run the second. Each rank fences local
packet consumers and checks device status before reusing its packet. The
pair's choices remain private until both stages and all command
acknowledgments complete. Failure poisons the cohort and requires the
launcher to abort and fence both communicators before retiring pages or
storage. This path has a two-frame bound and drains the pair before it
admits another command.

After the existing native parity gate, compare independently started
serial and pair runs with the same two decode shapes over the frozen C8 8K
cohort. Require the same chosen IDs, exact FP32 chosen logit bytes, per-lane
committed positions and all eight rank retirements. A separate profile can
locate first-frame output compute against second-frame input compute and
measure transfer, feedback, and barriers. Then compare the paired result
against the existing single C8 batch to account for the cost of splitting
the row shape. This API does not carry speculative steps, continuation
prefill or HTTP serving. Native overlap and serving measurements remain
pending.

The isolated `local_pipeline_overlap.py` actor implements that native
comparison. Pass the frozen C8 plan, its SHA-256, corpus, checkpoint tokenizer,
`--mode sampled` or `--mode greedy`, and the same ETP and context as the parity
witness. `--describe` performs host-only plan/model binding. The default
`--top-p 1.0` matches the native parity recipe. Native execution requires
`--model`, a new `--out` directory, and three free rendezvous ports
starting at `--port`. Reserve at least 12.71 GB of free artifact space and
an outer watchdog of at least 5,550 s for the three 1,800 s worker limits.
Each arm starts a fresh eight-rank cohort. The default arm order is
`c8,serial,pair`; use `--order` on a separate run to reverse or rotate it.

Each lane has 8,192 input tokens and 512 outputs. The actor times one visit,
starting at generated ordinal 16, without per-frame CUDA events or raw
score writes. The rank-zero interval includes dispatch, handoff, choice
and acknowledgment. Peak allocator bytes come from this timed visit.
A separate profiling visit records per-rank GPU forward durations and host
submission intervals. GPU events use each rank's local clock. Host
intervals provide submission order and cannot establish exact cross-GPU
kernel overlap.

In a third visit on reset slots, ranks 4–7 each write 529,530,880 bytes of
little-endian FP32 logits to one file in generated-ordinal, lane, then
local vocabulary order. Ranks 0–3 own no vocabulary rows and retain the
same causal token trace. Full artifacts total 6,354,370,560 bytes across
three arms. All visits must agree on causal IDs and exact chosen logit bits.
Each selected logit is checked against its raw owner row.
Serial and paired C4+C4 must agree on all raw shard digests, generated
IDs, chosen scores and committed positions. C8 may differ because it
changes shape. The first differing output is recorded per lane, and
later raw rows can reflect different causal histories. This is an
eager operator and dispatch diagnostic, with no PPL or serving-matrix
claim. The actor reports a single fresh run per arm.
