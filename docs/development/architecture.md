# Architecture guide

This guide is for a developer who opens this code for the first time and wants to change it safely.
It explains which process does what, where each part lives, and which rules a change must keep.

It describes the source, not measurements. Other pages cover the rest:

- Measured results and settings: [DeepSeek-V4.1 V100 recipe](../recipes/deepseek-v41-v100.md)
- How to test a change: [testing methodology](../testing-methodology.md)
- Before you start on a speed idea: [performance engineering](performance-engineering.md) and
  [what has been tried](experiments.md)
- How to build, release and roll back: [releasing](releasing.md)
- Contribution rules: [CONTRIBUTING.md](../../CONTRIBUTING.md)

Names in `code font` are files, classes, functions or constants. Search for them with `grep`; this guide gives no line
numbers because they go stale. Paths without a leading directory are below `src/providerone/`.

Contents:

1. [The big picture](#1-the-big-picture)
2. [Repository map](#2-repository-map)
3. [The DeepSeek-V4.1 lane on eight V100s](#3-the-deepseek-v41-lane-on-eight-v100s)
4. [Invariants a change must keep](#4-invariants-a-change-must-keep)
5. [Where do I change X?](#5-where-do-i-change-x)
6. [Glossary](#6-glossary)

## 1. The big picture

### Processes

ProviderOne serves one model from one endpoint. A model that is split over several GPUs runs one process per GPU.
Each process is a *rank*.

```text
 client ──HTTP──► rank 0 ──────────────────────────────────────────────┐
                  │ HTTP threads: parse, render, encode, stream         │
                  │ scheduler thread: admit, plan rounds, sample, stop  │
                  │ GPU 0                                               │
                  └─ control frames (one FIFO pair per follower) ─┐     │
                                                                  ▼     │
                  rank 1 … rank 7: follow() loop, GPU 1 … GPU 7         │
                  ◄──── NCCL and the NVLink mailbox (tensors) ──────────┘

 tools/launch_cuda_tp.py: starts the ranks, watches them, stops them
```

| Process | Code |
| --- | --- |
| Launcher | `tools/launch_cuda_tp.py`, `cuda/expert_launch.py` (`supervise`) |
| Rank bootstrap | `cuda/numa_memory.py` |
| Rank 0 | `cuda/server.py` (`App`), `cuda/http.py`, `cuda/scheduler.py`, the family's engine |
| Ranks 1-7 | the engine's `follow()` |

- The launcher starts ranks 1-7 and then rank 0, each with one GPU. It adds `--tp`, `--rank`, `--master` and
  `--master-port` to the server command. It stops all ranks when one dies.
- The bootstrap binds the process to the CPUs of its GPU's NUMA node and then becomes the server process.
- Rank 0 owns HTTP, the tokenizer, the queue, every scheduling decision, and its own GPU's share of the work.
- Ranks 1-7 wait for a control frame, run the same step on their GPU, and repeat.

A single-GPU model has only rank 0 and needs no launcher. A two-rank or four-rank launch works the same way with fewer
followers.

Important facts:

- **Only rank 0 decides.** Followers never read a clock, a queue or a request to choose work. They execute frames.
- **All ranks fail together.** A worker that fails writes to a failure pipe (`cuda/cohort.py`, `notify_failure`).
  The launcher then stops every rank. There is no recovery of a single rank.
- **Shutdown is ordered.** On `SIGTERM` the launcher signals rank 0 first. Rank 0 drains requests
  (`--shutdown-drain-s`), saves the kept KV if that is configured, and then stops the followers. The container's stop
  timeout must be longer than the launcher's grace time.

### Threads in rank 0

- One thread per HTTP connection. It parses the request, renders and encodes the prompt, waits for tokens, builds the
  reply text and writes it to the socket.
- One scheduler thread (`Scheduler._worker`). It is the only thread that starts model work while the server runs.
- Short-lived helper threads, mostly during startup (extension builds, Engram mapping, staging).

The two sides meet in two places: the queue `Waiting` (requests in) and one `OutputMailbox` per request (tokens out).
A slow client fills only its own mailbox. It never blocks the scheduler thread.

### One request, from body to tokens

The steps below name the DeepSeek-V4.1 parts where a family has its own.

1. **HTTP.** `Handler.do_POST` in `cuda/http.py` counts the request for the shutdown drain, then `_post` reads the
   bounded body and parses it (`App.chat_body`). Of a long chat that came before only the new end is parsed
   (`server/long_chats.py`): requests then share message objects, so nothing may write into a request's messages. The
   Anthropic and Responses routes (`server/anthropic.py`, `server/responses.py`) parse their bodies whole, translate
   the request and run the same chat path.
2. **Checks and options.** `App.prepare` in `cuda/server.py` validates the fields: sampling, penalties, stop strings,
   tools, thinking, structured output. A bad field raises `RequestError` (HTTP 4xx) before any stream opens.
   The result is a `PreparedRequest`.
3. **Grammar.** Structured output and strict tools become one grammar. The parts are `server/strict_tools.py`, the
   family's own plan (`families/deepseek_v4/strict_tools_v41.py`) and `engine/grammar.py` (compile, masks).
4. **Prompt rendering and encoding.** `App._chat_ids` returns the token IDs. It first looks for the identical prompt,
   then for a prompt that continues an earlier one (`App._continued`, `cuda/prompt_reuse.py`). Otherwise it renders the
   whole conversation with the template (`V41ChatTemplate` in `families/deepseek_v4/serving_v41.py`) and encodes it, a
   message at a time and a long message in pieces at once (`server/segments.py`).
   Request text can never become a control token: see `server/prompt_literals.py`.
5. **Submit.** `App.run` calls `engine.generate`. The engine checks the IDs and the context limit and calls
   `Scheduler.submit`. This creates a `Stream` (the request's state) and an `OutputMailbox`, and puts both in the queue.
   The HTTP thread then waits on the mailbox. Every `TICK_S` seconds without output it checks whether the client left.
6. **Admission.** The scheduler thread calls `decoder.admit`. The decoder finds the longest kept prefix, checks and
   reserves KV pages, and gives the request a *slot*. If memory is short it raises `NoRoom`, and the request waits,
   first in line, until another request ends.
7. **Prompt.** The rest of the prompt runs in *chunks*, and each chunk in *layer groups*, between decode rounds. So a
   long prompt delays running replies by a bounded time only. At chosen positions the state is kept as a *point*.
8. **Decode rounds.** `decoder.round()` runs one step for all running replies. With drafting, one round proposes
   tokens, verifies them in one target forward and commits the accepted ones.
9. **Sampling.** The token rule is keyed by the request's seed and the token's position (`engine/exact_sampling.py`,
   `cuda/sampling.py`, `cuda/device_sampling.py`). The GPU can apply the rule for eligible requests. Rank 0 applies it
   on the CPU for the others. Grammar masks, penalties and forced tokens also enter here.
10. **Delivery.** The decoder puts new tokens in the mailbox. The HTTP thread runs `on_tokens` inside `App.run`:
    detokenize, look for stop strings, split reasoning from content, read tool calls, write the SSE event.
11. **End.** An end token, a stop string, the length limit, a cancel or an error ends the reply. The slot becomes free.
    The decoder keeps the prompt's points (and the reply's state when it is useful) for later requests.

`Scheduler._run_legacy` is the loop that repeats steps 6 to 8. `Scheduler._run_fifo` is the second admission policy; the
DeepSeek lane uses the first one.

## 2. Repository map

### Top level

| Path | Owns |
| --- | --- |
| `src/providerone/` | The Python package and all native kernel sources |
| `tests/` | CPU tests (top level), `tests/cuda/` GPU tests, `tests/control/`, `tests/native/`, `tests/fixtures/` |
| `tools/` | Launcher, benchmarks, profilers, quality harness, one-off qualification scripts ([list](../../tools/README.md)) |
| `deploy/` | Container builds and Compose files: `gb10/`, `discrete-gpu/`, `v100/`, with locked dependencies |
| `docs/` | Guides. `docs/recipes/` has one page per model, `docs/components/` the contracts of single parts, `docs/records/` dated evidence |
| `ProviderOne Implementation Docs/` | Design documents that bind the server's design ([what of it existed in November 2026](../records/providerone-implementation-status.md)) |
| `AGENTS.md`, `CONTRIBUTING.md` | The rules for every change |
| `CHANGELOG.md`, `RUNBOOK.md` | Release notes and operator steps |
| `NOTICE`, `THIRD_PARTY_NOTICES.md` | Origin and licence of adopted code |

### `src/providerone/`

| Path | Owns |
| --- | --- |
| `cli.py`, `cli_args.py`, `serve_options.py` | Commands, flags, checks of flags before any weight loads |
| `families/__init__.py` | Finds a family package by `MODEL_TYPES` in the checkpoint's configuration |
| `families/<name>/` | One model: metadata, prompt format, tool-call format, engine, weights |
| `server/` | Protocol code without a GPU: request checks, templates, tools, errors, metrics, stats |
| `engine/` | Decoding rules without a GPU: grammar, sampling rule, penalties, loop guard, prefix payloads |
| `cuda/` | Engine-independent CUDA serving code (next table) |
| `cuda/sm70/` | V100 kernels: native `.cu`/`.cpp`, Triton and their Python wrappers |
| `cuda/kernels/`, `cuda/exl3/`, `cuda/nvfp4/` | Kernels for newer GPUs and their weight formats |
| `companions/` | The embedding model and the reranker beside a main model: `prepare.py` (requests to tokens), `worker.py` (queue, time slices, rank operations), one file a model, `arith.py` (their FP16/FP32 arithmetic), `fused.py` (its kernels: everything between two matrix products in one launch), `packed.py` (batches without padding), `recorded.py` (passes of common sizes as CUDA graphs), `frontend.py` (what the routes call) |
| `drafters/` | Shared metadata of DFlash draft models |
| `control/` | The read-only terminal monitor. It never imports a GPU runtime |
| `cleanup.py` | Helpers that run every cleanup step and keep the first error |
| `gguf_file.py`, `tensor_file.py`, `checkpoint_metadata.py`, `file_io.py` | Bounded reads of model files |

### `cuda/`: the parts all families share

| File | Owns |
| --- | --- |
| `server.py` | `App`: request preparation, reply building, model defaults |
| `http.py` | `make_handler`, `serve`: routes, SSE writing, drain at shutdown |
| `scheduler.py` | `Scheduler`, `Waiting`: the queue and the one worker thread |
| `streams.py` | `Stream`: one request's prompt, output, sampling and timings |
| `output_mailbox.py` | `OutputMailbox`: bounded tokens between scheduler and HTTP thread |
| `memory_gate.py` | `NoRoom` and memory accounting for growing caches |
| `control_pipes.py` | `ControlPipes`: frames from rank 0 to followers, acknowledgments back |
| `rank_protocol.py` | Size limits of rank messages in the other tensor-parallel engines |
| `comm.py` | `open_comm`: NCCL calls that CUDA graphs can capture |
| `small_gather.py`, `.cu`, `.cpp` | The NVLink mailbox: small gathers and sums without NCCL |
| `sampling.py`, `device_sampling.py` | The keyed token rule on the host and on the GPU |
| `tp_rows.py`, `tp_rows_triton.py` | Rank 0's decisions from logits that are split over ranks |
| `geometry.py` | Cost rules for prompt pieces: `DECODE_GAP_MS`, `layer_groups`, `group_target` |
| `kv_persist.py`, `host_arena.py` | Kept KV on disk between restarts; the pinned host arena |
| `copy_ahead.py` | `CopySource`: drafts copied from earlier text of the same request |
| `chat_template.py`, `prompt_reuse.py`, `prompt_ids.py` | Templates, reuse of encoded prompts, ID checks |
| `reply_audit.py` | Counts, behind each reply: prompts that stop matching the last turn, invented tool calls |
| `build.py` | `load`: builds native extensions for the GPU that is present |
| `triton_launch.py` | The Triton `jit` wrapper with the SM70 options |
| `cohort.py`, `expert_launch.py` | Failure pipe and supervisor of a rank group |
| `health.py` | Counters of requests that are in flight |

### `cuda/sm70/`: file roles

A native kernel is usually four files with one base name, for example `ds41_route`:

| File | Role |
| --- | --- |
| `ds41_route.cu` | The kernel and its launch function. No Torch headers |
| `ds41_route_launch.h` | The launch struct and shape constants, shared by both sides |
| `ds41_route.cpp` | Host code: checks tensors, fills the struct, binds to Python |
| `ds41_route.py` | Wrapper: `extension()`, `prepare()`, the call, and the contract in its docstring |

Shared pieces are `.cuh` files (`ds41_row_ops.cuh`, `ds41_dense_planes.cuh`, `ds41_expert_planes.cuh`,
`ds41_meeting.cuh`). `ds41_*` files belong to DeepSeek-V4.1 and `gemma4*` files to Gemma 4. Most other files belong to
Flash Next. Third-party code (`onecat_*`, `ds41_lattice/`, `flash_v100_*`) keeps its licence and notice files.

### Tests

| Path | Needs a GPU | Notes |
| --- | --- | --- |
| `tests/test_*.py` | No | Contracts of protocol, planning, bookkeeping, tools, deployment |
| `tests/cuda/` | Yes | Kernels and engines of all families |
| `tests/cuda/deepseek_v41/` | Yes | DeepSeek-V4.1 kernels; also `*_bench.py` and `*_check.py` scripts, run by hand |
| `tests/control/` | No | The terminal monitor |
| `tests/native/` | No | Fault injection for the native file-descriptor owner |

Most DeepSeek CPU tests start with `test_deepseek_v41_`, `test_ds41_` or `test_dspark_`.

### Tools you will use most

| Tool | Use |
| --- | --- |
| `tools/launch_cuda_tp.py` | Start a rank group |
| `tools/ds41_checks/` | Checks of a running DeepSeek server: smoke test, prompt features, waiting times, decode speed ([list](../../tools/ds41_checks/README.md)) |
| `tools/quality_eval/forced_decode.py` | The quality gate of a DeepSeek release |
| `tools/matrix_benchmark.py` | The serving matrix that decides performance questions |
| `tools/bench_decode_round.py` | Decode round times of Flash Next on one GPU |
| `tools/agent_replay.py` | Replay of agent-like sessions |
| `tools/ds41_profile.py`, `tools/ds41_profile_report.py` | Profile a DeepSeek run and read the result |
| `tools/quality_eval/quality_eval.py` | Teacher-forced quality comparison |
| `tools/bench_prefix_gc.py`, `tools/prefix_retention_sim.py` | Prefix index cost and retention policy |

## 3. The DeepSeek-V4.1 lane on eight V100s

Most current work happens here. The lane is one model on eight V100 GPUs with 32 GB each. All paths in this section are
below `src/providerone/families/deepseek_v4/cuda/` unless they start with `cuda/` or `families/`.

### 3.1 The model as implemented

`weights.Geometry` holds the sizes and refuses any other geometry. The forward is `target.Target`.

| Part | Facts |
| --- | --- |
| Size | 40 layers, hidden width 5120, vocabulary 129,280, context up to 1,048,576 tokens |
| Attention | 64 heads of 512, a low-rank query (1280), 8 output groups |
| Experts | 384 routed experts, 6 per token, and one shared expert per layer |
| Residual | 4 parallel residual streams (mHC, hyper-connections), kept in FP32 |
| Sliding window | Every layer reads the last 128 positions |
| Long-term memory | Compressed KV rows and index keys, written by a few layers only |
| Engram | A large table of n-gram embeddings, added in layers 1 and 14 |

What a layer reads and writes:

- **Window only or compressed.** `Geometry.compress_ratios` gives each layer a ratio 0, 1 or 2. Ratio 0 reads its window
  only. The others also read compressed KV.
- **KV sources.** Layers 2, 8 and 14 write one compressed row for every two positions (ratio 2). Layer 20 writes one for
  every position (ratio 1). Another compressed layer reads the rows of the last source at or below it
  (`Geometry.source_of`).
- **Index sources.** Layers 2, 8, 14, 20, 24, 28, 32 and 36 choose which 512 compressed rows to read. They score all
  visible index keys and keep the best. The layers between them reuse that choice.
- **Candidate pool.** Layer 20 also selects up to 2,048 blocks of 8 positions. Layers 24, 28, 32 and 36 choose only from
  this pool. The pool lives for one forward.
- **After layer 20 nothing is added to the long-term memory.** So the code treats layers 0-19 like an encoder of the
  prompt and layers 20-39 like a decoder. A prompt row passes the later layers only when something reads its result
  later (see [3.6](#36-prompt-processing)). Constants: `target.DECODER_FIRST`, `target.DECODER_TRIMS`.
- **Position encoding.** Window rows use plain RoPE. Compressed rows use YaRN (`Geometry.rope_parameters`).

A forward is 80 *units*: for each layer the attention unit (with Engram and the residual transition) and then the
expert unit. `Target.begin`, `Target.layers` and `Target.end` run it; `Target.layers` can stop after any unit. The graphs of
decode rounds of 3 to 64 rows project the Engram rows ahead, and read them ahead while they are few, on a second stream beside
earlier layers' attention (`Target._engram_ahead`). `Target.engram_rows_of` takes that part, or makes the rows where there is none.

More detail: [The model](../recipes/deepseek-v41-v100.md#the-model) and
[Decoder indexing](../recipes/deepseek-v41-v100.md#decoder-indexing).

### 3.2 Main files

| File | Main names | Purpose |
| --- | --- | --- |
| `engine.py` | `DS41Engine` | Startup, control frames, one step on this rank, shutdown |
| `engine.py` | `Decoder` | Rank 0's round: admit, decode, fill prompts, finish |
| `engine.py` | `FixedDraftDecoder`, `LoadAdaptiveDraftDecoder` | The same with DSpark drafting |
| `target.py` | `Target`, `Step`, `Pool`, `Shard` | The forward, its batch, KV pages and window rings |
| `weights.py` | `Geometry`, `Shards`, `Loader`, `load` | Reading the GGUF files and cutting them for a rank |
| `collectives.py` | `Collectives`, `PendingSum` | Sums and gathers over ranks; picks the path by size |
| `graphs.py` | `DecodeGraphs`, `Shape`, `SlotPages` | Captured decode graphs |
| `round_sampling.py` | `RowSampling`, `device_decided` | Which rows the GPU decides, which rank 0 decides |
| `schedule.py` | `PromptTurns`, `ChunkCosts`, `RoundCosts` | Which prompt runs next; measured costs |
| `prefix.py` | `PrefixOwner`, `SlotState`, `HostTier`, `HostSlab` | Kept points, host tier, persistence |
| `rotor_cache.py` | `RotorCache` | RotorQuant KV: rotate, pack, device traps |
| `engram.py` | `HostEngram` | The Engram table in host memory |
| `vision.py` | `PreparedVision`, the tower | Image input |
| `startup.py` | `Prebuild`, `Timeline`, `ExpertStartup` | Parallel extension builds, startup log, ownership |
| `staging.py` | `Staging` | Pinned buffers for loading weights |

Drafting files:

| File | Purpose |
| --- | --- |
| `dspark_weights.py` | Loads the drafter (`load_ft` for safetensors, `GGUFDraft` for GGUF) |
| `dspark_head.py` (`DSparkHead`) | The drafter's own window ring and its forward |
| `dspark_fused.py`, `dspark_embedding.py` | The drafter's kernels in stages; its token embedding |
| `dspark_graph.py` (`SpecShape`, `FixedVerifyOwner`) | A captured draft and verify frame; the one pending frame |
| `dspark_serving.py` | `prepare_verifier`; acceptance rules `decide`, `decide_sampled` |
| `speculation.py` (`Speculation`) | Undo of rejected rows: rings, Engram history, compressor partials |
| `dspark_reference.py` | A slow reference for tests only |

Expert placement files:

| File | Purpose |
| --- | --- |
| `expert_usage.py`, `expert_observer.py` | Count routes on the GPU; read the counts on rank 0 |
| `expert_balance.py` | Plan a placement with equal load (`plan_expert_placement`) |
| `expert_balance_state.py` | The saved history of expert use |
| `expert_placement.py` | A placement given by the user as a file |
| `expert_live.py`, `expert_rebalance_wire.py` | Change the placement while serving: a transaction over all ranks |
| `expert_rebalance_cuda.py`, `expert_transfer.py` | Move the expert weights between GPUs |
| `expert_copies.py` | Second copies of the busiest experts |

`kernels/` holds Triton kernels and small helpers. Most files there are adapted third-party code with a header that
says what was changed. The native kernels are in `cuda/sm70/`:

| Kernel files (`cuda/sm70/…`) | Used for |
| --- | --- |
| `ds41_hc_quarter`, `ds41_hc`, `ds41_hc_prompt` | Residual transition between units: for a residual that four linked GPUs share (decode and verify steps; a kernel for up to 12 rows, and one for more in `ds41_hc_quarter_many.cuh`), for a whole one, and its first launch for prompt rows. The first two share the solver of the mixing factors (`ds41_hc_mixes.cuh`) |
| `ds41_query`, `ds41_sparse_attention` | Decode query and window row, whose input projections four linked GPUs share inside the launch; the attention itself, in one form for small steps (decode and up to `SPLIT_MAX` prompt rows) and one for larger ones |
| `ds41_compress` | Compressed KV row and index key of a source layer |
| `ds41_indexer`, `ds41_index_scores`, `ds41_index_select` | Decode index: score all keys, keep the best |
| `ds41_index_scan`, `ds41_pool_scores` | The same for prompt rows: the scores of every visible key, or the largest of each block of 8; only the blocks of a row's candidate pool. Both give a key the same bits, so a ranking may find its blocks with the one and score their keys with the other |
| `ds41_rotor_rope` | RoPE and rotation of prompt rows |
| `ds41_gate`, `ds41_route` | Router projection; router of decode rows in one launch |
| `ds41_experts`, `ds41_decode_moe` | Routed experts of up to 64 rows; expert-major path |
| `ds41_lattice_moe` with `ds41_lattice/` | Routed experts of prompt rows |
| `ds41_dense`, `onecat_ds41` | Quantized dense projections; shared adopted expert code |
| `ds41_engram` | Engram rows read from host memory |
| `ds41_draft_*` | The drafter's attention, context rows, experts and tokens |
| `ds41_round` | Work between two verify frames: finish, commit, prepare |

`Target` picks a kernel by the number of rows. The limits are named constants with their measurements beside them, for
example `ROUTE_MIN`, `SHARED_FORK_MIN`, `SPLIT_MAX`, `ENGRAM_AHEAD_ROWS` and `SP_MIN` in `target.py`.

### 3.3 Tensor and expert parallelism

- **TP8.** Attention, dense projections, shared experts, indexer heads and the vocabulary are cut in 8 parts. Each rank
  has 8 query heads, 1 output group, 4 indexer heads and 1/8 of the vocabulary.
- **ETP.** Routed experts are cut in a second way. `ETP` ranks share each expert (`--expert-tensor-parallel-size`: 1, 2
  or 4; 4 is the default). The ranks with the same `rank // ETP` form an *expert group*. Each group owns a part of the
  384 experts, and each rank in the group owns a slice of each of them. ETP4 gives two groups of four ranks.
- **One sum per unit.** Each rank computes its partial result of the attention or of the routed and shared experts. One
  sum over 8 ranks joins them (`Collectives.sum`, `Collectives.sum_half`, `Collectives.sum_terms_pair`). The sum adds
  FP32 partials and rounds once. Prompt rows beyond the mailboxes send FP16 partials instead, half the bytes, and each hop
  rounds (`Collectives.sum_parts` and `scatter_sum` for attention; `sum_parts_pair` and `sum_experts` for the experts, whose
  partials cross the links times `EXPERT_SCALE` to stay in FP16's range).
- **Path by size.** `Collectives.path` picks the NVLink mailbox (small), the hierarchical sum, or NCCL (large). The
  choice depends only on the shape and on settings that all ranks share. So all ranks always issue the same calls.
- **A residual that four GPUs share.** In a captured step of up to 64 rows at ETP4 (a decode round, a verify frame, the drafter's
  stages) each of a half's four linked GPUs keeps 1,280 of the residual's 5,120 columns: `Collectives.residual` gives the step a
  `ds41_hc_quarter.Residual`, and `Target._shared_layers` runs it. Each of its transitions waits for lines that only the one before
  it sends, so a residual has one number of rows, runs from its first transition to its last without another one in between, and a
  step with one takes all its units at once. The wrapper checks this where the launches are made, which for a graph is its capture.
  What reads the residual must work on a quarter: an Engram layer's gates are part of the transition before the layer, the draft taps are
  gathered once after the last layer (`join_draft_taps`), and the drafter's confidences are summed in its last transition. All
  other kernels read the normalized row, which every GPU has whole. Every other step keeps the whole residual (`ds41_hc`, and above
  64 rows `kernels/mhc_fused.py`); a prompt chunk must, because it may pause while another step's transitions run.
- **Sequence parallelism for prompts.** From `SP_MIN` rows on, each rank keeps 1/8 of the rows of the residual (`Shard`)
  and gathers only what every rank needs.
- **Expert balance** (on unless `--no-expert-balance`). The placement decides which group owns an expert. Rank 0 counts
  routes on sampled frames, plans a better placement, and applies it at a *fence* between rounds (`Decoder.fence`,
  `LiveExpertPlacement`). Captured graphs read the banks and maps in place, so they stay valid.
- **Second copies.** At ETP4 with live balance, each rank also holds the `COPIES` busiest experts of its partner in the
  other group. For batches of up to 64 rows, `ds41_experts` gives each doubled expert to one group, so that both groups
  have equal work.

More detail: [Routed expert placement](../recipes/deepseek-v41-v100.md#routed-expert-placement).

### 3.4 The rank protocol

Rank 0 sends one *frame* for each operation (`DS41Engine.announce`). A frame is five 64-bit integers (operation, a, b,
c, d) and a list of 32-bit integers. It travels through `cuda/control_pipes.py`. Rank 0 then runs the same operation
itself. Followers run it in `DS41Engine.follow`. Both sides use `DS41Engine._run`.

| Operations | Meaning |
| --- | --- |
| `OP_ATTACH`, `OP_DETACH`, `OP_GROW` | Give a slot KV pages, take them back, add pages |
| `OP_STEP` | A prompt chunk or an ordinary decode batch |
| `OP_LAYERS` | Continue a paused prompt chunk to a later unit; a negative unit drops it |
| `OP_SNAP`, `OP_RESTORE`, `OP_DROP`, `OP_COPY` | Keep, use and drop points; copy pages to another slot |
| `OP_HSPILL`, `OP_HRESTORE`, `OP_HPERSIST` | Move points to host memory and back; write the image to disk |
| `OP_DRAFT_VERIFY_BATCH`, `OP_DRAFT_VERIFY_AHEAD` | Draft and verify one vector of streams |
| `OP_DRAFT_COMMIT_BATCH`, `OP_DRAFT_COMMIT_DEVICE` | Commit the accepted rows without a next frame |
| `OP_DRAFT_MASK`, `OP_DRAFT_COPY`, `OP_DRAFT_WINDOW` | Grammar masks, copied drafts, restart of a draft window |
| `OP_TOWER` | Image tower steps |
| `OP_EXPERT_PLACEMENT` | One phase of a placement change |
| `OP_STOP` | End of `follow` |

The codes below 32 and `OP_HPERSIST` come from `families/gemma4/sm70/ops.py`. The others are in `engine.py`. An import
check refuses two operations with the same code. The high bits of `d` in `OP_STEP` are flags (`F_SCORE`, `F_COMPACT`,
`F_AHEAD`, `F_PROMPT`, `F_SAMPLE` and others); the low bits are the unit where the step pauses.

What only rank 0 decides: which requests run, the split of prompts, the streams in a vector, the draft bypass, the end
of a reply, evictions, the time of a placement change. Followers derive nothing from time, memory or requests.

Why every rank must agree: each step contains collectives. If two ranks issue different collectives, or the same in
another order, all GPUs wait forever or add wrong numbers. For this reason:

- Startup compares the settings that change the work with one gather, and refuses a mismatch.
- KV page IDs come from one stack in `Pool` that every rank changes in the same order.
- The size of the KV pool is the smallest that fits on any rank.
- Commits of a draft vector wait until all seven followers have echoed the frame.
- A frame with a wrong length or range raises an error instead of being repaired.

### 3.5 Decode rounds, graphs and drafting

**A round.** `Decoder._round` reads the batch that is in flight, launches the next batch, delivers the tokens, and runs
one group of a prompt. Because the next batch is launched before the CPU work, the GPU has little idle time. If a prompt
arrived and no group is behind the last batch, `Decoder.round` launches the prompt's first group before the round
(`Decoder._lead`), so the prompt does not wait for one more batch. At most one group runs between two batches.

**Run-ahead.** When the GPU alone can decide every token of a batch, the next batch starts before rank 0 has read the
first one. Its token IDs come from the previous batch on the GPU (`F_AHEAD`, `Decoder._can_run_ahead`,
`FixedDraftDecoder._can_run_ahead_vector`). Rank 0 later makes the same decision on the CPU and raises an error on a
difference.

**Captured graphs.** A CUDA graph records the kernels and collectives of one fixed shape. A replay costs the CPU almost
nothing. All graphs are captured at startup, on every rank, in the same order, largest first, in one memory pool. The
server never captures while it serves. Shapes that have no graph run eagerly.

| Class | Meaning | Where |
| --- | --- | --- |
| Bucket | Number of rows of an ordinary decode batch. Unused rows go to the scratch slot | `graphs.BUCKETS` |
| Width | Number of streams in a verify vector | `engine.verify_shapes` |
| Rows, menu | Verify rows of a width. A menu holds several counts; the GPU picks one | `engine.DRAFT_ROWS` |
| Index class | Largest position that the indexer covers | `graphs.index_classes`, `verify_classes` |

A replay takes the smallest index class that covers its rows, so a short chat does not pay for the full context.

What makes a captured graph invalid:

- A new address of any buffer that it reads or writes: weights, KV pool, rings, page table, expert banks, status word.
  So code changes these *in place* and never replaces them.
- A new shape, class or collective path.
- A branch in Python on a device value. The capture records one branch only.

`SlotPages` holds the page table of all slots on the GPU. Therefore a slot can get new pages without a new capture.

**DSpark drafting.** The drafter is a small model with three stages. It reads the target's hidden state before layers
37, 38 and 39 (the *taps*) and proposes five tokens per stream.

1. `SpecShape` drafts for all streams in the vector, and the confidence head scores each draft.
2. The likeliest drafts share the verify rows (`dspark_graph.shared_rows`). With a menu, the GPU also picks the row
   count (`dspark_graph.chosen_size`). With a stream under rejection sampling it may not read the drafts it decides about
   (`stepwise_size`).
3. The target runs all verify rows in one forward. A row is the *anchor* (the last known token) or a draft.
4. The sampling rule gives the target's own token for each row. A draft is accepted if it equals this token
   (`dspark_serving.decide`, `decide_sampled`). For most sampled streams `ds41_reject` replaces this token by rejection sampling, and
   `resolve_block` reads a round's rows together. So the drafter never adds a bias to the reply. The logits of a verify
   row can differ from those of a plain row by rounding, so a near-tie can fall the other way.
5. The accepted count is committed (`Speculation.commit`, `ds41_round`), usually inside the next frame.

More rules:

- **Copied drafts.** Where a reply repeats earlier text, up to 26 more drafts come from that text (`cuda/copy_ahead.py`,
  `COPY_MATCH`, `COPY_WIDTH`, `COPY_DEPTH`).
- **Bypass.** With many requests, plain rounds are faster. `LoadAdaptiveDraftDecoder` stops drafting at
  `DRAFT_BYPASS_WIDTH` requests, and at `DRAFT_FILL_BYPASS_WIDTH` while a long prompt runs.
- **Requests that never draft.** `engine.draft_blockers` lists the reasons, for example penalties.
- **Grammars.** Rank 0 computes the masks while the forward runs. It reads the posted drafts first
  (`FixedDraftDecoder._mask`, `OP_DRAFT_MASK`).

More detail: [Rows by confidence](../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22) and
[DSpark at native context](../recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context).

### 3.6 Prompt processing

- **Chunks.** A prompt is cut into chunks of at most 8,192 rows (`engine.MAX_TOKENS`). The cuts depend on the prompt
  and on the point where it resumes, never on load (`prefix.chunk_splits`, `prefix.chunk_end`).
- **Layer groups.** A chunk pauses after some of its 80 units, and a decode round runs. `Decoder._stop` picks the stop
  from measured costs, so that running replies wait at most about `DECODE_GAP_MS` (`cuda/geometry.py`). A group that goes
  before its round leaves room for the round as measured before (`Decoder.rounds`, `FixedDraftDecoder.verifies`).
- **Turns.** `schedule.PromptTurns` picks the next prompt: the shortest rest first, with a fair share for the prompts
  that were passed over, and a small share for background requests. Up to `PAUSED_MAX` chunks can wait paused.
- **Prompt rows of layers 20-39.** A row needs the 127 rows before it in each layer. So the last layer needs 128 rows
  before a position that will be read, and each earlier layer needs 127 more. They run fewer: 640 to layer 35 and 509 in the last four
  (loss +0.0001 [-0.0000, +0.0003] nats a token). `target.prompt_rows` computes the rows,
  `Target._trim` drops the others. A chunk far before the next kept position stops after layer 20. `HALO_STEP` (rows a
  layer) and `HALO_MOST` (rows at most) set the number. Lower ones compute less and give up what rows further back had
  after layer 20. The chunk behind such a chunk says so to all ranks (`F_GAP`, `Step.gap`): its rows then leave the ring's
  rows before the first needed one out of their windows (`target.window_from`). Behind a kept state the rings are whole.
- **Points.** A *point* keeps the state at one position. `prefix.wanted_points` and `prefix.kept_splits` choose them:
  early message ends, the last message ends, one in every `POINT_ROWS` rows, and the end of the prompt.

More detail:
[Prompt rows of the decoder layers](../records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24).

### 3.7 Memory

**On the GPU.** After the weights, `DS41Engine._initialize` divides what is left:

| Part | Size rule | Notes |
| --- | --- | --- |
| Window rings | per slot and layer, 128 rows | `target.window_ring_bytes`; fixed at startup |
| Graph memory | an allowance per captured forward | `GRAPH_BYTES`, `DRAFT_GRAPH_BYTES`; startup checks the real use |
| Prompt reserve | `RESERVE`, by ETP | Temporary memory of the largest prompt chunk |
| KV pool | all the rest | Pages of 64 tokens (`BLOCK`) |

A page holds the compressed rows and index keys of all four sources for 64 positions. Kept snapshots also live in pool
pages. If a request does not fit, `PrefixOwner.place` first drops or spills kept points and then raises `NoRoom`.

**KV formats.** `--kv-dtype` selects the native format or RotorQuant (`families/deepseek_v4/__init__.py`,
`NATIVE_KV_DTYPE`, `ROTOR_KV_DTYPE`). RotorQuant rotates a row before it packs it: 4-bit codes in the pages, 8-bit codes
in the window rings. The layouts are in `kernels/kv_pack.py` and `kernels/mu_packed.py`. Bad input to a packing kernel
sets the *status* word and stops the GPU program with an error (a device trap).

**In host memory.** The *host tier* (`prefix.HostTier`, `--prefix-host-bytes`) takes points that leave the GPU and gives
them back later. The Engram table is mapped from the model file and read by the GPU over PCIe. It uses no GPU memory
except for the rows of one step.

**On disk.** With `--kv-persist-dir`, a clean shutdown writes the kept points as an *image*, and the next start restores
them (`cuda/kv_persist.py`). The image carries an identity (`DS41Engine._kv_identity`): checkpoint, KV format, KV type,
TP and ETP, context, page layout, snapshot sizes, drafter. A different identity means that the image is not used.
`target.KV_FORMAT` is part of it.

More detail: [prefix cache](../components/deepseek-v41-prefix-cache.md) and
[the sliding window's rows](../recipes/deepseek-v41-v100.md#the-sliding-windows-rows).

### 3.8 Native extensions

Kernels in `cuda/sm70/` are compiled on the machine that runs them, at the first start.

1. A wrapper's `extension()` checks the GPU, lists its sources and headers, and calls `source_cache.load_extension`.
2. `load_extension` hashes the compiler flags, the sources and the headers. It copies the files to a directory that is
   named by content below `TORCH_EXTENSIONS_DIR` (`stage_sources`).
3. `cuda/build.py` (`load`) compiles for the one GPU type and loads the module. The name holds the hash and the target.
4. A changed source or header gives a new name, so an old binary is never used by mistake. **This works only if the
   wrapper lists every header.** A header that is not listed is also missing in the staged copy, and the build fails.
5. `startup.Prebuild` builds the extensions in `startup.EXTENSIONS` in parallel at startup. An extension that is not in
   this list builds when it is first used.
6. `prepare()` must run before a graph capture, because a build cannot happen inside a capture.

Triton kernels use the wrapper in `cuda/triton_launch.py` and are compiled at first use, which `DS41Engine._warm` forces
at startup.

## 4. Invariants a change must keep

Each entry says what must stay true, where the code enforces it, and which tests guard it. Test files without a
directory are in `tests/`. GPU tests are in `tests/cuda/deepseek_v41/` (written `gpu:`) or `tests/cuda/` (written
`cuda:`). "Not enforced" means that only review protects the rule.

### 4.1 Ranks agree

- **Rule.** Every rank runs the same operations in the same order, with the same shapes. Only rank 0 decides.
- **Enforced by.** The settings gather in `DS41Engine._initialize`; the range checks in `DS41Engine._run` and
  `_check_draft_vector`; the commit echo in `DS41Engine.announce`; the operation code check at the import of
  `engine.py`. Nothing checks that a new Python branch depends only on shared data: not enforced.
- **Tests.** `test_ds41_verify_graph.py`, `test_deepseek_v41_startup.py`, `test_deepseek_v41_expert_live.py`,
  `test_deepseek_v41_expert_rebalance_wire.py`, `test_ds41_host_shared.py`.
- **In practice.** Never let a follower read a clock, free memory, a queue length or a set with an undefined order to
  choose work. If a rank must report something, gather it (`DS41Engine._gather_ints`) and let all ranks use the result.

### 4.2 A pending draft vector settles first

- **Rule.** After a verify frame, its rows are provisional. A commit must happen before any other operation touches the
  slots. A negative count skips a slot, zero rejects the whole block.
- **Enforced by.** `DS41Engine._run` refuses other operations while a vector is pending. `DS41Engine.settle_draft`
  commits first. `Speculation.commit` restores the ring rows of rejected drafts.
- **Tests.** `test_ds41_verify_graph.py`, `gpu:test_dspark_speculation.py`, `gpu:test_ds41_round.py`,
  `gpu:test_ds41_c2_commit.py`, `gpu:test_ds41_engram_commit.py`.

### 4.3 The GPU's decision equals the host's

- **Rule.** Where the GPU accepts drafts or draws tokens, rank 0 repeats the decision on the CPU. Both must be equal.
- **Enforced by.** `FixedDraftDecoder._collect_vector` compares the counts and raises an error on a difference.
- **Tests.** `test_ds41_verify_graph.py` (`test_device_acceptance_matches_the_host_rule_on_adverse_packets`),
  `test_ds41_device_sampling.py`, `test_device_sampling_interpret.py`, `cuda:test_ds41_device_sampling_cuda.py`,
  `gpu:test_ds41_round.py`.
- **In practice.** Change `cuda/sampling.py` and `cuda/device_sampling.py` together.

### 4.4 A row's result and the rows beside it

This rule is different for each part. Read the docstring of the kernel before you rely on it.

- **Promised.** Most decode kernels promise that a row does not depend on its batch. Examples are `ds41_route`,
  `ds41_query`, `ds41_gate.rows` and the drafter's kernels. Padding rows must never change a real row.
- **Not promised.** The whole DeepSeek forward is not bit-equal between a request alone and the same request in a batch.
  Different row counts take different kernels, and second copies change the order of a sum (`expert_copies.py`). See
  [Reproducibility](../api.md#reproducibility-on-deepseek-v41-cuda).
- **Other families.** Flash Next, dense Qwen and GLM promise equal bits for serial and verify rows on newer GPUs. See
  [Adding a CUDA family](../recipes/adding-a-cuda-family.md#exactness).
- **Tests.** `gpu:test_ds41_route.py`, `gpu:test_ds41_query.py`, `gpu:test_ds41_query_shared.py` (on eight GPUs: shared
  projections have the bits of a GPU's own), `gpu:test_ds41_gate_rows.py`, `gpu:test_dspark_fused.py`,
  `cuda:test_sm70_ds41_experts.py`, `cuda:test_sm70_ds41_lattice_rows.py`, `cuda:test_sm70_row_invariance.py`.
- **In practice.** If you change a kernel that promises independence, keep the promise, or change the docstring, the
  test and all callers that rely on it.

### 4.5 Buffers outlive the graphs that use them

- **Rule.** A captured graph holds raw addresses. Every buffer it uses must stay allocated, at the same address, until
  the last replay ends. Inputs are staged before the replay. Outputs are valid until the next replay of that shape.
- **Enforced by.** `Shape`, `SpecShape` and `FixedVerifyOwner` own their buffers. Live expert placement writes the banks
  and maps in place. `ExpertStartup.abort` and `DS41Engine.close` wait for the GPU before they free anything. A new
  buffer that nobody owns is not detected: not enforced.
- **Tests.** `test_ds41_verify_graph.py` (`test_captured_shape_replays_changed_live_slots_and_commits_once`),
  `test_deepseek_v41_expert_fence.py` (`test_live_placements_keep_the_captures_unless_the_combine_path_changes`), and
  the graph replay test of each kernel.
- **In practice.** A new kernel needs a test that replays a captured graph with new inputs.

### 4.6 Pages, slots and points have one owner

- **Rule.** A page belongs to one slot or one snapshot. A slot belongs to one request or one kept chain. A forward
  writes a row before anything reads it, so old data in a reused page does no harm. A point is kept only where the
  state is complete: whole window rings, compressor partials and Engram history.
- **Enforced by.** `Pool.attach` and `Pool.detach`; `PrefixOwner.place`; `SlotState`; the check of the committed
  position when a forward continues; `target.prompt_rows` and `target.window_from` for incomplete windows.
- **Tests.** `test_deepseek_v41_prefix.py`, `test_ds41_prefix_regressions.py`, `test_deepseek_v41_prompt_rows.py`,
  `test_prefix_index.py`, `test_prefix_pins.py`, `gpu:test_ds41_prefix_stream.py`, `gpu:test_window_ring.py`.
- More rules: [Exactness invariants](../components/deepseek-v41-prefix-cache.md#exactness-invariants) of the prefix cache.

### 4.7 Saved data has a version

- **Rule.** If a change alters the bytes that the same tokens produce in KV pages, rings, partials, history or
  snapshots, increase `target.KV_FORMAT`. If it alters the file layout of the image, increase `kv_persist.FORMAT`.
- **Enforced by.** `DS41Engine._kv_identity` and `Persist.find` refuse an image with another identity. Nothing detects a
  forgotten increase: not enforced. The result would be wrong replies after a restart (a conclusion from the code, not a test).
- **Tests.** `test_ds41_host_persist.py` (`test_engine_identity_carries_the_kv_writer_format`,
  `test_any_identity_mismatch_rejects_and_discards_the_image`), `gpu:test_kv_pack.py`, `gpu:test_rotor_cache.py`.
- The balance history has its own version in `expert_balance_state.py` (`test_deepseek_v41_expert_balance_state.py`).

### 4.8 Broken numbers never reach a client

- **Rule.** A kernel that finds an invalid value reports it. It does not repair it and does not continue silently.
- **Enforced by.** The RotorQuant status word and its device trap (`RotorCache.status`); the status row in each verify
  packet (`refuse_poisoned`); the NaN flag in the compact packet (`cuda/tp_rows.py`). An error in a round sets
  `PrefixOwner.broken`. Then every request fails until a restart, because the ranks may be out of step.
- **Tests.** `gpu:test_rotor_cache.py`, `gpu:test_ds41_query.py`, `test_ds41_verify_graph.py`,
  `test_deepseek_v41_startup.py` (`test_rotorquant_follower_detects_device_fault_while_its_pipe_is_idle`).

### 4.9 No wait without an end

- **Rule.** A host wait has a time limit or ends when the other process dies.
- **Enforced by.** `ControlPipes` (a time limit for each send and acknowledgment, and end-of-file when a peer dies); the
  failure pipe and the supervisor; `TICK_S` in the scheduler; `--queue-timeout-s`; `--shutdown-drain-s` and the
  launcher's grace time.
- **Limit.** A GPU that waits inside a collective has no time limit of its own. It ends when the supervisor stops the
  processes. So a rank must report its failure (`notify_failure`) and must not only raise an exception.
- **Tests.** `test_cuda_cohort.py`, `test_tp_rank_local_failure.py`, `test_cuda_scheduler_close.py`,
  `test_cuda_legacy_queue_timeout.py`, `test_deepseek_v41_expert_drain.py`.

### 4.10 Memory is planned, not discovered

- **Rule.** Startup reserves memory for the worst prompt chunk and for all captures. Serving allocates nothing that this
  plan does not know. Host queues, caches and mailboxes have a limit.
- **Enforced by.** The checks of the measured graph bytes in `DS41Engine._initialize`; `RESERVE`; `OutputMailbox`;
  `--prefix-host-bytes`. The lowest free memory is in `/stats` (`Decoder.memory_reading`).
- **Tests.** `test_deepseek_v41_prefix.py` (`test_verify_captures_are_charged_against_their_allowance`),
  `test_cuda_output_ownership.py`. The real reserve needs a run on the GPUs with the longest prompts.

### 4.11 Request text is never control text

- **Rule.** Text from a request must not become a control token, a role marker or a tool-call marker.
- **Enforced by.** `server/prompt_literals.py`, `server/prompt_origin.py` and
  `families/deepseek_v4/literal_prompts_v41.py`.
- **Tests.** `test_deepseek_v41_prompts.py`, `test_deepseek_v41_serving.py`.

## 5. Where do I change X?

- Read the docstring of the module first. It states the contract and often the measurements behind a constant.
- Test files are named as in section 4. The [testing methodology](../testing-methodology.md) says how to run them, and
  which quality and speed checks a change needs. The lists below name the tests that guard correctness.
- "Recipe" means `docs/recipes/deepseek-v41-v100.md`. Update `README.md` too when flags, defaults, support or qualified
  results change (`AGENTS.md`). Add an attempt that did not win to [experiments](experiments.md).

### 5.1 Add a kernel (DeepSeek-V4.1, V100)

1. Write `ds41_NAME.cu`, `ds41_NAME_launch.h`, `ds41_NAME.cpp` and `ds41_NAME.py` in `cuda/sm70/`. `ds41_route` is a
   good model. List every header in `extension()`. `pyproject.toml` already packages these file types.
2. State the contract in the docstring: shapes, types, row independence, who owns the buffers, use in graphs.
3. Add the module to `startup.EXTENSIONS`. Call its `prepare()` before the captures.
4. Call it from `target.py` or `dspark_graph.py`, for the row counts where it wins. Remove the path that it replaces if
   nothing uses it any more.

- **Tests:** a new `gpu:test_ds41_NAME.py` (accuracy, row independence, a graph replay, refusals);
  `test_deepseek_v41_startup.py`, `test_sm70_source_cache.py`, `test_ds41_verify_graph.py`.
- **Docs:** recipe; `THIRD_PARTY_NOTICES.md` for adopted code.

### 5.2 Change the row limit of a decode kernel

- **Files:** the constant in `target.py` (`ROUTE_MIN`, `SHARED_FORK_MIN`), in `collectives.py`
  (`HIER_MAX`, `LL_MAX`), or in the kernel's wrapper (for example `ds41_gate.MIN_ROWS`).
- **Watch:** a limit in `collectives.py` can choose NCCL instead of a mailbox. The frames of a menu must stay on the
  mailboxes (`engine.MENU_ROWS`).
- **Tests:** the kernel's GPU test on both sides of the limit; `test_ds41_verify_graph.py`,
  `gpu:test_ds41_sum_transition.py`, `gpu:test_ds41_collectives_interpret.py`.
- **Docs:** the comment at the constant (measurement, date, hardware); recipe.

### 5.3 Change draft rows, menus or the bypass

- **Files:** `engine.py`: `DRAFT_ROWS`, `DRAFT_BYPASS_WIDTH`, `DRAFT_FILL_BYPASS_WIDTH`, `COPY_DEPTH`. The variables
  `PROVIDERONE_DS41_EXPERIMENT_*` change these values without a code change; try them first.
- **Watch:** more captures need more graph memory (`draft_graph_bytes`) and leave fewer KV pages.
- **Tests:** `test_ds41_verify_graph.py`, `test_ds41_d3_cli.py`, `test_copy_ahead.py`, `test_deepseek_v41_prefix.py`.
- **Docs:** recipe, "Rows by confidence" and "Experimental DSpark at native context".

### 5.4 Change how prompts are cut, ordered or kept

| Question | Where |
| --- | --- |
| Which positions are kept? | `prefix.py`: `wanted_points`, `kept_splits`, `EARLY_POINTS`, `TAIL_POINTS`, `POINT_ROWS` |
| Where do chunks end? | `prefix.py`: `chunk_splits`, `chunk_end`; `engine.MAX_TOKENS` |
| Which rows run layers 20-39? | `target.py`: `prompt_rows`, `unit_rows`, `window_from`, `Target._trim` |
| Which prompt runs next? | `schedule.py`: `PromptTurns` and its constants |
| How long is a group? | `cuda/geometry.py`: `DECODE_GAP_MS`; `schedule.GROUP_MS`; `Decoder._stop` |
| What is evicted first? | `families/qwen4_exp/cuda/`: `prefixes.py`, `prefix_index.py`, `prefix_pins.py` |

- **Watch:** `geometry.py` and the prefix policy are shared with Flash Next and Gemma 4. Run their tests too:
  `test_flashnext_layer_groups_host.py`, `test_gemma4_sm70_split.py`, `test_prefix_index.py`, `test_prefix_pins.py`.
- **Tests:** `test_deepseek_v41_sched.py`, `test_deepseek_v41_prefix.py`, `test_deepseek_v41_prompt_rows.py`,
  `test_ds41_prefix_regressions.py`, `test_ds41_host_order.py`, `gpu:test_ds41_prefix_stream.py`.
- **Docs:** recipe, "What runs"; [prefix cache](../components/deepseek-v41-prefix-cache.md).

### 5.5 Add a field to the API

- **Files:** `server/request_options.py` (check of numbers); `cuda/server.py` (`App._prepare_impl`, `App.sampling_for`,
  `App.run`); `server/responses_translate.py` and `server/anthropic_translate.py` for the other protocols.
- **If it reaches the engine:** `Stream`, the engine's `generate`, and `draft_blockers` if drafting cannot honor it.
- **Watch:** refuse a value that the engine cannot honor. Do not ignore it silently.
- **Tests:** `test_cuda_server_errors.py`, `test_cuda_request_policy.py`, `test_openai_compliance.py`,
  `test_responses_api.py`, `test_anthropic_api.py`, `test_deepseek_v41_serving.py`.
- **Docs:** [API reference](../api.md).

### 5.6 Add a launch flag

- **Files:** `cli_args.py` (the flag), `serve_options.py` (checks before weights load), `cli.py` (passes it on), the
  family's `cuda_engine`, the engine's constructor. A default that depends on the launch: the family's
  `cuda_serve_defaults`.
- **Watch:** if the flag changes work on the GPU, add it to the settings that `DS41Engine._initialize` compares.
- **Tests:** `test_cuda_cli.py`, `test_ds41_d3_cli.py`, `test_deepseek_v41_startup.py`.
- **Docs:** `README.md`; recipe, "Launch"; the Compose files in `deploy/` if they should use the flag.

### 5.7 Change the KV format

- **Files:** `kernels/kv_pack.py`, `kernels/mu_packed.py`, `rotor_cache.py`; **always** `target.KV_FORMAT`; if a size
  changes, `target.window_ring_bytes` and `prefix.snapshot_bytes`.
- **Readers and writers in `cuda/sm70/`:** `ds41_sparse_attention`, `ds41_query`, `ds41_round`, `ds41_compress`,
  `rotorquant_q4_native`.
- **Watch:** a new server cannot restore an older image. Say so in the release notes.
- **Tests:** `gpu:test_kv_pack.py`, `gpu:test_rotor_cache.py`, `gpu:test_window_ring.py`, `gpu:test_ds41_query.py`,
  `gpu:test_sm70_ds41_sparse_attention.py`, `gpu:test_dspark_speculation.py`, `test_ds41_host_persist.py`.
- **Docs:** recipe, "The sliding window's rows"; `README.md`; [prefix cache](../components/deepseek-v41-prefix-cache.md).

### 5.8 Add a model family

- **Files:** `families/NAME/__init__.py` with `MODEL_TYPES`, `TITLE`, `MODELS` and `cuda_engine`; `families/NAME/cuda/`.
  Reuse `Scheduler`, `Stream`, `ControlPipes` and the prefix policy; do not copy them.
- **Tests:** `test_checkpoint_metadata.py`, `test_cuda_cli.py`, and new tests in `tests/cuda/`.
- **Docs:** follow [Adding a CUDA family](../recipes/adding-a-cuda-family.md); a new recipe; `families/README.md`;
  `README.md`.

### 5.9 Other tasks

- **Token rule:** `cuda/sampling.py`, `cuda/device_sampling.py`, `engine/exact_sampling.py`, `cuda/sm70/ds41_round.cu`.
  Tests: `test_ds41_device_sampling.py`, `test_device_sampling_interpret.py`, `gpu:test_ds41_round.py`.
- **Grammar and strict tools:** `engine/grammar.py`, `engine/counted.py`, `server/strict_tools.py`,
  `families/deepseek_v4/strict_tools_v41.py`. Tests: `test_strict_tools.py`, `test_counted_strings.py`,
  `test_grammar_eos_admission.py`.
- **Prompt and tool-call format of DeepSeek-V4.1:** `prompts_v41.py`, `serving_v41.py` and `literal_prompts_v41.py` in
  `families/deepseek_v4/`. Do not edit `vendor/` there; it is the publisher's encoder. A new rendering of old messages
  makes kept prefixes useless. Tests: `test_deepseek_v41_prompts.py`, `test_deepseek_v41_serving.py`,
  `test_ds41_reasoning_replay.py`.
- **Start, stop and control frames of ranks:** `tools/launch_cuda_tp.py`, `cuda/expert_launch.py`, `cuda/cohort.py`,
  `cuda/control_pipes.py`. A new operation needs a code in `engine.py`, an entry in `_OPS`, a branch in
  `DS41Engine._run` and range checks. Tests: `test_cuda_cohort.py`, `test_tp_rank_local_failure.py`,
  `test_ds41_verify_graph.py`.

## 6. Glossary

| Term | Meaning |
| --- | --- |
| Anchor | The last known token of a stream; the first row of its verify block |
| Bucket | The row count of a captured ordinary decode graph |
| Bypass | Plain rounds instead of drafted rounds, because many requests run |
| C2 partial | The compressor's half-finished row when a ratio-2 pair is not complete |
| Capture | Recording a CUDA graph at startup |
| Chunk | A part of a prompt that runs as one forward, at most 8,192 rows |
| D13 review | The review of a risky change that rule D13 in `AGENTS.md` asks for |
| DSpark | The draft model of DeepSeek-V4.1 |
| Engram | The large n-gram embedding table, kept in host memory |
| ETP | Expert tensor parallelism: how many ranks share one expert |
| Expert group (EP group) | The ranks that together own a part of the experts |
| Fence | A round that finishes all running work and starts none |
| Frame | A control message from rank 0; also one draft-and-verify forward (a verify frame) |
| Host tier | Kept points in host memory |
| Image (KV image) | Kept points written to disk for the next start |
| Index class | The largest position that a captured graph's indexer covers |
| Lane | A place for one running request; also one model on one hardware type, as in "the V100 lane" |
| Ladder | The points that a conversation keeps at growing distances from its end, when others are thinned out |
| Layer group | The units of a chunk that run between two decode rounds |
| Mailbox | Shared GPU memory over NVLink for small sums; not the `OutputMailbox` of a request |
| Menu | Several verify row counts for one width; the GPU picks one each round |
| mHC, HC | Hyper-connections: four parallel residual streams that are mixed between units |
| Page | 64 token positions of KV in the pool |
| Pin | Protection of a conversation's points for a time; also page-locked host memory |
| Planes | A weight layout that stores equal bit fields together |
| Point, snapshot | Kept state at one position of a prompt or reply: rings, partials and history |
| Poison | A mark that a frame computed an invalid number, so nothing of it is published |
| Ring | The last 128 positions of a layer's window, stored by position modulo 128 |
| RotorQuant | A KV format that rotates a row before it packs it |
| Round | One turn of the decoder: one step for all running streams, and one prompt group |
| Run-ahead | Starting a round before the host has read the round before |
| Scratch slot | The last slot. Padding rows use it, and nothing reads it |
| Second copies | Busy experts that both expert groups hold |
| Slot | The state of one running or kept conversation on the GPU |
| Spill | Moving a kept point from the GPU to host memory |
| Tap | The hidden states before layers 37, 38 and 39 that the drafter reads |
| Unit | Half a layer, attention or experts; the smallest step at which a chunk can pause |
| Vector | The streams that one verify frame serves |
| Verify rows | The anchors and drafts that one frame checks |
| Width | The number of streams in a vector |
| Window | The last 128 positions that every layer reads; the drafter has its own window |
