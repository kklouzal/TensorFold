# ProviderOne on eight V100 GPUs

How to build and start the three servers that run on eight V100-SXM2 GPUs with 32 GB each. One of them uses all eight GPUs, so only one
runs at a time.

| Model | State | Start here |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | current work, in daily use | [`ds41/`](ds41/README.md): scripts to build, start and replace the server |
| Qwen3.8 Flash Next (checkpoint "SC117") | paused since November 2026 | [below](#qwen38-flash-next) |
| Gemma 4 26B-A4B | paused here since 2026-12-20; a [GB10](../gb10/README.md) serves it | [below](#gemma-4-26b-a4b-on-the-same-eight-v100s) |

| To build | Read |
| --- | --- |
| an application image on an existing base (what a code change needs) | [`ds41/build.sh`](ds41/README.md#start-it), or [application wheel updates](source-foundation.md#whole-application-wheel-updates) |
| the base image: CUDA, PyTorch, NCCL and Triton from sources | [source foundation](source-foundation.md) |
| the layer that decodes images and video | [media foundation](media-foundation.md) |
| (background) why the runtime is CPython 3.15 | [Python 3.15 runtime](python315-runtime.md) |

**Flash Next, on this page**

- Start: [production launch](#production-launch-compose-default), [NUMA plan](#gpu-local-cpu-and-host-memory-placement),
  [requests and queue](#requests-queue-and-reply-memory), [host prefix tier](#host-prefix-tier), [measured](#measured)
- Settings: [KV format and streams](#personal-concurrency-ceilings), [full windows](#equal-full-context-windows),
  [prompt pieces](#prefill-rows-prompt-piece-size), [drafter](#select-the-drafter),
  [queue limits](#explicit-endpoint-and-queue-policy), [retention and stored conversations](#retention-and-logical-api-storage),
  [caches](#tritonv100-compatibility-and-persistent-caches)
- Other launches: [reference launch](#the-reference-launch), [without Compose](#serve-the-original-checkpoint),
  [signed Q4 formats](#rotorquant-q4-validation), [indexer history in host memory](#numa-local-indexer-archive)
- Checks: [one loaded session](#one-loaded-session-correctness), [long supplied prompts](#supplied-long-correctness)

Records: [qualification of October and November 2026](history/sc117-qualification-2026-10.md), with the images, candidates and gates of
that time; [qualification note](../../docs/records/v100-flashnext-validation.md);
[adaptive validation](../../docs/records/v100-adaptive-validation.md).

## Qwen3.8 Flash Next

What the model needs and what each flag does: [recipe](../../docs/recipes/qwen3.8-flash-next.md). This part is about the deployment.

### Production launch (Compose default)

1. Get an image. The Compose file uses `providerone-v100:verified`, or the one in `PROVIDERONE_V100_IMAGE`.
2. Make the [NUMA plan and the seccomp profile](#gpu-local-cpu-and-host-memory-placement) once for this host and image. They set
   `P1_GPU_UUIDS`, `P1_NUMA_PLAN`, `P1_NUMA_PLAN_SHA256`, `P1_NUMA_CPUSET` and `P1_NUMA_SECCOMP`, which the Compose file requires.
3. Stop any other server on the GPUs.
4. Start it. `MODEL_ROOT` is the host's model folder, mounted read-only as `/models`; `GGUF_FILE` is the first shard as the container
   sees it. All shards must be there. The drafter is `/models/mtp-stock` unless `DRAFTER_DIRECTORY` says otherwise.

```bash
MODEL_ROOT=/path/to/models GGUF_FILE=/models/Flash-Next-00001-of-00004.gguf \
  docker compose -f deploy/v100/compose.yaml up -d
```

The server listens on `127.0.0.1:8000` (`P1_BIND_ADDRESS`, `P1_PORT`). Without other settings this selects:

- **Experts:** the native TP8/ETP4 path. The parent process is `tools/v100_owned_qualification.py` instead of `launch_cuda_tp.py`, with
  `--expert-tensor-parallel-size 4`, `--grouped-gate-up-rows 4` and `--execution-rows` = streams x (MTP depth + 1).
- **Graphs:** 227 exact graphs, all captured during startup. Their list comes from the tracked packet
  `execution-profiles/sc117-tp8etp4-mtp4-p32.preparation.json` (`-p24` for INT8). At every container start
  `tools/v100_execution_manifest.py` makes the manifest from it, in about 2 s, reading only file headers. It lies in a tmpfs; nothing
  prepared is kept on disk.
- **KV:** RotorQuant Q4 `rotorquant-iso64-norm4-h64` (136 bytes for a K or V head of 256 values, half of INT8), 32 complete windows of
  262,144 tokens.
- **Drafting:** the stock MTP head, depth 4, confidence 0.7.
- **Requests:** 32 running and 32 waiting, 65 HTTP connections, 603,981,568 bytes of waiting input, 900 s in the queue.
- **Prompts:** pieces of 1,024 rows. `PROVIDERONE_PRIVATE_SM70_GROUPED_DOWN=grouped-v1` and `P1_SMALL_GATHER_BYTES=262144` are set for
  you.

Each of the 32 windows keeps its finished conversation until the slot is needed, so a repeated or longer prompt uses its cached prefix.

The production launch refuses, before Python starts: a drafter other than MTP, indexer history in host memory, an ETP other than 4, and
a KV format without a [personal profile](#personal-concurrency-ceilings). A stream count other than 24 or 32 needs its own packet in
`P1_EXECUTION_PREPARATION`. For those settings use the [reference launch](#the-reference-launch).

Compose variables: `P1_CONTEXT`, `P1_PARALLEL`, `P1_KV_FULL_WINDOWS`, `P1_KV_DTYPE`, `P1_DRAFT_METHOD`, `P1_DRAFTS`,
`P1_DRAFT_CONFIDENCE`, `P1_MODEL_NAME`, `P1_CACHE_VOLUME`, `P1_THINKING`, `P1_PREFILL_ROWS`, `P1_PREFIX_HOST_BYTES` and the queue
limits below. Numbers limit the automatic capacity; they do not force an allocation.

### GPU-local CPU and host-memory placement

Each rank must run on the CPUs and in the memory next to its GPU. A sealed plan says which these are, and a seccomp profile allows the
memory policy, which Docker's default profile blocks. The container needs neither `SYS_NICE` nor privileges.

Give **full GPU UUIDs in rank order**, never numbers: CUDA and NVML may count the GPUs differently. The planner reads NVIDIA's UUID and
PCI list, the NUMA nodes and the container's limits, and gives each GPU its own physical cores with their hyperthreads. It fails if a
GPU has no usable cores on its node; it does not fall back to node 0.

```bash
export P1_IMAGE=providerone-v100:verified
export P1_GPU_UUIDS=GPU-full-uuid-0,GPU-full-uuid-1,GPU-full-uuid-2,GPU-full-uuid-3,GPU-full-uuid-4,GPU-full-uuid-5,GPU-full-uuid-6,GPU-full-uuid-7
export P1_NUMA_DIRECTORY=/absolute/new/numa-inputs
mkdir -p "$P1_NUMA_DIRECTORY"
# CPU-only metadata: no Torch, CUDA initialization or model allocation.
docker run --rm --runtime runc --network none --user 1000:1000 \
  -e NVIDIA_VISIBLE_DEVICES=void --entrypoint /opt/venv/bin/python \
  -v "$P1_NUMA_DIRECTORY:/numa:rw" "$P1_IMAGE" \
  -m providerone.cuda.rank_placement plan --gpus "$P1_GPU_UUIDS" --output /numa/plan.json
```

It prints a SHA256 and the CPUs and memory nodes in use. Set `P1_NUMA_PLAN_SHA256`, `P1_NUMA_CPUSET` and `P1_NUMA_MEMSET` to them
(Docker's list syntax, for example `0-63` and `0,1`), and `P1_NUMA_PLAN` to the absolute path of `plan.json` on the host.

Then make the seccomp profile from this host's Docker default, with the image that will run:

```bash
docker run -d --name p1-numa-default --network none --user 1000:1000 \
  --entrypoint /bin/sleep "$P1_IMAGE" 300
sudo python3 tools/generate_numa_seccomp.py --container p1-numa-default \
  --purpose worker --output-directory "$P1_NUMA_DIRECTORY/seccomp"
docker rm -f p1-numa-default
export P1_NUMA_SECCOMP="$P1_NUMA_DIRECTORY/seccomp/seccomp.json"
```

`--purpose worker` allows what the [indexer archive](#numa-local-indexer-archive) needs and one thing more: `set_mempolicy` with
`MPOL_BIND|MPOL_F_STATIC_NODES` (32770). Without `--purpose` you get the archive's profile, which is not enough here.

Make both again after a change of the GPUs or their order, the topology, the CPU or memory limits, the image or the security policy.

What the launcher does with them: it binds CPUs and memory policy before each worker starts. After CUDA is up, and again before the
server takes requests, each worker checks its GPU's UUID, the memory policy, its own and pinned pages and the CPUs of all its threads.
The receipts go to a new folder in the cache volume at every start (`PROVIDERONE_NUMA_RECEIPT_DIR`). `NCCL_IGNORE_CPU_AFFINITY=0` is
required: NCCL may narrow the CPUs, never widen them. Compose has no field for the memory nodes of a container, so startup checks the
inherited ones; `docker run` can set them with `--cpuset-mems`.

### Requests, queue and reply memory

- `P1_MAX_PENDING_REQUESTS` (64) counts running and waiting requests, `P1_MAX_HTTP_CONNECTIONS` (65) the sockets. Waiting input is
  limited to 64 x 9,437,212 bytes. Only a full queue returns HTTP 503; a request waits at most `P1_QUEUE_TIMEOUT_S` (900).
- Thinking is on. `P1_THINKING=off` starts the server with `--no-thinking`; a request can still set
  `chat_template_kwargs.enable_thinking`.
- **Host memory of replies grows with them.** A request first pays for its prompt plus 4,096 reply tokens and 64 KiB of decoded text.
  The server pays more, by half again, before a reply gets there. If there is no room, the growth waits up to `P1_QUEUE_TIMEOUT_S`;
  then that request alone ends with `server_is_overloaded` (an error event and `[DONE]` on a stream, never a cut reply that looks
  complete).
- One thinking request starts at about 0.5 GB and grows by about 16 KB for each token of prompt and reply and about 4 KB for each
  generated token of text. A full 262,144-token sequence holds about 5.5 GB.

Tried: 32 thinking requests at once (4,000-token prompts, 1,024-token replies) all decoded together with Q4; with INT8 at 24 streams 24
ran and 8 waited. 48 at once were all served, 16 of them from the queue. With thinking off, 64 at once were all admitted (last first
token after 51 s), and the 65th to 72nd got 503 "request capacity reached".

### Host prefix tier

Prompt points that the GPU cache drops are kept in pinned host memory and copied back when a prompt needs them. `P1_PREFIX_HOST_BYTES`:
empty means the server's default (on; 64 GiB over the eight ranks, at most a quarter of the available memory), `0` turns it off, any
other number is the size. If the default size cannot be pinned, the server starts without the tier.

| Case (Q4, a 4,883-token greedy prompt that 24 longer prompts pushed out) | First token |
| --- | --- |
| from host memory | 0.059-0.075 s, reply identical to the cold one |
| computed again, tier off | 1.82 s |
| still in GPU memory | 0.027-0.032 s |

- **Cost.** With only unique prompts every eviction writes and nothing is read back: 64 GiB cost 0.9% of prefill and 1.9% of decode
  speed (trimmed geometric means over two pairs, 2026-11-20). Set `P1_PREFIX_HOST_BYTES=0` for such traffic.
- **Memory.** The tier takes its size from the memory for replies above: at Q4 with 32 streams about 269 GB remain with the tier off,
  234.7 GB with 32 GiB and 199.8 GB with 64 GiB. All 32 sessions can still reach the full window (about 176 GB). A 4,883-token point
  takes about 36 MB on each rank, so 64 GiB hold about 220 of them.
- **Watch it** in `/stats`: `prefix_cache.host` and `host_payload`.
- **Keep it over a restart:** add `--kv-persist-dir /kv`, with a folder of mode 0700 that the server's user owns bound to `/kv`, one
  for each deployment ([recipe](../../docs/recipes/qwen3.8-flash-next.md#serving)). The write takes up to 132 s for the default tier,
  on top of the drain: raise `stop_grace_period` in the Compose file from 160s to 203s. The first restart on the V100s threw every saved chat
  away; the cause is fixed, but that was tested on the CPU only.

### Measured

Eight V100s, 150 W limit each, SC117 IQ3_S with the shared Q8_0 MTP head, this Compose service run without a NUMA plan (the file
requires one now); image 4b2661d8 with the source of that day on top:

| Measure | Result |
| --- | --- |
| Startup to ready (manifest + load + 227 graphs) | 203 s cold; 111 s with warm caches; graph capture 53.4 s, 5,354 of 7,638 MiB graph headroom |
| Windows | 32 resident full 262,144-token windows (administrator ceiling; memory admits more) |
| C1, 2,014-token prompt | TTFT 0.70 s, prefill 2,895 tokens/s, decode 104 tokens/s |
| C1, 6,014-token prompt | TTFT 2.10 s, prefill 2,866 tokens/s, decode 131 tokens/s |
| Same 6,014-token prompt again (prefix reuse) | TTFT 0.054 s |
| C32, 32 x 2,014-token prompts at once, thinking off | all 32 admitted, last TTFT 27.2 s, aggregate prefill 2,373 / decode 702 tokens/s (12.5 per stream) |
| Serving matrix (thinking off), C1 4K / 16K | prefill 2,801 / 2,768 tokens/s, decode median 87.2 / 87.8 |
| Serving matrix, C32 4K / 16K | prefill 2,475 / 2,633 tokens/s, decode median 11.70 / 11.66 (fastbench rq4: 2,477 / 2,637, 11.81 / 11.48) |
| golden_long (10 cases, 336-6,190 tokens) | cold == repeat on all 10, full-prompt cache hits |
| golden-vg2 (short greedy prompts) | differs from the INT8 reference on 4 of 6 prompts (Q4 KV loses precision) |

"C32" means 32 requests at once, "TTFT" the time to the first token.

### Personal concurrency ceilings

`personal_profile.sh` holds the settings of the three KV formats that the production launch accepts. The stream counts are limits
chosen for memory headroom, not proof that a count is qualified; the engine can still choose fewer or refuse.

| KV format | Most streams, each with a full window | Requests / connections / waiting input at 262,144 tokens, MTP depth 4 |
| --- | --- | --- |
| `rotorquant-iso64-norm4-h64` (default) | 32 | 64 / 65 / 603981568 bytes |
| `rotorquant-iso4-sm70-v1` (earlier Q4) | 32 | 64 / 65 / 603981568 bytes |
| `int8` | 24 | 48 / 49 / 452986176 bytes |

Two example files hold complete sets; the Q4 one spells out the default. Set the model paths and the NUMA variables separately:

```bash
docker compose --env-file deploy/v100/personal-q8.env.example -f deploy/v100/compose.yaml config
docker compose --env-file deploy/v100/personal-q8.env.example -f deploy/v100/compose.yaml up -d
```

- `P1_PARALLEL` and `P1_KV_FULL_WINDOWS` that are missing or `auto` become the limit; lower numbers stay; higher ones fail before the
  model loads. The smaller of the two numbers
  counts.
- Requests default to twice the streams and cannot be more than twice the limit. Connections default to one more, for a monitor.
- The waiting-input limit is filled in only for this checkpoint at 262,144 tokens, MTP depth 4 and GPU history. For anything else set
  `P1_MAX_WAITING_INPUT_BYTES` yourself.
- `int8` is an INT8 format with groups of 32 (H32), not FP8.

### Equal full context windows

`--parallel auto --kv-full-windows auto` finds how many streams get a complete window each, on 1, 2, 4 or 8 GPUs with GPU history; a
number is a limit. Every stream allocates the whole window for prompt and reply, the drafter's KV included, and keeps it. 4 GiB of each
GPU stay free, plus 2 GiB of workspace; graphs cannot take them. The count need not be even or a power of two. Compose uses `auto` for
both with KV formats that have no personal profile.

### Prefill rows (prompt-piece size)

`P1_PREFILL_ROWS=N` in Compose, `PROVIDERONE_PREFILL_ROWS=N` in the environment or `providerone serve --prefill-rows N` (which wins) set
how many tokens of a prompt run in one pass: 256 to 16,384. The default for Flash Next on V100 is 1,024; before 2026-11-18 it was
2,048.

Larger pieces make prompts faster and running replies slower. Measured before 2026-11-20, when replies waited for a whole piece; now
they wait for about one group of layers (160 ms target with its decode round). SC117, 8x V100 TP8/ETP4, MTP depth 4, INT8 KV, 24
streams, greedy, 4K and 16K prompts at 1, 8, 16 and 24 requests, 2,048 against 1,024 rows:

- prefill +10%;
- time to first token 10–25% lower;
- total output tokens per second over each cell +4–8%;
- per-stream decode about 5% slower at 8 requests and more, worst cell −12%.

4,096 rows matched 2,048 on prefill with more decode loss. Choose 2,048 when prompts and first tokens matter more than the speed of
single replies. 256 rows make startup shorter for development without graphs
([pilot](history/sc117-qualification-2026-10.md#prefill-rows-the-256-row-pilot)).

### Select the drafter

`--draft-method auto|mtp|dspark` chooses the drafter, `--drafter` its folder, `--mtp-drafts` the depth for both kinds (Flash Next: 4),
and `--no-drafts` turns drafting off. `auto` looks at the checkpoint; an explicit method refuses a checkpoint of the other kind before
the target loads.

DSpark needs the [reference launch](#the-reference-launch). In Compose:

```dotenv
P1_V100_LAUNCH=reference
P1_DRAFT_METHOD=dspark
DRAFTER_DIRECTORY=/models/dspark-checkpoint
P1_DRAFTS=3
P1_DRAFT_CONFIDENCE=0
```

`DRAFTER_DIRECTORY` replaces the older `MTP_DIRECTORY`; both are folders inside the model mount. The target's sampler decides every
token, whatever the drafter proposes. Speed and open numerical checks:
[validation note](../../docs/records/v100-flashnext-validation.md).

**MTP files.** The loader takes a folder with a floating-point checkpoint, or a GGUF companion that shares the target's embedding and
head. For comparisons with an unquantized head, `tools/v100_mtp_prepare.py` copies only the `mtp.*` tensors of the original model:

```bash
PYTHONPATH=src python tools/v100_mtp_prepare.py \
  --repository Qwen/Qwen3.8-Flash-Next \
  --revision de4b8e4d43b917e7706784d8bb445c9af86a3540 \
  --out /models/mtp-stock-bf16
```

`--source-dir /models/original` reads a local checkpoint instead. The tool writes checksums and goes on where it stopped. The result
has 31 tensors and 5,214,301,696 bytes; it needs up to twice that while it works. `/stats` `capacity_plan.mtp_import` shows how a head
was read.

### Explicit endpoint and queue policy

These options apply to TP8 with GPU history and the target alone, MTP or DFlash. DSpark keeps the older admission and refuses the
options that belong to the queue.

| Option | Meaning |
| --- | --- |
| `--max-pending-requests`, `--max-http-connections` | the most unfinished requests and open sockets; required |
| `--max-waiting-input-bytes` | input that waits or is reserved, in bytes; required |
| `--max-pending-requests-per-principal` | the most unfinished requests of one API key |
| `--max-waiting-input-bytes-per-principal` | input bytes of one API key |
| `--output-queue-tokens` | tokens of one reply that wait for a slow client. Without it, a whole reply may |
| `--queue-timeout-s` | the longest wait. Without it there is no limit |

They are set at startup only, and are part of a prepared [serving profile](../../docs/serving-profiles.md)'s identity.

### Retention and logical API storage

Without these options a request leaves nothing behind but its cached prefix.

**Retained sessions.** `--retention-tier gpu` needs the first two options below, `--retention-tier ram` all six. None has a default.

| Option | Meaning |
| --- | --- |
| `--retained-sessions` | how many sessions are kept |
| `--retention-lifetime-s` | how long one lives, however often it is used |
| `--retention-ram-bytes` | host memory for all ranks together |
| `--retention-chunk-bytes` | the largest piece of a copy |
| `--retention-progress-bytes` | host memory for copies in flight, all ranks together |
| `--retention-overlap-bytes` | extra GPU memory of each rank while it copies; 0 copies one after another |

Sessions, host memory, GPU slots and waiting requests are separate limits. Retained state does not survive a crash. Structured output
is refused together with the host tier.

**Stored conversations.** `--api-record-store` and `--api-record-limits` belong together and need `--max-http-connections`. They keep
the JSON of the Responses and Conversations APIs. The limits file must hold the whole `providerone.api-record-limits` schema. Mount the
database folder read-write, for the server's user only, and the limits file read-only. [API reference](../../docs/api.md).

### Triton/V100 compatibility and persistent caches

The images hold Triton 3.2, which still compiles for the V100 ([source foundation](source-foundation.md#what-is-in-it)). The first
images used Triton 3.8, which no longer lists the V100, with a few checked kernels
([record](history/sc117-qualification-2026-10.md#triton-38-in-the-first-images)).

Compiled kernels live in the volume `providerone-v100-cache`, mounted at `/cache`:

| Folder | Holds |
| --- | --- |
| `/cache/triton` (`TRITON_CACHE_DIR`) | Triton's compiled kernels |
| `/cache/volta-sm70-source-<identity>` (`TORCH_EXTENSIONS_DIR` of the image) | the CUDA extensions, with their source and headers |
| `/cache/gguf_assets` | tokenizer and configuration, rebuilt from the GGUF file |

- Keep the volume. `docker compose down --volumes` deletes it, and the next start compiles everything again.
- Keep the folders whole, not only the binaries. The server's user must be able to write there. Do not clear them while a server runs.
- The image names a Triton folder with its own identity. The Compose file replaces it with `/cache/triton`; add
  `-f deploy/v100/compose.source-sdk.yaml` to use the image's.

### The reference launch

`P1_V100_LAUNCH=reference` runs the ordinary launcher with Torch reference experts and family operations. Use it for teacher and
qualification tools, FP16 KV, DSpark, indexer history in host memory, and KV formats or stream counts without a profile. Its prompts
are orders of magnitude slower: with FP16 KV and a context of 8,192, a 2,014-token prompt took 266 s to its first token (7.6 prompt
tokens/s, 3.0 decode tokens/s).

`P1_EXPERT_TENSOR_PARALLEL_SIZE` may be 8, 4 or 2 here; empty leaves the choice to the server. KV formats without a personal profile
need `P1_MAX_PENDING_REQUESTS` and `P1_MAX_HTTP_CONNECTIONS`, and default to a context of 8,192 tokens.

<a id="serve-the-original-checkpoint"></a>

#### Without Compose

The same reference path as one `docker run`, with a small context and without drafts, to see that a checkpoint loads. It also shows how
to set the memory nodes, which Compose cannot.

```bash
: "${P1_MAX_PENDING_REQUESTS:?Set a positive finite unfinished-request limit}"
: "${P1_MAX_HTTP_CONNECTIONS:?Set a positive finite HTTP connection limit}"
: "${P1_NUMA_PLAN:?Generate the sealed target-image plan first}"
: "${P1_NUMA_PLAN_SHA256:?Set the sealed plan hash}"
: "${P1_NUMA_CPUSET:?Set the plan CPU union}"
: "${P1_NUMA_MEMSET:?Set the plan memory-node union}"
: "${P1_NUMA_SECCOMP:?Generate the worker-purpose policy first}"
P1_NUMA_RECEIPTS=$(mktemp -d /absolute/writable/numa-receipts.XXXXXXXX)
docker run -d --name providerone-flash-next --gpus all --ipc host \
  --cpuset-cpus "$P1_NUMA_CPUSET" --cpuset-mems "$P1_NUMA_MEMSET" \
  --security-opt "seccomp=$P1_NUMA_SECCOMP" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 --ulimit core=0 \
  -p 127.0.0.1:8000:8000 \
  -e PYTHONUNBUFFERED=1 -e PROVIDERONE_NO_UPDATE_CHECK=1 \
  -e P1_GGUF_ASSETS_DIR=/cache/gguf_assets -e NCCL_IGNORE_CPU_AFFINITY=0 \
  -e PROVIDERONE_NUMA_RECEIPT_DIR=/numa-receipts \
  -v "$P1_NUMA_RECEIPTS:/numa-receipts:rw" \
  -v "$P1_NUMA_PLAN:/run/providerone-v100/numa/plan.json:ro" \
  -v providerone-v100-cache:/cache -v /path/to/models:/models:ro \
  "$P1_IMAGE" /src/tools/launch_cuda_tp.py --gpus "$P1_GPU_UUIDS" \
  --numa-plan /run/providerone-v100/numa/plan.json --numa-plan-sha256 "$P1_NUMA_PLAN_SHA256" -- \
  /models/Flash-Next-00001-of-00004.gguf --backend cuda \
  --host 0.0.0.0 --port 8000 --name flash-next \
  --max-pending-requests "$P1_MAX_PENDING_REQUESTS" \
  --max-http-connections "$P1_MAX_HTTP_CONNECTIONS" \
  --context 4096 --parallel 1 --no-drafts --kv-dtype fp16 --no-update-check
```

`launch_cuda_tp.py` starts one process for each GPU and stops all of them if one fails. Rank 0 serves HTTP. Set an API key before you
publish the port beyond the loopback address. The weights of this checkpoint take about 12.59 GiB on each GPU, before KV and workspace.
With `--drafter /models/mtp-stock --mtp-drafts 2` in place of `--no-drafts` it drafts.

### RotorQuant Q4 validation

Two older Q4 formats have no personal profile and were replaced by the default one: `rotorquant-signed128-4`, and
`rotorquant-signed64-norm4`, which keeps norms. They work for both sides (`--kv-dtype`) or mixed with FP16 and INT8 (`--kv-key-dtype`,
`--kv-value-dtype`). They do not reuse prompt prefixes: a repeated prompt is computed again. The setup that was tested:

```bash
export P1_V100_LAUNCH=reference
export P1_SM70_PROFILE=optimized P1_KV_DTYPE=rotorquant-signed128-4
export P1_CONTEXT=262144 P1_PARALLEL=4 P1_KV_FULL_WINDOWS=4
export P1_MAX_PENDING_REQUESTS=8 P1_MAX_HTTP_CONNECTIONS=9
export P1_DRAFT_METHOD=mtp DRAFTER_DIRECTORY=/models/mtp-stock
export P1_DRAFTS=3 P1_DRAFT_CONFIDENCE=0
docker compose -f deploy/v100/compose.yaml up -d
```

The live check compares the server with fresh replies in the same format:

```bash
python tools/v100_rotorquant_live.py --url http://127.0.0.1:8000 \
  --cases-dir /path/to/frozen-request-data --output-dir /path/to/new-results \
  --parallel 4 --tokens 128 --context 262144 \
  --kv-dtype rotorquant-signed128-4 --prefix-reuse cold
```

Its CPU tests, inside an image (they need the tool sources in `/src`):

```bash
docker run --rm -e PYTHONPATH=/src providerone-v100:verified -m pytest \
  -c /verification/pytest.ini -q /src/tests/test_v100_rotorquant_quality.py \
  /src/tests/test_v100_rotorquant_live.py
```

Results: [quality and speed of the signed formats](history/sc117-qualification-2026-10.md#signed-q4-formats-live-checks).

### NUMA-local indexer archive

`--indexer-history ram` keeps the raw history of the attention index in host memory (lossless FP16) and only a ring of it on the GPU.
The default is `gpu`. Attention KV and pooled index keys stay on the GPU either way. It works with every KV format and drafter, but not
with the production launch. What was tested: [record](history/sc117-qualification-2026-10.md#indexer-archive-live-checks).

Each rank keeps its archive in the memory of its GPU's NUMA node, checks every page, and copies with that node's CPUs. If the host
cannot do that, startup fails. The `worker` seccomp profile [above](#gpu-local-cpu-and-host-memory-placement) allows what it needs. A
server that uses only the archive, without a NUMA plan, can do with the smaller default profile of `tools/generate_numa_seccomp.py`.

```bash
export P1_V100_LAUNCH=reference
export P1_INDEXER_HISTORY=ram
export P1_PARALLEL=4 P1_KV_FULL_WINDOWS=4       # explicit numbers are required
docker compose -f deploy/v100/compose.yaml up -d
```

For a direct run add `--indexer-history ram` to the ProviderOne command. Startup shows the archive and its pinned buffers apart from the
GPU's caches. Less history on the GPU does not mean that more full windows fit: check the capacity that startup reports.

### One-loaded-session correctness

A short check against a server that already runs. It starts, stops and changes nothing.

```bash
python tools/v100_adaptive_exercise.py --url http://127.0.0.1:8000 \
  --out /path/to/new-correctness-output --scenarios correctness --cycles 1 \
  --response-mib 1 --sse-line-kib 64 --timeout 300 --operation-timeout 300
```

- **What it asks:** seven cases: arithmetic, ordered updates, strict integer JSON, string filtering, a real assistant history, and
  finding a marker among 32 distractor lines. 15 requests, one after another, at temperature 0 with 64 reply tokens each, with and
  without MTP, streamed and not.
- **What must hold:** token ids, messages and stop reasons agree between the modes. Text may differ from the expected answer only in
  white space around it, JSON not at all. Runs without drafts must show no cached tokens and no draft work; runs with MTP must have
  proposed tokens.
- **What you get:** every raw exchange and the server's own identity, in a new folder for each run. Write down image, process and NUMA
  plan yourself.
- **What it does not show:** general quality, full context or speed.

A wrong answer is recorded and the run goes on; a transport or server failure stops it. `--timeout` is for one read of a socket, not
for the whole call.

### Supplied-long correctness

The same tool with your own long prompts, as many as the server has streams (`C`):

- `--scenarios supplied-long --cycles 1`, with `C` pairs of `--request NAME=JSON_FILE` and `--oracle NAME=JSON_FILE`. An oracle file
  holds only `{"expected_text": "..."}` or a flat `expected_json` object of integers.
- All requests must be greedy with the same reply length R, and each prompt must have L − R tokens, L being the server's context. The
  report shows prompt length, R and L.
- It sends 3C requests: each prompt cold without and with MTP, one after another, then all C at once, streamed. The streamed replies
  must equal the first ones. It also needs C tokenizer calls and one more connection than C, for polling.
- Set `--timeout`, `--operation-timeout`, `--poll-timeout`, `--max-calls` and the response limits for the work: at 27 streams it is 81
  requests.
- It **always ends with exit code 2** ("Unsupported") for one point: the server does not publish the state of all streams under one
  lock, so the tool cannot prove that all C were active at the same moment. The other results stand on their own.

## Gemma 4 26B-A4B on the same eight V100s

[compose.gemma4.yaml](compose.gemma4.yaml) serves the AEON compressed-tensors NVFP4 Gemma 4 26B-A4B with the z-lab DFlash drafter. The
recipe explains the design, memory use and measurements: [Gemma 4 on eight V100s](../../docs/recipes/gemma-4.md#eight-v100s-tp8etp4),
[concurrent serving](../../docs/records/gemma4-sm70-concurrency.md).

It needs all eight GPUs, so stop any other server first. It needs no NUMA plan.

```sh
sudo sysctl vm.compact_memory=1    # once, after any previous container has exited
GEMMA4_MODEL_PATH=/models/.../AEON-7--Gemma-4-26B-A4B-it-Uncensored-NVFP4/snapshots/<rev> \
GEMMA4_DRAFTER_PATH=/models/.../z-lab--gemma-4-26B-A4B-it-DFlash/snapshots/<rev> \
GEMMA4_TEMPLATE=/path/to/chat-template.jinja docker compose -f deploy/v100/compose.gemma4.yaml up -d
```

What it selects, and how to change it:

| Setting | Value | Variable |
| --- | --- | --- |
| streams | 8; more requests wait, at most 900 s, then get HTTP 503 | `GEMMA4_PARALLEL`, `GEMMA4_QUEUE_TIMEOUT_S` |
| context | 262,144 tokens, the model's own | `GEMMA4_CONTEXT` |
| KV format | RotorQuant Q8 (`rotorquant8-norm`); `bf16` selects FP16 | `GEMMA4_KV_DTYPE` |
| drafter | INT8 copies, up to 6 draft rows | `GEMMA4_DRAFT_ROWS` |
| address | | `GEMMA4_BIND_ADDRESS`, `GEMMA4_PORT` |
| thinking, prompt-prefix reuse | on | |
| host prefix tier | 64 GiB over the ranks, at most a quarter of the available memory; `--prefix-host-bytes 0` in the command turns it off | |

- Every rank starts through [gemma4_tp_harness.py](gemma4_tp_harness.py), which adds `/v1/tokenize` and the model metadata that the
  Harness client reads.
- The host tier is pinned at startup. With the [host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100) of this
  machine, compact memory once just before each start, as above.
- `--kv-persist-dir /kv`, with a folder of mode 0700 that the server's user owns bound to `/kv`, keeps conversations over a restart.
  The Compose file already waits long enough for the write (`stop_grace_period: 203s`). Tested on the V100s on 2026-12-09: replies after
  the restart were identical ([history](../../docs/records/performance-history.md#gemma-4-prompts-and-features-shared-by-the-v100-lanes)).
