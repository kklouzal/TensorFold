# DeepSeek-V4.1-Flash on eight V100s (TP8)

How ProviderOne runs DeepSeek-V4.1-Flash on eight V100 (SM70) GPUs with 32 GB each: how to start it, how the model lies on the GPUs,
how requests are served, and what a change must pass. The page describes release `9fcee292` of 2026-12-25.

| You want to | Read |
| --- | --- |
| build the image and start the server | [scripts and settings](../../deploy/v100/ds41/README.md) |
| send requests | [API](../api.md) |
| change the code | [architecture](../development/architecture.md), [testing](../testing-methodology.md), [releasing](../development/releasing.md) |
| see what was measured at each step, and when | [diary](../records/deepseek-v41-v100-diary.md) |
| know whether an idea was tried | [experiments](../development/experiments.md) |

**On this page**

1. [Where things stand](#where-things-stand)
2. [Launch](#launch): [flags](#flags), [host and container](#host-and-container), [startup](#startup),
   [streams and the shared pool](#streams-and-the-shared-pool), [drafting](#drafting-with-dspark),
   [compact 128K profile](#the-compact-128k-text-profile)
3. [Layout and precision](#layout-and-precision): [the model](#the-model), [expert split](#expert-split-etp),
   [FP8 grouping](#attention-fp8-grouping), [the window's rows](#the-sliding-windows-rows), [decoder indexing](#decoder-indexing)
4. [The prompt](#the-prompt)
5. [Image input](#image-input---vision)
6. [Routed expert placement](#routed-expert-placement)
7. [What runs](#what-runs): [decode](#decode), [prompts](#prompts), [order of prompts](#order-of-prompts),
   [kept prompts](#kept-prompts)
8. [Quality gate](#quality-gate)
9. [Diagnostics](#diagnostics-never-for-serving-or-benchmarks)

## Where things stand

State of 2026-12-25, release `9fcee292`:

| | |
| --- | --- |
| Checkpoint | 1214, GSQ-RCO IQ2_XXS with IQ4_NL Engram; the 1214 DSpark drafter. The 1017 checkpoint loads too |
| Layout | attention, dense layers and shared experts split over all eight GPUs (TP8); each routed expert over the four GPUs of a group (ETP4, two groups) |
| Streams, context | 16 at once, 1,048,576 tokens, KV pool of 170,982 pages (10.9 million tokens) with the embedding model and the reranker loaded |
| KV format | RotorQuant 4-bit pages, 8-bit window rows |
| Drafting | five tokens a stream, rows shared by confidence, up to 12 streams. While a long prompt fills: up to five requests, the prompt included |
| Speed | 10.8 ms a round at one stream, 15.1 at four; a 16K prompt at 10,500 tokens/s ([table](../../README.md#measured-performance-and-tested-hardware)) |
| Not tuned | ETP2 and ETP1 ([what was run there](#expert-split-etp)) |

## Launch

Use the [launch scripts](../../deploy/v100/ds41/README.md). They hold the settings in daily use, the container's limits and a
table that says when to change a setting. Inside a container the launch is

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/ds41-1214 --backend cuda --name deepseek-v4.1-flash \
  --parallel 16 --kv-full-windows 1 --context 1048576 --kv-dtype rotorquant-iso64-norm4-h64 \
  --expert-tensor-parallel-size 4 --expert-balance-state /state/expert-balance.json \
  --draft-method dspark --drafter /models/DeepSeek-V4.1-Flash-1214-DSpark.gguf --mtp-drafts 5 --vision \
  --prefix-host-bytes 137438953472 --prefix-pin-ttl 300 --prefix-pin-slots 16 --kv-persist-dir /state/kv \
  --temperature 1.0 --top-p 1.0 --max-tokens 262144 --host 127.0.0.1 --port 8000
```

`--temperature` and `--top-p` are the defaults for requests that do not send them. Without the flags this lane uses 1.0 and 1.0, with
or without tools
([1017 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md)).
DeepSeek's coding-agent results used 1.0 and 0.95
([V4.1 technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)).

### Flags

**What is left out gets the value in daily use.** With the DSpark file beside the GGUF shards, as in the published download,

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/ds41-1214
```

runs with the speed settings of the command above: 16 streams, the shared pool, RotorQuant, ETP4, drafting, the session pins, the reply
limit and one CPU thread a rank. Rank 0 prints the values that it filled in. Not switched on by themselves, because they are features or
need a place: `--vision`, `--kv-persist-dir`, `--embedding-model` and `--rerank-model`. `--expert-balance-state` is needed if the model
folder is read-only. A smaller `--context`, `--yarn-factor`, `--no-graphs` or another `--kv-dtype` turns the pool and drafting off; the
server warns.

| Flag | On this lane |
| --- | --- |
| `--parallel N` | 1 to 32 streams at once (default: 16; 4 without the shared pool). More requests wait in the queue |
| `--context N` | the most prompt and reply tokens of one request (default: the model's maximum) |
| `--kv-full-windows N` or `auto` | the shared pool at the native context; needed for drafting (default: 1). See [streams and the shared pool](#streams-and-the-shared-pool) |
| `--kv-dtype rotorquant-iso64-norm4-h64` | default. RotorQuant for the attention's latents, one row for shared K and V: 4-bit codes for the compressed ones in the page pool (272 bytes a row), 8-bit codes for the sliding window's last 128 rows (528 bytes; [the window's rows](#the-sliding-windows-rows)). The learned index rows keep their own format |
| `--kv-dtype fp8-window+fp4-compressed` | DeepSeek's native cache: FP8 window values and packed FP4 compressed latents. `bf16` selects the same path here |
| `--expert-tensor-parallel-size` | 4 (default), 2 or 1: [expert split](#expert-split-etp) |
| `--expert-balance-state`, `--expert-placement`, `--no-expert-balance` | [routed expert placement](#routed-expert-placement) |
| `--draft-method dspark`, `--drafter`, `--mtp-drafts`, `--dspark-fixed-depth` | on by default if the drafter is found: [drafting](#drafting-with-dspark) |
| `--vision` | [image input](#image-input---vision). Needs `mmproj_file` and `vision_bias_file` in `config.json` |
| `--yarn-factor F` | replaces the checkpoint's YaRN factor on compressed layers. Window-only layers keep plain RoPE. Refused with `--kv-full-windows` |
| `--queue-timeout-s S` | the longest wait in the queue; a request that waits longer gets HTTP 503 |
| `--no-graphs` | decode without CUDA graphs, for comparisons only. Refused with `--kv-full-windows` |

Kept prompts (how they work: [kept prompts](#kept-prompts) and the [prefix cache notes](../components/deepseek-v41-prefix-cache.md)):

| Flag | What it does |
| --- | --- |
| `--prefix-host-bytes B` | pinned host memory, over all ranks, for kept prompts that leave the GPUs. `0` turns it off; without the flag it is 128 GiB, at most three fifths of the memory that the Engram table leaves. Each rank pins its whole share at startup, in chunks of at least 256 MiB that double the pinned total. If one rank cannot pin a chunk, all ranks give it back and the tier stays at what is pinned (a warning at startup) |
| `--prefix-pin-ttl S`, `--prefix-pin-slots N`, `--prefix-pin-fraction F` | session pins: the kept chain of a finished request is evicted last for S seconds (default 300; `0` turns it off). The session's next turn renews it (`user` or `X-Session-Id`, else the same chain). At most N pins (default: 16). Pinned chains stay within F of the KV budget, and pins that live only in host memory within F of the host tier (default 0.25). Past a limit the least valuable pin goes. Pins only change the order of eviction |
| `--prefix-host-shared` | off by default. One copy of the host tier for all eight ranks instead of one in each, so the same memory holds eight times the conversations. `--prefix-host-bytes` is then the size of that copy, and `--kv-persist-max-bytes` limits the whole image. Its speed is **not measured on this host**. [Details, and how to convert a saved image](../components/deepseek-v41-prefix-cache.md#one-copy-host-tier---prefix-host-shared) |
| `--kv-persist-dir DIR` | off by default. Saves the kept prompts on a graceful stop and loads them at the next start: [below](#saved-chats---kv-persist-dir) |
| `--kv-persist-max-bytes B` | the most bytes each rank writes to that image (default: the host tier's size, which holds everything). Whole conversations go first, live ones before stale ones, the most recently used first |

### Host and container

- Host: the two [required host settings](../../README.md#required-host-settings-for-deepseek-v41-on-v100). Without them the kernel
  moves the 230 GiB of pinned memory around all the time.
- Container: `--ipc host --ulimit memlock=-1:-1 --cap-add IPC_LOCK`, for the host-mapped Engram table and the pinned prefix tier.
- `--cap-add SYS_NICE` lets the first read of the Engram table spread its pages over both NUMA nodes (`set_mempolicy`, which Docker's
  default seccomp profile otherwise refuses). Without it, pages lie where they are first touched. Pages that are already in the page
  cache keep their place. Rank 0 logs the split that it samples.
- Do not rewrite the model file while a server runs: its pages are the registered Engram table.
- Each rank runs on the CPUs and in the memory of its GPU's NUMA node. `tools/launch_cuda_tp.py` starts it through
  `python -m providerone.cuda.numa_memory`, which binds itself and then becomes the rank, so nothing is loaded elsewhere first. A rank
  that another launcher starts binds right after it selects its GPU. A sealed NUMA plan skips this step; where the PCI topology cannot
  be read, the rank logs that and stays unbound.
- `docker stop -t` must be longer than the launcher's `shutdown grace`, which it logs at startup
  ([saved chats](#saved-chats---kv-persist-dir)).

### Startup

Every rank maps the Engram table read-only straight from the GGUF file and registers it while the weights load, so the file's page
cache is the only host copy. After the weights come a warm-up forward, the saved chats, the rest of the pinned host tier and then the
graph captures. Each rank prints one `startup (...)` line with the start, wall time, CPU time and storage reads of every engine phase;
rank 0's ends with `decoder`, where the loaded chats are entered into the prefix index. The server's own start afterwards (scheduler
thread, one garbage collection, HTTP listener) is not in that line. Startup times that were measured:
[diary](../records/deepseek-v41-v100-diary.md#startup-and-host-pinning).

A first start compiles the native kernels, 24 of them in parallel (`startup.EXTENSIONS`).
[`kernels.sh`](../../deploy/v100/ds41/kernels.sh) does that before the start, without a GPU. Two more (`ds41_gate`, `ds41_rotor_rope`)
are built alone when startup first uses them. Builds are stored under the hash of their source, so an image with unchanged sources uses
them again.

### Saved chats (`--kv-persist-dir`)

On a graceful stop the server writes every kept prompt to the folder, those in GPU memory too, and loads them into the host tier at the
next start. This is users' conversation data: protect the folder. It is not a cache of prepared weights or graphs.

- **What must match:** checkpoint, KV format (`target.KV_FORMAT`), KV dtype, page and snapshot geometry, TP and ETP, C2 set, Engram and
  DSpark mode. An image that does not match is deleted, so use one folder for each deployment. The expert placement may differ: KV of
  another placement differs only by the order of sums.
- **All or nothing:** checksums (sha256 for every 64 MiB) are verified, and either every rank loads or none does. The image stays on
  disk until a newer one is complete, so a crash or a stop that was cut short loads the older one again. While it writes, the folder
  holds both.
- **One server at a time:** rank 0 holds `DIR/.lock`; a second server on the same folder fails at startup. The folder is created with
  mode 0700 and must belong to the server's user; files have 0600. On btrfs it is marked no-copy-on-write.
- **Time to stop:** the launcher waits for the drain (45 s by default) + 15 s + 30 s + 1.25 x the image's bound for each rank at 100
  MiB/s. The bound is `--kv-persist-max-bytes`, at most `--prefix-host-bytes` / 8. For `--prefix-host-bytes 137438953472` that is 295
  s, so stop with `docker stop -t 305`; this is also the bound without the flag. The rate is the slowest that was
  [measured with the older image format](../records/deepseek-v41-v100-diary.md#startup-and-host-pinning); the present one was not
  measured.

### Streams and the shared pool

<a id="experimental-native-context-window-funding"></a>

`--kv-full-windows` sizes the KV pool for the model's full context (1,048,576 tokens, native YaRN). It needs RotorQuant KV and decode
graphs, and works with ETP 1, 2 and 4 and with `--vision`.

| Value | Streams | What is guaranteed |
| --- | --- | --- |
| `N` (1 in daily use) | all of `--parallel` | N requests with a full context at once; the streams share the pool (policy `deepseek-shared-windows-v1`) |
| `auto` | as many as the memory gives a full context each, at most `--parallel` (at most 32 without that flag) | a full context for every stream |

<a id="pages-for-replies"></a>
A request gets the pages for its prompt and the first 16,384 tokens of its reply when it is admitted, and the next 16,384 each time the
reply nears their end. Kept prompts are evicted to make room. So a large `max_tokens` costs pages only where the reply is long, and
clients may leave it at the rest of the window. Every step is checked so that no reply can ever fail for lack of pages:

- The oldest request can always get all it may still need, the next one once the oldest has ended, and so on. A step or a new request that
  would break this waits.
- A reply that must wait pauses in place. It keeps its pages and its slot and goes on as soon as an older request ends or needs less.
  Nothing is computed again or copied to host memory.
- While a reply is paused, no request is admitted. Short messages that keep arriving therefore never hold up a long reply, and a new
  request that does not fit waits first in line, so they do not hold it up either.

With plenty of pages nothing changes: the order of the work and the replies are the same as when the whole `max_tokens` was reserved.
Why this holds is proved at the top of `families/deepseek_v4/cuda/reply_pages.py`. `/stats` `kv` and each reply's `usage.kv` show the pool,
what the running requests hold and the largest request that is sure to be admitted now; `kv.pauses` counts the pauses.

Each stream also costs fixed memory (window rings, draft state, decode graphs), so more streams leave a smaller pool. The planner takes
the smallest free memory of the eight GPUs after the model, vision tower, drafter and expert workspace are loaded. It subtracts the
rings, an allowance for the graphs and the prompt reserve (1,856 MiB at ETP4, 1,984 at ETP2, 2,208 at ETP1). Startup fails if one full
window does not fit, or if the captured graphs take more than their allowance. `limits.lanes` and `capacity_plan` in `/v1/stats` show
the result.

What was run with nine full windows and no drafting: [diary](../records/deepseek-v41-v100-diary.md#nine-full-windows-without-drafting).

### Drafting with DSpark

<a id="experimental-dspark-at-native-context"></a>

The drafter is a llama.cpp DSpark GGUF file, as AtomicChat's `DeepSeek-V4.1-Flash-1214-DSpark.gguf`. The server finds it by itself if it
is the only `*DSpark*.gguf` in the model's folder or beside the GGUF shards. `--drafter PATH` names another place or a folder with an FT
bundle (`official` and `ft`). Drafting needs the shared pool. `--mtp-drafts` may be 5 or left out. `--no-drafts` or
`--mtp-drafts 0` turns drafting off.

Every stream drafts five tokens in each round, greedy or sampled, with or without a grammar, images included. Requests with penalties
or probability output do not draft. The target then verifies the drafts of all streams in one frame:

- **Rows by confidence.** The checkpoint's confidence head scores the drafts, and the likeliest ones take the frame's rows. For most
  numbers of streams the GPU also picks how many rows a round has, from a short menu. The row table is built in, measured at ETP4
  ([2026-12-22](../records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22),
  [2026-12-31](../records/deepseek-v41-v100-diary.md#longer-copies-and-smaller-rounds-2026-12-31)). It was not run at ETP2 and ETP1.
- **Copied drafts.** In frames of up to four streams, a reply that repeats text of its own request drafts up to 31 tokens at a
  time, the ones behind the drafter's five from that text. A host thread indexes the prompt at admission. Where the last 8 tokens of a
  stream occurred before, the host stages the 256 tokens that followed them there. If all five DSpark drafts agree with that text, the
  stream drafts on from it. The longer the reply has followed the text, the likelier it goes on: after `n` equal tokens the next one is
  counted as kept with a chance of 1 - 1.2 / `n`. A wrong copy costs only the rows it takes.
- **When drafting stops.** From 13 admitted requests on, rounds are ordinary. While a prompt fills over several turns the limit is six
  requests, the prompt included ([why](../records/deepseek-v41-v100-diary.md#drafting-beside-a-long-prompt-2026-12-22)). A prompt chunk
  that runs within one turn, such as a short tool result on a cached chat, does not count as a long fill. Background prompts beside a
  foreground stream count toward neither limit.
- **Fewer funded streams** than twelve cut the table to their number. Rank 0 logs the rows and widths in use.

Drafts do not change the distribution of what the model says, apart from rounding. This section describes the keyed rule: greedy
streams and the sampled ones named under [rejection sampling](#rejection-sampling-of-drafts) use it, the other sampled streams use
that one. Each verify row draws the target's own keyed token with the serial
sampler's seed, position and token key, and a draft survives only if it equals that draw. So a draft survives with the target's
probability for it, and the drafter adds no bias. For sampled streams the drafter adds the target's keyed Gumbel noise to its own
scores, so both follow the same draw where they agree. The logits of verify rows are not bit-identical to those of decode rows, so a
drafted reply can differ from an undrafted one at a near tie ([reproducibility](../api.md#reproducibility-on-deepseek-v41-cuda)). A
background request that yields its lane goes on from the tokens it already sent; nothing is computed again.

Under [rejection sampling](#rejection-sampling-of-drafts) the same holds only if streams draw independently. Requests without a seed get random ones. Do not
send several requests with one explicit seed at the same time: where two of them stand at the same position they share the drafter's
noise, and the choice of rows for one can then depend on a draft of the other.

**Ordinary rounds** of up to 12 streams write the drafter's rows too, so a draft window goes on through them: a long prompt that makes a few
rounds ordinary does not empty the windows of the streams beside it. After a wider ordinary round, or one that replays no captured graph, a
stream's window starts again at its newest token and fills as rows come in. This changes how good the drafts are, never the distribution
that a reply follows.

#### Rejection sampling of drafts

On by default as [block verification](https://arxiv.org/abs/2403.10444); `PROVIDERONE_DS41_EXPERIMENT_DRAFT_REJECTION=0` turns it off.
The keyed rule above keeps a draft only if two draws agree.
With rejection sampling a draft *d* is kept with chance min(1, p(*d*) / q(*d*)), where p is the target's distribution and q the
drafter's; a refused one is replaced by a draw from the positive part of p - q. Every token still follows p exactly, and a draft
survives as often as any rule for single tokens allows (Leviathan, Kalman and Matias, 2023). What changes:

- The drafter draws with noise of its own. A sampled reply therefore depends on how its rounds were cut, and is no longer the undrafted
  reply of the same seed. `same_replies.py` also compares sampled replies: for a change that can alter drafts or how rounds are cut, start
  both servers with the variable at `0`.
- The number of verify rows in a menu is chosen from the smallest count upwards. Each step reads only what the drafts already in the
  frame tell: the confidences up to each stream's first draft left out, and its copied drafts once all five of the drafter's are in.
  Later drafts count by a confidence that follows the last kept token alone. If the choice could read the drafts it decides about, it
  would favor some of them, and the replies would no longer follow p.
- It applies to sampled streams without a top-p or min-p cut, at temperatures from 0.1. Greedy streams, cut streams and
  replies with a grammar (strict tools, JSON schema) keep the keyed rule.

A frame with such a stream runs two more launches (`ds41_reject.cu`) and one small all-gather. Other frames run neither.

The drafter's drafts of a round are verified together (Sun and others): a draft that alone would be refused can stay because of those
before and after it. The law is the same, and on average no fewer drafts are kept. Each verified row picks a token or "not here"; the last
row that picked one ends the round, and the drafts before it are kept. Drafts copied from the text behind them follow the keyed rule.
Below temperature 0.2 such a stream is verified one by one. It needs no further launch or gather.

With block verification the drafter also draws from a slightly different distribution than its own. Any distribution keeps the replies exact, as
long as the scores kept for the verification are those of the distribution the drafts came from; both are changed together, on the GPU:

- **Sharper.** The drafter's inverse temperature is 1.07 times the request's (`PROVIDERONE_DS41_EXPERIMENT_DRAFT_SHARPEN`).
- **Drawn to the copy.** While a round's drafts follow the stream's staged copy (above: copied drafts), the copy's next token gets 4.0
  more in the scores (`PROVIDERONE_DS41_EXPERIMENT_DRAFT_STEER`). From the first draft that differs, nothing is added.

A factor of `1` and a bonus of `0` restore the drafter's own distribution. Greedy streams and streams under the keyed rule are not changed.

#### Where tokens are drawn

| Stream | Where its tokens are chosen |
| --- | --- |
| greedy, or sampled with top-k off | on the GPUs, in decode graph rounds and verify rows; the round can run ahead of the host |
| the same with a grammar (strict tools, JSON schema), in verify rows | on the GPUs. Rank 0 computes the masks beside the forward, from the drafts that the frame posts before it starts; every GPU applies its vocabulary part. Rounds run ahead here too |
| the same with a grammar, penalties or probability output, in decode rounds, and first tokens | on rank 0's GPU, with the same kernels |
| top-k, or a top-p below about 2^-51 | the host sampler, on rank 0. A verify round with such a stream does not run ahead |

A grammar constrains nothing until the reply reaches it, for example while the model thinks. If a drafted token starts the grammar, the
rows after it are masked in the same frame. The GPU kernels apply the host sampler's rule exactly: fixed-point masses, an exact top-p
boundary from a four-pass radix select with ties in token order (skipped without a top-p cut), min-p, then the keyed Gumbel draw. GPU
tests compare every draw with the host sampler.

#### Watching it

| `/v1/stats` | Meaning |
| --- | --- |
| `dspark.verify_rounds_by_active` | verify rounds by the number of streams in the frame |
| `dspark.accepted_by_active` | for each number of streams, how many streams kept exactly k drafts |
| `dspark.admitted_full`, `dspark.admitted_partial_window`, `dspark.admitted_undrafted` | requests by how they started to draft. Undrafted means that something in the request rules it out, as penalties do |
| `dspark.ordinary_lane_rounds`, `dspark.bypass_rounds` | rounds without drafts of streams that can draft, and rounds that the limit made ordinary |
| `dspark.window_restarts` | draft windows that started again |
| `dspark.bypass_width`, `dspark.fill_bypass_width` | the two limits in use |

If ordinary rounds climb with only two to five requests admitted, a limit or a long fill keeps drafting off. The
[agent-session replay](../benchmarking.md#agent-session-replay) is the test to compare with.

#### Test settings

For tests only. Each variable replaces one built-in value, is read once at startup, and must be the same on every rank.

| Setting | Built in | Meaning |
| --- | --- | --- |
| `PROVIDERONE_DS41_EXPERIMENT_DRAFT_ROWS=r1,r2,...` | `3/5/6/16/32@.10,6/8/12/24@.20,8/14/16@.24,8/16/24@.36,8/16/24@.36,16/24@.36,16/24/32@.40,16/24/32@.42,32,32,32,24/32@.50` | verify rows of a frame of 1, 2, ... streams (1 to 16 entries). For `w` streams from `w + 1` to `6w` rows, the streams' newest tokens included |
| an entry `r/s/t@p` | | a menu of 2 to 8 ascending row counts, at most 32. Each round the GPU runs the count whose drafts add the most expected tokens, after `p` tokens (below 1, up to four decimals) are taken off for every row of the drafter's drafts, and 0.4 for every copied one |
| `PROVIDERONE_DS41_EXPERIMENT_COPY_DEPTH=N` | 31 | the most drafts with copied ones: 0 for none, or 6 to 31. A menu may list a count that only copies can fill, at most `(N + 1) w` and 32 |
| `PROVIDERONE_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=N` | 13 | admitted requests from which rounds are ordinary (1 to 32) |
| `PROVIDERONE_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH=N` | 6 | the same while a prompt has a paused chunk or more than one 8,192-row chunk left |
| `--dspark-fixed-depth N` | off | N drafts (1 to 5) for every stream, in frames of up to five streams and 12 rows. Replaces `--mtp-drafts`; refused with the row table and copy depth. It has no limits unless the variables set them, and the fill limit then needs the other one |

Menus stop at 32 rows because the graph nodes that hold them cannot run the NCCL calls of wider frames. Every row count of a width is
its own captured forward, at the context and at each [index class](#decode) of that width. They share one memory pool, which the KV
pool pays for: at ETP4 10 MiB for each row of the widest frame plus 6 MiB for each captured forward, 764 MiB for the built-in table with a
context above 65,536. The captures of such tables took 382 to 638 MiB. Frames under 24 rows are counted as 24. ETP2 and ETP1 set aside 632 MiB plus 16 MiB a forward, because
their worst case has not run since.

`tests/cuda/deepseek_v41/test_dspark_fused.py` compares the DSpark head with an independent PyTorch version (`dspark_reference.py`) on
one rank. It finds kernel errors that only lower the acceptance and would otherwise stay hidden. Each stage runs on the reference's
input state; end-to-end rows are not compared, because FP8 code crossings and near-tied routes make the function jump: with only the
summation order changed, the reference differs from itself by up to 0.1 relative L2 a row, and by up to 1.34 where a route flips.

Earlier measurements of drafting: [over the context length](../records/deepseek-v41-v100-diary.md#one-stream-over-the-context-length),
[the ten-cell matrix](../records/deepseek-v41-v100-diary.md#the-ten-cell-matrix-of-bef83f5b),
[strict tools](../records/deepseek-v41-v100-diary.md#strict-tools-and-drafting),
[masks beside the forward](../records/deepseek-v41-v100-diary.md#fuller-launches-and-masks-beside-the-forward-2026-12-23).

### The compact 128K text profile

<a id="experimental-decode-graph-memory-allowance"></a>

An experiment, not what serves today: 32 streams of at most 128K tokens, text only, without drafts. It has never been measured as a
whole ([what was](../records/deepseek-v41-v100-diary.md#graph-memory-of-the-128k-profile)).

```sh
python tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 -- /models/ds41-tf --backend cuda \
  --name deepseek-v4.1-flash --parallel 32 --context 131072 --prefix-host-bytes 17179869184 \
  --kv-dtype rotorquant-iso64-norm4-h64 --expert-tensor-parallel-size 4 \
  --expert-balance-state /state/expert-balance.json --port 8000
```

- Exactly these settings get a smaller graph allowance: 1,536 MiB on each GPU for the 48 graphs listed in `H64_128K_GRAPH_KEYS`
  (`src/providerone/families/deepseek_v4/cuda/engine.py`). Every other combination gets the general one, 128 MiB plus 16 MiB for each
  capture. Give the 16 GiB host tier explicitly: it is part of the profile.
- ETP4 text with RotorQuant and a context of at most 128K, without `--kv-full-windows`, reserves 2.5 GiB on each GPU for prompts
  instead of the 1,856 MiB of the other ETP4 profiles.
- `PROVIDERONE_DS41_EXPERIMENT_W576_FP32=1` and `PROVIDERONE_DS41_EXPERIMENT_SP_FP32=1` start only with this profile on RotorQuant KV.
  With the native cache format they have no effect.
- `shape_keys` in `graphs.py` owns the list of captures. After a change there the general allowance applies until `H64_128K_GRAPH_KEYS`
  and `H64_128K_GRAPH_BYTES` are qualified again: free and reserved memory on all eight ranks through startup, capture and an expert
  move; the KV pool; the worst rank while a late 128K prefill overlaps decoding and while a prompt is scored; paired perplexity; and
  the [production matrix](../benchmarking.md#deepseek-v41-production-matrix).

## Layout and precision

### The model

- **Backbone:** a GSQ-RCO IQ2_XXS GGUF, routed experts IQ2_XXS / IQ2_XS / IQ1_M, dense layers Q8_0 / Q5_K.
- **What the quantization means for quality.** Although the file is called IQ2_XXS, the routed experts' down projection
  (`ffn_down_exps`) is **IQ1_M (1.75 bits)** in 28 of the 40 layers, and gate and up are IQ1_M in 16 of 40. This is the
  largest known difference to the original model. It is a property of the file, not of the engine, and it was not measured against
  the original weights here. The output head rounds its logits to FP16 (estimated effect: at most 1e-5 nats).
- **Engram table:** IQ4_NL, 103 GiB. It stays in **host memory only** and is registered read-only with every GPU. Only the rows a step
  uses reach the GPU: steps of fewer than 128 rows through a buffer of 1.5 MiB, prompt rows through the prompt's scratch. From 6
  rows on each GPU reads an eighth of them and the rows' bytes go around over NVLink, because the reads and not the links are the
  limit (one address translation a row). In the graphs of decode rounds of 3 rows and more every GPU reads up to 8 rows of the first
  table and 16 of the second itself, beside earlier layers' attention ([Decode](#decode)), and only more rows are shared.
  `Engram-Q2_K` and `Engram-Q3_K` builds are refused at startup.
- **Two file layouts.** The 1214 builds of AtomicChat follow llama.cpp (`deepseek41`, ggml-org/llama.cpp#31086): seven shards, the
  first with metadata only, the Engram table inside one of them. `engram_file` then names any shard of the backbone. The 1017 build has
  four shards and a separate Engram file. Shards that repeat a metadata key must agree on its value.
- **Model folder:** which files it needs and what to add to `config.json` is in the
  [launch guide](../../deploy/v100/ds41/README.md#the-model-folder). Tokenizer files must be copies: paths that leave the folder are
  refused.
- **DSpark drafter:** a llama.cpp GGUF file (`convert_hf_to_gguf.py --dspark`, architecture `dflash`) or an FT safetensors bundle. The
  GGUF stores dense weights as BF16 (the converter's exact FP8 x E8M0 products), routed experts as ggml `block_mxfp4` and small tensors
  as F32. The loader checks its `dflash.*` metadata and its complete tensor list, and builds the same FP16 banks from both.
  `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (sha256 `d469e2c3…`) loads bit for bit like DeepSeek's own shards 44 to 46 (revision
  `1589ebaa`), checked for every tensor of ranks 0 and 5 on the CPU (`tests/test_ds41_dspark_gguf_oracle.py`).

First run of 1214 on this host, with its perplexity:
[diary](../records/deepseek-v41-v100-diary.md#first-run-of-the-1214-checkpoint-2026-12-20).

### Expert split (ETP)

`--expert-tensor-parallel-size` chooses how the 384 routed experts of a layer lie on the eight GPUs. All ranks must use the same value;
`model.expert_tensor_parallel_size` in `/v1/stats` shows it.

| Value | Groups | Experts on a GPU | State |
| --- | --- | --- | --- |
| 4 (default) | 2 groups of 4 GPUs (EP2) | a quarter of 192 experts | in daily use, the only tuned one |
| 2 | 4 pairs (EP4) | half of 96 experts | experimental |
| 1 | 8 GPUs (EP8) | 48 whole experts | experimental |

The drafter keeps its own ETP4 split and the TP8 vocabulary in every case. DSpark serving at ETP2 and ETP1 ran the 12-cell 8K matrix in
several comparisons ([list](../records/deepseek-v41-v100-diary.md#serving-at-etp2-and-etp1)). Not run there: today's row table (CPU
tests only), teacher-forced quality, and the worst case for memory (long decoding beside cold 1M prompts).

### Weights on the GPU

- Dense Q8_0 projections keep one FP16 scale word for each step, which saves 21.9 MiB on each GPU.
- The coefficients of the ratio-2 compressor stay BF16, which saves 30.0 MiB. Rows 1-2 take the row grid, 3-16 `ds41_gate`, 17-256
  `ds41_gate.rows`; larger chunks take cuBLAS over FP32 copies made for the call.
- Second copies of the busiest experts: [routed expert placement](#routed-expert-placement).

### Attention FP8 grouping

DeepSeek quantizes the input of every projection with FP8 or FP4 weights to E4M3 FP8, with one power-of-two UE8M0 scale for 32
channels, and does the same at two more boundaries. This lane does it only at those two:

- the row of the sliding window (native cache), after RoPE, including the rotary tail;
- the attention output, after inverse RoPE and before the first output projection.

The projections' own inputs stay FP16 here, except that the routed experts take INT8 with one scale for 32 channels in forwards of
fewer than 128 rows. The boundaries follow the
[official 1017 inference reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py).
The V100 computes them in FP16 with software conversions; the reference uses BF16 around them.

With RotorQuant KV, a cold prompt uses the same grouping where it computes an FP8 window operand; the window ring and the pages are
written in RotorQuant format directly. Index rows and compressed latents do not use it. Speed and quality of this grouping were not
measured by themselves on the full model.

### The sliding window's rows

With `--kv-dtype rotorquant-iso64-norm4-h64` every layer keeps the last 128 rows of a request at 8 bits a value; until
2026-12-24 they had the pages' 4-bit format. DeepSeek keeps the window in FP8.

| | pages | window |
|---|---|---|
| basis, groups | Iso64 (H64), 64 values | the same |
| code | 4 bits, one of 16 centroids | 8 bits, two's complement, evenly spaced |
| scale of a group, FP16 | its RMS | its largest magnitude / 127, rounded up: no code passes 127, nothing is clamped |
| bytes a row of 512 values | 272 | 528 |
| noise power on Gaussian rows, relative | 8.9e-3 | 3.5e-5 |

Decode rounds and prompts encode the window with the same function (`encode_window` in `ds41_row_ops.cuh`), so equal values
give equal rows.

A request's rings take 2.70 MB on each GPU instead of 1.39, 89 MB instead of 46 for 33 of them, and a kept prefix point's copy of
them 50 pool pages instead of 26, which is 1.3 MB more in GPU memory or in the host tier. The KV budget counts both.

Measured on 2026-12-24, 8-bit against 4-bit windows (measurements before that date have 4-bit windows):

* **Quality.** 169,390 tokens of replies forced in decode rounds: loss -0.0012 [-0.0022, -0.0002] nats per token (95%
  interval over documents), perplexity 5.904 to 5.897. The distance to DeepSeek's reference code with the same weights (KL of
  its 32 likeliest tokens, six documents, 2,785 tokens) falls from 0.0160 to 0.0132, 0.0028 less (two standard errors
  0.0009); the native cache formats give 0.0120 and that code against itself with other rounding 0.012 to 0.013.
* **Speed.** Four servers in the order 4, 8, 8, 4 bits, eight V100s at 200 W, 1,048,576-token context, ETP4, 8K prompts, greedy
  and sampled. Prompts alone: the same (4,900 to 5,200 tokens/s at 4K, 5,300 to 5,400 at 30K and 90K). Rounds, two standard
  errors in brackets:

  | | 2 streams | 4 | 6 | 8 | 12 | all |
  |---|---|---|---|---|---|---|
  | time of a round | +0.87% (0.58) | -0.51% (0.13) | +0.26% (0.35) | -1.47% (0.82) | -0.01% (0.31) | -0.18% (0.41) |
* **Memory.** The KV pool at 16 slots is 161,045 pages instead of 161,940 (-0.55%).

### Decoder indexing

Besides the window, a compressed layer attends to 512 earlier compressed positions for each row, chosen by a learned index. Eight
layers choose: 2, 8, 14, 20, 24, 28, 32 and 36.

- **Layer 20** also publishes a pool for the later ones: the best 2,048 blocks of eight compressed positions, ranked by their largest
  visible score, with the block of the last visible position always in it. Up to query position 16,383 every visible block fits.
- **Layers 24, 28, 32 and 36** choose their 512 from this pool only. They score its 16,384 slots instead of every visible key, so their
  work does not grow with the context.
- Selected positions stay in ascending order, and the lower position wins a tie.

The pool belongs to one forward. A paused prompt keeps it with its forward; a cancelled one drops it. Kept prompts do not store it, and
every replay computes it anew from the positions on the GPU. A prompt skips the sorting while all its blocks fit; a decode graph of a
wider index class always contains it. It takes 8 KiB a row: 256 KiB for 32 decode rows and 64 MiB for a prompt chunk of 8,192, plus 72
MiB on each rank to gather the candidates of such a chunk.

In decode rounds the scan is split by position over the ranks, for single rows too. The held-out quality corpus stays below position
16,383, so it says nothing about the pool's choices in longer contexts.

#### Prompt index scans at long context

A prompt chunk of 9 rows or more that ends past the pool cutoff bounds the four pool layers by the pool, with the
full scan's selections (a shorter one runs as decode rows do). `ds41_pool_scores` gives the full
scan's scores bit for bit on the indexer's FP4 operands. It holds eight blocks of a row's pool in the registers of 32 threads and
multiplies them with the row's 32 query heads on the tensor cores. Each of the eight GPUs spends 1.46 ms on the selection of such a
layer when 2,033 rows of the prompt run there, and 0.47 ms when 509 do, gathers between the GPUs not counted (one V100, 2027-01-01).

Layers 2, 8, 14 and 20 still score every visible key. One SM70 kernel (`ds41_index_scan`) multiplies a row's 32 query
heads with the keys on the tensor cores, combines the heads in registers and stops at each row's own visible length, so
no per-head score reaches memory. Up to 49,152 visible keys (131,072 for a tile of at most 64
rows) the kernel writes every score and the Top-512 ranks them. Above, it writes only the largest score of each block
of 8 keys, the 512 best blocks are found from those, and only their 4,096 keys are scored again (`ds41_pool_scores`) and ranked: at most 511
blocks can rank ahead of a selected position's block, so all 512 positions lie in them. Layer 20 also takes its
published pool from the block maxima. Selections and pools equal those of a full scan, ties included
(`tests/cuda/deepseek_v41/test_ds41_index_scan.py`). A rank's prompt tile holds at most 64 MiB of block maxima or scores.

The scan of one layer for a chunk of 8,192 rows takes 2.1 ms at 8,192 visible keys (layers 2, 8 and 14), and in layer 20 129.3 ms at
786,432 and 172.5 ms at 1,048,576 (one V100). A prompt can pause only between such scans, so near 1M tokens layer 20 alone exceeds the
160 ms target for token gaps.
[The table, and why a scan is not split further](../records/deepseek-v41-v100-diary.md#prompt-index-scans-one-gpu-and-a-pause-inside-2026-12-22).

## The prompt

ProviderOne renders DeepSeek-V4.1's prompts itself, by default and without a flag: `prompts_v41.py` and
`literal_prompts_v41.py`, an adaptation of the encoder that DeepSeek publishes with Flash 1214 (`encoding/encoding.py`,
SHA-256 `bd194ea0...`, bundled unmodified). The checkpoint's `chat_template.jinja` is not used; DeepSeek ships it for
reference only. The startup log names the renderer and its SHA-256; `/v1/tokenize` returns that as `chat_template_sha256`.

Against that file it follows DeepSeek's production toolkit, [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
0.2.0, where the two differ:

| | DeepSeek's file | ProviderOne |
|---|---|---|
| A tool's definition | every key the client sent, in its order | name, description (`""` if absent), parameters (`{}` if absent), then other keys; `strict` is not shown |
| `response_format` | the whole field | the JSON schema, or `{"type": "json_object"}` |
| Text that spells `<｜deepseek_image｜>` | refused | ordinary text |
| An empty system message, thinking off or after the first | a bare `<｜System｜>` | nothing |

Both keep request text away from control tokens. Every added token of the tokenizer that a message, tool result,
argument or tool definition spells is encoded as ordinary text, whether or not this format uses it. The exception is
the assistant's own replies: `<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>` and their closers, which the model
generates to mark places in an image, go back to it as the tokens it wrote.

`reasoning_effort` sets one number in the prompt, as in the toolkit: `low` 50, `medium`, `high` (the default) and
`xhigh` 75, `max` 100. An integer from 1 to 100 is written as it is.

These differences from the toolkit remain:

- Text that spells a control token can split into one or a few more ordinary tokens here, for example a space before it
  that is not joined to its `<`. The text is the same.
- Keys a client adds to a tool's function, other than `strict`, are shown after its parameters; the toolkit shows none.
- A `strict: true` tool's parameters are shown as the client wrote them; the toolkit writes the schema's keys in its own
  order and refuses a schema with an optional property.
- The eight image marks above are tokens in a tool call's arguments too, as in DeepSeek's file; the toolkit writes them
  there as text.
- Thinking without `tools` in the request keeps the reasoning of replies after the last user message (the tool calls of
  the current turn), as DeepSeek's file does; the toolkit drops all of it.
- The server's API has no `latest_reminder` role, and it takes images in user messages and tool results only.

`tests/fixtures/deepseek_v41/recipe_prompts.json` holds the toolkit's prompts for 20 synthetic requests, and the tests
compare against them and against DeepSeek's file. Over about 55 synthetic conversations (2026-12-23) the token IDs equal
the toolkit's apart from those differences. Rendering a synthetic tool conversation took 34-35 ms at 122K tokens (46 before)
and 148 ms at 495K (205 before), on the V100 host's CPU while it was serving.

## Image input (`--vision`)

`--vision` serves OpenAI `image_url` content parts (data URLs; public HTTPS URLs also with `--vision-urls`) in user
messages and tool results. The model folder's `config.json` names the image tower (mmproj) and the router's bias for image rows
([how to make that file](../../deploy/v100/ds41/README.md#the-model-folder)):

```json
"mmproj_file": "/models/ds41-1214-gguf/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
"vision_bias_file": "/models/ds41-1214/exp_probs_b_vl.f32"
```

Images, text and replies share the context; there is no limit on the number of images. `--vision-max-images` and
`--vision-image-tokens` are refused at startup.

### Limits

| Limit | Value |
| --- | --- |
| tokens of one image | 1,024 |
| source size of one image | 64 Mi pixels. Pillow makes images smaller that exceed 8,192 pixels on a side or 16 Mi pixels in area |
| source pixels of all images in a request, before resizing | 1 Gi, read from each image's header before it is decoded |
| inline images of a request, decoded from base64 | 64 MiB |
| body of a request or a count | 96 MiB |
| fetching image URLs | 30 s for a request. Decoding has no time limit |

One Gi pixels take about 39 s to decode at the worst measured 36 ns per pixel (an 8,192 x 8,192 lossless WebP; a highly compressible
PNG of that size 30 ns, lossy WebP 33 ns), Pillow decode and resize on the V100 host's CPU (2026-12-18). A 4,032 x 3,024 JPEG takes
0.16 s. Twenty solid 8,192 x 8,192 PNGs are refused after 16, at 32 s.

### How an image becomes tokens

- **Prompt.** Each image part is one `<｜deepseek_image｜>` (id 129264) in the order of the parts, joined with `\n\n`. Request text that
  spells the placeholder is ordinary text. Tool results sent in another order than their calls are put into the calls' order, each with
  its own images.
- **Span.** The placeholder becomes `[START] ([IMAGE] * w + [NEWLINE]) * h + [END]`, by DeepSeek's resize plan (Pillow `ImageOps.pad`
  with grey 127). EXIF orientation is applied before the plan.
- **Memory on the host.** The server decodes one image at a time and keeps the smaller of its RGB pixels and its final patches.
- **Tower.** The ViT (32 layers of width 1024) and the 3 x 3 aligner split their output projections over the eight GPUs. Each product
  accumulates in FP32; the residual, norms and RoPE stay FP32. The tower is loaded before the KV pool is sized, and warmed up at its
  largest image (9,189 patches). Its blocks are scheduled in groups like a prompt's layers, so other prompts and decoding streams run
  between them. Do not change the two files while the server loads.
- **Model.** Image rows replace the embedding of the image token, route their experts with the image bias (`exp_probs_b_vl`), and count
  as empty members of Engram n-grams. Steps with text only run exactly the text model's kernels.

### Images in a conversation

- **Sent again.** Clients send all images of a chat again on every turn. The server keeps the prepared form of inline images (up to 1
  GiB of host memory, least recently used dropped first) and takes their data URLs out of the body before the JSON parse. Parse and
  preparation of a request with 1,920 x 1,080 PNG screenshots of 3.2 MB, on one CPU core of the V100 host, 2026-12-24:

  | Images in the request | Before | Now, sent again |
  |---:|---:|---:|
  | 1 | 136 ms (count 95 ms) | 5 ms |
  | 5 | 690 ms (count 490 ms) | 24 ms |

- **Encoded once.** The GPUs encode an image only while no kept prompt holds it (0.18-0.4 s each; `first_token_s` includes it).
- **Kept prompts.** The positions of an image carry ids made from its pixels (sha256), so only a prompt with the same images goes on
  from such a point. Points stay at message boundaries.
- **Reasoning recall** works here too: a client that sends a reply back without its reasoning gets the prompt that the model saw, so
  the next turn extends it.
- Prompt scoring (`/v1/providerone/score`) takes text only.

## Routed expert placement

A layer's 384 routed experts are divided between the expert groups. If one group gets the busy ones, every stream waits for it. The
server therefore counts which experts are used, and moves them. `/stats` `expert_balance` shows the state of the history, the epoch,
the progress to the next move, the number of periods kept, the imbalance of prompts and of decoding (busiest group over the mean,
averaged over the periods) and the counts of proposals, commits and refusals.

| Flag | Meaning |
| --- | --- |
| `--expert-balance-state FILE` | where history and placement are kept (default: `expert-balance.json` in the model folder). Give a writable, persistent folder if the model is mounted read-only |
| `--expert-balance-sample-every`, `--expert-balance-half-life` | one forward in 64 on average is counted; after 1,572,864 observed routes of a phase and layer old ones weigh half. Leave them alone outside tests |
| `--expert-placement PLAN` | start with a given placement: [below](#a-placement-from-a-file) |
| `--no-expert-balance` | no counting, no saved placement, no second copies |

**What is counted.** Prompts and decoding are counted apart. A verify frame counts every row it verifies, rejected drafts too, because
they ran; empty places and warm-up do not count. The counters live on the GPU inside the kernels. About once a minute they are copied
to host memory (240 KiB), and a worker thread updates the history and plans.

**What a placement is planned for.** There is one placement for all work, but each kind of work uses other experts, and prompts others
than decoding. Added up, two loads can look even while each of them overloads a group. The history therefore keeps the routes of the
last 24 *periods* of prompts and of decoding, each for itself. A period ends when its most observed layer has 131,072 routes: about 40
minutes of busy decoding. The planner looks for a placement that is even in all of them. A period weighs half as much as one that is
12 periods newer, and decoding three times what prompts do (`DECODE_WEIGHT`), since that is where every stream waits. The newest
period weighs only as much as it is full, so that a few routes, which are uneven by chance, do not move experts. Such a placement
still fits when an earlier kind of work comes back, so experts seldom have to move.

**When experts move.** A layer changes only if the busiest group's excess over the mean, averaged over the periods with those weights,
falls by at least 1% of the mean load (`MIN_GAIN`), and by at most six swaps of two experts at a time (`LAYER_SWAPS`). A move needs at
least 262,144 new routes, prompts and decoding together, in the least observed layer, and at least one hour, both since the last
move. Both counts survive a restart. Layers 20 to 39 see only some rows of a prompt, so their count grows more slowly than the tokens served.
[How the rule was chosen](../development/experiments.md#copies-and-placement)

**How they move.** The server keeps running. New requests wait, the round in flight and begun prompt chunks finish, all eight ranks
move the expert weights and rewrite the route maps in place, the new epoch is saved, and the running requests go on where they were.
Kept prompts stay valid, because another placement changes only the order of sums. The captured graphs stay valid too; only the
[W576 experiment](#the-compact-128k-text-profile) captures them again, about 9 s. The log line of a move gives its times. All
swaps of a plan are one move, and their number hardly matters: with four replies running, one swap held the server for 0.16 to 0.18 s,
50 for 0.17 and 200 for 0.19. It can take about 1 s if
running work has to finish first ([measurements](../development/experiments.md#copies-and-placement),
[earlier ones](../records/deepseek-v41-v100-diary.md#moving-experts-in-a-running-server)). If a move fails after it began to change
weights, the server stops.

**Second copies.** With balancing at ETP4 each group also holds copies of the other group's two busiest experts of each layer
([why](../records/deepseek-v41-v100-diary.md#a-second-copy-of-the-busiest-experts-2026-12-23)).

**At startup** rank 0 reads the file before weights are loaded. With at least 262,144 saved routes in every layer it plans once more from
the saved placement, by the same rule but without the waiting times, and the weights load directly into the result
(`startup_committed` in `/stats`).

### The state file

One file serves every ETP value of a checkpoint, geometry and half-life: the counts do not depend on ETP, and each ETP keeps its own
placement, epoch and counts since its last move. A file of another checkpoint, geometry or half-life is refused.

The format is version 5, at most about 3 MB. Version 4 had one fading average instead of periods, and still older releases wrote one
`expert-balance-etpN.json` for each ETP (versions 1 to 3):

- An older file at the configured path is rewritten to version 5, whatever its half-life was: its averages become the first period, and the
  placements stay. Older releases cannot read that and refuse to start with it: keep a copy if you may roll back.
- If `NAME.json` does not exist, its siblings `NAME-etp1.json`, `-etp2.json` and `-etp4.json` are imported and left unchanged. The one
  with the most routes gives the history; each gives the placement of its ETP. The import is refused while a server still writes one of
  them.

### A placement from a file

`--expert-placement PLAN` loads a JSON file with `version` (1), `checkpoint`, `etp` and `placement`. Each layer lists all 384 expert
numbers once, in the order of their places: each run of 48, 96 or 192 numbers is one group at ETP1, ETP2 or ETP4. `checkpoint` binds
the plan to the local GGUF files and the model configuration. Every rank checks the plan before it loads weights. Second copies are not
part of a plan.

Use it to seed a new state file, and leave it out of later starts, which load the saved placement. If you do pass it again, it must
agree with the saved placement of that ETP, and startup does not rebalance it. Performance with a given plan was not qualified on the
GPUs.

## What runs

### Decode

- **Graphs.** Rounds without drafts replay CUDA graphs for 1 to 16, 24 and 32 streams, captured at startup. From four streams on there
  is one graph for each index class (8,192, 32,768 and `--context` positions), chosen by the longest stream; below four, one for the
  whole context. Verify frames have the classes 65,536 and `--context`.
- **Kernels.** Up to 64 rows each stage of a layer is one launch
  ([list](../records/deepseek-v41-v100-diary.md#one-launch-per-stage-of-a-decode-layer-2026-12-22)). Larger decode batches below 128
  rows, and decoding at ETP2 and ETP1, use adopted kernels that work expert by expert ([origin](../../THIRD_PARTY_NOTICES.md)). From
  three rows on the shared expert runs beside the router and the routed experts. In steps of 3 to 6 and of 24 to 64 rows the Engram rows
  are projected beside the attention of an earlier layer: layer 0 for layer 1, layer 9 for layer 14. Up to 6 rows every GPU reads them
  itself, there or beside layer 8 (`target.ENGRAM_AHEAD`).
- **Shared projections.** Every GPU needs the same query and window products of a layer's rows. On the cube mesh each of a half's
  four fully linked GPUs computes a quarter of their tiles and stores the sums into the other three's memory inside the launch
  (`ds41_query.Shares`); the launch goes on as they arrive. The values are the bits that one GPU alone computes.
- **Shared residual.** At ETP4 the same four GPUs also share the residual of every step of up to 64 rows: each keeps, updates and
  multiplies a quarter of its columns. The sum of a layer half goes straight into the update, in FP32, and the links carry the finished
  next row in place of the sum (`ds41_hc_quarter`). Results differ in their last bits from whole residuals on every GPU, which prompts and
  ETP1 and ETP2 keep. On eight GPUs 41 such updates end as near to 64-bit arithmetic as before in the rows that the layers read (error
  2.9e-4) and nearer in the residual (5e-7 instead of 2.1e-4). One update takes 2.5, 5.2, 10.6 and 10.9 us less at 3, 6, 16 and 32 rows
  (about 88 a round). A round is 0.9, 5.2, 7.9 and 6.6% shorter with 1, 2, 4 and 8 streams; the model's loss stays (+0.0005 nats a token, 95% range
  -0.0003 to +0.0012).
- **Sums over the GPUs.** Small gathers go through NVLink mailboxes. On the V100's hybrid cube mesh sums take a hierarchical path
  ([how](../records/deepseek-v41-v100-diary.md#hierarchical-decode-sums-2026-12-21)): at ETP4 16-byte lines up to 6 rows and 128-byte
  lines for 7 to 80 (FP32 sums from 9); 16-byte lines up to 16 rows at ETP2 and 11 at ETP1. Otherwise a low-latency row sum takes up to
  16 rows, 11 at ETP1 and inside verify frames, and NCCL the rest. These sums add FP32 values and round once; a prompt's larger sums
  [do not](#prompts).
- **Tokens** are chosen on the GPUs where the request allows it ([table](#where-tokens-are-drawn)), so the next round can start before
  the host has read the last one.

### Prompts

- **Sums over the GPUs.** From 81 rows on (65 at ETP2 and ETP1) a layer's partial results cross the links in FP16, half the bytes of FP32: up to
  575 rows every GPU gets the whole sum, from 576 its own eighth of the rows. Up to 320 rows at ETP4 the sum takes the hierarchical path's
  three hops over 128-byte lines. That takes 56, 77, 90 and 120 us at 81, 129, 216 and 312 rows, where NCCL takes 83, 105, 121 and 153 (attention's sum, eight
  GPUs, 2027-01-01; how many of a GPU's units it should use is **still open** and will
  [change these times](../development/experiments.md#cross-gpu-sums-and-transitions)). It rounds on each hop, so it is 1.5 (attention) to 1.85 times (experts) less
  exact than an FP32 sum rounded once. Above 320 rows NCCL adds them: each GPU rounds its part once and each of the seven
  additions rounds again, so a sum is 2.0 (experts) to 2.4 times (attention) less exact (with the random parts of that
  comparison 2.5 and 2.2). Parts and running
  sums must stay below FP16's 65,504. In 117,523 rows of texts, markup, rare characters and images attention's reached 797 and the
  experts' 22,604, so the experts' parts cross the links divided by 8 (`EXPERT_SCALE` in `collectives.py`) and the sum is multiplied by 8.
  That costs precision only below 0.0005, at most 2.4e-7 a rounding. A sum that still overflowed would stop the server in the next layer,
  whose kernels refuse values that are not finite; after the last layer it would fail its request.
- **Chunks and units.** A prompt runs in chunks of up to 8,192 rows. Each chunk is cut into groups of half layers, and decoding
  continues between the groups. The scheduler aims at gaps of at most 160 ms between a stream's tokens. A prompt that arrives beside
  replies has its first group launched before their next round, unless another prompt's group just ran; there is one group at most
  between two rounds.
- **The last 20 layers** run only the last rows before a position that a later forward continues from: 640 to layer 35 and 509 in the last four
  ([prompt rows](../records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24)).
- **Split by rows.** From 576 rows on each GPU takes an eighth of the rows. The ranks exchange expert numbers and probabilities
  before each one translates them to its own experts, for text and for images.
- **Routed experts.** From 128 rows on they are matrix products grouped by expert, on 1Cat's fork of TurboMind. One launch on the
  GPU gives every route its place in its expert's group; the host waits for nothing. ProviderOne's kernels decode the stored weights
  exactly in the registers of the threads that multiply them, with FP32 gate and up. The product of gate and up ends in the activation,
  and a token's routes are added to the shared expert's row in the buffer that crosses the links. An expert's rows
  fill tiles of 48 rows; the rest takes one of 8, 16, 32 or 48. The height does not change a bit of the result.
- **Attention** is one fused sparse kernel at eight heads a rank; the dense products restore Q5_K with exact FP32 coefficients. A
  step of up to 112 rows, such as a short message behind a chat, spreads each
  token over several blocks and turns the output in the same launch, as decode rows do; a step of more rows gives each token one
  block and turns the output in a launch of its own. The first text chunk of a new chat is an exception if it has 9 to 1,023 tokens:
  its attention reads other formats.

### Order of prompts

Prompts take turns, also in the middle of a chunk. A chunk pauses for other prompts in groups of about 80 ms when nothing decodes, with
at most two groups launched ahead and at most three chunks paused. A paused chunk keeps its own tensors and slot, so the order changes
no result.

- Foreground prompts go before background ones. Within a class the prompt with the fewest tokens left goes first, so a short message
  passes a long prompt.
- No prompt is held forever: those that shorter ones pass share one third of their class's prompt time, taking turns, however many
  short ones arrive.
- Beside a decoding foreground stream, background prompts get 10% of the wall time in 40 ms groups, with 400 ms saved up for a short
  one. While foreground prompts wait they get 10% of the prompt time.

What this changed: the first token of a 100-token message, while a 60K prompt fills, comes after 0.31-0.35 s instead of 0.63-1.54 s;
the 60K prompt beside an endless flow of 2K prompts takes 41.4 s instead of 19.5 s
([all measurements](../records/deepseek-v41-v100-diary.md#order-of-prompts-2026-12-24)).

### Kept prompts

**On the GPUs** a prompt keeps points from which a later prompt can go on:

- its first eight message boundaries within the first 32,768 tokens, at least 256 tokens apart. Sub-sessions of an agent that share the
  system prompt, tools and instructions can start after the last message they have in common. Each such point costs one more prompt
  forward on a cold prompt (about 0.21 s);
- its last three message boundaries;
- a point 65,536 tokens after the one before, where a long message has no boundary. It limits what a change inside such a message
  costs, or a prompt that was cancelled and sent again;
- its exact end, and the end of the reply. If the next turn repeats the reply as generated, it goes on after it;
- for a thinking prompt without tools, one token before its end, if that is at least 256 tokens past the previous point. The next turn
  writes `</think>` where the prompt ended in `<think>`, so the exact end does not fit it.

The points of the newest turn, and those that another conversation started from, are evicted last. Evicted points move to host memory
and come back byte for byte. There a chat stays as many times longer as it has more tokens, and older copies of a chat go before any
other chat ([the order](../components/deepseek-v41-prefix-cache.md#what-leaves-host-memory-first)). The whole contract: [prefix cache notes](../components/deepseek-v41-prefix-cache.md). Measured:
[an agent session, and the thinking point](../records/deepseek-v41-v100-diary.md#kept-points).

**Drafting after a cached turn.** The drafter needs the last 128 hidden rows of layers 37 to 39, which kept prompts do not store. A
turn that goes on in its own slot still has them in the slot's draft ring and drafts at once. A turn that starts in another slot, or
comes back from host memory, starts with an empty window that fills while it decodes (`dspark_fallback=partial_window` in the draft
trace). Measured: [tokens per second in both cases](../records/deepseek-v41-v100-diary.md#drafting-after-a-cached-turn).

**The text of a growing conversation.** With tools, or with thinking off, a prompt that ends in a user message or tool results is the
exact start of every later prompt of its conversation. The server keeps the token ids of the last 64 such prompts and renders and
encodes only the messages after them, for `/v1/tokenize` and chat requests alike. The ids are those of a whole render. The whole prompt
is rendered again after edited messages, other tools or options, recalled reasoning that changed since, or several tool results after a
reply without calls. On one CPU core of the V100 host (2026-12-24, synthetic agent turns) this took 9 ms instead of 24 at 57K tokens,
23 instead of 78 at 205K, and 72 instead of 250 at 705K.

**A long new message** is encoded in up to eight pieces at once, each from the start of a line to the end of one. The tokenizer's rules make
the ids those of the whole text. A file of 17,000 tokens took 26 ms instead of 57 on eight busy CPU cores, one of 70,000 tokens 87 instead of 220
(2027-01-01). In a server a message of 16,000 tokens was ready after 25 ms instead of 45, one of 64,000 after 64 instead of 172.

**The body of a long chat** holds the whole chat with every turn, and twice where the client counts the prompt first. The server keeps the parsed messages
of the last 8 chats whose bodies have 128 KiB to 8 MiB (32 MiB together) and parses only what stands behind them. At 300,000 tokens a turn that is counted first is prepared
in 2 ms instead of 16 (2027-01-01). Bodies with images inline are read whole.

## Quality gate

What a release must pass is in the [testing methodology](../testing-methodology.md#4-output-quality): 169,390 known tokens forced
through real decode rounds, the new version against the one in use (upper end of the 95% interval below +0.002 nats a token) and
against the first release (below +0.005). The result of each change is in its section of the
[diary](../records/deepseek-v41-v100-diary.md).

Checks from before this gate, with the served harness and corpora v1 and v2:
[diary](../records/deepseek-v41-v100-diary.md#quality-checks-with-the-served-harness). The largest one compared 268 documents and found
the corrected source 0.00190 nats a token worse on prompts than the one before it, within the 0.005 margin of the time; for prompts of
1,024 tokens and more the interval reached beyond that margin.

## Diagnostics (never for serving or benchmarks)

Environment variables, read at startup:

| Variable | What it does | Limits |
| --- | --- | --- |
| `PROVIDERONE_DS41_DRAFT_TRACE=1` | completed requests log why they drafted or not: `ordinary_decode`, `partial_window`, `insufficient_draft_room` and the blockers of the request. No prompt or tool content | |
| `PROVIDERONE_DS41_DRAFT_DETAIL=1` | `/stats` gains `dspark.detail`: by width, how many drafts were judged and kept at each depth, split by the age of the draft window and by how drafts were chosen. `copies`: while a reply follows text staged behind it, how often a draft leaves that text although it was right, and, behind 16 or more matching tokens, how many of the drafter's five were kept and how many tokens the text itself would have given. The `done` line of a request gets its own counts. No prompt or reply content | host counters only |
| `PROVIDERONE_DS41_EXPERIMENT_DRAFT_REJECTION=0` | drafts of sampled streams are verified by the keyed draw instead of [rejection sampling](#rejection-sampling-of-drafts). `block` is the default | with `0` a sampled reply is the undrafted one of its seed again; about 3% fewer sampled tokens/s |
| `PROVIDERONE_DS41_EXPERIMENT_DRAFT_SHARPEN=X` | factor on the drafter's inverse temperature for drafts tested by rejection sampling. Default 1.07; `1`: none | from 0.5 to 1.25 |
| `PROVIDERONE_DS41_EXPERIMENT_DRAFT_STEER=X` | what the staged copy's next token gains in the drafter's scores while the drafts follow the copy, for drafts tested by rejection sampling. Default 4; `0`: none | from 0 to 16 |
| `PROVIDERONE_DS41_DRAFT_RECORD=8` | of the frames with drafts tested by rejection sampling, every 8th (any number; `0`, the default: none) is read once more on the GPUs. `/stats` gains `dspark.record`: what drafters of another temperature, or ones drawn to a staged copy, would have kept, and the confidence beside the true chance to be kept, by draft position. Replies are bit for bit the same. Sums only, no tokens. [`draft_decisions.py`](../../tools/ds41_checks/README.md) reads it | refused with `PROVIDERONE_DS41_EXPERIMENT_DRAFT_REJECTION=0`; a recorded frame has two launches and one small all-gather more (estimated 40 to 70 us, not measured yet), and 2 MB a GPU |
| `PROVIDERONE_DS41_SCHED_TRACE=1` | prints the scheduler's layer groups and their costs | |
| `PROVIDERONE_DS41_ENGRAM_TRACE=FILE` | rank 0 appends each forward's Engram row numbers to FILE | **disables the decode graphs**, which the shared pool needs: add `--no-graphs`, or the start is refused |
| `PROVIDERONE_DS41_SMOKE_LAYERS=N` | loads only the first N layers (1 also skips the Engram table), to test the plumbing. Outputs are meaningless | needs `--no-expert-balance`, and `--kv-dtype bf16` or `--no-graphs`: the shared pool refuses it |
| `PROVIDERONE_DS41_TEST_EXPERT_REBALANCES=N` | moves one pair of experts of layer 0 about once a minute under load, up to epoch N | saves test placements: give it its own `--expert-balance-state` |

The settings that change drafting are under [test settings](#test-settings), those of the 128K experiment
[there](#the-compact-128k-text-profile).
