# Experts in system RAM

A mixture-of-experts model uses only a few experts per token. `--vram-experts` keeps all of them in system RAM and a cache of the busy ones on
the GPU, so that a model fits on a card that is too small for it. It adds capacity, not speed: a model that fits completely runs faster
without it.

- [Requirements](#requirements), [start](#start), [settings](#settings)
- [How the space is divided](#how-the-space-is-divided)
- [Measured](#measured) on a 16 GB card
- [Two or more GPUs](#two-or-more-gpus): expert ranks
- [How it works](#how-it-works) and [tests](#tests), for developers

## Requirements

| | |
| --- | --- |
| Models | Qwen3.8 Flash Next in MLX 4-bit (groups of 32), EXL3 or NVFP4; Qwen3.6 MoE in compressed-tensors NVFP4 ([its limits](qwen3.6-moe.md)) |
| GPU | compute capability 8.9 or newer, with memory for everything except the experts |
| System RAM | room for **all packed experts**, plus loading and the n-gram table's pages |
| Not possible | `--tp` above 1; `--ple-on-ssd` with an EXL3 pack |

On a GPU that shares memory with the CPU, such as a GB10, the feature gains nothing: both copies need the same memory.

## Start

```bash
providerone serve /models/Qwen3.8-Flash-Next-exl3 \
  --backend cuda --vram-experts auto \
  --context 2048 --parallel 4 --kv-dtype int8
```

With a fixed cache size, and the n-gram table read from disk:

```bash
providerone serve /models/Qwen3.8-Flash-Next-MLX-4bit-MTP \
  --backend cuda --vram-experts 8 --ple-on-ssd \
  --context 32768 --parallel 4 --kv-dtype int8
```

A context that does not fit stops the start; a shorter `--context`, fewer requests or a smaller KV format makes room.

## Settings

| Setting | Meaning |
| --- | --- |
| `--vram-experts GIB` | Size of the expert cache on the GPU, rounded down to whole experts. |
| `--vram-experts auto` | Takes what is left after weights, KV, workspace and a margin of 512 MiB. Refused on GPUs with shared memory. |
| `--vram-experts-pin off` | Default: experts stay in ordinary memory and pass through a small pinned buffer. |
| `--vram-experts-pin auto`, `on` | Pins all experts, so uploads are direct. `auto` falls back to ordinary memory, `on` stops if pinning is not possible. |
| `--kv-full-windows N` | With `auto`: reserves fewer full contexts than requests, which then share the rest. Requests can wait. |
| `PROVIDERONE_CUDA_MEMORY_RESERVE_GIB` | GPU memory to leave free instead of the 512 MiB margin; `0` removes it. |
| `PROVIDERONE_CUDA_MEMORY_LIMIT_GB` | Upper limit for all GPU memory of the server. |
| `PROVIDERONE_MEMORY_RESERVE_GIB` | System RAM to leave free. |
| `PROVIDERONE_PACKED_EXPERT_CACHE` | MLX 4-bit only: keeps packed experts on disk between starts ([setup](../components/packed-expert-cache.md)). |

## How the space is divided

The cache size is chosen once at startup and printed. It does not change while the server runs. The server first reserves KV for the configured
context and requests, kept prompt states, MTP and prompt workspace. The cache gets the rest.

Only experts can move to system RAM. If the other weights and one context do not fit, the server does not start. The choice of experts, precision and
results are the same as with all experts on the GPU.

## Measured

RTX PRO 2000 Blackwell (16 GB) with 64 GB of RAM, `turboderp/Qwen3.8-Flash-Next-exl3` revision `65c89531`, INT8 KV, a 2,048-token context,
four slots, YaRN factor 2, warm prompts, 64-token replies, October 2026. The experts took 28.82 GiB of RAM, the automatic cache 5.36 GiB of GPU memory.

| Workload | Tokens per second |
| --- | ---: |
| One request, no drafts | 11.74 |
| One request, MTP drafts | 21.94 |
| Four requests, MTP drafts, together | 82.39 |

Startup took 241 to 244 s. System RAM peaked at 46.6 GB. All 308 replies equaled the reference. Long prompts touch most experts, so prompts are
much slower than with resident experts. Filled long contexts were not measured.
[Conditions and earlier runs](../records/measurement-archive.md#current-default-prefetch-reference).

## Two or more GPUs

`--expert-ranks N` (up to 4) splits the routed experts over the GPUs of one machine. Rank 0 keeps everything else and serves HTTP; the other
ranks only hold experts. It needs `--vram-experts` and works with MLX 4-bit and NVFP4; EXL3 is refused. The code is checked on one GPU and
on the CPU; a run on two real GPUs is still missing ([setup and scope](../records/desktop-report-remediation.md)).

## How it works

Code: `src/providerone/cuda/host_experts.py`, `src/providerone/cuda/expert_cache.py` and `src/providerone/cuda/exl3/`.

- **Loading.** Experts are read and packed a few at a time and never pass through the GPU as a whole. Bytes and precision of the checkpoint are
  kept: MLX groups are only reordered, EXL3 trellis streams stay compact, and NVFP4 codes and scales are permuted.
- **What stays on the GPU.** The shared expert lives in the cache for MLX and EXL3, and in fixed GPU memory for NVFP4. The MTP head's routed experts
  are part of the RAM copy when drafts are on.
- **Cache.** One pool serves all layers. Experts are kept by use, with counters that age, then by recency and slot number. Any expert can be chosen;
  the router does not know the cache.
- **More experts than slots.** A prompt can need more experts than fit. Its work then runs in waves, and the weighted sum runs once at the end.
- **Cells.** EXL3 cells have the size of the largest expert. If all routed experts have one size and the shared ones a larger one, both get their
  own cell size, which fits more experts.
- **Order and failure.** CUDA events order uploads and use. RAM copies never change after loading. A failed upload stops the cache instead of leaving
  half an expert.
- **Graphs.** Forwards with experts in RAM run without captured CUDA graphs.
- **N-gram pages.** Pinning the n-gram table is optional. Startup pins it only if RAM and every container limit leave room; otherwise the pages
  can be evicted.

The GPU could also read experts directly from mapped RAM, without an upload. That may pay for an expert that is used once, and costs more for one
that is used again. It was not built or measured; the kernels use one weight tile for up to 16 decode rows or 64 prompt rows
([NVIDIA's advice](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#zero-copy)).

## Tests

CPU:

```bash
python3 -m pytest tests/test_ram_experts.py tests/test_host_experts.py tests/test_expert_cache.py \
  tests/test_exl3_host_experts.py tests/test_exl3_ram_admission.py \
  tests/test_exl3_read_recorder.py tests/test_exl3_scale_boundary.py -q
```

On a supported GPU, in the [verification image](../../deploy/gb10/README.md):

```bash
python3 -m pytest tests/cuda/test_host_experts.py \
  tests/cuda/test_expert_cache.py tests/cuda/test_flashnext_ram_experts.py \
  tests/cuda/test_exl3_host_cache_cuda.py tests/cuda/test_flashnext_exl3_ram_engine.py -q
python3 tools/bench_ram_expert_startup.py --repeats 9
python3 tools/bench_ram_expert_policy.py --repeats 9
```

The two tools use synthetic experts and compare startup and cache policies. For a real decision, measure the real model on the target machine:
cold and warm prompts, first token, decode, p99 stalls, cache hits and bytes copied.

Results: [validation receipt](../records/receipts/ram-experts-validation.json), [optimization validation](../records/optimization-validation.md),
[older text of this page](../records/measurement-archive.md#text-moved-from-recipe-and-component-pages-2026-12-25).
