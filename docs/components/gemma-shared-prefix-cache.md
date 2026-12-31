# Gemma shared-prefix cache (one GPU)

How Gemma 4 26B on one GPU keeps the state of earlier prompts and replies, so that a later request with the same beginning computes only what is new.

| | |
| --- | --- |
| Code | `src/providerone/families/gemma4/cuda/prefix_archive.py` (GPU copies), `src/providerone/engine/prefix_blocks.py` (index and byte accounting, without Torch) |
| Used by | Gemma 4 26B on one GPU, on by default. It serves on the GB10 since 2026-11-11 |
| Setting | `--prefix-cache-bytes N`; `0` turns the cache off |
| Not this cache | the slot cache of Gemma on eight V100s, see [the last section](#the-slot-cache-of-eight-v100s) |

## What it does

- Request A has 100,000 input tokens. Request B has 50,000, and its first 20,000 are the same as A's. B reuses those 20,000 and computes 30,000.
- A's next turn reuses A's input and A's finished reply.
- Shared beginnings are stored once, not once per conversation.
- Equal text after a different beginning is not reusable.

A hit is copied from the archive into the working state of the engine. The copy costs GPU time; this is not a zero-copy design.

## Size and eviction

- The only limit is bytes. There is no limit on the number of prompts. Tensors, index metadata and temporary copies all count.
- Without the flag the budget is three times the state of a full context. Startup reserves it together with the rest of the memory plan.
- With an explicit size, the server keeps the requested context (or the native one) and refuses to start if both do not fit.
- Under pressure the store first drops state that no complete conversation end needs, then whole inactive conversation ends. State that a request reads
  is never dropped.
- `/stats` shows sizes, evictions and the last lookup ([fields](../api.md)).

Tested budget: 12,667,846,656 bytes. Very small budgets are untested; 20 MiB passes the startup check but cannot hold one group of 1,024 rows, and
the request then fails.

## What a change must keep

1. **A hit needs every part.** Full-attention rows, the sliding window's rows, the drafter's rows and the last hidden row live in separate groups
   that can be dropped separately. A cut counts as a hit only if all groups the model needs there are present.
2. **Token and media identity decide the match.** The same image placeholder tokens with other pixels are another prompt.
3. **Only accepted tokens enter the archive.** Rejected drafts never do. The rows come from the ordinary prompt arithmetic.
4. **A chat reply is stored as the next turn will render it,** with the same template, tokenizer and media preparation as an incoming request. A template
   that drops reasoning changes those tokens. A raw completion is stored once after delivery. One request never does both.
5. **Pins end after the GPU is done.** Read and write leases close only after the event of their copies has completed.
6. **Capacity problems are misses; failures are not.** If the budget cannot pay for a lookup or a copy, the request runs cold. If a copy or a fence fails,
   the archive stops and keeps its owners.
7. **The target state stays unusable until a restore is complete** for target and drafter together.
8. **Eviction accounts before it allocates.** Metadata is priced before a mutation.

Tests: `tests/test_prefix_blocks.py`, `tests/test_gemma_prefix_archive.py`, `tests/test_gemma_prefix_ranges.py`, `tests/test_gemma_frontier_retention.py`,
`tests/test_cuda_canonical_publication.py`. The tools `tools/gemma_shared_prefix_*_qualify.py` check a running server: reuse, protocol, media,
cancellation, a full context and timing.

## Measured on a GB10, 2026-11-11

- Function: every check of the seven stages passed, and all output tokens were equal to the earlier four-entry cache.
- Repeated 64K prompts reused all 65,536 tokens in 1.63 to 2.23 seconds. The first time they cost about 33 seconds.
- Cost: 17 of 18 median request times were slower than with the old cache, by up to a factor of 1.15936, each from two observations.

The cache was chosen for what it can reuse, not for speed on short tests.
[Full results and the development log](../records/gemma4-cuda-validation.md#gemma-text-moved-from-the-component-pages-2026-12-25).

Related designs: [vLLM prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/),
[vLLM hybrid cache manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/),
[SGLang radix cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py).

## The slot cache of eight V100s

Gemma on eight V100s (`--tp 8`) uses another store: kept points in the slots of the KV cache, with a host-memory tier. It shares its code with Flash Next and
DeepSeek-V4.1 and is described in [Kept-point prefix cache](deepseek-v41-prefix-cache.md).
