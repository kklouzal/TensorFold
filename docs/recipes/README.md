# Recipes: which model runs on which GPU

One page per model family: which checkpoints load, how to start the server, which settings matter, and what was measured.
`providerone models` prints the families of your installation, and `providerone info MODEL` says which family serves a checkpoint.

## Find your model

| Model and recipe | Weights | GPUs | Drafts | Images | Several requests | State |
| --- | --- | --- | --- | --- | --- | --- |
| [DeepSeek-V4.1-Flash](deepseek-v41-v100.md) | GGUF | eight V100 32 GB | DSpark | yes | up to 16 | in daily use |
| [Gemma 4 26B-A4B](gemma-4.md) | compressed-tensors or [ModelOpt](gemma-4-26b-modelopt.md) NVFP4, MLX 4-bit | one | DFlash | yes, and video | no | NVFP4 in daily use on a GB10 |
| [Gemma 4 26B-A4B](gemma-4.md#eight-v100s-tp8etp4) | compressed-tensors NVFP4 | eight V100 32 GB | DFlash, copies | yes, and video | up to 32 | paused since 2026-12-20 |
| [Gemma 4 E2B](gemma-4-e2b.md), [E4B](gemma-4-e4b.md) | BF16; mixed NVFP4 and BF16 | one GB10 | DFlash2; EAGLE3 or the assistant model | yes, and audio | no | need an older image |
| [Gemma 4 31B](gemma-4-31b.md) | NVFP4 | none | none | no | no | does not load |
| [Qwen3.8 Flash Next](qwen3.8-flash-next.md) | MLX 4-bit, NVFP4, EXL3 | one; two for MLX | own MTP head | [yes, and video](flash-next-vision.md), one GPU | yes | works |
| [Qwen3.8 Flash Next](qwen3.8-flash-next.md#eight-v100s-gguf) | GGUF | eight V100 32 GB | DSpark, DFlash2, MTP | with a [media profile](../components/sm70-vision.md) | up to 32 | paused since November 2026 |
| [Qwen3.8-27B and other dense Qwen3.5/3.8](qwen3.8-27b.md) | MLX 2 to 8-bit, NVFP4, FP8, EXL3 | one; two for MLX | DFlash2 | [yes](../vision.md), not NVFP4 | yes | works |
| [Qwen3.6-35B-A3B](qwen3.6-moe.md) | MLX 4-bit, NVFP4 | one | own MTP head; DFlash for NVFP4 | no | yes | works |
| [GLM-5.3-Flash](glm-5.3-flash.md) | MLX 4-bit, EXL3 4-bit | two | own MTP head, DFlash2 | no | no | works |
| [Nemotron 3.5 Lightning](nemotron-3.5.md) | MLX 4-bit | one or two | own MTP head | no | no | works |

Beside DeepSeek-V4.1 or Gemma 4 on eight V100s, the same server can run [an embedding model and a
reranker](embedding-and-reranking.md).

"Works" means: the lane was checked on real weights at the date given in its recipe. It is not in daily use here.

## Which GPU is new enough

| GPU | Compute capability | What runs |
| --- | --- | --- |
| Blackwell: DGX Spark (GB10), RTX 50, RTX PRO | 12.x | everything in the table except the V100 rows |
| Ada (RTX 40), Hopper and other cards from 8.9 to 10.x | 8.9 to 10.x | MLX and EXL3 weights. NVFP4 weights of the 27B and Flash Next, with BF16 instead of FP4 activations. Not the NVFP4 checkpoints of Gemma 4 and Qwen3.6 |
| RTX 30 and other cards from 7.5 to 8.8 | below 8.9 | nothing |
| V100 | 7.0 | only the rows that name eight V100s |

Most lanes were measured on the GB10 and on Blackwell cards; each recipe says where. The NVFP4 math for older cards was never run on such a card.
The limits come from `src/providerone/cuda/build.py` and `precision.py`.

If the experts of a mixture-of-experts model do not fit your card, keep them in system RAM: [`--vram-experts`](ram-experts.md) works for
Flash Next and for the NVFP4 checkpoint of Qwen3.6.

## Guides for all families

| Page | For |
| --- | --- |
| [CUDA guide](cuda.md) | formats, prompt precision, NVFP4 precision, memory limits, cache memory |
| [Quantization](../quantization.md) | formats of MLX weights, and making your own |
| [EXL3 weights](exl3.md) and [EXL3 experts](exl3-universal-experts.md) | the shared reader: file format, use in code, speed |
| [Adding a CUDA family](adding-a-cuda-family.md) | writing support for a new model |

## The contract

- **Greedy** replies are the same with and without drafts. Exception: DeepSeek-V4.1 on V100, which has
  [its own rules](../api.md#reproducibility-on-deepseek-v41-cuda) and a quality gate.
- **Sampled** replies with a separate draft model use rejection sampling: the right distribution, but other tokens than without drafts. Models with
  their own MTP head follow the sampling section of their recipe.
- **A fixed seed** with the same settings repeats a reply, also beside other requests or with a reused prompt.
- **Prompt reuse** needs exactly the same rendered beginning, model and cache format. A chat template that rewrites earlier messages prevents it.

## Measurements

The public benchmark command. `tools/bench_openai.py` contains its two prompts: a raw prompt for a Fibonacci function, and a chat prompt that asks how
matrix multiplication uses a GPU, with thinking off. Start a server with `--name bench`, then run from the repository root:

```bash
python3 tools/bench_openai.py http://127.0.0.1:8080 bench \
  --tokens 64 --reps 5 --temperatures 1.0,0 --output bench.json
```

The client warms each cell, uses seeds 1234 through 1238, and reports the median decode rate after the first token. Sampled cells use temperature 1, top-k 20
and top-p 0.95. It sends `ignore_eos: true`, so every reply has the full length. It measures speed; it does not prove that replies are equal.

Keep with a result: checkpoint and tokenizer revisions, runtime versions, number of GPUs, launch command and output hashes. Record cold, resumed and
post-restart requests separately. More: [benchmarking](../benchmarking.md), [testing methodology](../testing-methodology.md).

Many tables in the recipes come from the original project's releases. They describe that code and that hardware, not ProviderOne; each table says so
or gives its date.

## Kernel checks

- Compare one row alone with the same row in every window width, and the caches after a partial commit. They must be exactly equal.
- Include real head sizes, the boundaries of sparse attention, and concurrent streams of different lengths.
- Check model quality against a separate, trusted forward. Agreement with your own serial path does not prove it.
- After a change to a kernel or the runtime, make the serial references again.
- Time dependent operations and whole requests. A microbenchmark hides launch cost, cache effects and lost overlap.

## Older recipes

The recipes of the removed MLX backend, among them DeepSeek-V4-Flash and Ternary Bonsai 2, are in the
[Git history](https://github.com/kklouzal/ProviderOne/tree/ffc4fa7f6c3def9d8e046078994a702a37f8a5bd/docs/recipes).
