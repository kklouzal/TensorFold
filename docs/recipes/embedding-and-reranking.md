# An embedding model and a reranker beside the main model

One server can answer `/v1/embeddings` and `/v1/rerank` next to its chat routes. The two extra models live in the same
processes and on the same GPUs as the main model, split over all of them.

| Job | Model | What it takes |
| --- | --- | --- |
| Embeddings | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (`embedding_gemma2`) | text, images, sounds, videos, and mixtures in one vector; up to 8,192 tokens an input |
| Reranking | [Qwen3-Reranker 0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (`qwen3`) | a query, documents and an optional instruction; up to 40,960 tokens a pair |

Main models that can have them beside: DeepSeek-V4.1 and Gemma 4 26B-A4B on eight V100s (`--tp 8`). Every other launch
refuses the flags.

**State:** measured beside DeepSeek-V4.1 on eight V100s ([below](#measured)). Beside Gemma 4 it has only run in tests on a CPU.

## Launch

Add the flags to the main model's command, after the main model:

```bash
providerone serve MAIN_MODEL ... --tp 8 --embedding-model --rerank-model
```

A flag without a directory serves the model of the table above. The first start downloads it from Hugging Face (1.5 GB and 1.2 GB, no
account needed) into the Hugging Face cache, in exactly the version that was measured here; later starts use that copy and no network.
With a directory, `--embedding-model /models/embeddinggemma-2`, the server uses that checkpoint and downloads nothing.

**In a container** the cache must outlive it, and `HF_HUB_OFFLINE=1` forbids the download. For DeepSeek-V4.1,
[`serve.sh`](../../deploy/v100/ds41/README.md) takes care of both: set `DS41_EMBEDDING_MODEL=default` and `DS41_RERANK_MODEL=default` in
`ds41.env`. For Gemma 4 see the comment in [`compose.gemma4.yaml`](../../deploy/v100/compose.gemma4.yaml). Elsewhere mount a folder and
point `HF_HOME` at it.

| Flag | Meaning |
| --- | --- |
| `--embedding-model [DIR]` | serve EmbeddingGemma 2, from this directory or downloaded |
| `--rerank-model [DIR]` | serve a Qwen3-Reranker, from this directory; without one the 0.6B, downloaded |
| `--embedding-name`, `--rerank-name` | their model ids; default: the directory's name, `embeddinggemma-2` and `qwen3-reranker-0.6b` for downloaded ones. `/v1/models` lists them |
| `--embedding-image-tokens` | tokens an image may take: 70, 140, 280, 560 or 1120 (default: 1120, the finest detail). `detail: "low"` in a request asks for at most 280 |
| `--companion-share` | the part of the GPUs' time both models together may take while the main model replies (default: 0.33) |

With `--vision --vision-urls` (DeepSeek-V4.1 only), embedding requests may also name public HTTPS images and videos. Requests and
replies: [API reference](../api.md#embeddings-and-reranking).

## How they share the GPUs

- **The main model goes first.** After each of its rounds, the other two get at most one slice of about 16 ms of GPU time.
  Then the main model has the GPUs alone until their share of the time is back at `--companion-share`. A long document or
  a large batch is cut between layers. One layer is the smallest cut: for rerank pairs far beyond 8,192 tokens it may take
  longer than a slice, because the attention's work grows with the square of the length.
- **Beside a prompt that is still being read,** the scheduler aims at a gap of 160 ms between a reply's tokens. While
  embedding or reranking work waits, it cuts the prompt's part of that gap shorter by a slice: the gap stays, the prompt is
  read more slowly ([measured](#measured)).
- **Nobody replying:** slices follow each other at once, never more than about 60 ms ahead, so a new prompt waits for little.
- **One process, one queue.** A second server on the same GPUs would need its own CUDA context, its own cross-GPU
  connections and its own reserve of memory, and nothing would order its work against the main model's rounds.
- **Batches.** Inputs run together, end to end without padding, up to 8,192 tokens. A request is answered as a whole, so its inputs run
  longest first, which leaves the fewest rows free. Other callers' inputs join where they are not much longer, or fit what is left; a search
  behind a list of documents has a place in the next pass. The two models take turns. The documents of a rerank request begin with
  the same tokens, the instruction and the query: a batch computes those once.
- **A long batch's rows are cut into lanes,** of 512 to 8,192 tokens. An input lies in one lane, so 512 hold one text of 280 tokens and 2,048 hold
  seven; but attention looks at whole lanes and takes longer in wide ones. Startup measures every width, and a batch takes the one
  that gets most tokens done in a millisecond.
- **Small requests overtake long passes.** A list of documents can run as one pass of up to 8,192 rows, three slices long. A request of at
  most 512 tokens does not wait for its end: it runs at the start of the next slice, in every other slice at most, so that the long pass
  always goes on.
- **Common sizes are recorded.** Startup records the whole computation as CUDA graphs for one row of 32 (embedding only), 64, 128,
  256, 512, 1,024 and 2,048 tokens, four rows of 512 and two of 1,024. A row holds any inputs that fit. The next pass is the one that is
  measured to get most tokens done in a millisecond, a recording or the layers launched one operation at a time; but where one recording
  holds everything that waits, it runs if that takes no longer than several passes would. Each of a recording's one to three parts fits a
  slice. A kind that was slow for a moment is tried again.
- `/stats` counts requests, tokens, batches and GPU time of each under `companions`.

## Measured

DeepSeek-V4.1 on eight V100s at 200 W, 2026-12-30 (UTC), both models loaded, `--companion-share 0.33`. The replies' speed beside searches at
eight and sixteen replies and beside reranking, documents and bulk was measured before texts were packed end to end and the recorded sizes
grew to 2,048 tokens. Since then a rerank request or a batch of texts takes less GPU time, so today they are probably smaller; not measured again.

**Nothing else running** (median): a short text 6 ms, 128 tokens 7 ms, 512 tokens 11 ms, 513 tokens 14 ms, an image at 1,120 tokens
250 ms (one build earlier); 17 short texts at once 12 ms, 64 of them 26 ms (2026-12-31); seven documents to rerank 11 ms, twenty 18 ms. Sixteen clients
with short texts: 692 requests a second.

**While documents are indexed** (2026-12-31, lists of 100 texts of 50 to 500 tokens without a pause; medians):

| Replies beside it | Lists a second | A search, seven a second | Seven documents to rerank |
| --- | --- | --- | --- |
| none | 6.7 | 34 ms | 40 ms |
| 2 | 2.2 | 53 ms | 67 ms |
| 4 | 2.2 | 61 ms | 62 ms |

**Requests with text**, about 280 tokens a text of 1,000 characters (2026-12-31, medians, nobody replying and beside two replies): 32 texts 79 and 228 ms, 100 texts 207 and 632 ms;
50 documents of 160 characters to rerank 47 and 124 ms, 20 of 1,600 characters 117 and 352 ms.

**The main model's reply speed beside traffic**, against the seconds before and after it in the same replies:

| Traffic | 4 replies | 8 replies | 16 replies | The traffic's own median |
| --- | --- | --- | --- | --- |
| 7 searches (one short text) a second | -2.9% | -4.2% | -2.8% | 33 to 51 ms |
| 20 documents to rerank, three or four times a second | -19% | -11% | -15% | 0.16 to 0.21 s |
| documents to embed, without a pause | -21% | -20% | -23% | 0.60 to 0.69 s for 16 |
| short texts to embed, without a pause | -23% | -20% | -20% | 0.52 to 0.56 s for 256 |

The searches beside four replies are the mean of 30 turns (the time of a round, standard error 0.1%), beside eight and sixteen of four turns,
the others of two. A search takes 4 ms of the replies' time, its own GPU time. Few replies' speed changes by 5 to 10% with their text from one turn to
the next, so the other figures at four and eight replies are rough. Loaded but without traffic, an earlier build cost 0.5% at one reply
and 1.1% at eight (greedy, one run each), which is within the runs' differences.

**Beside a new prompt of about 100,000 tokens and four replies**, documents to embed without a pause: 99% of the replies' gaps stayed under 164
and 172 ms (162 and 171 ms without them), and the prompt took 12.8 to 13.3 s instead of 10.6 to 10.9.

**Chat memory:** the weights (319 MiB a GPU) and the recorded passes (234 MiB) are not there for chats: together about 6% of the pages.

## Format

The weights are used in FP16. The conversion from the published BF16 loses nothing but parts of values below
0.00006, by at most 0.00000003; the loader checks every matrix for that. The V100's tensor cores multiply FP16 only; every
product adds up in FP32, and everything between the products (residuals, norms, positions, softmax) stays FP32. EmbeddingGemma 2's
card warns against FP16 activations, which could overflow: here only the operands of a product are FP16, and the largest seen in
tests on a CPU was 4,154, where FP16 holds up to 65,504. Beside DeepSeek-V4.1 the parts of a text layer's output that the GPUs add up
are FP16 too, where the sum goes through NCCL. Over 123 texts and passages no part or sum exceeded 50 (embedding) and 8,102
(reranker), and the order of 24 ranked lists and 24 searches stayed the same. The image and sound encoders add up in FP32.

What other formats would have cost, measured on a CPU against the official FP32 model:

| Format of the weights | Embeddings: lowest similarity | Embeddings: same 10 best of a search | Reranker: mean change of a score | Reranker: same order |
| --- | --- | --- | --- | --- |
| **FP16, sums in FP32 (used)** | 0.999996 | 100% | 0.00003 | 100% |
| BF16 throughout (as published) | 0.998461 | 99.5% | 0.00083 | 75% |
| 8-bit | 0.999292 | 99.3% | 0.00149 | 75% |
| 4-bit | 0.953648 | 84.3% | 0.02132 | 8% |

Embeddings: texts in several languages, long documents, images, sounds and mixtures; 40 searches. Reranker: 96 pairs,
"same order" is the share of queries whose whole list kept its order. A smaller format saves memory these models hardly use and has
no faster arithmetic on a V100.

## Memory

About 318 MiB on each of eight GPUs: 213 MiB for the embedding model with its image and sound encoders, 105 MiB for the
reranker. The word tables stay in host RAM. The memory for chats shrinks by that much, and by what the recorded passes of short
texts keep: 234 MiB on each GPU. Startup prints both.

Working memory is shared with the main model's prompts, because the two never compute at the same moment. Startup runs every part
at its longest input and prints the peak. The largest is a 40,960-token rerank pair's, 471 MiB. DeepSeek-V4.1 stops if the peak exceeds its prompt reserve; Gemma 4 leaves that much more room free.
Between two slices, a running input keeps up to about 200 MiB beside whatever the main model computes. Two new
1,040,000-token prompts, two running replies, four images and rerank pairs of 38,000 tokens at once left at least 680 MiB free
on every GPU, with a pool larger by 617 pages (32 MiB) than today's.

In host RAM, the decoded images, sounds and videos of all embedding requests in progress take at most about 4 GiB: 140 images at
1120 tokens, or 550 at 280. A request beyond that gets HTTP 503.

## How a model is split

Every GPU holds an equal part of each matrix and computes with it; two sums a layer join the parts (five in the
sound encoder). EmbeddingGemma 2 has 4 attention heads for text and 12 for images, which do not divide by eight. Where GPUs have
to share a head, each holds its weights and computes other rows of it.

Checked with eight simulated GPUs against the official code: texts, a 6,250-token document, images, sounds and mixtures
have a similarity of at least 0.99999; reranker scores differ by at most 0.0013.
