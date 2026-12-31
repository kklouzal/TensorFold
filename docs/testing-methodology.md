# Testing methodology

This is the authoritative guide for testing a change to ProviderOne. It applies to every contributor and every agent.
It says which tests a change needs, how each one is run and judged, and which mistakes have already been made.
The governing policy is in [`AGENTS.md`](../AGENTS.md); the way from an idea to a merged change is in
[CONTRIBUTING.md](../CONTRIBUTING.md); building, releasing and rolling back is in
[Releasing](development/releasing.md).

A change is judged on four independent questions. A good answer to one never pays for a bad answer to another.

| Question | How it is answered | Section |
| --- | --- | --- |
| Is it correct? | CPU tests, GPU tests against exact references, checks through a running server | [3](#3-correctness) |
| Is the output as good? | The same known text forced through both versions; loss per token, with its uncertainty | [4](#4-output-quality) |
| Is decoding faster, or at least not slower? | Variants that take turns in one server, or whole server sessions in the order A B B A | [5](#5-decode-speed) |
| Are prompts and waiting times as good? | Prompts alone, beside replies and beside each other; the gaps between tokens | [6](#6-prompt-speed-and-waiting-times) |

## 1. The rules in one page

1. **Write the pass rule before the run.** Which numbers, which limit, what happens on a miss. Put it in the ledger or at
   the top of the run script. A limit is never moved after a result is known.
2. **Every number needs its uncertainty.** "Uncertain" is not "equal" and not "a gain".
3. **A test must be able to fail.** Ask what the test would show if the change were broken. If the answer is
   "the same", it is the wrong test ([examples](#8-mistakes-we-have-already-made)).
4. **Compare like with like.** One difference between the arms. Same prompts, same chunks, same expert placement, same power
   limit, same warm-up, and nothing else on the GPUs.
5. **Single-kernel benchmarks only choose what to try.** Only a whole decode round in the real server decides. Kernels that
   won alone have lost in the server, more than once.
6. **Changed output is allowed; worse output is not hidden.** Equal bits are not required. If the bits change, the quality
   gate runs, on every release, and the loss is stated with its interval.
7. **Decode usually wins over prompt speed, but only after every situation was tested**: one stream and many, short and
   100K-token chats, a prompt beside replies, many prompts at once.
8. **Test the image that will be released**, built from a clean commit, not a working tree.
9. **Record failures and unrun checks.** A check that did not run is "pending". It is never a pass.
10. **Never run tests on a server that serves users**, and never share the GPUs with a build, a profiler or another test.

## 2. Which tests does my change need?

Find every row that fits. Tools are in [`tools/ds41_checks`](../tools/ds41_checks/README.md) unless a path is given.

| What changed | Correctness | Quality | Speed |
| --- | --- | --- | --- |
| Documentation, comments | links and commands checked | none | none |
| Host code only (API, scheduler text, logs) | its CPU tests; `smoke.py`; `prompt_features.py` for prompts, tools or images | none if every reply is bit-equal (`same_replies.py`) | `decode_sweep.py` at 1 and 8 streams if it runs per round or per token |
| Scheduling, chunking, admission | CPU tests; `prompt_rows.py`; `mixed_widths.py` | none if each row's result does not depend on the chunking; else the prompt pass of section 4 | `prompt_turns.py`, `fill_grid.py`, `sessions.py` |
| Prefix cache, persistence | CPU tests, `test_ds41_prefix_stream.py` on a GPU, `prompt_rows.py`; a stop, a start and a repeat of the same chat | `quality_eval.py cachecheck` if the resumed state changes | `prompt_turns.py` (`append`) |
| A decode kernel, same bits | its GPU test against the old kernel, bit for bit; `same_replies.py` | none (proved by equal bits) | variants in one server, or A B B A |
| A decode kernel, other bits | its GPU test against FP64: not less accurate than the old kernel | forced decode, old against new | variants in one server, or A B B A |
| A prompt kernel or what prompt rows compute | GPU test; `prompt_rows.py`; `draft_yield.py` | forced decode **and** the prompt pass; `forced_decode.py rows` when rows are left out | `prompt_turns.py`; the matrix |
| Drafting (draft rows, acceptance, drafter context) | `test_dspark_speculation.py`; `mixed_widths.py`; `draft_yield.py` | forced decode only if verify kernels change; drafting itself never changes which tokens are allowed | `decode_sweep.py` for tokens a second **and** tokens a round |
| KV format | GPU tests of encoder and readers against FP64; a new `KV_FORMAT` number | forced decode; long documents matter most | decode at several stream counts; KV pages |
| Memory reserves, pool sizes | start at full settings; the worst case (cold 1M prompts beside decoding) keeps the free-memory limit | none | none |
| Model file, drafter, converter | tensor-by-tensor comparison with the source | a new baseline: a different checkpoint is not a regression test | full matrix |
| Build, base image, CUDA or PyTorch version | all GPU tests; `smoke.py`; `mixed_widths.py` | forced decode | the matrix, A B B A |

A release runs the complete list in [Releasing](development/releasing.md#3-the-release-checks), whatever the change was.

### Tiers: spend GPU time where it decides

Every GPU test takes the server away from its users, so tests are ordered from cheap to expensive, and candidates share one
window.

| Tier | What | Typical time | Decides |
| --- | --- | --- | --- |
| T0 | CPU tests, reasoning from the source, emulation of a kernel on the CPU | minutes, no GPU | whether the idea can work at all |
| T1 | GPU tests and single-kernel benchmarks | seconds to minutes | whether it is correct; which variants go on |
| T2 | One server: variants taking turns, forced decode, served checks | 5 to 20 minutes each | adopt or reject one change |
| T3 | Whole sessions A B B A, the full matrix | an hour or more | releases that combine changes, base-image changes, final numbers |

Do not run T3 to answer a T1 question, and do not adopt a change on T1 evidence.

## 3. Correctness

### CPU tests

They run in the serving image without a GPU, against your working tree (the host needs no PyTorch):

```bash
# once per working tree: the package's small C module, as built for this image. Tests that open a real model file need it, on
# the CPU and on the GPUs. Git ignores it.
docker run --rm --entrypoint sh "$IMAGE" -c \
  'cd /opt/venv/lib/python*/site-packages && tar -cf - providerone/_fd_owner.abi3-*.so' | tar -xf - -C src

docker run --rm --network none --cpus 2 -v "$PWD":/src:ro -w /src \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/src/src -e CUDA_VISIBLE_DEVICES= \
  --entrypoint /opt/venv/bin/python "$IMAGE" -m pytest -q -p no:cacheprovider tests/test_FILE.py ...
```

- Name the files your change touches. `tests/` holds about a thousand entries; the whole suite takes too long to be a habit
  and is meant for cross-cutting changes. `grep -rl NAME tests` finds the files that use a function.
- If the image lacks `pytest`, install it into a folder outside the repository, mount that folder read-only and add it to
  `PYTHONPATH`.
- **Some tests fail without your change.** Known on 2026-12-24 in the serving image without a GPU:
  `test_cuda_response_format` (one case, `body4-want4`), `test_cuda_request_policy` (`skips_broken_parameters`),
  `test_vision_limits` (2), `test_openai_compliance` (`ignores_the_fields`), `test_input_preparation` (5),
  `test_gemma_e2b_media` (5), `test_media_frontend_runtime`, `test_cuda_capacity` (7), `test_qwen27_startup_metadata` (4),
  `test_qwen_nvfp4_startup` (10), `test_draft_method` (2). Do not trust this list: run the same files on the base commit
  (`git worktree add ../base origin/python-0.6`) and compare test by test. A new failure blocks the change.
- Ruff: `python -m ruff check FILES`; `git diff --check` for white space.

### GPU tests

`tests/cuda/` is collected only where CUDA is available. DeepSeek-V4.1's tests are in `tests/cuda/deepseek_v41/`.

```bash
docker run --rm --gpus '"device=0"' --shm-size 1g --ulimit memlock=-1:-1 -v "$PWD":/src:ro -w /src \
  -v "$MODELS:$MODELS:ro" -e PROVIDERONE_DS41_MODEL="$MODEL_DIR" -v "$KERNELS:$KERNELS" -e TORCH_EXTENSIONS_DIR="$KERNELS/ext" -e TRITON_CACHE_DIR="$KERNELS/triton" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/src/src:/src:/src/tests:/src/tests/cuda/deepseek_v41:/src/tests/cuda \
  --entrypoint /opt/venv/bin/python "$IMAGE" -m pytest -q -p no:cacheprovider --tb=short tests/cuda/deepseek_v41/test_FILE.py
```

- Eight files can run at once, one per GPU (`"device=N"`), **if nothing else uses the GPUs**. Tests that need all eight
  (cross-GPU sums, `test_ds41_indexer_launch.py`) run alone with `--gpus all`.
- Build the kernels before the window (the first build of all of them takes minutes): see
  [Releasing](development/releasing.md#1-build-the-image).
- Look at the number of **skipped** tests. A test that skips because a file is missing has not passed. No path has a default;
  tests with real files need these variables (`-e` in the command above), and `-rs` prints what each skipped test misses:

| Variable | Points to |
| --- | --- |
| `PROVIDERONE_DS41_MODEL` | the served model directory (`config.json`, `tokenizer.json`) |
| `PROVIDERONE_DS41_DSPARK_ROOT` | the drafter: its GGUF file or a bundle directory |
| `PROVIDERONE_DS41_DSPARK_GGUF`, `PROVIDERONE_DS41_DSPARK_OFFICIAL` | the drafter's GGUF file and the directory of its official safetensors release (CPU test of the converter) |
| `P1_DS41_GGUF`, `P1_GGML_COMMON_H` | the first file of the DeepSeek-V4.1 GGUF, and llama.cpp's `ggml/src/ggml-common.h` |
| `PROVIDERONE_DS41_OFFICIAL` | DeepSeek's own checkpoint directory with `inference/model.py` |

A kernel test compares with a reference that does not share the kernel's code:

- **Same result promised:** compare bits with the kernel it replaces, or with a plain PyTorch version, over all row counts,
  edge lengths and the largest context. "Almost equal" is a failure.
- **Other bits allowed:** compute the same formula in FP64. The error of the new kernel must not be larger than the error of
  the kernel it replaces, on normal and on hard inputs. Do not choose a tolerance after looking at the error.
- Test real weights and real activations where the format has rare cases. Random numbers do not produce all of them.
- Leave the poison and status checks on: kernels report broken input through a status word that the engine reads.

### Bit equality and what it proves

`same_replies.py` sends 39 fixed synthetic requests, one at a time, to two servers and compares every character. Equal replies
prove that a change promised to be neutral is neutral, for these requests. Two limits:

- It must run one request at a time. With several streams, the order of arrival changes the batches, and the batches change
  last bits. That is noise, not an error ([reproducibility](api.md#reproducibility-on-deepseek-v41-cuda)).
- Different replies do not prove a worse model. The quality gate decides that.

Where a contract promises equal results, a difference is a defect, never noise: the same request twice alone, a row alone
and in a wider batch where promised, a restart of the same version.

### Checks through a server

| Tool | What it proves | What it cannot show |
| --- | --- | --- |
| `smoke.py` | text, thinking, another language, images, two parallel tool calls, no repetition | rare paths, long chats |
| `prompt_features.py` | prompt text, control words as plain text, schemas, tool results in order, streamed tool calls, reuse of the last turn | speed |
| `prompt_rows.py` | 49 questions whose answer is hidden at the start, middle or end of prompts of 400 to 150,000 tokens, after resumes, forks, cancelled prompts and beside other work | small quality losses |
| `mixed_widths.py` | greedy, sampled, strict-tool, copy and image requests decoding together at 1 to 16 streams; no failed request | which reply is better |
| `copy_rate.py` | how many of 480 short copy tasks are exact, compared pair by pair | anything but copying |
| `tool_calls.py` | how often agent turns behind up to 250,000 tokens do not end in a usable tool call, by kind, with a 95 % interval | whether the call was the right one; a difference below a few percent |
| `draft_yield.py` | tokens per verify round right after prompts of eight lengths: wrong drafter context shows here first | wrong target output (drafting cannot change it) |

Run a check that fails on the **old** version too. If both versions give the same wrong answer, the change did not cause it.
Judge with "the new version passes every line that the old one passes".

### Determinism contracts of the other lanes

- **Repeat:** the same request twice gives identical tokens and scores (`quality_eval.py score --repeat 2` prints
  `repeats bitwise identical`).
- **Slot:** a request's result does not depend on the slot that serves it.
- **Cold and cached:** on SC117 (Flash Next on V100) an exact repeat of a prompt joins from the kept end of its first request
  and replies identically while that end is kept (drafting prompts; not DFlash2/DSpark or a retention policy). A prompt that
  extends a kept point is cut into other pieces than its cold prefill, so it may differ in last bits.
- Greedy DFlash replies on Gemma 4 SM70 stay token-identical to serial decoding for 2 to 8 verify rows.

Golden files (stored replies) are **change detectors**. They tell you that outputs changed. They do not tell you whether that is
bad. A change that claims to be neutral must stay identical; any other change goes to the quality gate. When a change of
numbers is accepted, record new golden files. The GB10 campaign uses a teacher-forced FP32 reference instead
(`tools/campaign_golden.py`, judged by `tools/campaign_kl.py`).

## 4. Output quality

### The idea

We never compare generated texts by eye. We take known text, let each version predict every next token of it, and look at the
probability each version gave to the true token. The mean of `-log(probability)` is the **loss** in nats per token;
`exp(loss)` is the **perplexity**. Lower is better. A difference of +0.001 nats is +0.1 % perplexity.

Both versions see exactly the same tokens at the same positions, so we compare token by token:
`d = loss(new) - loss(old)`. Tokens of one document are related, so the 95 % interval comes from resampling whole documents,
not tokens.

### The release gate (DeepSeek-V4.1)

`tools/quality_eval/forced_decode.py` starts the real engine on eight GPUs in production's layout (ETP4, RotorQuant KV) and
forces 169,390 known tokens (321 documents) through **decode rounds of 6 to 40 rows**, the row counts of real verify rounds. It
took 389 s on eight V100s after loading. It uses only the engine's `step` and `announce`, so runs of different versions
compare as long as that interface is the same: run it in each version's own image.

```bash
# once per clone: rebuild the texts that are not stored, from this repository's history (a few seconds; checked by checksum)
python tools/quality_eval/build_corpora.py "$MODEL_DIR"
# all eight GPUs, nothing else running; MODELS, MODEL_DIR and KERNELS as for the GPU tests, OUT: a folder for the results
score() {       # score IMAGE NAME
  docker run --rm --gpus all --network host --ipc host --shm-size 1g --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
    --cap-add IPC_LOCK --cap-add SYS_NICE --security-opt label=disable \
    -e OMP_NUM_THREADS=1 -e TORCH_EXTENSIONS_DIR=/kernels/ext -e TRITON_CACHE_DIR=/kernels/triton \
    -v "$MODELS:$MODELS:ro" -v "$KERNELS:/kernels" -v "$OUT:/out" \
    -v "$PWD/tools/quality_eval:/src/tools/quality_eval:ro" -w /src \
    --entrypoint /opt/venv/bin/python "$1" tools/quality_eval/forced_decode.py run "$MODEL_DIR" "/out/$2.npz"
}
score "$OLD_IMAGE" old && score "$NEW_IMAGE" new
python tools/quality_eval/forced_decode.py compare "$OUT/old.npz" "$OUT/new.npz" --limit 0.002
```

The model code comes from the image. The mounted folder gives every image the same tool and texts: images up to `9fcee292` do not have
the tool, and no image has the rebuilt texts. An image built before 2026-12-31 holds the package under its
former name, `tensorfold`. For it, mount the folder of commit `4771ff9a` instead (`git worktree add ../before 4771ff9a`, and copy the rebuilt `corpus-*` files
into its `tools/quality_eval`); the two result files compare as usual. Use the served checks of that worktree against such a server too. This `docker` command was tested up to the start of the eight ranks, not yet on GPUs.

| Comparison | Passes when | Otherwise |
| --- | --- | --- |
| New release against the release in production | the upper end of the 95 % interval of `d` is below **+0.002** | hold the release |
| New release against the first release of this checkpoint | upper end below **+0.005** | find which releases added up |
| The first 64 tokens after a prompt, when prompt rows change | upper end below **+0.01** | hold the release |
| One kind of document (10 to 14 kinds) | not judged at 95 %: among 14 kinds, at least one interval misses zero by chance about half the time. Use a 99.5 % interval | watch that kind next time |

- **KL divergence and top-1 agreement are reported, not judged.** A change of last bits alone gives a KL of about 0.011 and a
  top-1 agreement of about 0.94 on this checkpoint, because its low-bit experts switch on tiny differences. The same code
  gives equal bits in two processes (150,831 of 150,831 tokens). So KL tells you what kind of change you made: near 0.0001
  means the same computation with other last bits in a few places, about 0.01 means "other bits everywhere".
- **A miss because the interval is too wide** is not a pass. Do not raise the limit. Remove what else differs between the arms
  and run again with the same limits. Example: leaving out prompt rows was first compared with a run that also cut the prompt
  into other chunks: +0.00018 [-0.00217, +0.00267], too wide. With equal chunks on both sides:
  +0.00016 [-0.00003, +0.00037], a pass.
- **A measured loss inside the limit is still a loss.** Write it down next to the gain that pays for it. The project accepts
  tiny losses for real gains and refuses losses without one. If a release bundles several changes and does not pass, split it
  and measure each part.
- **A deviation from the reference implementation is fine if quality and speed are better.** It is an error only if something was
  left out or done wrong. Judge it with this gate, not by likeness.

### Prompt rows

Forced decoding judges the decode kernels; the prompt that precedes the text runs through the prompt kernels, but only a few
prompt lengths are covered. When a prompt kernel, the chunking or the rows of a prompt change, add:

- `forced_decode.py rows`: each document's prompt is processed twice or three times in one engine, in different slots, once with every row
  in every layer and once as the server does it. Both are then forced through the same text. With `--split` both sides use the
  same chunks, so that only the rows differ.
- `quality_eval.py score` against a running server with `PROVIDERONE_PRIVATE_SCORE=1`: scores 221,430 prompt tokens of
  corpus v2. Limit: upper end below +0.002, as above. Scored prompts run every row in every layer, so this tool **cannot see**
  errors of the prompt-row shortcut.
- Short prompts are their own path. The most sensitive test in the last releases was 2,880 prompts of 41 to 64 tokens:
  `quality_eval.py score` with `corpus-short.ds41.tokens.json`.

### The served harness (all lanes)

`tools/quality_eval/quality_eval.py` scores a frozen token file through any running server. Flash Next, Gemma 4 and comparisons with
vLLM use it. Its verdicts use the margin **M = 0.005 nats per token**.

```bash
# once per corpus version and tokenizer (needs transformers + providerone: serving image)
python tools/quality_eval/quality_eval.py tokenize --corpus tools/quality_eval/corpus-v1.json \
  --tokenizer MODEL_DIR [--chat-template SERVED_TEMPLATE | --deepseek-v41] --out corpus-v1.MODEL.tokens.json
python3 tools/quality_eval/quality_eval.py score --tokens TOKENS.json --out A.json --label REF --repeat 2
python3 tools/quality_eval/quality_eval.py score --tokens TOKENS.json --out B.json --label CAND --repeat 2
python3 tools/quality_eval/quality_eval.py compare A.json B.json --out quality.json
```

The server must run with `PROVIDERONE_PRIVATE_SCORE=1` (`POST /v1/providerone/score`); `--backend vllm` scores a vLLM reference
through `prompt_logprobs`. Prompt tokens are scored by prompt rows, the continuation by decode rows. On DeepSeek-V4.1 `score`
decodes one row per round, so it does not cover rounds of 6 to 40 rows: use `forced_decode.py`. `--serial-decode` turns
speculative verification off; both runs need the same mode.

| Verdict | Condition on the 95 % interval [lo, hi] of d | Acceptable? |
| --- | --- | --- |
| `identical` | every position's target-token score is bitwise equal (the rest of the top-k list is not checked) | yes |
| `better` | hi < 0 | yes |
| `equivalent` | -M < lo ≤ 0 and hi < M | yes |
| `worse-within-margin` | lo > 0 and hi ≤ M | not by itself: an established loss needs a gain that pays for it and a maintainer's decision |
| `worse` | lo > 0 and hi > M | no |
| `inconclusive` | otherwise | no: score more tokens or keep the reference |

`compare` computes two document-clustered intervals, a 4,000-resample bootstrap and a cluster-robust t interval, and keeps the more
conservative verdict. The margin is fixed; never move it after seeing results.

### Texts

All texts are public: written for this repository or cut from its own files. **Never use real users' chats** as test data, and never
commit anything derived from them.

| File in `tools/quality_eval/` | Content | Used for |
| --- | --- | --- |
| `corpus-v1.json` + tokens for SC117, Gemma 4, DS41 | 16 documents, about 2,600 decode positions | quick check; too small to resolve a change near a limit |
| `corpus-v2.gemma4.json` + tokens for Gemma 4, SC117, DS41 | 268 documents: general, maths, code and repository chats, 20 languages, raw prose, up to 15K tokens | the release gates |
| `corpus-long2.json` + tokens for DS41, written by `build_corpora.py` | 64 long excerpts of this repository at `0913d721`, 304,500 tokens. Not stored a second time: the script needs a clone with the full history | long contexts; KV formats; the release gate |
| tokens `corpus-short` for DS41, written by the same script | 2,880 prompts of 41 to 64 tokens, slices of the two texts above | the kernels for short prompts |

Tokenizing v2 takes 18 to 45 CPU minutes (chat rendering is slow); do it once per tokenizer. The prompt corpus for speed tests is
built from the repository itself: `python tools/matrix_benchmark.py corpus --commit 0913d721 --tokenizer DIR --out corpus.txt`.

Lane notes:

- **SC117 prompt rows: judge the prompt pass on raw text** (`compare --prefill-kinds text`). Inside a chat user turn SC117 puts
  about 99 % of each row's probability on `<|im_end|>`, so chat prompt rows measure only the rest and swing by 0.1 to 0.4 nats
  per document under any change of numbers.
- With v2's 101K decode positions and the per-token spread seen on Gemma 4 (0.21), the expected half-width is about ±0.0014
  nats. The interval of your comparison decides, not this estimate.

## 5. Decode speed

### What is measured

The clock is **server time per decode round** (ms from the end of one round on the GPU to the end of the next) and **tokens per
round**. Tokens per second is their quotient. Report both, because drafting makes tokens per second depend on the text: two
texts can differ by 50 % in tokens per second with equal kernels. A kernel change must show in ms per round. A drafting
change must show in tokens per second over many texts.

### Best method: variants that take turns in one server

Two server processes with the same code differ by more than most of today's gains: expert placement, memory layout, temperature,
which prompts met which others. So small changes are measured inside **one** server:

1. On an experiment branch, capture each variant's verify graphs side by side. The variants take turns of 8 rounds, chosen by the
   round's number, so all eight ranks agree. Rank 0 writes GPU time, row count and accepted tokens per round.
   [`in_server_ab.md`](../tools/ds41_checks/in_server_ab.md) has the code and the hooks.
2. Load the server with `decode_sweep.py` at several stream counts, each with several groups of prompts.
3. `ab_judge.py` compares each turn with the mean of its stream count, row count and time stretch, and fits the effect of every
   factor. Several on/off factors can run together (`base~a~b~a+b`).

Rules used for these runs, written before each of them:

- **Control:** include one variant that is the same code as the base at some stream counts. Its effect must be within 3 standard
  errors of zero. Otherwise the method is not trusted that day.
- **Adopt** when the effect pooled over the stream counts is below zero by 3 standard errors and no stream count is above zero
  by 2.
- **A tie keeps the simpler code** (or the smaller memory).

In the runs of 2026-12-24 the uncertainty (2 standard errors) was 0.13 to 0.4 %, far below what two servers can resolve. The code
never goes into `python-0.6`.

### Whole sessions: A B B A

Some changes exist only per process (a data format, startup, memory, base image). Then each version runs as its own server, in the
order **A B B A**, each with its own warm-up and the same requests:

- The unit is one server session, not one request. Between sessions of the same code, prompt speed varies by about 1 %.
- Both arms use the same settings, the same saved expert placement and a fresh KV folder. The placement matters: an arm with another
  placement compares placements.
- `decode_sweep.py` compares ms per round per stream count over groups of prompts. The spread between A and A tells you the noise.

### The serving matrix

`tools/matrix_benchmark.py` is the standard benchmark for published numbers and for changes that touch everything:

- 8,192-token prompts, 512-token replies, all requests of a cell start together, greedy and sampled;
- 1, 2, 4, 8, 12 and 16 streams on DeepSeek-V4.1 ([production matrix](benchmarking.md#deepseek-v41-production-matrix));
  1, 2, 4, 8 and 16 on the other lanes;
- every prompt is unique, so no cache hit enters a measurement.

```bash
python3 tools/matrix_benchmark.py corpus --commit COMMIT --tokenizer MODEL_DIR --out corpus.txt
python tools/matrix_benchmark.py plan --corpus corpus.txt --tokenizer MODEL_DIR \
  --template CHAT_TEMPLATE.jinja --out plan-8k.json --jobs 16        # DeepSeek-V4.1: --deepseek-v41 instead of --template
# one server process per session; restart the server between sessions
python3 tools/matrix_benchmark.py run --model NAME --plan plan-8k.json --corpus corpus.txt \
  --label SOURCE-AND-CONFIG --source-dir SERVED_SRC --out SESSION.json --reps 5
python3 tools/matrix_benchmark.py summary A1.json,A2.json
python3 tools/matrix_benchmark.py compare A1.json,A2.json B1.json,B2.json \
  --calibration AA1.json,AA2.json --json comparison.json
```

`compare` implements a fixed rule:

1. Per cell and session: the mean log value over the repeats that all sessions ran. The cell ratio is candidate over reference.
2. The interval is a t interval with the between-session variance, pooled over both arms and any `--calibration` groups
   (sessions of one identical configuration). One session per arm without calibration is always `uncertain`.
3. Per cell the level is corrected for the number of cells (Bonferroni). **gain**: lower bound above 1. **regression**: upper bound
   below 1. Else **uncertain**.
4. The aggregate is the geometric mean over cells, with one score per session.
5. **Any cell or aggregate regression rejects the candidate**, whatever else improved. **superior** needs a gain, no regression and all
   cells present.

The matrix does **not** see long chats, cached turns, interleaved agents or a prompt that arrives beside replies. On 2026-12-04 a
drafting change that won every cell slowed agent sessions at 175K context to a fraction of their speed. Section 6 covers that.

More details: [serving matrix](benchmarking.md#serving-matrix-prefill-and-decode-across-concurrency-and-prompt-length).

### Draft depth and draft rows

- Lanes with one depth per width: sweep upward from depth 1 and stop at the first depth whose aggregate is slower than the one
  before. Uncertain is not slower. Later rounds test only the winner and its neighbours.
- DeepSeek-V4.1 shares a round's rows by confidence ([rows by confidence](records/deepseek-v41-v100-diary.md#rows-by-confidence-2026-12-22)).
  Compare row tables with the `rows:` variants of the in-server method and look at tokens per second.
- A table is measured again when round costs change.

## 6. Prompt speed and waiting times

Prompts are fast (about 10,000 tokens a second for long ones on DeepSeek-V4.1), so people notice waiting, not prompt throughput.
Always test the situations, not only the rate:

| Situation | Tool and part | Rule of the last releases |
| --- | --- | --- |
| A prompt alone, 300 to 90,000 tokens | `prompt_turns.py` `alone` | not more than 5 % slower at any length |
| A short message to a cached 100K chat, alone and while a 60K prompt fills | `append` | first token not more than 5 % later |
| A running reply beside a 90K prompt | `reply_beside` | reply rate not more than 5 % lower |
| Gaps between tokens of a running reply | `gap_p99_ms` of `reply_beside`, `fill_grid.py` | **99th percentile at most 200 ms**; the scheduler aims at 160 ms (`DECODE_GAP_MS`) |
| One long prompt beside an endless stream of short ones | `short` | the long prompt always finishes. A steady stream of short messages must never hold up a long one forever |
| Eight 24K prompts at once; a short message among five long ones | `wave`, `among` | mean and last first token not more than 5 % later |
| Decoding at 8K to 700K context beside prompts of 2K to 200K | `fill_grid.py` | no cell slower than its reference beyond the noise of A against A |
| Several agents in turn, mixed message sizes | `sessions.py`; `tools/agent_replay.py` | same work not slower in total |

- These runs have few samples per item. The spread of a first token at 0.3 s is about 15 %: a 5 % miss needs more samples
  before it means anything, and a 5 % pass is weak evidence.
- Foreground and background requests are separate classes; test both.
- When decode gets faster and prompts get slower, that is a **trade**, not a win. Show both numbers for every situation above. Decode
  usually wins, because prompts already run far faster, but it is decided case by case.

## 7. Memory

- The KV pool is what the memory of the tightest GPU leaves after everything else. Every MiB in a graph, a table or a buffer costs
  pages: report **KV pages before and after** (startup log and `/stats`).
- After a change of buffers, chunk sizes, vision or graphs, run the worst case at full settings (cold prompts of the full context
  while other streams decode) and read `kv.memory.device_free_min_bytes` in `/stats`. The smallest free amount must keep the
  margin stated in the [recipe](records/deepseek-v41-v100-diary.md#prompt-reserve-fp32-wo_b-partials-fewer-fp16fp32-round-trips-and-an-iq1_m-tiling-2026-12-07).
- Trading a few percent of the KV pool for decode speed has been accepted several times. It is always written next to the gain.

## 8. Mistakes we have already made

Each of these cost at least one test window. More cases, with numbers, are in
[Performance engineering](development/performance-engineering.md).

| Mistake | What happened | Rule |
| --- | --- | --- |
| The test could not see the bug | Prompt rows were checked without drafting; the bug was in the drafter's positions. A reviewer found it, and `draft_yield.py` was written | For every new path ask which test fails if it is wrong |
| The score tool runs another path | `score` runs all prompt rows and one-row rounds, not what serving runs | Check that the test takes the served path |
| Two changes in one comparison | Fewer prompt rows and other chunk borders together: interval too wide to judge | One difference per comparison |
| The faster kernel made the round slower | Merged attention won alone with warm caches and lost 1 to 2 % at six and eight streams in the server | Whole rounds decide |
| The arms had different expert placements | The new build looked slower or faster by its placement | Copy the same saved placement to every arm |
| No quality run for several releases | Losses were possible that nobody had measured; the gate had to be repeated from the first release on | The gate runs on every release that changes bits |
| One text per stream count | One prompt that repeats itself drafts twice as well as another | Several groups of prompts; compare ms per round |
| The window started without the new image | The build refused an uncommitted file and the script went on with the old arm only | Scripts stop at the first failed step |
| A test edited while it ran | Bash reads a script while it runs it | Never edit a script or a source tree that a running window uses |
| Other work ran on the CPU during a benchmark | Two cores of unrelated tests overlapped a speed run; its cells were doubtful and needed a second session | One job on the host; a lock file for the GPUs |
| A test wrote to production's kernel folder | The next start compiled everything again | Tests and production have separate folders |

## 9. The machine during a test

- **One user of the GPUs at a time.** Take a lock before anything that uses a GPU and keep it for the whole window, for example
  `flock /path/to/gpu.lock COMMAND`. Do not wrap a script in the lock if the script takes it itself.
- **Never change GPU power limits, clocks, ECC or the CPU governor for a test.** Record them with the result. The reference host runs
  eight V100-SXM2-32GB at 200 W each since 2026-12-08 (185 W, 150 W and 180 W in earlier results), ECC on, driver 580,
  CPU governor `powersave`.
- Set the [required host settings](../README.md#required-host-settings-for-deepseek-v41-on-v100), and compact memory once before each server
  start.
- Two servers do not fit. A window stops the serving container, runs the test arms, and starts it again **in every case**, also after
  an error (`trap ... EXIT` in the script).
- Test arms use their own port, their own KV folder and a small host tier; they never write to production's folders.
- Check that the arm runs the code you think it runs: `/stats` shows `server.source_revision`; compare the installed package with the
  source tree when in doubt.
- Warm up first: the first requests after a start build caches and calibrate costs.

## 10. Profiling

Profiles tell you where time goes. They are never evidence that a change is faster.

- `tools/ds41_profile.py` and `tools/ds41_profile_report.py` give per-kernel times of decode rounds and prompts.
- `torch.profiler` works on V100. Nsight Systems 2025.3 with its default CUPTI 13.1 **cannot trace Volta kernels**
  (`CUPTI_ERROR_INVALID_DEVICE`); its bundled CUPTI 12.9, chosen through a profiling-only search path, works
  ([V100 validation](records/v100-flashnext-validation.md)). Nsight Compute 2025.2.1 works on V100.
- GPU timestamps have about 1 µs resolution on kernels of 5 to 100 µs. Time many rounds.
- Rank by share of a whole round, separately for one stream, several streams and prompts. Treat the ranking as a list of
  questions.

## 11. Before you call a change done

1. The rows of [section 2](#2-which-tests-does-my-change-need) that fit the change have run, on the final commit.
2. No new failure against the base commit; skipped tests explained.
3. Quality: equal bits, or the gate passed, with the interval written down.
4. Speed: the rule written before the run is met. For a trade, both sides are listed.
5. Memory: KV pages and the smallest free memory did not change, or the change is stated.
6. An independent review of the code (see [CONTRIBUTING.md](../CONTRIBUTING.md#review)).
7. README, recipe, CLI help, API reference and changelog say what is now true.
8. The rejected variants are recorded in [What has been tried](development/experiments.md).
9. Unrun checks are listed as unrun.

## 12. Evidence and ledgers

- **Ledger:** one append-only file per task. Write the goal, the rule before each run, the exact command, commit and image, the
  result with its uncertainty, the decision, and what did not run. Keep failures. A later correction is a new entry that names the
  old one. `task-artifacts/` is ignored by git and is the place for it.
- **Raw results:** keep the JSON, CSV and logs. Never edit a measurement.
- **Public evidence:** results that change what users get go to the README, the affected recipe and the
  [changelog](../CHANGELOG.md), with commit, hardware, power limit, prompt length, streams, order of the arms and uncertainty.
  Method references live in [benchmarking](benchmarking.md), older receipts in [optimization validation](records/optimization-validation.md).
- A result counts for its commit, image and host. It does not qualify another one.
- **Private data stays out:** no user text, host names, addresses or home paths in anything you commit.

## Appendix: other lanes on the V100 host

- **Gemma 4 26B-A4B** (TP8/ETP4, DFlash, `P1_SMALL_GATHER_BYTES=262144`): [launch](recipes/gemma-4.md#eight-v100s-tp8etp4). Quality with
  `quality_eval.py` and corpus v2, M = 0.005. Historical matrix results used `--context 66048`.
- **SC117** (Qwen3.8 Flash Next IQ3_S with the shared Q8_0 MTP drafter): [candidate launch](../deploy/v100/history/sc117-qualification-2026-10.md#candidate-launch),
  [recipe](recipes/qwen3.8-flash-next.md#cuda), [phase matrix](records/trials/sc117-benchmark-trials.md#v100-one-session-phase-matrix). MTP depth 4 was best or
  tied at 1 to 24 streams in the profile of 2026-11-14; profile again when graph keys or round costs change.
- Both use TP8 for non-expert weights and ETP4 for experts.
- Results of these lanes in the documentation name private scripts of the measuring host in places. Those scripts are not needed to
  repeat the tests: the tools named in this guide are in the repository.
