# Benchmarking

How to measure a ProviderOne server and compare two of them. The [testing methodology](testing-methodology.md) says which of these
measurements a change needs and what decides; this page has the workloads, the metrics, the scoring rules and the commands.

| Task | Section |
| --- | --- |
| Speed over streams and prompt lengths, two servers compared | [Serving matrix](#serving-matrix-prefill-and-decode-across-concurrency-and-prompt-length): [prompts](#prompts), [metrics](#metrics), [gaps and mixed load](#streaming-gaps-and-mixed-load), [scoring rule](#scoring-rule-predeclared) |
| The matrix on eight V100s | [DeepSeek-V4.1](#deepseek-v41-production-matrix), [Gemma 4](#running-it-on-gemma-4-sm70) |
| Agents with long chats and tool calls | [Agent-session replay](#agent-session-replay) |
| One GPU: speed by depth, functional gates, KL against a reference, a trace | [Campaign tools](#campaign-tools-for-one-gpu) |
| A quick look at one server | [Reference](fork-reference.md#measure-your-deployment) |

The trials of Qwen3.8 Flash Next SC117 on eight V100s have [a record of their own](records/trials/sc117-benchmark-trials.md).

## Serving matrix: prefill and decode across concurrency and prompt length

`tools/matrix_benchmark.py` measures an OpenAI-compatible server over the whole
serving matrix and scores a candidate against a reference on all of it. The
standard workload uses exactly **8,192 rendered prompt tokens** at **C1, C2,
C4, C8 and C16** in two decoding modes:

- `greedy`: `temperature: 0`;
- `sampled`: no sampling fields, so the server's defaults apply (Gemma 4:
  temperature 1.0, top-k 64, top-p 0.95), with a fixed per-request `seed`
  derived from the prompt key.

DeepSeek-V4.1 and Gemma 4 draft in both modes.

Every request is a streamed chat completion with thinking off, `ignore_eos` and a
fixed 512-token output. `run --enable-thinking` renders the same prompts in thinking
mode instead (a separate workload: the plan's token counts were cut without it, so pair
it with `--allow-prompt-token-drift`); the result records the mode and `compare`
refuses to mix modes. A cell's C requests start together behind a barrier
(`sync`); `--stagger-ms X` starts request i at i·X ms instead, a separate arrival
REGION with its own prompt keys.
For targeted workloads, set `--lengths` and `--concurrency` to matching values
when building the plan and running each arm.

### Prompts

1. `corpus` freezes the text: `README.md`, `docs/**/*.md` and `src/**/*.py` at
   a pinned commit, in path order with file headers, with the tokenizer's special
   token strings neutralized (`<` becomes `‹`) so no excerpt injects turn or
   channel markers. A manifest records the commit and SHA-256.
2. `plan` (run it in the serving image) cuts one prompt per
   (mode, arrival, C, length, repeat, slot) plus one C1 warmup prompt per mode and
   length: a header naming the prompt key, an excerpt starting at a key-hashed
   line of the corpus, and a fixed summarization request. The excerpt is
   adjusted until the served chat template renders exactly the target token count.
   Every prompt is therefore unique (no prefix-cache reuse within or across cells,
   repeats or modes) yet identical across arms. The plan stores character spans,
   token counts and SHA-256s, not text. Pass `--deepseek-v41` for the native
   DeepSeek-V4.1 encoder, or `--template` for the exact served Jinja template.
3. `run` regenerates each prompt from the corpus, checks its hash, and rejects a
   cell (status `invalid`) if a reply's prompt or completion token count differs
   from the plan, any prompt token came from a prefix cache, or `/stats` totals do
   not describe exactly that cell's requests (another client). Failed and invalid
   cells are retained and never enter the scores.

### Metrics

Per request: TTFT = first streamed text piece − send; prefill tok/s = prompt
tokens / TTFT; decode tok/s = (completion tokens − 1) / (last piece − first
piece). DFlash pieces can carry several tokens, so client decode is a
text-arrival estimate; the ProviderOne per-request `providerone` object (engine
`prefill_s`, `decode_s`, `decode_tps`, rounds, drafted/accepted) is stored beside
it, and `/stats` totals are differenced around each cell. Per cell repeat:

- `prefill_agg_tps` = all prompt tokens / (last request's first piece − first send);
  at C1 this is prompt tokens / TTFT;
- `decode_median_tps` = median request decode tok/s;
- `decode_agg_tps`, the **cohort output rate** = the cohort's completion tokens
  minus one per request, divided by the time from the earliest first text piece
  to the latest last text piece. It includes gaps between streams and uses the
  same client text arrival estimate as the per-request decode metric. It is not
  a decode-only rate: at C ≥ 2 with synchronous arrival its window contains the
  later requests' prompt fills (48–73% of the window at C ≥ 4 on the P9 DS41
  V100 8K arms), so a prefill change moves it. It is kept unchanged so that
  history stays comparable;
- `decode_tail_tps`, the **post-prefill cohort decode rate** = tokens arriving
  after the cohort's last first text piece T0 (every request has finished its
  prompt fill; no fill runs) up to its last text piece T1, divided by T1 − T0.
  The client does not see how many tokens a piece carries, so each request's
  completion tokens minus one are split evenly over its pieces after the first:
  a request contributes (tokens − 1) × (its pieces after T0) / (its pieces
  after the first). Exact at C1, where it equals `decode_agg_tps`; at C ≥ 2 the
  even split is an estimate (with drafting a piece carries 1 to depth + 1
  tokens) and the short tail makes it noisier than the cohort output rate;
- `server_ms_per_round` = 1000 × Σ engine `decode_s` / Σ `rounds` over the
  cell's requests (wall time per round over each request's decode, so at C ≥ 2
  it still includes rounds stalled by other requests' prompt fills) and
  `server_tokens_per_round` = Σ(completion tokens − 1) / Σ `rounds` (draft
  acceptance), from the per-request `providerone` object;
- `total_tps` = (prompt + completion tokens) / makespan and `output_tps`
  (reported, not scored).

Results recorded before `decode_tail_tps` and the round metrics existed are
scored from their raw arrivals, usage and server statistics.

Cells the server cannot run are recorded, not measured: `pending` when C exceeds
`/stats` `limits.lanes` (or `--lanes`), `infeasible` when length + output exceeds
the served context or C × (length + output) exceeds `--kv-tokens`. The JSON keeps
every request's raw arrivals, usage and server statistics, the tool, plan and
corpus hashes, the served source digest (`--source-dir`), `/v1/models`, `/stats`,
`nvidia-smi` identity and CPU governor.

### Streaming gaps and mixed load

Use `summary RESULTS --gaps --json SUMMARY` to analyze streaming gaps from a
completed run. For each measured repeat it records nearest-rank p99 and maximum
SSE text-piece gaps, both across the whole cohort and after every request has
emitted its first text piece. The second interval can help isolate delays while
requests are still waiting for their first response. An empty interval carries
zero observations and null times. These diagnostics do not change the timed
client or the throughput verdict.

For mixed prefill and decode, run the synchronous plan with
`--newcomer-after-pieces N` and concurrency levels of at least two. The last
request waits until every other request delivers N nonempty SSE text pieces.
The result records when the newcomer was sent and when it first replied, along
with all incumbent delivery times. A cell is invalid if an incumbent's last
piece arrived before the newcomer was sent. This lets you compare the
newcomer's time to first text and the incumbents' delivery gaps during its
prefill. One SSE piece can carry multiple generated tokens. Use the usage totals
and full-cohort times for the aggregate decode metric. Run this separately from
the synchronous throughput matrix.

### Scoring rule (predeclared)

`compare REFERENCE CANDIDATE [--calibration FILES ...]` scores
`prefill_agg_tps` and `decode_median_tps` separately. Use `--aggregate-decode`
to score `decode_agg_tps` and `decode_tail_tps` alongside them. Older runs can
be scored when they retained raw arrivals and usage for every measured repeat. Each argument is a
comma-separated list of result files. The experimental unit is the **server
session** (one server process): `run` records the `/stats` instance id, files of
one instance merge, and a result without one counts as its own session.

1. Per cell and session: the mean log value over the repeats that every session
   scored for that cell ran (repeat r uses identical prompts everywhere). The
   cell ratio is exp(mean candidate session mean − mean reference session mean).
   Identical prompts do **not** make content-dependent effects such as draft
   acceptance cancel: they cancel only while both arms generate the same
   tokens. An output-changing candidate (any changed logit, e.g. a different
   GEMM order) decodes a different trajectory from the same prompt, and its
   acceptance on that trajectory can differ by several percent in either
   direction while its rounds get faster (P9, DS41 V100 ETP4 greedy C1:
   2.887 → 2.581 tokens per round, ms per round −1.3%).
2. Its t interval uses se² = τ²(1/m_ref + 1/m_cand), where τ² is the pooled
   within-group variance of session means over the reference arm, the candidate
   arm and each `--calibration` group (one group = sessions of one identical
   configuration, e.g. an A/A pair of the reference), with Σ(m_g − 1) degrees of
   freedom. τ² therefore carries both repeat noise and process-to-process
   variation (warm state, allocation layout, clocks). Without replicated sessions
   (0 df) every interval is unbounded and the verdict is `uncertain`.
3. The deciding interval is familywise: level 1 − 0.05/k over the k compared
   (cell, metric) pairs (Bonferroni). A cell is a **gain** if its lower bound
   exceeds 1, a **regression** if its upper bound is below 1, else **uncertain**
   (neither a win nor a tie). The per-cell 95% interval is reported as a screen
   (`!`), never as a decision.
4. Aggregate per metric: each session's score is the mean of its cell means over
   the compared cells (sessions that ran all of them); the same pooling gives a
   95% interval on the geometric mean of cell ratios, which is a gain or
   regression by the same bound test. Because it is formed per session, a process
   that is slow in every cell counts once, not as independent cell noise. The
   worst cell and gain/regression/uncertain/screen counts are reported.
5. Verdict: any cell or aggregate regression **rejects** the candidate whatever
   else improved (a REGION-specific selection is a separate decision);
   **superior** needs a cell or aggregate gain, no regression and every
   reference-measured cell present in the candidate; otherwise **incomplete** or
   **uncertain**. Screen-flagged or low-ratio uncertain cells need more sessions
   before adoption.
6. **Trajectory-changed cells.** `compare` hashes every request's output
   (`output_sha256` and the engine `token_sha`) by prompt. A cell is
   `changed` when every prompt's output is bit-identical across each arm's
   sessions (at least two observations per arm) and some prompt's output
   differs between the arms; `identical`, `varies` (some output differs inside
   an arm, so trajectory noise is partly in τ²), `unreplicated` and `unknown`
   are reported too. A changed cell repeats one fixed trajectory per prompt and
   arm: its decode difference is draft acceptance on those trajectories,
   invisible to τ², not speed. Its decode metrics (`decode_median_tps`,
   `decode_agg_tps`, `decode_tail_tps`) are shown with `T` and enter neither
   the familywise count, the aggregates nor the verdict, which names the cells
   and says how to judge them; its prefill metrics are scored as usual. With
   one prompt per C1 cell and deterministic serving, C1 cells of an
   output-changing candidate are typically changed (all P9 C1 cells, and
   sampled C2 at ETP4 and ETP1).
7. Every cell also reports, per arm, `server_ms_per_round` and
   `server_tokens_per_round`, and a **paired tokens/round** interval: per
   prompt the mean log tokens/round over its observations in each arm,
   differenced across the arms, with a 95% t interval over prompts. These are
   diagnostics, not part of the verdict.

**Paired acceptance test.** Judge draft acceptance of an output-changing
candidate on many distinct prompts, never on the matrix's C1 cells: plan C1
greedy and sampled cells with 96 repeats (`--concurrency 1 --reps 96`, 256
output tokens; `plan-c1-r96` on the DS41 V100 lane), run one session per arm,
and read the `paired` tokens/round line of `compare`. On the DS41 V100 ETP4
P8 runs (`p8-b-r96` against `p8-c-r96`, whose outputs P9's candidate
reproduced exactly) it gave greedy 0.999 (0.982–1.016) and sampled 0.998
(0.978–1.019) over 96 prompts each: no acceptance effect, where P9's
trajectory-changed ETP4 C1 matrix cells alone showed tokens per round −10.6%
(greedy) and −5.7% (sampled).

Required design: at least **two server sessions per arm**, run in alternating
and then reversed order (for example A B B A, or A B then B A), each session
running the same repeats after its own warmup, plus any available A/A sessions
of an identical configuration as `--calibration` groups. Never list one
session in two arms or groups (refused). No gain threshold is applied. The
degrees of freedom come from sessions, not repeats: repeats only average
within-session noise in each session mean. The Gemma 4 C1 workload below used
five repeats per session; the DS41 production matrix uses `--reps 1`, because
each cell at C ≥ 2 already averages C distinct prompts and the deciding
variance comes from two sessions per arm plus calibration groups. With one
repeat a C1 cell rests on one prompt per arm, so its decode is usually
trajectory-changed under an output-changing candidate (rule 6) and its
acceptance is judged by the paired acceptance test.

Why the session is the unit: the first version paired repeats inside one server process per arm, so its intervals held only
within-process noise. Two processes of the identical Gemma 4 configuration (two `--draft-rows 5` sessions of the [DFlash depth
sweep](records/measurement-archive.md#gemma-4-26b-a4b-aeon-nvfp4-on-eight-v100s-2026-11-15) then scored a familywise prefill
"regression" against each other: aggregate 0.989 (95% 0.981–0.997). Their per-session 64K prefill means differ by 0.7% (sd over
identical-configuration sessions) while the within-session standard error is 0.23%. Under this rule, with the other
identical-configuration sessions as calibration (3 df), the same pair scores 0.989 (0.976–1.003), `uncertain`. The familywise
correction itself remains required: per-cell 95% intervals produce about one chance "regression" in 20 pairs.

### DeepSeek V4.1 production matrix

On the eight-V100 DeepSeek RotorQuant Q4 service, time C1, C2, C4, C8, C12,
and C16 in both greedy and sampled modes. Use cold, unique 8,192-token rendered
prompts, 512 output tokens, synchronous arrivals, and thinking off. Greedy uses
temperature 0. Launch each comparison server with `--temperature 1.0 --top-p 1.0`
for sampled requests, which use a deterministic seed and inherit the server's
sampling settings. C16 is the highest timed concurrency, and 8,192 tokens is
the sole prompt length for production throughput qualification and tuning.

Prepare the prompt plan in the serving image against the exact served tokenizer.
Use the same plan, corpus, and number of repetitions for each independent visit.

```bash
python tools/matrix_benchmark.py plan --corpus "$CORPUS" --tokenizer "$MODEL_DIR" \
  --deepseek-v41 --modes greedy,sampled --concurrency 1,2,4,8,12,16 \
  --lengths 8192 --reps 1 --out "$PLAN"

python tools/matrix_benchmark.py run --url "$URL" --model "$MODEL" \
  --corpus "$CORPUS" --plan "$PLAN" --label "$LABEL" --source-dir "$SERVED_SRC" \
  --modes greedy,sampled --concurrency 1,2,4,8,12,16 --lengths 8192 \
  --reps 1 --output-tokens 512 --fail-fast --out "$RESULT"
```

Use `compare --aggregate-decode` and record request-level decode and latency
alongside the cohort output rate, the post-prefill decode rate, server ms per
round and prefill. Re-scored this way, the stored P9 B C C B arms (DS41 V100,
2026-12-06) had cohort output rate 1.030 (1.015–1.045) at ETP4 but
post-prefill decode 0.998 (0.970–1.026), with C8–C16 cells 0.985–1.016, all
uncertain, and server ms per round 0.967–0.972 at those cells (which still
includes fill stalls): the reported C8–C16 decode rise was mostly the 5.8%
prefill gain inside the cohort window. ETP2: 1.039 against 1.019 (0.996–1.042);
ETP1: 1.029 against 1.003 (0.989–1.016). Compare teacher-forced perplexity, peak
non-KV VRAM, and usable KV capacity separately. Keep context-boundary tests
and their admission contracts in scope. Historical results retain the workload
on which they were measured.

### Running it on Gemma 4 SM70

```bash
M=/models/hf/hub/models--AEON-7--Gemma-4-26B-A4B-it-Uncensored-NVFP4/snapshots/90c8601b1a439497bc15d8fba9e52990b45ea0cb
python3 tools/matrix_benchmark.py corpus --commit 0913d721 --tokenizer $M --out corpus.txt
# in the serving image (transformers available):
python tools/matrix_benchmark.py plan --corpus corpus.txt --tokenizer $M \
  --template deploy/gb10/gemma4-chat-template-providerone-20261218.jinja --out plan-8k.json --jobs 16
# against a server launched as in the recipe, with --parallel 16:
python3 tools/matrix_benchmark.py run --model gemma4-26b-a4b --plan plan-8k.json --corpus corpus.txt \
  --label SOURCE-AND-CONFIG --source-dir SERVED_SRC --out result.json --reps 5
python3 tools/matrix_benchmark.py summary result.json
# two or more server sessions per arm, alternating then reversed (A B B A):
python3 tools/matrix_benchmark.py compare refA.json,refB.json candA.json,candB.json \
  --calibration aa1.json,aa2.json --json comparison.json
```

The matrix server uses the [eight-V100 recipe](recipes/gemma-4.md#eight-v100s-tp8etp4)
with a fixed context that admits an 8,192-token prompt plus 512 output tokens.
Decode attention spans the allocation, so compare only results with the same
served context.

<a id="gemma-4-sm70-baseline-at-0913d721-2026-11-15"></a>
The baseline of 2026-11-15 for one request at a time is in the
[measurement archive](records/measurement-archive.md#gemma-4-sm70-baseline-at-0913d721-2026-11-15).

## Agent-session replay

The matrix starts each cell's requests together from cold prompts, so it never
sees what agent clients do: every turn resends a long, mostly cached
conversation plus a short uncached tail (the last tool result), several
sessions' turns interleave, and replies end in tool calls. Prefix resumes,
short prompt fills between decode rounds, and per-turn draft admission are
exercised only by that pattern. On 2026-12-04 a drafting-policy change that
won every matrix cell slowed two concurrent agent sessions at about 175K
context to 15-53 tok/s per reply, against 75-162 tok/s on the previous build.

`tools/agent_replay.py run` replays staggered tool-calling sessions: each has a
system context cut from the corpus, one `read_section` tool, and a fixed number
of turns. A reply that calls the tool gets the next corpus section (600-2,000
characters) as its result. Every turn is streamed and records time to first
token, decode rate, cached prompt tokens, and the server's per-request draft
trace (launch the server with `PROVIDERONE_DS41_DRAFT_TRACE=1`). Turn 0 of each
session is a cold fill and is excluded from the warm metrics.

Any change to drafting, draft admission, bypass widths, scheduling, prefix
reuse, or prompt chunking must run both contexts below on the reference and
candidate, in addition to the matrix:

```bash
# about 40K tokens per session
python3 tools/agent_replay.py run --url "$URL" --model "$MODEL" --sessions 2 \
  --turns 12 --context-chars 140000 --label "$LABEL" --out "$RESULT_40K"
# about 175K tokens per session (long agent contexts)
python3 tools/agent_replay.py run --url "$URL" --model "$MODEL" --sessions 2 \
  --turns 10 --context-chars 580000 --label "$LABEL" --out "$RESULT_175K"
python3 tools/agent_replay.py compare "$REFERENCE" "$CANDIDATE"
```

Judge `warm_decode_tps` (completion tokens over decode time across warm turns
with a decode interval; a turn whose reply arrived in one piece counts in
neither sum and in `untimed_warm_turns`), the 10th-percentile turn rate
`turn_decode_p10`, and summed warm turn time together with the trace counts.
`undrafted_admissions` counts replies that drafted not at all, and
`ordinary_fallbacks` counts replies with ordinary rounds. `compare` refuses
(exit 2) runs with errors, different (session, turn) sets or different
sessions, turns, context, output cap, stagger or mode: an errored session ends
early and would compare fewer, shorter turns.

### Replay decision rule

This rule decides every replay comparison:

- **Screen or decision.** One visit per arm is a screen and decides nothing.
  A decision needs at least two visits per arm and context, in alternating then
  reversed order (A B B A).
- **Regression.** A metric regresses when every candidate visit is worse than
  every reference visit and the difference of the arm means exceeds the spread
  between the reference's own visits.
- **Gain.** A metric gains under the mirror condition.
- **Uncertain.** Anything else is uncertain: neither a win nor a tie. When the
  candidate's point estimate is worse, it needs more visits before adoption.
- **Blocking.** A regression in either context blocks adoption even when the
  matrix improves.
- **Output-changing candidates.** When the arms' replies differ, the visits
  replay different conversations. Their decode differences then also carry
  draft acceptance on those trajectories, as in trajectory-changed matrix
  cells. Judge acceptance with the paired acceptance test, and treat the replay
  difference as unpaired.

After deploying, also read production's own `done` lines (`docker logs`): the
per-request `tok/s`, `dspark_admission`, and `dspark_fallback` fields, grouped
by prompt length, against the previous deployment's log, which stays with its
stopped rollback container.

## Campaign tools for one GPU

`tools/campaign_*.py` compare two configurations of one server at prompt depths up to its full context. They were made for the
GB10. The first two need Python 3.11 or newer and nothing else; the others run in the serving image. Every subcommand answers
`--help`.

| Tool | Does |
| --- | --- |
| `campaign_bench.py` | Runs each prompt cold and then from the cache, greedy and with the model card's sampling. `analyze` gives means with 95% t intervals over server starts and, for runs in A B B A order, ratios against a base configuration. |
| `campaign_gates.py` | Four pass/fail tests: tool calls, recall of keys hidden in a long text, equal answers when repeated or resumed from the cache, equal greedy answers with and without drafts. |
| `campaign_golden.py` | Writes the reference for the KL comparison: the unquantized BF16 checkpoint run with Hugging Face transformers in float32. |
| `campaign_kl.py` | Scores fixed texts token by token and compares the probabilities of two configurations. |
| `campaign_trace.py` | Records one decode request with `torch.profiler`: a Perfetto trace and a summary for each round. |

### Speed and gates

A **profile** (JSON) holds the facts of a model: `model` (served name), `context`, `max_tokens`, `eos_token_ids`, `card_sampling`
with `think` and `nothink`, the prompt `depths`, the `workloads` (pairs of depth and task), the `thinking` modes and the
`schedule` of requests.

```bash
python3 tools/campaign_bench.py corpus corpus.txt docs src
python3 tools/campaign_bench.py prompts http://127.0.0.1:8080 profile.json corpus.txt prompts.json
# one run for each server start, in a directory PREFIX-c<cycle>-<position>-<variant>
mkdir -p runs/kv-c1-1-base
python3 tools/campaign_bench.py run http://127.0.0.1:8080 profile.json prompts.json runs/kv-c1-1-base/bench.json
python3 tools/campaign_bench.py analyze runs kv --base base

python3 tools/campaign_gates.py all --url http://127.0.0.1:8080 --profile profile.json \
  --prompts prompts.json --corpus corpus.txt --out gates.json
```

- `analyze` also names runs that stopped early, replies shorter than the budget and runs made with different versions of the tool.
- A gate that could not test what it promises is **incomplete**, never a pass: for example, no prompt came from the cache, or a
  greedy reply checked no draft.
- Prompts above 65,536 tokens are held back unless you pass `--allow-long-prefill`. A gate with a held prompt does not pass.
- `--progress FILE` writes the current phase and request for a watchdog, at most once a second.
- `--hot-flag FILE` (default `$TFC_HOT_FLAG`) waits before each new prompt while that file exists, for at most 600 seconds. After
  that the tool stops with an error. The waiting time is recorded as `hot_wait_s`, apart from the timings.

### KL against a reference

```bash
# in the serving image; the flags after -- are the configuration under test
python tools/campaign_kl.py dump --build --profile profile.json --corpus corpus.txt \
  --eval eval.json --out first.npz -- serve MODEL FLAGS
python tools/campaign_golden.py --model BF16_MODEL_DIR --source REPO@REVISION --eval eval.json --out golden.npz
python tools/campaign_kl.py dump --eval eval.json --reference golden.npz --out old.npz -- serve MODEL FLAGS
python tools/campaign_kl.py dump --eval eval.json --reference golden.npz --out new.npz -- serve MODEL OTHER_FLAGS
python tools/campaign_kl.py calibrate golden.npz old.npz NAME1=DUMP1 NAME2=DUMP2 NAME3=DUMP3 NAME4=DUMP4 --out calibration.json
python tools/campaign_kl.py gate golden.npz old.npz new.npz --calibration calibration.json
```

- The KL divergence covers the reference's 1,024 most likely tokens and one bucket for the rest, so it is a lower bound. The gate
  also compares how often the most likely token agrees.
- `gate` fails when a 95% block-bootstrap interval lies wholly beyond its margin, passes when it lies within, and is incomplete
  between.
- `calibrate` derives the margins from 4 to 6 variants of the base that only change the order of a sum. Without a calibration
  the result is `uncalibrated`, not a pass.
- `append` adds items to a reference, `subset` cuts it to shorter prompts (`--max-prompt-tokens N`). Both write into a new
  directory.

### Traces and exit codes

`campaign_trace.py --out NEW_DIR -- serve MODEL FLAGS` profiles a greedy request; `--temperature`, `--top-k`, `--top-p` and
`--seed` select another policy. Timings under the profiler show where time goes; measure speed without it. On DeepSeek-V4.1, use
the [round profiler](development/performance-engineering.md).

The gates and the KL tool exit with 1 for a failure, 3 for incomplete or uncalibrated and 4 for an error. An error is never a
verdict. What each recorded field proves: [campaign records](records/campaign-evidence.md).

Two older tools, `gemma4_cuda_head_bench.py` and `gemma4_cuda_proposal_qualify.py`, compare head and proposal variants of Gemma 4
on a GB10. They belong to finished work; their first lines describe them.
