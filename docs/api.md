# Compatible APIs

The base URL is `http://127.0.0.1:8080/v1` with the default server settings.

## API keys

Both servers accept repeated `--api-key KEY`, comma-separated `TENSORFOLD_API_KEY`, and `--api-key-file PATH`.
The sources add keys together. A file has one key per line, optional `label: key` entries, and lines starting with
`#` for comments. Set its permissions to `0600`; startup refuses a file readable by other users.
The server stores SHA-256 digests and compares every configured digest for each authentication attempt.

Send `Authorization: Bearer KEY` from OpenAI-compatible clients, or `x-api-key: KEY` from Messages clients.
Missing or invalid credentials return HTTP 401 with `WWW-Authenticate: Bearer` and the route's error format.
All `/v1/*`, tokenization, metrics, statistics and their inference aliases require a key; `--metrics-open` opens both
metrics routes and both statistics routes. `/health` remains open and returns only `{"status":"ok"}` when keys are configured.
With no keys, the existing open routes and health details stay unchanged; a non-loopback bind prints a warning.

Replace the key file atomically to rotate keys. Its modification time is checked at most once a second; SIGHUP
requests an immediate reload. An empty, unreadable or malformed replacement closes authenticated routes until a
valid file returns. Request logs and `tensorfold:requests_total` use labels, never keys or digests.
Unnamed keys receive `cli-N`, `env-N` or `file-N` labels. Labels contain at most 64 letters, digits, dots,
underscores or hyphens; choose non-secret labels.

For the [control room](control.md), `tensorfold tui --url URL --token-env VARIABLE` sends that variable's value as a bearer key.
Prefer a restricted file over command-line keys, which can appear in the operating system's process list.

| Route | Behavior |
| --- | --- |
| `GET /v1/models` | Served model ID and any configured aliases, each with `created` (this server's start) and vLLM's `max_model_len` (the served context length) |
| `GET /v1/models/{model}` | One served ID's model object; 404 `model_not_found` for any other |
| `GET /health` | Server health and available status information |
| `GET /metrics`, `GET /v1/metrics` | Prometheus text: requests, KV memory, prefix cache, drafts and latency |
| `GET /stats`, `GET /v1/stats` | One JSON snapshot: server identity, model, limits, load, KV memory, prefix cache and totals |
| `GET /v1/runtime`, `POST /v1/runtime` | Adaptive GGUF CUDA execution settings, request/prefix-cache counts, placement and verified profile controls; other engines have no such controls |
| `POST /v1/chat/completions` | Text chat, optional image input, tools and reasoning; streamed or non-streamed |
| `POST /v1/completions` | Raw text without a chat template, or token IDs |
| `POST /v1/messages` | Anthropic Messages: text, supported images, function tools and thinking; JSON or SSE |
| `POST /v1/messages/count_tokens` | Render the same model prompt without generating |
| `POST /tokenize`, `POST /v1/tokenize` | vLLM's: a `prompt`'s token IDs, or the IDs a chat request's `messages` render to |
| `POST /detokenize`, `POST /v1/detokenize` | vLLM's: the text of `tokens`, special tokens included |
| `POST /v1/responses` | OpenAI's Responses API, run as the equivalent chat completion; streamed or non-streamed |
| `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` | A stored response, or remove it |
| `POST /v1/responses/input_tokens` | A Responses request's input tokens, rendered as its chat completion runs them; no text is generated |
| `POST /v1/decisions` | Choice, score, and yes/no probabilities from the next-token logits; no text is generated |

The standard CUDA server supports exact counting for Harness and other clients through `/v1/tokenize`.
For chat requests it includes the served `model` (including a requested alias), `context_length`,
the version-1 count marker `harness_tokenizer_version`, and captured renderer metadata. Counting
uses generation's CPU preparation without running the engine or reserving a lane. Histories beyond
the served context can be counted, with the server's independent media limits still enforced.
Launch thinking settings are defaults that requests can override.

The CUDA tokenizer retains the vLLM-compatible `count`, `max_model_len` and `tokens` fields by
default. Send `return_tokens: false` to omit the token array or `return_prompt: true` to inspect the
decoded render, including special tokens. Prompt inspection is bounded by the render's JSON byte
budget. These options do not alter prompt preparation or token counts.

Discovery probes the active default and tool renderers. Stable agreement on both routes governs
the advertised `thinking_control`, `reasoning_replay_field` and `preserve_reasoning` fields by
default. The native DeepSeek-V4.1 renderer verifies that both routes read
`reasoning_content` and match their declared policies. It then advertises
`preserve_reasoning: true` so clients can retain history before choosing a
route. The encoder still drops older reasoning for plain thinking requests
and keeps it for requests that advertise tools. The fingerprint identifies
the captured renderer source.

`reasoning_efforts` lists the efforts the active renderer names. `reasoning_effort_aliases` maps
each other canonical effort a request may send to the named level it renders as (the nearest,
ties going higher: Qwen3.8's `high` and `max` render as `xhigh`, `minimal` as `low`), so clients
can offer only named levels and still accept older spellings. An effort that reaches the renderer
unnamed (such as `xhigh` for a template that names `low`, `high` and `max`) has no alias.

Late system-message discovery checks distinct prior-user, assistant, late-system
and following-user markers in rendered order. A template that hoists system text
into an opening header, drops/duplicates a marker or explicitly rejects the
history uses the existing user-role fallback for later instructions. Unexpected
renderer/resource failures propagate instead of silently caching that fallback.
This is a rendering probe; it does not change the selected template or Harness.

Completions take a string `prompt` (`add_special_tokens` defaults to false) or one list of token IDs.
A batch of several prompts receives HTTP 400.

In chat requests, literal control-token spellings in message content, tool
arguments/results and replayed reasoning remain ordinary model text. The same
protected prompt IDs are used for generation and counting; no U+200B is inserted
into the logical text. Native template framing retains its control-token role.
The raw completions and raw tokenization interfaces above deliberately retain
their native prompt-syntax contract.

`model` names the served ID (`--name`) or an `--alias`, as `/v1/models` lists them; a request that omits it (or sends
null) is served as `--name`. Any other ID receives HTTP 404 with OpenAI's `model_not_found` error on every generation
and tokenization route (chat, completions, Responses and its `input_tokens`, Messages and their token count,
`/tokenize`, `/detokenize`, decisions); Messages routes answer Anthropic's `not_found_error`. Point a client that asks for
several IDs (Claude Code's background model, say) at served IDs, or add them with `--alias`. On GLM-5.3 a draft policy
follows the served ID after `@` (`ID@POLICY`).

`/tokenize` takes vLLM's fields: a `prompt` string (`add_special_tokens`, default true), or `messages` with the
chat fields that shape the prompt (`tools`, `reasoning_effort`, `chat_template_kwargs`) and `add_generation_prompt`
(default true). It returns `count`, `max_model_len` (the context window) and
`tokens`, and `token_strs` with `return_token_strs: true`. The IDs are the ones the chat route runs for the same
request, images expanded. `/detokenize` takes `tokens` and returns `prompt`.
With `--vision`, supported Qwen3.5/3.8 dense checkpoints accept `image_url` content parts alongside text in user
messages and in tool results (`role: "tool"`), such as an agent's screenshots.
See [image input](vision.md) for data URLs, public image URLs, limits and cache behavior.
The dense Gemma 4 E2B/E4B CUDA frontend adds native image/video and audio input
with `--vision`; see the [E2B baseline](recipes/gemma-4-e2b.md) and
[E4B candidate scope](recipes/gemma-4-e4b.md).
Gemma 4 26B-A4B accepts embedded images and videos with `--vision` on GB10 and on eight V100s (`--tp 8`,
live on the V100 production server since 2026-12-19); both refuse `--vision-urls`, and the V100 lane refuses prompt scoring of media
prompts ([recipe](recipes/gemma-4.md#eight-v100s-tp8etp4)).
Audio uses user content parts shaped as
`{"type":"input_audio","input_audio":{"data":"BASE64","format":"wav"}}`
(or `"mp3"`). The same nested part is accepted in Responses input messages when
the loaded frontend supports audio. Clips are limited to 30 seconds each and
produce text replies. Other frontends reject audio. Unsupported media and
non-text output requests receive HTTP 400.
Video inputs supply visual frames and timestamps; send a separate `input_audio`
part when the soundtrack is needed. Automatic soundtrack extraction is not
currently exposed by this API.

Flash Next's RAM expert cache, optional host pinning, shared KV-window budget and
same-host NCCL expert ranks are startup settings. Rank 0 owns the HTTP server;
followers execute their routed experts. The standard CUDA server handles `/v1/tokenize`.
A shared KV budget can queue a
request or stop the newest blocked request with an explicit error; existing
`memory_waits` and `memory_stops` statistics and metrics expose that pressure.
See [desktop configuration and validation](records/desktop-report-remediation.md).

## Decisions

`POST /v1/decisions` is available on GLM and single-GPU Flash Next.
Unsupported engines return HTTP 400.
The prompt wording is SGLang's decision prompt format version 1: the input, a blank line, the question, one line per
option, level, or described yes or no answer, and a closing instruction to answer with one label. Choice labels are
`A` to `Z`, score labels are `0` to `9`, and a yes/no question uses `yes` and `no`. Each label must be one distinct
token at the answer position. Thinking stays off. The response carries `prompt_format_version`, `answers` keyed by
question id, and `usage.completion_tokens` 0. `probabilities` are a softmax over the label logits divided by
`temperature` (default 1). `label_mass` is the full-vocabulary probability of those labels and does not use
`temperature`. A request the tokenizer or the context window cannot score returns HTTP 400.
For decisions, `chat_template_kwargs` may be omitted, null, or an object containing only
`enable_thinking: false`; other types, keys, or thinking values return HTTP 400.

## Request fields

| Field | Meaning | Support |
| --- | --- | --- |
| `messages` | Text messages, including system, developer, assistant tool calls and tool results | All families |
| `tools` | OpenAI function tools; `function.strict: true` holds each call to its schema ([strict function tools](#strict-function-tools)) | All families |
| `tool_choice` | `none` hides tools from the template; `required` or a named function makes the reply call a tool | All families |
| `parallel_tool_calls` | False returns at most one completed call | All families |
| `max_tokens`, `max_completion_tokens` | Explicit reply limit; rejected if prompt plus reply exceeds the window. Absent, `null` or `0` means the server default (`--max-tokens`), limited to the room the prompt leaves | All families |
| `temperature`, `top_p`, `top_k`, `min_p` | Sampling overrides; zero `temperature` or zero `top_p` is greedy | All families |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | OpenAI presence/frequency and vLLM repetition penalties ([penalties](#penalties)); greedy replies are penalized too | CUDA Gemma 4, Qwen dense and Qwen3.6 MoE CT NVFP4 on one GPU; others 400 |
| `logit_bias` | Request-local token-ID to additive score map; finite values -100 to 100, before sampling ([penalties](#penalties)) | Same supported single-GPU CUDA penalty paths; active bias elsewhere 400 |
| `seed` | Sampling key; without one each request draws a fresh random seed | All families |
| `stream` | Server-sent events; the last event carries usage | All families |
| `stream_options.include_usage` | Usage in its own final event with `"choices": []`, not on the finish event | All families |
| `chat_template_kwargs.enable_thinking` | Template thinking toggle; `chat_template_kwargs.thinking` (`true`/`false` or `{"type": "enabled"}`/`{"type": "disabled"}`, as DeepSeek-V4 clients send it) is read the same way when `enable_thinking` is absent; other values are ignored | All families |
| `draft` | False selects the serial reference | When the engine has a serial switch |
| `response_format`, `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`, `structured_outputs` | A JSON schema, any JSON object, a regex, a choice or an EBNF grammar the reply must match | See [structured output](#structured-output) |
| `ignore_eos` | Disable model end-of-sequence stopping; the reply limit still applies. Incompatible with active structured output or strict tools (HTTP 400 before generation). | See family recipe |
| `stop` | Stop at a string or any string in a list; omit the matched text from the response | All families |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` | All families |
| `thinking_budget` | Token-count limit inside reasoning; omitted/null inherits the launch default, explicit `0` is unlimited | All families |
| `thinking_loop_guard` | `true`/`false`: close the reasoning block when it starts repeating itself ([thinking loop guard](#thinking-loop-guard)); omitted/null inherits `--thinking-loop-guard` (off by default); anything else is HTTP 400 | CUDA chat with thinking on |
| `priority` | `background` yields to foreground requests | All families |
| `service_tier` | `flex` is `priority: "background"` when the request sends no `priority`; other tiers change nothing | All families |
| `return_progress` | With `stream`, llama.cpp's `prompt_progress` frames while the prompt prefills (see Responses) | CUDA Flash Next `--parallel`, Gemma 4 |
| `user` (or header `X-Session-Id`, which wins) | Session id of the request's conversation: when the request finishes its kept prefix chain is evicted last for `--prefix-pin-ttl` seconds, and the session's next request refreshes the pin (without one, a request finishing on the same chain refreshes it). Grants no authority; never changes a reply. Chat and text completions only (Responses and Messages requests pin by chain) | CUDA Gemma 4 and DeepSeek-V4.1 `--tp 8` |

`n` must be 1; multiple choices receive HTTP 400.

These fields are accepted and ignored: the reply is the one the request would get without them. Chat: `verbosity`, `functions` and `function_call`,
`web_search_options`, `moderation` (no moderation result is returned), `prediction`, `store`, `metadata`, `user`
(except as the session id above), `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention` and `stream_options.include_obfuscation`;
`tool_choice: {"type": "allowed_tools", ...}` runs as `auto` over every offered tool (the Responses API applies the
allowed list). Completions: `echo`, `suffix` and `best_of`. The prefix cache is automatic, and replies do not depend on
it.

CUDA Flash Next on one GPU supports `logprobs: true` and `top_logprobs` from 0 through 20 for nonstreamed text chat
with thinking off, without tools, stop strings or structured output. Each visible token has its `token`, `bytes`,
`logprob` and requested `top_logprobs` in `choices[0].logprobs.content`. Probabilities describe the raw target-model
distribution at temperature 1, before temperature, top-k or top-p sampling filters, including when generation is
greedy. Alternatives are tokenizer tokens and may include leading spaces; `bytes` preserves partial UTF-8 sequences.
Unsupported backends, engines and request modes return HTTP 400 when probabilities are requested.
`ignore_eos: true` keeps user-supplied `stop` strings active, including when a stop string spans streamed chunks.
The server rejects a non-boolean `ignore_eos` or a malformed `stop` with HTTP 400 before a stream opens.
The server rejects malformed `temperature`, `top_p`, `top_k` and `seed` values with HTTP 400, whether or not
the request samples: booleans, non-finite numbers, non-numeric strings, non-integral `top_k` or `seed`, and a
`top_p` outside 0 to 1.
`top_k` at zero or below disables top-k filtering, and null sampling fields retain server defaults. `top_p` 1
disables the nucleus cut; `top_p` 0 keeps only the likeliest token, as Transformers' top-p filter always keeps one,
so the reply is greedy. Fields that the request, the server flags and `generation_config.json` all leave unset
usually fall back to temperature 0 (greedy), with top-k, top-p and min-p off.
Native CUDA DeepSeek-V4.1 defaults to temperature 1.0 and top-p 1.0 for both
plain and tool requests. Request values, launch flags and checkpoint defaults
take precedence for each field.
The omitted reply limit uses the launch `--max-tokens`, then checkpoint
`max_new_tokens`, then 4096. Reply EOS defaults also include the tokenizer's
declared EOS; repeatable launch `--eos-token-id` replaces that set before engine
initialization. Template source/name launch overrides apply to rendering, strict
format checks and counting together. See [model metadata](model-metadata.md).
With top-k off, a CUDA draw cuts the top-p nucleus by each token's probability mass in 40-bit fixed point, so one GPU
and two GPUs holding halves of the vocabulary draw the same token: each GPU reads its 1,024 best candidates, and its
whole vocabulary shard when a row's nucleus runs past them (or with `top_p` 1 and no `min_p`).
`min_p` (0 to 1; 0 is off) keeps, after the top-k and top-p cuts, only the tokens at least `min_p` times as likely
as the likeliest one after temperature; the top-p cut is taken without it, as SGLang does (vLLM applies `min_p`
first). A value outside 0 to 1 gets HTTP 400. The same target filter applies with drafting enabled or disabled.

### Sampling under CUDA DFlash

CUDA Gemma 4 DFlash, Qwen dense DFlash2 and Qwen3.6 CT NVFP4 DFlash use standard rejection sampling for sampled
requests. It preserves the target distribution after grammar masks, penalties, temperature and sampling filters.
A fixed seed and engine configuration reproduce the same drafted request across cache reuse and supported batching;
sampled tokens can differ from `"draft": false` or from another proposal precision/configuration. Greedy requests
retain full-token serial identity. Other engine/backend sampling contracts retain their own scope.

The stochastic drafter uses a fixed request-local linear proposal block with independent proposal, acceptance and
residual random streams. Greedy drafting retains its existing tree/chain policy. A background request that yields
its lane continues from the tokens it already sent, at the same positions and keys. See [migration validation](records/rejection-sampling-validation.md) for the
implementation checkpoint and outstanding installed/native/model gates; historical coupled-sampler measurements
do not qualify the migrated implementation.

### Reproducibility on DeepSeek-V4.1 CUDA

DeepSeek-V4.1 `--tp 8` (ETP 4, 2 or 1, DSpark on or off) draws each sampled token with noise keyed by the request's
seed, the position and the token id, and a greedy token is the argmax, so a reply is fixed by its scores. The scores themselves are reproducible bit for bit only
when the request runs the same kernels on the same row shapes again. That holds for:

- the same request sent again alone (one stream, C1) to the same server, with the same prompt, seed, sampling
  settings, `draft` setting and prefix-cache state (for example cold both times, or both resuming the same kept
  prefix), with no expert rebalance in between. The kernels use no floating-point atomics, and the collectives' order
  is fixed by shape.

It does not hold, and replies may differ (greedy ones included), when any of these change:

- **Concurrent batching.** Batch composition depends on arrival timing, and these choices depend on the number of
  rows in a step. The TP8 sums of attention and MoE partials add up each group of four GPUs first and
  then the two groups, in one order, up to 80 rows of 5,120 at ETP 4, 16 at ETP 2 and 11 at ETP 1 (34 in
  DSpark frames that choose their row count); above that they are NCCL-ordered. The quantized dense projections are row-count
  independent up to 64 rows and run cuBLAS above. With a RotorQuant KV format, the query stage (with the indexer's
  query) and the compressor each run one kernel up to 64 rows and others above. With the FP8/FP4 KV format, the indexer
  query/key and ratio-1 compressor projections run cuBLAS at every row count, whose tiling depends on M; the ratio-2
  compressor projection changes kernels at 16 and 256 rows; compressed attention changes from gather + bmm to the fused
  kernel at 33 step tokens, and window attention at 2. Decode graphs pad rows to their bucket. The row count
  of a DSpark verify frame depends on the number of drafting streams and, for some counts, on how confident all their
  drafts are. At ETP 4 with expert balancing on, both EP groups hold some experts, and a step of up to 64 rows gives
  each of them to the group with less to do, which depends on all rows' routes; it decides the order in which a token's
  experts are added up. The per-row Triton/CUDA kernels themselves are batch invariant (an expert's output, the indexer
  score kernels, dense rows up to 64): what differs are the row-count-dependent choices above.
- **Drafting.** Verify rows are computed in multi-row frames and decode rows are not, so their scores are not bit
  identical. Each emitted token is still the target's own keyed draw (greedy: argmax) from its verify row, so drafting
  adds no drafter bias to the reply's distribution. A drafted reply can still differ from its `"draft": false` run
  wherever a draw or argmax sits at a near tie.
- **Prefix-cache state.** A resumed prefix holds the KV its first run wrote (reply tokens' KV from decode or verify
  rows), and a cold prompt recomputes it with prefill kernels on other chunk shapes.
- **Expert placement.** A live rebalance (at most once an hour) sums the experts in another order, and so can a restart:
  on another placement, or at ETP 4 with other experts held twice, which each start chooses from the routes counted so far.

The differences are rounding-level (FP16/FP32 sums in another order or by another kernel); teacher-forced quality
and draft acceptance are measured, not assumed to match across them. A `--parallel` background request that yields
its lane therefore does not decode its reply again: it continues from its prompt plus the tokens it already sent, in
another lane and batch, with each later token drawn under the same position key as an uninterrupted run.

### Penalties

`logit_bias` follows the [additive OpenAI score convention](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create):
an object such as `{"123": -100, "456": 2.5}` maps canonical decimal token IDs in the actual output vocabulary to
finite adjustments in [-100, 100]. TensorFold adds them in float32 after repetition/frequency/presence penalties and
before temperature, top-k, top-p, min-p, greedy argmax and effective target-p extraction. Null, an empty map or only
zero adjustments is off. A negative finite value is strong suppression, **not a universal hard ban**; the effect
depends on other scores, temperature and numerical underflow. Grammar masks remain hard masks. Speculative rejection
uses this actual processed target p; an already drawn proposal/q is never rewritten. A candidate path that processes
history before its own draw includes the same adjustment in its recorded actual q. Cached raw logits remain reusable
by an unbiased request, and continuation preserves the request's bias. Unsupported engines and rank configurations refuse active
bias rather than ignore it. Responses forwards this TensorFold request extension to the same chat path.
Source support is implemented; container regression and installed live qualification remain pending for this increment.

`presence_penalty` and `frequency_penalty` (each -2 to 2; 0 is off) follow the OpenAI definition over the tokens the
reply has generated so far, reasoning included: a token's score loses `frequency_penalty` times its count plus
`presence_penalty` once it has appeared. `repetition_penalty` (greater than 0; 1 is off) follows vLLM and Hugging
Face over the prompt's and the reply's tokens: such a token's positive score is divided by it and any other score
multiplied by it. As in vLLM, repetition applies first, then frequency and presence, to the model's float32 scores
before temperature, top-k, top-p, min-p and the keyed draw (vLLM's float32 arithmetic, the division being a multiply by
`1 / repetition_penalty`; a finite score an extreme value would take past float32's range saturates there), and greedy
requests take the argmax of the penalized scores. Values outside those ranges get
HTTP 400; null keeps the server default: the launch flags `--presence-penalty`, `--frequency-penalty` and
`--repetition-penalty`, else `generation_config.json`'s `repetition_penalty`, else off. A speculative verify row is
penalized by the reply plus the drafts on its own path. The sampling contract above applies, and replies stay
independent of the prefix cache. A continuation after a thinking budget or a required tool call counts the reply
tokens it re-reads as reply. The CUDA Gemma 4, Qwen dense and Qwen3.6 MoE CT NVFP4 (DFlash) engines apply them on
one GPU, with single or concurrent streams. Two-rank Qwen and other CUDA
engines return HTTP 400 for an active penalty and report inapplicable penalty
defaults at startup.

On CUDA, stop strings are checked after every token on the generated text, reasoning included. Drafted and
`"draft": false` replies use the same stopping rule; usage and `token_sha` count the tokens through the one that
completes the match. The GLM engine, and Flash Next and Nemotron on two ranks, decode on after a match to an end
token or the reply limit; the server returns the reply only up to the match. Where a CUDA engine honors
`ignore_eos`, end tokens inside the reply are decoded into its text, and `finish_reason` is `length`
unless a stop string or a tool call ended the reply.

On CUDA, `--parallel auto` serves one request at a time, except Flash Next GGUF GPU histories, which compute equal
full-context capacity. An explicit `--parallel N` above one shares rounds for Qwen3.8-27B on one or two ranks,
Flash Next on one rank, Flash Next GGUF/SM70 on TP1/2/4/8, Gemma 4 on eight V100s (`--tp 8`, 1-32) and Qwen3.6 on
one rank; GLM and Nemotron stay serialized. The GGUF provider uses the same scheduler
and per-request cancellation. See the [V100 qualification](records/v100-flashnext-validation.md) for its tested scope.
For engines with a prefill progress callback, development source also polls
client cancellation at prompt chunk boundaries, including nonstream requests
without progress frames. This stops further submissions; already submitted CUDA
work must still retire before its owners can be released.
Development source emits existing SSE keepalive comments at accepted serial-queue,
supported prefill and withheld-output checkpoints, independently of
`return_progress`, with at least one second between these added comments. A tick
can open an accepted stream's headers; subsequent failures use the existing SSE
error frame and `[DONE]`. Preparation/admission refusals remain ordinary HTTP
errors. Nonstreaming replies remain one JSON response, with no keepalive bytes.
These source changes still require installed/API qualification before deployment.
When a client disconnects, its CUDA request stops at the next round, and a request still waiting behind
another in one-at-a-time serving does not start; serialized two-rank Flash Next, Nemotron and GLM requests finish on
both ranks. Under an explicit `--parallel N`, a request that has no tokens yet (queued, or its prompt prefilling) is
checked every 15 s: a stream whose headers are sent gets an SSE comment line (`: keepalive`), which Messages and
Responses streams pass on, so a client with an inactivity timeout keeps a long prefill; a queued request whose client
left is never admitted; and a Flash Next prompt still prefilling stops before its next pass, keeping the state its
passes committed, so the same prompt sent again resumes there. A background request (`priority: background`, or a
session-title request) waits behind foreground ones. One decoding yields to a foreground request that waits (between
rounds when one request runs at a time; its lane under `--parallel` when every lane is taken). Under `--parallel` it
later continues from its prompt plus the tokens it already sent (they are its context; nothing is sent twice; sampling
keeps its per-position keys), except a request under a grammar (`response_format`, strict tools) or with images, which
keeps its lane; FIFO admission orders every request by arrival instead. When one request runs at a time it replays
from its prompt later, and the server checks and suppresses the tokens it already sent, so the reply equals its solo
run where the engine reproduces it. A foreground prompt prefills before a background one. Under `--parallel`, the 27B and Qwen3.6
prefill a background prompt 1,024 rows a step, so a foreground prompt arriving meanwhile waits less: on one Spark, a
short foreground request 0.3 s into a background prompt's ~1 s prefill waited 0.57 s on Qwen3.6, against 0.70 s
without the priority and 0.04 s alone (the 27B: 0.69-0.89 s against 2.98-3.66 s). Flash Next, and an engine serving
one request at a time, finish a background prompt's prefill once it has started. DeepSeek-V4.1 on eight V100s pauses
any prompt inside its 8,192-row chunks: foreground prompts go before background ones, the one with the fewest tokens left
first, and a prompt that others pass keeps a guaranteed share. A long background prompt gets 10% of the time while a
foreground reply is being written
([order of prompts](recipes/deepseek-v41-v100.md#what-runs)). Two-rank engines serving one request
at a time only order the queue.

`--name-priority ID=background` gives one served id (`--name` or an `--alias`) a default priority: a request that
asks for it and sends no `priority` of its own is treated as `priority: "background"`. The request's own `priority`
field always wins over the default. This lets one CUDA server answer to several ids at their usual priority while a
background-only client (a batch extractor, say) gets one id that always yields, without sending the field itself.

## Messages and tools

Developer messages use system-message semantics. Only leading system and developer messages merge, in order,
into one leading system message (DeepSeek-V4.1's format has several system turns: each stays its own, and tools and
the reply format join the first). Later system and developer messages stay in place; when the template cannot
render a later system message, the server renders it as a user message. Text content parts concatenate
in order (DeepSeek-V4.1: joined with a blank line). Caller messages are not mutated.
Changing earlier rendered tokens can reduce prefix reuse.

DeepSeek-V4.1 prompts are TensorFold's version of DeepSeek's own encoder, built
in and used by default ([what it changes](recipes/deepseek-v41-v100.md#the-prompt)).
It accepts an explicit function namespace and returns it alongside the bare
function name. Existing qualified names such as `files::read` still round
trip as qualified names. For unconstrained replies, the actual generated
thinking and DSML control tokens establish framing, including after prose
with an unmatched quote or fence. Ordinary token sequences that spell the
same delimiters stay text, including inside tool arguments. Both the outer
call block and the inner invoke and parameter delimiters require generated
control tokens. Blanks between two of those tags carry nothing: one newline,
several, spaces or none read the same, and argument values keep every byte. A
block ends at its first generated closing tag, so a value may spell whole
blocks (a call that writes this documentation).
A call after an unmatched prose quote or fence, with or without a blank line
between them, is read only when the model ends the reply normally with that
block. A closed example stays text, and so does a mention of the tag or the
start of a block that another generated block follows. A call to a tool the
request does not offer returns as a call with the name the model wrote, so the
client can answer it with an error and the model can correct itself. A call to a
tool that a Responses `allowed_tools` list leaves out stays text: the client has
that tool and could run it. The name must be one a client could define: at most 128 ASCII letters, digits, `_`, `-` and
dots, not starting with a dot, and at most one `::` namespace. The server log
counts such calls (`called tools the request does not offer: 1`), and strict
tools never produce one. A request without tools, or with `tool_choice: "none"`,
gets every block as text. When a request with tools keeps a block as text, the
server log names the reason and none of the reply's words:
`kept a tool-call block as text:` `literal` (its opener or closer is
ordinary tokens), `cut` (the block or the reply did not end), `malformed`,
`placeholder` (a name that is no function's, such as `$TOOL_NAME`), `withheld`
(a tool `allowed_tools` leaves out) or `quoted` (an example or a mention).

New function-tool definitions require a string name containing a non-whitespace
character. Invalid definitions are rejected before rendering or generation on
both endpoints; names are not accepted by converting numbers or objects to text.

Qwen XML tool parameters use the offered schema's explicit type for arrays, objects, booleans,
integers, numbers and nulls, streamed or not. Strings preserve text and whitespace. Malformed or mismatched values
remain strings for the client to validate. Union types and schema references are not resolved by this conversion.

A reply that is not a call returns as content, never an error: prose, JSON that names no offered tool
(a structured answer), and malformed or unoffered `<tool_call>` blocks, which keep their text (DeepSeek-V4.1's
unoffered calls: above).
The server repairs Qwen envelope slips before parsing, streamed or not: a doubled `<tool_call>` opener or
`</tool_call>` closer counts once, each complete `<function=…>` block of an envelope holding several is its own call,
and a finished reply whose last envelope holds only complete functions is read as if it had written the closer.

With `parallel_tool_calls: false`, the server buffers tool deltas until it can return the first valid
completed call. Prose and reasoning can still stream. On CUDA, a reply whose block is malformed or unoffered and
that has no other text returns the block's text as its content rather than an empty reply. Usage counts the entire decoded reply, including
additional calls omitted from the response. Otherwise the server streams each Qwen XML call as it is written: a
delta with the call's id and name, then its arguments in pieces; a call the streamer can't follow arrives whole at
the end.

With `tool_choice: "required"`, or a function named in `tool_choice`, the reply's answer (after any think block
or thought channel) opens a call to an offered tool. The server replaces the first answer token that isn't
whitespace with the tool-call opener (`<tool_call>`, or Gemma 4's `<|tool_call>`) and the template's text before a
tool name, then holds the name to the offered tools: a token that leaves them is replaced by the rest of the first
offered name its written part starts. The template's own rendered call gives that text. A named function is the
only tool the template offers. Each fix depends only on the tokens before it; the same prefix receives the same
envelope fix in drafted, serial and concurrent decoding. The server stops the engine at a fix and decodes on from the reply. The model writes the arguments; a malformed call returns as content. A request with strict
tools uses their grammar instead (below), which also holds the arguments.

## Structured output

DeepSeek-V4.1 also reads the requested format: its prompt states a `response_format` schema as the client wrote it
(or `{"type": "json_object"}`) at the end of the first system message, as DeepSeek's encoder does, so the model knows
the fields and allowed values while it thinks. `/v1/tokenize` counts that text. Other models, and the `guided_*` and
`structured_outputs` fields on every model, only constrain the reply: describe the format in the messages.

Supported model/backend configurations enforce `response_format` (`{"type": "json_schema", "json_schema": {"schema": ...}}`
or `{"type": "json_object"}`) and vLLM's `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` (EBNF) and
`structured_outputs` (`json`, `json_object`, `regex`, `choice` or `grammar`) on CUDA with one or two
GPUs, alone or under supported `--parallel N` modes. The modern Flash Next provider refuses `--parallel` on two CUDA ranks; other engine/mode support follows
its family contract. GGUF/SM70 concurrent TP has separate [qualification](records/v100-flashnext-validation.md);
this V100 foundation does not install the optional grammar extra. It needs xgrammar on the server: `pip install 'tensorfold[grammar]'`, which also
installs Torch. Drafting stays on. The engine masks each target row to the tokens the grammar allows
after that row's path and omits invalid verification paths. The sampling contract above applies to constrained
replies, including its distinction between greedy identity and sampled distribution preservation. Two GPUs compile the same grammar and mask
their own vocabulary columns. With thinking on, the grammar starts after the think end (`</think>`, or Gemma 4's
`<channel|>`), and a thinking budget's close stops at that token. The grammar allows the end token only once the value
is complete; a reply cut at `max_tokens` is incomplete, with `finish_reason: "length"`. JSON grammars allow at most
32 blank characters between two tokens (pretty-printing fits; a run of blank lines does not), so a model cannot fill
its reply with whitespace inside an unfinished value.

HTTP 400 comes before any token for a malformed field, a grammar xgrammar cannot compile (with xgrammar's reason), a
server without xgrammar (with the install command), and a grammar sent with `tool_choice: "required"`, a named
function or strict function tools. A reply whose grammar fails while decoding ends with HTTP 500 (an error event when
streaming); the other requests go on.

Tensor-parallel grammar limit: on tensor-parallel Flash Next CUDA (the V100 TP8 path) every rank receives a request
in one command frame whose size is bounded per configuration (`rank_protocol.tp_frame_bytes`: 1 MiB + 44 bytes per
context token + four times `TP_GRAMMAR_BYTES` = 2 MiB of grammar source). A request whose grammar (structured output
or tool definitions, after expansion) does not fit is refused before any rank receives it, with an error naming "the
N-byte tensor-parallel transport envelope"; the other requests go on. Single-GPU and media configurations keep the
96 MiB transport cap.

## Strict function tools

A request whose active tools (after `tool_choice`) include `"strict": true` (`tools[].function.strict` in chat,
`tools[].strict` in Responses) decodes under one xgrammar grammar built from them, with the structured-output machinery
above: drafting stays on, the sampling contract above applies, and under `--parallel` a background request keeps its
lane (a grammar's state does not move to another lane); one request at a time, it yields and replays under the
grammar from the start. `strict` must be a boolean or null. With thinking on, the
grammar starts after `</think>`, so reasoning is never constrained, and a thinking budget's close stops at that token.
The grammar holds only the calls and what `tool_choice` asks; prose is the model's own.

- **Calls** are the chat template's Qwen XML markup to an offered tool,
  `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n…</function>\n</tool_call>`. Parameters come
  in the schema's order; ones not in `required` may be left out, never repeated or added. A string parameter's value
  is its raw text, as the template renders arguments; a string-or-null parameter is raw text or `null` (read as
  null); any other value is JSON per the parameter's schema (`true`, `null`), with at most 32 blank characters in a
  run. CUDA also recognizes the exact XML profile that renders scalar booleans/null as `True`, `False`, `None`,
  while retaining raw strings and canonical JSON containers. It constrains those scalar spellings and returns
  canonical JSON arguments. A raw string `True` or `None` remains a string. A nullable raw string is refused when
  its grammar may also spell `None`, since the template cannot distinguish that string from null; an unambiguous
  enum or a pattern proved to exclude it can be enforced. Recognition checks booleans, null and nested values as
  well as strings and numbers; other encodings remain unsupported. The standard JSON-scalar XML path is unchanged.
  CUDA also enforces Gemma 4's native `<|tool_call>call:NAME{key:value,…}<tool_call|>` markup, with sorted bare keys
  and `<|"|>`-delimited strings. Null is spelled as the selected template renders it: `None` in Google's launch
  template, `null` in its current one. Only that spelling is allowed and read.
  DeepSeek-V4.1 development source uses its native `<｜DSML｜ calls>` block with `invoke` and `parameter` tags.
  Its `string="true"` parameters carry raw text, and `string="false"` parameters carry JSON values.
  The flag distinguishes strings from null and other types. A strict DSML call uses only the declared
  parameter names. Standard `/v1/tokenize` validates the same request schema and counts its native prompt.
  With thinking enabled, DeepSeek starts enforcing the answer grammar after its native `</think>` close.
  Tool markup inside still-open reasoning stays in the reasoning stream. Streaming publishes complete
  DSML blocks as tool-call deltas.
  Full-checkpoint CUDA serving verification is pending.
- **`tool_choice`:** `auto` leaves text free before, between and after calls, and the model may answer without one;
  `required` or a named function allows only blanks (at most 32) and calls separated by newlines.
  `parallel_tool_calls: false` ends the reply after its first call.
- **Tools without `strict`** in the same request keep their names and markup well formed; their values are not
  checked and decode as for any request.
- **Reading:** the server reads strict replies exactly as the grammar wrote them, not with the lenient parser above.
  `arguments` keeps each JSON value as the model wrote it (spacing included); the Python-scalar XML profile converts
  only its scalar spellings to JSON. Streamed deltas add up to the same argument string. A call cut short by
  `max_tokens` or a stop string stays text; streaming clients may already have received its partial call deltas.
  On CUDA, an unfinished strict call reports `length` or `stop`, including when an earlier call completed, and never claims
  a `tool_calls` finish. Earlier completed calls remain available. In development
  source, the selected offered-name call header outside code or quoted data
  confirms strict intent even inside open reasoning. Its tentative bytes are
  withheld until confirmation; the whole header then belongs to the answer and
  arguments are grammar-masked. A bare opener or quoted example is not a call.

The supported schemas are [OpenAI's strict-mode
subset](https://developers.openai.com/api/docs/guides/structured-outputs#supported-schemas): types (or a list of
them), `enum`, `const`, `anyOf`, provably disjoint `oneOf`, `minLength`/`maxLength`, `properties`, `required`, `additionalProperties`, `items`, `minItems`/`maxItems`,
`pattern` (matched whole, as `response_format` does), `format` (`date-time`, `time`, `date`, `duration`, `email`,
`hostname`, `ipv4`, `ipv6`, `uuid`), `minimum`/`maximum` and their exclusive forms, `multipleOf` on integers, `$defs`
with local `$ref` to a subschema and recursion, and annotations (`title`, `description`, `default`, `examples`,
`$comment`, `deprecated`, `readOnly`, `writeOnly`). Beyond OpenAI's subset, optional properties and `uniqueItems` on
arrays over at most ten distinct string enum values are accepted for strict tools and strict response schemas. Such arrays use an exact grammar for the remaining
enum values, preserve every ordering, and obey their item-count bounds. Arbitrary uniqueness constraints are refused.
A call
never adds parameters its tool does not declare; a nested object adds properties only as its `additionalProperties`
allows (none when it is absent). HTTP 400 names the keyword and its path for anything else, including
general `uniqueItems`, unproved or overlapping `oneOf`, `allOf`, `not`,
`if`/`then`/`else`, `patternProperties`, `prefixItems`, `multipleOf` on numbers and references to other documents, and
past OpenAI's limits (10 nesting levels, 5,000 properties, 1,000 enum values, 120,000 characters of names and values;
an enum with more than 250 values has at most 15,000 string characters).
String bounds count decoded Unicode characters, not bytes or UTF-16 units. JSON escapes remain available; a
surrogate-pair escape counts once, while an unpaired surrogate escape follows the server JSON decoder's one-character
semantics. Raw XML and Gemma strings count their actual characters and retain their delimiter exclusions. Length bounds
must be non-negative integers in the pinned compiler's signed 32-bit range. Combining length with `pattern`/`format`,
or with literal constraints, is refused until that intersection can be enforced. The Python-scalar XML profile also
conservatively refuses nullable counted raw strings when their language may collide with its `None` null word.

The server counts the characters of a bounded string beside the grammar, so its token masks take well under a
millisecond (a few near a bound). Some strings are still counted inside the grammar, where each token can take hundreds
of milliseconds of CPU time on a large vocabulary while the server's other replies wait:

- a string that the same reply text can place in another branch of an `anyOf`/`oneOf` with other bounds, or with none.
  Branches with the same bounds at the same place are fine, and so are branches of different JSON types and objects
  that begin with a required property of another name or another `const`/`enum` value (a string, boolean, null or
  integer);
- every string of a request in which a `pattern` holds a non-ASCII character, or needs a quote, a backslash or a control
  character, and could go on past its own closing quote (`^é.*$`; `^é[a-z]*$` cannot);
- string-or-null values in the XML markup, and the strings of Gemma 4's calls.

There, give the branches the same bounds or a leading `const` property, or leave the bounds out. A schema whose unions
take more than 40,000 steps to compare is counted inside the grammar whole.

`oneOf` branches must be pairwise disjoint by JSON type (integer overlaps number), finite string/boolean/null values, or a common
required property with disjoint string/boolean/null constants or enums. An unproved intersection is HTTP 400;
`oneOf` never silently becomes `anyOf`. These new source adapters still require their pinned-container acceptance
checks and are not yet a deployed capability.

The server also bounds what OpenAI leaves open: `anyOf` and `$defs` nest at most 10 levels in one another, a JSON
parameter's schema holds at most 2,000 subschemas with the definitions it refers to (xgrammar 0.2.8 compiles
references recursively; a chain of 8,000 overflowed an 8 MB thread stack and killed the process), a `pattern` must be
a regular expression Python's `re` reads (which also bounds how deeply its groups nest), and the whole call grammar
must stay within 96 MiB (each JSON parameter carries the definitions and root schema it refers to). Shapes xgrammar
would not enforce whole are refused too: constraints beside `$ref`, anything but `type` beside `enum`, `const` or
`anyOf` (an `anyOf` branch must admit only the types listed beside it), a `const` beside an `enum` that does not list
it, type-specific keywords without a `type` or with several non-null types, `pattern` beside `format`, and
`multipleOf` with a range. Qwen XML refuses a parameter that admits strings and non-string values other than
null because it cannot identify their types. A raw string schema cannot refer back to itself. Patterns and
literal values must exclude the renderer's parameter delimiter (`</parameter>` for Qwen XML and
`</｜DSML｜ parameter>` for DeepSeek-V4.1). Tool and parameter names must fit the renderer's markup.
Strict tools require a supported renderer and an engine with grammar support. They are refused beside
`response_format` or the `guided_*` fields and on the modern Flash Next provider on two GPUs under `--parallel`.
`strict: false` keeps the lenient path. Clients that validate ordinary tool arguments before execution can explicitly
choose that path without changing their schemas. TensorFold never retries a strict request without enforcement or
silently drops its constraints.

Active structured output or strict tools cannot be combined with `ignore_eos: true`; the server returns HTTP 400
before generation or streaming. A grammar's terminal token ends its guarantee, so continuing past it cannot preserve
the requested constraint. Ordinary unconstrained requests, non-strict tools and tools disabled by `tool_choice: none`
retain normal `ignore_eos` behavior.

`response_format.json_schema.strict: true` is checked against the same enforceable subset before compilation;
unsupported constraints return HTTP 400. The bounded finite-string-enum uniqueness extension uses the same owned grammar in strict function tools and strict
response schemas; arbitrary `uniqueItems: true` remains explicitly unsupported. Non-strict and `guided_*` schemas retain xgrammar's native
keyword behavior. All JSON-schema compilation is limited to 2,000 subschemas, regex group nesting is admitted before
the native parser, and grammar source is capped at 96 MiB. These are resource admission limits, not compile-time or
memory-use guarantees for every admitted grammar.

Verification at source `2dd77a9a` on the local RTX PRO 2000 Blackwell 16 GB uses the installed images in the
[2026-10-17 qualification](records/optimization-validation.md#apistatistics-and-strict-tools-local-qualification-2026-10-17).
The affected CPU gate passed 476 tests (one MLX-only skip); the focused GPU gate passed 29, including synthetic
strict lanes/two-rank/MoE cases and the real Flash Next checkpoint's tokenizer/vocabulary with a four-layer model
cut. Drafted, concurrent and resumed replies match their serial references in those checks. The ordinary full-model
HTTP server also completed a forced strict call, refused an unsupported string bound before generation, and accepted
the actual Harness 31-tool catalog with its nine strict tools and 22 explicitly non-strict tools. All five private
function requests and four strict JSON requests pass the shared boundary validator. These results do not establish
exhaustive model quality, actual two-GPU execution, ARM64/GB10 behavior or execution of the former MLX backend.

The later installed Heretic CT NVFP4 qualification at source `099eb4d0` exercises
the actual checkpoint's XML `True`/`False`/`None` scalar template. Ordinary and
streamed strict calls preserve booleans, nulls and the literal strings `"True"`
and `"None"`; strict JSON, prefix reuse, cancellation/recovery and four concurrent
512-token replies also pass. The [model-specific record](records/qwen36-ct-nvfp4-validation.md)
keeps this single-GPU CUDA scope separate from the earlier Flash Next results.

## Reasoning

The selected [DavidAU E4B checkpoint](recipes/gemma-4-e4b.md) unconditionally sets
`enable_thinking=true` inside its shipped template. TensorFold preserves that
policy: an explicit thinking-off request, including
`chat_template_kwargs.enable_thinking: false` or `reasoning_effort: none`, returns
HTTP 400 rather than silently ignoring it. The separate instruct template in
that repository is not selected. This fixed policy is checkpoint-specific;
other templates keep their supported controls. Missing E4B sampling fields stay
App-greedy; the benchmark's explicit `sampled_hf_defaults` region does not change
API defaults or establish publisher-recommended sampling.

For templates that support a thinking toggle, `reasoning_effort: none` disables
thinking; other effort values enable it and reach the chat template. The server also reads it from `chat_template_kwargs.reasoning_effort`, where vLLM's clients send it; the
top-level field wins. An unnamed level maps to the nearest level the template names, and a tie takes
the higher one. GLM-5.3 lists `low`, `high` and `max`, so `max` stays `max`, `medium` is heard as `high`
and `minimal` as `low`. Qwen3.8 lists `low`, `medium` and `xhigh`, so `high` and `max` are heard as `xhigh`.
`xhigh` stays `xhigh`. GLM-5.3 renders `xhigh` and `max` as Max. A template that names no level hears `max` as
`xhigh`. `--reasoning-effort` uses the same rule. An omitted effort, with no startup flag, stays
the template's own default. An explicit `chat_template_kwargs.enable_thinking` takes
precedence. A request without an effort gets `--reasoning-effort` when the server was started with one; otherwise
the template renders its own default, as vLLM and mlx-lm render it (Qwen3.8's is `xhigh`, which adds an instruction
to the system prompt; `medium` adds none). The template hears an effort only while thinking, and the server renders
the same prompt for the same request. Effort support depends on the checkpoint's template, and effort does not set a
token budget. With thinking off, GLM-5.3's prompt is its thinking-off template's: no reasoning-effort line and an
empty think block. GLM-5.3 keeps every earlier assistant turn's reasoning in the prompt, as zai-org's template does by
default (`clear_thinking` false), also on checkpoints whose template still clears it before the last user message, so
a new user message leaves the earlier turns' tokens, and their kept prompt states, as they were. A request's
`chat_template_kwargs.clear_thinking: true` drops it, as the model card advises for plain chat;
`TF_GLM_CLEAR_THINKING=1` makes that the server default.

On CUDA, when the rendered Gemma 4 prompt ends inside the thought channel it opens, the reply begins inside it.
Google's current template does this after tool results with thinking on. The reply's text before `<channel|>` is
`reasoning_content`.

A raw Gemma 4 `/v1/completions` prompt has no template framing: its reply text streams as each round is verified.
Only a raw prompt whose own last real `<|channel>` token is followed by nothing but a short header (no
control token) starts its reply inside that channel; that reply keeps the chat path's holdback, and its text
before `<channel|>` is not returned. A marker typed as ordinary text is not a channel. When a raw reply itself
emits a native `<|channel>` or `<|think|>` token, text already streamed stays; from that token on the reply is
routed as chat replies are, so the channel body is hidden and the answer after `<channel|>` follows.

A tool call written before the think block closes is the reply's tool call when the reply ends inside the block. The reasoning stops where the call starts, and streamed
reasoning never carries the call's markup.
A call only mentioned while thinking, with the block closed after it, stays reasoning.
The strict CUDA path instead recognizes the selected offered-name header as
an explicit answer transition and constrains the following arguments. Code
and quoted data are opaque to that transition. Structured-answer bytes after
the actual transition bypass presentation cleanup, including literal markup
inside JSON strings. Thinking without an opener still waits for an actual or
explicit-budget close; unframed output without a close is a model framing case,
not permission to invent a close or weaken the grammar. A native EOS inside
thinking remains a reasoning-only stop.

`thinking_budget` (omitted/null takes `--thinking-budget`; explicit `0` is unlimited) replaces the reply's budget-th token,
while it is still thinking, with a newline, the closing think marker and a blank line, then continues the answer.
The cut depends on token count, so serial and drafted decoding use the same cut. A model that closes the block
earlier is left alone, and a native EOS is never replaced by a CUDA budget close.
An explicitly requested CUDA budget close is authoritative even if the model left
code open. The server stops the engine at the cut and decodes on from the
reply, as for a required tool call.
Gemma CUDA continuations retain the original request's reusable prompt
checkpoints rather than publishing generated/forced reply text as a new prompt.
DeepSeek-V4.1 `--tp 8` continuations likewise keep no prompt point of their own, but resume
from the request's kept prefix (its reply end when kept, else its prompt's points) and draft
as any request; before, they prefilled the whole prompt and reply again without drafting
(CPU-tested; GPU check pending).
Negative thinking budgets select unlimited reasoning. The new installed
CUDA/API gates remain pending.

### Thinking loop guard

A model can loop inside its thought, writing the same lines again and again ("Actually, '...' Final. Actually,
'...'") for tens of thousands of tokens without reaching an answer. `--thinking-loop-guard` (off by default), or a
chat request's `thinking_loop_guard: true`, watches the thought's text while the reply is inside it and, once the
text repeats itself, closes the thought exactly as a thinking budget does: the next token becomes a newline, the
closing think marker and (without structured output) a blank line, and the reply goes on to its answer. A request's
`false` turns the guard off for that reply under a launch flag that enables it. The guard watches only the thought:
from the start of a reply whose prompt opened it (Gemma's channel left open by the template, Qwen-style templates
that open `<think>`), else from the reply's own thought opener (Gemma's `<|channel>`; counting starts with the engine
round after the one that wrote it), until the thought closes; a reply that answers without opening a thought is never cut. It applies
to chat requests with thinking on (CUDA server, every family it serves) and combines with `thinking_budget`:
whichever comes first closes the thought, once.

The thought is read a unit at a time: a line shorter than 64 tokens is one unit; a longer line (text without a
newline) is cut into chunks of 8 to 64 tokens at content-defined anchors (the rightmost smallest hash of 4-token
windows among every 32 positions), so text that repeats itself without line breaks makes chunks that repeat with its
own period. Each unit is compared after normalization (lower case, a leading list marker dropped, punctuation as
spaces, whitespace collapsed); only the last 1,024 nonempty units count, so lines repeated far apart in a long
legitimate thought (100K tokens) do not add up. The guard closes the thought when, inside that window, one unit of
at least 20 normalized characters has appeared 5 times (rule `single`), two consecutive units (together at least 20
characters) 4 times (`pair`), or three consecutive units 3 times (`triple`). A looped block of three or more lines
therefore closes at its third copy (a redraft that repeats a block once is not cut), as soon as its first three
lines come round again, for blocks of up to 510 units (the window must still hold the first copy's start: about 5-6K
tokens of typical reasoning text); longer blocks, or copies farther apart, are not caught. A loop without newlines
is caught within a few periods: in the synthetic tests, every period from 1 to 120 tokens closes within
8 x max(period, 16) + 128 tokens of the loop's start (about 0.6 of that at worst), and single periods of up to 8,000
tokens closed at their third copy. The cost is constant per token (each completed unit is decoded once) and its
memory is bounded by the window. The thresholds were calibrated offline on recorded Gemma 4 26B-A4B roleplay
thoughts. Replayed through the shipped detector (with a word-piece stand-in for the tokenizer), none of 121 ordinary
thoughts would have been cut and all 53 looping ones were caught, every one by `single` (median after about 9,400
characters, roughly 2,300 tokens; at most about 21,000 characters); only 3 lines of those ordinary thoughts were 64
tokens or longer, so long paragraphs are barely represented. Synthetic loops were caught too: a 30-line block at its
third copy (`triple`), a repeated word, and an unbroken 17-token sentence after six copies (`single`). Coding and
mathematics thoughts have not been calibrated, and the guard has not yet been run on a GPU server.

A reply whose thought the guard closed carries `thinking_loop` in its `tensorfold` object: `{"closed": true, "rule":
RULE, "at": INDEX}`, where `INDEX` is the reply token index of the closing think marker it put in (absent on every
other reply), so a client can act on repeated loops (for example, compact the conversation after several looping
turns). The server logs one line per close (`thinking loop guard: REQUEST_ID ...`), and `/stats`'
`thinking_loop_guard` and `/metrics`' `thinking_loop_closes_total{rule}` count them.

## Context and errors

Every reply carries an `x-request-id` header. A request's own `X-Client-Request-Id` (OpenAI's client header), else
its `x-request-id`, is used when it is 1 to 128 letters, digits, `.`, `_`, `:` or `-`; otherwise the server makes one
(`req-` and 32 hex digits). The same id is the reply's `tensorfold.request_id` and names it in the server's `done`
line.

On CUDA, a reply that ends at an end token with its think block still open (thinking on, finish `stop`, reasoning
but no answer and no call) prints one warning line naming its request id, prompt and reply token counts and the end
token. With `TENSORFOLD_FAILURE_CAPTURE_DIR` set, the server also writes that one request (its body with image and
video parts redacted, its generated token IDs and its `tensorfold` statistics) to a file there, written whole and
readable by the server's user alone. The directory holds at most 32 files and 256 MiB: a capture that would pass
either is skipped with a line saying so, never written over an older one. Nothing is captured for any other reply,
and capturing never changes the reply.

A route that fails before its reply starts answers HTTP 500 with a `server_error` object; once a
reply has started, a stream ends with an error event (or the connection closes).

An error reply is OpenAI's error object, `{"error": {"message", "type", "param", "code"}}`, with `param` and `code`
null where nothing names them. A capacity refusal (a full request queue under `--max-pending-requests`, the image queue)
is HTTP 503 with `type: "service_unavailable_error"`, `code: "server_is_overloaded"` and a `Retry-After: 1` header, as long as no reply has started. An unknown route is HTTP 404.

Adaptive Flash Next GGUF/V100 endpoints require explicit finite
`--max-pending-requests` and `--max-http-connections` settings before model loading.
The generation cap includes queued, running and canceled-but-not-retired engine
work; the HTTP cap bounds retained connection handlers, including slow writers.
The V100 Compose profile requires `TF_MAX_PENDING_REQUESTS` and
`TF_MAX_HTTP_CONNECTIONS`; neither has a numeric default.

Each CUDA engine sequence owns at most its validated reply allowance in queued
token IDs, one coalesced prompt-progress value, and a separate completion/error
cell. The GPU coordinator never waits for output capacity or socket writes.
Token chunks retain publication order. A slow client can retain its bounded CPU
reply while unrelated sequences continue; cancellation does not undo committed
tokens. `output_ownership` reports engine-sequence publication and caller dequeue
counts, independently of network delivery. `committed_output_tokens` counts each
reply token once (a yielded background request's continuation adds to it) and advances when model output commits,
before callbacks.

The rendered prompt and reserved reply must fit the effective context. An
explicit `max_tokens` or `max_completion_tokens` that would put prompt plus
reply beyond the window receives HTTP 400 before generation or stream opening,
with counts and fitting guidance. A prompt that leaves no room for a reply
is refused the same way. Each refusal
carries OpenAI's `context_length_exceeded` code, the field it is about in `param` (`messages` for a chat completion,
`prompt` for a completion), and a message that starts "This server's maximum context length is N tokens", so clients
that compact a conversation on that error do so. An image prompt that expands past the window is refused the same
way, and so are GLM-5.3's own context refusals on CUDA.
When the request omits the reply limit, the server still caps its configured default to the remaining context.
CUDA returns HTTP 400 before generation when the chat template rejects the request or
`chat_template_kwargs` is neither an object nor null, and for a body that is not JSON (nested past 10,000 levels
included). A failure of the server's own while preparing or counting a prompt returns HTTP 500 (`server_error`), as a
generation error does for a non-streamed request; after a stream opens, the server sends an error event of type `server_error`,
then `[DONE]`. On two CUDA ranks such an error can leave the ranks out of step, so restart both: the 27B's
`--parallel` decoder refuses every later request until then, and the other two-rank engines don't detect it.
The engine checks its allocated cache capacity and model window.

Flash Next CUDA supports `--vram-experts auto` on GPUs with separate VRAM. It
allocates attention and other resident weights, slot state and fixed buffers
first, accounts for future full-context growth, retained states and workspace,
and assigns the remaining memory to a shared expert cache with a 512 MiB
allocation margin. Parallel slots share weights and the expert cache; their
sequence state is separate. Numeric `--vram-experts GIB` budgets keep their
existing behavior. See [RAM-backed experts](recipes/ram-experts.md).

Flash Next GGUF on SM70 additionally exposes `--indexer-history gpu|ram`.
`gpu` is the default. `ram` stores lossless raw FP16 indexer history in verified
NUMA-local host pages, using bounded GPU ring/staging storage and asynchronous
copies into small registered local host stages. Attention KV and the complete
pooled indexer cache remain in VRAM. This option is independent of KV precision
and drafter selection. The host and container must support the restricted NUMA
operations described in the [V100 guide](../deploy/v100/README.md#numa-local-indexer-archive);
unsupported placement fails explicitly. Installed TP8 stock-MTP checks passed
four full INT8 windows and eight 260,060-token Q4 windows, with same-format
output comparisons and concurrent/stream/cancellation recovery. Full-context
payloads and the RAM/DSpark combination remain unqualified; capacity is not a
throughput guarantee.

On a unified-memory GPU (the DGX Spark's GB10), the CUDA server's allocations come out of the host's RAM but are not
charged to a container's memory limit (`docker run --memory`, cgroup `memory.max`): the limit neither caps the
model's weights and cache nor keeps them from crowding other work on the machine. The server sizes its window from the
host's `MemAvailable` less a reserve (a tenth of RAM, at least 4 GiB); to leave room for other containers, start it
with a smaller `--context` or `--parallel`. `TENSORFOLD_MEMORY_RESERVE_GIB` replaces that reserve (at least 2 GiB)
when you know the machine's headroom: a larger one leaves more for other work, a smaller one more for KV caches. The
reserve also carries CUDA context, NCCL and workspace memory the estimate does not count, and exhausting a unified
GPU's memory can freeze the host, so lower it only with room to spare.

## Responses

Replies follow OpenAI's schemas: `choices[0].logprobs` is null unless probabilities were requested, and a probability
reply's `logprobs.refusal` is null. With `stream_options.include_usage`, every chunk before the usage chunk carries
`"usage": null`.

`choices[0].message.content` holds the answer. Reasoning uses `reasoning_content`, or
`delta.reasoning_content` while streaming. Tools use `tool_calls` and `finish_reason: "tool_calls"`.
Every reply's usage, streamed ones included, carries its prompt, completion and total tokens,
`prompt_tokens_details.cached_tokens` (the prompt tokens found in the prefix cache) and
`completion_tokens_details.reasoning_tokens` (the thinking tokens, through the closing think marker); timing details
depend on the engine.
TensorFold also reports generation statistics such as decode rate, time to first token and draft acceptance, in a
`tensorfold` object: on a non-streamed reply's top level, and on a stream's finish chunk and (with
`stream_options.include_usage`) its usage chunk too, so the timings ride the frame that carries usage.

On CUDA the object carries `stats_version` (3), `request_id` (the reply's `x-request-id`), the engine's own
`prefill_s` (host seconds launching the prompt's chunks), `decode_s` (from the first token taken to the last),
`rounds`, `drafts`, `cached`, `min_rows`, `drafted` and `accepted`, `token_sha`, and the request's timings, in seconds
from the moment its request line was read: `prepare_s` (to a prepared prompt: template, tokens and images), `queue_s`
(waiting for a lane or the engine's turn, held for memory included, and under `--max-pending-requests` for admission;
waiting only), `ttft_s` (to the first generated token written to a stream, or handed on for a whole reply) and
`decode_tps` (the tokens after the first over `decode_s`; the `done` line's `tok/s` is the same figure). A reply
whose thought the [thinking loop guard](#thinking-loop-guard) closed adds `thinking_loop` (`closed`, `rule`, `at`).

Engines that run requests through the CUDA lane scheduler also report `admit_s` (the scheduler's admission work:
prefix lookup and cache restores, held attempts included; not part of `queue_s`) and, for a streamed or whole reply,
`deliver_s` (the engine taking the first token to the HTTP thread writing it, or keeping it for a whole reply).
DeepSeek-V4.1 and Gemma 4 on eight V100s decompose the rest of `ttft_s`: `fill_wait_s` (admitted to the scheduler first turning to its prompt),
`prefill_wall_s` (from there to its logits being ready: that turn plus the GPU span of its prompt chunks, first unit to
last, decode rounds that ran between them included), `first_token_s` (logits ready to the first token taken: launch
lag behind GPU work in flight, DeepSeek-V4.1's image encoding, and the first sample and its read) and `prefill_device_s` (the GPU
seconds of the prompt's chunks alone, from the same CUDA events; no device wait is added to read them). For a reply of
one engine run, `prepare_s` + `queue_s` + `admit_s` + `fill_wait_s` + `prefill_wall_s` + `first_token_s` +
`deliver_s` equals `ttft_s` up to the host's submission work between preparing and queueing and the rounding.
A timing the request did not have (no token, no decode time) is left out
rather than reported as zero. A background reply that yielded its lane sums its runs. A reply that a thinking budget
or a required tool call continued in further engine runs sums their times and counts, keeps the first run's `cached`,
reports the smallest nonzero `min_rows`, and lists one `output_ownership` record per run. The server's `done` line
names the request by the same id and logs `tok/s`, `ttft` and the parts above (`prepare`, `queue`, `admit`,
`fill_wait`, `prefill_wall`, `prefill_gpu`, `first_token`, `deliver`).

A streamed request may send `return_progress: true` (llama.cpp's field; on CUDA a boolean, else HTTP 400) to receive
llama.cpp's `prompt_progress` frames while its prompt prefills: a chunk with no output (`delta` `{"role":
"assistant", "content": null}`, `finish_reason` null) and `prompt_progress` `{"total", "cache", "processed",
"time_ms"}`: the prompt's tokens, those its resumed prefix cache held, those its state holds now (cached ones
included), and elapsed prefill milliseconds. Flash Next's concurrent engine (`--parallel N`) publishes status when a
lane takes the prompt and after each prefill pass. Its bounded mailbox retains the latest status, so intermediate
updates may coalesce before caller delivery; every published pass is not a separately guaranteed wire frame.
Gemma 4 reports after each prefill pass, including its reused prefix in `processed`; a fully cached prompt needs
no prefill pass. Frames stop before the first generated token. Other engines and requests that omit the flag receive no progress frames. Supported engines may still receive an internal prefill callback for disconnect
and keepalive polling, including nonstream requests; that is independent of opting into progress frames.

On CUDA, `GET /health` also carries counters a poller can difference into rates: `busy`, `requests_running`,
`requests_total`, `completion_tokens_total` (the running replies' tokens included as they stream), and totals that
move when a request ends, taken from the engine's own statistics: `prompt_tokens_total`, `cached_tokens_total`,
`prefill_seconds_total`, `decode_seconds_total` (first token to end where the engine reports no decode time),
`rounds_total`, and `drafted_total` and `accepted_total` where the engine reports them. They are the counters
`/stats` and `/metrics` read. A `--parallel` server adds `streams` (decoding, prefilling and the maximum), and
`context_length` is the served window. The first sample is a baseline, not a rate.

For exactness comparisons, hold the checkpoint, template, runtime, prompt, seed and sampling settings
constant, then compare the decoded reply with `draft` enabled and disabled. Repeat with fresh and reused
prefixes and concurrent versus solo requests as supported by the family (DeepSeek-V4.1 promises only the scope in
[Reproducibility on DeepSeek-V4.1 CUDA](#reproducibility-on-deepseek-v41-cuda)).

A sampled request without `seed` draws a fresh random 63-bit seed, so a retry or a repeated evaluation samples
independently, as with OpenAI's API. To reproduce samples, send a `seed` per request (for example one per session and
turn, as `tools/agent_replay.py` does): the same seed, prompt, sampling settings and engine configuration repeat the
reply. Token counting (`/tokenize`) checks the sampling fields but draws no seed.

## Statistics

`GET /stats` and `GET /v1/stats` answer one JSON object, schema `tensorfold.stats` version 1. A
field the server cannot read is null, never a fabricated zero. A scrape reads counters and the sizes of tables the
engine already keeps, a few dozen values and a pass over the live lanes and kept prefix points: no GPU call, no engine
lock and no work in a round. Successful polls (of `/stats`, `/metrics` and `/health`) are not logged. The sections
are read one after another, not as one atomic snapshot, and load and memory readings are advisory: admission decides.
Times are seconds, sizes bytes.

| Field | Meaning |
| --- | --- |
| `object`, `schema_version` | `"tensorfold.stats"`, `1` |
| `time.unix_s`, `time.uptime_s` | Now (wall clock) and seconds since the server process started (monotonic) |
| `server.version`, `server.backend` | The package version and `cuda` |
| `server.instance_id`, `server.started_unix_s` | This process's random id and start: a new id means a restart, whose prefix cache and counters start empty |
| `server.source_revision` | The container build's source commit (`TENSORFOLD_SOURCE_REVISION`, set from the image's `SOURCE_REVISION`), else null; a label, not a proof |
| `model.id`, `model.aliases` | `--name` and each `--alias` |
| `model.model_type`, `model.context_length` | The checkpoint's `model_type`; the served context (the `max_model_len` of `/v1/models`) |
| `model.default_max_tokens`, `model.thinking_default`, `model.vision` | The reply limit a request without one gets, whether replies think by default, whether images are accepted |
| `model.kv_dtype`, `model.mtp_drafts` | The KV cache format (`KEY/VALUE` when they differ) and drafts a round, where the engine has them |
| `model.yarn_factor` | The effective static YaRN factor, when reported by the engine |
| `model.expert_tensor_parallel_size` | The effective routed-expert tensor parallel degree on DeepSeek-V4.1 CUDA |
| `limits.lanes` | Effective concurrent request slots (1 when one request runs at a time). DeepSeek's `--kv-full-windows auto` reports the startup-funded lane count. Adaptive resident capacity can exceed one execution microbatch; its effective admission ceiling and actual scheduled count are in `runtime` |
| `limits.pending_requests`, `limits.http_connections` | `--max-pending-requests`, `--max-http-connections`, or null when unset |
| `limits.engine_calls` | Null in stats schema v1 |
| `limits.prefix_cache_entries` | Maximum kept prompt points where that backend uses an entry ceiling; null for the Gemma byte-budget archive |
| `load.requests_in_flight` | Requests accepted and not finished (CUDA: queued ones included) |
| `load.requests_running`, `load.requests_waiting` | In prefill or decode; queued or held for a lane or memory (as `/metrics`) |
| `load.lanes` | `{decode, prefill, memory_wait}`: lanes decoding, prefilling, and held out of rounds until memory frees (null where not counted) |
| `load.held_for_memory` | A request waits, first in line, for memory to admit it |
| `load.http_connections_in_use` | Accepted HTTP connections |
| `load.draining` | True once SIGTERM began a graceful shutdown drain: new generation requests get 503 with `Retry-After` |
| `load.stream_tokens` | Tokens each live stream's cache holds |
| `capacity_plan` | Backend startup admission and allocation receipt, or null when unavailable. Resident full-window reservations include each tensor-parallel rank's cache capacities and allocated bytes. DeepSeek's `deepseek-full-windows-auto-v1` records the rank-min free bytes, selected lanes, shared pool pages, stable snapshot charge, ring bytes and graph allowance. |
| `runtime` (adaptive engines only) | Host snapshot of configured/pending/effective execution settings, retained/active/queued sessions, actual fixed owner-map status and profile-manifest status; see the runtime control contract below |
| `kv.budget_bytes`, `kv.held_bytes` | The memory the stream caches may grow into (less the reserve) and what they hold, kept prefix-cache slots included |
| `kv.active_bytes`, `kv.usage_ratio` | What the running requests' slots hold beyond their first rows, and its share of the budget (vLLM's KV usage: kept entries count as free, as a request that needs room evicts them; one stream alone may pass 1) |
| `kv.bytes_per_token`, `kv.free_tokens_estimate` | Cache bytes a token takes; the context the budget less the running requests' share would hold (host memory and the resize copy can still refuse it) |
| `kv.memory.graph_measured_bytes`, `.draft_graph_measured_bytes`, `.startup_spare_bytes`, `.device_free_min_bytes` | DeepSeek-V4.1 device memory, evidence for sizing the graph allowances and prompt reserve. Rank 0: the device memory the startup decode-graph capture took, and what the startup DSpark verify capture took (the verifier's buffers, its captures and eager warm-up, less its funded state; never overwritten). `startup_spare_bytes`: after the last startup capture, the smallest over the ranks of the room a prompt forward can take (free device memory plus torch's reusable default-pool blocks; graph pools' free blocks are not counted). `device_free_min_bytes`: rank 0 only (no collective returns follower memory per chunk), the lowest free device memory after any prompt chunk since startup (torch keeps its peak reservation, so this is the prompt reserve never touched); Gemma 4 on eight V100s reports this field alone, null until its first prompt chunk |
| `kv.pool_tokens`, `.reserved_tokens`, `.context_tokens`, `.prefix_cache_tokens`, `.free_tokens`, `.available_tokens`, `.max_request_tokens` | DeepSeek-V4.1's shared page pool and Gemma 4's KV budget on eight V100s, in tokens (ledger bytes over `bytes_per_token`, page or allocation rounding included): the pool; what live requests reserved at admission (prompt + `max_tokens`) plus the prefix snapshots kept on their slots (not evictable until they finish); their context so far (prompt rows computed plus reply tokens taken, as each reply's `usage.kv.context_tokens` counts it); the evictable prefix cache; unused pages; what a new request can reserve now (pool less reservations, evicting cached prefixes); and the largest request (prompt + `max_tokens`) that fits now, capped at the context window. `free_tokens_estimate` equals `available_tokens` and `usage_ratio` is reserved over pool |
| `prefix_cache.entries`, `.capacity`, `.slots`, `.tokens`, `.max_entries` | Legacy kept-point/slot counts and limits where available. Gemma's block archive reports null: indexed tokens are not a count of fully reusable histories, and bytes govern retention |
| `prefix_cache.lookup_us_p50`, `.lookup_us_p99`, `.lookup_samples` | Kept-point caches (Flash Next concurrent, Gemma 4 and DeepSeek-V4.1 TP8): index time of one admission lookup (prompt hashing, candidate matching, the chosen point's token verification; each held retry is an admission), in microseconds, over the last 1,024 admissions (null before the first), and admissions looked up so far. Placement copies and restores are not included |
| `prefix_cache.session_pins`, `.pin_expired`, `.pin_overrides`, `.pinned_slots`, `.pinned_bytes` | Session pins (Gemma 4 and DeepSeek-V4.1 TP8; zeros elsewhere): pins made or refreshed, pins that expired (dropped lazily at their next use), evictions that had to take a pinned chain, point or host entry because no unpinned victim was left (an admission is never refused for a pin), and the slots whose chains are pinned now with those chains' ledger bytes (slot KV pages plus snapshots) |
| `prefix_cache.evicted_reused`, `.index_collisions` | Kept points the GPU cache evicted by value that a later prompt extended within 60 s (matched at 64-token block granularity; counted once, at the admission whose placement succeeds; the 4,096 most recent evictions remembered), and lookup candidates whose block hash matched but whose tokens did not (skipped, never served) |
| `prefix_cache.evicted_extended`, `.evicted_extended_tokens`, `.evicted_extended_by_age`, `.evicted_extended_max_age_s` | The same evictions extended at any age (while among the 4,096 most recent): their count; the tokens lost, per admission the longest such point's length less the tokens its placement resumed (a host-tier restore or a shorter point can resume part of it), before a lane's alignment to a state boundary; counts by the age at extension (`le_1m`, `le_10m`, `le_1h`, `gt_1h`); and the largest age, in seconds |
| `prefix_cache.store_schema`, `.scope` | Backend cache representation and accounting scope; `gemma-canonical-block-archive-v1` identifies independent canonical payload groups |
| `prefix_cache.bytes`, `.reserved_payload_bytes`, `.uncertain_payload_bytes` | Published owned logical tensor payload, funded unpublished payload, and uncertain payload obligations after a native failure. These are not physical allocator/RSS measurements |
| `prefix_cache.charged_bytes`, `.byte_budget`, `.temporary_bytes` | Complete cache byte obligations, their allowance, and active temporary credit; includes funded host metadata rather than an extra entry quota |
| `prefix_cache.nodes`, `.chunks`, `.indexed_tokens`, `.groups` | Metadata nodes, retained capture spans (up to 1,024 rows), distinct indexed token positions, and resident payload groups. Spans are not allocator blocks or 64-token radix nodes; index coverage alone is not a cache hit |
| `prefix_cache.pins`, `.pending_batches` | Active payload pins and producer/consumer batches awaiting actual retirement |
| `prefix_cache.retained_frontiers`, `.checkpoint_frontiers`, `.provisional_frontiers` | Retained frontier descriptors, their observed complete-input checkpoints, and descriptors ending inside an atomic media span. Provisional frontiers are not complete reusable checkpoints; all counts remain subject to byte-funded eviction |
| `prefix_cache.selected_payload_bytes` | Published logical payload bytes currently supporting at least one retained frontier, counted once per shared payload group; a subset of published bytes, not extra allocated memory |
| `prefix_cache.eviction_policy` | Gemma retention uses `complete-frontier-checkpoints-surplus-aging-bytes-v4`: preserve complete frontier/checkpoint support, reclaim surplus payload, then age retained frontiers under byte pressure. Stores without configured frontier retention retain `complete-prefix-availability-aging-bytes-tiebreak-v2`; neither policy reports measured prefill time |
| `prefix_cache.evictions`, `.eviction_history`, `.eviction_history_capacity` | Cumulative component evictions and the last 32 events, each with component, absolute start/stop token positions, logical bytes and reason. No prompt text or token IDs |
| `prefix_cache.last_lookup.{requested_tokens,matched_tokens,materialized_tokens}` | Latest archive lookup, including canonical publication: requested length, safely restorable match and imported frontier at that lookup. All required target/drafter groups determine reuse; final publication has its own completion receipt |
| `prefix_cache.metadata_status`, `.metadata_failure_type`, `.metadata_owners`, `.host_metadata_claim_bytes`, `.host_admission_observed` | Optional metadata state, bounded failure class, registered owners, outstanding host claims, and whether physical host admission was observed. An observation is not an OS reservation |
| `totals.requests`, `totals.finished.{stop,length,tool_calls}`, `totals.cancelled`, `totals.failed` | Finished requests, by finish reason (counted once the reply was written), cancelled (client gone, or the shutdown drain deadline), or failed (bookkeeping after the reply was made included) |
| `totals.prompt_tokens`, `totals.cached_prompt_tokens`, `totals.generated_tokens` | Of finished requests |
| `totals.generated_tokens_live` | The same with the running replies' tokens so far (CUDA) |
| `totals.queue_seconds`, `.prefill_seconds`, `.decode_seconds` | Summed over finished requests |
| `totals.rounds`, `.drafted`, `.accepted` | Rounds, draft rows verified and drafts kept, summed |
| `totals.preemptions` | Background requests that gave up their lane to a later one |
| `totals.memory_waits`, `totals.memory_stops` | Rounds a stream sat out for memory; streams stopped when memory ran out. DeepSeek-V4.1 and Gemma 4 on eight V100s reserve a request's KV at admission, so their `memory_waits` counts admission attempts refused for KV pages (a held head retries once per scheduler pass, about once per decode round, so it approximates rounds the head waited) and `memory_stops` is always 0 |
| `prompt_reuse.hits`, `.misses`, `.entries` | `/stats` only. Chat prompts (CUDA: DeepSeek-V4.1's encoder, and Jinja chat templates that read neither the clock, `strftime_now`, nor Jinja's `lipsum`/`random`) whose token ids were reused from a recent `/v1/tokenize` or chat of the identical render (messages, active tools, thinking, `chat_template_kwargs`, `add_generation_prompt`, template and reasoning-recall state; the same content with keys in another order is another render) instead of rendered and encoded again; lookups that rendered; prepared prompts kept (at most 4). Requests with images are looked up for DeepSeek-V4.1 only |
| `prompt_reuse.continued`, `.starts`, `.start_tokens` | `/stats` only, as above. DeepSeek-V4.1: chat prompts of which only the messages after an earlier prompt of the same conversation were rendered and encoded (they also count as misses); earlier prompts kept for that (at most 64, ended by a user message or tool results), and the tokens they hold (at most 32 Mi, 4 bytes each) |
| `image_cache.hits`, `.misses`, `.entries`, `.bytes` | `/stats` only. DeepSeek-V4.1 on CUDA with `--vision`: inline images (data URLs) of requests and counts that were already prepared (decoded, resized, cut into patches); ones that were not; images kept now and the host bytes they take (at most 1 GiB, least recently used dropped first) |
| `gc.collections`, `.seconds_total`, `.max_seconds` | The CUDA server process's (rank 0's) Python garbage collections since start, the seconds they took and the longest; each holds the GIL, pausing HTTP, scheduler and decode threads alike (timed by `gc.callbacks`, start to stop) |
| `gc.slow`, `gc.slow_threshold_seconds` | Collections longer than the threshold (0.1 s); each is also logged with its generation and the objects it collected (tensor-parallel followers log theirs too, as `rank R GC pause`: a follower's pause stalls every rank at the next collective) |
| `gc.frozen_objects` | Objects in the permanent generation: each serving rank collects once and freezes what survives at the end of startup (weights, graphs, a restored prefix tier), so later collections never walk them |
| `gc.recent_p99_seconds`, `gc.recent_samples` | p99 over the last 1,024 collections (null before the first), and how many that is |
| `gc.by_generation` | `{"0","1","2"}`: each generation's `collections`, `seconds_total` and `max_seconds` |
| `thinking_loop_guard.enabled` | Whether replies guard their thoughts against repetition loops by default (`--thinking-loop-guard`; a request can override it) |
| `thinking_loop_guard.closed`, `.by_rule` | Thoughts the [thinking loop guard](#thinking-loop-guard) closed since start, and by rule (`{single, pair, triple}`), counted whether the launch flag or a request enabled it |

On CUDA, `kv`, `lanes.memory_wait`, `memory_waits` and `memory_stops` come from Flash Next's
concurrent engine (`--parallel N`), DeepSeek-V4.1 and Gemma 4 on eight V100s, whose `lanes.memory_wait` counts queued requests blocked on KV
memory. DeepSeek-V4.1 and Gemma 4 V100 replies also carry `usage.kv` (`context_tokens` of this conversation, `pool_tokens`,
`reserved_tokens`, `available_tokens`, `max_request_tokens`) so a client can compact each lane against the shared pool. Gemma publishes its byte-budget prefix archive accounting; other serial
engines may leave `prefix_cache` null. Where a host prefix tier is on (Flash Next, Gemma 4 and DeepSeek-V4.1 TP8), `prefix_cache.host` reports `capacity_bytes_per_rank` (DeepSeek: lowered to what is pinned after a refused pin), `used_bytes_per_rank`, its entry counts and counters; DeepSeek-V4.1 pins its whole capacity at startup in power-of-two chunks and adds `pinned_bytes_per_rank` (equal to the capacity; Prometheus `prefix_host_pinned_bytes`), and with `--prefix-host-retain` above 0 its idle-retention readings (`retain_seconds`, `retain_tokens`, `retained`, `retained_tokens`, `retained_bytes_per_rank`, `retained_oldest_idle_s`, `retain_evictions`, `retain_skipped`; [prefix cache notes](components/deepseek-v41-prefix-cache.md#idle-retention-of-host-tier-conversations---prefix-host-retain)). With DeepSeek-V4.1's `--prefix-host-shared` the tier is one copy every rank maps: `prefix_cache.host` then adds `shared: true` and names its bytes without `_per_rank` (`capacity_bytes`, `used_bytes`, `pinned_bytes`, `retained_bytes`: held once on the host); the Prometheus series keep their names, their help says "(one copy every rank maps)", and `prefix_host_shared 1` is added ([one-copy tier](components/deepseek-v41-prefix-cache.md#one-copy-host-tier---prefix-host-shared)). Requests are counted when they finish, those whose client left (abort) or that failed
included.

Detailed archive fields such as pins, pending batches, eviction history and host
metadata admission are optional when the archive is disabled. Common legacy
count keys remain null; reported zero-byte and zero-token index fields remain
zero rather than becoming unknown.

For Gemma 4 MoE on CUDA, `--prefix-cache-bytes N` configures the archive byte
allowance; `0` disables it. The default is computed from the admitted model and
context. An explicit allowance must fit the configured CUDA memory cap, host
reserve, working state and workspace without shrinking the requested (or native)
context to pay for the cache. Other backends, including dense Gemma, reject this
option rather than silently applying it to a different cache.

The shared archive matches exact leading token and media context, including
interior cuts. It requires the corresponding target and drafter state to be
resident; metadata-only matches are not reported as cached tokens. Generated
answers are published in the canonical history the client receives, and only a
materialized legal frontier can be reused. The complete request cost includes
rendering, copies and canonical publication. Older deployed snapshot images can
still expose the previous entry-limited statistics until this replacement is
qualified and rolled out; use the installed image and `store_schema` to identify
the representation.

## Adaptive runtime control

`GET /v1/runtime` reports schema `tensorfold.runtime` version 1 on adaptive GGUF
CUDA engines. The same API-key gate protects reads and writes; `--metrics-open`
does not open this route. Other engines return 404 for this GET. Its counts and
placement readings are advisory host snapshots, with no GPU synchronization.

`POST /v1/runtime` accepts a nonempty JSON object, bounded to 1 MiB. One or more
integer settings may be combined: `row_budget`, `prefill_tokens`,
`proposal_limit`, and `session_ceiling`. Values must fit the published
`allocated_maximum`; booleans, null, unknown fields and invalid combinations
are refused. A lower session ceiling blocks new admissions and preserves
existing running and idle state. A zero proposal limit keeps enabled MTP
conditioning current. Settings become effective at a globally coordinated batch
boundary, including between bounded prefill chunks.

Flash Next TP8 unique-history serving uses a fixed degree-four map selected at
preparation; history ownership never changes while serving. There is no
`attention_degree` setting: like any unknown field it is refused before
scheduler publication or wake.

Routed-expert parallelism is also a preparation-time selection:
`--expert-tensor-parallel-size 8|4|2` requires a local Flash Next GGUF checkpoint,
CUDA, `--tp 8`, resident expert banks and GPU histories. It derives EP1/2/4 within
the same PP1 stage; shared experts and nonexpert operators retain TP8. It is not
a chat-completion field or a `/v1/runtime` execution setting. A change of expert
degree changes numerical/cache compatibility and requires full qualified profile
replacement or a drain. Prepared manifests reject invalid degrees and incompatible
expert coverage before model loading or retiring the current profile. Source and
installed CPU controls cover the new reference paths; actual V100 qualification
and PP2 remain pending.

For canonical SM70 TP8 GPU-history startup, `capacity_plan.physical_stage`
reports the accepted basic stage identity: schema version, one server, eight
logical ranks, host fingerprint and per-rank GPU UUID fingerprints. It is an
observation bound at startup, separate from numerical state compatibility and
from full mesh/model/capacity/performance qualification. The guard has no runtime
disable or retuning setting. Uniform legacy admission has no such receipt;
mixed participation is refused before NCCL initialization.
Source and installed CPU protocol controls cover this guard. Actual eight-V100
mesh/model qualification remains separate; see
[the current evidence](records/v100-adaptive-validation.md#pp1-physical-stage-admission-a4).

The following requests are each standalone, separate from execution settings:

- `{"profile_table": TABLE}` registers only profiles backed by already verified
  content/evidence. Workload regions must have matching qualification proofs;
  uncovered work uses the admitted static envelope.
- `{"profile_manifest": "new/manifest.json"}` queues worker-owned verification
  and atomic profile replacement. The relative path stays within the evidence
  directory selected by startup `--execution-profile-manifest`. HTTP threads
  perform no CUDA operations or TP collectives. Bad evidence preserves a valid
  prior registry; changed runtime/placement identity invalidates stale proofs.

Profile manifests are opt-in and hash actual checkpoint/tokenizer/source inputs;
geometry or filenames alone cannot authorize a profile. See the
[manifest schema and trust boundary](components/execution-profile-manifest.md) and
[V100 implementation/qualification limits](records/v100-adaptive-validation.md).
With startup `--serving-profile-root`, a standalone
`{"serving_profile":"B.json"}` selects a prepared resident Flash Next SM70
model/context/KV/method profile. The existing worker and communicator drain old
borrowers, retire old resources and publish only after all-rank readiness.
Expected load refusal after retirement reports unavailable and permits an
in-process retry. `GET /v1/runtime` includes `serving_profile` status even when
no model is available. See [lifetime, manifest and qualification contracts](serving-profiles.md).

## Metrics

`GET /metrics` and `GET /v1/metrics` answer as Prometheus text, rendered from the same snapshot as
`/stats` and from the same counters `/health` sums. Each family is read on its own at scrape time (the scrape is not
one atomic snapshot), and a family the server cannot count honestly is left out of the text rather than reported at
a permanent zero. Histograms share the edges 0.01 s to 4,800 s. Request timings start when the request line is read.

The scrape carries `requests_running`, `requests_waiting`, `prompt_tokens_total`, `generation_tokens_total`,
`kv_cache_usage_ratio` (one `pool` label per live stream: its tokens over its context window), `mtp_drafted_total` and `mtp_accepted_total`
(draft tokens verified and kept on finished requests; the engines keep one draft counter, so copies and chain
drafts share it), `request_latency_seconds` (arrival until the whole reply was written), `time_to_first_token_seconds` and
`request_decode_seconds` (each finished request's `decode_s`, from its first token taken; `generation_tokens_total`
less one token per request, over its `_sum`, is the decode rate), all under the `tensorfold:` prefix. Readings are repeated under
vLLM's names with vLLM's meanings (`num_requests_running`, `num_requests_waiting`,
`spec_decode_num_draft_tokens_total`, `spec_decode_num_accepted_tokens_total`, `e2e_request_latency_seconds`,
`request_decode_time_seconds`, `num_preemptions_total`), so a dashboard copied from vLLM fills by swapping the
`tensorfold:` prefix for the metric name. `kv_cache_usage_perc` is vLLM's KV-cache usage, one unlabeled 0-to-1 reading
(`/stats`' `kv.usage_ratio`), published where the engine reports KV memory; earlier releases published a per-stream
token ratio under this name, which `kv_cache_usage_ratio{pool}` keeps.

More families: `request_queue_time_seconds` (waiting only), `request_prefill_time_seconds` (the engine's
`prefill_s`), `request_prepare_time_seconds` (`prepare_s`) and `request_time_per_output_token_seconds` (decode
seconds over the tokens after the first) histograms;
`request_success_total{finished_reason}` (`stop`, `length`, `tool_calls` once the reply was written, `abort` for a client that left, its final write included, or the shutdown drain deadline, `error`);
`prefix_cache_queries_total` and `prefix_cache_hits_total` (prompt tokens and those found cached, vLLM's names,
counted when a request finishes rather than when it is admitted); `process_start_time_seconds`; and `build_info` (1,
labelled `version`, `backend`, `instance`, `source_revision`, `model`, `kv_dtype`, `mtp_drafts` and `lanes` where
known). Where the engine counts them: the gauges `lanes{phase}` (`decode`, `prefill`, `memory_wait`), `lanes_max`,
`requests_held_for_memory`, `kv_memory_budget_bytes`, `kv_memory_held_bytes`, `kv_memory_active_bytes`,
`prefix_cache_entries`, `prefix_cache_capacity` and `prefix_cache_tokens`, and the counters `memory_waits_total` and
`memory_stops_total`. The gauge `thinking_loop_guard_enabled` (1 under `--thinking-loop-guard`) and the counter
`thinking_loop_closes_total{rule}` (thoughts the [thinking loop guard](#thinking-loop-guard) closed, by rule). On the CUDA server, Python garbage collection (`/stats` `gc`): the counters `gc_collections_total{generation}` and `gc_pause_seconds_total{generation}`, and the gauges `gc_pause_max_seconds{generation}` and `gc_pause_recent_p99_seconds`. `client_disconnections_total` (requests the client walked away from, not drain-deadline aborts) and `preemptions_total`
(background work that gave up a lane to a later request) are published where the server counts those events, and
never at a fabricated zero.

## The Responses API

`POST /v1/responses` takes OpenAI's Responses request and runs it as the equivalent chat completion, through the
same handler and engine path. A response has that chat completion's prompt and tokens (the `tensorfold` block's
`token_sha` matches) and drafts. It equals its `"draft": false` run and its solo run wherever the engine's chat
completion does (on DeepSeek-V4.1 see [Reproducibility](#reproducibility-on-deepseek-v41-cuda)).

- `input` is a string or a list of items: messages (`input_text`, and `input_image` with `--vision`),
  `function_call`, `function_call_output` (its `output` text, or `input_text` and `input_image` parts with
  `--vision`), and `reasoning` items with their `content` text, which the template gets
  back as the next assistant message's `reasoning_content`. `instructions` becomes the system message and is not
  carried to a later turn.
- `tools` takes function tools; `tool_choice` takes `none`, `auto`, `required`, a function or `allowed_tools`;
  `parallel_tool_calls` works as in chat.
- `max_output_tokens` counts reasoning tokens too. `temperature`, `top_p`, `top_k`, `min_p`, `seed` and the penalties
  sample as in chat.
- `reasoning.effort` follows the chat effort rule: unset is the template's default and `none` turns thinking off.
  `reasoning.summary` is accepted, but no summary is written.
- `text.format` takes `json_schema` or `json_object` through the structured-output path, with drafts.
- `stream`, `store` (default true) and `metadata` (up to 16 string pairs). The chat extensions `draft`,
  `thinking_budget`, `thinking_loop_guard`, `stop`, `ignore_eos`, `chat_template_kwargs` and `priority` pass through.

`POST /v1/responses/input_tokens` takes the same request and answers OpenAI's `{"object": "response.input_tokens",
"input_tokens": N}`: the tokens of the prompt that request would run (template, tools, reasoning and images included),
counted by the same preparation without generating, so a prompt too long for the context is refused as generation
would refuse it.

A response carries `access_programs: null`. A refusal of its chat completion names `input` as its `param`.
`output` holds a `reasoning` item (its text as `reasoning_text` content, with an empty `summary`), a `message` with
`output_text`, and `function_call` items (`call_id`, `name` and JSON `arguments`). A reply cut by the token limit has
`status: "incomplete"` and `incomplete_details.reason: "max_output_tokens"`. `usage` has `input_tokens` (with
`input_tokens_details.cached_tokens`), `output_tokens` (with `output_tokens_details.reasoning_tokens`) and
`total_tokens`.

A stream sends typed events, each with a `sequence_number`: `response.created` and `response.in_progress`; for each
output item `response.output_item.added`, `response.content_part.added`, its deltas
(`response.reasoning_text.delta`, `response.output_text.delta` or `response.function_call_arguments.delta`), their
`.done` events, `response.content_part.done` and `response.output_item.done`; and last `response.completed`,
`response.incomplete` or `response.failed`.

Without a configured durable store, `store: true` keeps finished responses in memory (the newest 1,024, up to 256 MiB).
With `--api-record-store PATH --api-record-limits FILE`, Responses and Conversations use a private local SQLite
database instead. Both options are required together; there is no default database path or invented quota profile.
The service must own its canonical parent directory, other users must not be able to write it, and the database
must have mode 0600. One process owns that database. SQLite transactions use rollback journaling and synchronous
FULL publication. A restart can retrieve committed logical records; RAM or GPU inference state has its own contract.

`GET /v1/responses/{id}` retrieves a stored response; `DELETE` removes it. `previous_response_id` reconstructs its
complete retained input and output items before ordinary generation. Durable child responses retain their own
item relations, so deleting or expiring a parent does not invalidate an independently stored descendant.
`GET /v1/responses/{id}/input_items` lists its canonical inputs when using durable storage. Top-level
`instructions` are never inherited; explicit system/developer input items remain history. New turns rerender
their actual input. `store: false` suppresses response-object storage; a named conversation still retains its
new input/output items. No logical API record automatically reserves a GPU slot or computed checkpoint.

In durable mode, an opened stream's terminal failed response retains its input and partial output before the
failure event is emitted. A positively observed response-socket failure retains a cancelled record without
writing more events to that socket. Failed/cancelled turns do not append conversation items or announce a ready
computed checkpoint. Their private target generation is spent so delayed work cannot attach to a later retry.
If the failed record itself cannot fit its declared storage allowance or its retirement fails, the failure
message reports that additional outcome; retrieval can be unavailable. Refusals before a Response stream is
created return ordinary HTTP error envelopes. The legacy in-memory mode retains its existing successful and
incomplete-response behavior.

### Durable Conversations and quotas

The durable store supports standard create/retrieve/update/delete on `/v1/conversations` and `/{conversation_id}`,
and create/list/retrieve/delete on `/{conversation_id}/items[/{item_id}]`. Updates replace metadata.
Creation/appending accepts at most 20 items per API operation. Lists accept `after`, `limit` 1–100 (default 20) and
`order` asc/desc (default desc). Deleting an item returns its conversation. Deleting a conversation removes the
conversation object **and preserves its independently retained items and encoded media snapshots**, following the
[standard deletion contract](https://developers.openai.com/api/reference/resources/conversations/methods/delete); public routes
requiring that deleted object return 404. Stored `item_reference` inputs remain principal-authorized.
Responses accepts a conversation ID or `{"id": "conv_..."}` in `conversation`; it is mutually exclusive with
`previous_response_id`. A conversation admits one mutating generation at a time; conflicting operations return
an ordinary 409 error envelope. No client revision or session header is used.
An item ID occurs once in a collection; repeating an ID already in that conversation/resolved input is an invalid
request. References can share immutable items across distinct collections. Deleted-conversation item relations
continue consuming item/byte quotas; no automatic item expiry or destructive purge is inferred.

Every lookup uses the authenticated key's digest-derived trust domain; a shared key shares records.
Relabeling a key preserves its domain; replacing it creates a different domain. Body `user`, `metadata` and cache
hints grant no authority. Authentication-disabled listeners have one local trust domain.

The limits JSON has `schema: "tensorfold.api-record-limits"`, exact integer `version: 1`, and every field below:

- Global counts: `max_responses`, `max_conversations`, `max_items`, `max_active_operations`.
- Principal counts: `max_principal_responses`, `max_principal_conversations`, `max_principal_items`,
  `max_principal_operations`.
- Bytes: `max_total_bytes`, `max_principal_bytes`, `max_record_bytes`, `max_history_bytes`,
  `max_operation_bytes`, `max_materialized_bytes`, `max_database_bytes`.
- Item counts: `max_input_items`, `max_output_items`, `max_history_items`.
- `response_retention_seconds`: positive finite seconds or explicit null for no automatic response expiry.

All counts/bytes are explicit positive signed-int64 values. The global/principal byte allowances must admit one
complete `max_operation_bytes` reservation. Accepted generation reserves its declared output/item storage before
running. Capacity exhaustion returns 429; transient inference/media capacity retains its existing 503 behavior.
The operation allowance covers complete canonical object/item/snapshot JSON, including generated fields and
ASCII escaping; a small UTF-8 wire request can exceed that storage allowance and be refused before publication.
No live conversation or item is silently evicted to make room. Unreferenced items can retire when their final
response/item relation retires; deleting a conversation preserves its item relations.

Byte accounting includes original item JSON and separately stored immutable execution snapshots. The database
page cap includes SQLite structures and fragmentation; a rollback journal may additionally approach one database
file during a transaction. `max_materialized_bytes` guards accepted Python record views including container
overhead; serialized parser inputs/transient copies remain separately bounded. This is not an allocator/RSS cap
or a device/resource qualification. The configured record and operation bounds also apply to generated output.
HTTP parsing and slow-client response buffers have a separate transport lifetime; configure the existing
`--max-http-connections` bound in the serving envelope rather than treating a record-operation quota as a socket cap.

| Standard content | Local mapping and capability |
| --- | --- |
| `input_text`, assistant output/refusal, function-call/output and plaintext reasoning items | Shared existing chat template/engine; tool-call IDs and assistant phases are retained. |
| `input_image` data URL | Existing image decoder/processor; the input bytes are self-contained. |
| `input_image` HTTPS URL | Existing URL security/limits, only with URL fetching enabled. Durable storage preserves the original public URL and separately captures encoded bytes before generation; subsequent turns use that immutable snapshot. SM70 capture reuses its supervised replay worker. |
| `input_file` with `filename` and base64 `file_data: "data:video/..."` | Enabled for admitted video-capable frontends, including Gemma vision. Embedded video maps to the same bounded decoder/processor route as Chat. The SM70 temporal runtime additionally requires the durable API store and uses its supervised replay decoder. No private video field is exposed; backend-specific model/GPU qualification remains separate. |
| Uploaded `file_id`, external `file_url`, PDF/document extraction and hosted tools | Explicitly unsupported. |

The `input_file` field names follow the official schema; OpenAI's [hosted file-input guide](https://developers.openai.com/api/docs/guides/file-inputs) lists document
formats, so this local video capability is **not a claim that hosted OpenAI models accept video files**.
Actual V100 video/model quality, resource and performance qualification remains a release gate. The image-only
workflow is not evidence of pinned video sampling parity. API source checks use CPU/fake-engine execution;
unmodified SDK checks pin OpenAI Python 3.37.0 separately from production dependencies.

HTTP 400 refuses what this server does not run: built-in tools (web search, file search, computer use and the
others), `background`, `include` (encrypted reasoning among them), `prompt` templates,
`truncation: "auto"`, `top_logprobs`, unsupported `input_file` variants and file IDs, encrypted reasoning
items, and a `previous_response_id` that is not stored.
`conversation` and `item_reference` require the durable store; a missing/foreign durable reference returns 404.

## Anthropic Messages

The Messages routes reuse the chat handler and loaded engine. They accept `system`, text/image
blocks (including mid-conversation system text), `tool_use`/`tool_result`, custom tools and `tool_choice`, sampling, `stop_sequences`, `thinking`
(disabled, enabled with `budget_tokens`, or adaptive), and `output_config` effort/JSON schema. Image support
requires a vision-capable model served with `--vision`. Thinking is off unless enabled or adaptive. It round-trips as plaintext with an empty signature;
`display` does not suppress it. Claude Code's `context_management` keep-all thinking directive is accepted. Mid-conversation system text stays
in place with its system role; the model's chat template must support later system messages. Turn-scoped
system messages, per-message output configuration and inline tool changes are unsupported.
JSON schema output, including Claude Code title requests, requires `pip install 'tensorfold[grammar]'`.

Usage separates uncached `input_tokens` from `cache_read_input_tokens` and reports `output_tokens_details.thinking_tokens`
when the backend counts them. Prefix caching remains automatic,
so `cache_control` hints do not allocate an Anthropic cache or report cache-creation tokens. Errors use the
Anthropic error envelope, including after an SSE stream opens. Server-side tools, documents/file IDs,
redacted thinking and other context edits return HTTP 400.

Connect Claude Code using the ID from `/v1/models`:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude --model local-model
```
Maintainers: update the [README deployment guide](../README.md), this API reference and the affected recipes
in the same change when public request fields, serve options, backend or model capabilities, or container
deployment instructions change. Keep defaults, runnable examples and validation scope consistent with the source.

## Authentication counter lifetime

Each listener binds authentication configuration at startup. Enabling
authentication, replacing static keys or the key-file path, or changing
`--metrics-open` requires a new listener or restart. Contents of an already
configured key file rotate through atomic replacement and SIGHUP/mtime reload.
Invalid or empty replacements keep that configured gate enabled and fail closed.
With no configured keys or key file, handlers use the existing base request path.


With API keys configured, `tensorfold:requests_total{key,status}` retains a
label's counters while that label remains configured. Removing a label retires
its series; adding it later starts a new series. Changing a key's digest while
retaining its label preserves its counters. Invalid key-file configuration
refuses authentication and retires the configured-key series. The unauthenticated
series remains available.

`tensorfold:http_replies_total{status}` counts replies over the process lifetime,
including responses whose key label retired while they were in flight. Global
request, token and timing counters keep their independent engine lifetimes.
The active configuration bounds per-key series; historical key rotations do not
retain an unbounded set of labels.

## Flash Next CUDA proposal and cache options

Flash Next CUDA can select its proposal provider at launch with
`--draft-method auto|none|mtp|dspark|dflash2` and `--drafter`. DSpark uses the GGUF
SM70 text provider; DFlash2 requires TP8 GGUF and an exact execution-profile
pairing manifest. Requests retain the same sampling and `draft` controls;
provider selection does not replace target verification. Stock MTP remains
available. See the [Flash Next recipe](recipes/qwen3.8-flash-next.md) and
[V100 validation limits](records/v100-flashnext-validation.md).

Resident Flash Next GGUF concurrent CUDA serving can reserve equal complete
windows using `--parallel N --kv-full-windows N` (N≥2), or `--kv-full-windows auto`
for the computed equal full-context capacity. This includes selected
MTP or DSpark auxiliary KV and serving workspace; the context limit applies to
each lane. Without the flag, the existing shared growth policy remains.
On the optimized SM70 profile, positive-temperature requests borrow kept
prompt state like greedy ones (since 2026-11-19): a cached suffix is computed
as its own prompt pieces, so it rounds differently from a cold prefill, but it
is not less accurate. Measured with `tools/quality_eval/quality_eval.py
cachecheck` (corpus-v2, 185 documents with prompts of at least 64 tokens,
Q4 `rotorquant-iso64-norm4-h64`, 8x V100): a prompt extending a kept first
half has decode NLL equivalent to cold (+0.0015, 95% CI [-0.0010, +0.0040],
margin 0.005) and text-prefill NLL -0.0015 (CI [-0.0053, +0.0032]); an exact
repeat is equivalent too (+0.0007, CI [-0.0004, +0.0018]) and bitwise
identical on 157 of 185 documents. With INT8 KV the extension's decode NLL is
equivalent (+0.00002, CI [-0.0013, +0.0013]); its text-prefill rows are
+0.0011 (CI [+0.0002, +0.0022]), worse within the 0.005 margin. These are the
numerics greedy prefix reuse already had; positive temperature now shares
them. Drafting remains enabled. Raw FP16/INT8 and
the owned Rotor Q4 formats borrow prompt state; other SM70 Rotor Q4 sides
prepare cold for either sampler. Independent cold prompts
retain separate prefill passes while decode windows still batch.

The Flash Next GGUF/SM70 provider admits FP16, INT8 and the registered RotorQuant
cache descriptors listed in `families/qwen4_exp/cuda/sm70_kv.py`, independently on
K and V through the ordinary precision flags. The V100 production launch uses
`rotorquant-iso64-norm4-h64` (see the [V100 guide](../deploy/v100/README.md)). The
legacy `rotorquant-signed128-4` and `rotorquant-signed64-norm4` sides keep their
distinct ordered cache identities and, like any Rotor side outside the owned
unique-history formats, prepare cold: valid requests report
`tensorfold.cached == 0`, and MTP stays enabled when requested. This applies to
serial/twin and concurrent serving. Native and same-format live checks of those
two legacy sides passed, and actual allocation supported four full 262,144-token
windows. Same-format functional checks do not imply
INT8 quality equivalence; measured quality/performance tradeoffs are documented in
the V100 validation record.
