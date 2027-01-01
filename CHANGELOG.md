# What's new in ProviderOne

`providerone update` prints the sections below that are newer than the version you had. Each release's page on
GitHub has the full notes and the measurements behind them. [TensorFold](https://github.com/ashhart/TensorFold), the project this one
began from, published the releases up to 0.6.6: their issue and pull request numbers are numbers there.

## Unreleased

Newest first within each part.

### The project

- **The project is called ProviderOne.** It was TensorFold until 2026-12-31 and is now an independent project; the [NOTICE](NOTICE) says where it
  came from. The command, the Python package and the metrics are `providerone`, settings start with `PROVIDERONE_` or `P1_`, and replies carry
  their statistics in a `providerone` object. **An installation needs its settings and clients changed:**
  [the names, old and new](docs/reference.md#names-before-2026-12-31). A server does not start while a setting under the old name is still set.
  With pip, remove the old package first: `python -m pip uninstall tensorfold`.

### DeepSeek-V4.1

- **DeepSeek-V4.1 on V100: prompts of 81 to 320 new tokens take 2.2 to 2.6 ms less.** The GPUs add up a layer's two partial results with a program of their own, where
  NCCL did it: 56 instead of 83 us a sum at 81 new tokens, 77 instead of 105 at 129 and 120 instead of 153 at 312 (the sums alone on eight GPUs; the whole is added
  up over 40 layers, not measured in a server). The sums are also more exact: 1.5 to 1.85 times the error of a single rounding, where it was 2.2 to 2.5. The values of
  such a prompt's rows change a little. 6.4 MB more memory a GPU. At ETP4 only. [Prompts](docs/recipes/deepseek-v41-v100.md#prompts)
  **[Open before the release: the number of blocks of this program, which changes the times above, and the loss on known texts, which is not measured yet: the release's loss run covers it.]**
- **DeepSeek-V4.1 on V100: drafting takes less time, a round 0.3 to 0.4% less.** The draft model's experts now really multiply while their next weights are on the way;
  the compiler had made them wait first. 44 to 67 us of each round with one to eight streams. Same results bit for bit, 7.5 MiB less a GPU.
- **DeepSeek-V4.1 on V100: a prompt's experts are grouped in one step.** From 128 new tokens on, every layer sorts its tokens by expert before it multiplies.
  One small GPU program now does this instead of a general sort and five others around it. That saves 65 to 81 us a layer, 2.6 to 3.2 ms
  a chunk: 8% of the experts' time at 128 new tokens, 4% at 575, 0.5% at 8,192 (one V100). Same results bit for bit.
- **DeepSeek-V4.1 on V100: a prompt's experts take 14 to 26% less time.** An expert's tokens are multiplied in tiles, and the last, half-empty one is now the lowest of four
  heights that holds them, where a whole prompt used to share one height. The activation is part of the product before it, and the experts' outputs are added up in
  the buffer that goes to the other GPUs. A layer's experts take 1.33 to 0.98 ms at 320 new tokens, 2.62 to 2.08 at 1,000, 7.56 to 6.13 at 4,000 and 14.20 to 12.18 at 8,192 (one
  V100): added up over the layers about 14, 18, 36 and 48 ms of a prompt's step. Same results bit for bit, 83 MB less memory for buffers.
- **DeepSeek-V4.1: long chats that pause stay in host memory.** When the host tier is full, older copies of a chat go first, then the chats with the
  fewest tokens for each second since their last use. A chat therefore stays as many times longer as it has more tokens. Before, many quick
  turns of short chats outweighed a long chat that paused. In replays of stored request logs, without a GPU, a busy day computes 3.2M
  instead of 13.2M lost tokens again (mean of seven cache sizes). On a server with an eighth of the usual host memory two chats of 150,000 tokens paused beside 40 short
  ones for three minutes: before, both were computed again in full and answered after 14 and 16 s, now nothing is and they answer after 0.7 s. Chats that an
  earlier version saved still load.
  **The options `--prefix-host-retain` and `--prefix-host-retain-tokens`, which were only in
  development versions, are gone:** the new order keeps more. A server does not start with them, so remove them from its command.
  [What leaves host memory first](docs/components/deepseek-v41-prefix-cache.md#what-leaves-host-memory-first)
- **DeepSeek-V4.1 on V100: long prompts take slightly less time.** Four layers of a prompt choose among candidates that a layer before them
  published, and take 23 to 31% less time for it. Layers that search very long contexts score their best finds with the same kernel. Together that
  is 0.5 to 2 ms of a prompt's last chunk of 400 tokens or more behind a context of more than 16,384, and 1.5 ms of each full chunk that ends past about
  100,000: 0.13 to 0.40%, added up from one GPU's times and not measured in a server. Same results bit for bit.
  [Prompt index scans](docs/recipes/deepseek-v41-v100.md#prompt-index-scans-at-long-context)
- **DeepSeek-V4.1 on V100: the first token comes 25 to 96 ms sooner after about 1,000 or more new tokens.** The last 20 layers compute at most 640
  of a prompt's rows and leave out those that reach the reply only over several layers. 1,045 new tokens 248 to 223 ms, 2,400 new tokens 390 to
  323 ms, 8,300 new tokens 925 to 852 ms (behind a 20K chat); 800 new tokens 10 ms less, 450 the same. Replies change a little; on 365,696 tokens of
  known texts the loss changed by +0.0001 nats a token (95% interval 0.0000 to +0.0003). [Prompts](docs/recipes/deepseek-v41-v100.md#prompts)
- **DeepSeek-V4.1 on V100: replies are another 1.5% faster with up to four streams.** A layer's router, routed experts and shared expert run side by side and no
  longer hold each other up: the router picks experts on 8 of a GPU's 80 units instead of one for every token, and the routed experts neither wait for late units
  nor keep all of them to the end. A round takes 1.5, 1.6 and 1.5% less time with one, two and four streams and 0.4% less with eight. Same results bit for bit, no memory.
- **DeepSeek-V4.1 on V100: a large `max_tokens` no longer keeps other requests waiting.** A request used to take the KV pages of its whole
  `max_tokens` at once, so ten requests that allow replies up to the end of the window filled the pool, and the next one waited although
  most of it was never written. Now it takes the pages of its prompt and of the next 16,384 reply tokens, and more as the reply grows. No
  reply can fail for it and none waits forever: the oldest can always finish, and while a reply waits for pages no new request is admitted.
  Kept chats also stay on the GPUs longer. Same order of work and same replies where the pool was large enough before. With
  13 agent chats of 100,000 to 250,000 tokens that allow the rest of the window, 90 of 390 turns waited more than a second before, now none does; the
  first token came 24% sooner on average, at the same tokens a second within the noise. `/stats` has `kv.pauses`. [Pages for replies](docs/recipes/deepseek-v41-v100.md#pages-for-replies)
- **DeepSeek-V4.1: long messages are read sooner.** The server turns a long new message into tokens on several CPU cores, where it used one. On eight busy
  cores a file of 17,000 tokens took 26 ms instead of 57, one of 70,000 tokens 87 instead of 220. Same tokens. In a server,
  messages of 4,400, 16,000 and 64,000 tokens are ready 7, 20 and 108 ms sooner.
- **DeepSeek-V4.1: the first chat after a start is ready 0.45 s sooner.** The server wrote out its whole tokenizer twice to check three of its settings.
- **DeepSeek-V4.1: a chat's next turn is admitted with less work.** The state it goes on from is copied in one GPU launch instead of 47, and its slot is found without
  a walk over all kept chats. Admission takes 3.9 ms instead of 5.1.
- **A reply's first token is sent 0.1 ms sooner.** The thread that writes it no longer waits behind the scheduler's next round. All models on CUDA.
- **Very long chats are read sooner.** Of a chat whose body was sent before, the server parses only the new end. A turn at 300,000 tokens that the client counts first
  is prepared in 2 ms instead of 16, and its first token comes after 116 ms instead of 133. All models on CUDA.
- **DeepSeek-V4.1 on V100: replies are 1 to 2% faster.** The four linked GPUs of a half share the first projections of every layer's attention,
  which each of them used to compute in full, and exchange the sums inside the same kernel. A round takes 1.2% less time with one greedy
  stream, 1.8% with one sampled, 1.5 and 2.1% with two, 0.8 to 1.5% greedy with four and eight. Same results bit for bit; 0.5 MiB a GPU.
- **DeepSeek-V4.1 on V100: replies are a further 1 to 1.7% faster.** Two steps of every layer's attention ask for their data at once instead of one piece
  behind the other, and no longer wait for a few late blocks. A round takes 1.7% less time with one stream, 1.4% with two, 1.2% with four and 1.0% with
  eight. Same results bit for bit, no memory.
- **DeepSeek-V4.1 on V100: replies are about 0.8% faster again.** The attention over stored keys takes their values out of a few constants instead of a table in shared memory, and no
  longer waits for the same memory twice. A round takes 0.95% less time with one and two streams and 0.7% less with four and eight. With one stream another 0.2% comes from the Engram rows, which
  the GPUs fetch beside earlier layers. Same results bit for bit, no memory.
- **DeepSeek-V4.1 on V100: replies are 5 to 8% faster with two or more streams.** The four linked GPUs of a half share the running state between the layers of a reply's steps: each keeps and
  updates a quarter of it, where each did all of that work before. A round takes 5.2% less time with two streams, 7.9% with four, 6.6% with eight; with one 0.9%, which is within the noise. The last bits of the results
  change; on 134,000 tokens of known texts the loss does not (+0.0005 nats a token, 95% range -0.0003 to +0.0012). [Measurements](docs/development/experiments.md#cross-gpu-sums-and-transitions)
- **DeepSeek-V4.1 on V100: no more pauses of a quarter second with many sessions.** With 16 agent sessions the 99th percentile pause between
  two tokens falls from 252 to 180 ms, and pauses above 200 ms from 2.8 to 0.3% of all. A prompt that drops rows it no longer needs made the
  host wait for all queued GPU work, while finished rounds lay uncollected. Same results, same total speed.
- **DeepSeek-V4.1 on V100: a new prompt starts sooner beside running replies.** Its first group of layers goes before their next round instead of
  behind it. The first token comes 16, 19 and 37 ms sooner beside 1, 3 and 8 replies (of 400 to 446 ms; standard errors 5 to 6); the replies' speed and
  longest pauses stay. [Prompts](docs/recipes/deepseek-v41-v100.md#what-runs)
- **DeepSeek-V4.1 on V100: prompts are computed faster.** The attention of a prompt takes 23 to 49% less time: it rounds each stored key's eight possible values once
  instead of every value by itself. And the step that carries a prompt's rows from one layer to the next takes 42 to 49% less: eight rows share one read of its weights.
  Each is about 4% of a long prompt, bit for bit as before. The shared expert's first two products run as one, about 1% more; its last bits change at some sizes, without
  a loss on 874,000 tokens of known texts.
- **DeepSeek-V4.1 on V100: short messages start sooner.** The attention of 65 to 112 new prompt tokens uses the kernels of the replies, and the
  turn into the KV pages' basis runs natively from 65 rows: 2 ms less to the first token of a short message behind a chat.
- **DeepSeek-V4.1 on V100: prompts of more than 80 new tokens take 3 to 4% less GPU time.** The sums of their layers now cross the links between the GPUs in FP16, half
  the bytes; before, in FP32, rounded to FP16 at the end. At ETP2 and ETP1 this starts at 65 rows. The experts' sums are sent divided by 8, so that they stay well
  inside FP16's range. The values of a prompt's rows change a little; over 874,000 tokens of known texts the loss did not get worse. Decoding computes as before.
  [Prompts](docs/recipes/deepseek-v41-v100.md#prompts)
- **DeepSeek-V4.1 on V100: replies beside arriving prompts are about 1.5% faster.** A long prompt makes some rounds of the streams beside it
  ordinary (one token, no drafts). Those rounds now store the rows the drafter reads, so its window no longer starts empty behind them. With
  a prompt of 1,500 to 12,000 new tokens arriving every 2.5 seconds beside 5 to 11 replies, tokens a second gain 1.55% (standard error 0.54), and
  first tokens come as before (eight GPUs at 150 W). Replies without a prompt beside them do not change. It takes 0.35 MiB a GPU. [Drafting](docs/recipes/deepseek-v41-v100.md#drafting-with-dspark)
- **DeepSeek-V4.1 on V100: one reply at a time is 0.4 to 5% faster, and up to 29% where it rewrites a file.** Up to 31 drafts of a round come
  from copied text (before, 15), and a copy counts for more the longer the reply has followed it. For the drafter's own drafts one stream
  picks 3, 5 or 6 rows a round. Agent turns, greedy: x1.037 from the copies and x1.004 from the rows; essays x1.046; answers x1.033. At 2, 4,
  5, 7 and 12 streams new row menus give +0.3 to +3.2% (12 streams greedy +2.8%, sampled -0.4%; standard errors about 1% each). The recorded
  rounds reserve 116 MiB less a GPU at ETP4, which goes to the KV pool, and 480 MiB more at ETP2 and ETP1. Tokens still follow the model's
  distribution; a seed can give another reply than before.
  [Measurements](docs/records/deepseek-v41-v100-diary.md#longer-copies-and-smaller-rounds-2026-12-31)
- **DeepSeek-V4.1 on V100: six replies at a time are about 1% faster.** A round of six streams now verifies 16 or 24 rows, whichever its
  drafts are worth; before, always 24. New text gains 1.5% sampled and 0.8% greedy (standard error 0.3 each), rewriting nothing. The KV pool
  is 0.4% smaller. [Drafting](docs/recipes/deepseek-v41-v100.md#drafting-with-dspark)
- **DeepSeek-V4.1 on V100: one to four sampled replies are 1 to 3% faster, most where a reply rewrites text.** The drafter draws a little sharper than
  the request's temperature and towards text that repeats; block verification accounts for both, so every token still follows the model's
  distribution. At 1 to 4 streams rewriting gains 3.4% (standard error 0.35; 7.8% at one stream) and new text 1.1% (0.4); with more streams
  nothing is gained or lost. A seed gives another reply than before.
  [Rejection sampling](docs/recipes/deepseek-v41-v100.md#rejection-sampling-of-drafts)
- **DeepSeek-V4.1 on V100: a round with tested drafts chooses its rows step by step, and can record what other drafters would keep.** Each
  step reads only the drafts already in the round, so replies follow the target at every number of streams, as before. Sampled replies are
  0.55% faster (standard error 0.18) on average at 2, 3, 5, 7 and 8 streams, where a round has a choice. `PROVIDERONE_DS41_DRAFT_RECORD=8` (off by default) records what other drafter temperatures would have kept, and
  `PROVIDERONE_DS41_DRAFT_DETAIL=1` also counts what copied text would have given.
  [Rejection sampling](docs/recipes/deepseek-v41-v100.md#rejection-sampling-of-drafts)
- **DeepSeek-V4.1: starting and finishing a turn holds up the other streams for less time.** Image prompts are keyed and
  hashed before they are queued, as text prompts are, and a large host prefix cache is searched by hash instead of entry by
  entry. Looking up a conversation's last prompt digests its messages in 35 to 50% of the time. What the
  cache keeps, evicts and serves is the same, but for one fix: a spill skipped for lack of room after it had evicted the newest entry no
  longer marks an older chat's copy as partial, which made that copy the first to be evicted. The `done` line shows `image=True`, `host_entries` and
  `host_scan`. The next turn of a chat of 286,000 tokens is
  prepared in 16.7 ms, before 23.2 (medians of 30 turns). The effect on a server's speed is not measured.
  [Lookup index](docs/components/deepseek-v41-prefix-cache.md#lookup-index-prefix_indexprefixindex)
- **DeepSeek-V4.1 on V100: the expert balancer finds one placement that fits all recent work.** It used one fading average of prompts
  and decoding, in which opposite errors cancelled, and followed the latest work. Now it keeps the last 24 periods of prompts and of
  decoding apart and evens the expert groups in all of them, decoding first. Replayed with recorded routes of ten kinds of work, the
  busier group has 1.3 to 2.6% too much decoding work instead of 3.8 to 6.1%, and 2.2 to 4.8% too much prompt work instead of 7.1 to
  9.8%; for kinds that the plan never saw the gain is smaller (5.0% instead of 6.0%, 5.2% instead of 6.9%). Experts move in 33 to 65% of
  the hours instead of nearly every one, still at most once each. A gain in speed is not shown:
  the test could not resolve less than 2%. The default of
  `--expert-balance-half-life` is 1,572,864 routes instead of 262,144. The state file becomes
  version 5: older releases cannot read it, so keep a copy if you may roll back. `/stats` `expert_balance` has `periods` and no
  `objective_imbalance`. [Routed expert placement](docs/recipes/deepseek-v41-v100.md#routed-expert-placement)
- **DeepSeek-V4.1 on V100, `--prefix-host-shared`: a prompt that moves another chat to host memory no longer waits for the copy.** The next
  restore waits for it instead. Not timed. [One-copy host tier](docs/components/deepseek-v41-prefix-cache.md)
- **DeepSeek-V4.1: `/stats` tells why a chat's prompt was computed again.** `reply_audit` counts finished chats by what their prompt
  shares with the last one of the same conversation, replies that came back in other tokens, tokens the cache lost, and tool calls
  invented as text. Logged lines hold positions and counts, no text. The log line of a finished thinking reply has `reasoning=`.
  [Fields](docs/api.md)
- **DeepSeek-V4.1: the next turn of a long chat is prepared faster.** 22.5 ms instead of 28.6 at 286,000 tokens (medians of 30 turns).
  The ids of the eight newest conversations are kept once more, at most about 150 MB of host memory.
- **DeepSeek-V4.1: `tool_choice: "required"` and a named function work without `strict` tools.** They were refused with
  HTTP 400. The reply now follows the grammar of strict tools, which holds its calls' markup and tool names and leaves the
  arguments free, except that a text value ends at its first `</｜DSML｜`. [Function tools](docs/api.md#function-tools)
- **DeepSeek-V4.1 on V100: short and medium prompts start sooner.** The index scan of 33 to 127 new rows is split over the GPUs, and
  prompts run sequence parallel from 576 rows instead of 1,024. Behind a long chat, 60 new tokens take 44 ms of GPU time instead of 76,
  100 take 106 instead of 164 and 1,000 take 299 instead of 374 (eight GPUs at 150 W). Decoding is not measurably faster.
  [What was measured](docs/development/experiments.md#scheduling-and-prompts)
- **DeepSeek-V4.1 on V100: sampled replies are about 3% faster; a seed gives another reply than before.** The drafts of a round are
  verified together by rejection sampling (block verification). Every token still follows the model's distribution, but a sampled
  reply is no longer the undrafted one of its seed, and a cold prompt and its cached repeat differ. Greedy replies and rounds are
  as before. `PROVIDERONE_DS41_EXPERIMENT_DRAFT_REJECTION=0` brings the old rule back.
  `PROVIDERONE_DS41_DRAFT_DETAIL=1` counts kept drafts by depth in `/stats`.
  [Rejection sampling of drafts](docs/recipes/deepseek-v41-v100.md#rejection-sampling-of-drafts)
- **DeepSeek-V4.1 on V100: the sliding window's keys and values are stored at 8 bits.** With
  `--kv-dtype rotorquant-iso64-norm4-h64` the last 128 rows of each layer were rounded to 4 bits like the long-term cache;
  now they keep 8, near the FP8 of DeepSeek's own window, and the long-term cache stays at 4. A request's windows take 2.70 MB
  a GPU instead of 1.39, and so does each kept prefix point. A prefix cache saved by an earlier version is discarded at the
  first start. Perplexity of forced replies falls by 0.12% [0.02, 0.22]; speed is equal, and the KV pool 0.55% smaller.
  [The window's rows](docs/recipes/deepseek-v41-v100.md#the-sliding-windows-rows)
- **DeepSeek-V4.1 on V100: long prompts run almost twice as fast.** The last 20 of 40 layers now run only the prompt rows
  that something later reads: 30K-token prompts at about 9,900 tokens/s instead of 5,300, with results equal but for
  rounding. A long prompt keeps a resume point every 65,536 tokens besides those at its messages and its end (8,192 before),
  so a prompt that changes inside one very long message recomputes more of it.
  [Prompt rows of the decoder layers](docs/records/deepseek-v41-v100-diary.md#prompt-rows-of-the-decoder-layers-2026-12-24)
  The router of prompts and of one- and two-row rounds no longer loses digits on low scores (16 of 44,960 rows chose other
  experts than DeepSeek's code). [The router's softplus](docs/records/deepseek-v41-v100-diary.md#the-routers-softplus-2026-12-24)
- **DeepSeek-V4.1 on V100: one stream decodes about 3% faster, two about 2%.** Three large reads (an indexer projection,
  the index keys and the drafter's vocabulary weights) no longer push the kernels' machine code out of the GPU's L2 cache.
  A round takes 2.9% less time at one stream with 8K prompts and 2.7% less with a 100K prompt, with the same output bits.
  Eight streams choose how many draft rows a round verifies: 950 tok/s instead of 928.
  [Less left in the L2 cache](docs/records/deepseek-v41-v100-diary.md#less-left-in-the-l2-cache-2026-12-24)
  Up to four streams of chats past 32K tokens gain another 1.0 to 1.6% (one and two streams 0.4 to 0.8% past 128K; none past
  256K), with the same output bits.
  [Verify graphs per index class](docs/records/deepseek-v41-v100-diary.md#verify-graphs-per-index-class-2026-12-04)
  Rounds of six streams are another 1.9% shorter and of eight 1.1%, because attention and its output projections run as
  separate kernels again.
  [Attention in separate launches](docs/records/deepseek-v41-v100-diary.md#attention-in-separate-launches-again-2026-12-24)
- **DeepSeek-V4.1 on V100: a new message no longer waits for the prompts before it.** Prompts pause for each other inside
  their 8,192-row chunks: foreground before background, then the fewest tokens left first. A turn on a cached 100K chat
  begins 0.3 s after it is sent while a 60K prompt fills (0.6 to 1.5 s before), and a reply beside a background prompt
  runs at about 185 tok/s instead of 63. No prompt starves: those that shorter ones pass keep a third of the prompt time
  together. A background prompt beside a foreground reply, and a long prompt beside many short ones, take longer than
  before. [Order of prompts](docs/recipes/deepseek-v41-v100.md#what-runs)
- **DeepSeek-V4.1: a longer conversation no longer makes every count and prompt slower.** With tools (or thinking off),
  a conversation's next prompt starts with its last one, so the server renders and encodes only the messages after it. One
  CPU core: a prompt or `/v1/tokenize` count at 205K tokens takes 23 ms instead of 78, at 705K tokens 72 instead of 250.
- **DeepSeek-V4.1: images a conversation keeps no longer cost their preparation on every turn.** The server remembers the
  decoded and resized form of inline images and lifts them out of the request before parsing it: a request with five
  1080p screenshots takes 24 ms of CPU instead of 690. Such conversations also recall earlier replies' reasoning when the
  client drops it, as text ones do, and a request may carry 64 MiB of images (it was 20). On every CUDA model
  `/v1/tokenize` accepts the same 96 MiB body as a chat. [Image input](docs/recipes/deepseek-v41-v100.md#image-input---vision)
- **DeepSeek-V4.1 prompts follow DeepSeek's December encoder and production toolkit.** The model now sees the JSON schema
  a request asks for; before, it only had its reply constrained. Text that spells any of the tokenizer's added tokens stays
  text: 40 of them (such as `<｜fim▁hole｜>` or `<|EOT|>`) used to become control tokens. Text that mentions
  `<｜deepseek_image｜>` no longer fails the request. Tool definitions show name, description and parameters without the
  server's `strict` switch, and image grounding marks return to the model as it wrote them. Tool results with images that
  arrive in another order than their calls keep their own images; they used to swap them. `reasoning_effort: xhigh` now
  means 75, as in DeepSeek's toolkit (it was 100; `max` stays 100). Prompts with tools or a
  `response_format` change once, so their saved prefixes are recomputed once. [The prompt](docs/recipes/deepseek-v41-v100.md#the-prompt)
- **DeepSeek-V4.1: a tool call no longer comes back as the reply's text over its spacing, its values or an unclosed quote.**
  The reader accepts any blanks between the call's generated tags, values that themselves spell whole call blocks, and a call
  that ends the reply after an unmatched quote, backtick or code fence. Closed examples and tags spelled with ordinary tokens
  stay text. When a block stays text, the server log says why. [Messages and tools](docs/api.md#messages-and-tools)
- **DeepSeek-V4.1: a call to a tool the request does not offer reaches the client as a call.** It used to come back as the
  reply's text, which ended an agent's turn. The name is what the model wrote, so the client's "unknown tool" error lets the
  model try again. Quoted examples and placeholder names stay text. [Messages and tools](docs/api.md#messages-and-tools)
- **DeepSeek-V4.1 on V100: decode rounds are 6% shorter at 1-2 streams, 9% at 4 and 8% at 8-16.** The routed experts'
  weights lie on the GPU in the order its kernels read them, unchanged bit for bit; an indexer layer selects its keys in one
  launch instead of four; and at ETP4 with live balancing each expert group also holds the other group's two busiest experts of
  every layer, so that a round's experts split more evenly. The copies take 174 MB a GPU (the KV pool is 2.1% smaller), and
  with them a reply's rounding depends on the requests beside it: `--no-expert-balance` keeps
  [the former reproducibility](docs/api.md#reproducibility-on-deepseek-v41-cuda). Prompts are not slower.
  [Measurements](docs/records/deepseek-v41-v100-diary.md#the-decode-indexer-in-one-launch-2026-12-23)
- **DeepSeek-V4.1 on V100: decode rounds are another 0.8-1.5% shorter at 1-16 streams, with identical results.** Decode
  kernels order their memory with release and acquire operations instead of full fences, and the decode indexer's gathers
  use 128-byte NVLink lines and send only the scores a row has (a 9.0 MB mailbox a GPU).
  [Measurements](docs/records/deepseek-v41-v100-diary.md#lighter-ordering-and-wider-gathers-2026-12-23)
- **DeepSeek-V4.1 on V100: decode rounds are about 4% shorter, 16-22% under an active grammar.** The attention's query
  and window rows, the compressor, the index selection, and the work between two verify frames each run in one launch or
  two for up to 64 decode rows, and the hyper-connection transition makes the cross-GPU sum it adds. Verify rounds run
  ahead while a grammar constrains tokens: rank 0 computes the masks from the frame's drafts while the GPUs verify them.
  On eight V100s with 8K prompts and 1-16 requests all streams together decode 4.6% faster (geometric mean, no cell
  slower) and prefill is 0.9% faster; strict-JSON replies decode 22-77% faster at 1-4 streams. Teacher-forced scores of
  the same texts under one expert placement: prefill identical at 99% of the positions, decode 0.006 nats a token lower.
  [Measurements](docs/records/deepseek-v41-v100-diary.md#fuller-launches-and-masks-beside-the-forward-2026-12-23)
- **DeepSeek-V4.1 on V100: decode is 16-40% faster per stream.** A decode layer of up to 64 rows runs one kernel launch
  per stage instead of about thirty small ones, the DSpark draft head runs on the same kernels, and weights are read so
  that they do not push the kernels' machine code out of the GPU's L2 cache. On eight V100s with 8K prompts and 1-16
  requests a stream decodes 26% faster and all streams together 43% (geometric means), prefill is between 0.3% slower
  and 4% faster by cell, and replayed coding-agent turns run 39% faster (median). The KV pool is 21% larger at ETP4,
  which now loads compact down banks only. Teacher-forced prefill scores are equivalent; the change of the decode scores
  is too small for the corpus to tell from none. With 6 and 12 sessions at once the longest gaps between tokens (99th
  percentile) rose by 5-21% in one visit each. `--draft-method dspark` at eight ranks now needs the small NVLink
  collectives.
- **DeepSeek-V4.1: DSpark drafts share each round's verify rows by confidence, and replies copy their own text.** Every
  stream drafts five tokens and the drafts the checkpoint's confidence head thinks likeliest to be kept take the rows,
  in place of one depth per stream count; for 1-3, 5 and 7 streams the device picks the row count each round. In rounds
  of up to four streams, a reply that repeats earlier text of its own request drafts on from it, up to 15 tokens (31 since 2026-12-31).
  On eight V100s decode is 6-12% faster at 6 and 8 streams in steady state, and replayed coding-agent turns run 6-9%
  faster at 2 and 4 (medians). `PROVIDERONE_DS41_EXPERIMENT_DRAFT_ROWS` and
  `PROVIDERONE_DS41_EXPERIMENT_COPY_DEPTH` override the built-in table; `PROVIDERONE_DS41_EXPERIMENT_DRAFT_DEPTHS` is gone.
  `--parallel` below the table's widths works with DSpark (it was refused below 12). A reply's pages now hold a whole
  verify frame past its last token, so its last tokens draft too (before: the last 6 decoded one by one when prompt and
  reply limit filled their pages exactly).
- **DeepSeek-V4.1: a live expert rebalance keeps the captured graphs.** With live balancing every layer loads a route
  map, so a new placement rewrites the maps and expert banks in place and no longer recaptures the decode and DSpark
  verify graphs (about 9 s of held admissions) when a group's slots become or cease to be canonical. On eight V100s
  three live placements under four streams held admissions for 0.1-0.2 s each (before: up to 11 s).
- **DeepSeek-V4.1: DSpark runs ahead under a reply grammar.** Requests with strict tools or a response format now let
  the next verification launch before the host has read the current one, as requests without a grammar do. While the
  grammar constrains tokens, its masks are applied on every GPU, which then choose the tokens. A grammar that fails on
  its chosen tokens now ends its request with the error; before, a drafted reply went on without following it. On eight
  V100s, with run-ahead only while the grammar constrains nothing
  (thinking), a strict-tools request at 8K context decodes 5.9% shorter rounds alone and 12.2% shorter rounds with four
  streams, level with no tools.
- **DeepSeek-V4.1: expert balancing samples DSpark verify frames.** Live expert balancing now counts decode routes
  in DSpark verification (every verified row, padding lanes excluded), at the same one-in-64 rate as other forwards.
  Before, only ordinary decode rounds were sampled, so a drafting server balanced its experts from prefill alone.
  Existing `expert-balance.json` histories load unchanged and start gaining decode routes. The flag rides each
  frame's existing upload, and the once-a-minute counter snapshot no longer copies over the bus or resets the
  counters on the serving stream (one 240 KiB device copy there; the host copy runs on its own stream). On eight
  V100s decode rounds at 1 to 12 requests stayed within 0.2% of the previous build.
- **DeepSeek-V4.1: long prompts fill faster, and up to four streams keep drafting beside them.** On eight V100s,
  against the previous production build: a cold 256K prompt fills 18% faster and a 700K one 43% (first token after 158
  instead of 224 s), a 20K append 41% and 87%. While a prompt fills over several turns, rounds now draft with up to
  five admitted requests (fill bypass width 6, before 2): one to four streams decode 1.7-2.4 times as fast beside a
  20K append to 8K-256K of context. Closed-loop sessions finish their turns 4-12% sooner without that change; with it,
  four sessions at 100K finish 17% sooner. The 12-cell 8K matrix is level in decode and 1.2% faster in prefill.
  [Drafting beside a long prompt](docs/records/deepseek-v41-v100-diary.md#drafting-beside-a-long-prompt-2026-12-22)
- **DeepSeek-V4.1: more tokens are drawn on the device.** With top-k off, a reply's first token after its prompt and
  the decode rows a grammar masks are now drawn by the keyed device sampler from the gathered logits, instead of a host
  draw over the full vocabulary. The draws are the same function of seed and position.
- **DeepSeek-V4.1: decode index scores on the tensor cores.** The scores every decode row takes against its visible
  index keys run on Volta's tensor cores with identical bits (median 8x faster in the single-GPU bench, no cell
  slower). On eight V100s decode rounds are 7-14% shorter at 256K context, 17% at 704K and 1-4% at 8K-64K.
  [Index scores on the tensor cores](docs/records/deepseek-v41-v100-diary.md#index-scores-on-the-tensor-cores-2026-12-21)
- **DeepSeek-V4.1: prompt rows of the pool layers score only their pool.** Past the candidate-pool cutoff, layers 24
  to 36 score each prompt row's 16,384 pool slots instead of every visible key, with the same selections: 241 to 9 ms
  per 8,192-row chunk at 786,432 keys on one V100.
  [Prompt index scans at long context](docs/recipes/deepseek-v41-v100.md#prompt-index-scans-at-long-context)
- **DeepSeek-V4.1: the remaining full prompt index scans run in one tensor-core kernel.** Layers 2, 8, 14 and 20
  score prompt rows against every visible key without writing per-head scores to memory, and above 49,152 keys
  (131,072 for at most 64 rows) keep only the best score of each 8-key block, ranking inside the 512 best blocks. The
  selections and the published pool are unchanged: 377 to 128 ms per 8,192-row chunk and layer at 786,432 keys on one
  V100.
  [Prompt index scans at long context](docs/recipes/deepseek-v41-v100.md#prompt-index-scans-at-long-context)
- **DeepSeek-V4.1: expert-balance bookkeeping no longer stalls the scheduler's Python thread.** The once-a-minute
  history update, save, placement planning and `/stats` summary on the observer's worker thread are vectorized and
  release the GIL after every table row: in a CPU measurement the longest wait a busy scheduler thread saw fell from
  5-23 ms to under 2 ms. Saved histories are byte-identical and every stored value is unchanged; an unchanged
  "no move" plan is not recomputed.
- **DeepSeek-V4.1: one-copy host prefix tier (`--prefix-host-shared`).** Off by default. All eight ranks map ONE
  copy of the host prefix tier (a memfd rank 0 creates; each rank page-locks its mapping) instead of one identical
  pinned copy per rank, so the same host RAM holds eight times the conversations: `--prefix-host-bytes` is that
  copy's size and `--kv-persist-max-bytes` bounds rank 0's one payload. Rank 0 writes each spill; each spill and
  restore ends with one extra collective. Persisted images carry `host_shared` in their identity, so an image of the
  other mode is discarded, never misread; `tools/ds41_kv_image_to_shared.py DIR` converts a per-rank image under the
  directory lock, refusing unless every rank's payload equals rank 0's where every rank reads, and publishes it
  atomically. A refused pin or discarded image releases every rank's chunks (no descriptor, mapping or page lock
  left; a refused unregistration is reported). `/stats` `prefix_cache.host` adds `shared: true` with its byte keys
  without `_per_rank`; Prometheus adds `prefix_host_shared 1`. From kered59's DeepSeek production (PR #86, with
  review fixes); CPU-tested here, its speed not measured on the V100s.
- **DeepSeek-V4.1: a bounded KV image keeps the most recently used conversations.** With `--kv-persist-max-bytes`
  below the host tier, the shutdown image keeps whole chains first, then live before stale, each most recently used
  first (the longest point's last use; a preamble other conversations share does not count), instead of the most
  valuable. Each entry records `last_use_ms`, so the order survives restarts; images without it still restore (their
  entries order by value until used), and earlier builds ignore it. A malformed value discards the image before the
  restore vote. Gemma 4 and Flash Next keep their order. From kered59's DeepSeek production (PR #86).
- **DeepSeek-V4.1 reads the upstream llama.cpp `deepseek41` GGUF layout** (ggml-org/llama.cpp#31086), such as the
  AtomicChat Flash 1214 GSQ-RCO builds: the Engram table inside the backbone, its hash constants from metadata, the
  folded F32 Engram gate (bit-identical to the BF16 q x k product) and 2-D `attn_output_a`. `engram_file` then names
  one of the backbone's own shards; only IQ4_NL Engram tables are read. Contributed by kered59 (in their DeepSeek
  production on eight V100s); checked here on CPU fixtures and the real 1214 headers.
- **Gemma 4 on eight V100s takes three more DeepSeek V4.1 scheduling changes: decode tail +3.6%, prefill +0.8%,
  replies unchanged.** Run-ahead decode rounds: when the round in flight can only continue unchanged (the same greedy or
  device-sampled streams, none near its token limit, no prompt finishing), the next round is staged on the GPUs from
  its outputs (DFlash acceptance included) and launched before the leading rank waits for the current one, so the
  GPUs no longer idle while it decides and stages (part of DeepSeek V4.1's 7-8% decode gain); the leading rank checks
  every such round against its own decision and stops the server rather than serve a different reply. While a prompt
  fills long and two or more requests are admitted, drafting requests decode serially, leaving the prompt more of the
  decode gap (`PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH`, 1-32, overrides the width; `/stats` `dflash`
  reports it and `bypass_rounds`). The DFlash-versus-serial choice at six or more requests now compares each round's
  own GPU time rather than host time that included a prompt group queued ahead of it. P2H (8x V100 TP8,
  `--parallel 32`, image of c72119be against c7a029e8, 10-cell greedy matrix C1/8/16/24/32 x 4K/16K, 512 tokens,
  2+2 sessions A B B A): aggregate decode tail +3.6% (1.015-1.057), decode median +2.6%, prefill +0.8%
  (1.002-1.015), C1 decode +2.1-2.4%, no cell regressed; a 16K newcomer with 7 requests decoding: TTFT 3.96 -> 3.67
  s, gap p99 137.2 -> 132.3 ms; replies identical (26 probes, 16 token digests).

- **Gemma 4 on eight V100s cuts a prompt's layer groups from DeepSeek V4.1's two-anchor cost model, so a full chunk
  after short prompts is no longer split into needlessly many groups, and the cost anchor from startup is no longer
  the process's first forward.** With streams decoding, a chunk's layer groups were cut from the latest chunk's
  per-row cost scaled by the rows; after a short resumed suffix (whose time is mostly fixed per layer) a full chunk
  looked several times its cost. The groups now come from a small and a large measured chunk (the startup warm-up
  first; `providerone.cuda.geometry.UnitCosts`, moved there from DeepSeek V4.1 unchanged), and a tail of at most 16
  rows is always one group. Live on 8x V100 (TP8, 2 streams decoding, against image 05cfd715): after a burst of
  29-118-row prompts the next 1,024-row chunk ran in 2 groups instead of 5; time to first token and prefill were equal
  or better (32K prompt: 7.58 s against 7.84 s), decode gap p99 at most 150 ms, replies identical. That run also
  showed the first long prompt after startup cut into 29 groups, one per layer: the startup anchor was timed on the
  process's first prompt forward, inflated by first-use costs. Startup now times it on a second 1,024-row forward
  (as DeepSeek V4.1 already did); the measured prompt transient is still the first forward's. L19 (8x V100 TP8, image of
  f729c3b5 against b1be3bbb): no measurable startup cost (rank-0 load 51.2/51.6 s against 52.1/51.4 s, KV budget
  unchanged); the first 34K prompt after startup ran its first 1,024-row chunk in 2 groups (base 15, L18 29), TTFT 8.27
  s against 8.38 s, gap p99 150.6 ms against 154.3 ms, replies identical.

- **Gemma 4 on eight V100s no longer holds a decoding stream's tokens behind a finishing prompt's last layer group,
  and reports DeepSeek V4.1's capacity and timing readings.** A prompt's last chunk is now read in the next round,
  after that round's tokens are delivered (DeepSeek V4.1 did this first; it removed ~275 ms gaps there): the GPU runs
  the same work in the same order, so replies are unchanged. Chunk timings that were still running when the next
  chunk was planned (every chunk under load) are now kept and read later instead of dropped, so layer groups follow
  the current prompt cost. Replies carry `usage.kv` and the `fill_wait_s` / `prefill_wall_s` / `first_token_s` /
  `prefill_device_s` breakdown; `/stats` reports the KV pool in tokens, `memory_waits`,
  `kv.memory.device_free_min_bytes` and a `dflash` block (rounds and accepted drafts by batch width). `kv.active_bytes`,
  `usage_ratio` and `free_tokens_estimate` now count snapshots kept on a live request's slot as reserved. DeepSeek
  V4.1's readings come from the same code and are unchanged apart from `kv.context_tokens` (next entry). Tested on
  CPU only: the decode-gap effect on the V100s is not measured yet.
- **`/stats` `kv.context_tokens` on DeepSeek V4.1 and Gemma 4 (eight V100s) now counts the live requests' reply
  tokens, as documented.** It summed only their computed prompt rows, so a decoding request's reply was missing;
  it now adds the tokens each has taken (each reply's `usage.kv.context_tokens` already counted them).
- **Gemma 4 on eight V100s keeps its retained conversations across a graceful restart with `--kv-persist-dir DIR`
  (`--kv-persist-max-bytes` bounds it), as DeepSeek V4.1 does.** At shutdown every kept chain is spilled into the host
  tier and each GPU's tier (full-attention rows, ring snapshots, DFlash drafter state, exact-end logits, reply ends) is
  written to DIR; the next startup restores it before the first request, and a returning conversation resumes from
  host RAM exactly as it would have before the restart. The image restores only under the same checkpoint and drafter
  files, `--drafter-bits`, `--kv-dtype`, `--prefill-rows`, `--context` and cache geometry; anything else discards it.
  Both models share one implementation; DeepSeek V4.1's image files are byte-for-byte what the previous build wrote
  and existing images restore unchanged. A server now holds `DIR/.lock`, so a second server pointed at the same
  directory fails at startup instead of deleting the first one's image. The Gemma compose file now waits 203 s on
  stop (Docker's 10 s default cut even the 45 s drain). Tested on CPU only: the V100 restart and its persist and
  restore times are not measured yet.
- **Gemma 4 on eight V100s takes three more DeepSeek V4.1 changes; replies are unchanged by construction.** The
  allocator uses growable segments, so small persistent tensors no longer strand device memory outside the KV
  budget. A teacher-forced score projects the head and scores its rows 256 at a time (bitwise the same scores), so
  its logits scratch is 32 MiB per GPU instead of 128 MiB at the default prompt chunk. From 3 decode rows, the dense
  MLP runs on a second stream beside the router and routed experts. On Gemma 4 26B-A4B TP8 (2026-12-09) the KV budget rose
  from 22.81 to 22.95 GiB per GPU, startup round calibration ran 3-6% faster from 3 rows (one calibration, not an
  A B B A), scores and greedy replies matched the previous build exactly, and the worst case kept 1,097 MiB free. Gemma's V100 deployment notes now compact host memory once before each start, as DeepSeek V4.1's do.
- **Fixed: DeepSeek V4.1 could resume a later request from another conversation's freed KV pages.** When two or more requests finished in the same decode round under KV pressure or at the kept-point cap,
  keeping the first one's reply end could evict the second one's not-yet-retired slot; the second reply end was then
  kept over released pages and a later request resuming it read stale rows. Requests that finish together are now
  never evicted for each other until each is retired.
- **Gemma 4 on eight V100s ports DeepSeek V4.1's serving fixes; prompts, prefix keys and replies are unchanged.**
  A chat that follows its own `/v1/tokenize` reuses the counted ids: this now holds for every Jinja chat template
  that reads neither the clock nor Jinja's randomness, not only DeepSeek V4.1's encoder. The reuse key now keeps
  dictionary key order, because a template can render the same content differently in another order. Gemma prompts
  are validated and hashed on the HTTP thread, as one compact array and tuple, so admission computes neither. Kept
  prefix states hold compact ids instead of lists. Thinking-budget and required-call continuations no longer keep
  prefix states of their own (`cache_prompt`). The per-stream `/stats` `load.stream_tokens` and `/metrics`
  `kv_cache_usage_ratio` count prompt plus reply again on DeepSeek V4.1 (they counted only the reply).
- **DeepSeek V4.1 drafts through 12 concurrent requests** (superseded by the rows by confidence above)**.** The DSpark
  depth table became `5,4,4,3,3,3,3,3,2,2,3,3`
  (was `5,3,3,3,2,3,3,3`, ordinary from 9 requests). In steady concurrent decode, drafting at 9-12 requests ran
  8-29% faster than decoding ordinarily. From 13 requests rounds still decode ordinarily. The table was deployed
  before its 12-cell matrix validation finished; draft graphs for 12 widths use part of the KV pool.
- **DeepSeek V4.1 KV pool +5.4% at ETP4, +2.8% at ETP2: the prompt reserve is set per ETP degree (ETP4 1,824 MiB,
  ETP2 1,984 MiB, ETP1 2,208 MiB).** The worst case's largest transient was the private teacher-forced score
  (`PROVIDERONE_PRIVATE_SCORE`); it now scores 2,048 rows at a time with bitwise-identical results. The worst case at
  the new reserves left at least 996 / 1,032 / 1,016 MiB free on every GPU. KV pages: ETP4 144,127 (was 136,725),
  ETP2 158,776 (was 154,458), ETP1 unchanged. Serving outputs are identical.
- **DeepSeek V4.1 KV pool +1.1-1.4%: the prompt reserve is 2,208 MiB per GPU (was 2.25 GiB).** Prompt Engram rows
  now use the lattice prefill workspace instead of their own 96 MiB buffer. The same worst case left at least 953 MiB
  free on every GPU. KV pages: ETP4 136,725 (was 134,874), ETP2 154,458, ETP1 166,023. Outputs are identical. The
  expert router picks each expert with one packed max (bitwise equal, 10.05 instead of 11.36 us per call in serving).
- **DeepSeek V4.1 KV pool +10-12%: the prompt reserve is 2.25 GiB per GPU (was 3 GiB).** Prompt transients now
  peak at 1.4-2.0 GiB in the worst case (cold 1M prompts, decoders, vision, resume and a 131K score). At the
  new reserve that worst case left at least 833 MiB free on every GPU at ETP4, ETP2 and ETP1. KV pages: ETP4 134,874 (was
  120,071), ETP2 152,608, ETP1 164,173. The 128K H64 text profile keeps 2.5 GiB.
- **DeepSeek V4.1 decode and prefill are faster, with identical outputs.** Decode sums skip their FP16/FP32 round
  trips (decode time per round -0.5% in every cell), and IQ1_M gate|up uses a faster tiling at 8,192 prompt rows
  (prefill +0.4-0.8%). The 12-cell 8K matrix gave aggregate decode +0.5% and prefill +0.8%, with no regressed cell.
- **DeepSeek V4.1 prompt wo_b keeps its FP32 partial** (more accurate against FP64; aggregate decode +0.6%, prefill
  +0.5%; long-context quality equivalent). The 40 MiB prompt restore chunk now borrows the lattice workspace (+771 KV pages).
- **DeepSeek V4.1 rank 0 holds the GIL and pauses for garbage collection less per long prompt.** A chat prompt is
  encoded once as a compact array that the engine validates and hashes directly (600K tokens: ~34 ms -> ~2 ms of
  validation), and the prefix index no longer keeps the token lists of the last eight prompts alive after their
  requests end (every full collection walked them: ~30 ms with 600K-token prompts, now ~1 ms). A chat prompt in
  flight is one immutable tuple from the server to the scheduler's stream, never copied and never walked by the
  collector (three 600K-token lists cost ~4 ms each in every young collection that reached them). The Gemma 4 SM70
  lane releases its finished prompts the same way. Prompts, prefix keys and errors are unchanged.
- **DeepSeek V4.1 DSpark drafting defaults are the deployed settings.** `--draft-method dspark` (the stream-count
  schedule, `--mtp-drafts 5` or omitted) now drafts through eight concurrent requests by default at every ETP
  degree: depths `5,3,3,3,2,3,3,3`, ordinary rounds from 9 admitted requests, and from 2 while a prompt fills long.
  Production no longer needs `PROVIDERONE_DS41_EXPERIMENT_DRAFT_DEPTHS`, `..._DRAFT_BYPASS_WIDTH` or
  `..._DRAFT_FILL_BYPASS_WIDTH`. Each one is now an optional override of its own value, read once at startup. Setting
  them to those values behaves exactly as the defaults do. Rank 0's startup line prints the effective depths and
  widths. `--dspark-fixed-depth` keeps its former bucket (table `5,4,3,2,1`) and runs without a bypass width.
  Superseded by the rows by confidence above. See [the recipe](docs/recipes/deepseek-v41-v100.md#experimental-dspark-at-native-context).
- **CUDA small all-gathers no longer hang forever on a missing peer.** A small-gather or row all-reduce wait
  (`P1_SMALL_GATHER_BYTES`; DeepSeek V4.1 enables it by default) that sees nothing from a peer for an hour prints
  which rank it awaited and fails the device context (as a device assert), so the cohort fails instead of hanging.
  Arrived data never reaches the check.
- **DeepSeek V4.1 `/stats` capacity fields say what they measure.** `kv.memory.startup_spare_bytes` is now read
  after the DSpark verify capture (it was read before it, overstating the room by its ~0.6 GiB), counts only memory
  a prompt forward can take (not CUDA graph pools' free blocks), and is the smallest over the ranks.
  `device_free_min_bytes` is documented as rank 0's. See [the API](docs/api.md).
- **DeepSeek V4.1 builds its native extensions about 4x faster on a first start.** The six extensions its startup
  builds in parallel took 57 s instead of 224 s on 16 CPUs (one after another: 175 s instead of 715 s). The lane's
  other extensions, such as the prompt RoPE and router-gate kernels, still build one at a time when startup first
  uses them, and are not in those times. The kernel sources no longer include the Torch headers, so a kernel edit
  recompiles in 2-17 s (decode-MoE kernels 53 s) instead of 85-165 s. A new image built from unchanged sources reuses
  every build (`small_gather` used to recompile for about 104 s on every image).
- **DeepSeek V4.1 no longer stalls every stream for Python garbage collection.** Production rank 0 logged 1.55-1.78 s
  collection pauses. Retained token ids are now compact arrays, and each serving rank freezes its startup heap. Under
  long-context agent replays, the longest pause was 14 ms. `/stats` `gc` and `/metrics` report collections and slow
  pauses (see [the API](docs/api.md#statistics)).
- **DeepSeek V4.1 serving waste removed** (8x V100, each fix checked against the deployed build with replies
  unchanged unless noted):
  - Prompt rendering is linear instead of quadratic, and serving ranks use a 0.5 ms GIL switch interval. While two
    clients counted a 285K-token conversation, other streams' decode rounds took 23-25 ms instead of 61-66 ms.
  - The first `top_p < 1` request no longer compiles a sampler (time to first token 1.48 -> 0.15 s), and the first
    `json_object` request no longer builds its grammar (1.98 -> 0.14 s).
  - A chat right after its own `/v1/tokenize` reuses the counted ids (`/stats` `prompt_reuse`), and prompt hashing
    left the scheduler thread (lookup p99 9.2 -> 0.54 ms).
  - A thinking prompt without tools keeps a point one token before its end, so its next turn resumes there: turn 2
    cached 20,311 instead of 16,384 tokens (time to first token 1.12 -> 0.15 s). The extra split changes those
    prompts' chunk boundaries, so their replies can differ by rounding.
  - Continuations after a thinking budget or a non-strict required tool call resume the kept prefix and draft,
    instead of a cold, undrafted prefill (prefill 7.39 -> 3.83 s; a repeat 0.15 s).
  - Image prompts use the server's segment cache (first image request 1.28 -> 0.067 s), count-only image requests
    skip resizing, and streamed tool-call replies are read incrementally (a 14.6K-token argument cost 0.34 s of
    HTTP-thread time instead of 2.83 s).
  - A host-tier spill orders its evictions once: the worst spill fell from 756 to 6.7 ms with the same victims.
  - Session pin caps drop the least valuable pin instead of the oldest, and host-only pins have their own cap
    (`--prefix-pin-fraction` of the host tier).
- **A DeepSeek V4.1 expert rebalance no longer waits for every running request to finish.** The server fences at a
  round boundary, applies the new placement and resumes the live requests: admissions waited 0.1-2.2 s when the
  graphs could be kept and 9.5-11 s with a recapture, instead of 126 s in one production rebalance.
- **DeepSeek V4.1 KV images (`--kv-persist-dir`) write and restore faster and survive an interrupted write.** Format
  2 checksums 64 MiB pieces on four threads per rank, uses direct IO and a no-copy-on-write directory on btrfs, pins
  host memory beside the reads, and stores token ids in binary. On 8x V100, a persist took 38.8 s instead of 75.8 s,
  and the first production restore 37.8 s instead of 77 s. Format-1 images still restore. The previous image stays
  until a newer one is published, and `tools/launch_cuda_tp.py` logs the shutdown grace and the `docker stop -t` it
  needs (305 s for a 16 GiB/rank tier).
- **The DeepSeek V4.1 host prefix tier pins all of its memory at startup.** Serving used to pin each growth step
  inline, which froze every stream for 2.5-44 s when eight ranks pinned 1 GiB each. Pinning 2 GiB/rank at startup
  took 6.1 s, and a restart that restores a KV image pins nothing more. The sampled C6 cell's first token came after
  1.8-1.9 s instead of 3.7-7.3 s, with the 12-cell matrix unchanged.
- **DeepSeek V4.1 prompts fill about 6% faster on eight V100s** at ETP4, ETP2 and ETP1. The router gate and
  compressor run on tensor cores for prompt rows, with FP64 chunk sums that are closer to the exact result than the
  former FP32 sgemm. The H64 RoPE chains are native kernels, and the allocator uses growable segments. KV pages rose
  1.0-1.4% and decode rounds took 0.3-3.1% less time; teacher-forced quality and draft acceptance were unchanged. See
  the
  [recipe](docs/records/deepseek-v41-v100-diary.md#serving-results-prefill2-native-prompt-rope-and-growable-allocator-segments-2026-12-06).
- **DeepSeek V4.1 fits 5.7% more KV pages on eight V100s.** Prefill routed experts decode the GGUF rows inside the
  lattice GEMMs instead of transcoding them for every forward, bit-identically (+3.1% KV pages, agent-turn time to
  first token 8-10% lower). DSpark's draft attention banks stay FP16 on a tensor-core GEMM (+2.5% KV pages,
  aggregate decode +0.6%, greedy outputs identical). Against FP64 that GEMM has 11% lower mean and 35% lower maximum
  error over all banks, but it is up to 8% worse in 6 of the 15 bank and row-count cells.
- **DeepSeek V4.1 decodes 1-2% faster on eight V100s** with bit-identical outputs. The decode index kernels keep
  more SMs busy (+1.1% aggregate decode at ETP4), and attention layers launch fewer kernels with a rank-local index
  top-k (rounds 1-2% faster at C1, C2 and C8, and 1.0-1.2% faster on 40K-175K agent sessions).
- **DeepSeek V4.1 on eight V100s drafts through eight concurrent requests** and fuses its draft acceptance and
  sampling. Decode is 2.1% faster at ETP4, at 4.3% fewer KV pages. See the
  [recipe](docs/records/deepseek-v41-v100-diary.md#drafting-through-c8-and-decode-overlap-2026-12-05).

- **DeepSeek V4.1 W8 on eight V100s.** The verified 16-lane profile uses ordinary
  decode run-ahead at an admitted width of eight or more and adaptive DSpark at narrower
  loads. See the [recipe](docs/records/deepseek-v41-v100-diary.md#verified-16-lane-w8-profile)
  for its fixed workload, quality comparison, and capacity.


### Gemma 4

- **Gemma 4: a new chat template, `deploy/gb10/gemma4-chat-template-providerone-20261218.jinja`, for both lanes**
  (live-checked on 8x V100; not yet run on GB10). Tool declarations now spell out what Google's renderer wrote as an
  empty type: `$ref`/`$defs`, `allOf`, `anyOf`/`oneOf` (a null member becomes `nullable`), JSON type lists, `const`,
  enums of any type, `default`, `format`, `pattern`, numeric and length bounds, and free-form object values (no more
  fake property named `additionalProperties`); a schema without a root type keeps balanced braces. Over 500 generated
  schemas inside the subset Google's renderer wrote correctly the declarations are byte-identical to its own; empty
  descriptions and keys outside Gemini's subset (such as `title` inside `items`) are no longer written. Model text
  renders as written (no trim), and the server's non-streamed Gemma replies keep the text before their calls verbatim,
  as streaming already did, so an agent step's prompt repeats the previous reply exactly. With thinking off, every
  earlier model turn keeps the empty thought channel it was generated after, so a new user message extends the
  previous prompt instead of re-rendering the previous turn. `$ref` expansion is bounded per render (131,072
  characters), so a small schema of chained definitions cannot stall the server. Scans stop at their first match in
  the file itself (linear, no server rewrite). Live check on 8x V100 (greedy, production c202173f, 8 agent scenarios x
  2 thinking modes): a `$ref` argument that the old template made the model send as a string is now an object; prefix
  breaks within a turn 2 -> 0, with thinking off at new user messages 4 -> 0; all other task checks and long-history
  answers unchanged.
- **Gemma 4 on one GPU can store its full-attention KV as RotorQuant Q8 or Q4.** `--kv-dtype rotorquant8-norm` or
  `rotorquant-iso64-norm4` stores the CT NVFP4 26B-A4B target's five shared K=V layers as five RotorQuant groups per
  head and position (660 or 340 bytes against BF16's 1,028): the live full-attention KV at 262,144 tokens is 1.61 or
  0.83 GiB instead of 2.51 GiB, and the default prefix archive (three copies) shrinks with it. Decode and DFlash
  verification read the codes inside the attention kernel; prompts may decode them once per layer with
  `--prepare-global-prompt`. Output changes with these formats; BF16 stays the default and unchanged. CPU-tested
  (format accounting, archive copies, a float64 reference of the layout) and compiled for sm_121 without a GPU
  (Triton 3.9.0). GB10 (2026-12-10, image of f6a55496, production flags, `--prefix-cache-bytes 3257925632` = one full-context session): GPU tests 131 passed (bit identity across splits, launches, prepared prompts, rollback, graph replay; BF16 regression set unchanged); startup estimate 27.49 GiB (BF16 with the default three-copy archive: 37.53 GiB), so the deployment cap went from 40 to 30 GiB; single-request greedy decode, one run each, BF16 -> Q8: no context 78.5 -> 76.5 tok/s, 5K tokens 67.8 -> 64.8, 42K 55.7 -> 57.3-58.7, 169K 32.2 -> 37.3; cold 169K prefill 168.5 -> 123.6 s. The teacher-forced quality gate against BF16 (tools/quality_eval corpus-v2) and long-context recall are pending. Refused with Sparkulator, ModelOpt/MLX checkpoints and dense E2B.
- **GB10 Harness bridge reports the pinned Gemma 4 template fingerprint again.** Since the linear-scan rendering
  of the GB10 Gemma templates (render-equivalent `{% break %}` stops keyed by the template's SHA-256), the bridge
  compared the active compilation with the unrewritten file, found them different and withheld
  `chat_template_sha256` from `/v1/tokenize`, so Harness could not match its pin (thinking control and reasoning
  replay). It now compiles the source the way the server does and reports the file's own SHA-256, as before. Found
  by the GB10 cutover gate (2026-12-10, c202173f); production stayed on 77c7cf6f.
- **Gemma 4 on eight V100s verifies fewer DFlash rows at wide batches: decode +3.4%, replies unchanged.** A DFlash
  round over eight or more requests verifies at most 2 rows per request (one draft); narrower rounds keep
  `--draft-rows` (DeepSeek V4.1's per-width drafting depth). A 1-rep screen at `--parallel 32` found 2 rows 4-8%
  faster at 16K from C8 to C32 and 10% slower at C1, 4 rows slower from C8 up.
  `PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_ROWS="r1,r2,..."` (the rows of a batch bucket of 1, 2, ... requests, the last
  for every wider one, each 2 to `--draft-rows`) overrides the table; the startup log prints it, and `/stats` `dflash`
  `accepted_by_active` lists hold each width's own rows. G9D (2026-12-09, 8x V100 TP8, `--parallel 32`, image of
  fd854fca, the table against 3 rows at every width, 10-cell greedy matrix, 2+2 sessions A B B A): aggregate
  decode +3.4% (1.007-1.062), tail +2.8% (1.015-1.041), median +2.7% (1.016-1.038), prefill 0.998 (0.986-1.011);
  C32 16K decode +6.5%, median +8.2%; C1 rounds unchanged; no cell regressed; a C8 16K newcomer: TTFT 3.68 s both,
  gap p99 131.7 -> 130.5 ms; replies identical (24 probes, 16 token digests).
- **Flash Next on eight V100s keeps its retained conversations across a graceful restart with `--kv-persist-dir DIR`
  (`--kv-persist-max-bytes` bounds it), as Gemma 4 and DeepSeek V4.1 do.** At shutdown every kept prompt point is
  spilled into the host-RAM prefix tier and each GPU writes its share (history rows and indexer pools, MTP rows,
  recurrent and convolution state, PLE tails, compact-indexer tails, MTP tails and exact-repeat prompt ends) to DIR
  with the tier's table; the next startup restores it after the warmup and before the first request, and a returning
  conversation resumes from host RAM with the same bytes as before the restart. The image restores only under the
  same checkpoint and MTP companion files, KV format, `--prefill-rows`, history placement, layer geometry and
  arithmetic selections (SM70 profile, `--precision`, prompt FP8, execution preparation numerics), and each entry
  only into slots with its KV identity (KV codec, logical context, expert reduction, owned expert plan); anything
  else discards it. Supported where the tier is: unique TP8 GPU histories with MTP drafting, no retention policy, no
  vision, no serving or position profiles (other modes refuse the flag at startup). The shared image code now lets every
  rank read the tier's table (Flash Next's ranks each hold it); Gemma 4 and DeepSeek V4.1 images are unchanged.
  Tested on CPU only: the V100 restart and its persist and restore times are not measured yet.
- **Gemma 4 on eight V100s samples decode rows on the GPUs.** Sampled requests without grammar, penalties or log
  probabilities, including the model's default top-k 64 / top-p 0.95, no longer sample on the CPU after each round:
  each GPU works on its vocabulary slice and only small candidate packets are exchanged (plain serial rounds of up to
  16 rows, which already gather complete rows inside their graph, draw on the first GPU). DeepSeek V4.1's device
  sampler is now shared and also handles top-k up to 128 with the host sampler's exact rules. A seed gives the same
  reply as before except at a near tie where the GPU's last-bit log/exp differs from the CPU's (DeepSeek V4.1's
  existing contract). Speed on the V100s is not measured yet; top-k above 128, grammar and penalties (including
  `logit_bias`) keep the CPU sampler.
- **New Harness Gemma 4 templates render returned reasoning exactly as the model wrote it.**
  `deploy/gb10/gemma4-chat-template-harness-20261208.jinja` and `-20261208-t4.jinja` (T5) render an agent step's
  returned `reasoning_content` as `<|channel>thought\n` + reasoning + `<channel|>` instead of adding a newline before
  the close. With thinking on, a client that returns the reasoning now re-renders the previous step token for token,
  so on eight V100s the next step resumes after the previous reply instead of recomputing it. Prompts without
  returned reasoning are byte-identical to the -20261119 files. Not deployed yet: Harness pins template fingerprints.
- **Gemma 4 on eight V100s resumes a conversation's next turn where its re-rendered prompt still matches, not at
  the 1,024-token chunk boundary below it.** Each prompt now also keeps its reply-start boundary (before the
  generation prompt's `<|channel>thought` opener, which the templates do not render back), its exact end resumes
  prompts that continue it, and a tool-call step without reasoning keeps its reply's end, which the Harness
  templates render back in the agent's next step. Turns and agent steps re-prefill up to 1,023 fewer prompt tokens,
  and with thinking off an agent step also skips the previous reply. A request resumed at one of these points may
  differ from a cold prefill in the last bits (as on DeepSeek V4.1); one resumed at a chunk boundary or an exact
  repeat replies exactly as before. With thinking on and the current templates, returned reasoning renders
  differently from what the model wrote, so the previous reply is always recomputed. Each kept turn holds up to two more ring snapshots (about 30
  MB per GPU each, charged to the KV budget and evicted with the conversation), and kept points are capped at six
  per kept-conversation slot instead of four. TTFT gains on the V100s are not measured yet.
- **Gemma 4 streamed replies split reasoning from the answer, and hide calls, in time proportional to the new
  text.** A round whose new text holds no `<` after a settled read appends it (as DeepSeek V4.1 reads its calls);
  other rounds read the whole reply as before. Every round's reasoning, content and calls are identical
  (checked against the whole-text split over 10,000 generated token-by-token streams). For a synthetic
  20,000-token reply with code and quotes (CPU), the HTTP thread spends 0.6 s instead of 34 s with thinking on,
  and 0.8 s instead of 51 s with thinking off.
- **Gemma 4 chat prompts render in time linear in the message count.** Google's 4d7ae498 template and both Harness
  derivatives scanned from every message to the end of the conversation; for these exact files the scans now stop at
  their first match. The prompt text is identical (checked over a generated corpus). A 661-message tool session
  renders in 0.12 s instead of 0.93 s on the HTTP thread (CPU, server render), 201 messages in 35 ms instead of 106 ms.
- **Gemma 4 26B-A4B on eight V100s (`--tp 8`) serves concurrent requests.** `--parallel 1-32` shares batched
  decode rounds through the CUDA scheduler, sampled requests draft with DFlash, and prompt prefixes are reused
  automatically with replies equal to a cold prefill. A pinned host-RAM prefix tier is on by default (64 GiB across
  the ranks, at most a quarter of MemAvailable; `--prefix-host-bytes 0` disables). `--drafter-bits` defaults to 8
  (private INT8 W8A16 drafter copies), and the V100 Compose profile stores the full-attention KV as RotorQuant Q8
  (`--kv-dtype rotorquant8-norm`). See the [Gemma 4 recipe](docs/recipes/gemma-4.md#eight-v100s-tp8etp4).

### Flash Next and GLM

- **Flash Next's `--kv-persist-dir` image now restores on the production TP8 path, an exact repeat after a
  host-restored turn resumes at its prompt's end again (Flash Next, DeepSeek V4.1), and Gemma 4 refuses `--prefill-rows` above 1,024 at
  startup.** Every Flash Next slot on the unique TP8 path is bound to a coordinate activation, a namespace drawn
  fresh at each startup (with or without `--position-profile-manifest`); its State KV identity named it, so the first
  V100 restart discarded every image ("KV identity matches no slot"). No stored byte depends on that nonce: the image
  now stores the identity without it and a restore binds the slots' own, while everything the stored rows depend on
  (checkpoint, KV codec, numerics, position profile, logical context, expert reduction) is still compared, and an
  SM70 NVFP4 source's family manifest (its linear and expert kernel families) joins the compared numerics.
  `--position-profile-manifest` is no longer refused with the flag. In every lane with a host prefix tier (Flash
  Next, Gemma 4, DeepSeek V4.1), a next turn restored from host RAM at the previous prompt's reply-start boundary
  resumes that boundary in place, so the previous prompt's exact end stays in host RAM only; its exact repeat
  resumed 4 tokens early from VRAM (recomputing them) because the host point saved less than 64 tokens. An exact
  repeat whose end only the host tier holds is now restored from there on Flash Next and DeepSeek V4.1 (no prompt
  row, the end's logits), as a VRAM fork would have kept it (V100, after a restart: DeepSeek V4.1 0.054 s from host
  RAM, 0.761 s cold; Flash Next's F1 check passes). Gemma 4 keeps resuming the VRAM point: its restore copies the
  conversation's full-cache rows (402 MiB/rank at 29.5K tokens), and with 8 streams decoding that exact repeat took
  0.107 s TTFT and stalled decode 69 ms from host RAM against 0.061 s and 22 ms from the VRAM reply-start point (4 rows
  recomputed, the same reply). Gemma 4 on eight V100s accepted `--prefill-rows` up to 4,096 but its native prompt kernels
  take at most 1,024 rows, so 2,048 crashed the first prompt forward after loading; option checking and the engine
  now refuse it naming the limit (one definition, compiled into the kernel's guard: the Gemma 4 SM70 extension
  rebuilds once). CPU-tested; the V100 reruns are pending.

- **GLM-5.3-Flash always attends on the latent cache; `P1_GLM_LATENT` is gone.** The per-head key and value path
  (`P1_GLM_LATENT=0`, kept for A/B against 0.3.6) is removed with its kernels; the setting is no longer read, and
  the latent path, the default since it shipped, is unchanged. The engine no longer loads the unused per-head
  `kv_b` copies or allocates their key buffers.
- **Flash Next on eight V100s keeps evicted prompt points in host RAM by default** (`--prefix-host-bytes`, 64 GiB
  across the ranks, at most a quarter of MemAvailable; `0` disables), restored bit-identically on a later hit.
- **`--prefill-rows N`** sets the prompt-piece rows of Flash Next on CUDA (256-16,384, overrides
  `PROVIDERONE_PREFILL_ROWS`; default 1,024 on V100) and the prompt-chunk rows of Gemma 4 `--tp 8` (a multiple of 256
  up to 4,096, default 1,024).

### All servers and the API

- **Embedding and reranking finish sooner, most of all beside replies and while documents are indexed.** A request with several inputs takes fewer
  passes: 12% less GPU time over 39 request sizes, eight documents reranked beside two replies in 31 ms instead of 58. A
  search or a small rerank request overtakes a long list of documents: 59 ms instead of 97 for a search beside two replies and constant
  indexing. Indexing itself no longer slows down until the next start after one slow moment: 2.0 lists a second beside two replies instead of 1.6.
  Lists of longer texts are tokenized in one go and run in better filled batches: 100 texts of 1,000 characters beside two replies take
  0.6 s instead of 0.9, twenty long documents to rerank 0.35 s instead of 0.48. While indexing runs a reply's round is up to 3% longer,
  but the same documents are done 25% sooner, and the replies get 4% more rounds in that time. [How it works](docs/recipes/embedding-and-reranking.md)
- **Too long inputs of the embedding model and the reranker are refused like too long prompts.** The error of `/v1/embeddings` and
  `/v1/rerank` names the input and its number of tokens and has the code `context_length_exceeded`, so a client can split the text. The
  startup line about filled-in settings names only the ones it changed. [API](docs/api.md)
- **`/v1/responses`: `include: ["reasoning.encrypted_content"]` is accepted.** opencode sends it with every request and got HTTP 400. The
  reasoning comes as text already, so nothing is added; every other `include` value is still refused. `usage.input_tokens_details` also
  has `cache_write_tokens`, the prompt tokens that were not read from the prefix cache.
- **`/v1/messages` answers again on CUDA servers.** Every generation through the Anthropic Messages API returned HTTP 500 since
  2026-11-11: it read a field only Responses replies have. [Messages API](docs/api.md)
- **Thinking loop guard (`--thinking-loop-guard`, request `thinking_loop_guard`).** Off by default. While a CUDA chat
  reply is inside its thought, the server reads the thought a line at a time (a line of 64 tokens or more, such as
  unbroken text, in chunks cut at content-defined anchors, so a loop without newlines repeats whole chunks with its
  own period) and, once it repeats itself inside a 1,024-line window (one line 5 times, two lines 4 times or three
  lines 3 times: a looped block of up to 510 lines closes at its third copy), closes the thought exactly as a thinking
  budget does, so the reply goes on to its answer. A reply it cut carries `providerone.thinking_loop` (`closed`,
  `rule`, `at`); the server logs one line per close; `/stats` `thinking_loop_guard` and Prometheus
  `thinking_loop_guard_enabled` and `thinking_loop_closes_total{rule}` count them. For Gemma 4 26B-A4B, which can loop
  in its thought for 100K tokens or more; thresholds calibrated offline on recorded Gemma 4 roleplay thoughts only (no
  ordinary thought cut, every recorded loop caught). CPU-tested; coding and maths calibration and GPU runs pending.
- **Length-bounded strings no longer stall structured replies.** In strict tools (JSON values, and the raw values of
  the XML and DeepSeek-V4.1 markup) and strict `response_format` schemas, the server now counts the characters of a
  string with `minLength` or `maxLength` itself instead of writing the count into the grammar. There, xgrammar had to
  check nearly the whole vocabulary for every token, and every other request waited: on one CPU core with
  DeepSeek-V4.1's 129,280 tokens a token mask took about 0.4 s inside such a JSON string and 16 s inside such a DSML
  value; now the median is 0.03-0.2 ms and the slowest, near a bound, 5 ms. The strings admitted are the same: masks
  were compared with the counting grammar's on 260,000 random states. (That grammar's own cached masks left out a few
  legal tokens; they are now offered.) A string that another `anyOf` branch can read with other bounds, or with none, is
  still counted in the grammar; so are string-or-null raw XML values, Gemma 4's strings, and all strings beside a
  `pattern` that can run past its closing quote ([length bounds](docs/api.md#strict-function-tools)).
- **Prompt groups beside decoding: one slow layer no longer splits the rest.** A layer whose own time exceeds the
  decode-gap target now runs as its own group; before, it pushed the planner toward a decode round after every layer
  (DeepSeek-V4.1 past about 250K tokens of context: about 75 groups per chunk instead of 10 to 16), so a long prompt
  beside live streams ran far slower than the 160 ms gap intends. Its share of the serving gains below was not measured
  on its own.
- **Image time limits cover URL fetching only; DeepSeek-V4.1 bounds decode work by source pixels.** The 30 s
  request limit counted decode time, so a conversation whose history held enough images for the server's CPU at
  that moment was refused, and kept being refused on every later turn. Fetching image URLs keeps its 10 s per image
  and 30 s per request; decoding is bounded by the byte and pixel limits. DeepSeek-V4.1, which admits image history
  by context instead of by count, now bounds a request's decode work by 1 Gi source pixels across its images (about
  39 s at the worst measured rate, 8,192 x 8,192 lossless WebP, on the 8x V100 host's CPU), checked from each
  image's header before it is decoded. The time-limit
  change is from kered59's DeepSeek production (PR #86); video and audio still count decode time.
- **`/v1/tokenize` capabilities advertise `reasoning_effort_aliases`:** each canonical effort the renderer does not
  name, with the named level it renders as (Qwen3.8: `high`/`max` -> `xhigh`, `minimal` -> `low`), on both the CUDA
  server and the GB10 Harness bridge. Harness no longer keeps its own per-template alias table.
- **Chat templates render faster.** Every template literal used to be rebuilt as a trusted origin string on each
  evaluation; each is now built once per compiled template. Gemma 4's -20261208-t4 template renders 25 agent tools in
  6.7 ms instead of 9.4 ms (a 62-message tool session: 15.0 instead of 20.0 ms); all templates benefit.
- **The CUDA reply's `providerone` block decomposes time to first token** (`stats_version` 3): `admit_s` (prefix
  lookup and cache restores, now outside `queue_s`), `deliver_s`, and on DeepSeek V4.1 `fill_wait_s`,
  `prefill_wall_s`, `first_token_s` and `prefill_device_s` (GPU time of the prompt's chunks). `decode_s`, and so
  `decode_tps` and the `done` line's `tok/s`, now start after the first token is taken. The `done` line logs the
  parts, and `/metrics` adds `request_prepare_time_seconds`. See [the API](docs/api.md#responses).
- **CUDA request counters count what was delivered.** A reply whose final write the client cut is an `abort`, a
  failure after the reply was made is an `error`, shutdown drain-deadline aborts are no longer client
  disconnections, a request cancelled while its prompt filled no longer adds the host's uptime to decode time, and
  prefix-cache lookups and tier hits count once per admitted request.
- **CUDA request errors:** JSON nested past 10,000 levels is HTTP 400 on every route, and a failure of the server's
  own while preparing or counting a prompt is HTTP 500 (`server_error`) instead of 400. `max_tokens` and
  `max_completion_tokens` keep their contract: absent, `null` or 0 means the server default (`--max-tokens`), and a
  negative value is 1.

- **Sampled requests without `seed` draw a fresh random seed,** as with OpenAI's API, so retries sample
  independently. A request that sends `seed` is unchanged and reproducible. Prompt-derived seeds and
  `PROVIDERONE_SEED_SALT` are gone ([request fields](docs/api.md#request-fields)).
- **ProviderOne serves on Linux with NVIDIA CUDA.** This removes the Apple Silicon inference engine, its memory planner,
  and per-user LaunchAgent management. CUDA still reads supported MLX-formatted checkpoints, and
  `providerone tui --url` still monitors remote endpoints.
- **Replies wait about 160 ms (was 175 ms) while another request's prompt fills** on every lane that splits prompt
  passes into layer groups (DeepSeek V4.1, Gemma 4 `--tp 8`, Flash Next tensor-parallel). There is still no setting.
- **CPython 3.15.2.** The Linux runtime requires Python 3.15.
- **Replies keep decoding while prompts fill** on Flash Next tensor-parallel targets and Gemma 4 `--tp 8`: a prompt
  pass runs in automatic layer groups with a decode round after each, so a reply waits about 175 ms (160 ms from
  2026-12-05) instead of the whole pass. Prompt arithmetic and replies are unchanged; there is no setting.

### Development

- **Documentation in order.** `docs/` holds the guides, [`docs/components`](docs/components/README.md) the contracts of single parts, and
  [`docs/records`](docs/records/README.md) the dated evidence. Recipes and deployment guides describe the present; their histories are records.
- **Developer documentation.** The [developer guide](docs/development/README.md) leads to an architecture guide, the rewritten
  [testing methodology](docs/testing-methodology.md) with every limit and command, a record of what was tried and why it failed
  (since the 1214 checkpoint and before), performance engineering on V100, open work, and the release steps. The README is shorter; its
  measurement history moved to [performance and status history](docs/records/performance-history.md).
- **Tools for the checks.** [`tools/ds41_checks`](tools/ds41_checks/README.md) and `tools/quality_eval/forced_decode.py` with their public
  texts, and [`deploy/v100/ds41`](deploy/v100/ds41/README.md) to build, start and replace a DeepSeek-V4.1 server on eight V100s with the settings in use.
- **Benchmark tools score what changed.** `tools/matrix_benchmark.py` compare marks cells whose outputs changed
  between arms and keeps their decode out of the verdict, and reports `decode_tail_tps`, the decode rate after the
  prompts filled, beside the cohort output rate. `tools/agent_replay.py` compare refuses runs with errors or unequal
  workloads, and the quality compare adds a cluster-robust interval. See
  [benchmarking](docs/benchmarking.md#metrics).
- **Removed never-adopted experiments.** `P1_GEMMA_WIDE_ROWS` (Gemma 4 `--tp 8` tensor-core decode for wide
  batches, off by default) and the private Flash Next V100 switches `PROVIDERONE_PRIVATE_SM70_MOE_PARTIAL` and
  `PROVIDERONE_PRIVATE_SM70_EMPTY_PREFIX` are gone. Flash Next's `/v1/runtime` drops the history-degree migration
  fields (`migration`, `applied_migration`, `deferred_migration`; per slot `pending_attention_degree`,
  `migration_blocked_reason`, `migration_bytes`) and the capacity ledger's `migration_overlap_limit`, which never
  changed in serving; an `attention_degree` update is refused as an unknown setting.
  Its per-slot `ownership_generation` (always 0 since migration was removed) is gone too; `slot_generation` remains.

## 0.6.6 (6 Oct 2026)

- **`--name-priority ID=background` on the CUDA server.** A request that names that served id (`--name` or an
  `--alias`) and sends no `priority` of its own is served as `priority: "background"`, so it yields to foreground
  requests. A request's own `priority` always wins. This suits clients that can choose a model id but cannot add a
  field to the request, such as batch extractors. On one DGX Spark, a foreground request behind four background ones
  got its first token in 0.2 s instead of 21 s, with replies unchanged (#445). Thanks to @philip-pentatonic.

## 0.6.5 (3 Oct 2026)

- **Qwen3.6-35B-A3B drafts with its own MTP layer on Macs,** as on CUDA. Chains of up to four drafts are verified in
  the lane rounds, alone or with other streams, and each round's depth comes from the Mac's measured costs, with plain
  rounds where drafts do not pay. Replies equal `"draft": false`. On an M3 Ultra it decodes 1.5-2.1x `--no-drafts` on
  short prompts, thinking on or off, and 1.3x at a 28,400-token prompt with the same time to first token: 1.5-1.7x
  mlx-vlm 0.7.4 with its MTP drafter. DFlash v1 stays available with `--drafter z-lab/Qwen3.6-35B-A3B-DFlash`.
- **Nemotron on CUDA drafts as deep as its rows pay for.** The MTP head drafts up to 15 levels, one CUDA graph each,
  and a chain stops where the next verify row would cost more time than its draft is expected to save. Window and
  level costs are measured at startup on each GPU. Against 0.6.4's default this decodes about 6% faster on one DGX
  Spark and on two, and 7% faster on an RTX PRO 6000, with replies equal to `"draft": false`. `--mtp-confidence` sets
  a fixed floor instead.
- **Nemotron verify windows on M5 Macs read each routed expert once from two rows** (eight before). One stream decodes
  1-3% faster at three to five lanes, with the same tokens.
- **API keys on both servers:** `--api-key` (repeatable), `--api-key-file` (one key, or `label: key`, a line; reread on
  `SIGHUP`) or `PROVIDERONE_API_KEY`. Requests send `Authorization: Bearer` or `x-api-key`. `/health` stays open;
  `/metrics` needs a key unless `--metrics-open`.
- **Thinking stays the chat template's default, and the server says so:** one startup line names `--no-thinking`, and
  a reply that reaches `max_tokens` before it leaves its think block (empty `content`, all `reasoning_content`) gets a
  warning line.
- The test suite collects on Macs that have PyTorch but not Triton.

## 0.6.4 (3 Oct 2026)

- **Flash Next on two DGX Sparks serves concurrent requests.** `--parallel N` with two CUDA ranks runs every stream
  in shared lane rounds, and drafted replies still equal one-token decoding (#141, #180, #219, closes #123). The two
  ranks now share one communicator interface, so a faster transport can plug in without touching the engines.
  Thanks to @BHCC2025, @jschmied, @plotarmordev and @jayleaton.
- **Startup memory on Macs:** prompt chunks are probed smallest first, and a larger probe runs only when its worst
  case fits the memory budget (#271). Thanks to @boxabirds for the report.
- **`providerone plan`** prints the model and context budget before any weights load (#281), and both `/metrics`
  routes report the process memory footprint (#277). Thanks to @akol1.
- Flash Next on CUDA builds its extensions before loading weights (#202) and gathers prompt n-gram rows before
  waiting on earlier copies (#201). Thanks to @mcclanahanaman.
- Flash Next on CUDA rereads EXL3 n-gram tables after warm-up and pins their page runs (#254). Thanks to
  @grearjake-star.
- `--decode-share` takes effect on Flash Next CUDA: shared prompt rows are sized from completed stand-alone passes
  (#248, closes #230). Thanks to @simon-lin88.
- CUDA tree attention folds its partial sums in fp32 groups. Precision is unchanged, but long replies can differ
  from 0.6.3 in the last bits (#268). Thanks to @Arminova.
- Flash Next on CUDA refuses cards below sm_120 at startup, before loading weights, and its CUDA tests skip there
  (#261). Thanks to @mcclanahanaman for the report.
- `docs/recipes/README.md` lists the minimum card and Mac memory for each family (#139). Thanks to @tomByrer for
  asking.
- Benchmark helpers fail early on Python below 3.11 (#276). Thanks to @akol1.
- Tests collect without the optional MLX or terminal-interface dependencies (#288), and the docs say `--alias`
  works on the CUDA server too (#289). Thanks to @plotarmordev.

## 0.6.3 (2 Oct 2026)

- **Nemotron on M5 Macs: copied text verifies up to 64 tokens a round.** A lone stream's copy window grows from 16 to
  64 rows while each lands whole, a window attends in one call, and wide windows keep their Mamba states every 8th
  row. On an M5 Max, one stream editing code decodes about 1.4x faster (550 to 760 tok/s, and up to 1,000 on a cool
  machine), prose and code writing gain 1.6-3.3%, and drafted replies still equal one-token decoding.
- **Anthropic Messages API.** `/v1/messages` and `count_tokens` on the Mac and CUDA servers, with streaming, tools,
  thinking and cache usage (#223, closes #168). Thanks to @kky42.
- **Control Room.** `providerone service` runs a model as a launchd service, and `providerone tui` shows its decode and
  prefill speed and its connections live.
- **Flash Next on Macs before M5:** `P1_FLASH_DENSE=matrix` runs every dense projection on the matrix units, and the
  fused DeltaNet stack uses the matrix kernel by default (#149). Thanks to @gilby.
- **Vision:** `--vision-offload` keeps the CUDA image tower in host RAM between images (#187, closes #185); image
  parts are accepted inside tool results (#235); `--vision-image-tokens` lets many images share a larger budget
  (#239); Flash Next on CUDA takes video (#240). Thanks to @barelyworkingcode and @MiaAI-Lab.
- **CUDA:** `/v1/decisions` on Flash Next scores labels from the prompt's last logits, the questions filling in one
  pass (#232); `PROVIDERONE_PREFILL_ROWS` sets the prompt piece rows (#238); NVFP4 and FP8 prompt rows add a tile's K
  slices in one block, with the same bits (#242); `PROVIDERONE_MEMORY_RESERVE_GIB` moves the memory floor the startup
  keeps free, by default a tenth of the pool and at least 4 GiB as before (#165); Flash Next's chain kernel takes
  5-17% less time at 2 to 8 rows, with the same bits. Thanks to @Mirrdhyn, @MiaAI-Lab, @jschmied and @eleqtrizit.
- **Server:** chunked request bodies are decoded before JSON parsing (#244); `/tokenize` and `/detokenize` carry
  vLLM's fields (#237); `chat_template_kwargs.thinking` is heard as `enable_thinking`, and GLM-5.3 keeps earlier
  turns' reasoning (#236); streaming usage gets its own chunk when `stream_options.include_usage` asks for it (#216);
  malformed tool-call history renders safely (#233); `/metrics` times each request's decode (#269); `/health` carries
  the live decode and prefill speed. Thanks to @JordiPosthumus, @MiaAI-Lab, @salmanarshad321 and @sxuff.
- **Fixes:** an EXL3 layer with no bias no longer faults in the split-K reduction (#186); an 8-bit `lm_head` keeps its
  format in Qwen3.6's MTP draft head on CUDA (#270); a lone Flash Next stream's cache growth on CUDA stays inside the
  explicit memory budget; two ranks refuse to start with different prompt rows. Thanks to @barelyworkingcode and
  @BHCC2025.
- **Models moved to the TensorFold Hugging Face org.** `Vontra/<name>` ids redirect, and the tree now names
  `TensorFold/<name>`.
- **Contributing.** `CONTRIBUTING.md` says what a pull request needs to land and how it lands, and new pull requests
  open with a receipt template.

## 0.6.2 (2 Oct 2026)

- **Flash Next on Macs at 64k-128k.** On an M3 Ultra, one stream runs 1.2-3.4% faster at 64k and 3.9-5.5% at 128k,
  with the same tokens: a window's n-gram ids are hashed on the GPU, and the chain's first step is built while the
  GPU verifies.
- **27B with several streams on CUDA.** The GDN tree kernel takes 8-35% less time with the same bits. On an RTX PRO
  6000 at its 250 W limit, 4 and 8 streams of the NVFP4 27B decode 1.1-4.2% faster.
- **Fixes:** the config check accepts the FP8 n-gram table in NVIDIA's MIXED_PRECISION Flash Next export; GLM-5.3
  on CUDA counts its drafts in `/health`, `/metrics` and replies, and names a mixed-bit EXL3 checkpoint when it
  refuses one; a client that leaves is noticed past file descriptor 1023; the CUDA server prints a line a request, as
  the Mac server does; a failed snapshot write no longer leaves its partial file; Gemma 4's QKV kernel reserves its
  1024 threads for M1, M2 and macOS VMs, and a VM's GPU is no longer taken for an M5.

## 0.6.1 (1 Oct 2026)

- **NVFP4 checkpoints in their own math.** `nvidia/Qwen3.8-27B-NVFP4` runs the 4-bit activations its checkpoint
  names, as vLLM does; `--precision full` runs 16-bit activations against the same weights. On an RTX PRO 6000 at its
  250 W limit, one stream decodes 1.4-2.0x vLLM and prompts fill at 0.95-0.97x its speed.
- **Waiting prompts fill together on CUDA.** With `--parallel`, prompts that arrive together now share one prefill
  forward instead of filling one a round: on an RTX PRO 6000 at its 250 W limit, 8 streams of the 27B run 1.14-1.36x
  faster and the slowest first token comes in 0.05-0.10 s instead of 0.4-0.8 s (1.6 s to 0.15 s on a DGX Spark), with
  the same replies.
- **More 27B tokens with several streams on CUDA.** Streams plan on their measured round cost, and wider lane blocks
  on RTX PRO and RTX 50 cards add 4-8% at 8 streams, with the same tokens.
- **Flash Next on Macs at long context.** One stream runs up to 9.6% faster on code at 64k and 10.2% on chat at 128k
  on an M3 Ultra, with the same tokens.
- **`/v1/decisions`** scores a choice, a score or a yes/no from the next-token logits, on the shared prompt lanes.
- **Flash Next on CUDA:** image input, forks that resume from their shared prefix, shared system prompts copied
  instead of filled again, and short prompts admitted while a long one fills.
- **RTX cards without Docker:** pip alone installs and builds the CUDA kernels. Native Windows is in as an
  experimental host layer, not yet run on Windows hardware.
- **Fixes:** a refused request no longer breaks the next one on its connection; Gemma 4 thought blocks stay out of
  replies with thinking off; an unnamed reasoning effort goes to the nearest named level; mlx-lm 0.32 support.

## 0.6.0 (30 Sep 2026)

- **RTX 40 cards.** CUDA now runs on compute capability 8.9 (Ada). On one RTX 4090 the 27B serves with DFlash2 in a
  40,182-token window, exact: drafted replies equal serial ones, and a resume or resend gives a fresh run's reply.
  Prompts fill at 2.4-2.6k tok/s from 2k to 32k tokens, and replies decode at 64-86 tok/s. On one GPU the 27B's kept
  prompt states give way, oldest first, when a live reply needs the room, so admission counts one live window.
- **Prompts fill inside the decode rounds.** With `--parallel` on CUDA, Flash Next prefills a queued prompt in the
  same forward as the live replies instead of stopping them: on one DGX Spark, first tokens came 2.8-3.1x sooner than
  on 0.5.0. On Macs several prompts fill side by side, the fewest tokens left first: on an M3 Ultra, short requests
  queued behind a long prompt got their first token in a median 9.9 s instead of 113 s (the slowest 11.7 s, not 130).
- **Conversations resume on more engines.** An identical resend or the next thinking turn now resumes from the kept
  prompt state on Flash Next, Qwen3.6, Nemotron and GLM-5.3 on CUDA, as the 27B did, with a fresh run's reply: an
  18.7k-token Flash Next resend went from 8.3 s to 0.08 s. On Macs the prompt cache keeps each conversation's newest
  checkpoint and grows into memory the model leaves idle.
- **CUDA prompts run at bf16 by default.** Against an fp32 reference the 27B's prompt rows are 20x closer than with
  FP8 (KL 0.0031 against 0.0624). `--prefill-fp8` keeps 0.5.0's faster FP8 prompts for those who want them.
- **Tool calls for agents.** The CUDA server streams tool-call arguments as the model writes them (the longest
  silence in a long call fell from about 30 s to half a second), Python-spelled values like `False` and `None`
  decode to their schema types, Gemma 4's bare tool calls parse (#121), and a prompt past the context window gets
  OpenAI's `context_length_exceeded`, so clients compact instead of retrying.
- **More checkpoints.** GLM-5.3 on Macs reads 8-bit and Q8_0 GGUF checkpoints and takes images, and has an opt-in
  float32 activation mode (bf16 stays the default). On Macs, Flash Next loads oMLX's oQ checkpoints with scaled
  n-gram tables; on CUDA it reads consolidated EXL3 tables and block-scaled FP8 linears.
- **Faster.** Flash Next NVFP4 decodes 4.9-7.1% faster and fills prompts 15-16% faster at 2k-16k, bit-identical. On an
  M5 Ultra the 27B with DFlash2 on an oQ4e checkpoint went from 33 to 131-160 tok/s. Before M5, a lone stream's copy
  windows widen to 128 rows (an M3 Ultra edit ran 190 -> 233 tok/s), and Flash Next's concurrent rounds use the matrix
  units. GLM-5.3's DFlash2 reads only its sliding window: 8% faster at 52k, and 3.8 GiB lighter a rank on two Sparks.
- **Operations.** Prometheus `/metrics` on both servers, `PROVIDERONE_MEMORY_RESERVE_GIB` for the CUDA startup
  reserve, `--checkpoint-slots` for the 27B's concurrent decoder on CUDA, and an idle GLM rank no longer spins.
- **Apache-2.0.** TensorFold is licensed under the Apache License 2.0 from this release, which adds an explicit patent
  grant from contributors. Releases up to 0.5.0 stay MIT, and code written before 0.6.0 keeps its MIT notice in
  `LICENSES/MIT.txt`.
- **Community pull requests.**
  - Resumed resends and thinking turns on Flash Next (#124). Thanks to @benthecarman, and to @Arminova for the
    GB10 measurements and the third-resend test.
  - Streamed tool-call arguments on CUDA (#114), `--alias` on CUDA (#111) and Python-spelled tool parameters
    (#135). Thanks to @olexale, @philip-pentatonic and @outcastofmusic.
  - GLM-5.3 on Macs: image input (#101), 8-bit and Q8_0 GGUF checkpoints (#119), float32 activations (#118) and
    the backbone wiring notes (#120). Thanks to @mgoldwasser and @feni6.
  - GLM-5.3 on two Sparks: lighter prompt buffers, the EXL3 estimate, the MTP setting, the idle rank and DFlash2's
    ring (#128, #129, #131, #132, #134), visible-pool selection (#140), and the CUDA startup reserve setting (#133).
    Thanks to @MiaAI-Lab and @mikolaj92.
  - Flash Next: scaled n-gram tables (#148, reported in #142) and the M5 draft head fix (#147), consolidated EXL3
    tables (#145), block-scaled FP8 (#126) and the NVFP4 expert speedups (#102, #105). Thanks to @gilby,
    @cwschroeder, @shantanugoel, @jschmied and @tournierjc.
  - On M5 Macs the 27B fuses the projections of 4-bit group-32 checkpoints such as oQ4e too (#164): four streams went
    from 315-320 to 332-334 tok/s on an M5 Ultra, with the same bits. Thanks to @gilby.
  - `--checkpoint-slots` (#125), and the DFlash2 drafter's admitted size (#112, from @jkuepker's ROCm work). Thanks
    to @nood-co1 and @jkuepker.

## 0.5.0 (29 Sep 2026)

- **OpenAI's Responses API on both servers.** `/v1/responses` runs as a chat completion: every response has its chat
  completion's token SHA and prompt tokens, and a tool round trip gives the same reply through `previous_response_id`,
  the turn resent whole, or chat. A second turn resumes from the cache.
- **Long context on Sparks, the same bits as 0.3.6.3.** The 27B's attention reads each key chunk once for a round's
  rows, with 16-byte loads, and prompt attention runs in its own CUDA kernel. On one Spark (MLX 4-bit + DFlash2):
  decode at 128k 18.4 -> 38.9 tok/s, at 96k 23.6 -> 45.9; cold prefill at 128k 860 -> 1,173 tok/s and at 255k
  545 -> 809. On the same NVFP4 weights, prefill runs 1.16-1.27x vLLM at every depth from 32k to 255k.
- **The CUDA server reads requests as the Mac server does.** `reasoning_effort` and `thinking_budget`, usage with the
  cached prompt tokens in every reply (streamed ones too), typed tool arguments, `min_p` on both backends,
  `ignore_eos` on Flash Next and Nemotron, and `top_k` 0 drawing the whole nucleus on two GPUs as on one. Thinking
  uses the template's own default effort on both servers.
- **`priority: background` on CUDA.** A background request yields to foreground ones and replays from its prompt,
  so its reply still equals its solo run. Under `--parallel`, the 27B and Qwen3.6 prefill a background prompt 1,024
  rows a step (measured waits in docs/api.md).
- **Community pull requests.**
  - Faster CUDA startup and model loading (#82). Thanks to @pmeenan.
  - Qwen3.6-35B-A3B serves `--parallel N` on CUDA, each reply equal to its solo run (#84), and `response_format`
    JSON schemas on the 27B, exact under drafts (#80). Thanks to @philip-pentatonic.
  - `/health` publishes live token totals (#79). Thanks to @MiaAI-Lab.
  - The 27B's concurrent drafter keeps no stale context after a prefill step (#92). Thanks to @nood-co1.
  - Flash Next lists its sparse-attention blocks past 131,072 keys in tiles, the same lists (#93). Thanks to
    @MovieMaker93.

## 0.4.0 (29 Sep 2026)

- **oQ formats and MLX 8-bit at 4-bit speed on M1-M4.** 5-, 6- and 8-bit linears now run on the matrix units with the
  same exactness. Qwen3.8-27B at oQ4e has half the KL against bf16 of MLX's 4-bit for 6% more bytes. On an M3 Ultra
  it now verifies 8-row windows in 31.9 ms instead of 40.8, within 1-5% of the 4-bit at every width. Served with
  DFlash2 drafts, sampled code runs 14% faster, chat 5-7%, and greedy code is level. The 5- and 6-bit layers use the
  matrix chain's arithmetic now, so replies can differ from 0.3.x's by a token here and there, and still equal their
  own `"draft": false` replies.
- **More streams on Macs.** A stream holds memory for its next 2,048 tokens, not its whole reply. A shared round's
  working memory is charged to the streams that share it. On a 64 GB Mac the 27B serves 16 streams at 32k contexts,
  where 0.3.x served 4-9. When memory runs short, kept prompts go first, then the newest streams wait, then the
  newest ends with an error that names `--parallel`.
- **Prompts inside the promised window are admitted and kept (#95).**
  - A finished request's rollback rows are released before the next prompt is sized.
  - The startup line counts the probe round once: "0 streams of 8,192 tokens fit" became 13 with the reporter's
    flags.
  - The same flags give the same window on every start.

  Thanks to @benwilson.
- **Bonsai on Macs short of memory for the full widening** now widens as many layers as fit (60 of 64 at 25.2 GiB).
  Code runs 55 -> 78 tok/s on an M3 Ultra at the #94 reporter's budget. Thanks to @MESevenJourney.
- **Flash Next on M1-M4** runs 2-7% faster, drafted and serial, on an M3 Ultra.
  - The attention gate runs in the merge kernel, the PLE layer and router are fused, and chained drafts queue as
    they're built.
  - From two rows, the 4-bit dots skip the int-to-float convert (on M3 and M4 through half-precision nibbles), so
    windows of 3-16 rows cost 3-4% less with the same bits.
- **Flash Next's 2-8-bit and mixed checkpoints on Macs.** oQ4, oQ4e and oQ5e, and MLX 6- and 8-bit checkpoints,
  load and serve, each module in its checkpoint's own format. Before, a mixed checkpoint with a 4-bit base passed
  `providerone info` and then failed to load. 4-bit weights in groups of 32 keep their kernels. Other widths run new
  kernels whose rows keep their bits at any row count, so drafted replies still equal `"draft": false`.
- **GLM-5.3 oQ4 loads as downloaded.** Its config lists 46 `mlp_layer_types` for 45 layers (the MTP layer too), and
  transformers refused it, so the tokenizer didn't load. ProviderOne now reads it as is.
- **A live line under `providerone serve` on Macs.** In a terminal, one line under the log shows open connections and
  decode and prefill tok/s, redrawn in place. Log files see nothing new, and `PROVIDERONE_NO_LIVE=1` turns it off.
- **MLX 0.32.3 (#88).**
  - ProviderOne runs on MLX 0.32.2 and 0.32.3, and a fresh install gets 0.32.3. Output is the same bit for bit on
    both.
  - SSD expert streaming builds its extension with the nanobind each MLX was built with (the `ssd` extra brings it).
  - A prompt kernel that doesn't build prints a warning naming the MLX version and the fix, and
    `P1_REQUIRE_KERNELS=1` stops at startup instead.
- **DeepSeek-V4-Flash draft heads on Hugging Face.** `Vontra/DeepSeek-V4-Flash-DSpark-MLX` (the default once pulled)
  and `Vontra/DeepSeek-V4-Flash-MTP-MLX`, converted from DeepSeek's MIT releases. A head is a folder holding
  `model.safetensors` and a `config.json` that names it.
- **Fixes.**
  - Object and array tool arguments that the model leaves one closing bracket short are closed, and kept if they
    then match the schema (#87).
  - Qwen3.5 and Qwen3.6 chat templates get the same resume points as Qwen3.8, so a second turn reuses the first
    (#83). Thanks to @philip-pentatonic.
  - A prompt or image that can't fit even alone no longer evicts kept prompts first.
- **Correction to 0.3.6.3's notes.** Nemotron's chat decode on the M3 Ultra wasn't 2% slower. It spreads about
  ±2.5% between server starts, even at a fixed draft depth.

## 0.3.7 (29 Sep 2026)

- **Nemotron on Macs serves concurrent requests again.** 0.3.6.3 kept one draft slot for all of a server's streams,
  so several Nemotron requests at once could fail with HTTP 500 (5 of 6 in our test on an M3 Ultra). Each stream now
  keeps its own: six requests at once all finish, and each reply equals the same request sent alone.
- **Qwen3.8-27B on M1-M4 serves 9, 17 or 25 streams at once.** A round whose last group of recurrent streams held
  one stream built a kernel Metal refused, and every stream in that round failed. That group now builds like the
  others; rounds of 2-8 streams run the same kernels as before.
- Versions have three parts from here on.

## 0.3.6.3 (29 Sep 2026)

- **Images in, on Macs and Sparks.** `--vision` lets Qwen3.8-27B read up to four images a request, as data URLs or,
  with `--vision-urls`, HTTPS links. Image replies keep drafting and equal `"draft": false` ones (77.6 against 37.3
  tok/s serial on an M3 Ultra), and the first token comes as fast as mlx-vlm's. Thanks to @di37 for HTTPS-only
  fetching, bounded image preparation and redacted request logs (#64).
- **DeepSeek-V4-Flash on a 256 GB Mac.** The new `deepseek_v4` family serves `mlx-community/DeepSeek-V4-Flash-4bit`
  on the lane engine with DSpark or MTP drafts converted from DeepSeek's releases, and replies equal `"draft": false`
  ones. On an M3 Ultra it decodes 1.7-3.1x and reads prompts 1.8-2.0x as fast as mlx-lm PR #1797's server. Thanks to
  @jeffpeng3 (#14).
- **NVFP4 checkpoints on CUDA, as published.** Flash Next's NVFP4 exports (local-inference-lab's and RadixArk's)
  and NVIDIA's Qwen3.8-27B NVFP4 load through `providerone serve` and stay exact: drafted replies equal `"draft": false`
  ones, resumed prompts equal fresh ones, and 84 of 84 concurrent streams equal their solo runs. The experts read
  their routing on the GPU, so CUDA graphs replay any routing. On one Spark, Flash Next NVFP4 decodes 1.13-1.52x vLLM
  on the same checkpoint. Two ranks, `--ple-on-ssd` and images on NVFP4 checkpoints stop at startup with a message
  until they're qualified. Thanks to @tournierjc for the reader (#67).
- **Ternary Bonsai 2 27B** (prism-ml's 2-bit pack) serves on the lane engine with Qwen3.8-27B's DFlash2 drafts,
  exact. Against mlx_lm running the pack's own runtime on an M5 Max: decode 3.7-5.8x on code and 1.7-2.2x on chat,
  prompts 1.4-1.7x. Thanks to @gprot42 (#18).
- **CUDA server work from @nood-co1:** stop strings on every CUDA engine and `ignore_eos` on the 27B (#63);
  malformed requests get a 400, and failed ones a 500 or a stream error event (#61); a silent start explains itself
  with extension-build progress and stale-lock notes, and `kill -USR1 <pid>` prints every thread's stack, at start or
  while serving (#62); the 27B keeps its prompt cache entry one token before the prompt's end, so the next chat turn
  resumes from it (#65).
- **Replies keep decoding while long prompts prefill on Macs.** A prompt now fills one planned chunk at a time and
  running replies take rounds between its chunks, for `--decode-share` of each chunk's time (default 0.25, about a
  fifth of the time; 0 prefills whole prompts first, as before); every reply still equals its solo run. On an M3
  Ultra, a reply's longest pause while three 17K-token prompts arrive fell from 164 s to 7 s, and a request alone is
  unchanged. Thanks to @benwilson (#72).
- **Long conversations stay warm on Macs.** A checkpoint that can't fit no longer evicts the others first, a resumed
  turn no longer holds the stored prefix it copied, and the 27B's DFlash2 prompt taps take 64 KB a token instead of
  114. On a 64 GB budget (emulated on an M3 Ultra), one conversation grew to 143K tokens and each turn resumed in
  38-46 s, where 0.3.6.2 prefilled every turn past about 100K from the start. Startup names the longest request
  whose prompt is kept. Thanks to @sanjaibalajee (#74), and to @benwilson for the report and his
  64 GB measurements, now in the README labelled 0.3.5.1 (#71, #70).
- **Qwen3.6 on CUDA keeps serving past 8,192 rows** with expandable allocator segments: its graphs now capture into a
  new pool after the buffers grow, where every later request failed. Thanks to @philip-pentatonic (#78).
- **Typed tool arguments on CUDA:** a Qwen tool call's array, object, number and boolean parameters arrive as JSON
  values, as on the Mac. Thanks to @MiaAI-Lab (#75).
- **Flash Next reads a prompt chunk's n-gram rows on 16 threads,** same bytes, so prompt times vary less when the
  tables are not all in the page cache. Thanks to @MovieMaker93 (#73).
- **On M1-M4, the MoE prompt matmuls give each GPU tile one expert's rows,** the scheduling idea of MLX's gather_mm
  change (ml-explore/mlx#4567), written for 4-bit gathers. Same bits. On an M3 Ultra, Flash Next's prompts run 2-4%
  faster (1.02-1.20x oMLX's) and GLM-5.3's 3.4-3.8% faster (1.08-1.11x mlx-vlm's at 8k-32k).
- **Flash Next prompts on M1-M4:** the block scores run as one batched matmul, the GQA kernel scores two query heads
  a simdgroup and the top-512 selection finds its cuts with a simdgroup scan. Same bits, about 1% faster at 16k-64k;
  on an M3 Ultra it is level with oMLX at 32k and 64k.
- **MLX stays at 0.32.2 for now.** MLX 0.32.3 changed a kernel our prompt kernels build on, so fresh installs fell
  back to slower prompts with one log line; the next release follows the new kernel. Thanks to @ecohash-co (#88).

## 0.3.6.2 (28 Sep 2026)

- **EXL3 replies stop at the end of the turn.** Flash Next and 27B EXL3 packs list `<|im_end|>` only in
  `generation_config.json`, so replies ran past their turn and leaked tool calls and think tags. The CUDA engine now
  reads that file too. Thanks to @vcruz305 (#69).
- **pip installs serve 27B EXL3 packs.** The package was missing the 27B's CUDA sources; a test now checks that every
  CUDA source ships. Thanks to @taussoe (#66).
- **A quantized KV cache for Flash Next on CUDA.** `--kv-dtype int8` or `int4` holds about 1.7x or 2.6x the default
  window in the same memory, and drafted replies still equal serial ones. `--mtp-confidence` sets where MTP chains
  stop. Thanks to @vcruz305 (#47).
- **Flash Next on CUDA reaches the first token sooner.** The head runs on a prompt's final chunk only, and the prompt
  kernels load at startup, so the first 2k prompt takes 1.26 s instead of 1.79 s. Thanks to @MovieMaker93 (#40).
- **GLM on two Sparks holds 256k tokens** with a latent attention cache; its next-token loss is within 0.001 nats of
  the per-head cache. Thanks to @taussoe (#54).
- **Mixed-bit Qwen checkpoints** (4-bit with some 5- and 6-bit layers, such as oQ4) load on every lane backend,
  exact, with new row kernels for 2- to 8-bit weights. On an M3 Ultra, oQ4 27B decodes 114-120 tok/s on code and
  59-61 on chat, against mlx_lm's 34-36.
- **Concurrent 27B on CUDA:** `--parallel 16` serves 161.7 tok/s on one Spark in 25.4 GiB, each reply equal to its
  solo run (#38). **Qwen3.6-35B-A3B on CUDA,** exact: decode 1.36-1.49x vLLM with MTP, prompts 1.21-1.37x (#45).
- **Gemma 4 drafts (opt-in):** `--drafter z-lab/gemma-4-26B-A4B-it-DFlash` decodes 1.3-2.1x mlx_lm on an M3 Ultra,
  exact.
- **Tool calls:** `tool_choice: "required"` and a named tool are enforced on both servers (#52), and a complete tool
  call inside an unclosed think block comes back as a tool call (#60).
- **Conversations come back warm on Macs.** `--spill-gib N` writes a conversation pushed out of the prompt cache
  to disk, up to N GiB, and reads it back when the conversation returns. On a 48 GB budget a 35k-token
  conversation came back in 0.27 s on an M5 Max instead of 75 s, with the same reply. Off by default;
  `--checkpoint-slots` sets how many conversations stay in memory. Thanks to @gilby (#68, #55).
- **Memory:** `PROVIDERONE_MEMORY_LIMIT_GB` raises the budget above the default share, and Flash Next's memory check
  counts its host-mapped n-gram tables, so it starts on a 128 GB Mac. Thanks to @Chedrian07 (#49, #50).
- **CUDA server fixes from @nood-co1:** an abandoned request stops within a round (#57), keys and values stay within
  the admitted window (#58), and a failed admission no longer stops the scheduler (#59).
- **M1-M4:** a prompt split into parts attends exactly as it does in one piece at every length; two 8,192-key cases
  rounded differently in 0.3.6.

## 0.3.6.1 (28 Sep 2026)

- **CUDA builds inside NVIDIA's containers again.** Their `TORCH_CUDA_ARCH_LIST` names every architecture back to
  sm_80, so the kernels' thread-block clusters and FP8 MMA failed to compile for GPUs that lack them. Every extension
  now builds for the GPU that is present, and a GPU older than compute capability 9.0 gets a clear message. Thanks to
  @ss-cong for the report and the exact errors (#56).

## 0.3.6 (28 Sep 2026)

- **GLM-5.3-Flash on Macs** with 256 GB, drafted replies equal to serial ones. Prompts process at or above mlx-vlm
  from 2k to 32k tokens on an M3 Ultra, and tool calls parse in both servers. Thanks to @chadhurley25075-png (#9,
  #39) and @jeidbugs404 (#35).
- **Gemma 4 26B-A4B on the lanes,** exact at every width, with prompts at or above mlx_lm from 2k to 64k tokens on
  an M3 Ultra. Thanks to @cshintov (#10).
- **Bigger models on smaller Macs.** `--ple-on-ssd` reads Flash Next's n-gram tables from disk, so a 128 GB Mac holds
  it (#16). `--ssd-experts GIB` streams routed experts from the checkpoint into a GPU pool of that size, so Flash Next
  fits a 64 GB Mac and GLM a 128 GB one. Replies are the resident model's tokens; decode runs at 0.31-0.39x resident
  speed for Flash Next and 0.13-0.17x for GLM (measured on an M3 Ultra; `pip install "providerone[ssd]"` first) (#17).
- **EXL3 checkpoints on CUDA (experimental):** Qwen3.8-27B and Flash Next packs from turboderp, exact on the lanes.
  Decode runs 1.6-3.6x vLLM with MTP; prompt processing is about half the MLX checkpoints' speed for now, and the
  fix is next. Thanks to @vcruz305 (#42).
- **Faster prompts.** Flash Next sizes its prompt chunks to the memory it has, Nemotron takes up to 8,192 tokens a
  chunk on M5 GPUs, and the weights stay wired while a server runs.
- **Fixes:** GLM on two Sparks answered "!" past about 2,000 prompt tokens, and EXL3 GLM prompts past 128 tokens
  failed (#53). A reply that isn't a tool call comes back as content, not an HTTP 500 (#51). The server hands MLX's
  freed buffers back when it goes idle (@kingjamez, #44).
- **MLX 0.32.2 or newer** is required on Macs.
- **What's new after an update:** `providerone update` prints these notes when it finishes.
- **Known:** replies to prompts longer than one prompt chunk can differ between machines with different memory,
  because the chunk size follows the memory budget. Within one server, drafted replies always equal serial ones and
  resumed prompts equal fresh ones.

## 0.3.5.1 (28 Sep 2026)

- Qwen3.8-27B loads on M1 and M2 Macs again. Kernels there fit Metal's per-kernel thread limit, with the same sums in
  the same order, so drafted output still equals serial output.
- M3, M4 and M5 run 0.3.5's machine code unchanged.
- Thanks to @hichaiuse, @simonmd, @gcarusso, @tonydehnke, @Cyb3r-Monk and @tinyapps for the reports and the repro.

## 0.3.5 (27 Sep 2026)

- **Concurrent requests share each verification round.** `--parallel auto` is on by default, and every stream's reply
  equals the same request served alone, on Metal and on CUDA.
- **Follow-up turns resume at the start of their newest messages,** with output identical to a fresh prompt. A 12-turn
  agent session with the 27B spent 14.9 s on first tokens instead of 31.9 s.
- **Memory that fits.** The whole process stays inside 70% of RAM, an omitted `--context` defaults to the window the
  machine can hold, and a prompt past it gets a clear 400.
- **Flash Next prefill** with sparse prompt attention, 1.1-1.4x faster than 0.3.4.1 on an M3 Ultra (@quigles1977, #29).
- **2- to 8-bit weights** on the lanes, so mixed-precision 27B checkpoints decode fully (@jasontitus, #34).
- **CUDA:** FP8 prefill and shared expert kernels, concurrent streams for the 27B and Flash Next, and admission from
  available memory before loading.
- **API:** raw `/v1/completions` prompts, `ignore_eos` and `stop`, request `reasoning_effort` and typed tool arguments
  (@chris247474, #28), `developer` messages, `parallel_tool_calls: false`, and cancellation when a client disconnects.

## 0.3.4.1 (27 Sep 2026)

- Prompt processing is back to MLX's speed on every model. Prompts prefill through MLX's own forward on a fixed
  2,048-token grid, so a resumed conversation still equals a fresh one byte for byte.
- Flash Next's peak memory stays within 20 GB of its weights up to a 196k-token prompt.

## 0.3.4 (26 Sep 2026, pre-release)

- Every model runs on the lane engine, and the serial engine is gone. Nemotron drafts on M1 to M4 with row-exact
  kernels.
- Qwen3.8-27B on M1 to M4 decodes at 1.9 to 4x serial, through a new 4-bit matmul on the simdgroup matrix units.
- CUDA: every default path verifies at least two rows a round.

## 0.3.3 (26 Sep 2026)

- Qwen3.8-27B verifies drafted tokens together on every M1 to M5 GPU, with output byte-identical to serial decoding.
- Streamed `/v1/completions` send plain text.

## 0.3.2 (26 Sep 2026)

- `providerone update` installs the newest release.
- GLM-5.3-Flash reads Brandon M. Music's EXL3/TR3 weights (re-hosted by Mia-AiLab) on two DGX Sparks (experimental).

## 0.3.1 (26 Sep 2026)

- `providerone info` shows how a checkpoint stores its weights and which backends read them. `serve` and `pull` refuse
  checkpoints no engine reads yet, before anything downloads.

## 0.3.0 (26 Sep 2026)

- NVIDIA GPUs: `providerone serve` picks CUDA on Linux and runs on one GPU or two (one rank per DGX Spark).
- A new family, GLM-5.3-Flash, on two Sparks.

## 0.2.0 (25 Sep 2026)

- A rewrite: `providerone serve`, `pull`, `models` and `info` for Nemotron 3.5 Lightning, Qwen3.8-27B and Qwen3.8
  Flash Next on Apple Silicon, with drafts that never change the output.
