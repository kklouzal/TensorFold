# Goals, decisions and open work

What the project optimizes, which decisions are settled, and what is still worth doing. Written on 2026-12-25 for DeepSeek-V4.1 on
eight V100s, where most of the current work happens. Update it when a decision or the list changes.

- What was tried already: [since the 1214 checkpoint](experiments.md), [before it](experiments-before-1214.md).
- How a change is judged: [testing methodology](../testing-methodology.md).

## Goals, in order

1. **Correct and stable.** No wrong reply, no lost request, no stall. Never traded for speed.
2. **Output quality.** Not lower than before by an amount we can measure, unless a real gain pays for it and it is written down.
3. **Decode speed**, from one stream to sixteen, on short and on long chats.
4. **Prompt speed and waiting times.** First token, gaps between tokens, fairness between long and short prompts.
5. **KV memory:** more and longer chats at once.
6. **Simple code** among equals. At equal speed and quality the simpler version wins.

Startup time matters least, but a start must not become minutes longer by accident.

## Settled decisions

Do not reopen these without new evidence that changes the reason. Each was a project decision or a measured result.

| Decision | Reason |
| --- | --- |
| Decode speed usually wins over prompt speed | prompts already run at thousands of tokens a second. Every situation is still tested, and the loss is stated |
| Equal output bits are not required | the quality gate decides instead |
| The weights' quantization is never lowered for speed | quality |
| A deviation from DeepSeek's own code is fine if quality or speed is better | only omissions and errors are defects |
| KV pages stay RotorQuant 4-bit; the sliding window's rows are 8-bit | 4-bit everywhere cost at most 0.24 % perplexity against the native formats; the 8-bit window gave 0.12 % back at equal speed and 0.55 % of the pool |
| Trading a few percent of KV memory for decode speed is acceptable | done several times, always written next to the gain |
| The 99th percentile gap of a running reply stays at or below 200 ms; the scheduler aims at 160 ms | people see gaps, not averages |
| A long prompt is never held up forever by short ones | fairness of the queue |
| TP8 with ETP4 is the tuned layout | ETP1, ETP2 and ETP8 are not developed further; ETP1 and ETP2 still work and must not break |
| One expert placement, chosen for decode, for prompts and decode together | separate placements were only modelled and not worth their complexity |
| The Engram table stays in host memory | 103 GiB; only the rows of a step go to the GPU |
| Every decode graph is captured at startup, none during serving | a capture during serving stops every stream |
| No prepared weights or graphs are cached on disk | a second copy that can be stale. Compiled kernels and users' chats are the exceptions |
| Tool calls are executed as the model wrote them; no repair of calls written as text | a guess can run the wrong thing |
| `xhigh` reasoning effort is 75, the value DeepSeek documents | see [the prompt](../recipes/deepseek-v41-v100.md#the-prompt) |
| Default sampling is the model card's: temperature 1.0, top-p 1.0 | model card |
| No GPU clock or power change to win a benchmark | the result would not hold for users |

## Open work

Ordered by expected value. "Unmeasured" means that nobody knows yet; it is not a promise.

| Idea | What is known | Next step |
| --- | --- | --- |
| Draft at 13 to 16 streams | steady decode +11 to 22 % at 14 and 16 streams in an earlier test, but 16 whole sessions tied (+0.1 to +0.3 % time). The prompt order has changed since | sessions at 16 streams with `TENSORFOLD_DS41_EXPERIMENT_DRAFT_ROWS` extended by 48, 52, 52, 52 rows and `TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=17` |
| Decode on a second GPU stream beside a running prompt | only an estimate from 2026-12: +0.4 to 2 % decode, +1 to 3 % prefill. Large change: second communicator, second mailbox | held by project decision; ask before starting |
| Prompt points without cutting the chunk | each kept point now ends a chunk. With three points, a prompt of 700 to 2,700 tokens runs at 1,986 instead of 3,647 tokens/s, one of 32K at 8,189 instead of 9,978 | design: ring rows, compressor partial sums and Engram history at a row inside the chunk |
| Placement of hot kernels in the L2 cache | a kernel's code address alone changed its time by about ±0.5 % | bounded gain; needs a method that survives every rebuild |
| Memory reserved for draft graphs | about 800 MiB a GPU of the allowance is unused | more KV pages, not speed. Run the worst case before lowering it |
| `--prefix-host-retain` | tested on the CPU only | measure on eight V100s |
| `--prefix-host-shared` | right answers under pressure on eight V100s (2026-12-26) | measure its speed |
| Image encoding in the first-token breakdown of `/stats` | its time is not shown separately | small host change |
| A fresh profile of a whole round | the last one is older than the changes of 2026-12-24 | profile, then decide whether anything above 0.3 % of a round is left |
| Full benchmark of the current release | the last full matrix is older than the current release | the 12-cell matrix, once the items above are settled |

**When is decode speed finished?** The agreed end: every item above is adopted, rejected or ruled out with numbers; a fresh profile shows
nothing left that could plausibly save more than about 0.3 % of a round; and one full benchmark records the final speeds.

Ideas for later, not started: admit a request with a small KV reserve and grow it; swap a running chat to host memory; share KV
pages between forks of one chat; fetch a chat from host memory while it waits in the queue; continuous saving of chats to disk.

## Known limits

- **The model file sets a floor.** In the served 1214 file, many routed experts are 1-bit (`IQ1_M`): the down projection in 28 of 40 layers,
  gate and up projections in 16 of 40. Some mistakes come from there. Example: very short "copy this exactly" requests (under about 100
  tokens, thinking off) were right in 160 of 240 cases; from 150 prompt tokens on, 240 of 240. DeepSeek's own reference code fails at the
  same tokens with these weights, so the engine is not the cause.
- The output head computes its logits in FP16.
- Concurrent requests change last bits. The same request can give another reply when others run beside it
  ([reproducibility](../api.md#reproducibility-on-deepseek-v41-cuda)).
- Quality and memory at ETP1 and ETP2 were not measured with the current code.
- There is no automatic test run on GitHub. The author of a change runs the tests and reports them in the pull request.
