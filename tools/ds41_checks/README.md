# Checks for DeepSeek-V4.1 on eight V100s

Small commands that ask one question each about a running server. Together with the
[forced decode](#forced-decode-the-quality-gate) they are the checks of the DeepSeek-V4.1 releases. They were added one after
another in December 2026, so older releases ran only some of them. What a release must pass, and with which limits, is in the
[testing guide](../../docs/testing-methodology.md).

**State on 2026-12-24.** The original scripts ran on eight V100s, for releases and for many experiments. The commands
here are rewritten from them for other people to use. They were tested **on the CPU against a stub server**
(`tests/test_ds41_checks.py`, `tests/test_forced_decode.py`): they pass on a right server, fail on a wrong one, and send
the same requests as the originals (`decode_sweep.py` sends other texts). **They have not been run on GPUs yet.** Run times
below are those of the originals.

## Run them against a test server only

- **Never point them at a server that serves users.** They fill its memory, slow its replies and push its saved chats out.
  Their own counters are wrong when somebody else sends requests.
- Start a server of its own, with its own port and its own state folder, such as one from
  [`deploy/v100/ds41`](../../deploy/v100/ds41/README.md). Give its address with `--url`; the default is
  `http://127.0.0.1:8000`.
- Run one command at a time, with nothing else on the GPUs.
- If the server wants an API key, set `PROVIDERONE_API_KEY`. The first of its comma-separated keys is sent.

```bash
python3 tools/ds41_checks/smoke.py --url http://127.0.0.1:8011
python3 tools/ds41_checks/draft_yield.py run new.json --url http://127.0.0.1:8011 --corpus corpus.txt
python3 tools/ds41_checks/draft_yield.py compare old.json new.json
```

The commands need Python and its standard library only; `ab_judge.py` and `forced_decode.py compare` also need numpy. Those
that cut prompts from a text need `--corpus`. Make that file once, from this repository:

```bash
python tools/matrix_benchmark.py corpus --commit 0913d721 --tokenizer MODEL_DIR --out corpus.txt
```

Exit codes: **0** passed or done, **1** a check failed, **2** the command could not do its work (wrong options, server away,
bad file). Code 2 is never a pass. `COMMAND --help` tells the whole story of a command.

## The commands

### Checks: they pass or fail

| Command | Question | Needs | Time | A pass means | It cannot show |
| --- | --- | --- | --- | --- | --- |
| `smoke.py` | Does a new server answer in every way it is used? | server | not recorded (short) | text, thinking, Russian, two images, two tool calls in one reply; a story without repetition | small losses, long prompts, many streams |
| `prompt_features.py` | Are prompts built and replies read as the model's encoding asks? | server | 4 s | efforts, schemas, control words as text, tool images in order, unmatched marks in a call, a streamed call, reuse of the last turn | speed; good use of tools. Its copies and its streamed call depend on the model too: repeat a single failure and compare with a reference server |
| `prompt_rows.py` | Does the model see every part of its prompt? | server | 1.5 min | 49 hidden words and colours were found, after cold, resumed, forked, cancelled and mixed prompts of 400 to 150,000 tokens | small numerical errors; wrong drafter rows |
| `mixed_widths.py` | Do greedy, sampled, strict, copy and image requests stay correct together at 1 to 16 streams? | server | 0.5 min | no request broke, no strict call left its schema, the server counted no failure | small numerical errors. Copy and image mistakes are printed, not judged: compare them with a reference |
| `same_replies.py` | Does a server reply like another one, character by character? | two runs | 70 s a run | all 39 replies are equal, 30 of them sampled | faults that need several streams. For a change of numbers a difference is expected and is no fault |

### Measurements: they compare two servers

They print numbers and a measure of chance. You judge, with a rule written before the run.

| Command | Question | Needs | Time | Read it so | It cannot show |
| --- | --- | --- | --- | --- | --- |
| `draft_yield.py` | Does the drafter start well behind a prompt? | server, corpus | 3 to 4 min | tokens a round in the first 64 tokens, for eight prompt lengths. A drop above the printed chance, or a small one at most lengths, points to wrong drafter rows | a wrong target: drafts never change the text |
| `copy_rate.py` | How often are 480 short odd texts copied exactly? | server | not recorded | gained and lost copies, with the p of a sign test. Use the same `--streams` in both runs | what a difference costs in ordinary text |
| `tool_calls.py` | How often does an agent's turn not come back as a usable tool call? | server, corpus | not run yet | the failure rate with its 95 % interval, by kind, over 20 conversations of up to 250,000 tokens; `compare` pairs them. 120 tries cannot tell 2 % from 4 % | whether the call was the right one |
| `prompt_turns.py` | Whose prompt runs when, and what does it cost the others? | server, corpus | 6 to 10 min | times to the first token and gaps, in six situations. One to four repeats each: a ratio inside the range shows nothing | the total cost of a schedule: use `sessions.py` |
| `fill_grid.py` | What does a new prompt cost the decoding streams, and they it? | server, corpus | 16 to 18 min for 3 or 4 contexts | decode rate, gaps and prompt rate, alone and side by side. Order A B B A; a ratio inside the spread shows nothing | an agent's whole turn |
| `sessions.py` | How long does the same agent-like work take? | server, corpus | 12 min for 2 contexts, 4 counts of sessions, 4 turns | `wall_s` is the one to judge by | tool calls and thinking: use `tools/agent_replay.py` |
| `decode_sweep.py` | How fast do N streams decode in steady state? | server, corpus | at least 13 min (computed) | tokens a second, tokens a round and ms a round for each number of streams, with a standard error over groups of texts | prompts. Its texts differ from those of sweeps recorded before this version |
| `draft_decisions.py` | What do a server's own draft counters say about four ideas for more tokens a round? | a server with [`PROVIDERONE_DS41_DRAFT_DETAIL=1` and `PROVIDERONE_DS41_DRAFT_RECORD=8`](../../docs/recipes/deepseek-v41-v100.md#diagnostics-never-for-serving-or-benchmarks), after some hours of use | seconds | a gain with two standard errors over groups of replies, and a verdict against limits written beforehand. It only reads `/stats`, so it may ask a server in use | speed itself: gains are computed from round times. An idea it recommends still needs its own test |
| `ab_judge.py` | Which variant in one server has the faster rounds? | a log of [`in_server_ab.md`](in_server_ab.md), numpy | seconds | each factor's effect with two standard errors, down to 0.1 to 0.4 % | quality; KV memory |

`fill_grid.py compare` and `sessions.py compare` take all runs at once and group them by the first letter of their labels
(`A1`, `B1`, `B2`, `A2`). The other `compare` commands take a reference and a candidate.

[`in_server_ab.md`](in_server_ab.md) and `in_server_ab.patch` let variants of a decode kernel take turns inside one server.
This is experiment code and is never merged.

### Forced decode: the quality gate

[`tools/quality_eval/forced_decode.py`](../quality_eval/forced_decode.py) needs no server. It loads the model itself on all
eight GPUs, so stop every server first. Build its long documents **once**; they are not stored in the repository, and without
them it stops before it touches a GPU:

```bash
python3 tools/quality_eval/build_corpora.py MODEL_DIR
```

| Command | Question | Time | A pass means | It cannot show |
| --- | --- | --- | --- | --- |
| `run MODEL_DIR OUT.npz` | How likely is known text, decoded in rounds of 6 to 40 rows? | 6 to 11 min after loading | (a recording) | |
| `rows MODEL_DIR OUT-PREFIX [--split]` | The same text behind prompts that were processed by different rules in one engine | 8 to 11 min after loading | (two or three recordings) | |
| `compare A.npz B.npz [--limit 0.002]` | Does B cost quality against A? | seconds | the upper end of the 95 % interval of the loss of all tokens is at most the limit | sampling, drafting, grammar and server faults. Groups, such as the first 64 tokens behind a prompt, are printed but not judged |

## You changed X: run these

First the CPU tests of the changed files, then the GPU tests of changed kernels, then these. The
[testing guide](../../docs/testing-methodology.md#2-which-tests-does-my-change-need) has the full table with speed tests and
limits.

| You changed | Run |
| --- | --- |
| Anything, on a new image | `smoke.py` |
| Host code that should not alter any number | `same_replies.py` between the old and the new server |
| The prompt encoder, the tool-call parser, structured output | `prompt_features.py`, `mixed_widths.py`, `tool_calls.py` |
| Which prompt rows run, prompt kernels, prompt chunks | `prompt_rows.py`, `draft_yield.py`, `forced_decode.py rows` and `run`, `prompt_turns.py` |
| The prefix cache, saved chats | `prompt_rows.py`, `prompt_features.py`, `prompt_turns.py --parts append` |
| Scheduling, priorities, admission | `prompt_rows.py`, `mixed_widths.py`, `prompt_turns.py`, `sessions.py`, `fill_grid.py` |
| A decode kernel, equal bits | `same_replies.py`, `mixed_widths.py`, then speed: `in_server_ab.md` or `decode_sweep.py` |
| A decode kernel, other bits; a KV or number format | `forced_decode.py run`, `mixed_widths.py`, `copy_rate.py`, then speed as above |
| Drafting: rows, acceptance, the drafter's context | `draft_yield.py`, `mixed_widths.py`, `decode_sweep.py` (tokens a second **and** a round) |
| Images | `smoke.py`, `prompt_features.py`, `prompt_rows.py`, `mixed_widths.py` |

If a check fails, run it on the old version too. If both fail alike, the change did not cause it.
