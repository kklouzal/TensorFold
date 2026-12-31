# Variants that take turns inside one server

**This is experiment code. It is never merged.** `in_server_ab.patch` adds it to the DeepSeek-V4.1 engine at commit
`9fcee292`. The original ran on the eight GPUs on 2026-12-23 and 2026-12-24 and decided several kernel changes. This copy is
rebased on `9fcee292` and cut down to its general part. That commit is from before the project's change of name, so the patch
and its variables use the old name. It applies, compiles and passes the CPU tests of the verify graph,
but it **has not been run on GPUs**. Check it with a control variant (below) before you trust a result.

## Why

Two server processes with the same code differ by more than most kernel changes gain: another expert placement, other
prompts side by side, another temperature. Here one process holds the captured graphs of every variant, and the variants
take turns every eight frames. They share everything except the change, so effects of 0.1 to 0.4 % can be seen.

## What the patch does

| File in `src/tensorfold/families/deepseek_v4/cuda/` | Change |
| --- | --- |
| `ab.py` (new) | reads the variables below; `on(name)` for your code; `turn(sequence)`; rank 0's log |
| `dspark_serving.py` | builds each variant's own verify shapes |
| `dspark_graph.py` | captures them; picks the shape of the variant whose turn it is; logs each frame on rank 0 |
| `engine.py` | takes 160 MiB for each extra variant out of the KV memory on every GPU |

Frames are numbered alike on all ranks, so all ranks replay the same variant without a message.

## Make an experiment

```bash
git switch -c my-experiment 9fcee292            # a branch of your own, never merged
git apply tools/ds41_checks/in_server_ab.patch  # the file must exist on that branch: copy it there first if it does not
```

On another commit, `git apply --3way` may need a hand. Then put the change behind a name:

```python
from . import ab

kernel = new_kernel if ab.on("fast") else old_kernel     # read while the frame is captured
```

A captured graph keeps what was chosen at capture time. So `ab.on` must be asked in code that runs **during** the capture (or
while the variant's shapes are built), not once at import. Native code can read the variable `TENSORFOLD_DS41_AB_ON` with
`getenv` while it records: it holds the names of the current variant, joined by `+`.

## Variables

| Variable | Meaning | Default |
| --- | --- | --- |
| `TENSORFOLD_DS41_AB` | the variants, separated by `~`; names joined by `+` are factors that are on together; `rows:TABLE` runs another table of row counts instead | `base` (no experiment) |
| `TENSORFOLD_DS41_AB_BLOCK` | frames of one turn | 8 |
| `TENSORFOLD_DS41_AB_WIDTHS` | the numbers of streams that have variants; all other frames are the server's own | `1,2,4,8` |
| `TENSORFOLD_DS41_AB_END` | the variants get the index class that serves rows up to this position. Longer chats run the server's own frames, which the log counts as variant 0 | 1 (the narrowest class: chats up to 32,768 tokens) |
| `TENSORFOLD_DS41_AB_OUT` | rank 0's log file; without it nothing is logged | none |

The first variant is always the server as it is; call it `base`. Several factors in one run cost no extra time:
`base~a~b~a+b`. **Add a control:** a variant whose name no code asks for, such as `base~a~none`. Its effect must be within
three standard errors of zero.

## Run and judge

1. Start a test server with the variables set, never one that serves users. Its start prints one line for each variant with
   the number of its shapes and their memory.
2. Load it with steady streams at the widths of the experiment:

   ```bash
   python3 tools/ds41_checks/decode_sweep.py run AB sweep.json --corpus corpus.txt --groups 1:6,2:6,4:6,8:4 --window 25
   ```

   The sweep's own numbers mix all variants. Only the log separates them.
3. Judge the log with the same list of variants and the same block:

   ```bash
   python3 tools/ds41_checks/ab_judge.py ab.csv "base~a~b~a+b" --block 8
   ```

## Limits

- The log is written 512 frames at a time, once 1,024 are waiting. **The last 512 to 1,023 frames are never written.** Send at
  least 1,024 frames more than you want to judge.
- Each variant takes 160 MiB of KV memory on every GPU. A capture of many shapes can need more: compare the printed memory
  with that allowance, and raise `VARIANT_BYTES` in `ab.py` if it is larger.
- Only verify frames take turns. Prompt chunks and ordinary decode rounds always run the server's own code.
- Kernels that keep state between frames, KV formats and startup choices cannot be compared this way. Use whole servers
  in the order A B B A.
- It measures speed. Quality needs `tools/quality_eval/forced_decode.py` with the change switched on for good.
