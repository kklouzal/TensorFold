# Frozen 8K DeepSeek PP2 D0 batch witness

This diagnostic feeds actual matrix-plan prompts to eight V100 ranks in
TP4+PP2. It reconstructs each scheduler-independent sync cell’s exact
message and maps it through the native V4.1 chat template with thinking
disabled. Plan, corpus, tokenizer and template identities, the pinned
tokenizers version and every prompt’s 8,192 vocabulary IDs are checked
before either stage opens CUDA work. The native checkpoint's read-only
tokenizer must also match the frozen plan by SHA-256. Sampled cells retain
the matrix tool’s per-request seeds. The default sampled policy uses temperature 1,
top-k disabled and top-p 1. Supply `--top-p` to mirror another deployment
setting.

Use the same image, native extensions and immutable model bindings as the
[eager pipeline actor](local_pipeline_actual.md). Set
`PYTHONPATH=/source/src:/source` for the benchmark’s plan helpers. Bind the
frozen plan, its corpus and exact tokenizer directory read-only. Start with
C1 and C8 using 16 generated tokens. For example:

```sh
/opt/venv/bin/python -B -u /source/tests/cuda/deepseek_v41/local_pipeline_batch.py \
  --plan /fixture/plan.json --plan-sha256 "$PLAN_SHA256" \
  --corpus /fixture/corpus.txt --tokenizer /fixture/tokenizer \
  --mode sampled --concurrency 8 --repeat 0 --output-tokens 16 --top-p 1 \
  --model /home/kklouzal/models/ds41-tf --out /out/pp2-d0-c8-sampled --port 30420 --etp 4
```

`--describe` renders the selected real prompts and reports their token
hashes and per-lane seeds with no device execution. The schema admits
C1, C8, C16 and C32 as planned concurrency levels, and 5–512 generated
tokens. Stage-local capacity and operator behavior at each of those
native configurations still require measurement.

Each stage allocates exact local pages for every prompt plus its requested
output budget. A whole 8K prompt is handled at a time to stay within the
target's 8,192-token forward bound, while all slots retain independent
KV ownership. After the first-token choices, one eager decode frame
reads one current input token per active slot, with normal single-token
slot state on each stage. `PipelineDecode` gates every decision on both
stages and rank 0 shares only complete token vectors with the next frame.
The final token is returned as an output choice without a further target
input step. Reports record that exact committed input frontier.

The parent publishes one `verdict.json` by atomic rename after every rank
retires all its slots and passes the same input and generated-token trace
check. Rank 0 contributes selected raw logits and the transcript. The
decoder follows the matrix plan’s fixed-output `ignore_eos` behavior. The
native stage frame and page ownership make this a correctness witness, with
no reported rates. Prompt scheduling, HTTP admission and SSE, prompt and
decode overlap, precise queue metrics, and native 512-token capacity and
correctness for each cell still need integrated service tests. Multi-round
speculative history and verification use separate gates.
