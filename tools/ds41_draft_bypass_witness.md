# DeepSeek DSpark scheduler transition diagnostic

Run after the primary eight-cell measurement on a **separate fresh candidate
server**. The matrix already populated its server's prefix cache with these
exact C8 prompts. The diagnostic expects an isolated loopback server using
TP8/ETP4 with RotorQuant Q4, native 1M context, the matched page budget and
explicit `TENSORFOLD_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH=8`. Use
`--profile adaptive-32` for the default 32-lane adaptive catalogue,
`--profile adaptive-16` for the 16-lane adaptive catalogue, or
`--profile fixed-d4-16` for the 16-lane fixed-D4 catalogue. The diagnostic
checks the funded lanes, effective draft depth, and native verify widths
of the selected profile. Provide the source revision label actually exported
by that server. Record the parent launcher receipt with the hardware, checkpoint, image, draft policy and
memory. Do not overlap these requests with throughput measurement.

Use the same frozen plan and corpus used by the primary matrix. The helper
regenerates the exact C8 request group for each mode and verifies all prompt
hashes offline. Inspect both sets before serving.

```bash
python3 -m tools.ds41_draft_bypass_witness describe --mode greedy --plan "$plan" --corpus "$corpus"
python3 -m tools.ds41_draft_bypass_witness describe --mode sampled --plan "$plan" --corpus "$corpus"
```

On the fresh diagnostic instance run both modes in sequence. The two planned
prompt groups are distinct. Each request must report exactly 8,192 uncached
prompt tokens. Set the matched page-budget argument from the launch receipt
before starting the requests. Set `profile`, `revision`, and `pool_pages` to the
fresh server's measured configuration.

```bash
for mode in greedy sampled; do
  timeout --signal=TERM --kill-after=5s 300s \
    python3 -m tools.ds41_draft_bypass_witness run --mode "$mode" \
      --plan "$plan" --corpus "$corpus" --url http://127.0.0.1:18080 \
      --profile "$profile" --expect-revision "$revision" --expect-pool-pages "$pool_pages" \
      --out "$out/transition-$mode.json" || break
done
```

Slot 0 starts alone with a 2,048-token reply budget. It must produce a text
piece between two width-one stats observations in which committed verifier
rounds rise and the bypass count stays unchanged. Only then do slots 1–7
submit their cold prompts together, each with a 48-token reply budget. While
all eight are admitted and before any peer's terminal event, two high-width
stats observations must bracket further incumbent delivery, with rising
bypass rounds and equal verifier counters. After every peer's full SSE
response ends, width-one observations must again bracket incumbent delivery
with rising committed verifier rounds and no bypass increase. Missing a
phase produces a failed receipt and a nonzero exit. Polling and the longer
incumbent make this a correctness workload.

The receipt retains the three timestamp brackets, every stats sample and
each response's identity, terminal event, piece times, full returned token
IDs, usage and server diagnostics. Queue, lane and stream-context fields are
point-in-time observations. Stream-context lengths for filling requests can
reflect the full planned prompt. SSE text-piece times describe delivery and
the aggregate counters describe scheduler activity. They do not map tokens
to individual CUDA rounds or show that a prompt was paused at any particular
unit. This diagnostic does not issue cancellation. A native pause/cancel
claim would require a verified pause marker and an independent run.
