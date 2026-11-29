# Current DeepSeek stage-0 output projection attribution

The [eager tape](local_pipeline_actual.md) can compare the current TP4 attention
output projection at one input-stage layer with its original TP8 group cuts.
A TP4 rank receives a two-group FP16 input from `wo_a`. Both calculations use
those same inputs and the same bound GGUF projection columns. The ordinary
2,048-column `wo_b` continues downstream. Two independent 1,024-column native
dmv13 calls produce the original per-group FP16 outputs for attribution.
The calls use each frame’s full row count to keep the tested small-row and
prefill dispatches.

Use the current eager tape recipe, the same immutable model/configuration,
runtime image and exact tape. Add both options to its command:

```sh
--compare-transports --attribute-output-b-layer 0
```

The actor runs TP8, the independent donor PP2 control, and agreed-frame PP2.
The extra projection executes on the input stage of the agreed arm after
frame admission. Publication requires bitwise identical wire and logit
evidence between donor and agreed PP2. The default tape and ordinary
transport comparison retain their existing behavior. Repeat using layers
1–19 or other admitted expert degrees with separate output directories to
localize additional contributing operations.

Keep the 24 `output-b-stage0-*.npz` files in addition to the tape receipts.
Each contains the actual TP4 input, wider output, and two narrower partials
at the frame's forced-logit probe rows. `output-b-attribution.json` records
each rank pair and each probe row’s differences. It compares the exact FP64
offline sum of the four wide partials with that of the eight original
partials, before and after one final FP16 rounding. This holds the sum
arithmetic fixed while testing the effect of the native local projection
partition. The real collective's FP32 operation order is outside this
attribution. Extra operator calls make this run diagnostic for time and
memory. A measured difference identifies a local contribution on fixed inputs.
Full-model quality and performance of a replacement require separate gates.
