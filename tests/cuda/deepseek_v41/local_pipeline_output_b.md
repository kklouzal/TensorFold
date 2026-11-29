# Stage-0 DeepSeek output-B attribution

This private diagnostic runs the frozen TP8 and deferred TP4+PP2 target-only
tape. On each input-stage TP4 rank it intercepts one layer’s attention
output-B after `wo_a`. It uses the actual contiguous two-group projection
input for both calculations. The original 2,048-column dmv13 projection
continues downstream. Two 1,024-column dmv13 projections read the corresponding
GGUF columns and return separate FP16 partials, as in the TP8 group layout.
Both calculations use the full frame row count so the native small-row and
prefill dispatch boundaries match. The extra calls make these runs diagnostic
only for time and memory.

Use the CUDA 12.9 SM70 image
`sha256:67b43e682057318058042b1ddb403c1cdc82ed3a5a8524baafb448a1dd7d5c3b`,
the ordered eight-V100 185 W host roster, and a fresh immutable archive of the
diagnostic commit. Install the snapshot’s unchanged CPython ABI3 `_fd_owner`
extension in its `src/tensorfold` package. Bind the checkpoint read-only at
its canonical model, GGUF, and Engram roots. The historical model configuration
SHA-256 is `88fe328530cadc13d2e3a22ff8e0439c953c7382668b222f06ce1116248b17be`.
Retain the native library/cache
environment, host IPC and IPC lock from the existing PP2 container recipe.
Set `PYTHONPATH=/source/src` and `TRITON_INTERPRET=0`. Reserve three contiguous
free rendezvous ports and a fresh absolute output directory under the writable
artifact mount.

The tape is `sources/tape.json` in the staged
`h64-local-pp2-expanded-prefill-attribution-native-r2-185w` fixture. Its
SHA-256 is `74c5d5fa697679f08cc01827cf7c04f9f62b488f0423454c5e57aec1c5aaa007`.
The existing standalone launcher must be regenerated for this new source and
switch. The historical signed queue ticket remains tied to `ee02f6a1` and its
earlier hardware epoch. Inside the freshly staged native container run:

```sh
/opt/venv/bin/python -B -u /source/tests/cuda/deepseek_v41/local_pipeline_actual.py \
  --tape /fixture/sources/tape.json \
  --tape-sha256 74c5d5fa697679f08cc01827cf7c04f9f62b488f0423454c5e57aec1c5aaa007 \
  --model /home/kklouzal/models/ds41-tf --out /out/wo-b-etp4-layer0 \
  --port 30420 --etp 4 --attribute-output-b-layer 0
```

Repeat with `--etp 2` and `--etp 1` on separate fresh output paths to see if
that target layout changes the size of the common-input projection effect.
Compare against the uninstrumented tape of the same source, checkpoint, and
ETP to check that all original wire and logit hashes survive instrumentation.
The actor already verifies the paired wire transport and finite vocabulary
shards. Its attribution reducer verifies the raw capture identities before
calculating pair- and stage-level differences.

Each of 24 `output-b-stage0-*.npz` files contains FP16 projection inputs,
wide outputs, and the left and right FP16 partials at the frame’s forced-logit
probe rows. `output-b-attribution.json` records per-pair and all-group
numeric differences, including the fraction and magnitude of changes after
one final FP16 round. It uses exact offline FP64 summation to isolate the
local partition and rounding effect from the physical collective’s own FP32
operation order. A difference in this probe identifies a local numerical
source. Quantifying its full-model quality impact requires a separate
server-equivalent A/B and teacher-forced corpus.
