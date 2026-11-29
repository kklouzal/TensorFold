# Private DeepSeek PP2 decode result witness

`PipelineDecode` wraps the existing agreed-frame transport for a sequential,
target-only step. The coordinator supplies one canonical logical frame and an
ordered tuple of `DecodeRow(source, position, sampling)` values. `source`
is the flattened input row whose output head is scored. `position` is the
absolute position of the token to be selected. The token count, full vocabulary
width, score-row order, positions, and sampling policy take part in all-rank
agreement before either stage runs its callback.

The input stage's callback receives no boundary or score rows and returns its
outgoing deferred boundary. The output stage consumes its received boundary
and returns contiguous rank-ordered vocabulary shards for the requested
rows. Greedy rows reuse the compact maximum/ID/invalid-score packet and its
lowest-global-ID tie rule. Sampled rows use ordered full-vocabulary gathering
and the existing position-keyed CUDA sampler on the first output-stage rank.
The returned score is the selected token's raw FP32 logit.

Global rank 4 attaches token and logit receipts to its completion offer.
Global rank 0 publishes only after its own eager stage and all seven peers
finish the agreed frame. Other ranks wait for that publication verdict.
Successful completion removes the offers and the previous verdict. A failed
frame poisons the eager owner and the coordinator must retire the cohort
before attempting reuse. Model slot lifetime and the next token's broadcast
into a new agreed frame remain coordinator responsibilities.

Run the host-only witness with the pinned project Python environment and
`PYTHONPATH=src`:

```sh
python -B -m pytest -q tests/test_deepseek_v41_pipeline_decode.py
```

The witness uses an independent in-memory Store and fixed score shards. It
exercises exact greedy ties, the keyed sampler's position and policy
arguments, delayed input-stage completion, consecutive results and a
mismatched rank-4 feedback frame. The real sampler and native collectives
still require the eight-GPU gate. This is the eager correctness reference for
testing faster sampling or feedback paths.

## Native closed-loop tape

Use the [same eager actor, pinned tape, mounts and native image](local_pipeline_actual.md).
Add the two options below with fresh output and rendezvous ports:

```sh
--compare-transports --continuation-rounds 4
```

The bounded continuation accepts 2–4 rounds. It uses the original 33-token
prompt in two fresh slots. Slot 0 chooses greedily. Slot 1 samples at
temperature 1 with `top_p=0.95`, all vocabulary candidates admitted before
the nucleus cut, and seed `20261129`. After each nonterminal result, rank 0
publishes the two selected IDs and all ranks build the next causal frame
from them. Its absolute position and logical identity are checked during
the independent reduction. The fixture generates a fixed number of tokens
through any model stop tokens.

The added feedback and replay arms each build fresh stage-local targets.
Replay follows the generated transcript using the donor peer handoff and
does no token selection in the worker ranks. `continuation.json` is emitted
only after matching both arms' raw logit shards and wire digests, checking
the typed feedback for each round against replay's complete score rows,
and observing both slots retired on all ranks. The reducer checks greedy
with an independent full-vocabulary argmax and sampled choices with the
canonical CUDA sampler over complete replay rows after worker retirement.
The original two or three tape arms run without the additional work when
the continuation selector is absent. This fixed-loop diagnostic supplies
correctness evidence on its tape and leaves serving integration and
performance qualification to separate runs.

The two host-only transcript checks run from the same project environment:

```sh
python -B -m pytest -q tests/cuda/deepseek_v41/test_local_pipeline_continuation.py
```
