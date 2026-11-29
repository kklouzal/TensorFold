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
