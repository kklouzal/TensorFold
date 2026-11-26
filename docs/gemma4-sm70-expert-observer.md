# Gemma 4 SM70 expert route observations

The shared SM70 observer uses the DeepSeek cadence and asynchronous snapshot
ownership. The caller supplies the CUDA device, durable history and routed
geometry. Gemma 4 26B-A4B uses 30 layers, 128 experts and eight selected IDs per
row. The observer receives global IDs from the target router before the physical
placement map transforms them. Rank zero owns the observation because all
eight ranks route the same logical rows.

## Serving integration boundary

- Use the same ordered stream for eager counts, graph replay, snapshot copies
  and resets. Graphs borrow the device count tensor and the sample mask. Keep
  their storage alive until their graphs retire.
- Call `sample(PREFILL, ...)` for a logical prompt pass, including an eager
  short prompt tail that uses decode arithmetic. Call `sample(DECODE, ...)`
  for a logical decode or DFlash target verification batch. Verification rows
  that the target evaluated represent work even when a proposal is rejected.
- Initialize captured row masks to false for all setup and warm-up runs.
  Restage the mask on each sampled batch to include only real rows. Set it to
  false on unsampled batches and for padded slots. Omit the mask only for an
  eager observation when all input rows are sampled work.
- Enable observations after all startup warmups. Call the pause hook after
  admission and the last accepted GPU work have drained. The hook retires the
  detached history write and records the remaining old-placement counts before
  moving any weight. Resume after publishing the new placement and its graph
  captures. Call `finish()` after the serving fence during normal shutdown.
- The caller handles an observer failure as a cohort failure. A call that
  raises during a snapshot, history mutation or placement drain does not grant
  permission to continue observing on that owner.

The owner hands detached CPU arrays to the shared history's `record`, `flush`
and `close` protocol. Device histograms avoid counting padded zero IDs, keep
prefill and decode separate, and hold at most one pending transfer and one
history write. The history owns rolling decay and durable placement epochs.

This component has no serving call site. Native verification must exercise
Gemma’s 30×128×8 layout, partial graph buckets, short tails, DFlash verification,
paused prefill, old-epoch draining and restarted history. Before enabling the
counter in serving, measure observer-off and observer-on runs at matched load
and verify their output and perplexity. In particular, a kernel that always
replays with an empty mask still imposes one launch per observed layer.
