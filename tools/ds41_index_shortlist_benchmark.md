# Private physical TP8 publisher comparison

This diagnostic compares the current bulk gather and `select_gathered` with
the shortlist's complete local select, pack, gather and merge. It uses the
same finished FP16 K4 score shards and retains exact token and candidate block
IDs. It does not select a serving dispatch or measure model throughput.

## Cases and launch

Run from an immutable source archive of the benchmark branch in the pinned
SM70 image `sha256:67b43e682057318058042b1ddb403c1cdc82ed3a5a8524baafb448a1dd7d5c3b`,
with `/source/src` and `/source` on `PYTHONPATH`, and `/source` as the working
directory. Give the scheduled container exclusive use of all eight actual
V100s and host networking and IPC. Preserve the default host clocks and power
policy, the GPU rank order and the CPU placement across all four starts.
`launch_cuda_tp` accepts the existing sealed NUMA plan flags when the operator
uses that profile. Use read-only source and a fresh writable results volume.
The worker sets `TF_SMALL_GATHER_BYTES=0` so both arms use physical NCCL.
Set `TRITON_INTERPRET=0` and `OMP_NUM_THREADS=1`.

The registered cases use captured width 1,048,576 and the producer's
512-token and 2,048-block quotas. `k4-8k-b1` uses real retile scores at 8,192
visible positions. `k4-long-b1` scores 1,040,630 visible positions. These use
the same model-free packed K4 fixture as the native shortlist oracle.
`raw-8k-b8` and `raw-long-b8` use finite deterministic per-rank FP16 payloads
with ties at equivalent widths, with eight slightly ragged visible rows.
Score generation and hashing are outside both timed arms. The native
exactness tests are a separate gate and cover failed and exceptional inputs.

Inspect the plan without a GPU first:

```sh
/opt/venv/bin/python -m tools.ds41_index_shortlist_benchmark describe \
  --case k4-8k-b1 --mode graph
```

Run one case and one mode per result directory. Use the operator's reserved
loopback port, immutable archive SHA, actual image ID and scheduled wall
budget in the following native container command. The `timeout` is an outer
bound for cases such as a rank stuck in a native call. The rank supervisor
owns the rank processes and failure propagation.

```sh
for label in a1 b1 b2 a2; do
  mkdir "$OUT/$label"
  timeout --kill-after=30s "${NATIVE_LIMIT_S}s" \
    /opt/venv/bin/python -m tools.ds41_index_shortlist_benchmark launch \
      --gpus "$GPU_ORDER" --master-port "$PORT" -- \
      --out "$OUT/$label" --label "$label" --case k4-8k-b1 --mode graph \
      --source-sha "$ARCHIVE_SHA" --image "$IMAGE_ID" \
      >"$OUT/$label.log" 2>&1 || exit
done
/opt/venv/bin/python -m tools.ds41_index_shortlist_benchmark compare \
  --input "$OUT" --out "$OUT/comparison.json" --case k4-8k-b1 --mode graph
```

Each launch creates a fresh eight-process cohort. Keep all 32 rank receipts,
the two raw i32 output files per rank, all arm logs and the comparison. Each
receipt carries matching score-input and loaded-source digests, worker start
and completion epochs, rank affinity and the actual driver UUID/clock/power limit. Keep
the outer image and source archive receipts as well. Repeat in fresh ABBA
groups for the other case or for `--mode eager`. Graph mode warms the eager
operator and captures one complete selection. Capture failure ends the arm.
An eager result never substitutes for a missing graph arm.

## Interpretation

Every rank is synchronized before the timed batch. Every sample times eight
completions, including both selections and the collective. The interval uses
both local CUDA events and local host submit-to-completion time. Each sample
is checked outside the interval against exact raw output IDs. The protocol
reports the slowest rank for each sample, sample tails, both chronological
pair ratios and the existing session-level t intervals using fresh processes
as statistical units. A latency ratio below one favors the candidate. The
two timed metrics form the family within this case and mode. Sample tails
and uncertain intervals do not establish equivalence. No combined serving
verdict follows from this diagnostic.

Report per-rank input readiness, construction, eager warm-up, capture where
applicable, and timing allocation, reservation, peaks and endpoint free-memory
observations. The shortlist's named workspace is reported separately. The
capture and timing deltas include visible operator intermediates as well as
opaque PyTorch scratch and allocator effects. These counters do not isolate
Torch sort or top-k scratch. The input score shard and remaining loaded
communicator allocations are outside the shortlist's named workspace.
