# Current-source DeepSeek TP4+PP2 eager tape

This target-only diagnostic compares TP8+PP1 and TP4+PP2 with the same
DeepSeek-V4.1 checkpoint, expert degree, RotorQuant Q4 cache, and token tape.
It uses the current repository sources with the pinned SM70 CUDA image.
The input stage sends the deferred layer-19 mHC operands to the matching
output-stage rank. Each rank owns its own physical page table. The sparse
topology is four fixed peers across two local TP4 NVLink groups.

## Native launch

Use an immutable archive of the diagnostic commit and place the unchanged
`_fd_owner.abi3-x86_64-linux-gnu.so` binary in its `src/tensorfold` package.
The host operator reserves the eight V100 devices and three contiguous
loopback rendezvous ports. Bind the model directory, effective `config.json`,
GGUF files and Engram read-only, using the same configuration for both arms.
Use the environment of image
`sha256:67b43e682057318058042b1ddb403c1cdc82ed3a5a8524baafb448a1dd7d5c3b`
with all eight GPUs, host IPC and networking, IPC lock, and sufficient
memlock. Set `PYTHONPATH=/source/src`, `TRITON_INTERPRET=0`, and writable
extension and Triton cache directories. Record the actual archive commit
and image ID with the output directory.

The tape is `sources/tape.json` from the `ee02f6a1` PP2 diagnostic fixture.
Mount it read-only at `/fixture/sources/tape.json`. Its digest pins the
original 8,192-token prompt, 33-token prompt, three paired forced decode
frames, and the prompt replay after slot retirement.

```sh
/opt/venv/bin/python -B -u /source/tests/cuda/deepseek_v41/local_pipeline_actual.py \
  --tape /fixture/sources/tape.json \
  --tape-sha256 74c5d5fa697679f08cc01827cf7c04f9f62b488f0423454c5e57aec1c5aaa007 \
  --model /home/kklouzal/models/ds41-tf --out /out/eager-etp4 \
  --port 30420 --etp 4
```

Repeat at `--etp 2` and `--etp 1` with fresh output directories and an
available port range. `--describe` checks the tape and prints a plan
without importing CUDA. The live diagnostic validates and records the
current CUDA UUID order, SM70 capability, peer NVLink layout, and driver and
power metadata. It reads the model’s native YaRN and candidate hierarchy
configuration. The tape uses a fixed 131,072-token target context.

Add `--compare-transports` and use a fresh `--out` directory to run three
arms in order: TP8, the original paired TP4 PP2 transfer, and TP4 PP2 with
all-rank host frame agreement. The third arm agrees the token count and
canonical bytes for each logical step. It prepares stage-local tables and
applies slot resets only after admission. The packet observer hashes the
actual receiver bytes before the mHC transition mutates the residual in
place. Both PP2 arms retain the exact role-local checkpoint load.

The process supervisor uses one deadline for the worker group. The archived
two-arm deadline is 1,800 seconds and the three-arm deadline is 2,700
seconds. The launch harness also needs an outer container deadline to
contain failures during spawn or uninterruptible native retirement.
Reserve an exclusive GPU window for a real run.

## Receipts

Keep `plan.json`, `hardware.csv`, `topology.txt`, all eight `rank-*.json`
receipts, and the 72 `*.f32` vocabulary shards. `verdict.json` is created
after verifying serialized same-layout prompt replay, allocation and
retirement of stage-owned state, and 24 matching sender/receiver wire
digests. It records all nine rows’ forced log probability and argmax,
actual checkpoint file incarnations and source identities. Verify the
archive commit and image ID recorded by the launcher alongside it.

With `--compare-transports`, keep all 96 vocabulary shards and all three
arm receipts per rank. `agreed_frame_matches_donor_wire_and_logits` is
emitted only after verifying all 24 paired transfers in each PP2 arm, the
donor and agreed-frame packet hashes for each pair and frame, and bitwise
agreement of both PP2 arms' complete forced score rows.

Driver free bytes at setup and allocator peaks scope the observed tape.
The result is a native compute and transport witness for an eager,
target-only tape. The worker barriers and raw transfers serve attribution.
Production scheduling, sampled decoding, DSpark, sustained throughput,
teacher-forced corpus quality, and full-context capacity need separate runs.
