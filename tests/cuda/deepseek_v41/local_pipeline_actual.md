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

## Receipts

Keep `plan.json`, `hardware.csv`, `topology.txt`, all eight `rank-*.json`
receipts, and the 72 `*.f32` vocabulary shards. `verdict.json` is created
after verifying serialized same-layout prompt replay, allocation and
retirement of stage-owned state, and 24 matching sender/receiver wire
digests. It records all nine rows’ forced log probability and argmax,
actual checkpoint file incarnations and source identities. Verify the
archive commit and image ID recorded by the launcher alongside it.

Driver free bytes at setup and allocator peaks scope the observed tape.
The result is a native compute and transport witness for an eager,
target-only tape. The worker barriers and raw transfers serve attribution.
Production scheduling, sampled decoding, DSpark, sustained throughput,
teacher-forced corpus quality, and full-context capacity need separate runs.
