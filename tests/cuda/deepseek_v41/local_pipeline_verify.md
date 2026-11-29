# Native forced DeepSeek PP2 verify and rollback

This private target-only witness supplies candidates and accepted input counts
from a pinned tape and command line. It uses the real TP4+PP2 input and output
stage owners, native RotorQuant Q4 cache, and the eight-rank verify/commit
receipts. It can exercise depths 1–5 and the target's ETP1, ETP2 and ETP4
layouts. Counts include the anchor. The evidence covers target verification
and rollback while proposal generation remains a separate gate.

Use the [same pinned image, immutable checkpoint mounts, tape and hardware](local_pipeline_actual.md).
Reserve the eight V100 devices and three free contiguous rendezvous ports.
Start the witness from the installed source archive:

```sh
/opt/venv/bin/python -B -u /source/tests/cuda/deepseek_v41/local_pipeline_verify.py \
  --tape /fixture/sources/tape.json \
  --tape-sha256 74c5d5fa697679f08cc01827cf7c04f9f62b488f0423454c5e57aec1c5aaa007 \
  --model /home/kklouzal/models/ds41-tf --out /out/forced-verify-etp4-d5 \
  --port 30420 --etp 4 --verify-depth 5 --verify-keep 5 0
```

Use `--describe` with the tape and forced counts to inspect the exact
workload without importing CUDA. The default keeps the first `depth`
inputs on slot 0 and zero on slot 1. Both start from the same 127-token
prefix. Candidate writes cross the 128-row window wrap and a ratio-two C2
boundary. The D0 actor and its closed-loop options remain independent.

Three fresh model arms use the same stage-local page grants. `pp2-verify`
scores all candidates in one agreed Step, commits the external counts, and
scores a forced continuation. `pp2-packed` uses the donor handoff and D0
with the full candidate Step at the same shape. `pp2-accepted` uses the
donor with only each slot's retained prefix, followed by the same continued
tokens. Every Step uses the actor's canonical stage-local physical page
table.

The witness checks all peer wire hashes, bitwise identical full-shape
packed logits, exact accepted/proposed and rejected/prior window bytes
across every owned layer, and preserved C2 partial bytes in a fully rejected
slot. Engram history and C2 committed positions must match the accepted
replay. The reducer checks that accepted IDs and causal positions are used
on the follow-up. The shorter accepted-prefix replay can use a different
lane shape, so follow-up logits, argmax and forced log probability are
reported as measured differences. This diagnostic makes no throughput,
quality-equivalence, or full-context qualification claim.

Retain the plan, eight rank receipts, raw score shards, hardware records
and `verdict.json`. Run the host-only packet/plan checks with the project's
pinned Python environment:

```sh
python -B -m pytest -q tests/cuda/deepseek_v41/test_local_pipeline_verify.py
```
