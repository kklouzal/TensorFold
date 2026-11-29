# Native DeepSeek PP2 proposal and target-verdict witness

This private witness adds one real DSpark proposal and verification block to
the [native PP2 forced-verification recipe](local_pipeline_verify.md). It
uses the pinned long tape's first 127 tokens for each of one or two slots.
During ordinary PP2 prefill, the output stage extracts the actual layer
37–39 taps and inserts all committed prefix positions into its draft ring.
The opted-in proposal path uses the input stage’s GGUF embedding for NOISE
and anchors and the output stage's native TP4 FT head. Candidate IDs come
from that head.

Use the forced-verification fixture's immutable model and tape mounts, the
same native image, and an immutable DSpark FT bundle at `--draft`. The
eight GPUs and three rendezvous ports require the normal isolated native
test window. This command exercises the initial ETP4 mixed D3 profile:

```sh
/opt/venv/bin/python -B -u /source/tests/cuda/deepseek_v41/local_pipeline_proposal_verify.py \
  --tape /fixture/sources/tape.json \
  --tape-sha256 74c5d5fa697679f08cc01827cf7c04f9f62b488f0423454c5e57aec1c5aaa007 \
  --model /home/kklouzal/models/ds41-tf --draft /home/kklouzal/models/ds41-dspark-1017 \
  --out /out/native-proposal-etp4-d3 --port 30420 --etp 4 --depth 3 --lanes 2 --policy mixed
```

`--describe` reads the exact tape and prints the geometry without loading
CUDA. `--lanes 1 --policy greedy` and `--lanes 1 --policy sampled` select
single-row witnesses. `mixed` selects greedy slot 0 and seeded slot 1. The
sampled policy uses seed `20261129`, temperature 1, top-p 0.95 and top-k
disabled. The target supports ETP1/2/4 and depth 1–5 in the witness's source
configuration. The native draft keeps its own TP4 ETP4 placement.

Each proposal run must match a repeat at the same layout, shape, absolute
positions, anchors, and seed, with agreement across all four output ranks.
The accepted count is derived by the actual packed target verdict. A
per-lane room cap equal to depth guarantees a rejected suffix even when
all tested proposals match. Committed feedback becomes a rank receipt
only after every local restore fence completes. The final emitted token
is then used as the next target input at the committed position.

Separate donor arms replay the identical packed candidates and the accepted
prefix followed by that same continuation. The reducer requires exact
same-shape prefix and packed wire/logit bytes, and rederives each anchor and
emitted token from complete independent vocabulary rows. The forced actor's
window restoration and Engram/C2 ownership checks still apply. The accepted
prefix replay may use a different lane shape, so its follow-up score
differences are measured separately. Stage 1 checks the loaded FT identity
and rechecks file incarnations before the first embedding exchange. The
verdict retains the FT inventory, tap and ring hashes, candidate IDs and
committed emitted IDs.
This bounded witness leaves multi-round draft history and serving
performance for subsequent gates.
