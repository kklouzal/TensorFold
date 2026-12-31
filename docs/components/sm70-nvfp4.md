# Software NVFP4 on V100

How Flash Next can read NVFP4 weights on a V100, which has no FP4 or FP8 units.

| | |
| --- | --- |
| Code | `src/providerone/families/qwen4_exp/cuda/sm70_nvfp4.py`, `sm70_nvfp4_weights.py`, `sm70_weight_manifest.py`, `src/providerone/cuda/sm70/nvfp4_*`, `tools/prepare_sm70_nvfp4.py` |
| Used | optional: only with `--family-manifest`. Compiled and tested on the CPU, no run on a V100 is recorded; the production checkpoint was GGUF |
| A change must keep | the order of scales and sums, and the refusal of every unknown format |

It imports a ModelOpt export, described by a manifest, into the same engine as the GGUF weights. It keeps the packed E2M1 bytes, the E4M3 scale of each 16
inputs and the direct `weight_scale_2` factor, and decodes small tiles to FP16 when they are used. Layers that the export leaves in floating point become FP16.
Images are refused.

The source recipe is deliberately explicit: known Flash Next operators,
ModelOpt direct global scales, supported group16 shards, and actual floating
exclusions. Unsupported FP8/MXFP8 projections, compressed-tensors reciprocal
scales, unknown transforms and unknown tensor roles fail before device
allocation. They are not silently cast or interpreted as another encoding.
The existing Blackwell/native NVFP4 routes retain their current behavior when
no family manifest is selected.

The numerical profile `nvfp4-e2m1-e4m3-fp16-fp32-v1` fixes FP32 scale arithmetic
in `(e2m1 * e4m3) * global` order, then FP16 operand rounding. Fixed M32/N64/K256
products and increasing K-tile sums accumulate in FP32. `--precision full`
disables declared activation quantization; it does not request expanded weight
storage. The result differs from the export's own W4A4 math, and its quality was not measured.

Prepare a manifest from complete, immutable local files. Supply the actual
source repository/revision and normalization convention: offset0 means stored
gamma; offset1 means a centered parameter to which the operator adds one. The
tool does not infer the convention from a publisher or weight means.

```bash
python tools/prepare_sm70_nvfp4.py "$MODEL_ROOT" \
  --repository "$SOURCE_REPOSITORY" --revision "$SOURCE_REVISION" \
  --norm-offset "$SOURCE_NORM_OFFSET" --linear-kernel reference \
  --expert-kernel reference --output "$FAMILY_MANIFEST"
```

Preparation hashes source tensors, config and actual default tokenizer/template
inputs with bounded host buffers. It validates the family tensor graph before
publishing a new manifest without overwriting an existing file. Reuse it for
the same source/recipe identity. Any changed file, recipe or transformation
requires new preparation. No import or
conversion runs on request admission. The first recipe pins the checkpoint's
default tokenizer/template; external overrides need a different implemented
profile.

Start the server:

```bash
providerone serve "$MODEL_ROOT" --backend cuda --family-manifest "$FAMILY_MANIFEST" \
  --precision full --kv-dtype fp16 --no-drafts \
  --max-pending-requests "$MAX_PENDING_REQUESTS" \
  --max-http-connections "$MAX_HTTP_CONNECTIONS"
```

TP1/2/4/8 sharding is admitted only when the manifest's heads, vocabulary,
expert widths and group16 boundaries support it. The existing launcher supplies
the normal rank/master flags. Unique histories still require the verified TP8,
two-global-KV-head geometry; other geometries retain their existing layout.
An external validated stock MTP companion uses the existing shared head and
MTP path. Unimplemented embedded-draft layouts remain an explicit refusal.

The engine prepares the new decode/GEMM workspace and measures its persistent
Torch/physical residency before solving capacity, then adopts that exact
workspace during import. Loader plans report source encodings, each rank's
retained bytes/shards, excluded conversions, host PLE mapping, bounded import
spans, matrix/expert workspace, and actual preparation observations separately.
Preparation exercises both FP16 and FP32 linear output entrypoints before its
memory observation.

The reference expert provider uses a bounded CPU selection snapshot and fixed
activation tiles. The separately named `--linear-kernel wmma` preparation choice
uses fused M32/N64/K256 FP16 shared tiles with FP32 accumulation, eliminating
the reference's per-tile decode/GEMM dispatches. `--expert-kernel device` uses
GPU CUB counts, stable members and actual group work tiles, with fused gate/up,
FP32 SiLU/product, FP16 activation storage and down WMMA. Nobody has compared the
kernels on a V100 yet.

Whole-forward CUDA graphs and execution profiles are refused with this format.
Encoded PLE rows reconstruct directly into FP16 through the existing mapped or
positional reader lifetimes; import streams every table's finite-range checks.

Retained weight parts and their storage bindings are immutable. Preparation
validates one shared workspace/device and excludes source/scratch aliases;
execution rejects overlapping input, selection or output storage before either
provider can mutate it. The source interval catalogue is built once, so output
validation does not scan all experts on each call. Hashing consumes at most the
opened file size plus one EOF byte and refuses changed input identity.
Embedding outputs also reject nonempty writes into retained table storage;
empty-row and ordinary fresh-output behavior is preserved.

A serving profile must include `family_manifest` and its `required_source_files()`
in its identity. A switch to other weights must free the old weights, workspace
and readers before it allocates new ones.
