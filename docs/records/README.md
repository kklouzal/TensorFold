# Records

Evidence with a date: what was measured, tried and tested, on which source and which machine. **Nothing here is needed to use or change ProviderOne**; the
[guides](../README.md) say what is true today. Come here to see where a number comes from, or why something was dropped.

- "Now", "current", "pending" and "production" in a record mean its date. A result holds for the source, image, hardware and settings named beside it.
- Records are not updated. If one is wrong, correct it and say so in it; if it is outdated, change the guide.
- Until 2026-12-25 most of these files lay directly in `docs/`, `docs/history/` or `deploy/gb10/`. Their names did not change, so an old receipt that names
  `docs/NAME` means the file of that name here, in `trials/` or in `receipts/`.
- `/home/USER`, `GB10_HOST`, `V100_HOST` and `DESKTOP_HOST` stand for a private folder and private machines.
- To find a rejected idea quickly, use [what was tried](../development/experiments.md) and [what was tried before 2026-12-20](../development/experiments-before-1214.md).

"SC117" below is Qwen3.8 Flash Next in the SC117 quantization on eight V100 32 GB; that work has been paused since November 2026.

## DeepSeek-V4.1 on eight V100s

| Record | What it holds |
| --- | --- |
| [Development diary](deepseek-v41-v100-diary.md) | every step of the lane with its measurements, December 2026 |
| [Performance and status history](performance-history.md) | the same steps in short form, with Gemma 4 and shared features; until 2026-12-24 |

## Names

Until 2026-12-31 the project was called TensorFold. Its name was replaced in these pages, in the names of images, paths and settings too; an
image, a folder or a commit of that time still carries the old name. The [receipts](receipts) are kept as they were written.

## All models and machines

| Record | What it holds |
| --- | --- |
| [Measurement archive](measurement-archive.md) | results by model and hardware, September to December 2026, and the validation checkpoints |
| [Optimization validation](optimization-validation.md) | tests of optimizations and releases on GB10, RTX PRO 2000 and V100, October to December 2026. The outcome is in each section |
| [Loading NVFP4 weights](nvfp4-loading-validation.md) | ModelOpt NVFP4 experts packed on the GPU, AMD64 and GB10, October 2026. Adopted |
| [Settings read from the checkpoint](model-metadata-validation.md) | RTX PRO 2000, 2026-10-17. Adopted |
| [Rejection sampling for DFlash](rejection-sampling-validation.md) | CPU and GB10, October 2026. Adopted |
| [Native checks of six kernel groups](cuda-extra-native-evidence.md) | stricter input checks, RTX PRO 2000, October 2026. Adopted |
| [First CUDA integration](2026-10-07-qualification-ledger.md) | raw test log in shorthand, GB10 and RTX PRO 2000, 7 to 12 October 2026 |

## Gemma 4

| Record | What it holds |
| --- | --- |
| [26B on a GB10](gemma4-cuda-validation.md) | tests and trials since October 2026: heads, clipping, the prompt template of 2026-12-18. Several kernel variants were not selected |
| [26B on eight V100s, up to 32 requests](gemma4-sm70-concurrency.md) | November and December 2026. Adopted; the lane has been paused since 2026-12-20 |
| [First speed work on that lane](gemma4-sm70-throughput-20261115.md) | 2026-11-15. Adopted, without four-row drafting and the groupings G8 and G4 |
| [E2B on a GB10](gemma4-e2b-validation.md) | 2026-10-31. Served for a short time, then replaced by E4B and 26B |
| [Packed loading of E4B](packed-e4b-integration-ledger.md) | CPU tests, 2026-10-31. Merged and served, then replaced |

## Qwen

| Record | What it holds |
| --- | --- |
| [Flash Next NVFP4 on a GB10](gb10-nvfp4-validation.md) | 2026-10-18. Deployed, later replaced by Gemma 4 |
| [Flash Next on a desktop GPU](desktop-report-remediation.md) | experts in host memory, shared KV and expert ranks, RTX PRO 2000, 2026-10-17. Options, off by default |
| [Qwen3.6-35B-A3B NVFP4 with DFlash](qwen36-ct-nvfp4-validation.md) | RTX PRO 2000, 2026-10-17. Supported |
| [Qwen3.5-9B NVFP4](small-nvfp4-validation.md) | RTX PRO 2000, 2026-10-17. Works; strict tool calls are refused for its template |

## Flash Next on eight V100s (SC117)

| Record | What it holds |
| --- | --- |
| [First lane](v100-flashnext-validation.md) | October 2026. MTP depth 3 with INT8 KV was served, then replaced by SC117 |
| [Adaptive engine: component, memory and server tests](v100-adaptive-validation.md) | October to December 2026. TP8/ETP4 with owned kernels became the profile |
| [Adaptive engine: development status](v100-adaptive-development-status.md) | one entry for each increment, October to December 2026 |
| [From design to source](providerone-implementation-status.md) | which parts of the ProviderOne design existed in November 2026 |
| [Last three optimizations](verification-sc117-optimization-closeout-20261115.md) | 2026-11-15. All rejected, code removed |
| [Qualification procedures and open gates](../../deploy/v100/history/sc117-qualification-2026-10.md) | October and November 2026 |

## Trials

| Trial | What was tried | Outcome |
| --- | --- | --- |
| [Graphs to capture at startup](trials/observed-graph-demand.md) | the list of CUDA graphs taken from real demand | adopted for SC117 |
| [Native kernel family](trials/owned-native-family.md) | own kernels for small layer operations | adopted for SC117 |
| [Prepared 32-row panels](trials/owned-prepared-m32.md) | dense products in panels of fixed size | adopted for SC117 |
| [Two descriptor buffers](trials/descriptor-upload-ring.md) | uploads that do not wait for each other | off by default; its speed is not recorded |
| [Gathered readback](trials/gathered-readback.md) | reused host buffers for sampling results | off by default; its speed is not recorded |
| [Row-sampling scratch](trials/row-sampling-scratch.md) | reused GPU buffers for sampling | off by default; its speed is not recorded |
| [Value8 kernel for 32 requests](trials/value8-c32.md) | a wider recurrent-layer kernel | off by default; quality and speed are not recorded |
| [Recurrent layers in blocks of 64 rows](trials/gdn-chunk64-component.md), [for prompts](trials/gdn-chunk64-prefill-integration.md) | FlashQLA's kernels behind an own interface | off by default; quality and speed are not recorded |
| [DFlash graph](trials/gemma4-dflash-graphs.md) | a CUDA graph for Gemma 4's drafter, GB10 | equal output, off by default; speed never compared |
| [Persistent global cache](trials/gemma4-persistent-global-cache.md) | stored rotated keys for Gemma 4's global layers, GB10 | off by default; speed never compared |
| [SC117 benchmarks](trials/sc117-benchmark-trials.md) | how SC117 was measured, and grouped, packed and normalized attention trials | in each section |
| [Another 1Cat-vLLM deployment](trials/onecat-friend-v100-optimizations.md) | a survey of its V100 optimizations, 2026-11-14 | a list of ideas; the ones that were tried are in [experiments](../development/experiments-before-1214.md) |

## GB10 and foundations

| Record | What it holds |
| --- | --- |
| [Deployments of October 2026](../../deploy/gb10/history/deployments-2026-10.md) | Flash Next and the first Gemma 4 services. All replaced |
| [Foundation refresh, 2026-11-11](../../deploy/gb10/history/foundation-refresh-20261111.md) | CUDA 13.4.3 and newer Torch. Adopted on the GB10 |
| [ARM64 pins, 2026-12-01](../../deploy/gb10/history/foundation-refresh-20261201.md) | the pins in use |
| [Inputs of 2026-10-06](../../deploy/gb10/history/20261006/README.md) | replaced; tests still read them |
| [ModelOpt conversion of Gemma 4 E4B](../../deploy/gb10/calibration/EVIDENCE.md) | October 2026. Finished; quality on held-out text is not recorded |

## Project history

| Record | What it holds |
| --- | --- |
| [Merging and retiring 606 branches](branch-consolidation.md) | November 2026 |
| [Handover of the V100 work](development-checkpoint.md) | 2026-11-10 |
| [Pause of the GB10 speed work](performance-pause-20261021.md) | 2026-10-21; the work was resumed later |
| [What the campaign tools record](campaign-evidence.md) | the fields of `tools/campaign_*.py`, October 2026 |

[`receipts/`](receipts/) and [`deploy/gb10/history/receipts/`](../../deploy/gb10/history/receipts/) hold the raw results in JSON. The pages above link to them.
