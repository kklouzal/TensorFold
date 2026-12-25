# TensorFold documentation

| Area | Start here |
| --- | --- |
| **Developing TensorFold** | [Developer guide](development/README.md): [architecture](development/architecture.md), [testing](testing-methodology.md), [what was tried](development/experiments.md) and [before](development/experiments-before-1214.md), [performance engineering](development/performance-engineering.md), [open work](development/roadmap.md), [releasing](development/releasing.md) |
| Installation and first request | [Runbook](../RUNBOOK.md) |
| Model and backend compatibility | [Recipe index](recipes/README.md) |
| NVIDIA builds | [GB10](../deploy/gb10/README.md), [discrete GPU](../deploy/discrete-gpu/README.md), [V100](../deploy/v100/README.md), [DeepSeek-V4.1 on eight V100s](../deploy/v100/ds41/README.md) |
| API and client settings | [API reference](api.md), [vision and media](vision.md) |
| Serving configuration | [Serving profiles](serving-profiles.md), [expert cache](recipes/ram-experts.md), [context and KV formats](fork-reference.md#context-rope-and-yarn) |
| Remote server dashboard | [Control room](control.md) |
| Benchmarks and reproducibility | [Benchmark guide](benchmarking.md), [testing methodology](testing-methodology.md), [validation evidence](optimization-validation.md) |
| Recorded performance and earlier deployments | [Performance and status history](performance-history.md), [Fork reference](fork-reference.md#measured-performance-and-tested-hardware), [October qualification ledger](history/2026-10-07-qualification-ledger.md) |
| Release notes | [Changelog](../CHANGELOG.md) |
| ProviderOne architecture | [Canonical design](../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md), [implementation status](providerone/implementation-status.md); companions: [adaptivity review](../ProviderOne%20Implementation%20Docs/ProviderOne_Adaptivity_Review.md), [parallelism research](../ProviderOne%20Implementation%20Docs/ProviderOne_V100_Parallelism_Research.md), [SC117 memory and parallelism options](../ProviderOne%20Implementation%20Docs/SC117_Memory_and_Parallelism_Options.md), [experimental candidates](../ProviderOne%20Implementation%20Docs/Experimental_Optimization_Candidates.md) |
| Contribution and licensing | [Contributing](../CONTRIBUTING.md), [license](../LICENSE), [third-party notices](../THIRD_PARTY_NOTICES.md) |

Measurements in the reference and validation documents apply to their recorded
source, image, hardware, configuration, and workload.

## Reference and evidence catalogue

The documents below hold contracts, trial records and qualification evidence. In them, `/home/USER`, `GB10_HOST` and `V100_HOST` stand
for a private folder and private machines. The names were put in on 2026-12-25; nothing else in the records changed.
Each keeps the scope, source and status recorded in it; a trial or candidate
record is not a selected default unless the guides above say so.

### Checkpoints, configuration and caches

- [Checkpoint metadata and launch overrides](model-metadata.md) and its [local verification](model-metadata-validation.md)
- [Quantized checkpoints](quantization.md)
- [Flash Next positional profiles](position-profiles.md)
- [Measured SM70 execution profiles](execution-profile-manifest.md)
- [Packed affine expert cache](packed-expert-cache.md)
- [Kept-point prefix cache: lookup index and value scoring](deepseek-v41-prefix-cache.md)
- [Gemma shared-prefix cache](gemma-shared-prefix-cache.md)
- [Flash Next desktop memory and expert ranks](desktop-report-remediation.md)

### CUDA implementation contracts

- [Shared CUDA kernel contracts](cuda-kernel-contracts.md), with
  [B16 linear and prompt contracts](cuda-b16-contracts.md),
  [Qwen3.5 FP8 prompt admission](cuda-fp8-prefill-contracts.md),
  [Flash Next CUDA ownership](cuda-flashnext-lifecycle.md),
  [indexed checkpoint startup](cuda-indexed-header-startup.md),
  [Nemotron sampling](cuda-nemotron-sampling.md) and
  [native qualification evidence](cuda-extra-native-evidence.md)
- [Managed CUDA toolkit-state IO](cuda-managed-state-io.md)
- [Native descriptor ownership](fd-ownership.md)
- [Guarded GB10 controller IO](gb10-controller-io.md) and [progress IO](gb10-progress-io.md)

### Validation records

- [GB10 Flash Next NVFP4](gb10-nvfp4-validation.md), [NVFP4 loading and runtime compatibility](nvfp4-loading-validation.md),
  [smaller pretrained NVFP4](small-nvfp4-validation.md), [Qwen3.6 CT NVFP4](qwen36-ct-nvfp4-validation.md)
- [CUDA DFlash rejection sampling](rejection-sampling-validation.md)
- Gemma 4: [native NVFP4 on GB10](gemma4-cuda-validation.md), [E2B deployment](gemma4-e2b-validation.md),
  [DFlash logits-only graph](gemma4-dflash-graphs.md), [persistent CT global cache](gemma4-persistent-global-cache.md)
- Gemma 4 on eight V100s: [concurrent serving](gemma4-sm70-concurrency.md),
  [2026-11-15 throughput checkpoint](gemma4-sm70-throughput-20261115.md)

### V100 (SM70) adaptive development

- [Adaptive V100 source implementation and qualification](v100-adaptive-validation.md)
- [Flash Next on eight V100 GPUs](v100-flashnext-validation.md)
- [SC117 optimization closeout, 2026-11-15](verification-sc117-optimization-closeout-20261115.md)
- [1Cat-vLLM V100 optimization catalogue](onecat-friend-v100-optimizations.md)
- [Campaign evidence boundaries](campaign-evidence.md), [private observed graph demand](observed-graph-demand.md)
- Components: [software NVFP4](sm70-nvfp4.md), [process software binding](sm70-software-binding.md),
  [vision component](sm70-vision.md), [CPU media frontend](sm70-media-frontend.md),
  [compact unique indexer state](compact-indexer.md)
- GDN trials: [chunk64 numerical trial](gdn-chunk64-component.md), [target-prefill integration](gdn-chunk64-prefill-integration.md)
- Private owner-preparation trials: [descriptor upload ring](descriptor-upload-ring.md),
  [gathered sampling readback](gathered-readback.md), [owned native family](owned-native-family.md),
  [prepared M32 buffers](owned-prepared-m32.md), [canonical row sampling scratch](row-sampling-scratch.md),
  [Value8 32-State batch envelope](value8-c32.md)
- [Legacy design path](v100-adaptive-inference-design.md) (a pointer to the canonical ProviderOne design)

### History

- [October qualification ledger](history/2026-10-07-qualification-ledger.md)
- [Performance development pause, 2026-10-21](performance-pause-20261021.md)
- [Branch consolidation scope](history/branch-consolidation.md)
- [Development handoff checkpoint](history/development-checkpoint.md)
- [Packed Gemma 4 E4B integration ledger](history/packed-e4b-integration-ledger.md)

Machine-readable `verification-*.json` receipts are linked from the documents that cite them.
