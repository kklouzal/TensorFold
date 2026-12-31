# Tools

Commands for people who develop, measure or build ProviderOne. Most servers need none of them. The exceptions: `launch_cuda_tp.py` starts the
ranks on several GPUs, `generate_numa_seccomp.py` prepares a V100 container, and the production launch of the
[Flash Next Compose file for V100](../deploy/v100/README.md) runs `v100_execution_manifest.py` and `v100_owned_qualification.py`.

Each file starts with a text that says what it does and how to call it; most also answer `--help`.

## The ones you will use

| Task | Tool | Guide |
| --- | --- | --- |
| Start one rank for each GPU of a machine | `launch_cuda_tp.py` | [V100 deployment](../deploy/v100/README.md) |
| Check a DeepSeek-V4.1 server on eight V100s | [`ds41_checks/`](ds41_checks/README.md) | [testing methodology](../docs/testing-methodology.md) |
| Did the output quality change? | `quality_eval/forced_decode.py` (DeepSeek-V4.1), `quality_eval/quality_eval.py` (any server) | [output quality](../docs/testing-methodology.md#4-output-quality) |
| Speed over streams and prompt lengths, two servers compared | `matrix_benchmark.py` | [benchmark guide](../docs/benchmarking.md) |
| Agent sessions with many turns and tools | `agent_replay.py` | [agent-session replay](../docs/benchmarking.md#agent-session-replay) |
| Where does the time of a DeepSeek-V4.1 round go? | `ds41_profile.py`, then `ds41_profile_report.py` | [performance engineering](../docs/development/performance-engineering.md) |
| Decode speed of one stream, or of many | `bench_openai.py`, `bench_concurrent.py` | their help text |
| Time to the first token of cold prompts | `prefill_cold.py` | its help text |
| Summary of a server log by prompt length | `done_log_report.py` | its help text |

## Preparing files and containers

| Tool | Makes |
| --- | --- |
| `generate_numa_seccomp.py` | the seccomp profile that lets a V100 container bind memory to NUMA nodes |
| `ds41_kv_image_to_shared.py` | a saved DeepSeek-V4.1 chat cache in the form that `--prefix-host-shared` reads |
| `prepare_serving_profile.py`, `v100_execution_manifest.py` | [profiles of Flash Next](../docs/serving-profiles.md) and their execution manifests |
| `prepare_sm70_nvfp4.py`, `v100_mtp_prepare.py`, `v100_bitblas_prepare.py`, `build_flash_v100_forward.py` | inputs of optional V100 parts |
| `draft_vocab.py` | a smaller vocabulary for a draft head |
| `gb10_capture.py` | a frozen source and build input for a [GB10 image](../deploy/gb10/README.md) |
| `quality_eval/build_corpora.py` | the quality texts that this repository does not store |
| `generate_gguf_decode_tables.py`, `generate_gguf_mixed_fixture.py`, `generate_sm70_paged_descriptor.py`, `openai_spec_subset.py` | generated sources and test data. Change the generator, never its output |

## Simulations and measurements of one part

| Tool | Part |
| --- | --- |
| `prefix_retention_sim.py`, `bench_prefix_gc.py` | which chats the [prefix cache](../docs/components/deepseek-v41-prefix-cache.md) keeps; garbage-collection pauses with a large cache |
| `bench_ram_expert_policy.py`, `bench_ram_expert_startup.py` | [experts in host memory](../docs/recipes/ram-experts.md) |
| `bench_decode_round.py`, `flashnext_synthetic.py` | decode rounds of a synthetic Flash Next on one GPU |
| `bench_exl3.py` | the EXL3 linear layer against ExLlamaV3 |
| `shared_prefix_prompts.py`, `shared_prefix_load.py` | many requests that share one long prompt |
| `campaign_*.py` | benchmark, functional gates, KL and profile of the GB10 work ([what their records mean](../docs/records/campaign-evidence.md)) |
| `qualify_logprobs.py` | log probabilities of a served Flash Next |

## Tools of finished work

They produced the evidence in [`docs/records`](../docs/records/README.md) and are kept because their tests hold contracts and because
the results can be reproduced with them. **Do not start new work with them.**

- **SC117 on eight V100s (October to November 2026):** the other `v100_*.py` files. `v100_owned_qualification.py` is still the parent process of the
  [SC117 Compose launch](../deploy/v100/README.md#production-launch-compose-default).
- **Gemma 4:** `gemma4_cuda_*.py`, `gemma_e2b_bench.py`, `gemma_shared_prefix_*.py`.
- **GB10 operations:** `gb10_controller.py`, `gb10_progress.py`.

## Shared by other tools

`openai_protocol.py` (requests and streamed replies), `benchmark_output.py` (writes a result file in one step), `gb10_io.py`,
`worker_lifetime.py`, `quality_prompts.py`, `native_mapfile_cap_launcher.c`, `control/qualify.sh` (tests of the terminal monitor).

Results belong into `task-artifacts/`, which Git ignores, not beside the tools.
