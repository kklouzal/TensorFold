# Qwen3.8 Flash Next NVFP4 on a GB10

How to serve `dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4` (revision `be794b990578ef3031eccf9f28e675a289a09ee9`) with
[compose.nvfp4.yaml](compose.nvfp4.yaml). This profile ran as the GB10 service in October 2026. The GB10 serves Gemma 4 now
([GB10 guide](README.md)); both use port 8888 and most of the memory, so stop one before you start the other.

## The profile

| Setting | Value |
| --- | --- |
| Experts | resident, the checkpoint's own NVFP4 (W4A4) |
| Drafting | native MTP, six drafts, confidence 0.70; no separate drafter, no copied text |
| Requests at once | 4 |
| Context | the checkpoint's native 262,144 tokens, if memory allows (`--context 0`) |
| KV cache | RotorQuant 4-bit (`rotorquant-iso4`) for keys and values |
| N-gram tables | read from SSD (`--ple-on-ssd`) |
| Input | text, images, video |
| CUDA graphs | sized automatically |
| Host memory kept free | 8 GiB (`PROVIDERONE_MEMORY_RESERVE_GIB`) |
| Model names | `Qwen3.8-Flash-Next`, alias `flash-next-gb10` |

- The quantized KV cache changes output compared with BF16.
- Sampling, end tokens, chat template and reply length come from the checkpoint; a request can override them. Thinking is on by
  default.
- The four requests share one growing cache, so four full contexts are not promised to fit.
- The container has no limit for memory, swap, processes or CPU time. The 8 GiB reserve holds at startup and when the cache grows,
  but other programs on the host can still take that memory.

## Start it

1. [Prepare the host](README.md#prepare-the-host) and [build a runtime image](README.md#build-the-image).
2. Copy [nvfp4.env.example](nvfp4.env.example) to a file outside the checkout. Fill in the image ID, the complete model directory,
   a writable cache directory and the GPU UUID.
3. Start:

   ```bash
   docker compose --env-file /path/to/nvfp4.env -f deploy/gb10/compose.nvfp4.yaml config --quiet
   docker compose --env-file /path/to/nvfp4.env -f deploy/gb10/compose.nvfp4.yaml up -d
   docker compose --env-file /path/to/nvfp4.env -f deploy/gb10/compose.nvfp4.yaml ps
   ```

4. Check `/health` and one complete reply on port 8888, as in the [GB10 guide](README.md#start-the-service). Update and rollback
   work the same way, too.

## CPUs

The default CPU set is `0-19`, all cores, as in the measurements. A host service may give containers another set when they start.
Check the result after each start:

```bash
TF_CONTAINER_ID=$(docker compose --env-file /path/to/nvfp4.env -f deploy/gb10/compose.nvfp4.yaml ps -q providerone)
docker inspect --format '{{.HostConfig.CpusetCpus}}' "$TF_CONTAINER_ID"
```

A run on the ten fast cores (`5-9,15-19`) was not measured with this profile.

## What was measured

On the GB10 on 2026-10-18, with runtime source `297e8487`: 144.1688 and 144.2591 tokens/s for four requests together (two starts),
and 43.2399 and 43.3203 for one, with thinking off. Another configuration was slightly faster for one request. Replies with and
without drafting were equal, and images, video and strict tools passed.

- [Validation record](../../docs/records/gb10-nvfp4-validation.md): the comparison of four configurations, all checks and their
  limits.
- [Deployment receipt](history/receipts/deployment-nvfp4-20261018.json): the service of 2026-10-18.
- The images of 2026-10-18 used an older foundation (CPython 3.12). Today's pins were not measured with this profile.
