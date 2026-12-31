# Installation runbook

From an NVIDIA machine to a server that answers, and what to do when it does not. ProviderOne needs Linux, CPython 3.15.2 and a
supported NVIDIA GPU.

1. Choose the [deployment guide](README.md#build-and-run-the-nvidia-container) for your GPU and host. It builds the container.
2. Choose the [recipe](docs/recipes/README.md) of your model. It names the checkpoint and the options.
3. Check disk space and free memory, download the checkpoint, start the server.
4. [Check the endpoint](#check-the-endpoint).

Every option is in the [reference](docs/fork-reference.md#configuration).

## Check the endpoint

Leave the server running and use another terminal:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":128}'
```

Use the ID that `/v1/models` returns if the server was started without `--name local-model`. Clients use the address
`http://127.0.0.1:8080/v1`. Reasoning can arrive separately from the answer. Streaming, tool calls and images are in the
[API reference](docs/api.md). A server with API keys needs `-H "Authorization: Bearer $PROVIDERONE_API_KEY"`.

<a id="dgx-spark"></a>

## NVIDIA GPUs

| GPU | Start here |
| --- | --- |
| DGX Spark/GB10 | [GB10 guide](deploy/gb10/README.md) |
| One discrete GPU, Ada or newer | [Discrete-GPU guide](deploy/discrete-gpu/README.md) |
| Eight V100s, DeepSeek-V4.1 | [Scripts and settings](deploy/v100/ds41/README.md) |
| Eight V100s, Flash Next or Gemma 4 | [V100 guide](deploy/v100/README.md) |

- The first start compiles kernels and takes minutes. Keep the container, or its cache directory, so that the next start does not.
- [Which model runs on how many GPUs, with how many requests at once](docs/fork-reference.md#gpus-and-streams).
- Most models draft tokens to decode faster. If a checkpoint has no draft head or you did not download its drafter, the start says
  so; `--no-drafts` runs without one.
- An installation without the container needs matching versions of CUDA, Torch, Triton and a compiler. There is no
  `providerone[cuda]` extra that would bring them ([source installation](docs/fork-reference.md#source-installation)).

### Two hosts

Qwen3.8-27B, Flash Next (affine checkpoints) and Nemotron can share a model between two hosts, and GLM needs at least two GPUs.
Both hosts need the same ProviderOne, checkpoint, drafter and options. Start rank 1 first, then rank 0:

```bash
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --tp 2 --rank 1 --master 192.0.2.1
providerone serve TensorFold/Qwen3.8-27B-MLX-4bit --tp 2 --rank 0 --master 192.0.2.1 --name local-model --host 0.0.0.0
```

A container needs the network devices and permission to lock memory. Add these to `docker run`, and the options above after `serve
MODEL`:

```text
--ipc=host --network host --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK
```

- Replace `192.0.2.1` with an address of rank 0 that rank 1 can reach. The port is 29551 (`--master-port`).
- **The link has no login.** Keep it on a private cable or network, or open the port to the other host only.
- If the hosts choose the wrong network, set `NCCL_SOCKET_IFNAME` and `NCCL_IB_HCA`. Two DGX Sparks on their direct cable show two
  devices for one port; name both: `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1`. With `rocep1s0f1` alone, the 27B read a 7k-token prompt
  about 8% slower in our runs, and decoded at the same speed.
- NCCL comes from the active Python's `nvidia.nccl` package, then from Torch, then from the system. A package that is there but
  does not load stops the start: repair it, or set `TF_NCCL_LIB=/absolute/path/to/libnccl.so.2`.
- "Address already in use" after a restart means that an old server still listens, or that an old connection has to expire. The
  server does not switch to another port by itself.

Several GPUs in one host are started by `tools/launch_cuda_tp.py`, see the [V100 guide](deploy/v100/README.md). To put only the
experts of Flash Next on further GPUs of a host, see [expert
ranks](docs/records/desktop-report-remediation.md#same-host-expert-ranks).

### Managed RTX CUDA installation

The container keeps Torch, Triton and the CUDA libraries in a protected part, with pinned versions
([foundation](deploy/gb10/foundation.md)). Do not install another Torch or CUDA wheel into it. `providerone update` refuses to
change it: build a new image instead.

In an environment of your own you choose the versions, and nobody has tested your combination. On a GPU that other jobs use, limit
the memory (next section).

## Memory and context

Without `--context`, the server takes the largest window that fits (GLM at most 2,051 tokens, Nemotron at most 16,384). A number
that does not fit stops the start. Then use a shorter context, a shorter reply limit, a smaller KV format or a smaller checkpoint,
or [keep experts in system memory](docs/recipes/ram-experts.md).

| GPU | What the server may use |
| --- | --- |
| Discrete | The card's free memory less a tenth of the card, at least 4 GiB |
| Unified (DGX Spark) | The host's available memory less a tenth of RAM, at least 4 GiB |

| Variable | Changes |
| --- | --- |
| `PROVIDERONE_MEMORY_RESERVE_GIB` | What stays free, at least 2 |
| `PROVIDERONE_CUDA_MEMORY_RESERVE_GIB` | The same for a discrete card only, down to 0 |
| `PROVIDERONE_CUDA_MEMORY_LIMIT_GB` | The most that the server uses, in GiB |

```bash
PROVIDERONE_CUDA_MEMORY_LIMIT_GB=31 providerone serve nvidia/Qwen3.8-27B-NVFP4
```

With too little left free, requests can end with CUDA errors in the middle of a reply, and on a unified GPU the whole host can
freeze. Lower a reserve only with room to spare. The size of the model's files is not the
size of the process: KV cache, workspace and compiled kernels come on top
([context](docs/fork-reference.md#context-rope-and-yarn), [KV formats](docs/fork-reference.md#kv-cache-formats)). Measured sizes
are in the [archive](docs/records/measurement-archive.md).

## Updating

Build an image from the newer commit, replace the container, and keep the old image until the new one has answered a real request
([update](docs/fork-reference.md#update)). A `git pull` or a package installation changes nothing in a container that runs.

`providerone update --check` looks for published releases of this fork only. Upstream's changes are merged as
[CONTRIBUTING.md](CONTRIBUTING.md#pulling-upstream-changes) describes.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Command not found | Is the installation's environment active? |
| Download fails | Repository ID, access rights, free disk space |
| `info` works but `serve` downloads | `info` reads only the configuration |
| Checkpoint rejected | [Weight format, family and draft head](docs/fork-reference.md#supported-models-and-formats). An unknown architecture needs [a new family](docs/recipes/adding-a-cuda-family.md); it cannot be forced to load |
| Out of memory at the start | [Memory and context](#memory-and-context) |
| Client cannot connect | Is the process running, does `/health` answer, are address, port and model ID right? In a container: `--host 0.0.0.0` and a published port |
| HTTP 401 | The server has [API keys](docs/api.md#api-keys) |
| HTTP 503 | The server is stopping, or `--max-pending-requests` is reached. The reply names how long to wait |
| Two hosts wait for each other | Network between them, port 29551, NCCL devices, equal options |
| The start stops after `loading …`, GPU idle | Another process may be compiling. `kill -USR1 <pid>` prints every thread's Python stack; look at the extension's build path and its builder. Stop the start that owns the lock before you try again. Do not delete the lock file: Torch releases the lock when its owner exits, and the file stays by design |
