# Run DeepSeek-V4.1 on eight V100s

These scripts start the server with the settings that are in daily use. How it works and what was measured: the
[recipe](../../../docs/recipes/deepseek-v41-v100.md). Building a release, testing and rolling back: the
[release guide](../../../docs/development/releasing.md).

| File | Use |
| --- | --- |
| [`ds41.env.example`](ds41.env.example) | the settings that all scripts read: paths, port, memory |
| [`build.sh`](build.sh) `TAG [COMMIT]` | makes the image of a commit |
| [`kernels.sh`](kernels.sh) `IMAGE` | compiles the CUDA kernels before a start |
| [`serve.sh`](serve.sh) `NAME IMAGE [OPTIONS]` | starts the server and waits until it answers |
| [`release.sh`](release.sh) `OLD NEW IMAGE [TEST COMMAND]` | replaces a running server, and goes back if the new one does not start |

## What you need

- Eight V100-SXM2 with 32 GB each, in two NVLink groups of four. Other layouts start, but nothing here was measured on them.
- About 230 GiB of free host memory for the settings below. With less, lower `DS41_HOST_BYTES`: the Engram table alone needs 103 GiB,
  and the rest holds idle chats.
- The [host settings](../../../README.md#required-host-settings-for-deepseek-v41-on-v100). They matter: without them the kernel moves
  pinned memory around all the time.
- A TensorFold V100 image with the media layer: [V100 guide](../README.md), [media layer](../media-foundation.md).

## The model folder

The server reads a small folder with the tokenizer and one `config.json`; the large files can lie elsewhere.

| File | Where it comes from |
| --- | --- |
| `config.json` | the base model's, with the entries below added |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | the base model. Copy them; links that leave the folder are refused |
| the GGUF shards and the vision file (`mmproj`) | a GSQ-RCO IQ2_XXS build with an **IQ4_NL** Engram table; other Engram formats are refused |
| `exp_probs_b_vl.f32` | the router's bias for image rows, 40 x 384 FP32. The command below makes it from the 1214 shards |
| the DSpark drafter | one GGUF file, given with `--drafter` (`DS41_DRAFTER`), not in `config.json` |

In use here: the seven IQ2_XXS shards, the `mmproj` file and `DeepSeek-V4.1-Flash-1214-DSpark.gguf`, all from
[AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF);
tokenizer and `config.json` from [the base model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). What is in them:
[the model](../../../docs/recipes/deepseek-v41-v100.md#the-model).

Added to `config.json` (absolute paths; the scripts mount `DS41_MODELS` at the same path in the container):

```json
"quantization_config": {"quant_method": "gguf"},
"gguf_file": "/srv/models/ds41-1214-gguf/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf",
"engram_file": "/srv/models/ds41-1214-gguf/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf",
"mmproj_file": "/srv/models/ds41-1214-gguf/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
"vision_bias_file": "/srv/models/ds41-1214/exp_probs_b_vl.f32"
```

`engram_file` names one of the backbone's own shards when the Engram table is part of the backbone, as in the 1214 builds.

The bias file, once you have an image (no GPU needed). It must print `710b1126...eacf843d`, the value of both checkpoints:

```bash
docker run --rm -i --network none -v "$DS41_MODELS:$DS41_MODELS:ro" --entrypoint /opt/venv/bin/python "$IMAGE" - \
  /srv/models/ds41-1214-gguf/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf > exp_probs_b_vl.f32 <<'EOF'
import sys
from tensorfold.gguf_file import GGUFCheckpoint

tensors = GGUFCheckpoint.open(sys.argv[1]).tensors
for layer in range(40):
    bias = tensors[f"blk.{layer}.exp_probs_b_vl.bias"]
    with open(bias.path, "rb") as shard:
        shard.seek(bias.offset)
        sys.stdout.buffer.write(shard.read(bias.nbytes))
EOF
sha256sum exp_probs_b_vl.f32
```

## Start it

```bash
cp deploy/v100/ds41/ds41.env.example /etc/tensorfold/ds41.env     # outside the repository; then edit the paths
set -a; . /etc/tensorfold/ds41.env; set +a

deploy/v100/ds41/build.sh   tensorfold-v100:ds41-mine              # image of the checked-out commit, about 3 minutes
deploy/v100/ds41/kernels.sh tensorfold-v100:ds41-mine              # compile the kernels, no GPU needed
DS41_DRY_RUN=1 deploy/v100/ds41/serve.sh ds41 tensorfold-v100:ds41-mine      # prints the command, starts nothing
deploy/v100/ds41/serve.sh ds41 tensorfold-v100:ds41-mine           # starts and waits until it answers
python3 tools/ds41_checks/smoke.py --url http://127.0.0.1:8000     # known answers
```

Stop it with `docker stop -t 305 ds41`. The server then saves its chats; a shorter time kills it in the middle.

## The settings, and when to change them

`serve.sh` names every setting. A launch without them gets the same speed settings by itself
([flags](../../../docs/recipes/deepseek-v41-v100.md#flags)); the folders, `--vision` and saved chats are its own.

| Setting | Value | Change it when |
| --- | --- | --- |
| `--parallel` | 16 | rarely. It limits the requests that run at once; more of them wait in line. Drafting works up to 12 streams |
| `--context` | 1048576 | never for speed: short chats do not pay for a large context |
| `--kv-full-windows` | 1 | never here: the pool is shared, and this only guarantees that one chat can use the full context. DSpark refuses to start without the option |
| `--kv-dtype` | `rotorquant-iso64-norm4-h64` | never: 4-bit pages and 8-bit window rows hold several times more than the native format at the measured quality |
| `--expert-tensor-parallel-size` | 4 | only for more KV memory at lower decode speed (2 or 1; not tuned further) |
| `--expert-balance-state` | a file in the state folder | keep it. The server learns which experts are busy and moves them at most once an hour; the file keeps that over restarts |
| `--draft-method dspark --mtp-drafts 5` | on | off only for comparisons. The rows of a round follow measured tables, no tuning variables are needed |
| `--prefix-host-bytes` | 137438953472 (128 GiB) | your host memory is smaller. For all eight ranks together |
| `--prefix-pin-ttl`, `--prefix-pin-slots` | 300 s, 16 | your clients pause longer between turns of one chat and send a session id |
| `--kv-persist-dir` | a folder on a fast disk | leave out to start empty each time. Holds users' chats: protect it |
| `--embedding-model`, `--rerank-model` | off | you want `/v1/embeddings` or `/v1/rerank` too: set `DS41_EMBEDDING_MODEL=default`, `DS41_RERANK_MODEL=default` in `ds41.env`. The first start downloads the two models (2.7 GB) into the state folder; if `release.sh` makes that start, nobody is served meanwhile. They take about 6% of the chat memory ([recipe](../../../docs/recipes/embedding-and-reranking.md)) |
| `--vision` | on | leave out to save about 118 MiB a GPU |
| `--temperature`, `--top-p`, `--max-tokens` | 1.0, 1.0, 262144 | defaults for requests that do not send them |
| `--host` | 127.0.0.1 | 0.0.0.0 only on a trusted network: the server has no TLS. Set `TENSORFOLD_API_KEY` in `ds41.env` to ask for a key ([API](../../../docs/api.md)); `release.sh` keeps it, but not options that you add to `serve.sh` by hand |
| `OMP_NUM_THREADS` | 1 | never: more threads fight with the eight ranks' own |

Do **not** set `TENSORFOLD_DS41_EXPERIMENT_*` in normal use. They exist for tests, and the built-in values are the measured ones.

## Check that it runs well

- The start is done when the log says `serving deepseek-v4.1-flash at ...`. The lines before it show the KV pool (161,045 pages here),
  the draft rows (`DSpark verify rows ...`) and whether saved chats were restored or discarded.
- `curl -s localhost:8000/stats` shows `server.source_revision` (the commit of the image), the pool, and accepted drafts.
- Compare with the [measured speeds](../../../README.md#measured-performance-and-tested-hardware). `tools/ds41_checks/decode_sweep.py`
  measures the time of a round on your machine. Lower power limits make rounds longer.

If something is wrong: [symptoms and causes](../../../docs/development/releasing.md#6-when-something-goes-wrong).

## Status

`serve.sh` gives exactly the options of the running production server (compared on 2026-12-25). `build.sh` built its commit with the
same files, and `kernels.sh` its 22 kernel modules. Starting a server through `serve.sh` and the whole of `release.sh` were tested with
stand-ins for `docker` only, not yet on the GPUs.
