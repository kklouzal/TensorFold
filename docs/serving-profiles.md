# Serving profiles for Flash Next on V100

A serving profile is a prepared JSON file that names a model, its context, its KV formats and its draft method. A server started
with `--serving-profile-root DIR` can switch to another profile in that directory **without a restart**: it lets running requests
finish, frees the old model and loads the new one in the same processes.

This is for **Qwen3.8 Flash Next GGUF (SC117) on eight V100s** with the adaptive runtime. That lane
has been paused since November 2026. Profiles were tested on the CPU with a fake loader. **A switch between profiles on eight real
V100s was never run**, so test one before you rely on it ([what is missing](#what-was-not-tested)).

| Task | Section |
| --- | --- |
| Write and check a profile | [Profile file](#the-profile-file), [prepare it](#prepare-a-profile) |
| Switch | [Select a profile](#select-a-profile), [what happens during a switch](#lifetime-and-structural-transitions) |
| Limits that a profile cannot change | [Queue and retention](#fixed-endpoint-fifo-and-retention-policy) |

## The profile file

A JSON object with exactly these keys:

| Key | Content |
| --- | --- |
| `schema`, `version` | `providerone.serving-profile`, `1` |
| `id` | The profile's name |
| `model_dir` | The local checkpoint |
| `options` | Engine options. `max_len` (prompt plus reply) is required. Others: `kv_dtype` and the ordered key and value formats, the highest draft `depth`, draft directories, execution bounds, `position_profile_manifest` |
| `api` | Optional defaults for requests: `served`, `aliases`, `default_thinking`, `sampling` (`temperature`, `top_k`, `top_p`, `min_p`), `max_tokens`, `reasoning_effort`, `thinking_budget`. What it omits comes from the server's start, never from the profile before |
| `artifacts` | `path`, `size` and SHA-256 of every file that the profile needs: weights, metadata, tokenizer, template, drafter |

- `depth` 0 turns drafting off. With a positive depth, `/v1/runtime` can still set `proposal_limit` to 0.
- These stay as the server was started, and a profile that names one is refused: processes and ranks (`tp`, `rank`, `master`,
  `port`), expert settings (`vram_experts`, `vram_experts_pin`), `vision`, `indexer_history`, `adaptive_sessions`, and the queue
  and retention limits [below](#fixed-endpoint-fifo-and-retention-policy).
- The hashes identify the files. They say nothing about quality or speed. A file that changes, or a new file that would be
  selected, makes the profile invalid.

### Longer contexts

`position_profile_manifest` names a [position profile](components/position-profiles.md), with a path relative to the serving
profile. It needs the TP8 layout with adaptive sessions; other layouts refuse it.

- `max_position_embeddings` is the native limit, not the highest that a profile may ask for: `"max_len": 524288` with
  `"yarn_factor": 2` asks for twice the native 262,144. That is a request, not a promise of quality.
- A YaRN factor of the target does not change MTP. An extended MTP context must name its own policy.
- DFlash2 keeps its native limit. DSpark takes no position profile.
- Combinations that are not supported are refused before anything loads; the server never picks another method by itself.

## Prepare a profile

Run the helper from the root of the repository in an environment with the pinned Torch. It checks the options against the model's
metadata, hashes all files and writes the profile in one step. It downloads nothing.

```bash
: "${TF_PROFILE_MODEL:?Set the existing local target input}"
: "${TF_PROFILE_ID:?Set the profile identity}"
: "${TF_PROFILE_OPTIONS:?Set the bounded options JSON file}"
: "${TF_PROFILE_OUT:?Set the new profile manifest path}"
: "${TF_MAX_WAITING_INPUT_BYTES:?Set the same FIFO input budget as startup}"
python tools/prepare_serving_profile.py \
  --tp 8 --adaptive-sessions \
  --model "$TF_PROFILE_MODEL" \
  --id "$TF_PROFILE_ID" \
  --options "$TF_PROFILE_OPTIONS" \
  --max-waiting-input-bytes "$TF_MAX_WAITING_INPUT_BYTES" \
  --out "$TF_PROFILE_OUT"
```

- The options file holds the `options` object, with `max_len` at least. `--api FILE` adds the `api` object.
- `--tp` and `--adaptive-sessions` describe the server that will load the profile. They are checked, not stored. Without them the
  helper prepares for one GPU.
- Pass every queue and retention flag that the server is started with. The server compares them again.

## Select a profile

Start the server with `--serving-profile-root DIR` and the [required limits](#fixed-endpoint-fifo-and-retention-policy). Then send
the profile's path relative to that directory:

```bash
curl -fsS http://127.0.0.1:8080/v1/runtime -H 'Content-Type: application/json' \
  -d '{"serving_profile":"flashnext/B.json"}'
```

Paths that leave the directory, also through a symbolic link, are refused. The endpoint uses the server's [API
keys](api.md#api-keys). The request can carry nothing else: no options, no repository and no download. The other fields of the
endpoint keep their meaning ([adaptive runtime control](api.md#adaptive-runtime-control)); `profile_manifest` registers measured
execution settings and is a different thing.

## Lifetime and structural transitions

1. Every rank checks the new profile while the current model still serves. If the check fails, nothing changes.
2. New requests get HTTP 503 with `Retry-After`. Requests that were prepared or queued stay with their model and finish or are
   cancelled.
3. The server frees the old model and everything derived from it, then loads the new one. It never holds two full models.
4. When all ranks are ready, the new tokenizer and model take requests. Kept prompts, measured execution settings and pending
   controls of the old model are gone.

`GET /v1/runtime` shows the configured, pending and effective profile, the stage, the number of requests that still hold the old
model, and errors. It answers during a switch, as do stored Responses.

| If this fails | Then |
| --- | --- |
| The check before the switch | The old model goes on serving |
| Loading after the old model was freed | The service is unavailable. Select a profile again; the processes stay |
| A GPU, a collective operation or a cleanup, in a way that leaves the state unclear | The server ends with an error on all ranks |

State that a [retention policy](#fixed-endpoint-fifo-and-retention-policy) keeps must end before a switch. Neither a stored
Response nor a new profile allows the server to delete it early.

## Fixed endpoint, FIFO and retention policy

These flags belong to the server's start. They are part of a profile's identity, so pass the same values to the helper and to the
server. Sessions with an implemented position profile are admitted first in, first out: stock MTP, no drafts, and DFlash2. DSpark
refuses the FIFO flags.

| Flag | Meaning |
| --- | --- |
| `--max-pending-requests N`, `--max-http-connections N` | Required, no default |
| `--max-waiting-input-bytes N` | Required for FIFO admission. Bytes of input that wait, or are reserved for running requests |
| `--max-waiting-input-bytes-per-principal N`, `--max-pending-requests-per-principal N` | Optional limits for each API key. They need configured keys |
| `--output-queue-tokens N` | Optional limit of tokens that wait for a slow client, for each request. No output is dropped |
| `--queue-timeout-s S` | Optional. A request that waited longer is refused |

**Retention** keeps the computed state of a session after its request. Without these flags, state ends with the request. For the
GPU, set the first three; for system memory, all seven. No value is guessed.

| Flag | Meaning |
| --- | --- |
| `--retention-tier gpu\|ram` | Where the state is kept |
| `--retained-sessions N` | How many sessions are kept, apart from those that run |
| `--retention-lifetime-s S` | How long, counted from the start and not from the last use |
| `--retention-ram-bytes N` | System memory for all kept sessions |
| `--retention-chunk-bytes N` | Size of one copy |
| `--retention-progress-bytes N` | Host memory for copies in flight, at least two chunks for each rank |
| `--retention-overlap-bytes N` | Additional GPU memory for each rank; 0 copies one after the other |

- Retained sessions do not raise the number of requests that run together, and they do not survive the process.
- Requests with a grammar (structured output, strict tools) are refused while their state would be retained.
- Stored Responses and Conversations (`--api-record-store` with `--api-record-limits`) keep text, not computed state
  ([API](api.md#durable-conversations-and-quotas)).

## What was not tested

- loading A, then B, then A on eight V100s, a refused load on one rank with a retry, repeated switches without memory left behind;
- cancellation and slow clients during a switch;
- output quality, context limits and speed of a selected profile, and images or video in it.

The flags, records and controls that exist are listed in the [SC117 qualification of October
2026](../deploy/v100/history/sc117-qualification-2026-10.md) and in the [V100 validation
record](records/v100-adaptive-validation.md).
