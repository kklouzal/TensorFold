# Building, testing and releasing

How a change to DeepSeek-V4.1 on eight V100s gets from a merged commit to the server that people use, and back if something is
wrong. The same order applies to the other lanes; their commands are in the
[V100 deployment guide](../../deploy/v100/README.md) and the [GB10 guide](../../deploy/gb10/README.md).

The scripts are in [`deploy/v100/ds41/`](../../deploy/v100/ds41/):

| Script | What it does |
| --- | --- |
| [`ds41.env.example`](../../deploy/v100/ds41/ds41.env.example) | every path and setting the scripts need, explained |
| [`build.sh`](../../deploy/v100/ds41/build.sh) | the application image of one commit |
| [`kernels.sh`](../../deploy/v100/ds41/kernels.sh) | compiles the CUDA kernels ahead of a start, without a GPU |
| [`serve.sh`](../../deploy/v100/ds41/serve.sh) | starts a server with production's settings, for users or as a test arm |
| [`release.sh`](../../deploy/v100/ds41/release.sh) | replaces the running server, with GPU tests and an automatic way back |

Status on 2026-12-25: `build.sh` built commit `9fcee292`; its package equals production's file for file, except for the build
folder's name inside one helper library. `serve.sh` gives exactly the options of the running production container. `kernels.sh`
built production's 22 kernel modules without a GPU (175 s on six CPUs). `release.sh` and the start of a server through `serve.sh` were tested
only with stand-ins for `docker` ([test](../../tests/test_ds41_release_scripts.py)); the releases so far used private scripts with the same
steps. Watch the first real release with them.

## What the machine needs

| Item | Reference host |
| --- | --- |
| GPUs | 8 V100-SXM2-32GB, two fully connected groups of four; ECC on; 200 W limit each (300 W is the default) |
| Driver | 580.196.07 |
| CPU and memory | 2 Xeon Gold 6130, 372 GiB RAM, governor `powersave` |
| Pinned host memory | about 230 GiB: 128 GiB for idle chats and 103 GiB for the Engram table |
| Disk | the model files, and up to 128 GiB for saved chats |
| Kernel settings | [`vm.compaction_proactiveness=0`, `kernel.numa_balancing=0`](../../README.md#required-host-settings-for-deepseek-v41-on-v100) |

With less host memory, lower `--prefix-host-bytes`: idle chats are then computed again sooner; nothing else changes.
The power limit is that host's own choice. Use what your power supplies carry, and write the limit next to every measurement.

## 1. Build the image

```bash
set -a; . /path/to/ds41.env; set +a
git switch python-0.6 && git pull --ff-only
deploy/v100/ds41/build.sh providerone-v100:ds41-$(git rev-parse --short=8 HEAD)
deploy/v100/ds41/kernels.sh providerone-v100:ds41-$(git rev-parse --short=8 HEAD)
```

- The image holds one commit: `build.sh` refuses uncommitted changes. Commit documentation changes too before you build.
- Only the application changes. The base image (CUDA, PyTorch, Triton, media) stays the same. Building a base image is a separate
  task: [source foundation](../../deploy/v100/source-foundation.md), [media foundation](../../deploy/v100/media-foundation.md).
- Compiled kernels are stored under the hash of their source. Give tests and production **separate** `DS41_KERNELS` folders. When
  they shared one, a test build made production compile again for 45 s at its next start.
- To test GPU code before it is in an image, mount the worktree and set `PYTHONPATH`
  ([GPU tests](../testing-methodology.md#gpu-tests)). Before release, run the tests from the released commit.

## 2. Plan the test window

Tests need all eight GPUs, so the server is down while they run. Before you stop it:

1. Write down the rules: what is compared, which limits, what happens on a miss.
2. Build every image and compile every kernel that the window needs. Stop if a build failed.
3. Put everything into one script: take the GPU lock, stop the server, run, start the server again **in every case**.
4. Order the steps so that a cheap failure ends the window early: GPU tests, then quality, then served checks, then speed.
5. Tell the users, or wait for a quiet time. A stop saves the chats and takes about a minute; a start takes about two.

A sketch of such a script:

```bash
#!/usr/bin/env bash
set -uo pipefail
exec 9> /path/to/gpu.lock; flock 9
# Whatever happens, users get their server back. "docker wait" is for a stop that was interrupted: "docker start" does nothing before it ends.
trap 'docker rm -f ds41-test > /dev/null 2>&1; timeout 335 docker wait "$PRODUCTION"; docker start "$PRODUCTION"' EXIT
docker stop -t 305 "$PRODUCTION"

# GPU tests, one GPU each (docs/testing-methodology.md)
# forced decoding in the image of each version
# test arms: own port, own state, small host tier
DS41_PORT=8011 DS41_STATE=/srv/providerone/test-state DS41_KERNELS=/srv/providerone/test-kernels DS41_HOST_BYTES=17179869184 \
  deploy/v100/ds41/serve.sh ds41-test "$NEW_IMAGE" || exit 1
for check in smoke prompt_features prompt_rows mixed_widths; do
  python3 tools/ds41_checks/$check.py --url http://127.0.0.1:8011 || exit 1
done
```

Copy the saved expert placement (`expert-balance.json`) into the state folder of **every** arm, so that all arms run the same
placement. Delete an arm's saved chats afterwards: they are several GB each.

## 3. The release checks

Every release that changes code passes this list on its own image. Limits are in the
[testing guide](../testing-methodology.md).

| Step | Check | Passes when |
| --- | --- | --- |
| 1 | CPU tests of the changed files, compared with the base commit | no new failure |
| 2 | GPU tests of the changed kernels and of everything that calls them | all pass, no unexplained skip |
| 3 | `forced_decode.py`, new against the running version, unless every reply is bit-equal ([an image from before 2026-12-31](../testing-methodology.md#the-release-gate-deepseek-v41) needs the older tool) | upper end of the 95 % interval below +0.002 |
| 4 | `forced_decode.py rows` and the prompt pass, when prompts change | below +0.002; first 64 tokens below +0.01 |
| 5 | `smoke.py`, `prompt_features.py`, `prompt_rows.py`, `mixed_widths.py` | every line that the running version passes |
| 6 | `draft_yield.py`, when prompts or drafting change | tokens per round within the noise of the running version in every class |
| 7 | Speed: the method of the [testing guide](../testing-methodology.md#5-decode-speed) that fits the change | the rule written before the run |
| 8 | `prompt_turns.py` | nothing more than 5 % slower; p99 gap at most 200 ms |
| 9 | Server log | no `Traceback`, no `poisoned` verification state |
| 10 | Memory: KV pages, smallest free GPU memory in `/stats` | as before, or the change is stated |
| 11 | Independent review, documentation and changelog | merged |

## 4. Release

```bash
flock /path/to/gpu.lock deploy/v100/ds41/release.sh OLD_CONTAINER NEW_CONTAINER IMAGE
```

It compiles the kernels while the old server still runs, stops the old server, starts the new one, checks that it serves the commit
of the image, and runs the smoke test. If anything fails up to the commit check, the old server is started again. A failed smoke test leaves
the new server running (exit code 3): read its output, then decide. In the release of 2026-12-25 users were without a server for three
minutes (00:12:36 to 00:15:34 UTC).

The new server gets the settings of `serve.sh` and `ds41.env`. Options that somebody added by hand when the old server was started are not
repeated. For an API key, set `PROVIDERONE_API_KEY` to the server's keys: the script passes them on, and refuses to start a release if the old
server asks for a key that is not in it.

Afterwards:

- run `prompt_features.py` once against the live server at a quiet moment;
- read the start of the log: KV pages, draft rows, "loaded in", restored chats;
- look for `Traceback` and `poisoned` in the log after the first hour;
- write commit, image, time, KV pages and the rollback line into the ledger;
- keep the last containers for a rollback. Remove containers by exact name only, never by image or by pattern: production and tests may
  share an image.

## 5. Roll back

```bash
docker stop -t 305 NEW_CONTAINER && docker start OLD_CONTAINER
```

- **Always stop with `-t 305`** (for a 128 GiB host tier). On a stop the server writes its chats to disk. A shorter time kills it in the
  middle; the old image on disk stays valid, but the newest chats must be computed again. The launcher logs the time it needs
  (`launcher: shutdown grace`).
- **Saved chats carry a format number** (`KV_FORMAT` in
  [`target.py`](../../src/providerone/families/deepseek_v4/cuda/target.py)). A server deletes an image of another format at its start. So the
  first start of a release with a new format deletes the saved chats, and a rollback deletes the new ones. Chats are only computed
  again, nothing is lost for good, but every user waits once. Say so before such a release and get the operator's yes.
- **The expert balance file has a version too** (`_VERSION` in
  [`expert_balance_state.py`](../../src/providerone/families/deepseek_v4/cuda/expert_balance_state.py)). A new release rewrites an older
  file, and the old release then refuses to start with it. Copy `expert-balance.json` before the first start of such a release, and put
  the copy back for a rollback.
- Raise `KV_FORMAT` whenever stored KV bytes change their meaning. Do not raise it for changes of last bits.
- Two servers never share one state folder: the second one refuses to start.

## 6. When something goes wrong

| Symptom | Look at | Usual cause |
| --- | --- | --- |
| The server does not start | last 40 log lines; `nvidia-smi` for another process | GPUs not free; memory limits (`--ulimit memlock=-1:-1`, `IPC_LOCK`); model paths differ from `config.json` |
| The start takes minutes longer | the `startup (...)` line of rank 0, phase by phase | cold page cache; kernels compile (`extensions`); fragmented memory (`host-pin`) |
| Requests wait although lanes are free | `/stats`: `kv`, `totals.memory_waits` | more context in use than the pool holds; a pool that shrank |
| One stream much slower than before | `/stats`: `dspark` (accepted tokens, bypass rounds); expert imbalance | text that drafts badly; a prompt fills beside it; a new placement |
| All streams stop for seconds | gaps in the log's timing lines | an all-ranks step on the serving thread: pinning, compiling, garbage collection. Each of these has happened and was moved |
| Wrong or strange text | the same request alone, greedy, on the old and the new version | compare first; if both agree, it is the model |
| The whole machine stops | power supplies, `nvidia-smi` limits | load steps of eight GPUs at once |

Do not read users' chats to find a fault. Lengths, times and counters are in the log and in `/stats`; build a synthetic request that
shows the fault.
