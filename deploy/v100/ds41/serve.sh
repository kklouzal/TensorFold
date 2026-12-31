#!/usr/bin/env bash
# serve.sh NAME IMAGE [SERVE OPTION ...]: starts DeepSeek-V4.1 on all eight V100s with production's settings and waits
# until it answers. Further options are appended to `providerone serve`; a repeated option overrides the one below.
#
# Needs DS41_MODELS, DS41_MODEL, DS41_DRAFTER, DS41_STATE and DS41_KERNELS (ds41.env.example). DS41_DRY_RUN=1 prints the
# command, one argument a line, and starts nothing. DS41_ENV="A=1 B=2" adds environment variables for experiments.
# PROVIDERONE_API_KEY, if set, goes to the server: requests then need one of its comma-separated keys.
# The GPUs must be free: stop the other server first, or use release.sh.
set -euo pipefail
former=$(compgen -e TENSORFOLD_ || true)       # an API key under the old name would be dropped here, and the server open
[[ -z $former ]] || { echo "serve.sh: these settings start with PROVIDERONE_ now: "$former >&2; exit 2; }
name=${1:?usage: serve.sh NAME IMAGE [SERVE OPTION ...]}
image=${2:?usage: serve.sh NAME IMAGE [SERVE OPTION ...]}
shift 2
models=${DS41_MODELS:?set DS41_MODELS} model=${DS41_MODEL:?set DS41_MODEL} drafter=${DS41_DRAFTER:?set DS41_DRAFTER}
state=${DS41_STATE:?set DS41_STATE} kernels=${DS41_KERNELS:?set DS41_KERNELS}
host=${DS41_HOST:-127.0.0.1} port=${DS41_PORT:-8000}
revision=${DS41_REVISION:-$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")}

# The embedding model and the reranker beside it (ds41.env.example). One that names no folder is downloaded from Hugging Face
# once, into DS41_STATE/huggingface; only then may the server use the network for models.
options=() offline=1
add() { [[ -z $2 ]] || { options+=("$1"); [[ $2 == default ]] || options+=("$2"); }; }
add --embedding-model "${DS41_EMBEDDING_MODEL:-}"
add --rerank-model "${DS41_RERANK_MODEL:-}"
set -- "${options[@]}" "$@"
if [[ " $* --" == *" --"@(embedding|rerank)"-model --"* ]]; then offline=0; fi
extra=()
for pair in ${DS41_ENV:-}; do extra+=(-e "$pair"); done
command=(docker run -d --name "$name" --restart no --gpus all --network host --ipc host --shm-size 1g
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 --cap-add IPC_LOCK --cap-add SYS_NICE --security-opt label=disable
  --stop-timeout "${DS41_STOP_TIMEOUT:-305}"
  -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e "HF_HUB_OFFLINE=$offline" -e HF_HOME=/state/huggingface
  -e PROVIDERONE_NO_UPDATE_CHECK=1
  -e PROVIDERONE_API_KEY -e PROVIDERONE_DS41_DRAFT_TRACE=1 -e "PROVIDERONE_SOURCE_REVISION=$revision"
  -e TORCH_EXTENSIONS_DIR=/kernels/ext -e TRITON_CACHE_DIR=/kernels/triton "${extra[@]}"
  -v "$models:$models:ro" -v "$state:/state" -v "$kernels:/kernels" -w /src
  --entrypoint /opt/venv/bin/python "$image" /src/tools/launch_cuda_tp.py --gpus 0,1,2,3,4,5,6,7 --
  "$model" --backend cuda --name deepseek-v4.1-flash
  --parallel 16 --kv-full-windows 1 --context 1048576 --kv-dtype rotorquant-iso64-norm4-h64
  --prefix-host-bytes "${DS41_HOST_BYTES:-137438953472}" --prefix-pin-ttl 300 --prefix-pin-slots 16 --kv-persist-dir /state/kv
  --expert-tensor-parallel-size 4 --expert-balance-state /state/expert-balance.json
  --draft-method dspark --drafter "$drafter" --mtp-drafts 5 --vision
  --temperature 1.0 --top-p 1.0 --max-tokens 262144 --host "$host" --port "$port" "$@")
if [[ -n ${DS41_DRY_RUN:-} ]]; then
  printf '%s\n' "${command[@]}"
  exit 0
fi

if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
  echo "serve.sh: a server already answers on port $port" >&2
  exit 2
fi
mkdir -p "$state" "$kernels/ext" "$kernels/triton"
# Free memory is compacted once before a start: without it pinning the host tier is several times slower.
sudo -n sysctl -q vm.compact_memory=1 2> /dev/null || echo "serve.sh: memory not compacted (needs sudo); see README, host settings" >&2
"${command[@]}" > /dev/null
for ((second = 0; second < ${DS41_START_SECONDS:-2700}; second += 3)); do
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
    echo "$name serves port $port ($revision)"
    exit 0
  fi
  if [[ $(docker inspect --format '{{.State.Status}}' "$name") != running ]]; then
    echo "serve.sh: $name stopped during its start; its last lines:" >&2
    docker logs --tail 40 "$name" >&2
    exit 1
  fi
  sleep 3
done
echo "serve.sh: $name does not answer after ${DS41_START_SECONDS:-2700} s" >&2
exit 1
