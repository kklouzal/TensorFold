#!/usr/bin/env bash
# release.sh OLD NEW IMAGE [TEST COMMAND]: replaces the running container OLD by a new container NEW of IMAGE.
#
#   1. compiles the new kernels while OLD still serves;
#   2. stops OLD (it saves its chats) and keeps it for a rollback;
#   3. runs TEST COMMAND, if given, while the GPUs are free (GPU tests of the release);
#   4. starts NEW, compares the commit it reports with the image's, and runs tools/ds41_checks/smoke.py.
#
# A failure or an interruption from step 2 up to the commit check starts OLD again and exits with 1. A failed smoke test
# leaves NEW running and exits with 3: look at its output, then decide. Take your GPU lock first.
#
# Settings as for serve.sh. NEW gets them and nothing else: options that were added by hand when OLD was started are lost.
# If KV_FORMAT differs between OLD and NEW, NEW deletes the saved chats at its start, and a rollback deletes NEW's.
set -euo pipefail
old=${1:?usage: release.sh OLD NEW IMAGE [TEST COMMAND]} new=${2:?} image=${3:?} check=${4:-}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
port=${DS41_PORT:-8000} timeout=${DS41_STOP_TIMEOUT:-305}
revision=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")
[[ -n $revision ]] || { echo "release.sh: $image has no revision label: build it with build.sh" >&2; exit 2; }
[[ $(docker inspect --format '{{.State.Status}}' "$old") == running ]] || { echo "release.sh: $old does not run" >&2; exit 2; }
if docker inspect "$new" > /dev/null 2>&1; then echo "release.sh: a container $new exists already" >&2; exit 2; fi
# NEW asks for the keys in PROVIDERONE_API_KEY only. If OLD got its key in another way, NEW would be open to everybody.
key=(); [[ -z ${PROVIDERONE_API_KEY:-} ]] || key=(-H "Authorization: Bearer ${PROVIDERONE_API_KEY%%,*}")
if [[ $(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "${key[@]}" "http://127.0.0.1:$port/v1/models") == 401 ]]; then
  echo "release.sh: $old wants an API key: set PROVIDERONE_API_KEY to its keys, or $new would not ask for them" >&2; exit 2
fi

"$here/kernels.sh" "$image"

restore() {
  trap - EXIT; trap '' INT TERM HUP PIPE   # nothing may end this half way
  set +e
  echo "release.sh: $1: back to $old" >&2
  if docker inspect "$new" > /dev/null 2>&1; then docker stop -t "$timeout" "$new" > /dev/null; fi
  # After an interrupted "docker stop", OLD is still saving its chats, and "docker start" does nothing until it has ended.
  # Wait for that. A second stop would cut the save short.
  timeout "$((timeout + 30))" docker wait "$old" > /dev/null
  docker start "$old" > /dev/null || echo "release.sh: $old DID NOT START: nobody is served" >&2
  exit 1
}
trap 'restore "ended early"' EXIT INT TERM HUP PIPE
docker stop -t "$timeout" "$old" > /dev/null || restore "$old did not stop"
echo "$old stopped $(date -u +%T)"
if [[ -n $check ]]; then bash -c "$check" || restore "the tests failed"; fi
"$here/serve.sh" "$new" "$image" || restore "$new did not start"
served=$(curl -fsS --max-time 5 "${key[@]}" "http://127.0.0.1:$port/stats" |
  python3 -c 'import json, sys; print(json.load(sys.stdin)["server"]["source_revision"])') || restore "$new gives no /stats"
[[ $served == "$revision" ]] || restore "$new serves commit $served, not $revision"
trap - EXIT INT TERM HUP PIPE
echo "$new serves $(date -u +%T)"
echo "rollback: docker stop -t $timeout $new && docker start $old"
python3 "$here/../../../tools/ds41_checks/smoke.py" --url "http://127.0.0.1:$port" || { echo "release.sh: smoke test FAILED" >&2; exit 3; }
