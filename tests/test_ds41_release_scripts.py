"""deploy/v100/ds41: whatever fails during a release, users get the old server back. Stand-ins for docker, curl, sudo and
the smoke test; containers are files that hold their state."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "deploy" / "v100" / "ds41"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

DOCKER = r"""#!/usr/bin/env bash
echo "docker $*" >> "$STUB/log"
case "$1 ${2:-}" in
  "image inspect") echo "${LABEL-abc123}"; exit ;;
  "run --rm") exit "${KERNELS_EXIT:-0}" ;;
  "run -d") [[ -z ${RUN_FAILS:-} ]] || exit 125; echo "${NEW_STATE:-running}" > "$STUB/containers/$4"; exit ;;
esac
name=${!#}
state=$(cat "$STUB/containers/$name" 2> /dev/null)
case "$1" in
  inspect) [[ -f $STUB/containers/$name ]] || exit 1; cat "$STUB/containers/$name" ;;
  stop)
    if [[ -n ${SIGNAL:-} && $name == old ]]; then      # the script is interrupted, the container goes on stopping
      echo stopping > "$STUB/containers/$name"; kill -s "$SIGNAL" "$PPID"; exit 1
    fi
    [[ -z ${STOP_FAILS:-} || $name != old ]] || exit 1; echo exited > "$STUB/containers/$name" ;;
  wait) [[ $state != stopping ]] || echo exited > "$STUB/containers/$name" ;;
  start)                                               # a container that is still stopping is not started
    if [[ $state == stopping ]]; then echo exited; else echo running; fi > "$STUB/containers/$name" ;;
  logs) echo "last lines of $name" ;;
  *) echo "unexpected docker $*" >&2; exit 99 ;;
esac
"""
CURL = r"""#!/usr/bin/env bash
grep -qx running "$STUB"/containers/* 2> /dev/null || exit 7
if [[ " $* " == *" -w "* ]]; then
  if [[ -z ${KEY:-} || $* == *"Bearer $KEY "* ]]; then printf 200; else printf 401; fi
  exit
fi
[[ ${!#} != */stats ]] || printf '{"server": {"source_revision": "%s"}}' "${SERVED:-abc123}"
"""
PYTHON = r"""#!/usr/bin/env bash
if [[ $1 == */smoke.py ]]; then echo "smoke $*" >> "$STUB/log"; exit "${SMOKE_EXIT:-0}"; fi
exec "$REAL_PYTHON" "$@"
"""


@pytest.fixture
def stub(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "containers").mkdir()
    (tmp_path / "containers" / "old").write_text("running\n")
    (tmp_path / "log").touch()
    for name, text in (("docker", DOCKER), ("curl", CURL), ("python3", PYTHON), ("sudo", "#!/usr/bin/env bash\n")):
        path = tmp_path / "bin" / name
        path.write_text(text)
        path.chmod(0o755)
    return tmp_path


def run(stub, script, *args, **env):
    settings = {k: v for k, v in os.environ.items() if not k.startswith(("DS41_", "PROVIDERONE_"))}
    settings |= {"PATH": f"{stub / 'bin'}:{os.environ['PATH']}", "STUB": str(stub), "REAL_PYTHON": sys.executable,
                 "DS41_MODELS": "/srv/models", "DS41_MODEL": "/srv/models/m", "DS41_DRAFTER": "/srv/models/d.gguf",
                 "DS41_STATE": str(stub / "state"), "DS41_KERNELS": str(stub / "kernels")} | env
    return subprocess.run(["bash", str(SCRIPTS / script), *args], env=settings, capture_output=True, text=True, timeout=60,
                          check=False)


def states(stub):
    return {path.name: path.read_text().strip() for path in (stub / "containers").iterdir()}


def test_release_replaces_the_old_server_and_keeps_it(stub):
    result = run(stub, "release.sh", "old", "new", "image", 'echo "tests" >> "$STUB/log"')
    assert result.returncode == 0, result.stderr
    assert states(stub) == {"old": "exited", "new": "running"}
    assert "docker stop -t 305 new && docker start old" in result.stdout
    log = (stub / "log").read_text()
    order = [log.index(step) for step in ("docker run --rm", "docker stop -t 305 old", "tests\n", "docker run -d", "smoke")]
    assert order == sorted(order)       # kernels compile while the old server still serves


@pytest.mark.parametrize("env, check, new", [
    ({}, "exit 1", None),                               # the release's tests fail
    ({"RUN_FAILS": "1"}, "true", None),                 # docker cannot create the container
    ({"NEW_STATE": "exited"}, "true", "exited"),        # the new server stops during its start
    ({"SERVED": "other"}, "true", "exited"),            # another commit answers
    ({"STOP_FAILS": "1"}, "true", None),                # the old container does not stop
])
def test_a_failed_release_brings_the_old_server_back(stub, env, check, new):
    result = run(stub, "release.sh", "old", "new", "image", check, **env)
    assert result.returncode == 1
    assert "back to old" in result.stderr
    assert states(stub) == {"old": "running"} | ({"new": new} if new else {})


@pytest.mark.parametrize("signal", ["INT", "TERM", "HUP", "PIPE"])
def test_an_interrupted_stop_ends_before_the_old_server_starts_again(stub, signal):
    result = run(stub, "release.sh", "old", "new", "image", SIGNAL=signal)
    assert result.returncode == 1
    assert states(stub) == {"old": "running"}
    assert (stub / "log").read_text().count("docker stop") == 1       # a second stop would cut the save of the chats short


def test_a_key_goes_to_the_new_server_without_showing_it(stub):
    result = run(stub, "release.sh", "old", "new", "image", KEY="secret-1", PROVIDERONE_API_KEY="secret-1,secret-2")
    assert result.returncode == 0, result.stderr
    log = (stub / "log").read_text()
    assert " -e PROVIDERONE_API_KEY " in log and "secret" not in log


@pytest.mark.parametrize("env", [{}, {"PROVIDERONE_API_KEY": "another"}])
def test_a_key_that_the_new_server_would_not_ask_for_stops_the_release(stub, env):
    result = run(stub, "release.sh", "old", "new", "image", KEY="secret-1", **env)
    assert result.returncode == 2 and "API key" in result.stderr
    assert states(stub) == {"old": "running"}
    assert "docker stop" not in (stub / "log").read_text()


def test_a_failed_smoke_test_leaves_the_new_server_for_a_decision(stub):
    result = run(stub, "release.sh", "old", "new", "image", SMOKE_EXIT="1")
    assert result.returncode == 3
    assert states(stub) == {"old": "exited", "new": "running"}


@pytest.mark.parametrize("env", [{"LABEL": ""}, {"KERNELS_EXIT": "1"}])
def test_nothing_stops_before_the_image_is_ready(stub, env):
    result = run(stub, "release.sh", "old", "new", "image", **env)
    assert result.returncode != 0
    assert states(stub) == {"old": "running"}
    assert "docker stop" not in (stub / "log").read_text()


def test_dry_run_prints_the_launch_and_starts_nothing(stub):
    result = run(stub, "serve.sh", "test", "image", "--parallel", "8", DS41_DRY_RUN="1", DS41_ENV="A=1 B=2")
    assert result.returncode == 0, result.stderr
    words = result.stdout.splitlines()
    assert words[words.index("--stop-timeout") + 1] == "305"
    assert "PROVIDERONE_SOURCE_REVISION=abc123" in words and "A=1" in words and "B=2" in words
    assert words[words.index("--host") + 1] == "127.0.0.1"
    assert words[-2:] == ["--parallel", "8"]            # a later option overrides production's
    assert states(stub) == {"old": "running"}


@pytest.mark.parametrize("env, options, passed, offline", [
    ({}, (), [], "1"),
    ({"DS41_EMBEDDING_MODEL": "default", "DS41_RERANK_MODEL": "default"}, (), ["--embedding-model", "--rerank-model"], "0"),
    ({"DS41_EMBEDDING_MODEL": "/models/e", "DS41_RERANK_MODEL": "/models/r"}, (),
     ["--embedding-model", "/models/e", "--rerank-model", "/models/r"], "1"),
    ({"DS41_EMBEDDING_MODEL": "/models/e"}, ("--rerank-model",), ["--embedding-model", "/models/e", "--rerank-model"], "0"),
    ({}, ("--embedding-model", "--parallel", "8"), ["--embedding-model", "--parallel", "8"], "0"),
])
def test_only_a_companion_without_a_folder_may_be_downloaded(stub, env, options, passed, offline):
    result = run(stub, "serve.sh", "test", "image", *options, DS41_DRY_RUN="1", **env)
    assert result.returncode == 0, result.stderr
    words = result.stdout.splitlines()
    assert words[words.index("--port") + 2:] == passed
    assert f"HF_HUB_OFFLINE={offline}" in words and "HF_HOME=/state/huggingface" in words      # kept with the server's state


def test_serve_refuses_a_port_in_use(stub):
    result = run(stub, "serve.sh", "test", "image")
    assert result.returncode == 2 and "already answers" in result.stderr
    assert states(stub) == {"old": "running"}
