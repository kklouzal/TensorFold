#!/usr/bin/env bash
# build.sh TAG [COMMIT]: the application image TAG of a commit (default HEAD), without network and without a GPU.
#
# The wheel and the image both come from `git archive COMMIT`, never from the working tree. The commit is stored in the
# image's label org.opencontainers.image.revision; serve.sh reports it to the server and release.sh checks it.
# Needs DS41_BASE_IMAGE and DS41_BUILD (ds41.env.example).
set -euo pipefail
tag=${1:?usage: build.sh TAG [COMMIT]}
root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
commit=$(git -C "$root" rev-parse --verify "${2:-HEAD}^{commit}")
if [[ -z ${2:-} && -n $(git -C "$root" status --porcelain) ]]; then
  echo "build.sh: uncommitted changes would be left out of the image: commit them, or name the COMMIT" >&2
  exit 2
fi
base=${DS41_BASE_IMAGE:?set DS41_BASE_IMAGE}
out=${DS41_BUILD:?set DS41_BUILD}/$commit
if [[ -e $out ]]; then
  echo "build.sh: $out exists already: remove it to build this commit again" >&2
  exit 2
fi
mkdir -p "$out/source" "$out/wheels"
git -C "$root" archive --format=tar "$commit" | tar -x -C "$out/source"

echo "wheel of $commit"
# --user: the files belong to you, not to root. The build writes into the source folder, so a copy is mounted.
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$out:/build" --entrypoint bash "$base" -c \
  'cp -r /build/source /tmp/source && /opt/venv/bin/python -m pip wheel --no-deps --no-build-isolation -w /build/wheels /tmp/source' \
  > "$out/wheel.log" 2>&1 || { tail -n 20 "$out/wheel.log" >&2; exit 1; }
(cd "$out/wheels" && sha256sum -- *.whl > application-wheel.sha256)

echo "image $tag"
docker build --network none --build-arg "APPLICATION_IMAGE=$base" \
  --build-context "application_artifacts=$out/wheels" --label "org.opencontainers.image.revision=$commit" \
  -f "$out/source/deploy/v100/Dockerfile.application-wheel" -t "$tag" "$out/source" \
  > "$out/image.log" 2>&1 || { tail -n 20 "$out/image.log" >&2; exit 1; }
docker image inspect --format "$tag {{.Id}}" "$tag"
