#!/usr/bin/env bash
# Build the miles image this adapter is pinned to (linux/amd64).
#
#   bash frameworks/miles/image/build.sh <image>:<tag>
#
# The miles commit comes from rft_miles/miles.lock.json (its reference_commit for a fork's commit) and the
# SGLang commit and patch from image/sglang.lock.json. The build fails unless the reference image was built
# from both commits, the patch applies and is the one the lock names, and the image fits MAX_IMAGE_GB
# (decimal GB, unpacked; default 19.5, under AI Runtime's 20 GB limit). PIP_INDEX_URL, if set, reaches the
# build as a BuildKit secret, so it stays out of the image history.
# Extra docker flags go in BUILD_ARGS.
set -euo pipefail
TAG="${1:?usage: build.sh <image>:<tag>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT="$(python3 -c "import json,sys; l=json.load(open(sys.argv[1])); print(l.get('reference_commit', l['commit']))" \
  "${HERE}/../rft_miles/miles.lock.json")"
read -r SGLANG_COMMIT PATCH PATCH_SHA < <(python3 -c "import json,sys; l=json.load(open(sys.argv[1])); \
  print(l['commit'], l['patch'], l['patch_sha256'])" "${HERE}/sglang.lock.json")
echo "${PATCH_SHA}  ${HERE}/${PATCH}" | sha256sum -c --quiet - \
  || { echo "${PATCH} is not the patch sglang.lock.json names" >&2; exit 1; }
SECRET=()
[ -n "${PIP_INDEX_URL:-}" ] && SECRET=(--secret id=pip_index,env=PIP_INDEX_URL)
# shellcheck disable=SC2086
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 ${SECRET[@]+"${SECRET[@]}"} --build-arg MILES_COMMIT="${COMMIT}" \
  --build-arg SGLANG_COMMIT="${SGLANG_COMMIT}" ${BUILD_ARGS:-} -f "${HERE}/Dockerfile" -t "${TAG}" "${HERE}/.."
SIZE="$(docker image inspect "${TAG}" --format '{{.Size}}')"
python3 -c "import sys; size, limit = int(sys.argv[1]), float(sys.argv[2]) * 1e9
print(f'{sys.argv[3]}: {size / 1e9:.2f} GB unpacked (limit {limit / 1e9:g} GB)')
sys.exit(size > limit)" "${SIZE}" "${MAX_IMAGE_GB:-19.5}" "${TAG}" || { echo "the image is over the size limit" >&2; exit 1; }
echo "built ${TAG}; push it to your workspace (databricks air images push -p <profile> --source ${TAG} --catalog <catalog> --schema <schema>) and set its Unity Catalog name in site.env (RFT_MILES_IMAGE)"
