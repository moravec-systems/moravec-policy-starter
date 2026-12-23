#!/usr/bin/env bash
# Build the station artifact, a Linux x86_64 shared library, from any machine
# with Docker (macOS, Windows, Linux on ARM). Builds and tests in an Ubuntu
# container under linux/amd64, then copies the library to the path `library`
# names in moravec-controller.yaml, ready for `moravec controller push`.
#
#   scripts/build-linux.sh
#   IMAGE=ubuntu:24.04 scripts/build-linux.sh   # another base image
#
# On Linux x86_64 you do not need this: `moravec controller build` (or plain
# CMake) already produces the right library.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-ubuntu:22.04}"
LIBRARY="$(sed -n 's/^library:[[:space:]]*\([^[:space:]#]*\).*/\1/p' moravec-controller.yaml)"
if [ -z "$LIBRARY" ]; then
  echo "no library: in moravec-controller.yaml" >&2
  exit 1
fi

docker run --rm --platform linux/amd64 \
  -v "$PWD":/src -w /src \
  -e LIBRARY="$LIBRARY" -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  "$IMAGE" bash -euo pipefail -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends cmake g++ make file >/dev/null
    cmake -S . -B build-linux -DCMAKE_BUILD_TYPE=Release -DMORAVEC_WERROR=ON
    cmake --build build-linux --parallel
    ctest --test-dir build-linux --output-on-failure
    mkdir -p "$(dirname "$LIBRARY")"
    cp "build-linux/$(basename "$LIBRARY")" "$LIBRARY"
    chown -R "$HOST_UID:$HOST_GID" build-linux "$(dirname "$LIBRARY")"
    file "$LIBRARY"
  '
echo "Built $LIBRARY for linux/x86_64. Push it with: moravec controller push"
