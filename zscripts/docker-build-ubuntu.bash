#!/bin/bash

set -euo pipefail

# image name
NAME="cpmech/russell_ubuntu"
DOCKERFILE="zdocker/Dockerfile.Ubuntu"

# When DOCKER_NO_EXPORT=1, discard the final image output instead of compressing
# and unpacking layers into the local image store.
if [ "${DOCKER_NO_EXPORT:-0}" = "1" ]; then
    docker buildx build \
        --output type=cacheonly \
        -f "$DOCKERFILE" \
        .
    echo
    echo "... SUCCESS: ${DOCKERFILE} built and tested (no image exported) ..."
    echo
else
    docker build -f "$DOCKERFILE" -t "$NAME" .
    echo
    echo "... SUCCESS: image ${NAME} created ..."
    echo
fi
