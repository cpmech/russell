#!/bin/bash

set -euo pipefail

# the first argument is "1" to enable MKL
# the second argument is "1" to enable the locally compiled SuiteSparse and MUMPS
INTEL_MKL="${1:-0}"
LOCAL_LIBS="${2:-0}"

# image name and Dockerfile
if [ "${INTEL_MKL}" = "1" ]; then
    DOCKERFILE="zdocker/Dockerfile.Arch.Mkl.Local"
    NAME="cpmech/russell_arch_mkl_local"
elif [ "${LOCAL_LIBS}" = "1" ]; then
    DOCKERFILE="zdocker/Dockerfile.Arch.Local"
    NAME="cpmech/russell_arch_local"
else
    DOCKERFILE="zdocker/Dockerfile.Arch"
    NAME="cpmech/russell_arch"
fi

# When DOCKER_NO_EXPORT=1 (used in CI when only running tests inside the build),
# discard the final image output instead of compressing and unpacking multi-GB
# layers into the local image store.
if [ "${DOCKER_NO_EXPORT:-0}" = "1" ]; then
    docker buildx build \
        --output type=cacheonly \
        -f "${DOCKERFILE}" \
        .
    echo
    echo "... SUCCESS: ${DOCKERFILE} built and tested (no image exported) ..."
    echo
else
    docker build \
        -f "${DOCKERFILE}" \
        -t "${NAME}" \
        .
    echo
    echo "... SUCCESS: image ${NAME} created ..."
    echo
fi
