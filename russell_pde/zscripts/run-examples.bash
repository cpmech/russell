#!/bin/bash

INTEL_MKL=${1:-""}
LOCAL_SPARSE=${2:-""}

FEATURES=""
if [ "$INTEL_MKL" = "1" ]; then
    FEATURES="intel_mkl"
fi
if [ "$LOCAL_SPARSE" = "1" ]; then
    FEATURES="${FEATURES:+${FEATURES},}umfpack,mumps"
fi

for example in examples/*.rs; do
    filename="$(basename "$example")"
    filekey="${filename%%.*}"
    if [ -n "$FEATURES" ]; then
        cargo run --features "$FEATURES" --example "$filekey"
    else
        cargo run --example "$filekey"
    fi
done
