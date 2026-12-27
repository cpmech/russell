#!/bin/bash

OPENBLAS=${1:-""} # 0 or 1 to use open_blas instead of intel_mkl

FEAT="--features intel_mkl,umfpack,mumps"
if [ "${OPENBLAS}" = "1" ]; then
    FEAT="--features open_blas,umfpack,mumps"
fi

cargo run --release $FEAT --example brusselator_pde
