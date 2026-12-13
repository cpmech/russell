#!/bin/bash

# install:
#   rustup component add llvm-tools-preview --toolchain nightly
#   cargo install cargo-llvm-cov

# reference:
#   https://github.com/taiki-e/cargo-llvm-cov

cargo llvm-cov --workspace --features umfpack,mumps --open \
    --ignore-filename-regex 'build.rs|mem_check.rs|solve_matrix_market.rs|amplifier1t.rs|brusselator_pde.rs'
