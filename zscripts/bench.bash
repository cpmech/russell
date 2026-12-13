#!/bin/bash

echo "Install:"
echo
echo "cargo install cargo-criterion"
echo

cargo criterion --features bench "$@"
