#!/bin/bash

set -e

# remove packages
sudo apt-get remove \
    intel-oneapi-compiler-dpcpp-cpp \
    intel-oneapi-compiler-fortran \
    intel-oneapi-mkl \
    intel-oneapi-mkl-devel

# update ldconfig
for conf in /etc/ld.so.conf.d/intel-mkl.conf /etc/ld.so.conf.d/intel-compiler.conf; do
    if [ -f "$conf" ]; then
        sudo rm "$conf"
    fi
done
sudo ldconfig 2> >(grep -v 'is not an ELF file\|is not a symbolic link' >&2)
