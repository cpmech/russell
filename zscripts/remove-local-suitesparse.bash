#!/bin/bash

PREFIX="${RUSSELL_LOCAL_PREFIX:-/usr/local}"
read -p "Are you sure [y/n]? " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "sudo rm -rf ${PREFIX}/include/umfpack"
    sudo rm -rf "${PREFIX}/include/umfpack"

    echo "sudo rm -rf ${PREFIX}/lib/umfpack"
    sudo rm -rf "${PREFIX}/lib/umfpack"

    echo "sudo rm -f /etc/ld.so.conf.d/umfpack.conf"
    sudo rm -f /etc/ld.so.conf.d/umfpack.conf

    sudo ldconfig 2> >(grep -v 'is not an ELF file\|is not a symbolic link' >&2)
    echo "DONE"
else
    echo "..canceled.."
fi
