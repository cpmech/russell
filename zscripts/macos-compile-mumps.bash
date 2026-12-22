#!/bin/bash
# Compiles and installs the sequential MUMPS solver on macOS.
#
# The libraries come from the thread-safe fork at github.com/cpmech/MUMPS_592 and are built
# with Homebrew's gfortran against Apple's Accelerate framework; they carry the
# project's `_cpmech` suffix (`PLAT` in the makefile) so they cannot be confused
# with a system MUMPS. Install names are rewritten to `@rpath/...`, which is what
# macOS needs for the run path that the crate's build script adds to resolve the
# whole library family.
#
# Usage: macos-compile-mumps.bash [PREFIX]      (default: /usr/local)
#
# gfortran must be available (brew install gcc).
set -euo pipefail

PREFIX="${PREFIX:-${1:-/usr/local}}"
INCDIR="$PREFIX/include/mumps"
LIBDIR="$PREFIX/lib/mumps"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PDIR="$HERE/makefiles-mumps"

if ! command -v gfortran >/dev/null 2>&1; then
    echo "macos-compile-mumps: gfortran is required (brew install gcc)" >&2
    exit 1
fi

# Run a command with sudo only when the destination is not writable.
as_root() {
    if [ -w "$PREFIX" ] || [ -w "$(dirname "$PREFIX")" ]; then
        "$@"
    else
        sudo "$@"
    fi
}

# The MUMPS source is the thread-safe fork: every MUMPS call is dispatched to a
# persistent worker inside the library, so clients need no lock or worker of their own.
# git comes from the Xcode command line tools, so there is nothing to install here.
MUMPS_VERSION="5.9.2"
MUMPS_DIR="MUMPS_${MUMPS_VERSION//./}"
MUMPS_REPO="https://github.com/cpmech/${MUMPS_DIR}.git"

cd /tmp
rm -rf "$MUMPS_DIR"
git clone -q --depth 1 "$MUMPS_REPO" "$MUMPS_DIR"
echo "... MUMPS source: $MUMPS_REPO main ($(git -C "$MUMPS_DIR" rev-parse --short HEAD))"
cd "$MUMPS_DIR"
cp "$PDIR/Makefile.inc.macos" Makefile.inc

# Only the shared double and complex libraries are needed: the crate links
# dmumps_cpmech and zmumps_cpmech, and their own dependencies are recorded in
# each dylib. Build prerequisites once, then compile each target in parallel.
NJOBS="$(sysctl -n hw.ncpu)"
make prerequisitesshared
make -j"${NJOBS}" -C src libcommonshared
make -j"${NJOBS}" -C src sshared
make -j"${NJOBS}" -C src dshared
make -j"${NJOBS}" -C src cshared
make -j"${NJOBS}" -C src zshared

as_root mkdir -p "$LIBDIR" "$INCDIR"
as_root cp -av lib/lib*.dylib "$LIBDIR/"
as_root cp -av include/*.h "$INCDIR/"

# Point every library at @rpath/<name>; the build script puts the library
# directory on the run path of this package's binaries.
cd "$LIBDIR"
for f in lib*.dylib; do
    install_name_tool -id "@rpath/$f" "$f"
done
for f in lib*.dylib; do
    for dep in lib*.dylib; do
        install_name_tool -change "$dep" "@rpath/$dep" "$f" 2>/dev/null || true
        install_name_tool -change "/tmp/$MUMPS_DIR/lib/$dep" "@rpath/$dep" "$f" 2>/dev/null || true
        install_name_tool -change "$LIBDIR/$dep" "@rpath/$dep" "$f" 2>/dev/null || true
    done
done

# Remove temporary build tree
cd /tmp
rm -rf "$MUMPS_DIR"

echo "... installed into $LIBDIR"
