#!/usr/bin/env bash
# Conda GCC 12 with the host's glibc and linker on Ubuntu x86-64.
set -eu
exec "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" -B/usr/bin/ -B/usr/lib/x86_64-linux-gnu/ \
    --sysroot=/ -isystem /usr/include/x86_64-linux-gnu "$@"
