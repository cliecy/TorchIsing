#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
: "${WORK:=$here/out}"
mkdir -p "$WORK"
for f in solve check; do
    c++ -O3 -fno-fast-math -march=native -ffp-contract=off -std=c++17 -Wall -Wextra -Werror -fopenmp-simd "$here/$f.cpp" -o "$WORK/${f##*/}"
done
