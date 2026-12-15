#!/usr/bin/env bash
# Regenerates the ORB goldens with the OpenCV 5.1.0 that pkg-config finds.
#   ./gen_orb_golden.sh <tag: macos-arm64 | linux-x86_64 | linux-arm64> [out dir]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-$here}
pc=$(pkg-config --exists opencv5 && echo opencv5 || echo opencv4)
bin=$(mktemp -d)/gen_orb_golden
# shellcheck disable=SC2046
c++ -std=c++17 -O2 "$here/gen_orb_golden.cpp" -o "$bin" $(pkg-config --cflags --libs "$pc")
"$bin" "$here" "$out" "$1"
