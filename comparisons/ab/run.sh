#!/usr/bin/env bash
# Temporary experiment: several builds of the warps measured on one machine.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
H=$ROOT/comparisons/opencv-gate
cd "$H"
WORK=${RUNNER_TEMP}/ab
mkdir -p bin results "$WORK"
c++ -O3 -std=c++17 cpp/*.cpp $(pkg-config --cflags --libs opencv5) -o bin/gate_cpp
builds=""
features=$(echo $(sed -n 's/^\([a-z0-9]*\) = \[\]$/\1/p' Cargo.toml))
# prepare <name> <sha> [patches]
prepare() {
  local name=$1 tree="$WORK/$1"
  git worktree add -q -f --detach "$tree" "$2"
  shift 2
  for p in "$@"; do git -C "$tree" apply "$ROOT/comparisons/ab/$p"; done
  rm -rf "$tree/comparisons/opencv-gate"
  mkdir -p "$tree/comparisons/opencv-gate"
  cp -R Cargo.toml Cargo.lock src "$tree/comparisons/opencv-gate/"
  cargo build -q --release --manifest-path "$tree/comparisons/opencv-gate/Cargo.toml" \
    --target-dir "$H/target-ab" --no-default-features --features "$features"
  cp "$H/target-ab/release/cvg-bench" "bin/ox_$name-parallel"
  builds="$builds,$name-parallel"
}
prepare main a73704c7f5bf47190f4f3fd4bcf0177efc8ff3a3
prepare head 304fd43
prepare nz a49e1c781c4ad749727c6a92c9499c19eca0243b
"bin/ox_main-parallel" prep data assets $(python3 -B -c 'import cells; print(*cells.sizes())')
sed -i 's/        modes += \["spaced", "spacedall"\]/        pass/' cells.py
python3 -B gate.py --only remap,warp_affine,warp_perspective --builds "${builds#,}" --out results
