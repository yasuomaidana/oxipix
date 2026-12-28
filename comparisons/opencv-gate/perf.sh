#!/usr/bin/env bash
# Bench branch: builds of the affine kernel at several commits against OpenCV, one job.
set -eu
cd "$(dirname "$0")"
mkdir -p bin
lscpu | grep -E 'Model name|L1d|L2|L3' || true
c++ -O3 -g -std=c++17 cpp/*.cpp $(pkg-config --cflags --libs opencv5) -o bin/gate_cpp
# name:sha[:variant]
REFS=${REFS:-base:15643f8c5cbb77970f90fc225ec904e529fb7c2c tip:395258dd8f43470172198ae123cd2112d670a2a9 old:32bc9eda4cd54cb73a10ea40df87b85d64785682:13 c3:22684fafd14c5c02f8ffb2e7b1eae38f095247d6 new:5618ae495674f3434ae500cf57b71a9a02a02644}
SIZES=${SIZES:-451x300 640x480 1920x1080 3840x2160}
names=""
for ref in $REFS; do
  name=${ref%%:*}; rest=${ref#*:}; sha=${rest%%:*}
  git cat-file -e "$sha^{commit}" 2>/dev/null || git fetch -q origin "$sha"
  rm -rf "/tmp/w-$name" && git worktree add -q -f --detach "/tmp/w-$name" "$sha"
  rm -rf "/tmp/w-$name/comparisons/opencv-gate" && mkdir -p "/tmp/w-$name/comparisons/opencv-gate"
  cp -R Cargo.toml Cargo.lock src "/tmp/w-$name/comparisons/opencv-gate/"
  features=warp
  if grep -q "fn set_variant" "/tmp/w-$name/crates/oxipix-imgproc/src/geometry/warp.rs"; then features="warp variant"; fi
  CARGO_PROFILE_RELEASE_DEBUG=1 cargo build -q --release --manifest-path "/tmp/w-$name/comparisons/opencv-gate/Cargo.toml" --target-dir "$PWD/target-$name" --no-default-features --features "$features"
  cp "target-$name/release/cvg-bench" "bin/ox_$name"
  names="$names $ref"
done
bin/ox_base prep data assets $SIZES
ms() { sed 's/.*"ms": \([0-9.e-]*\).*/\1/'; }
run() { # ref kernel size mode
  local name=${1%%:*} rest=${1#*:} variant=0
  case "$rest" in *:*) variant=${rest#*:};; esac
  OXI_VARIANT=$variant "bin/ox_$name" cell data "$2" "$3" "$4"
}
echo "===== digests"
for s in $SIZES; do
  for ref in $names; do echo "D $s ${ref%%:*} $(run $ref warp_affine $s one | sed 's/.*"w"/"w"/')"; done
done
echo "===== timings (us per call), rounds"
for round in 1 2 3 4 5; do
  for mode in one direct; do
    for s in $SIZES; do
      if [ $mode = direct ] && [ $round -gt 2 ]; then continue; fi
      line="V $mode $s cv $(bin/gate_cpp data warp_affine $s $( [ $mode = direct ] && echo all || echo one ) | ms)"
      for ref in $names; do line="$line ${ref%%:*} $(run $ref warp_affine $s $mode | ms)"; done
      echo "$line"
    done
  done
done
