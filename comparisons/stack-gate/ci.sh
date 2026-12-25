#!/usr/bin/env bash
# `ci.sh gate <shard i/n>` or `ci.sh ab`: builds both sides on a runner and runs gate.py. Output goes to results/.
# REFS (ab only): space-separated name=git-ref pairs of the trees compared with this one.
set -euo pipefail
cd "$(dirname "$0")"
only=()
H=$PWD
export GATE_MAX_LOAD=100000
if [ "$(uname)" = Darwin ]; then
  export PKG_CONFIG_PATH="$(brew --prefix opencv)/lib/pkgconfig"
  export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix opencv)/lib"
  variants="pool nopool"
  # A freshly booted runner indexes and updates for minutes (1-minute load 40 to 80): wait for it to settle.
  sudo mdutil -a -i off >/dev/null 2>&1 || true
  # OpenCV needs over 20 s per call for the 4K dense-noise tree on this runner.
  only=(--only '^(?!contours_dense 3840x2160)')
else
  variants="parallel"
fi
mkdir -p bin results
echo "OpenCV $(pkg-config --modversion opencv5); $(rustc --version); $(uname -sm)" | tee results/env.txt
if [ "$(uname)" = Darwin ]; then sysctl -n machdep.cpu.brand_string hw.ncpu; else lscpu; fi | tee -a results/env.txt
printf '#include <opencv2/core.hpp>\n#include <iostream>\nint main() { std::cout << cv::getBuildInformation(); }\n' > bin/info.cpp
c++ -std=c++17 bin/info.cpp $(pkg-config --cflags --libs opencv5) -o bin/info
bin/info > results/opencv-build.txt
grep -iE 'kleidicv|ipp|parallel framework|cpu/hw|dispatch' results/opencv-build.txt || true
c++ -O3 -std=c++17 gate.cpp $(pkg-config --cflags --libs opencv5) -o bin/gate_cpp

flags() { if [ "$1" = nopool ]; then echo --no-default-features; fi; }
# build <harness dir> <variant> <binary name>
build() {
  cargo build --release -q $(flags "$2") --manifest-path "$1/Cargo.toml" --target-dir "$H/target-$2"
  cp "$H/target-$2/release/cvg-bench" "$H/bin/ox_$3"
}

# Waits up to 10 minutes for the machine to be idle, after the builds.
settle() {
  for _ in $(seq 60); do
    load=$(uptime | sed 's/.*average[s]*: *//' | awk '{print $1}' | tr -d ,)
    if awk -v l="$load" 'BEGIN { exit !(l < 4) }'; then break; fi
    sleep 10
  done
  echo "load before measuring: $load" | tee -a results/env.txt
}

if [ "$1" = gate ]; then
  for v in $variants; do build "$H" "$v" "$v"; done
  first=${variants%% *}
  "bin/ox_$first" prep data assets $(python3 -I gate.py --sizes)
  settle
  python3 -I gate.py --builds "$(echo $variants | tr ' ' ,)" --shard "$2" --out results/gate
else
  builds=""
  for v in $variants; do build "$H" "$v" "stack-$v"; builds="$builds,stack-$v"; done
  first=${variants%% *}
  "bin/ox_stack-$first" prep data assets $(python3 -I gate.py --sizes)
  for pair in $REFS; do
    name=${pair%%=*}
    tree="$RUNNER_TEMP/ref-$name"
    git worktree add -q --detach "$tree" "${pair#*=}"
    echo "$name = $(git -C "$tree" log -1 --format='%H %s')" | tee -a results/env.txt
    mkdir -p "$tree/comparisons"
    rm -rf "$tree/comparisons/stack-gate"
    mkdir "$tree/comparisons/stack-gate"
    cp -R Cargo.toml Cargo.lock src "$tree/comparisons/stack-gate/"
    cp src/cases_ab.rs "$tree/comparisons/stack-gate/src/cases.rs"
    for v in $variants; do
      build "$tree/comparisons/stack-gate" "$v" "$name-$v"
      builds="$builds,$name-$v"
    done
  done
  settle
  python3 -I gate.py --ab ${only[@]+"${only[@]}"} --builds "${builds#,}" --out results/ab
fi
