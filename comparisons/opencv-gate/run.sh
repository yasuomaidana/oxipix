#!/usr/bin/env bash
# `run.sh <shard i/n>`: builds OpenCV's side and oxipix at the requested refs, then measures. Output goes to results/.
# Environment: HEAD_SHA (measured), BASE_SHA (empty unless before/after), KERNELS (empty = all), WORK (scratch dir).
# The harness is the one of this checkout; only `crates/` and the root manifest come from the measured refs.
set -euo pipefail
cd "$(dirname "$0")"
H=$PWD
WORK=${WORK:-${RUNNER_TEMP:-/tmp}/opencv-gate}
skip=()
if [ "$(uname)" = Darwin ]; then
  export PKG_CONFIG_PATH="$(brew --prefix opencv)/lib/pkgconfig"
  export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix opencv)/lib"
  variants="pool nopool"
  # A freshly booted runner indexes and updates for minutes (1-minute load 40 to 80).
  # Only on a hosted runner: this turns Spotlight indexing off on every volume.
  if [ "${GITHUB_ACTIONS:-}" = true ]; then sudo mdutil -a -i off >/dev/null 2>&1 || true; fi
  # OpenCV needs over 20 s per call for the 4K dense-noise tree on this runner. `cells.SKIPPED` tells the report.
  skip=(--skip "contours_dense 3840x2160")
else
  variants="parallel"
fi
mkdir -p bin results "$WORK"
echo "OpenCV $(pkg-config --modversion opencv5); $(rustc --version); $(uname -sm)" | tee results/env.txt
echo "ref $HEAD_SHA${BASE_SHA:+; merge base $BASE_SHA}" | tee -a results/env.txt
# What the numbers were taken on, for the captions of the tables (table.py).
if [ "$(uname)" = Darwin ]; then
  cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)
else
  cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1 || true)
fi
echo "cpu: ${cpu:-unknown}, $(getconf _NPROCESSORS_ONLN) threads" | tee -a results/env.txt
echo "measured: $(date -u +%Y-%m-%d)" | tee -a results/env.txt
echo "shard: $1" | tee -a results/env.txt
c++ -O3 -std=c++17 cpp/*.cpp $(pkg-config --cflags --libs opencv5) -o bin/gate_cpp

# prepare <side> <sha>: a checkout of the ref with this harness in it.
prepare() {
  local tree="$WORK/$1"
  rm -rf "$tree"
  # -f: takes over the entry of an earlier run whose directory is gone, without pruning other worktrees.
  git worktree add -q -f --detach "$tree" "$2"
  rm -rf "$tree/comparisons/opencv-gate"
  mkdir -p "$tree/comparisons/opencv-gate"
  cp -R Cargo.toml Cargo.lock src "$tree/comparisons/opencv-gate/"
}

# build <side> <variant>: with every kernel family that compiles against that ref.
build() {
  local dir="$WORK/$1/comparisons/opencv-gate" target="$H/target-$2" pool="fft" all good="" f
  all=$(sed -n 's/^\([a-z0-9]*\) = \[\]$/\1/p' "$dir/Cargo.toml")
  if [ "$2" = pool ]; then pool="fft apple-pool"; fi
  # A crate of a ref from before its `apple-pool` or `fft` feature has nothing to turn on.
  for f in apple-pool fft; do
    for crate in oxipix-imgproc oxipix-mosaic; do
      if ! grep -q "^$f = " "$WORK/$1/crates/$crate/Cargo.toml"; then
        sed -i.bak "/^$f = /s|\"$crate/$f\",\{0,1\} *||" "$dir/Cargo.toml"
      fi
    done
  done
  local args=(--release --manifest-path "$dir/Cargo.toml" --target-dir "$target" --no-default-features)
  if ! cargo build -q "${args[@]}" --features "$pool $(echo $all)" 2>"$WORK/build.log"; then
    for f in $all; do
      if cargo check -q "${args[@]}" --features "$pool $f" 2>"$WORK/check.log"; then
        good="$good $f"
      else
        # The first error tells a ref without the API from a harness that no longer compiles.
        echo "$1-$2: no '$f' kernels at this ref ($(grep -m1 '^error' "$WORK/check.log" | cut -c1-160))" |
          tee -a results/env.txt
      fi
    done
    [ -n "$good" ] || { cat "$WORK/build.log"; echo "nothing builds against $1"; exit 1; }
    cargo build -q "${args[@]}" --features "$pool $good"
  fi
  cp "$target/release/cvg-bench" "bin/ox_$1-$2"
}

sides="head"
prepare head "$HEAD_SHA"
if [ -n "${BASE_SHA:-}" ]; then sides="head base"; prepare base "$BASE_SHA"; fi
builds=""
for side in $sides; do
  for v in $variants; do
    build "$side" "$v"
    builds="$builds,$side-$v"
  done
done
first=${variants%% *}
heads=$(printf ",head-%s" $variants)
heads=${heads#,}
"bin/ox_head-$first" prep data assets $(python3 -B -c 'import cells; print(*cells.sizes())')

# The limits must notice wrong outputs before their verdicts mean anything.
python3 -B selfcheck.py --only "${KERNELS:-}" --build "head-$first" | tee results/selfcheck.txt

# Waits up to 10 minutes for the machine to be idle, after the builds.
for _ in $(seq 60); do
  load=$(uptime | sed 's/.*average[s]*: *//' | awk '{print $1}' | tr -d ,)
  if awk -v l="$load" 'BEGIN { exit !(l < 4) }'; then break; fi
  sleep 10
done
echo "load before measuring: $load" | tee -a results/env.txt
python3 -B gate.py --only "${KERNELS:-}" ${skip[@]+"${skip[@]}"} --builds "${builds#,}" --shard "$1" --out results
python3 -B accuracy.py --only "${KERNELS:-}" --builds "$heads" --shard "$1" --out results
