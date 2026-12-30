#!/bin/sh
# Checks that the Gaussian and median kernels do not depend on how the calling crate is built.
#
# Generic functions of a library are compiled in the crate that calls them. A kernel compiled there changes with
# that crate: with its other code, and with `codegen-units` in its profile. So the kernels have to be compiled once,
# inside oxipix-imgproc, behind fronts that are small. And a build with one codegen unit must not lose the vector
# instructions of a kernel. `scripts/kernel-instances` is the calling crate; it is built with the default profile and
# with `codegen-units = 1`, and for each build:
#   1. no function compiled in the calling crate may be larger than LIMIT bytes (Linux only: `nm` gives sizes);
#   2. no call may take more than SLOWER times as long with one codegen unit as with the default profile (shortest
#      of ROUNDS runs, in turn), in two separate measurements.
#
# Usage: sh scripts/check-kernel-instances.sh [oxipix checkout]    (default: the checkout of this script)
set -eu

LIMIT=${LIMIT:-768}
SLOWER=${SLOWER:-1.5}
ROUNDS=${ROUNDS:-5}

here=$(cd "$(dirname "$0")" && pwd)
root=${1:-$here/..}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# The calling crate is copied beside the library it is checked against, so that one script checks any checkout.
crate=$root/scripts/.kernel-instances-check
rm -rf "$crate"
cp -R "$here/kernel-instances" "$crate"
trap 'rm -rf "$work" "$crate"' EXIT

failed=0
for units in default 1; do
  if [ "$units" = 1 ]; then export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1; fi
  cargo build -q --release --manifest-path "$crate/Cargo.toml" --target-dir "$work/$units"
  if [ "$(uname)" = Linux ]; then
    # Text symbols defined by the calling crate: address, size, type, name.
    nm -S --defined-only "$work/$units/release/libkernel_instances.rlib" 2> /dev/null \
      | awk '$3 ~ /^[tTwW]$/ { print $2, $4 }' > "$work/$units.sizes"
    large=$(while read -r size name; do
      if [ "$((0x$size))" -gt "$LIMIT" ]; then echo "$((0x$size)) $name"; fi
    done < "$work/$units.sizes")
    echo "codegen-units $units: $(wc -l < "$work/$units.sizes" | tr -d ' ') functions in the calling crate"
    if [ -n "$large" ]; then
      echo "::error::codegen-units $units: compiled in the calling crate and larger than $LIMIT bytes:"
      echo "$large" | sort -rn | c++filt 2> /dev/null || echo "$large"
      failed=1
    fi
  fi
done

shortest() { awk '{ if (!($1 in t) || $2 < t[$1]) t[$1] = $2 } END { for (n in t) print n, t[n] }' "$1" | sort; }
# compare <attempt>: times both builds in turn and fails when one codegen unit makes a call SLOWER times slower.
compare() {
  for _ in $(seq "$ROUNDS"); do
    for units in default 1; do "$work/$units/release/kernel-instances" >> "$work/$units.times$1"; done
  done
  shortest "$work/default.times$1" > "$work/default.best"
  shortest "$work/1.times$1" > "$work/1.best"
  echo "attempt $1: call, ns with the default profile, ns with codegen-units = 1, ratio:"
  join "$work/default.best" "$work/1.best" | awk -v slower="$SLOWER" '
    { r = $3 / $2; printf "%-22s %10d %10d %6.2f\n", $1, $2, $3, r; if (r > slower) bad = 1 }
    END { exit bad }'
}
# Shared machines are noisy: a difference counts only when a second, separate measurement shows one too.
if ! compare 1 && ! compare 2; then
  echo "::error::a call is more than $SLOWER times slower with codegen-units = 1, in two measurements"
  failed=1
fi
exit "$failed"
