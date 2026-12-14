#!/usr/bin/env bash
# Fails when a tracked file (or a commit message in the range) names a private repository.
# The denylist is never committed: it comes from the PRIVATE_REFS env var (a CI secret)
# or the git-ignored .private-refs file, one extended-regex alternative per line.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
pat="${PRIVATE_REFS:-}"
if [ -z "$pat" ] && [ -f .private-refs ]; then pat=$(grep -vE '^\s*(#|$)' .private-refs | paste -sd'|' -); fi
if [ -z "$pat" ]; then echo "check-private-refs: no denylist (set PRIVATE_REFS or create .private-refs); skipped"; exit 0; fi
pat=$(printf '%s' "$pat" | tr '\n' '|')
fail=0
if git grep -nIiE -e "$pat" -- . ':!.private-refs' >/dev/null; then
  echo "check-private-refs: private repository reference in tracked files:"; git grep -nIiE -c -e "$pat" -- . ':!.private-refs' | sed 's/:[0-9]*$//' | sed 's/^/  /'; fail=1
fi
if [ -n "${1:-}" ] && git log --format=%B "$1" | grep -qiE -e "$pat"; then
  echo "check-private-refs: private repository reference in a commit message ($1)"; fail=1
fi
[ "$fail" -eq 0 ] && echo "check-private-refs: OK"; exit "$fail"
