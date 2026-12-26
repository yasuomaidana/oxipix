#!/usr/bin/env bash
# Writes `head_sha` and `base_sha` to $GITHUB_OUTPUT from REF, BASE and BEFORE_AFTER (validated by request.py).
# REF is a pull request number, a branch, a tag or a commit SHA.
set -euo pipefail

commit_of() {
  if [[ $1 =~ ^[0-9]{1,6}$ ]]; then
    git fetch -q origin "refs/pull/$1/head"
    git rev-parse FETCH_HEAD
  else
    git rev-parse -q --verify "refs/remotes/origin/$1^{commit}" ||
      git rev-parse -q --verify "$1^{commit}" ||
      { git fetch -q origin "$1" && git rev-parse FETCH_HEAD; }
  fi
}

head=$(commit_of "$REF")
base=""
if [ "$BEFORE_AFTER" = true ]; then
  base=$(git merge-base "$head" "$(commit_of "$BASE")")
  # A ref that is already in the base branch is compared with its first parent.
  if [ "$base" = "$head" ]; then base=$(git rev-parse "$head^"); fi
fi
printf 'head_sha=%s\nbase_sha=%s\n' "$head" "$base" | tee -a "$GITHUB_OUTPUT"
