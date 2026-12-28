"""Turns the dispatch inputs, or the request file of a `bench/run-**` push, into job outputs.

Reads REF, KERNELS, BASE, BEFORE_AFTER from the environment. With REQUEST_FILE set, `key=value` lines of that file
replace them. Writes `ref`, `kernels`, `base`, `before_after` and `matrix` to $GITHUB_OUTPUT.
"""
import json
import math
import os
import re
from pathlib import Path

import cells

KEYS = {"ref": "main", "kernels": "", "base": "main", "before_after": "false"}
SAFE = {"ref": r"[A-Za-z0-9._/][A-Za-z0-9._/-]*", "base": r"[A-Za-z0-9._/][A-Za-z0-9._/-]*",
        "kernels": r"[a-z0-9_*?, ]*", "before_after": r"true|false"}
RUNNERS = {"macos-arm64": "macos-latest", "linux-arm64": "ubuntu-24.04-arm", "linux-x86_64": "ubuntu-24.04"}
# Kernel and size pairs one job takes before another shard is worth its build time.
PER_SHARD = 60
SHARDS = 5


def from_file(path):
    lines = path.read_text().splitlines() if path.exists() else []
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    return {k.strip(): v.strip() for k, v in pairs}


def request():
    given = {k: os.environ.get(k.upper(), "") for k in KEYS}
    if os.environ.get("REQUEST_FILE"):
        given = from_file(Path(os.environ["REQUEST_FILE"]))
        unknown = sorted(set(given) - set(KEYS))
        if unknown:
            raise SystemExit(f"unknown keys in the request file: {unknown}")
    values = {k: given.get(k) or default for k, default in KEYS.items()}
    for key, value in values.items():
        if not re.fullmatch(SAFE[key], value):
            raise SystemExit(f"{key}: not allowed: {value!r}")
    return values


def matrix(count):
    shards = min(SHARDS, max(1, math.ceil(count / PER_SHARD)))
    return [dict(platform=p, runner=r, shard=i, shards=shards) for p, r in RUNNERS.items() for i in range(shards)]


def main():
    values = request()
    values["matrix"] = json.dumps({"include": matrix(len(cells.timed_pairs(values["kernels"])))})
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.writelines(f"{k}={v}\n" for k, v in values.items())
    print(values)


if __name__ == "__main__":
    main()
