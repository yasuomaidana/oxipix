"""Gate driver: interleaved rounds per cell group, lower quartile, load per cell, re-run of cells above the bar.

Every build is a binary `bin/ox_<side>-<variant>`. Rows go to `<out>/raw.jsonl`; `report.py` turns them into a table.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import cells
from tally import BAR

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise RuntimeError(out.stderr.strip()[-300:] or f"exit {out.returncode}")
    return json.loads(out.stdout)


def lower_quartile(v):
    v = sorted(v)
    return v[int((len(v) - 1) * 0.25 + 0.5)]


def parity(kernel, a, b):
    """Counts (h == 1) within 25 %, each measured number (h == 0) within the tolerance of its kernel, pictures of one
    size with the mean within 2 levels or 5 %."""
    if a["h"] == 1 and b["h"] == 1:
        return abs(a["w"] - b["w"]) <= 0.25 * max(a["w"], b["w"], 1)
    if a["w"] != b["w"] or a["h"] != b["h"]:
        return False
    if a["h"] == 0:
        pairs = zip(a["values"], b["values"], strict=True)
        return all(abs(x - y) <= cells.value_tolerance(kernel, x) for x, y in pairs)
    return abs(a["mean"] - b["mean"]) <= max(2.0, 0.05 * abs(a["mean"]))


class Group:
    """The timings of one kernel and size. `wanted` is a set of (build, mode)."""

    def __init__(self, kernel, size, wanted):
        self.kernel, self.size, self.wanted = kernel, size, sorted(wanted)
        self.ox = {key: [] for key in self.wanted}
        self.ocv = {cells.opencv_mode(m): [] for _, m in self.wanted}
        self.digests, self.errors, self.loads = {}, {}, []

    def opencv_round(self):
        for mode in sorted(self.ocv):
            r = run([ROOT / "bin/gate_cpp", DATA, self.kernel, self.size, mode])
            self.ocv[mode].append(r["ms"])
            self.digests[mode] = r

    def oxipix_round(self, reverse):
        for key in sorted(self.wanted, reverse=reverse):
            if key in self.errors:
                continue
            try:
                r = run([ROOT / f"bin/ox_{key[0]}", "cell", DATA, self.kernel, self.size, key[1]])
                self.ox[key].append(r["ms"])
                self.digests[key] = r
            except Exception as e:
                self.errors[key] = str(e)

    def measure(self, rounds):
        try:
            for n in range(rounds):
                self.loads.append(os.getloadavg()[0])
                self.opencv_round()
                # Alternate the order of the builds from round to round.
                self.oxipix_round(n % 2 == 1)
        except Exception as e:
            self.errors = {key: f"OpenCV: {e}" for key in self.wanted}
        return [self.row(key, rounds) for key in self.wanted]

    def row(self, key, rounds):
        build, mode = key
        base = dict(kernel=self.kernel, size=self.size, build=build, mode=mode)
        if key in self.errors:
            return dict(base, error=self.errors[key])
        om = cells.opencv_mode(mode)
        a, b = lower_quartile(self.ox[key]), lower_quartile(self.ocv[om])
        return dict(base, ox_ms=a, ocv_ms=b, r=a / b if b else None, load_max=max(self.loads), rounds=rounds,
                    parity=parity(self.kernel, self.digests[om], self.digests[key]))


def key_of(x):
    return (x["kernel"], x["size"], x["build"], x["mode"])


def again_for(found, key):
    """The (build, mode) pairs that the cell at `key` asks to run again."""
    kernel, size, build, mode = key
    x = found[key]
    side, variant = build.split("-", 1)
    base = (f"base-{variant}", mode)
    before = found.get((kernel, size, *base))
    if side == "head" and before and x["ox_ms"] / before["ox_ms"] > BAR:
        return {(build, mode), base}
    return {(build, mode)} if (x["r"] or 0) > BAR else set()


def suspects(rows):
    """Cells to run again: above the bar against OpenCV, or `head` slower than `base` by more than the bar."""
    found = {key_of(x): x for x in rows if "error" not in x}
    again = {}
    for key in found:
        again.setdefault(key[:2], set()).update(again_for(found, key))
    return {group: keys for group, keys in again.items() if keys}


def write(raw, rows, **extra):
    for x in rows:
        raw.write(json.dumps(dict(x, **extra)) + "\n")
    raw.flush()


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--only", default="", help="comma list of kernel names or shell patterns; empty means all")
    ap.add_argument("--skip", action="append", default=[], help="a 'kernel size' pair to leave out")
    ap.add_argument("--builds", default="head-pool")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th kernel and size pair, from the i-th")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    return ap.parse_args()


def main():
    a = arguments()
    part, parts = map(int, a.shard.split("/"))
    groups = [pair for pair in cells.pairs(a.only, a.skip) if pair[0] not in cells.UNTIMED][part::parts]
    a.out.mkdir(parents=True, exist_ok=True)
    rows, started = [], time.time()
    with open(a.out / "raw.jsonl", "w") as raw:
        for n, (kernel, size) in enumerate(groups, 1):
            wanted = {(b, m) for b in a.builds.split(",") for m in cells.modes_for(kernel, size)}
            new = Group(kernel, size, wanted).measure(cells.rounds_for(kernel, size, a.rounds))
            write(raw, new)
            rows += new
            worst = max((x.get("r") or 0 for x in new))
            print(f"[{n}/{len(groups)}] {kernel} {size}: worst r {worst:.3f}, {time.time() - started:.0f}s", flush=True)
        again = suspects(rows)
        for n, ((kernel, size), wanted) in enumerate(sorted(again.items()), 1):
            write(raw, Group(kernel, size, wanted).measure(cells.rounds_for(kernel, size, a.rounds)), rerun=True)
            print(f"[re-run {n}/{len(again)}] {kernel} {size}", flush=True)


if __name__ == "__main__":
    main()
