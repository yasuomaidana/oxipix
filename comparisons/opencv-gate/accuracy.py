"""Compares the whole outputs of oxipix and OpenCV for the `page_*` cells. No timing, so it can run on a busy machine.

`accuracy.py --build head-pool --only 'page_*'` writes `<out>/accuracy.jsonl` and prints one line per cell.
A miss, or a side that returns an error for an input, is a row with `"ok": false`, not a failure of the script.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cells

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# What is compared, and the most it may be. 5 % of the grey range is 12 levels.
EXACT = ("off", 0.0, "identical")
LEVELS = ("p999", 12.0, "99.9 % of samples within 12 levels")
# OpenCV fades the outermost pixel of the source into the border and oxipix cuts it off (documented in both), which
# changes the opacity of a one-pixel band. `edge` in the output is the size of that band.
INNER = ("inner", 12.0, "99.9 % of samples within 12 levels where both sides are equally opaque")
# A line is the same when it is at most one step of the search (1 pixel, 1 degree) away.
NEAR = ("near", 0.05, "at most 5 % of the lines without one within 1 pixel and 1 degree")
SHARE = ("off", 0.05, "at most 5 % of samples, bits or found items differ")
RELATIVE = ("rel", 0.05, "every number within 5 %")
ONE = ("max", 1.0, "at most 1 apart")

LIMITS = {
    # Byte-exact by the documentation of the function, or because the operation has only one right answer.
    EXACT: ["page_median3", "page_open1", "page_close1", "page_crop", "page_dewarp", "page_planes",
            "page_components4", "page_components8", "page_measures", "page_phash",
            "page_resize_1_2", "page_resize_2_1", "page_resize_3_2"],
    LEVELS: ["page_gray", "page_box15", "page_clahe", "page_unsharp", "page_laplacian", "page_stitch_down", "page_stitch_across", "page_stitch_frames"],
    INNER: ["page_skew", "page_undistort", "page_unwarp"],
    NEAR: ["page_hough"],
    SHARE: ["page_otsu", "page_contours", "page_dhash"],
    RELATIVE: ["page_overlap", "page_panorama", "page_panorama_scene", "page_vectorize"],
    ONE: ["page_otsu_level", "page_otsu_vectorize", "page_drift"],
}
LIMIT_OF = {kernel: limit for limit, kernels in LIMITS.items() for kernel in kernels}


def output(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise RuntimeError(out.stderr.strip()[-300:] or f"exit {out.returncode}")
    return out.stdout


def judge(kernel, found):
    """`found` with the measured value, its limit and whether it passes."""
    field, limit, rule = LIMIT_OF[kernel]
    if "error" in found:
        return dict(found, rule=rule, ok=False)
    return dict(found, field=field, value=found[field], limit=limit, rule=rule, ok=found[field] <= limit)


def compare(build, kernel, size):
    with tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch) / "opencv.raw"
        output([ROOT / "bin/gate_cpp", DATA, kernel, size, "dump", raw])
        found = output([ROOT / f"bin/ox_{build}", "compare", DATA, kernel, size, raw])
    return judge(kernel, json.loads(found))


def attempt(build, kernel, size):
    try:
        return compare(build, kernel, size)
    except Exception as e:
        return dict(failed=str(e), ok=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of kernel names or shell patterns; empty means all")
    ap.add_argument("--build", default="head-pool")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th kernel and size pair, from the i-th")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    part, parts = map(int, a.shard.split("/"))
    wanted = [pair for pair in cells.pairs(a.only)[part::parts] if pair[0] in LIMIT_OF]
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "accuracy.jsonl", "w") as out:
        for kernel, size in wanted:
            row = dict(kernel=kernel, size=size, **attempt(a.build, kernel, size))
            out.write(json.dumps(row) + "\n")
            print("ok  " if row["ok"] else "MISS", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
